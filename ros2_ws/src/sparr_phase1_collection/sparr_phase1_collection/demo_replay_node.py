"""The Phase 1 collector, replaying recorded trials instead of running the policy.

Everything else (reset, settling, success check, recording, the operator
services that ``session.sh run`` drives) is the Phase 1 node's. The base policy
is never loaded or run: :class:`RecordedPolicy` supplies the source trial's
recorded policy fields, and the commands are the recorded ones. See
:mod:`demo_replay`.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .action_pipeline import ActionTrace, clip_normalized_action
from .collector_node import GUARD_ROBOT_STALE, Phase1CollectorNode
from .demo_replay import (
    DemoReplayConfig,
    PlannedReplay,
    RecordedPolicy,
    ReplayTally,
    describe_mismatch,
    load_trials,
    plan,
    replay_step,
    reverse_reset_poses,
    summary_json,
    trial_attrs,
)
from .motion import PoseSequenceTrajectory
from .pose_math import (
    Pose,
    compose_poses,
    flange_to_tcp_pose,
    invert_pose,
    tcp_to_flange_pose,
)
from .trial_state_machine import SampledPoseOffset, TrialTargets

#: Endings that say nothing about the replayed trial; the same replay runs again.
_NO_VERDICT_REASONS = frozenset(
    {"operator_discarded", "operator_aborted_session", "node_shutdown"}
)


def _offset(values: tuple[float, ...]) -> SampledPoseOffset:
    return SampledPoseOffset(*(float(v) for v in values))


class DemoReplayNode(Phase1CollectorNode):
    """Runs a replay plan through the Phase 1 trial machinery."""

    def __init__(self) -> None:
        super().__init__()
        self.declare_parameter("replay_config_path", "")
        self.declare_parameter("replay_sources", "")
        self.declare_parameter("replay_repeats", 0)
        self.declare_parameter("replay_mode", "")
        self.declare_parameter("replay_max_trials", -1)
        self.declare_parameter("replay_reset", "")
        self._replay_config = self._load_replay_config()
        trials, notes = load_trials(
            self._replay_config.sources,
            successful_only=self._replay_config.successful_only,
            max_trials=self._replay_config.max_trials,
            originals=self._replay_config.originals,
        )
        expected = (
            self._policy_spec.recurrent_num_layers,
            self._policy_spec.recurrent_hidden_dim,
        )
        mismatched = [t for t in trials if tuple(t.hidden_in.shape[1:]) != expected]
        for trial in mismatched:
            notes.append(
                f"{trial.label}: recorded LSTM state {tuple(trial.hidden_in.shape[1:])} "
                f"does not match this config's policy {expected}"
            )
        trials = [t for t in trials if t not in mismatched]
        for note in notes:
            self.get_logger().info(f"replay: skipped {note}")
        if not trials:
            raise RuntimeError(
                "replay: no replayable trials in "
                + ", ".join(self._replay_config.sources)
            )
        self._plan = plan(trials, self._replay_config.repeats, self._replay_config.order)
        self._plan_position = 0
        self._current: Optional[PlannedReplay] = None
        #: A guard stopped the current replay after it began commanding.
        self._rejected_in_rollout = False
        self._tally = ReplayTally()
        #: Flange poses measured at each step of the replay in progress, and
        #: those of the last finished one (what a reverse reset retraces).
        self._path: list[Pose] = []
        self._previous_path: list[Pose] = []
        #: How the arm was brought back before the current attempt.
        self._reset_used = ""
        #: A reverse reset is running (the lag check applies).
        self._reversing = False
        #: The TCP target last sent to the controller, for the reset rows.
        self._last_tcp_target: Optional[Pose] = None
        # The plan, not a success count, ends a replay session.
        self._config = replace(
            self._config, recording=replace(self._config.recording, target_successes=10**9)
        )
        warned: set[str] = set()
        period = 1.0 / self._config.policy.control_rate_hz
        for trial in trials:
            mismatch = describe_mismatch(trial, self._exact_socket_root)
            if mismatch and trial.source_file not in warned:
                warned.add(trial.source_file)
                self.get_logger().warning(f"replay: {mismatch}")
            if np.isfinite(trial.control_period_s) and abs(
                trial.control_period_s - period
            ) > 0.1 * period:
                self.get_logger().warning(
                    f"replay: {trial.label} was recorded at "
                    f"{1.0 / trial.control_period_s:.1f} Hz but this session runs at "
                    f"{self._config.policy.control_rate_hz:.1f} Hz; the replay will "
                    "not have the recorded timing"
                )
        self.get_logger().warning(
            f"REPLAY ({self._replay_config.mode}): {len(trials)} recorded trial(s) x "
            f"{self._replay_config.repeats} = {len(self._plan)} attempt(s), reset: "
            f"{self._replay_config.reset}. No policy is "
            "loaded or run; the recorded actions are commanded. Replays are never "
            "training data."
        )

    def _load_replay_config(self) -> DemoReplayConfig:
        configured = str(self.get_parameter("replay_config_path").value).strip()
        config = (
            DemoReplayConfig.load(configured)
            if configured
            else DemoReplayConfig.from_mapping({})
        )
        overrides: dict[str, Any] = {}
        sources = str(self.get_parameter("replay_sources").value).strip()
        if sources:
            overrides["sources"] = tuple(s for s in sources.split(",") if s.strip())
        repeats = int(self.get_parameter("replay_repeats").value)
        if repeats:
            overrides["repeats"] = repeats
        mode = str(self.get_parameter("replay_mode").value).strip()
        if mode:
            overrides["mode"] = mode
        reset = str(self.get_parameter("replay_reset").value).strip()
        if reset:
            overrides["reset"] = reset
        max_trials = int(self.get_parameter("replay_max_trials").value)
        if max_trials >= 0:
            overrides["max_trials"] = max_trials
        config = replace(config, **overrides)
        if not config.sources:
            raise RuntimeError("replay: no sources; set replay.sources or pass recordings")
        root = Path(self._repository_root)

        def absolute(paths: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(str(p if Path(p).is_absolute() else root / p) for p in paths)

        return replace(config, sources=absolute(config.sources),
                       originals=absolute(config.originals))

    def _load_policy(self, checkpoint: Path, agent_yaml: Path, env_yaml: Path) -> Any:
        # No inference during a replay: the policy fields come from the source.
        return RecordedPolicy(
            lambda: (
                getattr(getattr(self, "_current", None), "trial", None),
                self._trial_action_count,
            )
        )

    def _extra_root_attrs(self) -> dict[str, Any]:
        return {
            "replay": True,
            "replay_mode": self._replay_config.mode,
            "replay_repeats": int(self._replay_config.repeats),
            "replay_sources": ",".join(self._replay_config.sources),
            "replay_policy": "none (recorded policy fields copied from the source)",
            "replay_reset": self._replay_config.reset,
        }

    # -- trial selection -------------------------------------------------

    def _start_trial(self) -> None:
        if self._plan_position >= len(self._plan):
            raise RuntimeError("replay complete: every planned attempt has run")
        item = self._plan[self._plan_position]
        trial = item.trial
        if self._nominal_reset_flange is None:
            # Retraction needs a reset pose; the recording's taught one serves.
            self._nominal_reset_flange = trial.taught_reset_flange
        snapshot = self._latest_snapshot
        if self._flange_to_tcp is None and snapshot is not None and snapshot.tcp_pose is not None:
            self._flange_to_tcp = compose_poses(
                invert_pose(snapshot.anchor_pose), snapshot.tcp_pose
            )
        self._repeat_targets = TrialTargets(
            seed=0,
            derived_seed=0,
            trial_index=item.index,
            nominal_start=trial.taught_reset_flange,
            randomized_start=trial.randomized_start_flange,
            socket_root_exact=self._exact_socket_root,
            socket_root_policy=trial.socket_root_policy,
            start_offset=_offset(trial.start_offset_xyz_rpy),
            socket_policy_offset=_offset(trial.socket_policy_offset_xyz_rpy),
        )
        self._attempt_index = item.index
        self._attempt_repeat_index = item.repeat
        self._current = item
        self._rejected_in_rollout = False
        self._path = []
        super()._start_trial()
        self._trial_export_eligible = False
        self._begin_reset()
        self.get_logger().info(
            f"replay {item.index + 1}/{len(self._plan)}: {trial.label} "
            f"(repeat {item.repeat + 1}/{self._replay_config.repeats}, "
            f"{trial.steps} recorded steps)"
        )

    def _sync_trial_attrs(self) -> dict[str, Any]:
        attrs = super()._sync_trial_attrs()
        if self._current is not None:
            attrs.update(trial_attrs(self._current, self._replay_config))
        if self._reset_used:
            attrs["replay_reset_before"] = self._reset_used
        return attrs

    # -- reset -----------------------------------------------------------

    def _begin_reset(self) -> None:
        """Swap the Phase 1 retraction for the previous replay's path, reversed.

        The Phase 1 node has just planned its retraction from the current pose;
        with ``reset: reverse`` and a usable path, that plan is replaced. When
        the reversed path ends, the usual move to this attempt's start follows.
        """
        self._reversing = False
        self._reset_used = "retract"
        if self._replay_config.reset != "reverse":
            return
        path, self._previous_path = self._previous_path, []  # used at most once
        snapshot = self._latest_snapshot
        if snapshot is None:
            return
        poses, why_not = reverse_reset_poses(
            path, snapshot.anchor_pose, self._replay_config.reverse_max_start_distance_m
        )
        if poses is None:
            if path:
                self.get_logger().warning(f"reverse reset not possible ({why_not}); retracting")
            return
        period = 1.0 / self._config.policy.control_rate_hz
        step_ns = int(period * self._replay_config.reverse_time_scale * 1.0e9)
        now = time.monotonic_ns()
        self._trajectory = PoseSequenceTrajectory(poses, now, step_ns)
        self._retraction_queue = []
        self._trajectory_deadline_ns = now + self._trajectory.duration_ns + int(
            self._config.trial_control.reposition_timeout_s * 1.0e9
        )
        self._segment_stable_steps = 0
        self._reversing = True
        self._reset_used = "reverse"
        self._last_diagnostic_reason = (
            f"reversing the previous replay ({len(poses) - 1} steps, "
            f"{self._trajectory.duration_ns / 1e9:.1f} s)"
        )
        self.get_logger().info(self._last_diagnostic_reason)

    def _publish_tcp_target(self, tcp_target: Pose) -> int:
        self._last_tcp_target = tcp_target
        return super()._publish_tcp_target(tcp_target)

    def _tick_reposition(self) -> None:
        # Captured first: on the tick the reversed path ends, the Phase 1 node
        # already swaps in the move to the start pose.
        trajectory = self._trajectory if self._reversing else None
        self._last_tcp_target = None
        self._tick_reverse_checked()
        if trajectory is not None and self._reversing:
            self._record_reset_step(trajectory)

    def _record_reset_step(self, trajectory: Any) -> None:
        """One ``reset/`` row of this trial: what the arm saw and was sent."""
        if self._writer is None or not isinstance(trajectory, PoseSequenceTrajectory):
            return
        now = time.monotonic_ns()
        bundle = self._make_input_bundle(now)
        if bundle is None:
            return  # no synchronized camera frames yet
        nan7 = np.full(7, np.nan)
        tcp = self._last_tcp_target
        flange = (
            tcp_to_flange_pose(tcp, self._flange_to_tcp)
            if tcp is not None and self._flange_to_tcp is not None
            else None
        )
        self._writer.append_reset_step(
            bundle.record,
            {
                "phase": "reverse",
                # Position along the reversed path, in recorded steps.
                "path_step": float(
                    min(trajectory.duration_ns, max(0, now - trajectory.start_time_ns))
                    / trajectory.step_ns
                ),
                "flange_target_world_xyzw": (
                    flange.as_vector() if flange is not None else nan7
                ),
                "tcp_target_world_xyzw": tcp.as_vector() if tcp is not None else nan7,
                "published": tcp is not None,
            },
        )

    def _tick_reverse_checked(self) -> None:
        if self._reversing:
            trajectory = self._trajectory
            snapshot = self._latest_snapshot
            if not isinstance(trajectory, PoseSequenceTrajectory):
                self._reversing = False  # finished; the move to start is running
            elif snapshot is not None and self._mode == "live":
                # The arm should follow its own earlier path closely; stop if it
                # falls behind (something is in the way).
                target = trajectory.sample(time.monotonic_ns())
                lag = float(np.linalg.norm(target.position - snapshot.anchor_pose.position))
                if lag > self._replay_config.max_target_distance_m:
                    self.get_logger().error(
                        f"reverse reset stopped: flange {lag * 1e3:.1f} mm behind the "
                        f"reversed path (limit "
                        f"{self._replay_config.max_target_distance_m * 1e3:.1f} mm)"
                    )
                    self._reversing = False
                    self._reject_trial("reverse_reset_lagging", GUARD_ROBOT_STALE)
                    return
        super()._tick_reposition()

    # -- commands --------------------------------------------------------

    def _compose_action(self, sample: Any, bundle: Any) -> ActionTrace:
        assert self._current is not None
        observed = bundle.snapshot.anchor_pose
        step = replay_step(
            self._current.trial,
            self._trial_action_count,
            observed,
            mode=self._replay_config.mode,
            position_scale=self._action_config.position_scale_array,
            orientation_scale=self._action_config.orientation_scale_array,
        )
        distance = float(np.linalg.norm(step.flange_target.position - observed.position))
        if distance > self._replay_config.max_target_distance_m:
            raise RuntimeError(
                f"replay target is {distance * 1e3:.1f} mm from the flange (limit "
                f"{self._replay_config.max_target_distance_m * 1e3:.1f} mm)"
            )
        self._path.append(observed)
        action = step.normalized_action
        mean = np.asarray(sample.raw_mean, np.float64).reshape(-1)
        return ActionTrace(
            raw_mean=mean,
            raw_sample=np.asarray(sample.raw_sample, np.float64).reshape(-1),
            clipped_sample=clip_normalized_action(sample.raw_sample, self._action_config.action_clip),
            effective_software_action=action,
            scaled_translation_world=action[:3] * self._action_config.position_scale_array,
            scaled_rotation_vector_world=action[3:] * self._action_config.orientation_scale_array,
            observed_flange_pose=observed,
            effective_flange_target=step.flange_target,
            submitted_controller_tcp_target=flange_to_tcp_pose(
                step.flange_target, self._flange_to_tcp
            ),
            effective_action_minus_raw_mean=action - mean,
        )

    # -- outcomes --------------------------------------------------------

    def _reject_trial(self, reason: str, guard_bitmask: int) -> None:
        if self._rollout_started:
            # e.g. the arm fell too far behind the recording: a failed replay,
            # not an attempt to rerun (run_trials discards rejected attempts).
            self._rejected_in_rollout = True
        super()._reject_trial(reason, guard_bitmask)

    def _finish_trial(self, *, accepted: bool, operator_label: str, termination_reason: str) -> None:
        item = self._current
        if self._rejected_in_rollout:
            verdict, accepted_verdict = True, False
        else:
            verdict = (
                not self._rejected_before_rollout
                and termination_reason not in _NO_VERDICT_REASONS
            )
            accepted_verdict = bool(accepted)
        super()._finish_trial(
            accepted=accepted,
            operator_label=operator_label,
            termination_reason=termination_reason,
        )
        # Kept even when the attempt runs again: the arm is still at the end of
        # whatever path it took. Empty when it never moved under the replay.
        self._previous_path, self._path = self._path, []
        self._reversing = False
        self._repeat_targets = None
        self._current = None
        if item is None or not verdict:
            return  # the same planned attempt runs again
        self._tally.record(item.trial, accepted_verdict)
        self._plan_position += 1
        self.get_logger().info(
            f"replay of {item.trial.label}: {'SUCCESS' if accepted_verdict else 'failure'}"
        )
        if self._plan_position >= len(self._plan) and not self._session_complete:
            self._complete_replay()

    def _complete_replay(self) -> None:
        path = self._close_writer(clean=True)
        self._session_complete = True
        self._last_diagnostic_reason = f"replay complete; session closed at {path}"
        for line in self._tally.lines():
            self.get_logger().info(f"replay result  {line}")
        if path is not None:
            summary = Path(path).with_suffix(".replay.json")
            summary.write_text(summary_json(self._tally, self._replay_config))
            self.get_logger().info(f"replay summary written to {summary}")
        self._publish_diagnostics()


def replay_main(argv: Optional[list[str]] = None) -> int:
    import rclpy

    rclpy.init(args=argv)
    node = None
    try:
        node = DemoReplayNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                if not node._session_complete and node._tally.outcomes:
                    for line in node._tally.lines():
                        node.get_logger().info(f"replay result (partial)  {line}")
                node.shutdown()
            finally:
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(replay_main())


__all__ = ["DemoReplayNode", "replay_main"]
