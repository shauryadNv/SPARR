"""Records free motion of the arm on the robot (see :mod:`free_motion`).

Same deployment as Phase 1: the Flexiv driver from ``session.sh robot``, its
cartesian_motion_controller and RobotStates topic, and the control rate, all
from phase1_live.yaml. Every tick composes a flange target onto the latest
measured flange pose and publishes it as the collector does: a
CartesianMotionForceCommand with the TCP target pose, and zero wrench, velocity
and acceleration. No cameras and no policy.

The start pose is wherever the arm is when the run starts; the run refuses to
start if its box could bring the plug near the socket. Ctrl-C stops the arm
where it is and closes the recording; a second Ctrl-C quits at once.
Run it with ``session.sh freemotion`` (see free_motion_live.yaml).
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import signal
import threading
import time
from pathlib import Path
from typing import Any, Optional

from flexiv_msgs.msg import CartesianMotionForceCommand, RobotStates
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions

from .checkpoint import build_phase1_policy_spec, load_yaml_mapping
from .configuration import CollectionConfig, ConfigurationError
from .free_motion import (
    PHASE_NAMES,
    PHASE_STOP,
    Command,
    ContactGuard,
    FreeMotionConfig,
    SegmentRunner,
    Workspace,
    max_step,
    plan,
)
from .free_motion_recording import (
    FreeMotionWriter,
    action_record,
    observation_record,
    wrench_world,
)
from .observations import offset_point_world
from .pose_math import (
    Pose,
    apply_world_pose_delta,
    compose_poses,
    flange_to_tcp_pose,
    invert_pose,
)
from .provenance import (
    artifact_provenance,
    container_image_provenance,
    find_repository_root,
    repository_provenance,
    resolve_artifact_path,
    resolve_output_directory,
)
from .robot_state import RobotStateSnapshot, adapt_robot_states
from .safety import GuardStatus, RobotStateGuard, StateGuardConfig

COMMAND_TYPE = "flexiv_msgs/msg/CartesianMotionForceCommand"


def _set_pose(target: Any, pose: Pose) -> None:
    target.position.x, target.position.y, target.position.z = (float(v) for v in pose.position)
    (
        target.orientation.x,
        target.orientation.y,
        target.orientation.z,
        target.orientation.w,
    ) = (float(v) for v in pose.quaternion_xyzw)


class FreeMotionNode(Node):
    """Owns the robot connection, the run's segments and the recording."""

    def __init__(self) -> None:
        super().__init__("sparr_free_motion")
        self.declare_parameter("config_path", "")
        self.declare_parameter("free_motion_config_path", "")
        self.declare_parameter("repository_root", "")
        self.declare_parameter("execution_mode", "shadow")
        # Skip the confirmation before the robot moves.
        self.declare_parameter("assume_yes", False)
        # Overrides of free_motion_live.yaml; 0 / empty keep it.
        self.declare_parameter("cycles", 0)
        self.declare_parameter("output_directory_override", "")

        config_value = str(self.get_parameter("config_path").value).strip()
        if not config_value:
            raise ConfigurationError("config_path ROS parameter is required")
        self._config_path = Path(config_value).expanduser().resolve()
        self._config = CollectionConfig.load(self._config_path)
        self._free_config_path = str(self.get_parameter("free_motion_config_path").value).strip()
        free = (
            FreeMotionConfig.load(self._free_config_path)
            if self._free_config_path
            else FreeMotionConfig()
        )
        cycles = int(self.get_parameter("cycles").value)
        if cycles > 0:
            free = replace(free, cycles=cycles)
        output = str(self.get_parameter("output_directory_override").value).strip()
        if output:
            free = replace(free, output_directory=output)
        self._free = free
        self.mode = str(self.get_parameter("execution_mode").value).strip()
        if self.mode not in ("shadow", "live"):
            raise ConfigurationError(f"execution_mode must be shadow or live, got {self.mode!r}")
        self.assume_yes = bool(self.get_parameter("assume_yes").value)
        self._repository_root = find_repository_root(
            self._config_path, str(self.get_parameter("repository_root").value)
        )
        self._rate_hz = float(self._config.policy.control_rate_hz)

        # The tool keypoint the policy observes, from the checkpoint's env.yaml;
        # the floor above the socket applies to it. The policy itself never runs.
        agent_yaml = resolve_artifact_path(
            self._config.policy.agent_yaml or "", config_path=self._config_path
        )
        self._env_yaml = resolve_artifact_path(
            self._config.policy.env_yaml or "", config_path=self._config_path
        )
        for label, path in (("agent_yaml", agent_yaml), ("env_yaml", self._env_yaml)):
            if not path.is_file():
                raise ConfigurationError(f"{label} does not exist: {path}")
        spec = build_phase1_policy_spec(
            load_yaml_mapping(agent_yaml), load_yaml_mapping(self._env_yaml)
        )
        self._eef_offset = spec.eef_offset
        # The opening pose is the socket keypoint.
        self._socket_keypoint = np.asarray(self._config.socket.opening_pose_world_xyzw[:3])
        self._segments = plan(free, self._rate_hz)
        state_age_ns = int(self._config.robot.max_state_age_ms * 1.0e6)
        self._state_guard = RobotStateGuard(
            StateGuardConfig(
                max_state_age_ns=state_age_ns,
                max_future_skew_ns=state_age_ns,
                expected_pose_frame_id=self._config.robot.world_frame,
            )
        )
        self._hold_timeout_ns = int(
            float(self._config.trial_control.input_hold_timeout_s or 1.0) * 1.0e9
        )
        self._contact = ContactGuard(free.contact_guard)

        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(
            RobotStates, self._config.robot.state_topic, self._state_callback, state_qos
        )
        self._publisher = None
        if self.mode == "live":
            self._publisher = self.create_publisher(
                CartesianMotionForceCommand, self._config.robot.command_topic, command_qos
            )

        self._latest: Optional[tuple[Any, int]] = None
        self._stream: list[tuple[int, Any]] = []
        self._workspace: Optional[Workspace] = None
        self._flange_to_tcp: Optional[Pose] = None
        self._writer: Optional[FreeMotionWriter] = None
        self._runner: Optional[SegmentRunner] = None
        self._timer = None
        self._position = 0
        self._awaiting_observation = False
        self._hold_start_ns = -1
        self._segment_stats: dict[str, Any] = {}
        self._summaries: list[dict[str, Any]] = []
        #: Why the run is stopping; set by a guard or the operator.
        self._stop_reason = ""
        #: The stop command has gone out; the next tick closes the run.
        self._stopping = False
        self.termination_reason = ""
        self.done = False
        self.final_path: Optional[Path] = None

    # ---- before the run --------------------------------------------------

    def _state_callback(self, message: RobotStates) -> None:
        received_ns = time.monotonic_ns()
        self._latest = (message, received_ns)
        if self._writer is not None and self._free.record_stream:
            self._stream.append((received_ns, message))

    def _controller_ready(self) -> bool:
        return any(
            getattr(endpoint, "topic_type", "") == COMMAND_TYPE
            for endpoint in self.get_subscriptions_info_by_topic(self._config.robot.command_topic)
        )

    def readiness_problems(self) -> list[str]:
        """What is missing before the run can start: robot states and, live, the controller."""
        problems = []
        if self._latest is None:
            problems.append(
                f"no RobotStates on {self._config.robot.state_topic} "
                "(is `session.sh robot` running?)"
            )
        if self.mode == "live" and not self._controller_ready():
            problems.append(
                f"nothing subscribes to {self._config.robot.command_topic} as {COMMAND_TYPE}"
            )
        return problems

    def state_is_fresh(self) -> bool:
        """Whether the latest robot state may be started from.

        States queued while nothing was spinning (e.g. at the prompt) arrive
        first and can be too old.
        """
        if self._latest is None:
            return False
        return RobotStateGuard(self._state_guard.config).evaluate(
            adapt_robot_states(self._latest[0]), self.get_clock().now().nanoseconds
        ).accepted

    def _workspace_at(self, snapshot: RobotStateSnapshot) -> Workspace:
        return Workspace(
            snapshot.anchor_pose,
            self._free.workspace,
            eef_offset=self._eef_offset,
            socket_keypoint_z=float(self._socket_keypoint[2]),
        )

    def preview(self) -> tuple[list[str], list[str]]:
        """What the run will do from the current pose, and why it cannot start."""
        snapshot = adapt_robot_states(self._latest[0])
        workspace = self._workspace_at(snapshot)
        free = self._free
        keypoint = offset_point_world(snapshot.anchor_pose, self._eef_offset)
        height = keypoint[2] - self._socket_keypoint[2]
        beside = np.linalg.norm(keypoint[:2] - self._socket_keypoint[:2])
        lowest = workspace.lowest_keypoint_z() - workspace.socket_keypoint_z
        motion_s = sum(s.random_steps for s in self._segments) / self._rate_hz
        # Recentering takes a few seconds at most; resting takes rest_s.
        overhead_s = len(self._segments) * (free.rest_s + 2.0)
        output = resolve_output_directory(free.output_directory, self._repository_root)
        lines = [
            f"Free motion ({self.mode}) on {self._config.robot.serial}: "
            f"{len(self._segments)} segments, {motion_s / 60.0:.1f} min of random motion, "
            f"about {(motion_s + overhead_s) / 60.0:.1f} min in all",
            f"  action scales {', '.join(f'{s:g}' for s in free.action_scales)} "
            f"(m and rad per unit action, |action| <= {max(free.max_action):g}); "
            f"modes {', '.join(free.modes)}; {free.segment_duration_s:g} s per segment, "
            f"{free.cycles} cycle(s); {self._rate_hz:g} Hz",
            f"  start pose: tool keypoint {height * 1e3:.0f} mm above the socket opening, "
            f"{beside * 1e3:.0f} mm beside it",
            "  box: +-"
            + "/".join(f"{v * 1e3:.0f}" for v in free.workspace.half_extent_m)
            + " mm, +-"
            + "/".join(f"{v * 1e3:.0f}" for v in free.workspace.half_extent_rad)
            + f" mrad; lowest keypoint {lowest * 1e3:.0f} mm above the opening (floor "
            f"{free.workspace.min_keypoint_height_above_socket_m * 1e3:.0f} mm)",
            f"  contact guard {free.contact_guard.max_force_n:g} N / "
            f"{free.contact_guard.max_torque_nm:g} Nm; recording to {output}",
        ]
        return lines, workspace.arming_errors()

    def arm(self) -> None:
        """Take the current pose as the start pose, open the recording, start ticking."""
        snapshot = adapt_robot_states(self._latest[0])
        decision = RobotStateGuard(self._state_guard.config).evaluate(
            snapshot, self.get_clock().now().nanoseconds
        )
        if not decision.accepted:
            raise RuntimeError(f"robot state is not usable: {decision.reason}")
        if snapshot.tcp_pose is None:
            raise RuntimeError("RobotStates has no TCP pose")
        workspace = self._workspace_at(snapshot)
        errors = workspace.arming_errors()
        if errors:
            raise RuntimeError("; ".join(errors))
        center = workspace.center
        self._workspace = workspace
        self._flange_to_tcp = compose_poses(invert_pose(center), snapshot.tcp_pose)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = resolve_output_directory(self._free.output_directory, self._repository_root)
        self._writer = FreeMotionWriter(
            output / f"sparr_free_motion_{timestamp}.h5",
            root_attrs={
                "execution_mode": self.mode,
                "robot_serial": self._config.robot.serial,
                "robot_state_topic": self._config.robot.state_topic,
                "controller_command_topic": self._config.robot.command_topic,
                "world_frame": self._config.robot.world_frame,
                "control_rate_hz": self._rate_hz,
                "action_scales": list(self._free.action_scales),
                "modes": list(self._free.modes),
                "record_stream": self._free.record_stream,
                "termination_reason": "in_progress",
            },
            metadata={
                "collection_config": self._config.resolved_mapping(),
                "free_motion_config": asdict(self._free),
                "plan": [asdict(segment) for segment in self._segments],
                "workspace": {
                    "center_flange_pose_world_xyzw": center.as_vector().tolist(),
                    "flange_to_controller_tcp_xyzw": self._flange_to_tcp.as_vector().tolist(),
                    "soft_limit_m_rad": workspace.soft.tolist(),
                    "hard_limit_m_rad": workspace.hard.tolist(),
                    "eef_offset_flange": list(self._eef_offset),
                    "socket_keypoint_world": self._socket_keypoint.tolist(),
                    "floor_keypoint_z": workspace.floor_z,
                    "lowest_keypoint_z": workspace.lowest_keypoint_z(),
                },
                "provenance": {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "repository": asdict(repository_provenance(self._repository_root)),
                    "config_path": str(self._config_path),
                    "free_motion_config_path": self._free_config_path,
                    "env_yaml": asdict(artifact_provenance(self._env_yaml)),
                    "container_image": container_image_provenance(),
                },
            },
        )
        self.get_logger().info(f"recording to {self._writer.partial_path}")
        self._stream = []
        self._start_segment(0)
        self._timer = self.create_timer(1.0 / self._rate_hz, self._control_tick)

    def request_stop(self, reason: str) -> None:
        """Stop at the next tick: command the measured pose, then close the run."""
        if not self._stop_reason:
            self._stop_reason = reason
            self.get_logger().warning(
                f"stopping ({reason}): the arm stops where it is and the recording is "
                "closed; press Ctrl-C again to quit at once"
            )

    @property
    def stop_requested(self) -> bool:
        return bool(self._stop_reason)

    # ---- the run -----------------------------------------------------------

    def _control_tick(self) -> None:
        if self.done or self._writer is None:
            return
        tick_ns = time.monotonic_ns()
        try:
            self._writer.check_health()
            messages, self._stream = self._stream, []
            self._writer.append_stream(messages)
            self._tick(tick_ns)
        except Exception as exc:  # noqa: BLE001 - any failure ends the run
            self.get_logger().error(f"free motion stopped: {exc}")
            self._abort(f"error: {exc}")

    def _tick(self, tick_ns: int) -> None:
        message, received_ns = self._latest
        snapshot = adapt_robot_states(message)
        decision = self._state_guard.evaluate(snapshot, self.get_clock().now().nanoseconds)
        if decision.status is GuardStatus.REJECT:
            raise RuntimeError(f"robot state rejected: {decision.reason}")
        if decision.status is GuardStatus.HOLD:
            # As in the collector: no command and no row until the state is fresh.
            self._segment_stats["held_ticks"] += 1
            if self._hold_start_ns < 0:
                self._hold_start_ns = tick_ns
            elif tick_ns - self._hold_start_ns >= self._hold_timeout_ns:
                raise RuntimeError(f"robot state stale for too long: {decision.reason}")
            return
        self._hold_start_ns = -1
        observation = observation_record(
            snapshot,
            receive_monotonic_ns=received_ns,
            control_tick_monotonic_ns=tick_ns,
            robot_state_valid=True,
        )
        self._observe(observation, snapshot, tick_ns)
        if self._stopping:
            self._close(self._stop_reason)
            return
        reason = self._stop_reason or self._contact.update(wrench_world(snapshot))
        if reason:
            self._send_stop(snapshot, tick_ns, reason)
            return
        command = self._runner.step(snapshot.anchor_pose)
        while command is None:
            # This observation ends the segment and starts the next one.
            self._finish_segment("segment_complete")
            if self._position + 1 >= len(self._segments):
                self._close("plan_complete")
                return
            self._start_segment(self._position + 1)
            self._observe(observation, snapshot, tick_ns)
            command = self._runner.step(snapshot.anchor_pose)
        self._send(snapshot, tick_ns, command)

    def _observe(
        self, observation: dict[str, Any], snapshot: RobotStateSnapshot, tick_ns: int
    ) -> None:
        self._writer.append_observation(observation)
        self._awaiting_observation = False
        stats = self._segment_stats
        stats["ticks"].append(tick_ns)
        wrench = wrench_world(snapshot)
        if np.all(np.isfinite(wrench)):
            stats["max_force_n"] = max(stats["max_force_n"], float(np.linalg.norm(wrench[:3])))
            stats["max_torque_nm"] = max(stats["max_torque_nm"], float(np.linalg.norm(wrench[3:])))

    def _send(self, snapshot: RobotStateSnapshot, tick_ns: int, command: Command) -> None:
        start_ns = time.monotonic_ns()
        measured = snapshot.anchor_pose
        scale = self._runner.segment.action_scale
        action = command.action
        target = apply_world_pose_delta(measured, action[:3] * scale, action[3:] * scale)
        step_m, step_rad = max_step(scale, self._free.max_action)
        errors = self._workspace.command_errors(
            target, measured, max_step_m=step_m, max_step_rad=step_rad
        )
        if errors:
            self._send_stop(snapshot, tick_ns, "target rejected: " + "; ".join(errors))
            return
        self._publish_and_record(
            tick_ns, start_ns, command.phase, action, command.mirrored, target
        )

    def _send_stop(self, snapshot: RobotStateSnapshot, tick_ns: int, reason: str) -> None:
        """Command the measured pose (zero action); the next tick closes the run."""
        self.get_logger().warning(f"stopping the arm: {reason}")
        self._stop_reason = reason
        self._stopping = True
        self._publish_and_record(
            tick_ns,
            time.monotonic_ns(),
            PHASE_STOP,
            np.zeros(6),
            np.zeros(6, bool),
            snapshot.anchor_pose,
        )

    def _publish_and_record(
        self,
        tick_ns: int,
        start_ns: int,
        phase: int,
        action: np.ndarray,
        mirrored: np.ndarray,
        flange_target: Pose,
    ) -> None:
        tcp_target = flange_to_tcp_pose(flange_target, self._flange_to_tcp)
        composition_ns = time.monotonic_ns() - start_ns
        stamp_ns, publish_ns = -1, -1
        if self._publisher is not None:
            publish_start = time.monotonic_ns()
            message = CartesianMotionForceCommand()
            stamp = self.get_clock().now()
            message.header.stamp = stamp.to_msg()
            message.header.frame_id = self._config.robot.world_frame
            _set_pose(message.target_pose, tcp_target)
            # Target wrench, velocity and acceleration stay zero, as in Phase 1.
            self._publisher.publish(message)
            stamp_ns = stamp.nanoseconds
            publish_ns = time.monotonic_ns() - publish_start
        published = self._publisher is not None
        self._writer.append_action(
            action_record(
                phase=phase,
                action=action,
                mirrored=mirrored,
                action_scale=self._runner.segment.action_scale,
                flange_target=flange_target,
                tcp_target=tcp_target,
                step_start_monotonic_ns=tick_ns,
                command_ros_stamp_ns=stamp_ns,
                composition_ns=composition_ns,
                publish_ns=publish_ns,
                command_published=published,
                command_valid=published,
            )
        )
        self._awaiting_observation = True

    # ---- segments and the end of the run -----------------------------------

    def _start_segment(self, position: int) -> None:
        segment = self._segments[position]
        self._position = position
        self._runner = SegmentRunner(
            segment, self._free, center=self._workspace.center, control_rate_hz=self._rate_hz
        )
        self._segment_stats = {
            "ticks": [],
            "max_force_n": 0.0,
            "max_torque_nm": 0.0,
            "held_ticks": 0,
        }
        scale = float(segment.action_scale)
        self._writer.start_segment(
            segment.index,
            {
                "segment_index": segment.index,
                "cycle": segment.cycle,
                "mode": segment.mode,
                "action_scale": scale,
                "position_scale": [scale] * 3,
                "orientation_scale": [scale] * 3,
                "max_action": list(self._free.max_action),
                "planned_random_steps": segment.random_steps,
                "seed": segment.seed,
                "execution_mode": self.mode,
                "center_flange_pose_world_xyzw": self._workspace.center.as_vector(),
                "flange_to_controller_tcp_xyzw": self._flange_to_tcp.as_vector(),
                "operator_label": "free_motion",
            },
        )
        self.get_logger().info(
            f"segment {segment.index + 1}/{len(self._segments)}: {segment.mode} at action "
            f"scale {scale:g}"
            + (f", {segment.random_steps / self._rate_hz:g} s" if segment.random_steps else "")
        )

    def _finish_segment(self, reason: str) -> None:
        runner, self._runner = self._runner, None
        stats = self._segment_stats
        ticks = np.asarray(stats["ticks"], np.int64)
        periods_ms = np.diff(ticks) / 1.0e6
        summary = {
            "index": runner.segment.index,
            "cycle": runner.segment.cycle,
            "mode": runner.segment.mode,
            "action_scale": runner.segment.action_scale,
            "observations": int(ticks.size),
            "duration_s": float((ticks[-1] - ticks[0]) / 1.0e9) if ticks.size > 1 else 0.0,
            "tick_period_ms": (
                {
                    "p50": float(np.percentile(periods_ms, 50)),
                    "p99": float(np.percentile(periods_ms, 99)),
                    "max": float(periods_ms.max()),
                }
                if periods_ms.size
                else None
            ),
            "phase_ticks": dict(zip(PHASE_NAMES, runner.phase_counts)),
            "mirrored_ticks": runner.mirrored_ticks,
            "recenter_converged": runner.recenter_converged,
            "max_force_n": stats["max_force_n"],
            "max_torque_nm": stats["max_torque_nm"],
            "held_ticks": stats["held_ticks"],
            "termination_reason": reason,
        }
        self._summaries.append(summary)
        self._writer.finish_segment(
            {
                "termination_reason": reason,
                "auto_outcome": "free_motion",
                "recenter_converged": runner.recenter_converged,
                **{f"{name}_ticks": n for name, n in zip(PHASE_NAMES, runner.phase_counts)},
                "mirrored_ticks": runner.mirrored_ticks,
                "held_ticks": stats["held_ticks"],
                "max_force_n": stats["max_force_n"],
                "max_torque_nm": stats["max_torque_nm"],
            }
        )

    def _close(self, reason: str) -> None:
        """Finish the open segment and close the recording."""
        if self._runner is not None:
            self._finish_segment(reason)
        self._finalize(reason, clean=True)

    def _abort(self, reason: str) -> None:
        """End the run without another command.

        The controller keeps the last target, at most one step from where the
        arm was. The recording is still closed cleanly if it can be.
        """
        if self.done or self._writer is None:
            self.done = True
            return
        try:
            if (
                self._awaiting_observation
                and self._latest is not None
                and self._runner is not None
            ):
                snapshot = adapt_robot_states(self._latest[0])
                valid = RobotStateGuard(self._state_guard.config).evaluate(
                    snapshot, self.get_clock().now().nanoseconds
                ).accepted
                self._observe(
                    observation_record(
                        snapshot,
                        receive_monotonic_ns=self._latest[1],
                        control_tick_monotonic_ns=time.monotonic_ns(),
                        robot_state_valid=valid,
                    ),
                    snapshot,
                    time.monotonic_ns(),
                )
            self._close(reason)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"could not close the recording cleanly: {exc}")
            self._finalize(reason, clean=False)

    def _finalize(self, reason: str, *, clean: bool) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self.done = True
        self.termination_reason = reason
        writer, self._writer = self._writer, None
        if writer is None:
            return
        try:
            writer.append_stream(self._stream)
            self._stream = []
            writer.set_root_attrs({"termination_reason": reason})
        except Exception as exc:  # noqa: BLE001 - still close what can be closed
            self.get_logger().error(f"recording: {exc}")
            clean = False
        try:
            self.final_path = writer.close(clean=clean)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"recording did not close: {exc}")
            self.final_path = writer.partial_path
        summary = {
            "file": str(self.final_path),
            "execution_mode": self.mode,
            "termination_reason": reason,
            "segments_planned": len(self._segments),
            "segments_recorded": len(self._summaries),
            "random_motion_s": sum(
                s["phase_ticks"]["random"] for s in self._summaries
            ) / self._rate_hz,
            "stream_dropped_messages": writer.dropped_stream_messages,
            "segments": self._summaries,
        }
        try:
            self.final_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
        except OSError as exc:
            self.get_logger().error(f"could not write the run summary: {exc}")
        self.get_logger().info(
            f"run ended ({reason}): {summary['segments_recorded']} segment(s), "
            f"{summary['random_motion_s'] / 60.0:.1f} min of random motion -> {self.final_path}"
        )
        if writer.dropped_stream_messages:
            self.get_logger().warning(
                f"{writer.dropped_stream_messages} RobotStates messages were not recorded "
                "(the writer fell behind)"
            )

    def shutdown(self) -> None:
        """Close the recording if the run did not end on its own."""
        if not self.done:
            self._abort(self._stop_reason or "node_shutdown")


_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def _interrupt(signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt(signal.Signals(signum).name)


class _Spinner:
    """Spins the executor on a thread of its own.

    Python runs signal handlers on the main thread, wherever it happens to be;
    inside rclpy, while a message is being built, that breaks the take. So
    rclpy runs here, with the signals blocked, and the main thread only waits
    and handles them.
    """

    def __init__(self, executor: SingleThreadedExecutor) -> None:
        self._executor = executor
        self._stop = threading.Event()
        self.error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="sparr-free-motion-ros", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        signal.pthread_sigmask(signal.SIG_BLOCK, _SIGNALS)
        try:
            while not self._stop.is_set():
                self._executor.spin_once(timeout_sec=0.05)
        except BaseException as exc:  # noqa: BLE001 - reported by wait_for
            self.error = exc

    def wait_for(self, condition: Any, timeout_s: float) -> bool:
        """Whether ``condition()`` became true within ``timeout_s``."""
        deadline = time.monotonic() + timeout_s
        while not condition():
            if not self._thread.is_alive():
                raise RuntimeError(f"ROS executor stopped: {self.error}")
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        return True

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


def main(argv: Optional[list[str]] = None) -> int:
    rclpy.init(args=argv, signal_handler_options=SignalHandlerOptions.NO)
    # Also when started with the signals ignored (as a background job).
    for signum in _SIGNALS:
        signal.signal(signum, _interrupt)
    executor = SingleThreadedExecutor()
    node: Optional[FreeMotionNode] = None
    spinner: Optional[_Spinner] = None
    try:
        node = FreeMotionNode()
        executor.add_node(node)
        spinner = _Spinner(executor)
        if not spinner.wait_for(lambda: not node.readiness_problems(), 15.0):
            raise RuntimeError("; ".join(node.readiness_problems()))
        lines, errors = node.preview()
        print("\n".join(lines), flush=True)
        if errors:
            for error in errors:
                print(f"ERROR: {error}", flush=True)
            return 2
        if node.mode == "live" and not node.assume_yes:
            try:
                answer = input("The robot will move. Press Enter to start (q + Enter to quit): ")
            except EOFError:
                answer = "q"  # no one to ask
            if answer.strip().lower().startswith("q"):
                print("not started", flush=True)
                return 0
        if not spinner.wait_for(node.state_is_fresh, 2.0):
            raise RuntimeError("no fresh robot state to start from")
        node.arm()
        while not node.done:
            try:
                spinner.wait_for(lambda: node.done, float("inf"))
            except KeyboardInterrupt as interrupt:
                if node.stop_requested:
                    raise  # a second Ctrl-C: quit at once
                terminated = str(interrupt) == "SIGTERM"
                node.request_stop("terminated" if terminated else "operator_interrupt")
        return 0 if node.termination_reason == "plan_complete" else 1
    except KeyboardInterrupt:
        return 130
    finally:
        # The executor must be stopped before the node closes the recording.
        if spinner is not None:
            spinner.stop()
        if node is not None:
            try:
                node.shutdown()
            finally:
                node.destroy_node()
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["FreeMotionNode", "main"]
