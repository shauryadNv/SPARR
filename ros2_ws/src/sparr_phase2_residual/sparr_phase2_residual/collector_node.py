# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""The Phase 2 collector: Phase 1's node with a residual on the action.

Overrides only action composition and the recording hooks that capture episodes
for the learner; everything else is inherited from :class:`Phase1CollectorNode`.

Safety: in the default shadow mode the commanded action is exactly Phase 1's.
A failed residual evaluation falls back to the Phase 1 action; only
``max_consecutive_failures`` in a row abort the trial.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sparr_phase1_collection.action_pipeline import ActionTrace
from sparr_phase1_collection.collector_node import Phase1CollectorNode
from sparr_phase1_collection.trial_state_machine import TrialState

from .config import (
    TRAINING_CONFIG_FILENAME,
    Phase2Config,
    Phase2ConfigError,
    evaluation_config,
)
from .episode import EpisodeAccumulator, EpisodeError
from .promotion import DemoPromoter
from .observation_spec import ResidualObservationSpec
from .curriculum import Curriculum
from .failure_curriculum import FailureCurriculum
from .interventions import PHASES, InterventionContext, InterventionSupervisor, load_callable
from .residual_policy import ResidualDecision, ResidualOutputStats, ResidualPolicy
from .retry import RetryDecision, RetryPolicy


#: Trial endings that say nothing about whether the policy can do the task.
_NO_VERDICT_REASONS = frozenset(
    {"operator_discarded", "operator_aborted_session", "node_shutdown"}
)

#: Per-step [attempt_index, base raw mean (6), residual (6), executed (6)].
ACTION_TRACE_TOPIC = "/sparr/phase2/action_trace"

#: Returned for no-verdict endings, where the retry policy is not consulted.
_NO_RETRY = RetryDecision(
    repeat=False,
    force_promote=False,
    reason="trial discarded",
    success_rate=None,
    repeats_used=0,
)


class Phase2CollectorNode(Phase1CollectorNode):
    """Phase 1 collection with a learned residual on the composed action."""

    def __init__(self) -> None:
        super().__init__()
        self.declare_parameter("phase2_config_path", "")
        # Fixed-checkpoint evaluation.
        self.declare_parameter("eval_params_path", "")
        self.declare_parameter("eval_stochastic", False)
        # Showcase: cycle through a fixed list of start/socket offsets instead
        # of drawing them. Eval and showcase publish each step's actions for a
        # live view (session.sh showcase-view).
        self.declare_parameter("fixed_conditions_path", "")
        self.declare_parameter("publish_action_trace", False)
        self._phase2 = self._load_phase2_config()
        self._fixed_conditions = self._load_fixed_conditions()
        self._action_trace_publisher = None
        if bool(self.get_parameter("publish_action_trace").value):
            from std_msgs.msg import Float64MultiArray

            self._action_trace_publisher = self.create_publisher(
                Float64MultiArray, ACTION_TRACE_TOPIC, 10
            )
            self.get_logger().info(
                "publishing [attempt, base mean, residual, executed, start offset, "
                f"socket noise] on {ACTION_TRACE_TOPIC}"
            )
        self._residual_failures = 0
        self._residual_decisions = 0
        self._residual_ok = 0
        #: Per-episode (reset in _finish_trial); the counters above are per session.
        self._residual_stats = ResidualOutputStats()
        self._residual: Optional[ResidualPolicy] = None
        #: Base fine-tuning: the Torch base policy's architecture, and the
        #: version of the weights it currently runs (0 = the checkpoint's).
        self._base_arch: Any = None
        self._base_params_version = 0
        self._last_recurrent_out: Optional[np.ndarray] = None
        if self._phase2.finetunes_base:
            spec = self._setup_base_finetune()
        else:
            self._build_residual()
            spec = self._phase2.observation

        # Fed the same records as the HDF5 writer, so online transitions match
        # what demo_export reads back from the file.
        self._episode = EpisodeAccumulator(spec)
        self._last_mean: Optional[np.ndarray] = None
        self._pending_observation = False
        self._client = None
        self._actor_online = None
        self._actor_demo = None
        self._pending_record: Any = None
        self._promoter = (
            DemoPromoter(lengths=list(self._phase2.runtime.promotion_seed_lengths))
            if self._phase2.runtime.promote_episodes
            else None
        )
        self._retry = RetryPolicy(
            enabled=self._phase2.retry.enabled,
            success_rate_threshold=self._phase2.retry.success_rate_threshold,
            window=self._phase2.retry.window,
            max_repeats=self._phase2.retry.max_repeats,
            promote_on_success=self._phase2.retry.promote_on_success,
        )
        self._curriculum = Curriculum(
            enabled=self._phase2.curriculum.enabled,
            levels=self._phase2.curriculum.levels,
            success_rate_threshold=self._phase2.curriculum.success_rate_threshold,
            window=self._phase2.curriculum.window,
            ramps=self._phase2.curriculum.ramps(),
        )
        if self._curriculum.enabled:
            self._apply_curriculum_level()
        #: Randomization steered by recent failure modes (see failure_curriculum/).
        self._failure_curriculum: Optional[FailureCurriculum] = None
        if self._phase2.failure_curriculum.enabled:
            self._setup_failure_curriculum()
        #: Automated interventions: detect, recover, resume (see interventions/).
        self._interventions = self._phase2.interventions
        self._supervisor: Optional[InterventionSupervisor] = None
        #: (intervention index, phase) for the action being composed this tick.
        self._tick_intervention: Optional[tuple[int, str]] = None
        self._good_pose_message: Any = None
        self._good_state_fn: Any = None
        if self._interventions.enabled and (
            self._latency.enabled or self._latency.compose_on_true_pose
        ):
            # A recovery plans from the robot pose in the observation, which
            # latency injection deliberately makes stale; it also sends its
            # own commands, which the inference delay and stale-action
            # discard are not written for.
            raise Phase2ConfigError(
                "latency_injection cannot be combined with interventions.enabled; "
                "turn one of them off"
            )
        if self._interventions.enabled:
            self._setup_interventions()
        self._episodes_sent = 0
        #: Weights received mid-episode, applied at the next boundary.
        self._pending_params: Any = None
        self._connect_learner()

        runtime = self._phase2.runtime
        if self._phase2.finetunes_base:
            self.get_logger().info(
                f"Phase 2 BASE FINE-TUNING (no residual): {self._phase2.describe()}; "
                f"state={spec.state_dim()}-D [{spec.describe()}]"
            )
        else:
            self.get_logger().info(
                f"Phase 2 residual: mode={runtime.mode} "
                f"scale={runtime.action_scale} "
                f"state={self._phase2.observation.state_dim()}-D "
                f"[{self._phase2.observation.describe()}]"
            )
        if self._phase2.retry.enabled:
            self.get_logger().info(self._retry.describe())
        if self._curriculum.enabled:
            self.get_logger().info(self._curriculum.describe())
        if self._failure_curriculum is not None:
            self.get_logger().info(self._failure_curriculum.describe())
        if not runtime.commands_residual and not self._phase2.finetunes_base:
            self.get_logger().info(
                "residual shadow mode: the residual is recorded but never commanded"
            )
        if self._mode == "shadow" and runtime.learner_host:
            self.get_logger().warning(
                f"a learner is configured at {runtime.learner_host} but "
                "execution_mode is 'shadow', so NO transitions will be sent: "
                "Phase 1 marks actions non-training-eligible when no command "
                "reaches the robot. Use 'collect live' to feed the learner; the "
                "residual stays uncommanded as long as residual.runtime.mode is "
                "'shadow'."
            )

    # -- setup -----------------------------------------------------------

    def _load_phase2_config(self) -> Phase2Config:
        configured = str(self.get_parameter("phase2_config_path").value).strip()
        if not configured:
            configured = os.environ.get("SPARR_PHASE2_CONFIG", "")
        if not configured:
            # Default: beside the Phase 1 config.
            candidate = Path(self._config_path).with_name("phase2_live.yaml")
            if not candidate.is_file():
                raise FileNotFoundError(
                    "no Phase 2 configuration: set the phase2_config_path "
                    "parameter, the SPARR_PHASE2_CONFIG environment variable, "
                    f"or place phase2_live.yaml beside {self._config_path}"
                )
            configured = str(candidate)
        config = Phase2Config.load(configured)
        eval_params = str(self.get_parameter("eval_params_path").value).strip()
        if not eval_params:
            return config
        params = Path(eval_params)
        if not params.is_absolute():
            params = Path(self._repository_root) / params
        config, sidecar = evaluation_config(
            config, params, stochastic=bool(self.get_parameter("eval_stochastic").value)
        )
        self.get_logger().warning(
            f"EVALUATION of {params}: residual active, "
            f"{'stochastic' if config.runtime.deterministic is False else 'deterministic'}, "
            "no learner, no promotion, no retry"
        )
        if sidecar is not None:
            self.get_logger().info(f"observation and action_scale from {sidecar}")
        else:
            self.get_logger().warning(
                f"no {TRAINING_CONFIG_FILENAME} beside the params file (a run "
                f"from before it was recorded): using residual.image_keys, "
                f"state_terms and action_scale from {configured} -- they MUST "
                "match what this checkpoint was trained with"
            )
        return config

    def _load_fixed_conditions(self) -> Optional[list[dict[str, Any]]]:
        """The ``fixed_conditions_path`` list, or None to randomize as usual.

        A JSON object whose ``conditions`` entries each give
        ``start_offset_xyz_rpy`` and ``socket_policy_offset_xyz_rpy`` (6 values,
        metres/radians); attempt N runs condition N mod len(conditions).
        """
        raw = str(self.get_parameter("fixed_conditions_path").value).strip()
        if not raw:
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = Path(self._repository_root) / path
        self._fixed_conditions_file = path
        self._fixed_conditions_mtime = path.stat().st_mtime_ns
        conditions = self._read_fixed_conditions(path)
        self.get_logger().warning(
            f"FIXED CONDITIONS from {path}: attempt N runs condition N mod "
            f"{len(conditions)}; the configured randomization is not drawn. "
            "Edits to the file apply from the next trial."
        )
        return conditions

    @staticmethod
    def _read_fixed_conditions(path: Path) -> list[dict[str, Any]]:
        import json

        conditions = json.loads(path.read_text())["conditions"]
        if not conditions:
            raise ValueError(f"{path} lists no conditions")
        for index, condition in enumerate(conditions):
            for key in ("start_offset_xyz_rpy", "socket_policy_offset_xyz_rpy"):
                values = condition.get(key)
                if (not isinstance(values, list) or len(values) != 6
                        or not all(np.isfinite(float(v)) for v in values)):
                    raise ValueError(f"{path}: condition {index} needs a finite 6-value {key}")
        return conditions

    def _reload_fixed_conditions(self) -> None:
        """Pick up edits to the conditions file between trials; keep the old list on errors."""
        path = getattr(self, "_fixed_conditions_file", None)
        if path is None:
            return
        try:
            mtime = path.stat().st_mtime_ns
            if mtime == self._fixed_conditions_mtime:
                return
            conditions = self._read_fixed_conditions(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.get_logger().warning(f"conditions file not reloaded, keeping the old list: {exc}")
            return
        self._fixed_conditions_mtime = mtime
        self._fixed_conditions = conditions
        self.get_logger().warning(f"reloaded {len(conditions)} fixed conditions from {path}")

    def _setup_base_finetune(self) -> Any:
        """Base fine-tuning: no residual; learner weights go into the Torch base policy."""
        from sparr_phase1_collection.checkpoint import load_yaml_mapping

        from .base_agent import base_spec, torch_model_architecture

        _, self._base_arch = torch_model_architecture(
            self._policy, load_yaml_mapping(self._config.policy.agent_yaml)
        )
        runtime = self._phase2.runtime
        if runtime.params_path:
            from .residual_agent import load_actor_params

            self._load_base_params(load_actor_params(runtime.params_path))
            self.get_logger().info(f"base policy weights loaded from {runtime.params_path}")
        if self.has_parameter("eval_params_path") and str(
            self.get_parameter("eval_params_path").value
        ).strip():
            # Evaluation decides mean or sample, as it does for a residual.
            self._deterministic_inference = bool(runtime.deterministic)
        elif self._deterministic_inference:
            self.get_logger().warning(
                "base_finetune with policy.stochastic=false: the policy's mean is "
                "commanded and no trial is training-eligible, so nothing reaches "
                "the learner. Set policy.stochastic: true to fine-tune."
            )
        # The critic sees what the residual's would; the actor, the base policy's input.
        return base_spec(self._phase2.observation, self._base_arch.recurrent_width)

    def _load_base_params(self, params: Any) -> int:
        """Write actor weights into the running Torch base policy."""
        from .base_agent import load_into_torch_model

        load_into_torch_model(self._policy._model, params, self._base_arch)
        self._base_params_version += 1
        return self._base_params_version

    def _build_residual(self) -> None:
        from .residual_agent import load_actor_params, make_residual_agent

        spec: ResidualObservationSpec = self._phase2.observation
        runtime = self._phase2.runtime
        agent = make_residual_agent(spec, seed=runtime.seed)
        if runtime.params_path:
            agent = agent.replace(
                state=agent.state.replace(params=load_actor_params(runtime.params_path))
            )
            self.get_logger().info(f"residual params loaded from {runtime.params_path}")
        elif runtime.commands_residual:
            # An untrained residual may only be commanded with a reachable
            # learner, or it would stay random indefinitely.
            if not (runtime.learner_host and runtime.wait_for_learner):
                raise ValueError(
                    "residual mode is 'active' with no params_path, so the "
                    "residual starts from its initialisation and relies on the "
                    "learner's broadcast. That needs a learner the actor is "
                    "known to have reached: set residual.runtime.learner_host "
                    "and wait_for_learner: true, or point params_path at an "
                    "exported actor_params.pkl."
                )
            self.get_logger().warning(
                "residual is ACTIVE with no params_path: it starts from its "
                "initialisation and commands the robot until the learner's "
                "first parameter broadcast arrives. action_scale="
                f"{runtime.action_scale} bounds how far it can push the base "
                "policy until then."
            )
        self._residual = ResidualPolicy(
            agent,
            spec,
            seed=runtime.seed,
            deterministic=runtime.deterministic,
            action_scale=runtime.action_scale,
        )

    def _connect_learner(self) -> None:
        """Open the actor side of the learner link, if configured; failure is not fatal."""
        runtime = self._phase2.runtime
        if not runtime.learner_host:
            self.get_logger().info(
                "no learner configured (residual.runtime.learner_host is unset); "
                "episodes will be recorded but not sent anywhere"
            )
            return
        try:
            from agentlace.data.data_store import QueuedDataStore

            from .transport import connect_actor_client

            self._actor_online = QueuedDataStore(runtime.actor_queue_capacity)
            self._actor_demo = QueuedDataStore(runtime.actor_queue_capacity)
            self._client = connect_actor_client(
                self._actor_online,
                self._actor_demo,
                host=runtime.learner_host,
                port=runtime.learner_port,
                broadcast_port=runtime.learner_broadcast_port,
                on_params=self._on_new_params,
                wait_for_server=runtime.wait_for_learner,
                timeout_ms=runtime.learner_timeout_ms,
            )
            self.get_logger().info(
                f"connected to learner at {runtime.learner_host}:{runtime.learner_port}"
            )
        except Exception as exc:  # noqa: BLE001 - never block a trial on this
            self._client = None
            self.get_logger().warning(
                f"could not reach the learner ({type(exc).__name__}: {exc}); "
                "continuing without it -- episodes will be recorded only"
            )

    def _extra_root_attrs(self) -> dict[str, Any]:
        """HDF5 root attributes identifying the residual that produced this session."""
        runtime = self._phase2.runtime
        if self._phase2.finetunes_base:
            return {
                "phase2_target": "base_finetune",
                "base_params_path": str(runtime.params_path or ""),
                "critic_image_keys": ",".join(self._phase2.observation.image_keys),
                "critic_state_dim": int(self._phase2.observation.state_dim()),
            }
        return {
            "phase2_target": "residual",
            "residual_mode": str(runtime.mode),
            "residual_params_path": str(runtime.params_path or ""),
            "residual_action_scale": float(runtime.action_scale),
            "residual_deterministic": bool(runtime.deterministic),
            "residual_seed": int(runtime.seed),
            "residual_image_keys": ",".join(self._phase2.observation.image_keys),
            "residual_state_dim": int(self._phase2.observation.state_dim()),
        }

    def _on_new_params(self, params: Any) -> None:
        """Hold learner-published weights until the next episode boundary.

        Keeps each rollout on a single parameter version; the newest push wins.
        """
        if self._residual is None and self._base_arch is None:
            return
        # Called from the transport's thread; the control tick holds this lock.
        lock = getattr(self, "_lock", None) or contextlib.nullcontext()
        with lock:
            self._pending_params = params
            if self._apply_pending_params(reason="no episode in progress"):
                return
        self.get_logger().info(
            "residual parameters received; holding until the episode ends"
        )

    def _episode_in_progress(self) -> bool:
        """True once a rollout has recorded anything the learner will see."""
        episode = getattr(self, "_episode", None)
        if episode is not None and episode.states:
            return True
        machine = getattr(self, "_state_machine", None)
        # A rollout's first observation is held until its action arrives.
        return machine is not None and machine.state in {
            TrialState.RUNNING, TrialState.HOLDING
        }

    def _apply_pending_params(self, *, reason: str) -> bool:
        """Swap in buffered weights if it is safe to. Returns whether it did."""
        if self._pending_params is None:
            return False
        if self._residual is None and self._base_arch is None:
            return False
        if self._episode_in_progress():
            return False
        params, self._pending_params = self._pending_params, None
        try:
            if self._base_arch is not None:
                version = self._load_base_params(params)
                what = "base policy weights"
            else:
                version = self._residual.update_params(params)
                what = "residual parameters"
            self.get_logger().info(f"{what} updated (version {version}; {reason})")
            return True
        except Exception as exc:  # noqa: BLE001 - a bad push must not kill the loop
            self.get_logger().error(
                f"rejected learner parameters ({type(exc).__name__}: {exc}); "
                "continuing on the previous ones"
            )
            return False

    def _begin_rollout(self, now: int) -> tuple[bool, str]:
        # Before the policy's first step, so a rollout runs on one weight version.
        self._apply_pending_params(reason="rollout start")
        return super()._begin_rollout(now)

    # -- failure curriculum --------------------------------------------------

    def _setup_failure_curriculum(self) -> None:
        from .interventions import TaskGeometry

        config = self._phase2.failure_curriculum
        planner = None
        if config.planner.startswith("python:"):
            planner = load_callable(config.planner)
        self._failure_curriculum = FailureCurriculum(
            config,
            geometry=TaskGeometry(self._observation_config.eef_offset_flange,
                                  self._observation_config.socket_keypoint_offset),
            planner=planner,
            log=self.get_logger().info,
        )

    def _sample_targets(self) -> Any:
        """Phase 1's draw for baseline trials; the experiment's draw otherwise."""
        if getattr(self, "_fixed_conditions", None):
            self._reload_fixed_conditions()
        conditions = getattr(self, "_fixed_conditions", None)
        if conditions:
            from sparr_phase1_collection.trial_state_machine import SampledPoseOffset

            condition = conditions[int(self._attempt_index) % len(conditions)]
            return self._randomizer.targets_from_offsets(
                self._attempt_index,
                self._nominal_reset_flange,
                self._exact_socket_root,
                start_offset=SampledPoseOffset(
                    *(float(v) for v in condition["start_offset_xyz_rpy"])
                ),
                socket_offset=SampledPoseOffset(
                    *(float(v) for v in condition["socket_policy_offset_xyz_rpy"])
                ),
            )
        curriculum = getattr(self, "_failure_curriculum", None)
        if curriculum is None:
            return super()._sample_targets()
        assignment = curriculum.assign(
            int(self._attempt_index),
            self._randomizer.start_noise,
            self._randomizer.socket_policy_noise,
        )
        if assignment.start_offset is None:
            return super()._sample_targets()
        from sparr_phase1_collection.trial_state_machine import SampledPoseOffset

        self.get_logger().info(
            f"failure curriculum: attempt {self._attempt_index} runs {assignment.experiment}"
        )
        return self._randomizer.targets_from_offsets(
            self._attempt_index,
            self._nominal_reset_flange,
            self._exact_socket_root,
            start_offset=SampledPoseOffset(*(float(v) for v in assignment.start_offset)),
            socket_offset=SampledPoseOffset(*(float(v) for v in assignment.socket_offset)),
        )

    def _finish_failure_curriculum(self, *, accepted: bool, termination_reason: str) -> None:
        """Classify the trial that ended and let the curriculum re-plan."""
        curriculum = self._failure_curriculum
        targets = self._targets
        if (self._rejected_before_rollout or termination_reason in _NO_VERDICT_REASONS
                or targets is None):
            curriculum.discard()
            return

        def offset(value: Any) -> list[float]:
            return [value.x_m, value.y_m, value.z_m, value.roll_rad, value.pitch_rad,
                    value.yaw_rad]

        outcome = curriculum.finish(
            succeeded=bool(accepted) and not self._needed_intervention(),
            termination_reason=termination_reason,
            start_offset=offset(targets.start_offset),
            socket_offset=offset(targets.socket_policy_offset),
            # A replay's conditions were chosen because they failed.
            counted=int(self._attempt_repeat_index) == 0,
        )
        if outcome is not None and outcome.mode != "success":
            self.get_logger().info(
                f"failure curriculum: attempt {outcome.index} ({outcome.experiment}) "
                f"failed: {outcome.mode} {dict(outcome.detail)}"
            )

    # -- automated interventions -------------------------------------------

    def _setup_interventions(self) -> None:
        import datetime

        from geometry_msgs.msg import PoseStamped
        from std_srvs.srv import Trigger

        from .interventions import InterventionLibrary, TaskGeometry

        config = self._interventions
        if config.good_state.startswith("python:"):
            self._good_state_fn = load_callable(config.good_state)
        library = None
        if config.library_path:
            path = Path(config.library_path)
            if not path.is_absolute():
                path = Path(self._repository_root) / path
            library = InterventionLibrary.load(path)
        started = datetime.datetime.now(datetime.timezone.utc)
        self._supervisor = InterventionSupervisor(
            config,
            geometry=TaskGeometry(self._observation_config.eef_offset_flange,
                                  self._observation_config.socket_keypoint_offset),
            position_scale=self._action_config.position_scale_array,
            orientation_scale=self._action_config.orientation_scale_array,
            action_clip=self._action_config.action_clip,
            control_rate_hz=self._config.policy.control_rate_hz,
            library=library,
            good_state=self._good_pose,
            level=self._level_about_tool_tip,
            run_name=f"online:{started:%Y%m%dT%H%M%SZ}",
            seed=self._phase2.runtime.seed,
            log=self.get_logger().warning,
        )
        self.create_service(
            Trigger, "~/request_intervention", self._request_intervention_service
        )
        if config.good_state == "topic":
            self.create_subscription(
                PoseStamped, config.good_state_topic, self._on_good_pose, 10
            )
        self.get_logger().info(self._supervisor.describe())

    def request_intervention(self, reason: str = "external request") -> bool:
        """Ask for a recovery at the next control tick. Returns whether it was taken."""
        lock = getattr(self, "_lock", None) or contextlib.nullcontext()
        with lock:
            if self._supervisor is None:
                return False
            if self._state_machine.state not in {TrialState.RUNNING, TrialState.HOLDING}:
                return False
            return self._supervisor.request(reason)

    def _request_intervention_service(self, _request: Any, response: Any) -> Any:
        taken = self.request_intervention("external request")
        response.success = bool(taken)
        supervisor = self._supervisor
        if taken:
            response.message = "intervention requested; recovery starts next tick"
        elif supervisor is not None and supervisor.active:
            response.message = "a recovery is already running"
        elif supervisor is not None and supervisor.count >= self._interventions.max_per_trial:
            response.message = (
                f"already {supervisor.count} intervention(s) this trial "
                f"(max_per_trial {self._interventions.max_per_trial})"
            )
        else:
            response.message = "no rollout is running"
        return response

    def _on_good_pose(self, message: Any) -> None:
        from sparr_phase1_collection.pose_math import Pose

        p, q = message.pose.position, message.pose.orientation
        try:
            self._good_pose_message = Pose.from_vector([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        except Exception as exc:  # noqa: BLE001 - a bad message must not stop a trial
            self.get_logger().warning(f"ignored an invalid good pose: {exc}")

    def _intervention_context(self, bundle: Any) -> InterventionContext:
        supervisor = self._supervisor
        return InterventionContext(
            step=int(self._trial_action_count),
            record=bundle.record,
            flange_pose=bundle.snapshot.anchor_pose,
            tcp_pose=bundle.snapshot.tcp_pose,
            targets=self._targets,
            interventions_so_far=int(supervisor.count if supervisor else 0),
        )

    def _good_pose(self, context: InterventionContext) -> Any:
        """The configured (non-library) flange pose to recover to."""
        from sparr_phase1_collection.pose_math import Pose, tcp_to_flange_pose

        config = self._interventions
        if config.good_state == "topic":
            pose = self._good_pose_message
            if pose is None:
                self.get_logger().warning(
                    f"no good pose received on {config.good_state_topic}; "
                    "recovering to the trial's start pose instead"
                )
                return self._targets.randomized_start
        elif self._good_state_fn is not None:
            value = self._good_state_fn(context)
            pose = value if isinstance(value, Pose) else Pose.from_vector(value)
        else:
            return self._targets.randomized_start
        if config.good_state_frame == "tcp":
            pose = tcp_to_flange_pose(pose, self._flange_to_tcp)
        return pose

    def _finish_recovery(self) -> None:
        self._success_hold_steps = 0
        if self._interventions.reset_policy_on_resume:
            # The next tick's inference starts afresh from the good state.
            self._policy.reset()
        self.get_logger().info(
            f"recovery {self._supervisor.count} done; "
            + ("the base policy (stochastic, no residual) drives the rest of the trial"
               if self._interventions.resume_policy == "base_stochastic"
               else "the policy resumes")
        )

    def _base_only_trace(self, sample: Any, bundle: Any) -> ActionTrace:
        """After a recovery with resume_policy base_stochastic: the base policy's
        stochastic sample alone, no residual, recorded as intervention phase "base"."""
        from sparr_phase1_collection.action_pipeline import build_action_trace

        self._tick_intervention = (self._supervisor.index, "base")
        return build_action_trace(
            raw_mean=sample.raw_mean,
            raw_sample=sample.raw_sample,
            observed_flange_pose=self._composition_pose(bundle),
            flange_to_tcp=self._flange_to_tcp,
            config=self._action_config,
            deterministic=False,
        )

    def _intervention_trace(self, sample: Any, bundle: Any) -> Optional[ActionTrace]:
        """This tick's recovery command, or None to let the policy act."""
        self._tick_intervention = None
        supervisor = self._supervisor
        started = not supervisor.active
        step = supervisor.step(self._intervention_context(bundle),
                               success_pending=self._post_success_remaining is not None)
        if step is None:
            return None
        if getattr(self, "_failure_curriculum", None) is not None:
            # The policy's part of the trial ends here; the rest is the recovery's.
            self._failure_curriculum.pause()
        if started:
            self._success_hold_steps = 0
        from sparr_phase1_collection.action_pipeline import build_action_trace

        self._tick_intervention = (supervisor.index, step.phase)
        # Time spent recovering does not count toward the rollout timeout.
        self._rollout_start_ns += int(1.0e9 / self._config.policy.control_rate_hz)
        mean = np.asarray(sample.raw_mean, np.float64).reshape(-1)
        trace = build_action_trace(
            raw_mean=sample.raw_mean,
            raw_sample=sample.raw_sample,
            observed_flange_pose=bundle.snapshot.anchor_pose,
            flange_to_tcp=self._flange_to_tcp,
            config=self._action_config,
            deterministic=self._deterministic_inference,
            # Expressed as an override of the base action, so the commanded
            # action is exactly the recovery action.
            residual=step.action - mean,
            residual_params_version=-1,
        )
        if step.done:
            self._finish_recovery()
        return trace

    def _evaluate_success(self, bundle: Any) -> Any:
        result = super()._evaluate_success(bundle)
        supervisor = getattr(self, "_supervisor", None)
        if supervisor is not None and result.succeeded and not supervisor.allows_success():
            # Passing through the success box while retracting is not a success;
            # a method that inserts (replay, waypoints, agent) may succeed.
            return replace(result, succeeded=False)
        return result

    def _lateral_offset_m(self, bundle: Any) -> Optional[float]:
        # The runaway guard stays off while a recovery moves the tool.
        supervisor = getattr(self, "_supervisor", None)
        if supervisor is not None and supervisor.active:
            return None
        return super()._lateral_offset_m(bundle)

    def _sync_trial_attrs(self) -> dict[str, Any]:
        attrs = super()._sync_trial_attrs()
        if self._interventions_enabled:
            attrs.update(self._supervisor.trial_attrs())
        if getattr(self, "_failure_curriculum", None) is not None:
            attrs.update(self._failure_curriculum.end_attrs())
        return attrs

    @property
    def _interventions_enabled(self) -> bool:
        return getattr(self, "_supervisor", None) is not None

    def _needed_intervention(self) -> bool:
        return self._interventions_enabled and self._supervisor.count > 0

    def shutdown(self) -> Optional[Path]:
        result = super().shutdown()
        if self._interventions_enabled:
            self._supervisor.close()
        return result

    def _compose_action(self, sample: Any, bundle: Any) -> ActionTrace:
        trace = self._compose_residual_action(sample, bundle)
        if getattr(self, "_action_trace_publisher", None) is not None:
            self._publish_action_trace(trace)
        return trace

    def _publish_action_trace(self, trace: ActionTrace) -> None:
        from std_msgs.msg import Float64MultiArray

        residual = (
            np.asarray(trace.requested_residual, dtype=np.float64)
            if trace.requested_residual is not None and trace.residual_applied
            else np.zeros(6)
        )
        # The trial's start offset and socket noise ride along, so a viewer
        # can show them for randomized draws too (zeros if not drawn yet).
        targets = getattr(self, "_targets", None)
        offsets = (
            [
                float(getattr(offset, name))
                for offset in (targets.start_offset, targets.socket_policy_offset)
                for name in ("x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad")
            ]
            if targets is not None
            else [0.0] * 12
        )
        message = Float64MultiArray()
        message.data = [float(self._attempt_index)] + [
            float(v)
            for v in np.concatenate([
                np.asarray(trace.raw_mean, dtype=np.float64).reshape(6),
                residual.reshape(6),
                np.asarray(trace.effective_software_action, dtype=np.float64).reshape(6),
            ])
        ] + offsets
        self._action_trace_publisher.publish(message)

    def _compose_residual_action(self, sample: Any, bundle: Any) -> ActionTrace:
        if self._interventions_enabled:
            trace = self._intervention_trace(sample, bundle)
            if trace is not None:
                return trace
            if self._supervisor.base_in_control:
                return self._base_only_trace(sample, bundle)
        decision = self._evaluate_residual(sample, bundle)

        if decision is None or not decision.ok:
            # Fall back to Phase 1's composition, recorded as base-only.
            return super()._compose_action(sample, bundle)

        if self._phase2.runtime.commands_residual:
            from sparr_phase1_collection.action_pipeline import build_action_trace

            return build_action_trace(
                raw_mean=sample.raw_mean,
                raw_sample=sample.raw_sample,
                observed_flange_pose=self._composition_pose(bundle),
                flange_to_tcp=self._flange_to_tcp,
                config=self._action_config,
                deterministic=self._deterministic_inference,
                residual=decision.residual,
                residual_params_version=decision.params_version,
            )

        # Shadow: command Phase 1's action, record the requested residual.
        return replace(
            super()._compose_action(sample, bundle),
            requested_residual=np.asarray(decision.residual, dtype=np.float64),
            residual_applied=False,
            residual_params_version=decision.params_version,
        )

    def _evaluate_residual(self, sample: Any, bundle: Any) -> Optional[ResidualDecision]:
        if self._residual is None:
            return None
        try:
            terms = self._residual_terms(sample, bundle)
            images = self._residual_images(bundle)
        except Exception as exc:  # noqa: BLE001 - never break the tick
            self._note_residual_failure(f"observation unavailable: {exc}")
            return None

        decision = self._residual.evaluate(terms=terms, images=images)
        self._residual_decisions += 1
        if decision.ok:
            self._residual_ok += 1
            self._residual_failures = 0
            # Raw (unscaled) output, tracked in shadow mode too.
            self._residual_stats.observe(decision.raw_residual)
        else:
            self._note_residual_failure(decision.error)
        return decision

    def _note_residual_failure(self, reason: str) -> None:
        self._residual_failures += 1
        limit = self._phase2.runtime.max_consecutive_failures
        if self._residual_failures == 1 or self._residual_failures % 10 == 0:
            self.get_logger().warning(
                f"residual evaluation failed ({self._residual_failures}/{limit}): {reason}"
            )
        if self._residual_failures >= limit:
            self._reject_trial(
                f"residual_unavailable_for_{self._residual_failures}_steps", 0
            )

    #: Record paths of each state term; must match the HDF5 paths ``demo_export`` reads.
    _TERM_SOURCES = {
        "flange_pose": ("robot", "flange_pose_world_xyzw"),
        "wrench": ("robot", "ext_wrench_tcp"),
        "socket_pose": ("task", "socket_root_exact_world_xyzw"),
    }

    def _residual_terms(self, sample: Any, bundle: Any) -> dict[str, np.ndarray]:
        """The residual's state terms, read from the record being written.

        Uses recorded values rather than the snapshot so offline replay sees the
        identical vector.
        """
        record = bundle.record
        terms: dict[str, np.ndarray] = {}
        for name, _ in self._phase2.observation.terms():
            if name == "base_mean":
                # demo_export reads this from the action row aligned to this observation.
                terms[name] = np.asarray(sample.raw_mean, dtype=np.float64).reshape(-1)
                continue
            group, key = self._TERM_SOURCES[name]
            value = np.asarray(record[group][key], dtype=np.float64)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"recorded {group}/{key} is not finite")
            terms[name] = value
        return terms

    def _residual_images(self, bundle: Any) -> dict[str, np.ndarray]:
        """The same cropped frames the recorder stores for this step."""
        cameras = bundle.record["camera"]
        frames: dict[str, np.ndarray] = {}
        for key in self._phase2.observation.image_keys:
            if key not in cameras:
                raise KeyError(f"no synchronized frame for camera {key!r}")
            frames[key] = np.asarray(cameras[key]["rgb"])
        return frames

    def _append_observation(self, record: Any) -> None:
        super()._append_observation(record)
        if self._interventions_enabled:
            self._supervisor.observe(record)
        if getattr(self, "_failure_curriculum", None) is not None:
            self._failure_curriculum.observe(record)
        # An observation still pending got no action: it was the terminal one
        # of a cut-short step, so it keeps the previous step's mean.
        self._flush_pending_observation()
        # Held until its own step's action arrives: the base mean that belongs
        # with an observation comes from the inference that follows it, which
        # is also the mean the residual saw (demo_export aligns them the same way).
        self._pending_record = record
        self._pending_observation = True

    def _flush_pending_observation(self) -> None:
        """Capture a held observation that no action followed, with the last mean."""
        if not self._pending_observation:
            return
        self._pending_observation = False
        if self._last_mean is not None:
            # Base fine-tuning: the LSTM state after the last step.
            self._capture_observation(
                self._pending_record, self._last_mean, recurrent=self._last_recurrent_out
            )

    def _append_action(self, record: Any) -> None:
        step_info = None
        if self._interventions_enabled:
            # On every row once enabled, so the HDF5 columns stay aligned.
            index, phase = self._tick_intervention or (-1, "policy")
            extra = record["labels"].setdefault("extra", {})
            extra["intervention"] = bool(self._tick_intervention is not None)
            extra["intervention_phase"] = np.int8(PHASES[phase])
            extra["intervention_index"] = np.int16(index)
            step_info = {"intervention": self._tick_intervention is not None}
            if self._tick_intervention is not None:
                step_info.update(intervention_phase=phase, intervention_index=int(index))
            self._supervisor.command(
                record["action"]["effective_software_flange_target_world_xyzw"]
            )
        super()._append_action(record)
        mean = np.asarray(record["policy"]["mu_raw_normalized"], np.float64)

        # Realized post-clip residual, as in demo_export. NaN marks a
        # non-training-eligible step.
        label = np.asarray(
            record["labels"]["residual_effective_software_action_minus_raw_mean"],
            np.float64,
        )
        self._last_mean = mean
        policy = record["policy"]
        recurrent_in = None
        if self._base_arch is not None:
            from .base_agent import recurrent_vector

            recurrent_in = recurrent_vector(
                policy["recurrent_hidden_in"], policy["recurrent_cell_in"]
            )
            self._last_recurrent_out = recurrent_vector(
                policy["recurrent_hidden_out"], policy["recurrent_cell_out"]
            )
        if not self._pending_observation:
            return
        self._pending_observation = False
        if not np.all(np.isfinite(label)):
            # Drop the paired observation to keep N observations == M actions + 1.
            return
        self._capture_observation(self._pending_record, mean, recurrent=recurrent_in)
        if not self._episode.states:
            return  # the capture failed and reset the episode
        effective = record["action"]["effective_software_action_normalized"]
        if self._base_arch is not None:
            # The base policy's own action, before the robot clipped it (see
            # base_agent); the mean when it, not a sample, was commanded; the
            # commanded action itself during a recovery.
            if step_info is not None and step_info["intervention"]:
                action = effective
            elif self._deterministic_inference:
                action = policy["mu_raw_normalized"]
            else:
                action = policy["sample_raw_normalized"]
            self._episode.act(action, effective=effective, info=step_info)
            return
        self._episode.act(label, effective=effective, info=step_info)

    def _capture_observation(
        self, record: Any, mean: np.ndarray, *, recurrent: Optional[np.ndarray] = None
    ) -> None:
        """``recurrent`` (base fine-tuning) is the base policy's LSTM state going
        into this observation's step; with the policy input it is the actor's input."""
        try:
            extra = None
            if recurrent is not None:
                from .base_agent import ACTOR_KEY, POLICY_INPUT_WIDTH

                policy_input = np.asarray(record["policy"]["input"], np.float32).reshape(-1)
                if policy_input.shape != (POLICY_INPUT_WIDTH,):
                    raise ValueError(f"policy input has shape {policy_input.shape}")
                extra = {ACTOR_KEY: np.concatenate([policy_input, recurrent])}
            self._episode.observe(record, mean, extra=extra)
        except Exception as exc:  # noqa: BLE001 - recording must not stop a trial
            self.get_logger().warning(
                f"could not capture an observation for training "
                f"({type(exc).__name__}: {exc}); this episode will be dropped"
            )
            self._episode.reset()

    def _finish_trial(self, *, accepted: bool, **kwargs: Any) -> Any:
        # Order matters: retry affects promotion, and Phase 1's _finish_trial
        # reads _repeat_targets and resets trial state.
        if self._interventions_enabled:
            self._supervisor.end_trial(int(self._trial_action_count))
        if getattr(self, "_failure_curriculum", None) is not None:
            self._finish_failure_curriculum(
                accepted=accepted, termination_reason=str(kwargs.get("termination_reason", "")))
        # Decided now: Phase 1's _finish_trial below moves the attempt index on.
        gate_counted = self._counts_for_intervention_gate(
            str(kwargs.get("termination_reason", "")))
        decision = self._decide_retry(accepted=accepted, **kwargs)
        self._ship_episode(accepted=accepted, force_promote=decision.force_promote)
        self._last_mean = None
        self._last_recurrent_out = None
        self._pending_observation = False
        self._residual_stats.reset()
        trial = f"attempt_{getattr(self, '_attempt_index', '?')}"
        # Phase 1 writes the trial attributes (intervention count and log).
        result = super()._finish_trial(accepted=accepted, **kwargs)
        if self._interventions_enabled:
            was_open = self._supervisor.gate_open
            note = self._supervisor.next_trial(accepted=bool(accepted), trial=trial,
                                               counted=gate_counted)
            if note:
                self.get_logger().info(f"intervention library: {trial} {note}")
            if not self._supervisor.gate_open:
                self.get_logger().info(self._supervisor.gate_line())
            elif not was_open:
                self.get_logger().warning("interventions: success-rate gate reached; "
                                          "automatic recoveries are on from the next trial")
            self._tick_intervention = None
        return result

    def _counts_for_intervention_gate(self, termination_reason: str) -> bool:
        """Whether the trial ending now measures the policy for the interventions'
        success-rate gate: it has a verdict, and is neither a retry replay (its
        conditions were chosen because they failed) nor a trial the failure
        curriculum steered into a hard region -- the trials the retry gate counts."""
        if (getattr(self, "_rejected_before_rollout", False)
                or termination_reason in _NO_VERDICT_REASONS):
            return False
        if int(getattr(self, "_attempt_repeat_index", 0)) != 0:
            return False
        failure_curriculum = getattr(self, "_failure_curriculum", None)
        return failure_curriculum is None or (
            failure_curriculum.last is not None and failure_curriculum.last.baseline)

    def _ship_episode(self, *, accepted: bool, force_promote: bool = False) -> None:
        """Send the finished episode to the learner; promoted episodes go on both streams."""
        self._flush_pending_observation()
        length = self._episode.steps
        if length == 0:
            if self._mode == "shadow":
                self.get_logger().warning(
                    "no transitions to send: execution_mode is 'shadow', so no "
                    "command reached the robot and every action is marked "
                    "non-training-eligible. The residual's own shadow mode is a "
                    "SEPARATE setting (residual.runtime.mode) and is what you "
                    "want for a safe run: collect live with the residual in "
                    "shadow drives the robot with the base policy exactly as "
                    "Phase 1 does, while recording the residual without applying it."
                )
            else:
                self.get_logger().warning(
                    "no transitions to send: the episode had no training-eligible "
                    "steps. Check labels/command_valid in the recording."
                )
            self._episode.reset()
            return
        recovered = self._needed_intervention()
        exclude = self._learner_exclusion() if recovered else None
        try:
            if exclude is not None and any(exclude(s) for s in self._episode.step_infos):
                # Leave those steps out: the runs around them become episodes.
                segments = self._episode.finish_segments(
                    accepted=accepted, exclude=exclude,
                    info={"trial": self._episode_label()},
                )
                transitions = [t for segment in segments for t in segment]
                if not transitions:
                    raise EpisodeError("no usable segment around the recovery")
            else:
                transitions = self._episode.finish(
                    accepted=accepted,
                    info={"trial": self._episode_label()},
                )
        except EpisodeError as exc:
            self.get_logger().warning(f"episode not usable for training: {exc}")
            self._episode.reset()
            return

        promoted = (
            accepted
            and (not recovered or self._interventions.promote_recovered)
            and self._should_promote(len(transitions), force=force_promote)
        )
        # HIL-SERL: intervention transitions also go to the demo buffer.
        routing = self._interventions.demo_buffer if recovered else "never"
        intervention_demos = not promoted and (
            routing == "always" or (routing == "success" and accepted))
        demos = 0
        if self._actor_online is not None:
            for transition in transitions:
                self._actor_online.insert(transition)
                if promoted or (intervention_demos and transition["infos"].get("intervention")):
                    self._actor_demo.insert(transition)
                    demos += 1
        self._episode.reset()
        self._apply_pending_params(reason="episode boundary")

        if self._client is None:
            self.get_logger().info(
                f"episode complete: {len(transitions)} transitions "
                f"(from {length} steps), not sent -- no learner connected"
                f"{self._residual_summary_text()}"
            )
            return
        try:
            self._client.update()
            self._episodes_sent += 1
            self.get_logger().info(
                f"sent {len(transitions)} transitions to the learner"
                f"{' (promoted to demonstrations)' if promoted else ''}"
                f"{f' ({demos} intervention steps also as demonstrations)' if demos and not promoted else ''}"
                f"{self._residual_summary_text()}"
            )
            self._client.request(
                "send-stats",
                {
                    "succeed": bool(accepted),
                    "length": len(transitions),
                    "promoted": bool(promoted),
                    **({"interventions": int(self._supervisor.count),
                        "intervention_assisted": bool(self._supervisor.assisted)}
                       if self._interventions_enabled else {}),
                    **self._residual_payload(),
                },
            )
        except Exception as exc:  # noqa: BLE001 - a dead learner must not stop us
            self.get_logger().warning(
                f"could not reach the learner ({type(exc).__name__}: {exc}); "
                "the episode is still recorded to HDF5"
            )

    def _learner_exclusion(self) -> Optional[Any]:
        """Which steps of a recovered episode the learner must not get, or None."""
        config = self._interventions
        if not config.send_to_learner:
            return lambda info: bool((info or {}).get("intervention"))
        phases = frozenset(config.learner_exclude_phases)
        if not phases:
            return None
        return lambda info: (info or {}).get("intervention_phase") in phases

    def _decide_retry(self, *, accepted: bool, **kwargs: Any) -> Any:
        """Ask the retry policy what to do, and arm Phase 1 to replay if so.

        ``_repeat_targets`` makes the next attempt reuse this trial's socket
        offset and start verbatim, bypassing the sampler.
        """
        # Rejected before its rollout: the same attempt runs again, so leave the
        # retry state (including an armed replay) exactly as it is.
        if self._rejected_before_rollout:
            return _NO_RETRY
        # No-verdict endings neither move the success window nor consume a repeat.
        if str(kwargs.get("termination_reason", "")) in _NO_VERDICT_REASONS:
            self._retry.abandon()
            self._repeat_targets = None
            return _NO_RETRY

        # Both measure the policy: a trial that needed an intervention is not
        # one of its successes, even if the recovery got the plug in.
        succeeded = bool(accepted) and not self._needed_intervention()
        # A replay is not an independent sample of the current level -- its
        # conditions were chosen because they failed -- so it must not move the
        # curriculum's window any more than it moves the retry policy's.
        # Nor does a trial the failure curriculum steered into a hard region:
        # only its baseline trials sample the nominal distribution, for the
        # level's success rate and the retry gate's alike. (A steered trial
        # that fails may still be replayed.)
        failure_curriculum = getattr(self, "_failure_curriculum", None)
        steered = failure_curriculum is not None and not (
            failure_curriculum.last is not None and failure_curriculum.last.baseline)
        if self._curriculum.enabled and not self._retry.replaying and not steered:
            moved = self._curriculum.consider(succeeded=succeeded)
            if moved.advanced:
                self._apply_curriculum_level()
                self.get_logger().warning(f"curriculum: {moved}")

        decision = self._retry.consider(succeeded=succeeded, counted=not steered)
        if decision.repeat and self._targets is not None:
            self._repeat_targets = self._targets
            self.get_logger().info(f"retry: {decision}")
        else:
            if decision.force_promote or self._repeat_targets is not None:
                self.get_logger().info(f"retry: {decision}")
            self._repeat_targets = None
        return decision

    def _residual_payload(self) -> dict[str, Any]:
        """Residual statistics for the learner's episode log; none when fine-tuning the base."""
        if self._residual is None:
            return {}
        return {
            "residual_ok_fraction": (
                self._residual_ok / self._residual_decisions
                if self._residual_decisions
                else 0.0
            ),
            **self._residual_stats.summary(action_scale=self._phase2.runtime.action_scale),
        }

    def _apply_curriculum_level(self) -> None:
        """Push the current level's half-ranges into Phase 1's randomizer."""
        from dataclasses import replace as _replace

        values = self._curriculum.values()
        start = self._randomizer.start_noise
        socket = self._randomizer.socket_policy_noise
        if "start_xy_half_range_m" in values:
            half = float(values["start_xy_half_range_m"])
            start = _replace(start, xy_half_range_m=(half, half))
        if "socket_obs_xy_half_range_m" in values:
            half = float(values["socket_obs_xy_half_range_m"])
            socket = _replace(socket, xy_half_range_m=(half, half))
        self._randomizer.retune(start_noise=start, socket_policy_noise=socket)

    def _extra_trial_attrs(self) -> dict[str, Any]:
        """Curriculum state recorded on every trial.

        Not optional. metadata/collection_config is written once at startup, so
        with a curriculum running it describes the ranges the session STARTED
        with, not the ones any given trial ran at -- and every analysis tool
        reads its ranges from there. Without these attributes a curriculum
        session's recording would quietly misreport its own randomization.
        """
        attrs: dict[str, Any] = {}
        conditions = getattr(self, "_fixed_conditions", None)
        if conditions:
            index = int(self._attempt_index) % len(conditions)
            attrs.update({
                "fixed_condition_index": index,
                "fixed_condition_id": str(conditions[index].get("id", index)),
                "fixed_condition_pass": int(self._attempt_index) // len(conditions),
                "fixed_condition_count": len(conditions),
            })
        if getattr(self, "_failure_curriculum", None) is not None:
            attrs.update(self._failure_curriculum.start_attrs())
        if not self._curriculum.enabled:
            return attrs
        values = self._curriculum.values()
        attrs.update({
            "curriculum_level": int(self._curriculum.level),
            "curriculum_levels": int(self._curriculum.levels),
        })
        for name, value in values.items():
            attrs[f"curriculum_{name}"] = float(value)
        attrs["active_start_xy_half_range_m"] = list(
            self._randomizer.start_noise.xy_half_range_m
        )
        attrs["active_socket_obs_xy_half_range_m"] = list(
            self._randomizer.socket_policy_noise.xy_half_range_m
        )
        return attrs

    def _residual_summary_text(self) -> str:
        """One-line residual summary for the episode log, "" when there is none."""
        summary = self._residual_stats.summary(
            action_scale=self._phase2.runtime.action_scale
        )
        if not summary:
            return ""
        return (
            f"  |  residual |mean| {summary['residual_abs_mean']:.4f} raw / "
            f"{summary['residual_abs_mean_scaled']:.4f} scaled, "
            f"max {summary['residual_max_abs']:.3f}, "
            f"saturation {summary['residual_saturation']:.1%}"
        )

    def _should_promote(self, length: int, *, force: bool = False) -> bool:
        """Running-median promotion; ``force`` skips the length criterion."""
        if self._promoter is None:
            return False
        return self._promoter.consider(
            [{"rewards": 1.0, "dones": True}] * length, succeeded=True, force=force
        ).promoted

    def _episode_label(self) -> str:
        return f"{self.get_name()}#{self._episodes_sent}"


__all__ = ["Phase2CollectorNode"]
