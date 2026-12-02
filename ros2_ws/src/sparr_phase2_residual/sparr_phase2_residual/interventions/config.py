"""``interventions`` in phase2_live.yaml: validated once, at load time."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Optional

#: Built-in detectors; ``python:module:function`` adds your own.
DETECTORS = ("service", "contact_force", "stall", "predictor")
#: Built-in recovery methods.
METHODS = ("retract_resume", "replay", "waypoints", "agent")
#: Where ``retract_resume`` recovers to; ``python:module:function`` adds your own.
GOOD_STATES = ("start_pose", "topic", "library")
#: Which episodes' intervention steps also go to the learner's demo buffer.
DEMO_BUFFER = ("never", "success", "always")
#: Which runs' successful trajectories may serve as good states / templates.
GOOD_STATE_SOURCES = ("any", "phase1")
#: What drives the robot after a recovery hands back control.
RESUME_POLICIES = ("residual", "base_stochastic")
#: Agent planners; ``python:module:function`` adds your own.
AGENT_BACKENDS = ("heuristic", "claude")
AGENT_EFFORTS = ("low", "medium", "high", "xhigh", "max")


class InterventionError(ValueError):
    """Raised for an unusable intervention config."""


def _plugin(value: str) -> bool:
    return value.startswith("python:") and value.count(":") == 2


def _names(value: Any, key: str) -> tuple[str, ...]:
    """A string or a list of strings, as a tuple."""
    if isinstance(value, str):
        return (value,)
    try:
        names = tuple(str(v) for v in value)
    except TypeError as exc:
        raise InterventionError(f"interventions.{key} must be a string or a list") from exc
    return names


def _reject_unknown(cls: type, values: dict[str, Any], where: str) -> None:
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise InterventionError(f"unknown key(s) under '{where}': {sorted(unknown)}")


@dataclass(frozen=True)
class AgentConfig:
    """``interventions.agent``: the planner behind ``method: agent``."""

    #: heuristic: local, deterministic (search around the hole centre).
    #: claude: asks Claude for each plan -- sends the state and a library
    #: summary to the Anthropic API, so it is opt-in. python:module:function:
    #: your own ``func(request) -> plan dict``.
    backend: str = "heuristic"
    #: Plans per intervention (the first, then one per failed attempt).
    max_plans: int = 4
    #: heuristic: spacing of the search pattern around the hole centre.
    search_step_m: float = 0.001
    #: Plans are rejected that go further than this from the hole centre.
    max_offset_m: float = 0.006
    max_waypoints: int = 8
    #: The arm holds while a plan is computed; after this, the heuristic plans.
    plan_timeout_s: float = 30.0
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    #: Successful trajectories summarized for the planner.
    trajectories: int = 3

    def __post_init__(self) -> None:
        if not (self.backend in AGENT_BACKENDS or _plugin(self.backend)):
            raise InterventionError(
                "interventions.agent.backend must be heuristic, claude or python:module:function"
            )
        if self.effort not in AGENT_EFFORTS:
            raise InterventionError(f"interventions.agent.effort must be one of {AGENT_EFFORTS}")
        for name in ("max_plans", "max_waypoints", "max_tokens", "trajectories"):
            if int(getattr(self, name)) < 1:
                raise InterventionError(f"interventions.agent.{name} must be >= 1")
        for name in ("search_step_m", "max_offset_m", "plan_timeout_s"):
            if not float(getattr(self, name)) > 0:
                raise InterventionError(f"interventions.agent.{name} must be positive")

    @classmethod
    def from_mapping(cls, data: Any) -> "AgentConfig":
        values = dict(data or {})
        _reject_unknown(cls, values, "interventions.agent")
        return cls(**values)


@dataclass(frozen=True)
class InterventionConfig:
    """``interventions`` in phase2_live.yaml."""

    enabled: bool = False

    # -- gate: from when in the session recoveries may start -------------------
    #: Automatic recoveries start only once the policy has succeeded, unassisted,
    #: at least this often over the last ``success_rate_trials`` counted trials;
    #: from then on they stay on for the rest of the session. 0 = no gate.
    #: Counted trials are those with a verdict that are neither retry replays
    #: nor steered by the failure curriculum (the same trials the retry gate
    #: counts). Requests on ``~/request_intervention`` are honoured either way.
    min_success_rate: float = 0.0
    success_rate_trials: int = 20

    # -- when: detectors (any one firing starts a recovery) ------------------
    detector: tuple[str, ...] = ("service",)
    contact_force_n: float = 60.0
    contact_force_steps: int = 5
    #: In contact: |F - F at rollout start| (world frame) above this.
    stall_contact_n: float = 5.0
    #: stall: in contact this many ticks while descending less than
    #: stall_progress_m along the socket axis -- a plug resting on the rim
    #: or jammed. On the recordings so far, 30 ticks catches every failure
    #: ~99 ticks early and would interrupt 1.5% of successes (20: 3.2%).
    stall_steps: int = 30
    stall_progress_m: float = 0.001
    #: predictor: the library's early-failure model fires at or above this
    #: probability; unset uses the threshold the library was built with.
    predictor_threshold: Optional[float] = None

    # -- how: the recovery ------------------------------------------------------
    method: str = "retract_resume"
    #: Built by ``sparr_phase2_interventions build``; relative to the repository.
    library_path: str = ""
    #: Only these training runs (recording names, or substrings of them).
    library_runs: tuple[str, ...] = ()
    #: Add this session's own (unassisted) successes to the library as they happen.
    learn_online: bool = True
    #: A good pre-contact state is this many ticks before a success's first contact.
    lead_steps: int = 5
    #: The known good pre-contact state recovered to (retract_resume with
    #: good_state library) or replayed from (replay) is the one closest to the
    #: current state -- laterally relative to the hole, and in orientation --
    #: and only if it is within these thresholds ...
    match_max_lateral_m: float = 0.001
    match_max_angle_deg: float = 3.0
    #: ... and at least this many successful trials have one that close
    #: (otherwise: not confident, the fallback is used). On the recordings so
    #: far these defaults give 87% of failures a confident match.
    match_min_support: int = 3
    #: The arm must be this close to the matched state before the policy or
    #: the replay takes over (checked again after settling).
    match_arrival_m: float = 0.0005
    good_state: str = "start_pose"
    #: Whose successful trajectories the library may use as good states (and
    #: for waypoints' template, replay and the agent): any run, or only Phase 1
    #: (base-policy) recordings -- never this session's own residual successes.
    #: The hole calibration still uses every run. Libraries built before runs
    #: were tagged with their phase have none to offer: rebuild them.
    good_state_source: str = "any"
    good_state_topic: str = "/sparr/intervention/good_pose"
    good_state_frame: str = "flange"
    pause_steps: int = 3
    retract_m: float = 0.03
    level_before_retract: bool = True
    position_tolerance_m: float = 0.001
    orientation_tolerance_deg: float = 0.5
    settle_steps: int = 5
    #: Per-axis bound on the normalized recovery action (<= the action clip).
    action_limit: float = 1.0
    #: ... and while inserting (waypoints, agent), slower.
    insert_action_limit: float = 0.5
    #: Insert to this far below the seated height (the arm stops at the seat).
    insert_depth_margin_m: float = 0.002
    #: Hover this far above the approach point before going down to it.
    approach_clearance_m: float = 0.01
    #: A replay is abandoned (lift clear, hand back) once the arm is further
    #: than this from where the successful trial's arm was at the same step.
    replay_max_deviation_m: float = 0.002
    #: Give up (reject the trial) if a recovery moves for longer than this.
    max_steps: int = 300
    max_per_trial: int = 3
    #: Start the base policy's LSTM afresh when it takes over again.
    reset_policy_on_resume: bool = True
    #: After a recovery: the residual policy as usual, or the base policy's
    #: stochastic sample alone (no residual) for the rest of the trial. Those
    #: steps are recorded as intervention phase "base"; list "base" in
    #: learner_exclude_phases to keep them from the learner.
    resume_policy: str = "residual"
    agent: AgentConfig = field(default_factory=AgentConfig)

    # -- data (HIL-SERL) -------------------------------------------------------
    #: False: the learner gets the policy segments only -- the part before a
    #: recovery as a truncated episode, the part after as an episode from the
    #: good state. Recovery is always recorded to HDF5.
    send_to_learner: bool = True
    #: Recovery phases never sent (the arm waiting on a plan).
    learner_exclude_phases: tuple[str, ...] = ("plan",)
    #: As in HIL-SERL, intervention transitions also go to the demo buffer:
    #: never, from successful episodes only, or always.
    demo_buffer: str = "success"
    #: Whether a whole episode that needed a recovery may be promoted.
    promote_recovered: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "detector", _names(self.detector, "detector"))
        object.__setattr__(self, "library_runs", _names(self.library_runs, "library_runs"))
        object.__setattr__(
            self, "learner_exclude_phases",
            _names(self.learner_exclude_phases, "learner_exclude_phases"),
        )
        if isinstance(self.agent, dict) or self.agent is None:
            object.__setattr__(self, "agent", AgentConfig.from_mapping(self.agent))
        if not self.detector:
            raise InterventionError("interventions.detector needs at least one detector")
        for name in self.detector:
            if not (name in DETECTORS or _plugin(name)):
                raise InterventionError(
                    f"interventions.detector {name!r}: use {', '.join(DETECTORS)} "
                    "or python:module:function"
                )
        if self.method not in METHODS:
            raise InterventionError(f"interventions.method must be one of {METHODS}")
        if not (self.good_state in GOOD_STATES or _plugin(self.good_state)):
            raise InterventionError(
                "interventions.good_state must be start_pose, topic, library "
                "or python:module:function"
            )
        if self.good_state_frame not in {"flange", "tcp"}:
            raise InterventionError("interventions.good_state_frame must be flange or tcp")
        for name, allowed in (("demo_buffer", DEMO_BUFFER),
                              ("good_state_source", GOOD_STATE_SOURCES),
                              ("resume_policy", RESUME_POLICIES)):
            if getattr(self, name) not in allowed:
                raise InterventionError(f"interventions.{name} must be one of {allowed}")
        from .control import PHASES

        unknown = set(self.learner_exclude_phases) - set(PHASES)
        if unknown:
            raise InterventionError(
                f"interventions.learner_exclude_phases: unknown phase(s) {sorted(unknown)}"
            )
        for name in ("pause_steps", "settle_steps", "contact_force_steps", "lead_steps"):
            if int(getattr(self, name)) < 0:
                raise InterventionError(f"interventions.{name} must be >= 0")
        for name in ("max_steps", "max_per_trial", "match_min_support", "stall_steps",
                     "success_rate_trials"):
            if int(getattr(self, name)) < 1:
                raise InterventionError(f"interventions.{name} must be >= 1")
        if not 0.0 <= float(self.min_success_rate) <= 1.0:
            raise InterventionError("interventions.min_success_rate must be in [0, 1]")
        for name in ("action_limit", "insert_action_limit"):
            if not 0.0 < float(getattr(self, name)) <= 1.0:
                raise InterventionError(f"interventions.{name} must be in (0, 1]")
        for name in ("retract_m", "position_tolerance_m", "orientation_tolerance_deg",
                     "contact_force_n", "stall_contact_n", "stall_progress_m",
                     "replay_max_deviation_m", "approach_clearance_m",
                     "match_max_lateral_m", "match_max_angle_deg", "match_arrival_m"):
            if not float(getattr(self, name)) > 0:
                raise InterventionError(f"interventions.{name} must be positive")
        if float(self.insert_depth_margin_m) < 0:
            raise InterventionError("interventions.insert_depth_margin_m must be >= 0")
        if self.predictor_threshold is not None and not 0.0 < float(self.predictor_threshold) < 1.0:
            raise InterventionError("interventions.predictor_threshold must be in (0, 1)")
        if self.enabled and self.needs_library and not (self.library_path or self.learn_online):
            raise InterventionError(
                f"interventions: {self._library_users()} need a library: set library_path "
                "(built with sparr_phase2_interventions build) or learn_online: true"
            )
        if self.enabled and "predictor" in self.detector and not self.library_path:
            raise InterventionError(
                "interventions.detector 'predictor' needs library_path: the model is "
                "fitted offline, on successes and failures"
            )

    def _library_users(self) -> str:
        users = []
        if self.method in {"replay", "waypoints", "agent"}:
            users.append(f"method {self.method}")
        if self.method == "retract_resume" and self.good_state == "library":
            users.append("good_state library")
        if "predictor" in self.detector:
            users.append("detector predictor")
        return " and ".join(users)

    @property
    def gated(self) -> bool:
        """Whether recoveries wait for ``min_success_rate`` first."""
        return float(self.min_success_rate) > 0.0

    @property
    def needs_library(self) -> bool:
        return bool(self._library_users())

    @property
    def completes_insertion(self) -> bool:
        """Whether the method itself may finish the insertion (success counts during it)."""
        return self.method in {"replay", "waypoints", "agent"}

    @property
    def match_max_angle_rad(self) -> float:
        return math.radians(float(self.match_max_angle_deg))

    @property
    def orientation_tolerance_rad(self) -> float:
        return math.radians(float(self.orientation_tolerance_deg))

    @classmethod
    def from_mapping(cls, data: Any) -> "InterventionConfig":
        values = dict(data or {})
        _reject_unknown(cls, values, "interventions")
        return cls(**values)

    def describe(self) -> str:
        if not self.enabled:
            return "interventions: off"
        how = self.method
        if self.method == "retract_resume":
            how += f" to {self.good_state} ({self.good_state_frame})"
        elif self.method == "agent":
            how += f" ({self.agent.backend}, up to {self.agent.max_plans} plans)"
        library = self.library_path or ("online only" if self.learn_online else "none")
        if self.good_state_source != "any":
            library += f", good states from {self.good_state_source} only"
        if self.resume_policy != "residual":
            how += f", then {self.resume_policy}"
        return (
            f"interventions: detector={'+'.join(self.detector)}, method={how}, "
            f"library={library}, retract {self.retract_m * 1e3:g} mm, "
            f"at most {self.max_per_trial}/trial, "
            f"{'sent to the learner' if self.send_to_learner else 'excluded from training'}"
            f", demos: {self.demo_buffer}"
            + (f"; starts once {self.min_success_rate:.0%} of the last "
               f"{self.success_rate_trials} counted trials succeed" if self.gated else "")
        )
