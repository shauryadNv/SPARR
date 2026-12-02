"""The intervention supervisor: one per collector session, ROS-free.

The collector hands it every observation (:meth:`observe`) and every
commanded target (:meth:`command`), and asks it each policy tick whether to
act instead of the policy (:meth:`step`). It owns the detectors, the library,
the recovery method and the running recovery, and keeps the per-trial log.

With ``min_success_rate`` set, the detectors are not consulted (no automatic
recovery starts) until the policy has succeeded unassisted that often over the
last ``success_rate_trials`` counted trials; the gate then stays open for the
rest of the session. Explicit requests (:meth:`request`) are honoured either way.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any, Callable, Deque, Optional

import numpy as np

from .config import InterventionConfig
from .control import COMPLETING_PHASES, Feedback, PlanExecutor, RecoveryStep, RecoveryTimeout, Scales
from .detectors import InterventionContext, as_reason, make_detector
from .features import Calibration, TaskGeometry, TrialTrace
from .library import InterventionLibrary
from .methods import MethodUnavailable, RecoveryRequest, RetractResume, Toolkit, make_method


class InterventionSupervisor:
    def __init__(
        self,
        config: InterventionConfig,
        *,
        geometry: TaskGeometry,
        position_scale: Any,
        orientation_scale: Any,
        action_clip: float,
        control_rate_hz: float,
        library: Optional[InterventionLibrary] = None,
        good_state: Optional[Callable[[InterventionContext], Any]] = None,
        level: Optional[Callable[[Any, np.ndarray], Optional[Any]]] = None,
        run_name: str = "online",
        planner: Any = None,
        seed: int = 0,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.geometry = geometry
        self.control_rate_hz = float(control_rate_hz)
        self.run_name = run_name
        self._log = log
        self._good_state = good_state
        self._level = level
        self._rng = np.random.default_rng(seed)
        self.scales = Scales(np.asarray(position_scale, np.float64),
                             np.asarray(orientation_scale, np.float64))
        self.library = self._prepare(library)
        self.detector = make_detector(config, predictor=self.library.predictor,
                                      calibration=self.calibration)
        tools = Toolkit(config, action_limit=min(config.action_limit, action_clip),
                        action_clip=action_clip)
        self.method = make_method(config, tools=tools, library=self.library, planner=planner)
        self._fallback = RetractResume(config, tools, self.library)
        self.trace: Optional[TrialTrace] = None
        self.executor: Optional[PlanExecutor] = None
        self.pending: Optional[str] = None
        self.count = 0
        self.entries: list[dict[str, Any]] = []
        #: The success-rate gate: the last counted trials' unassisted results,
        #: and whether the rate has been reached (it stays open once it has).
        self._recent: Deque[bool] = deque(maxlen=int(config.success_rate_trials))
        self.gate_open = not config.gated

    def _prepare(self, library: Optional[InterventionLibrary]) -> InterventionLibrary:
        if library is None:
            return InterventionLibrary()
        compatible, dropped = library.compatible(self.geometry)
        if dropped:
            self._log(f"intervention library: {len(dropped)} run(s) recorded with other "
                      f"keypoint offsets left out: {', '.join(dropped[:5])}"
                      + (" ..." if len(dropped) > 5 else ""))
        restricted = compatible.restrict(self.config.library_runs)
        if self.config.library_runs and not restricted.runs:
            self._log(f"intervention library: no run matches library_runs "
                      f"{list(self.config.library_runs)}")
        if self.config.good_state_source == "phase1":
            restricted.good_state_phases = frozenset({"phase1"})
            runs = list(restricted.runs.values())
            usable = [r for r in runs if r.phase == "phase1" and r.calibration is not None]
            untagged = [r.name for r in runs if not r.phase]
            entries = sum(1 for e in restricted.entries
                          if restricted.runs.get(e.run) in usable)
            self._log(f"intervention library: good states from Phase 1 recordings only -- "
                      f"{entries} trajectories from {len(usable)} run(s)"
                      + (f"; {len(untagged)} run(s) have no recorded phase (built before "
                         f"runs were tagged) and are not used: rebuild the library"
                         if untagged else ""))
        return restricted

    def describe(self) -> str:
        text = f"{self.config.describe()}; library: {self.library.describe()}"
        return text if self.gate_open else f"{text}; {self.gate_line()}"

    def gate_line(self) -> str:
        """Where the success-rate gate stands, for the log."""
        if self.gate_open:
            return "interventions: gate open"
        n, need = len(self._recent), int(self.config.success_rate_trials)
        wins = sum(self._recent)
        rate = f"{wins}/{n} ({wins / n:.0%})" if n else "no trials yet"
        return (f"interventions waiting for {self.config.min_success_rate:.0%} success over "
                f"the last {need} counted trials: {rate}"
                + ("" if n >= need else f", {n}/{need} trials"))

    def _update_gate(self, *, succeeded: bool, counted: bool) -> None:
        if self.gate_open or not counted:
            return
        self._recent.append(bool(succeeded))
        if (len(self._recent) >= self._recent.maxlen
                and sum(self._recent) / len(self._recent) >= self.config.min_success_rate):
            self.gate_open = True
            self._log(f"interventions: on -- {sum(self._recent)}/{len(self._recent)} of the "
                      f"last counted trials succeeded (needs "
                      f"{self.config.min_success_rate:.0%})")

    def close(self) -> None:
        self.method.close()

    # -- per tick ---------------------------------------------------------------

    def calibration(self) -> Optional[Calibration]:
        """Where the hole is today: this run's own successes once there are enough,
        else the most recent calibrated run in the library."""
        return self.library.calibration(self.run_name)

    def observe(self, record: Any) -> None:
        if self.trace is None:
            self.trace = TrialTrace(self.geometry, self.config.stall_contact_n)
        self.trace.observe(record)

    def command(self, flange_target_xyzw: Any) -> None:
        if self.trace is not None:
            self.trace.command(flange_target_xyzw)

    @property
    def active(self) -> bool:
        return self.executor is not None

    @property
    def phase(self) -> str:
        return self.executor.phase if self.executor is not None else "policy"

    @property
    def index(self) -> int:
        return self.count - 1

    def can_request(self) -> bool:
        return (self.executor is None and self.pending is None
                and self.count < self.config.max_per_trial)

    def request(self, reason: str) -> bool:
        """Ask for a recovery at the next policy tick. Returns whether it was taken."""
        if not self.can_request():
            return False
        self.pending = str(reason)
        return True

    @property
    def base_in_control(self) -> bool:
        """After a recovery, with resume_policy base_stochastic: the base policy
        alone (no residual) drives the rest of the trial."""
        return (self.config.resume_policy == "base_stochastic" and self.count > 0
                and self.executor is None)

    def allows_success(self) -> bool:
        """Success counts with the policy in control, or while a method inserts."""
        return self.executor is None or self.executor.phase in COMPLETING_PHASES

    def step(self, context: InterventionContext, *, success_pending: bool) -> Optional[RecoveryStep]:
        """This tick's recovery action, or None to let the policy act."""
        context.trace = self.trace
        if self.executor is None:
            reason, self.pending = self.pending, None
            if (reason is None and not success_pending and self.detector is not None
                    and self.gate_open):
                reason = as_reason(self.detector(context))
            if reason is None or success_pending or self.count >= self.config.max_per_trial:
                return None
            self._start(context, reason)
        assert self.executor is not None
        if success_pending and self.executor.phase in COMPLETING_PHASES:
            self.entries[-1]["assisted"] = True
        try:
            step = self.executor.step(context.flange_pose, Feedback(self.trace, success_pending))
        except RecoveryTimeout as exc:
            self._close(context.step, f"timeout: {exc}")
            raise
        if step.done:
            self._close(context.step + 1, "resumed")
        return step

    def _start(self, context: InterventionContext, reason: str) -> None:
        from sparr_phase1_collection.pose_math import Pose

        trace = self.trace
        if trace is None or trace.frame is None:
            raise RuntimeError("no socket keypoint recorded this trial; cannot recover")
        request = RecoveryRequest(
            reason=reason, flange=context.flange_pose,
            socket_keypoint=Pose.from_vector(trace.socket_keypoint), frame=trace.frame,
            geometry=self.geometry, calibration=self.calibration(), trace=trace,
            good_state=lambda: self._good_pose(context), level=self._level, rng=self._rng,
            control_rate_hz=self.control_rate_hz,
        )
        method, note = self.method, None
        try:
            plan = method.plan(request)
        except MethodUnavailable as exc:
            method = self._fallback
            note = f"{self.config.method} unavailable ({exc}); used retract_resume"
            plan = method.plan(request)
        self.executor = PlanExecutor(plan.segments, scales=self.scales,
                                     max_steps=plan.max_steps, on_failure=plan.on_failure)
        self.count += 1
        self.entries.append({
            "index": self.count - 1, "reason": reason, "method": method.name,
            "plan": plan.description, "start_step": int(context.step), "end_step": None,
            "outcome": None, "assisted": False, "failures": self.executor.failures,
            **({"note": note} if note else {}), **plan.detail,
        })
        self._log(f"INTERVENTION {self.count} at step {context.step}: {reason}; "
                  f"{plan.description}" + (f" [{note}]" if note else ""))

    def _good_pose(self, context: InterventionContext) -> Any:
        if self._good_state is None:
            return context.targets.randomized_start
        return self._good_state(context)

    def _close(self, end_step: int, outcome: str) -> None:
        if self.executor is None:
            return
        entry = self.entries[-1]
        entry["end_step"] = int(end_step)
        entry["outcome"] = outcome
        self.executor = None
        if self.detector is not None:
            self.detector.reset()

    # -- per trial ----------------------------------------------------------------

    def end_trial(self, step: int) -> None:
        """The trial is over: close an intervention still running."""
        if self.executor is not None:
            assisted = self.entries[-1]["assisted"]
            self._close(step, "completed the insertion" if assisted else "trial ended")

    @property
    def assisted(self) -> bool:
        """Whether a recovery finished the insertion (not the policy)."""
        return any(entry["assisted"] for entry in self.entries)

    def trial_attrs(self) -> dict[str, Any]:
        return {
            "interventions": int(self.count),
            "intervention_log": json.dumps(self.entries, default=str),
            "intervention_assisted": bool(self.assisted),
            "intervention_method": self.config.method,
            "intervention_gate_open": bool(self.gate_open),
            "intervention_resume_policy": self.config.resume_policy,
        }

    def next_trial(self, *, accepted: bool, trial: str = "", trial_uuid: str = "",
                   counted: bool = True) -> Optional[str]:
        """Learn from the trial that ended (if wanted), then reset. Returns a note.

        ``counted``: whether the trial measures the policy for the success-rate
        gate (it has a verdict and is neither a retry replay nor steered).
        """
        note = None
        self._update_gate(succeeded=bool(accepted) and self.count == 0, counted=counted)
        if accepted and self.count == 0 and self.config.learn_online and self.trace is not None:
            note = self.library.learn(self.trace, run=self.run_name, trial=trial,
                                      trial_uuid=trial_uuid)
        self.trace = None
        self.executor = None
        self.pending = None
        self.count = 0
        self.entries = []
        if self.detector is not None:
            self.detector.reset()
        return note
