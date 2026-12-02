"""The failure curriculum during a session: assign, observe, classify, re-plan.

ROS-free; the collector only glues it in (``collector_node.py``). Per trial:

1. :meth:`FailureCurriculum.assign` picks baseline or one of the plan's
   experiments and draws the offsets (None for baseline: Phase 1's own sampler
   runs, exactly as without a curriculum). With ``method: continuous`` the
   choice is baseline or ``density``: a draw from the failure density
   (:mod:`.density`) of the window as it is now, so every finished trial
   moves it;
2. :meth:`observe` feeds every recorded observation to a trace, until
   :meth:`pause` (an automated intervention took over);
3. :meth:`finish` classifies the trial, adds it to the window of the last
   ``window`` trials and, every ``replan_every`` trials, re-analyses the window
   and replaces the plan.

With ``min_success_rate`` set, every trial stays nominal (the plans are empty)
until that success rate is reached over the last ``success_rate_trials``
baseline trials; the curriculum then stays on for the rest of the session.

The choice for a trial is a function of (seed, trial index, plan version), so a
session with the same outcomes repeats its choices.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Callable, Deque, Mapping, Optional

import numpy as np

from ..interventions.features import TaskGeometry, TrialTrace
from . import density
from .config import PROBE_FIELDS, FailureCurriculumConfig
from .modes import SessionCalibration, TrialOutcome, classify
from .planner import ANY_FAILURE, Analysis, Experiment, Plan, analyze, plan, plan_from_plugin
from .regions import sample_in

#: PoseNoise field -> indices in the 6-vector of half-ranges.
_FIELD_AXES = {
    "xy_half_range_m": (0, 1), "z_half_range_m": (2,), "roll_half_range_rad": (3,),
    "pitch_half_range_rad": (4,), "yaw_half_range_rad": (5,),
}
assert set(_FIELD_AXES) == set(PROBE_FIELDS)


def noise_vector(noise: Any) -> np.ndarray:
    """A Phase 1 ``PoseNoise`` (or its 6 half-ranges) as a 6-vector."""
    if hasattr(noise, "xy_half_range_m"):
        return np.array([*noise.xy_half_range_m, noise.z_half_range_m, noise.roll_half_range_rad,
                         noise.pitch_half_range_rad, noise.yaw_half_range_rad], np.float64)
    return np.asarray(noise, np.float64).reshape(6)


def widen(noise: np.ndarray, probe: Mapping[str, Any]) -> np.ndarray:
    """``noise`` with the probe's half-ranges where they are larger."""
    out = np.asarray(noise, np.float64).copy()
    for name, value in probe.items():
        values = value if isinstance(value, (tuple, list)) else (value,)
        for axis, half in zip(_FIELD_AXES[name], values):
            out[axis] = max(out[axis], float(half))
    return out


@dataclass(frozen=True)
class Assignment:
    """What one trial runs. ``start_offset``/``socket_offset`` None: Phase 1 samples."""

    trial_index: int
    experiment: str
    plan_version: int
    start_noise: np.ndarray
    socket_noise: np.ndarray
    start_offset: Optional[np.ndarray] = None
    socket_offset: Optional[np.ndarray] = None
    #: density trials: (start, socket) draw density relative to nominal there.
    density_ratio: Optional[tuple[float, float]] = None

    @property
    def baseline(self) -> bool:
        return self.experiment == "baseline"

    def attrs(self) -> dict[str, Any]:
        attrs = {
            "failure_curriculum_experiment": self.experiment,
            "failure_curriculum_plan_version": int(self.plan_version),
            "failure_curriculum_start_noise": [float(v) for v in self.start_noise],
            "failure_curriculum_socket_noise": [float(v) for v in self.socket_noise],
        }
        if self.density_ratio is not None:
            attrs["failure_curriculum_density_ratio"] = [float(v) for v in self.density_ratio]
        return attrs


class FailureCurriculum:
    def __init__(
        self,
        config: FailureCurriculumConfig,
        *,
        geometry: TaskGeometry,
        planner: Optional[Callable[[Analysis, FailureCurriculumConfig], Any]] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.geometry = geometry
        self.log = log
        self._planner = planner
        self.window: Deque[TrialOutcome] = deque(maxlen=int(config.window))
        self.calibration = SessionCalibration(min_successes=config.min_calibration_successes)
        self.plan = Plan(0, (), config.baseline_fraction, note="no trials yet")
        self.analysis: Optional[Analysis] = None
        self.finished = 0
        self.since_plan = 0
        self._assignment: Optional[Assignment] = None
        self._trace: Optional[TrialTrace] = None
        self._paused = False
        self._last: Optional[TrialOutcome] = None
        self._replanned: Optional[Plan] = None
        #: method continuous: the density as of the last re-plan, for the log.
        self.density_lines: list[str] = []
        #: The success-rate gate: the last baseline trials' results, and whether
        #: the rate has been reached (it stays open once it has).
        self._recent: Deque[bool] = deque(maxlen=int(config.success_rate_trials))
        self.active = not config.gated

    def gate_line(self) -> str:
        n, need = len(self._recent), int(self.config.success_rate_trials)
        wins = sum(self._recent)
        rate = f"{wins}/{n} ({wins / n:.0%})" if n else "no trials"
        return (f"waiting for {self.config.min_success_rate:.0%} success over the last "
                f"{need} nominal trials: {rate}{'' if n >= need else f', {n}/{need} trials'}")

    def _update_gate(self, outcome: TrialOutcome) -> None:
        if self.active or not outcome.baseline:
            return
        self._recent.append(outcome.succeeded)
        if (len(self._recent) >= self._recent.maxlen
                and sum(self._recent) / len(self._recent) >= self.config.min_success_rate):
            self.active = True
            self.log(f"failure curriculum: on -- {sum(self._recent)}/{len(self._recent)} of "
                     f"the last nominal trials succeeded (needs "
                     f"{self.config.min_success_rate:.0%})")

    # -- before a trial ---------------------------------------------------------

    def assign(self, trial_index: int, start_noise: Any, socket_noise: Any) -> Assignment:
        """Baseline or an experiment for ``trial_index``, given the nominal ranges."""
        start = noise_vector(start_noise)
        socket = noise_vector(socket_noise)
        rng = np.random.default_rng(
            [int(self.config.seed), int(trial_index), int(self.plan.version)])
        baseline = Assignment(trial_index, "baseline", self.plan.version, start, socket)
        if self.config.method == "continuous":
            return self._begin(self._draw_density(baseline, rng) or baseline)
        if self.plan.empty or rng.random() < self.plan.baseline_fraction:
            return self._begin(baseline)
        weights = np.array([max(e.weight, 0.0) for e in self.plan.experiments], np.float64)
        if weights.sum() <= 0:
            return self._begin(baseline)
        experiment = self.plan.experiments[int(rng.choice(len(weights), p=weights / weights.sum()))]
        assignment = self._draw(experiment, trial_index, start, socket, rng)
        if assignment is None:
            self.log(f"failure curriculum: {experiment.name} cannot be sampled from the "
                     "current ranges; trial runs nominal")
            return self._begin(baseline)
        return self._begin(assignment)

    def _draw(self, experiment: Experiment, trial_index: int, start: np.ndarray,
              socket: np.ndarray, rng: np.random.Generator) -> Optional[Assignment]:
        start = widen(start, experiment.probe.get("start", {}))
        socket = widen(socket, experiment.probe.get("socket", {}))
        region = experiment.region
        start_offset = sample_in(rng, start, region if region and region.source == "start" else None)
        socket_offset = sample_in(rng, socket,
                                  region if region and region.source == "socket" else None)
        if start_offset is None or socket_offset is None:
            return None
        return Assignment(trial_index, experiment.name, self.plan.version, start, socket,
                          start_offset, socket_offset)

    def _draw_density(self, baseline: Assignment,
                      rng: np.random.Generator) -> Optional[Assignment]:
        """A density trial, or None: nominal (too few trials, the baseline share,
        or a flat density -- which is the nominal draw anyway)."""
        if not self.active or len(self.window) < self.config.min_trials:
            return None
        if rng.random() < self.config.baseline_fraction:
            return None
        noise = {"start": baseline.start_noise, "socket": baseline.socket_noise}
        maps = density.fit(list(self.window), noise, self.config.continuous)
        if all(m.flat for m in maps.values()):
            return None
        drawn = density.draw(rng, maps, noise)
        return replace(baseline, experiment="density",
                       start_offset=drawn["start"][0], socket_offset=drawn["socket"][0],
                       density_ratio=(drawn["start"][1], drawn["socket"][1]))

    def _begin(self, assignment: Assignment) -> Assignment:
        self._assignment = assignment
        self._last, self._replanned = None, None
        self._trace = TrialTrace(self.geometry, self.config.contact_force_n)
        self._paused = False
        return assignment

    # -- during -------------------------------------------------------------------

    def observe(self, record: Mapping[str, Any]) -> None:
        if self._trace is not None and not self._paused:
            self._trace.observe(record)

    def pause(self) -> None:
        """Stop tracing: what follows (a recovery) is not the policy's doing."""
        self._paused = True

    # -- after ---------------------------------------------------------------------

    def finish(
        self,
        *,
        succeeded: bool,
        termination_reason: str,
        start_offset: Any,
        socket_offset: Any,
        counted: bool = True,
    ) -> Optional[TrialOutcome]:
        """Classify the trial; add it to the window if ``counted``. Returns the outcome.

        ``succeeded`` is the policy's own success (no intervention).
        ``counted`` is False for replays of a failed attempt: their conditions
        were chosen because they failed, so they are not a sample of anything.
        """
        assignment, trace = self._assignment, self._trace
        self._assignment, self._trace = None, None
        if assignment is None:  # a replay: Phase 1 reused the targets, nothing was assigned
            self._last, self._replanned = None, None
            return None
        features = trace.features() if trace is not None and trace.steps else None
        frame = trace.frame if trace is not None else None
        return self.add(
            assignment, features, frame_rotation=frame.rotation if frame is not None else None,
            succeeded=succeeded, termination_reason=termination_reason,
            start_offset=start_offset, socket_offset=socket_offset, counted=counted)

    def discard(self) -> None:
        """The trial has no verdict (rejected before its rollout, discarded, shut down)."""
        self._assignment, self._trace, self._last, self._replanned = None, None, None, None

    @property
    def last(self) -> Optional[TrialOutcome]:
        """The trial just finished, until the next one is assigned."""
        return self._last

    def add(
        self,
        assignment: Assignment,
        features: Any,
        *,
        frame_rotation: Optional[np.ndarray],
        succeeded: bool,
        termination_reason: str,
        start_offset: Any,
        socket_offset: Any,
        counted: bool = True,
    ) -> TrialOutcome:
        """:meth:`finish` for a trial traced elsewhere (a recording: the CLI)."""
        self._replanned = None
        mode, detail = classify(
            features, succeeded=succeeded, termination_reason=termination_reason,
            calibration=self.calibration.calibration(), frame_rotation=frame_rotation)
        self.calibration.add(features, succeeded=succeeded)
        outcome = TrialOutcome(
            index=assignment.trial_index, succeeded=bool(succeeded), mode=mode,
            experiment=assignment.experiment,
            start_offset=np.asarray(start_offset, np.float64).reshape(6),
            socket_offset=np.asarray(socket_offset, np.float64).reshape(6),
            start_noise=assignment.start_noise, socket_noise=assignment.socket_noise,
            detail=detail, features=features, frame_rotation=frame_rotation,
            termination_reason=termination_reason)
        self._last = outcome
        if not counted:
            return outcome
        self.window.append(outcome)
        self._update_gate(outcome)
        self.finished += 1
        self.since_plan += 1
        if self.since_plan >= self.config.replan_every:
            self.replan()
        return outcome

    def replan(self) -> Plan:
        self.since_plan = 0
        self._reclassify()
        continuous = self.config.method == "continuous"
        self.analysis = analyze(
            list(self.window), self.config,
            current=[e.region for e in self.plan.experiments if e.region is not None],
            attribute=not continuous)
        version = self.plan.version + 1
        if not self.active:
            self.density_lines = []
            new = Plan(version, (), self.config.baseline_fraction, note=self.gate_line())
        elif continuous:
            new = self._density_plan(version)
        elif self._planner is not None and len(self.window) >= self.config.min_trials:
            try:
                new = plan_from_plugin(self._planner(self.analysis, self.config), self.config,
                                       version=version)
            except Exception as exc:  # noqa: BLE001 - a broken plugin must not stop a session
                self.log(f"failure curriculum: planner plugin failed ({type(exc).__name__}: "
                         f"{exc}); using the heuristic")
                new = plan(self.analysis, self.config, version=version)
        else:
            new = plan(self.analysis, self.config, version=version)
        self.plan = new
        self._replanned = new
        self.log("failure curriculum: " + "\n  ".join(
            [f"after {self.finished} trials, last {len(self.window)}:",
             *self.analysis.lines(), *new.lines(), *self.density_lines]))
        return new

    def _density_plan(self, version: int) -> Plan:
        """method continuous: a plan that says what the density does now.

        Draws do not use it: each density trial refits the window as it is then.
        """
        fraction = self.config.baseline_fraction
        self.density_lines = []
        if len(self.window) < self.config.min_trials:
            return Plan(version, (), fraction,
                        note=f"{len(self.window)}/{self.config.min_trials} trials so far")
        last = self.window[-1]
        noise = {"start": last.start_noise, "socket": last.socket_noise}
        maps = density.fit(list(self.window), noise, self.config.continuous)
        self.density_lines = ["density (refit after every trial): " + line if i == 0 else line
                              for i, line in enumerate(density.describe(maps, noise,
                                                                        self.config))]
        if all(m.flat for m in maps.values()):
            return Plan(version, (), fraction,
                        note="the failure density is flat: no part of the randomization "
                             "fails more than the rest")
        steered = [m.source for m in maps.values() if not m.flat]
        return Plan(version, (Experiment(
            name="density", kind="density", mode=ANY_FAILURE, weight=1.0,
            reason=f"drawn from the failure density ({' and '.join(steered)} steered)"),),
            fraction)

    def _reclassify(self) -> None:
        """Split contact failures from before the calibration into stalls and jams."""
        calibration = self.calibration.calibration()
        if calibration is None:
            return
        for i, o in enumerate(self.window):
            if o.mode == "contact_failure":
                mode, detail = classify(o.features, succeeded=False,
                                        termination_reason=o.termination_reason,
                                        calibration=calibration,
                                        frame_rotation=o.frame_rotation)
                self.window[i] = replace(o, mode=mode, detail=detail)

    # -- recording ----------------------------------------------------------------

    def start_attrs(self) -> dict[str, Any]:
        return self._assignment.attrs() if self._assignment is not None else {}

    def end_attrs(self) -> dict[str, Any]:
        """For the trial just finished (call after :meth:`finish`)."""
        outcome = self._last
        if outcome is None:
            return {}
        attrs: dict[str, Any] = {
            "failure_mode": outcome.mode,
            "failure_mode_detail": json.dumps(dict(outcome.detail)),
        }
        if self._replanned is not None:
            replanned = {
                "version": self._replanned.version,
                "baseline_fraction": self._replanned.baseline_fraction,
                "experiments": [e.as_dict() for e in self._replanned.experiments],
                "analysis": self.analysis.lines() if self.analysis else [],
            }
            if self.config.method == "continuous":
                replanned["density"] = list(self.density_lines)
            attrs["failure_curriculum_replanned"] = json.dumps(replanned)
        return attrs

    def describe(self) -> str:
        return self.config.describe()


__all__ = ["Assignment", "FailureCurriculum", "noise_vector", "widen"]
