"""``failure_curriculum`` in phase2_live.yaml: validated once, at load time."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Mapping

#: What a finished trial is classified as (see :mod:`.modes`).
FAILURE_MODES = ("rim_stall", "jam", "no_contact", "runaway", "contact_failure", "other")
#: The PoseNoise fields a probe may set, per source.
PROBE_FIELDS = (
    "xy_half_range_m", "z_half_range_m", "roll_half_range_rad",
    "pitch_half_range_rad", "yaw_half_range_rad",
)
PROBE_SOURCES = ("start", "socket")
PLANNERS = ("heuristic",)
#: regions: blame regions, focus on them; continuous: a failure density (:mod:`.density`).
METHODS = ("regions", "continuous")


class FailureCurriculumError(ValueError):
    """Raised for an unusable failure_curriculum config."""


def _plugin(value: str) -> bool:
    return value.startswith("python:") and value.count(":") == 2


def parse_probe(where: str, value: Any) -> dict[str, dict[str, Any]]:
    """``{source: {field: half-range}}``, checked; ``where`` names it in errors."""
    if not isinstance(value, Mapping):
        raise FailureCurriculumError(f"{where} must map start/socket to ranges")
    probe: dict[str, dict[str, Any]] = {}
    for source, ranges in value.items():
        if source not in PROBE_SOURCES:
            raise FailureCurriculumError(
                f"{where}: unknown source {source!r}; "
                f"expected {list(PROBE_SOURCES)}")
        if not isinstance(ranges, Mapping):
            raise FailureCurriculumError(
                f"{where}.{source} must map fields to half-ranges")
        checked: dict[str, Any] = {}
        for name, half in ranges.items():
            if name not in PROBE_FIELDS:
                raise FailureCurriculumError(
                    f"{where}.{source}: unknown field {name!r}; "
                    f"expected any of {list(PROBE_FIELDS)}")
            pair = isinstance(half, (list, tuple))
            try:
                values = [float(v) for v in (half if pair else [half])]
            except (TypeError, ValueError) as exc:
                raise FailureCurriculumError(
                    f"{where}.{source}.{name} must be numeric, got {half!r}") from exc
            if (name == "xy_half_range_m") != (pair and len(values) == 2):
                raise FailureCurriculumError(
                    f"{where}.{source}.{name} must be "
                    f"{'[x, y]' if name == 'xy_half_range_m' else 'one number'}")
            if any(v < 0 for v in values):
                raise FailureCurriculumError(
                    f"{where}.{source}.{name} must not be negative")
            checked[name] = tuple(values) if name == "xy_half_range_m" else values[0]
        probe[source] = checked
    return probe


@dataclass(frozen=True)
class ContinuousConfig:
    """``failure_curriculum.continuous``: the failure density (``method: continuous``).

    Defaults chosen on simulated windows of 40 trials (``data/analysis/curriculum``).
    """

    #: Width of each trial's bump, as a fraction of each half-range; or ``auto``:
    #: the width (or none -- a flat map) that best predicts each trial's outcome
    #: from the others in the window (leave-one-out).
    bandwidth: Any = "auto"
    #: Every offset starts with this many trials' worth of the window's failure rate.
    prior_trials: float = 1.0
    #: Draws are proportional to (failure probability) ** sharpness: 1 in
    #: proportion to it, 2 (default) about as concentrated as a region focus.
    sharpness: float = 2.0
    #: ``auto`` only: held-out log-likelihood (nats) by which a bump map must beat
    #: the flat map. 1 steers in ~1/3 of windows where failures are spread
    #: evenly, mostly weakly; 2 halves that and finds real clusters a bit less often.
    min_gain: float = 1.0

    def __post_init__(self) -> None:
        bandwidth = self.bandwidth
        if isinstance(bandwidth, str):
            if bandwidth != "auto":
                raise FailureCurriculumError(
                    "failure_curriculum.continuous.bandwidth must be auto or a positive "
                    f"number, got {bandwidth!r}")
        else:
            try:
                bandwidth = float(bandwidth)
            except (TypeError, ValueError) as exc:
                raise FailureCurriculumError(
                    "failure_curriculum.continuous.bandwidth must be auto or a positive "
                    f"number, got {self.bandwidth!r}") from exc
            if not math.isfinite(bandwidth) or bandwidth <= 0:
                raise FailureCurriculumError(
                    "failure_curriculum.continuous.bandwidth must be auto or a positive "
                    f"number, got {self.bandwidth!r}")
            object.__setattr__(self, "bandwidth", bandwidth)
        for name in ("prior_trials", "sharpness"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise FailureCurriculumError(
                    f"failure_curriculum.continuous.{name} must be positive")
            object.__setattr__(self, name, value)
        if not math.isfinite(float(self.min_gain)) or float(self.min_gain) < 0:
            raise FailureCurriculumError(
                "failure_curriculum.continuous.min_gain must not be negative")
        object.__setattr__(self, "min_gain", float(self.min_gain))

    @classmethod
    def from_mapping(cls, data: Any) -> "ContinuousConfig":
        if isinstance(data, ContinuousConfig):
            return data
        if data is not None and not isinstance(data, Mapping):
            raise FailureCurriculumError("failure_curriculum.continuous must be a mapping")
        values = dict(data or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise FailureCurriculumError(
                f"unknown key(s) under 'failure_curriculum.continuous': {sorted(unknown)}")
        return cls(**values)

    def describe(self) -> str:
        width = ("width chosen per window" if self.bandwidth == "auto"
                 else f"bumps {self.bandwidth:g} of the half-range wide")
        trials = "trial" if self.prior_trials == 1 else "trials"
        return (f"{width}, prior {self.prior_trials:g} {trials}, sharpness {self.sharpness:g}"
                + (f", min gain {self.min_gain:g}" if self.bandwidth == "auto" else ""))


@dataclass(frozen=True)
class FailureCurriculumConfig:
    """``failure_curriculum`` in phase2_live.yaml."""

    enabled: bool = False
    #: regions (blame regions of the randomization and focus on them) or
    #: continuous (draw from a smooth failure density, :mod:`.density`).
    method: str = "regions"
    #: The last N finished trials are analysed (replays of a failed attempt and
    #: no-verdict endings are not counted).
    window: int = 40
    #: Re-analyse and re-plan after this many finished trials.
    replan_every: int = 5
    #: No plan (everything nominal) before this many trials are in the window.
    min_trials: int = 20
    #: A failure mode is acted on once it occurs at least this often in the window.
    min_failures: int = 3
    #: Share of trials kept at the nominal randomization. The success rate of
    #: these is the unbiased one; the ramp curriculum (if on) counts only them.
    baseline_fraction: float = 0.4
    #: Most experiments in a plan.
    max_experiments: int = 3
    #: Gate: every trial stays nominal until the policy succeeds at least this
    #: often over the last ``success_rate_trials`` baseline trials; from then on
    #: the curriculum runs for the rest of the session. 0 = no gate.
    min_success_rate: float = 0.0
    success_rate_trials: int = 20

    # -- attribution: is a failure mode concentrated in one region? -----------
    #: Trials a region needs before it can be blamed.
    min_region_trials: int = 3
    #: The mode's rate in the region minus its rate elsewhere (posterior means).
    min_lift: float = 0.2
    #: Posterior probability that the region's rate is higher than elsewhere,
    #: for all regions tested together. Measured on simulated windows of 30 /
    #: 60 trials: blames a region in ~6% of windows where failures are spread
    #: evenly; finds a sector failing 80% vs 10% elsewhere in 46% / 92% of them.
    min_confidence: float = 0.95
    #: Direction regions: sectors around the offset, world frame.
    direction_sectors: int = 8
    #: Offsets smaller than this fraction of the half-range have no direction.
    min_direction_fraction: float = 0.35

    # -- classification ---------------------------------------------------------
    #: |F - F at rollout start| that counts as contact (the analysis' 5 N).
    contact_force_n: float = 5.0
    #: Self-calibration (hole centre, seat) needs this many successes.
    min_calibration_successes: int = 3

    # -- experiments for modes no region explains --------------------------------
    #: ``{mode: {start|socket: {PoseNoise field: half-range}}}``; widens the
    #: nominal ranges for those trials (never narrows them).
    probes: Mapping[str, Any] = field(default_factory=dict)
    #: heuristic, or python:module:function -- ``func(analysis, config) -> Plan``.
    planner: str = "heuristic"
    seed: int = 0

    # -- method: continuous -------------------------------------------------------
    continuous: ContinuousConfig = field(default_factory=ContinuousConfig)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise FailureCurriculumError(
                f"failure_curriculum.method must be one of {list(METHODS)}, got {self.method!r}")
        object.__setattr__(self, "continuous", ContinuousConfig.from_mapping(self.continuous))
        for name in ("window", "replan_every", "min_trials", "min_failures",
                     "max_experiments", "min_region_trials", "direction_sectors",
                     "min_calibration_successes", "success_rate_trials"):
            if int(getattr(self, name)) < 1:
                raise FailureCurriculumError(f"failure_curriculum.{name} must be >= 1")
        if int(self.min_trials) > int(self.window):
            raise FailureCurriculumError(
                "failure_curriculum.min_trials must not exceed window "
                f"({self.min_trials} > {self.window})")
        for name in ("baseline_fraction", "min_confidence", "min_direction_fraction",
                     "min_success_rate"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise FailureCurriculumError(f"failure_curriculum.{name} must be in [0, 1]")
        if not 0.0 <= float(self.min_lift) < 1.0:
            raise FailureCurriculumError("failure_curriculum.min_lift must be in [0, 1)")
        if float(self.contact_force_n) <= 0:
            raise FailureCurriculumError("failure_curriculum.contact_force_n must be positive")
        if self.planner not in PLANNERS and not _plugin(self.planner):
            raise FailureCurriculumError(
                f"failure_curriculum.planner must be one of {list(PLANNERS)} or "
                f"python:module:function, got {self.planner!r}")
        probes = {}
        for mode, value in dict(self.probes or {}).items():
            if mode not in FAILURE_MODES:
                raise FailureCurriculumError(
                    f"failure_curriculum.probes: unknown failure mode {mode!r}; "
                    f"expected any of {list(FAILURE_MODES)}")
            probes[mode] = parse_probe(f"failure_curriculum.probes.{mode}", value or {})
        object.__setattr__(self, "probes", probes)

    @classmethod
    def from_mapping(cls, data: Any) -> "FailureCurriculumConfig":
        values = dict(data or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise FailureCurriculumError(
                f"unknown key(s) under 'failure_curriculum': {sorted(unknown)}")
        return cls(**values)

    @property
    def gated(self) -> bool:
        return float(self.min_success_rate) > 0.0

    def describe(self) -> str:
        if not self.enabled:
            return "failure curriculum: off"
        return self._describe() + (
            f"; starts once {self.min_success_rate:.0%} of the last "
            f"{self.success_rate_trials} nominal trials succeed" if self.gated else "")

    def _describe(self) -> str:
        if self.method == "continuous":
            unused = [name for name, used in (("probes", bool(self.probes)),
                                              ("planner", self.planner != "heuristic")) if used]
            return (
                f"failure curriculum: continuous failure density over the last {self.window} "
                f"trials, {self.baseline_fraction:.0%} kept nominal, the rest drawn from it "
                f"once {self.min_trials} trials are in ({self.continuous.describe()})"
                + (f"; {' and '.join(unused)} apply to method regions only, not used"
                   if unused else ""))
        probes = ", ".join(sorted(self.probes)) or "none"
        return (
            f"failure curriculum: analyse the last {self.window} trials every "
            f"{self.replan_every}, {self.baseline_fraction:.0%} kept nominal, up to "
            f"{self.max_experiments} experiments, planner {self.planner}, probes for {probes}"
        )


__all__ = [
    "ContinuousConfig", "FAILURE_MODES", "FailureCurriculumConfig", "FailureCurriculumError",
    "METHODS", "PLANNERS", "PROBE_FIELDS", "PROBE_SOURCES", "parse_probe",
]
