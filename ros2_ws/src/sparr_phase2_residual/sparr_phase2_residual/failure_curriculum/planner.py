"""From the last N trials to the next trials' experiments.

**Analysis.** For every failure mode seen at least ``min_failures`` times (and
for failures of any kind), and every region of the randomization space
(:mod:`.regions`), compare the mode's rate inside the region with its rate in
the rest of the window. Rates are Beta(1, 1) posteriors; a region is blamed
when it holds ``min_region_trials`` trials, its posterior mean is at least
``min_lift`` above the rest's, and it is higher with probability at least
``min_confidence`` -- Bonferroni-corrected over the regions tested for that
mode, so the family of ~20 regions together is wrong at most that often.

A region the current plan already focuses on is one hypothesis being
re-checked, not one found among twenty, so it stays blamed at the uncorrected
``min_confidence``. Without that, the corrected test on a window that slides by
a few trials drops and re-finds the same region from one plan to the next.

**Plan.** The blamed regions that explain the most failures become ``focus``
experiments: later trials are drawn inside them, so the policy gets more of
exactly the conditions it fails in. A mode that occurs often but that no
region explains (a jam that happens anywhere, say) gets its configured
``probe`` instead: wider or additional randomization, to expose the policy to
what may be behind it. Each experiment's weight is the number of failures it
answers. ``baseline_fraction`` of trials stay nominal regardless, which keeps
an unbiased success rate and the original distribution in the data.

As trials in a focused region start to succeed, its rate falls toward the rest
and the next analysis drops it; the plan follows the failures as they move.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .config import FailureCurriculumConfig, parse_probe
from .modes import SUCCESS, TrialOutcome
from .regions import KINDS, SOURCES, Region, active_kinds, bin_of, bins

#: Pseudo-mode: failures of any kind.
ANY_FAILURE = "failure"
_POSTERIOR_DRAWS = 4000


@dataclass(frozen=True)
class Attribution:
    """A failure mode concentrated in one region."""

    mode: str
    region: Region
    trials: int
    hits: int
    rest_trials: int
    rest_hits: int
    #: Posterior means (Beta(1, 1) prior) and P(rate > rest rate).
    rate: float
    rest_rate: float
    confidence: float
    #: Already focused on by the current plan (judged without the correction).
    continued: bool = False

    @property
    def lift(self) -> float:
        return self.rate - self.rest_rate

    def describe(self) -> str:
        return (f"{self.mode} in {self.region.label()}: {self.hits}/{self.trials} "
                f"({self.hits / self.trials:.0%}) vs {self.rest_hits}/{self.rest_trials} "
                f"({self.rest_hits / self.rest_trials:.0%}) elsewhere, "
                f"p={self.confidence:.3f}{', continued' if self.continued else ''}")


@dataclass(frozen=True)
class Analysis:
    trials: int
    successes: int
    baseline_trials: int
    baseline_successes: int
    modes: Mapping[str, int]
    attributions: tuple[Attribution, ...]
    #: Modes that occur often enough but no region explains.
    unexplained: tuple[str, ...]
    #: Per experiment run in the window: (trials, successes).
    experiments: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    #: Per failure mode: median lateral miss at contact, world x, y (mm).
    misses: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def failures(self) -> int:
        return self.trials - self.successes

    @property
    def baseline_success_rate(self) -> Optional[float]:
        if not self.baseline_trials:
            return None
        return self.baseline_successes / self.baseline_trials

    def lines(self) -> list[str]:
        rate = self.baseline_success_rate
        out = [
            f"{self.trials} trials, {self.successes} succeeded; baseline "
            f"{self.baseline_successes}/{self.baseline_trials}"
            f"{'' if rate is None else f' ({rate:.0%})'}",
        ]
        if self.modes:
            out.append("failure modes: " + ", ".join(
                f"{mode} {count}" for mode, count in sorted(
                    self.modes.items(), key=lambda item: -item[1])))
        for mode, (x, y) in sorted(self.misses.items()):
            out.append(f"  {mode}: median miss at contact {x:+.1f}, {y:+.1f} mm (world x, y)")
        for attribution in self.attributions:
            out.append(f"  blamed: {attribution.describe()}")
        for mode in self.unexplained:
            out.append(f"  unexplained by any region: {mode}")
        for name, (trials, successes) in sorted(self.experiments.items()):
            if name != "baseline":
                out.append(f"  experiment {name}: {successes}/{trials} succeeded")
        return out


@dataclass(frozen=True)
class Experiment:
    name: str
    #: focus (sample inside ``region``), probe (widen ranges by ``probe``) or
    #: density (draw from the failure density, ``method: continuous``).
    kind: str
    mode: str
    weight: float
    reason: str
    region: Optional[Region] = None
    probe: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "mode": self.mode,
                "weight": round(float(self.weight), 4), "reason": self.reason,
                "probe": {s: {k: list(v) if isinstance(v, tuple) else v for k, v in r.items()}
                          for s, r in self.probe.items()}}


@dataclass(frozen=True)
class Plan:
    version: int
    experiments: tuple[Experiment, ...]
    baseline_fraction: float
    note: str = ""

    @property
    def empty(self) -> bool:
        return not self.experiments

    def shares(self) -> dict[str, float]:
        """Expected share of trials per experiment (and baseline)."""
        weights = {e.name: max(float(e.weight), 0.0) for e in self.experiments}
        total = sum(weights.values())
        if total <= 0:
            return {"baseline": 1.0, **{name: 0.0 for name in weights}}
        rest = 1.0 - self.baseline_fraction
        shares = {"baseline": self.baseline_fraction}
        for name, weight in weights.items():
            shares[name] = rest * weight / total
        return shares

    def lines(self) -> list[str]:
        if self.empty:
            return [f"plan {self.version}: all trials nominal"
                    f"{f' ({self.note})' if self.note else ''}"]
        shares = self.shares()
        out = [f"plan {self.version}: baseline {shares['baseline']:.0%}"]
        for e in self.experiments:
            out.append(f"  {shares[e.name]:.0%} {e.name} -- {e.reason}")
        return out


def _confidence(rng: np.random.Generator, hits: int, trials: int, rest_hits: int,
                rest_trials: int) -> tuple[float, float, float]:
    """Posterior means and P(rate > rest rate), Beta(1, 1) priors."""
    a = rng.beta(1 + hits, 1 + trials - hits, _POSTERIOR_DRAWS)
    b = rng.beta(1 + rest_hits, 1 + rest_trials - rest_hits, _POSTERIOR_DRAWS)
    return ((1 + hits) / (2 + trials), (1 + rest_hits) / (2 + rest_trials),
            float(np.mean(a > b)))


def _attribute(outcomes: Sequence[TrialOutcome], mode: str, config: FailureCurriculumConfig,
               rng: np.random.Generator, current: frozenset[str]) -> list[Attribution]:
    def hit(o: TrialOutcome) -> bool:
        return (o.mode != SUCCESS) if mode == ANY_FAILURE else o.mode == mode

    candidates = []
    tested = 0
    for source in SOURCES:
        kinds = sorted({k for o in outcomes for k in active_kinds(o.offsets(source)[1])})
        for kind in kinds:
            labels = [bin_of(kind, *o.offsets(source), sectors=config.direction_sectors,
                             min_fraction=config.min_direction_fraction) for o in outcomes]
            for value in bins(kind, config.direction_sectors):
                inside = [o for o, b in zip(outcomes, labels) if b == value]
                rest = [o for o, b in zip(outcomes, labels) if b is not None and b != value]
                if len(inside) < config.min_region_trials or not rest:
                    continue
                hits = sum(hit(o) for o in inside)
                rest_hits = sum(hit(o) for o in rest)
                rate, rest_rate, confidence = _confidence(
                    rng, hits, len(inside), rest_hits, len(rest))
                if rate - rest_rate >= config.min_lift:
                    region = Region(source, kind, value, sectors=config.direction_sectors,
                                    min_fraction=config.min_direction_fraction)
                    candidates.append(Attribution(
                        mode=mode, region=region, trials=len(inside), hits=hits,
                        rest_trials=len(rest), rest_hits=rest_hits, rate=rate,
                        rest_rate=rest_rate, confidence=confidence,
                        continued=region.label() in current))
                tested += 1
    # Many regions are tested per mode; min_confidence holds for all of them
    # together (Bonferroni), or noise in a 30-trial window gets blamed.
    threshold = 1.0 - (1.0 - config.min_confidence) / max(tested, 1)
    return [a for a in candidates
            if a.confidence >= (config.min_confidence if a.continued else threshold)]


def analyze(outcomes: Sequence[TrialOutcome], config: FailureCurriculumConfig, *,
            current: Sequence[Region] = (), attribute: bool = True) -> Analysis:
    """``current``: the regions the plan in force focuses on (see the module doc).

    ``attribute=False`` (``method: continuous``) skips blaming regions.
    """
    rng = np.random.default_rng(config.seed)
    focused = frozenset(region.label() for region in current)
    modes: dict[str, int] = {}
    for o in outcomes:
        if o.mode != SUCCESS:
            modes[o.mode] = modes.get(o.mode, 0) + 1
    frequent = [m for m, n in sorted(modes.items()) if n >= config.min_failures]
    attributions: list[Attribution] = []
    unexplained = []
    for mode in frequent if attribute else ():
        found = _attribute(outcomes, mode, config, rng, focused)
        attributions += found
        if not found:
            unexplained.append(mode)
    if attribute and sum(modes.values()) >= config.min_failures and len(modes) > 1:
        attributions += _attribute(outcomes, ANY_FAILURE, config, rng, focused)
    attributions.sort(key=lambda a: (-a.hits * a.lift, -a.confidence, a.region.label()))
    experiments: dict[str, tuple[int, int]] = {}
    for o in outcomes:
        trials, successes = experiments.get(o.experiment, (0, 0))
        experiments[o.experiment] = (trials + 1, successes + int(o.succeeded))
    misses = {}
    for mode in modes:
        points = [o.detail["miss_world_xy_mm"] for o in outcomes
                  if o.mode == mode and "miss_world_xy_mm" in o.detail]
        if points:
            misses[mode] = tuple(float(v) for v in np.median(np.asarray(points), axis=0))
    baseline = [o for o in outcomes if o.baseline]
    return Analysis(
        trials=len(outcomes),
        successes=sum(o.succeeded for o in outcomes),
        baseline_trials=len(baseline),
        baseline_successes=sum(o.succeeded for o in baseline),
        modes=modes,
        attributions=tuple(attributions),
        unexplained=tuple(unexplained),
        experiments=experiments,
        misses=misses,
    )


def plan(analysis: Analysis, config: FailureCurriculumConfig, *, version: int) -> Plan:
    """The heuristic planner: focus on blamed regions, probe unexplained modes."""
    if analysis.trials < config.min_trials:
        return Plan(version, (), config.baseline_fraction,
                    note=f"{analysis.trials}/{config.min_trials} trials so far")
    experiments: list[Experiment] = []
    seen: set[str] = set()
    for a in analysis.attributions:
        label = a.region.label()
        if label in seen:
            continue
        seen.add(label)
        experiments.append(Experiment(
            name=f"focus:{label}", kind="focus", mode=a.mode, weight=float(a.hits),
            reason=a.describe(), region=a.region))
        if len(experiments) >= config.max_experiments:
            break
    for mode in analysis.unexplained:
        if len(experiments) >= config.max_experiments:
            break
        probe = config.probes.get(mode)
        if not probe:
            continue
        experiments.append(Experiment(
            name=f"probe:{mode}", kind="probe", mode=mode,
            weight=float(analysis.modes[mode]),
            reason=f"{analysis.modes[mode]} {mode} in {analysis.trials} trials, no region "
                   "explains them", probe=probe))
    note = "" if experiments else (
        "no failure mode is concentrated anywhere" if analysis.failures else "no failures")
    return Plan(version, tuple(experiments), config.baseline_fraction, note=note)


def _region(item: Any, config: FailureCurriculumConfig) -> Region:
    if isinstance(item, Region):
        source, kind, value = item.source, item.kind, item.bin
    elif isinstance(item, Mapping):
        source, kind, value = item.get("source"), item.get("kind"), item.get("bin")
    else:
        raise ValueError(f"a region must be a Region or a mapping, got {item!r}")
    if source not in SOURCES or kind not in KINDS:
        raise ValueError(f"unknown region {source}.{kind}; sources {list(SOURCES)}, "
                         f"kinds {list(KINDS)}")
    if not isinstance(value, (int, np.integer)) or int(value) not in bins(
            kind, config.direction_sectors):
        raise ValueError(f"region {source}.{kind} has no bin {value!r}")
    return Region(source, kind, int(value), sectors=config.direction_sectors,
                  min_fraction=config.min_direction_fraction)


def _experiment(item: Any, config: FailureCurriculumConfig) -> Experiment:
    if isinstance(item, Experiment):
        item = {"name": item.name, "kind": item.kind, "mode": item.mode,
                "weight": item.weight, "reason": item.reason, "region": item.region,
                "probe": item.probe}
    if not isinstance(item, Mapping) or not item.get("name"):
        raise ValueError(f"an experiment needs at least a name, got {item!r}")
    region = _region(item["region"], config) if item.get("region") is not None else None
    probe = parse_probe(f"planner experiment {item['name']!r} probe", item.get("probe") or {})
    kind = str(item.get("kind", "focus" if region is not None else "probe"))
    if kind not in ("focus", "probe"):
        raise ValueError(f"experiment {item['name']!r}: kind must be focus or probe")
    if region is None and not probe:
        raise ValueError(f"experiment {item['name']!r} has neither a region nor a probe")
    weight = float(item.get("weight", 1.0))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"experiment {item['name']!r}: weight must be finite and >= 0")
    return Experiment(name=str(item["name"]), kind=kind,
                      mode=str(item.get("mode", ANY_FAILURE)), weight=weight,
                      reason=str(item.get("reason", "planner plugin")), region=region,
                      probe=probe)


def plan_from_plugin(value: Any, config: FailureCurriculumConfig, *, version: int) -> Plan:
    """A plugin's :class:`Plan`, or ``{"experiments": [...], "baseline_fraction": f}``.

    Each experiment: ``name``, and a ``region`` (``{source, kind, bin}``) and/or
    a ``probe`` (as in ``failure_curriculum.probes``); optionally ``kind``,
    ``mode``, ``weight`` and ``reason``. Anything malformed raises ValueError,
    and the caller falls back to the heuristic plan.
    """
    if isinstance(value, Plan):
        value = {"experiments": value.experiments,
                 "baseline_fraction": value.baseline_fraction, "note": value.note}
    if not isinstance(value, Mapping):
        raise ValueError(f"a planner must return a Plan or a mapping, got {type(value).__name__}")
    experiments = tuple(_experiment(item, config) for item in value.get("experiments") or ())
    if len({e.name for e in experiments}) != len(experiments):
        raise ValueError("experiment names must be unique")
    fraction = float(value.get("baseline_fraction", config.baseline_fraction))
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"baseline_fraction must be in [0, 1], got {fraction}")
    return Plan(version, experiments, fraction, note=str(value.get("note", "")))


__all__ = ["ANY_FAILURE", "Analysis", "Attribution", "Experiment", "Plan", "analyze", "plan",
           "plan_from_plugin"]
