"""Detectors: who says a rollout is failing, or about to.

Each detector is called once per policy tick with an :class:`InterventionContext`
and returns None/False to carry on, or True/a reason string to intervene.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .config import InterventionConfig, InterventionError


@dataclass
class InterventionContext:
    """What a detector, good-state function or planner is given each tick."""

    step: int
    record: Any
    flange_pose: Any
    tcp_pose: Any
    targets: Any
    interventions_so_far: int
    #: :class:`~.features.TrialTrace` of this trial so far (None if unavailable).
    trace: Any = None


def load_callable(spec: str) -> Callable[..., Any]:
    """``python:package.module:function`` -> the function."""
    _, module, name = spec.split(":", 2)
    return getattr(importlib.import_module(module), name)


def as_reason(result: Any) -> Optional[str]:
    """A detector's verdict as a reason string, or None for "keep going"."""
    if result is None or result is False:
        return None
    if result is True:
        return "detector"
    return str(result)


class ContactForceDetector:
    """|F| at the TCP above a threshold for N consecutive ticks."""

    def __init__(self, threshold_n: float, steps: int) -> None:
        self._threshold = float(threshold_n)
        self._steps = max(int(steps), 1)
        self._count = 0

    def reset(self) -> None:
        self._count = 0

    def __call__(self, context: InterventionContext) -> Optional[str]:
        try:
            wrench = np.asarray(context.record["robot"]["ext_wrench_tcp"], np.float64)
        except (KeyError, TypeError):
            return None
        force = float(np.linalg.norm(wrench[:3])) if np.all(np.isfinite(wrench[:3])) else 0.0
        self._count = self._count + 1 if force > self._threshold else 0
        if self._count >= self._steps:
            self._count = 0
            return f"contact force {force:.0f} N > {self._threshold:g} N for {self._steps} steps"
        return None


class StallDetector:
    """In contact for ``steps`` ticks without going ``progress_m`` deeper.

    The dominant failure: the plug lands beside the opening and rests on the
    rim (or enters and jams) until the trial times out.
    """

    def __init__(self, steps: int, progress_m: float) -> None:
        self._steps = int(steps)
        self._progress = float(progress_m)

    def __call__(self, context: InterventionContext) -> Optional[str]:
        trace = context.trace
        if trace is None or not trace.stalled(self._steps, self._progress):
            return None
        return (f"stalled: in contact {trace.run} ticks, less than "
                f"{self._progress * 1e3:g} mm deeper in the last {self._steps}")


class PredictorDetector:
    """The library's early-failure model, evaluated once per contact.

    Fires when, ``contact_steps`` ticks into a contact, the predicted
    probability of failing reaches the threshold (chosen offline for high
    precision, so it fires only when confident).
    """

    def __init__(self, predictor: Any, calibration: Callable[[], Any],
                 threshold: Optional[float] = None) -> None:
        self._predictor = predictor
        self._calibration = calibration
        self._threshold = float(threshold if threshold is not None else predictor.threshold)

    def __call__(self, context: InterventionContext) -> Optional[str]:
        trace = context.trace
        if trace is None or trace.run != self._predictor.contact_steps:
            return None
        calibration = self._calibration()
        if calibration is None:
            return None
        from .predictor import contact_features

        features = trace.features()
        x = contact_features(features, len(features.tip) - 1, self._predictor.contact_steps,
                             calibration)
        if x is None:
            return None
        p = self._predictor.probability(x)
        if p < self._threshold:
            return None
        return (f"predicted failure p={p:.2f} >= {self._threshold:.2f} "
                f"after {self._predictor.contact_steps} contact ticks")


class AnyDetector:
    """Several detectors; the first to fire gives the reason."""

    def __init__(self, detectors: Sequence[Callable[[InterventionContext], Any]]) -> None:
        self.detectors = list(detectors)

    def reset(self) -> None:
        for detector in self.detectors:
            if hasattr(detector, "reset"):
                detector.reset()

    def __call__(self, context: InterventionContext) -> Optional[str]:
        # Every detector sees every tick (counters must keep counting).
        reasons = [as_reason(detector(context)) for detector in self.detectors]
        return next((r for r in reasons if r is not None), None)


def make_detector(
    config: InterventionConfig,
    *,
    predictor: Any = None,
    calibration: Optional[Callable[[], Any]] = None,
) -> Optional[AnyDetector]:
    """The in-process detectors, or None for external requests only."""
    detectors: list[Callable[[InterventionContext], Any]] = []
    for name in config.detector:
        if name == "service":
            continue
        if name == "contact_force":
            detectors.append(ContactForceDetector(config.contact_force_n,
                                                  config.contact_force_steps))
        elif name == "stall":
            detectors.append(StallDetector(config.stall_steps, config.stall_progress_m))
        elif name == "predictor":
            if predictor is None or calibration is None:
                raise InterventionError(
                    "detector 'predictor': the library has no early-failure model "
                    "(rebuild it from recordings with both successes and failures)"
                )
            detectors.append(PredictorDetector(predictor, calibration,
                                               config.predictor_threshold))
        else:
            detectors.append(load_callable(name))
    return AnyDetector(detectors) if detectors else None
