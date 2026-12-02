"""``method: continuous``: draw more trials where nearby trials failed.

Instead of blaming regions, each source of randomization -- the start offset,
and the socket-pose noise -- gets a smooth failure probability over its
offsets, from the trials in the window:

    f(x) = (n0 * p + sum_i k_i(x) * failed_i) / (n0 + sum_i k_i(x))
    k_i(x) = exp(-|x - x_i|^2 / (2 h^2))

Offsets are in units of the current half-ranges, randomized axes only; ``p`` is
the window's failure rate and ``n0`` is ``prior_trials``. Each trial leaves a
bump of width ``h`` around its offsets: a failure raises ``f`` there, a success
lowers it, and the effect fades with distance. Far from every trial, or with
no trials, ``f = p`` everywhere: the draw is the nominal (uniform) one. ``f`` is
a share of nearby outcomes, so drawing more trials somewhere does not by itself
raise it there -- only failing there does.

``bandwidth: auto`` (default) chooses ``h`` for each source every time, from
:data:`BANDWIDTHS` or none at all (a flat map): each trial's outcome is
predicted from the others (leave-one-out), and bumps are used only if they
predict better than the flat map by ``min_gain`` nats. Failures spread evenly
leave the map flat; a cluster gives bumps about its size. A fixed bandwidth
always uses bumps of that width.

A ``density`` trial draws each source's offset with probability proportional
to ``nominal(x) * f(x) ** sharpness`` (sampling-importance-resampling over
:data:`CANDIDATES` nominal draws). The sources are drawn independently, so an
interaction (fails only when the start is +x *and* the socket noise -x) is not
modelled -- regions do not model it either.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .config import ContinuousConfig, FailureCurriculumConfig
from .modes import TrialOutcome
from .regions import SOURCES, Region, active_kinds, bin_of, bins

#: Bump widths ``auto`` chooses from, as a fraction of the half-range.
BANDWIDTHS = (0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
#: Nominal draws a density draw is resampled from.
CANDIDATES = 4096
_AXIS_NAMES = ("x", "y", "z", "roll", "pitch", "yaw")


def _smooth(z: np.ndarray, points: np.ndarray, failed: np.ndarray, bandwidth: float,
            prior_trials: float, prior: float) -> np.ndarray:
    d2 = np.sum((z[:, None, :] - points[None, :, :]) ** 2, axis=-1)
    k = np.exp(-d2 / (2.0 * bandwidth * bandwidth))
    return (prior_trials * prior + k @ failed) / (prior_trials + k.sum(axis=1))


def _held_out(k: np.ndarray, failed: np.ndarray, prior_trials: float) -> float:
    """Log-likelihood of each outcome predicted from the others (``k``: n x n weights)."""
    n = len(failed)
    k = k.copy()
    np.fill_diagonal(k, 0.0)
    prior = (failed.sum() - failed + 1.0) / (n - 1 + 2.0)
    f = (prior_trials * prior + k @ failed) / (prior_trials + k.sum(axis=1))
    f = np.clip(f, 1e-9, 1.0 - 1e-9)
    return float(np.sum(failed * np.log(f) + (1.0 - failed) * np.log(1.0 - f)))


def choose_bandwidth(points: np.ndarray, failed: np.ndarray, *, prior_trials: float,
                     min_gain: float) -> tuple[Optional[float], float]:
    """(width or None for flat, its held-out gain over flat in nats)."""
    if len(failed) < 2 or failed.min() == failed.max():
        return None, 0.0
    d2 = np.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=-1)
    flat = _held_out(np.ones_like(d2), failed, prior_trials)
    best, best_gain = None, 0.0
    for h in BANDWIDTHS:
        gain = _held_out(np.exp(-d2 / (2.0 * h * h)), failed, prior_trials) - flat
        if gain > best_gain and gain >= min_gain:
            best, best_gain = h, gain
    return best, best_gain


@dataclass(frozen=True)
class SourceMap:
    """The failure probability over one source's offsets."""

    source: str
    #: The randomized axes (of x, y, z, roll, pitch, yaw) and their half-ranges.
    axes: tuple[int, ...]
    scale: np.ndarray
    #: The window's offsets on those axes, in half-range units, and outcomes.
    points: np.ndarray
    failed: np.ndarray
    #: The window's failure rate (Beta(1, 1) mean): f far from every trial.
    prior: float
    prior_trials: float
    sharpness: float
    #: None: flat (no width beat the flat map, or nothing to fit).
    bandwidth: Optional[float]
    #: Held-out log-likelihood gain of the chosen width over flat (auto only).
    gain: float = 0.0

    @property
    def flat(self) -> bool:
        return self.bandwidth is None or not self.axes or len(self.failed) == 0

    def failure_probability(self, offsets: Any) -> np.ndarray:
        """``f`` at world-frame offsets, shape (m, 6) (m, rad)."""
        offsets = np.atleast_2d(np.asarray(offsets, np.float64))
        if self.flat:
            return np.full(len(offsets), self.prior)
        z = offsets[:, list(self.axes)] / self.scale
        return _smooth(z, self.points, self.failed, float(self.bandwidth), self.prior_trials,
                       self.prior)

    def weights(self, offsets: Any) -> np.ndarray:
        """Draw weight relative to nominal (unnormalized): ``f ** sharpness``."""
        return self.failure_probability(offsets) ** self.sharpness


def fit(outcomes: Sequence[TrialOutcome], noise: Mapping[str, np.ndarray],
        config: ContinuousConfig) -> dict[str, SourceMap]:
    """A map per source, for offsets drawn from ``noise`` (the current half-ranges)."""
    failed = np.array([0.0 if o.succeeded else 1.0 for o in outcomes], np.float64)
    prior = (failed.sum() + 1.0) / (len(failed) + 2.0)
    maps = {}
    for source in SOURCES:
        half = np.asarray(noise[source], np.float64).reshape(6)
        axes = tuple(int(i) for i in np.flatnonzero(half > 0))
        scale = half[list(axes)]
        points = (np.array([o.offsets(source)[0][list(axes)] for o in outcomes], np.float64)
                  / scale if outcomes and axes else np.zeros((0, len(axes))))
        if not axes or not len(outcomes):
            bandwidth, gain = None, 0.0
        elif config.bandwidth == "auto":
            bandwidth, gain = choose_bandwidth(points, failed, prior_trials=config.prior_trials,
                                               min_gain=config.min_gain)
        else:
            bandwidth, gain = float(config.bandwidth), 0.0
        maps[source] = SourceMap(source, axes, scale, points, failed, float(prior),
                                 config.prior_trials, config.sharpness, bandwidth, gain)
    return maps


def _candidates(rng: np.random.Generator, noise: np.ndarray, count: int) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=(count, 6)) * np.asarray(noise, np.float64).reshape(6)


def draw(rng: np.random.Generator, maps: Mapping[str, SourceMap],
         noise: Mapping[str, np.ndarray]) -> dict[str, tuple[np.ndarray, float]]:
    """Per source: (offset, how many times its nominal density it was drawn with)."""
    out = {}
    for source in SOURCES:
        candidates = _candidates(rng, noise[source], CANDIDATES)
        source_map = maps[source]
        if source_map.flat:
            out[source] = (candidates[0], 1.0)
            continue
        weights = source_map.weights(candidates)
        index = int(rng.choice(len(weights), p=weights / weights.sum()))
        out[source] = (candidates[index], float(weights[index] / weights.mean()))
    return out


def _where(offset: np.ndarray, axes: Sequence[int]) -> str:
    parts = []
    for axis in axes:
        value = float(offset[axis])
        parts.append(f"{_AXIS_NAMES[axis]} {value * 1e3:+.1f} mm" if axis < 3
                     else f"{_AXIS_NAMES[axis]} {math.degrees(value):+.2f} deg")
    return ", ".join(parts)


def describe(maps: Mapping[str, SourceMap], noise: Mapping[str, np.ndarray],
             config: FailureCurriculumConfig) -> list[str]:
    """What the density does, per source: its shape and where its draws go."""
    rng = np.random.default_rng(0)
    lines = []
    for source in SOURCES:
        m = maps[source]
        if not m.axes:
            lines.append(f"{source}: not randomized")
            continue
        if m.flat:
            why = ("no trials yet" if not len(m.failed) else
                   "all trials alike" if m.failed.min() == m.failed.max() else
                   f"no bump width predicts outcomes {config.continuous.min_gain:g} "
                   f"nat{'' if config.continuous.min_gain == 1 else 's'} better than a flat map")
            lines.append(f"{source}: flat, drawn as nominal ({why})")
            continue
        candidates = _candidates(rng, noise[source], CANDIDATES)
        f = m.failure_probability(candidates)
        weights = f ** m.sharpness
        q = weights / weights.sum()
        peak = int(np.argmax(f))
        how = (f"bumps {m.bandwidth:g} of the half-range wide"
               + (f" (held-out gain {m.gain:.1f} nats)" if config.continuous.bandwidth == "auto"
                  else ""))
        lines.append(
            f"{source}: {how}; failure probability {f.min():.0%} to {f.max():.0%}, highest at "
            f"{_where(candidates[peak], m.axes)}, drawn {weights[peak] / weights.mean():.1f}x "
            "as often as nominal there")
        regions = []
        half = np.asarray(noise[source], np.float64)
        for kind in active_kinds(half):
            labels = np.array([
                -1 if b is None else b for b in (
                    bin_of(kind, c, half, sectors=config.direction_sectors,
                           min_fraction=config.min_direction_fraction) for c in candidates)])
            for value in bins(kind, config.direction_sectors):
                inside = labels == value
                nominal = float(inside.mean())
                if nominal > 0:
                    regions.append((float(q[inside].sum()) / nominal, float(q[inside].sum()),
                                    nominal, Region(source, kind, value,
                                                    sectors=config.direction_sectors,
                                                    min_fraction=config.min_direction_fraction)))
        top = [r for r in sorted(regions, key=lambda r: -r[0]) if r[0] >= 1.25][:3]
        if top:
            lines.append("  most drawn: " + ", ".join(
                f"{region.label()} {share:.0%} (nominal {nominal:.0%})"
                for _, share, nominal, region in top))
    return lines


__all__ = ["BANDWIDTHS", "CANDIDATES", "SourceMap", "choose_bandwidth", "describe", "draw", "fit"]
