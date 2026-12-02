"""Regions of the randomization space, and sampling inside one.

Each trial draws two offsets, uniform within half-ranges: the start pose's and
the socket pose's the policy observes (noise; success uses the true pose).
Both are world-frame ``x, y, z, roll, pitch, yaw``. A region is one condition
on one of them:

``direction``    the x-y offset points into one of ``sectors`` sectors
                 (sector 0 centred on +x); offsets below
                 ``min_direction_fraction`` of the half-range have none.
``distance``     the x-y offset's size (Chebyshev: max |x|/hx, |y|/hy) in
                 thirds by probability -- inner, middle, outer third of the
                 draws -- so every region gets as many nominal trials.
``z`` ... ``yaw`` the scalar offset in the negative, middle or positive third.

Regions are relative to the half-ranges the trial was drawn from, so they mean
the same thing when a ramp curriculum widens the ranges. A focused trial is
drawn from the nominal distribution conditioned on its region (rejection
sampling), so everything outside the condition stays as nominal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

SOURCES = ("start", "socket")
SCALARS = {"z": 2, "roll": 3, "pitch": 4, "yaw": 5}
KINDS = ("direction", "distance", *SCALARS)
DISTANCE_LABELS = ("small", "medium", "large")
SIGN_LABELS = ("-", "0", "+")
_COMPASS = ("+x", "+x+y", "+y", "-x+y", "-x", "-x-y", "-y", "+x-y")
#: Rejection-sampling attempts before a region is given up as unreachable.
MAX_DRAWS = 20000


def radius_fraction(offset: np.ndarray, noise: np.ndarray) -> float:
    """Chebyshev size of the x-y offset relative to its half-ranges, 0..1."""
    fractions = [abs(float(offset[i])) / float(noise[i]) for i in (0, 1) if noise[i] > 0]
    return max(fractions) if fractions else 0.0


@dataclass(frozen=True)
class Region:
    source: str
    kind: str
    bin: int
    #: direction only.
    sectors: int = 8
    min_fraction: float = 0.35

    def label(self) -> str:
        if self.kind == "direction":
            name = (_COMPASS[self.bin] if self.sectors == 8
                    else f"{self.bin * 360.0 / self.sectors:.0f}deg")
        elif self.kind == "distance":
            name = DISTANCE_LABELS[self.bin]
        else:
            name = SIGN_LABELS[self.bin]
        return f"{self.source}.{self.kind}={name}"

    def contains(self, offset: np.ndarray, noise: np.ndarray) -> bool:
        return bin_of(self.kind, offset, noise, sectors=self.sectors,
                      min_fraction=self.min_fraction) == self.bin


def active_kinds(noise: np.ndarray) -> tuple[str, ...]:
    """The kinds a source's half-ranges actually randomize."""
    kinds = []
    if noise[0] > 0 or noise[1] > 0:
        kinds += ["direction", "distance"]
    kinds += [name for name, axis in SCALARS.items() if noise[axis] > 0]
    return tuple(kinds)


def bin_of(kind: str, offset: np.ndarray, noise: np.ndarray, *, sectors: int,
           min_fraction: float) -> Optional[int]:
    """The bin of ``offset`` for ``kind``, or None (not randomized / no direction)."""
    if kind == "direction":
        if not (noise[0] > 0 or noise[1] > 0):
            return None
        if radius_fraction(offset, noise) < min_fraction:
            return None
        angle = math.atan2(float(offset[1]), float(offset[0]))
        width = 2.0 * math.pi / sectors
        return int(math.floor((angle + width / 2.0) / width)) % sectors
    if kind == "distance":
        if not (noise[0] > 0 or noise[1] > 0):
            return None
        fraction = radius_fraction(offset, noise)
        # Uniform in a box, P(r < t) = t^2 (t with one axis): equal thirds of draws.
        quantile = fraction ** 2 if noise[0] > 0 and noise[1] > 0 else fraction
        return min(int(quantile * 3.0), 2)
    axis = SCALARS[kind]
    if noise[axis] <= 0:
        return None
    signed = float(offset[axis]) / float(noise[axis])
    return 0 if signed < -1.0 / 3.0 else (2 if signed > 1.0 / 3.0 else 1)


def bins(kind: str, sectors: int) -> range:
    return range(sectors if kind == "direction" else 3)


def uniform(rng: np.random.Generator, noise: np.ndarray) -> np.ndarray:
    """One offset, uniform within the half-ranges (as Phase 1 draws them)."""
    noise = np.asarray(noise, np.float64)
    return rng.uniform(-1.0, 1.0, size=6) * noise


def sample_in(rng: np.random.Generator, noise: np.ndarray,
              region: Optional[Region]) -> Optional[np.ndarray]:
    """An offset drawn from ``noise`` conditioned on ``region``; None if unreachable."""
    if region is None:
        return uniform(rng, noise)
    for _ in range(MAX_DRAWS):
        offset = uniform(rng, noise)
        if region.contains(offset, noise):
            return offset
    return None


__all__ = ["KINDS", "MAX_DRAWS", "Region", "SOURCES", "active_kinds", "bin_of", "bins",
           "radius_fraction", "sample_in", "uniform"]
