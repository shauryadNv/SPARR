# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Artificial observation latency, per stream.

With a delay of ``d`` ms on a stream, each control tick gives the policy the
sample of that stream the collector would have selected ``d`` ms earlier:

* robot state: the newest state stamped at or before ``reference - d``;
* a camera: the frame closest to ``reference - d``,

where ``reference`` is the stamp of the newest robot state, which is what the
collector matches camera frames to without any injected delay. Delays are
independent, so one camera alone skews the two cameras, both cameras skew
cameras against the robot, and all three delay the whole observation.

Only what the policies observe is delayed. The freshness guards, the success
check, the runaway guard and the reset motions keep using the newest samples.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, fields, replace
from typing import Any, Deque, Generic, Optional, TypeVar

#: Largest delay accepted per stream. The camera buffer keeps about 4 s.
MAX_DELAY_MS = 1000.0

#: ``name=ms`` names accepted by :func:`apply_override`, and the fields each sets.
OVERRIDE_TARGETS: dict[str, tuple[str, ...]] = {
    "robot_state": ("robot_state_ms",),
    "robot": ("robot_state_ms",),
    "wrist_1": ("wrist_1_ms",),
    "wrist_2": ("wrist_2_ms",),
    "cameras": ("wrist_1_ms", "wrist_2_ms"),
    "all": ("robot_state_ms", "wrist_1_ms", "wrist_2_ms"),
}


class LatencyInjectionError(ValueError):
    """An injected-latency setting is invalid."""


@dataclass(frozen=True)
class LatencyInjectionConfig:
    """Delay added to each observation stream, in milliseconds. 0 is off."""

    robot_state_ms: float = 0.0
    wrist_1_ms: float = 0.0
    wrist_2_ms: float = 0.0

    @property
    def enabled(self) -> bool:
        return any(getattr(self, f.name) > 0.0 for f in fields(self))

    @property
    def robot_state_ns(self) -> int:
        return int(round(self.robot_state_ms * 1.0e6))

    def camera_ns(self, camera_name: str) -> int:
        """Delay of one camera; 0 for a camera this section does not name."""

        return int(round(float(getattr(self, f"{camera_name}_ms", 0.0)) * 1.0e6))

    @property
    def max_ns(self) -> int:
        return int(round(max(getattr(self, f.name) for f in fields(self)) * 1.0e6))

    def errors(self) -> list[str]:
        """Human-readable problems; empty when the section is valid."""

        problems = []
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"latency_injection.{f.name} must be a number")
            elif not math.isfinite(value) or not 0.0 <= value <= MAX_DELAY_MS:
                problems.append(
                    f"latency_injection.{f.name} must be between 0 and "
                    f"{MAX_DELAY_MS:g} ms, got {value!r}"
                )
        return problems

    def as_attrs(self) -> dict[str, float]:
        """The delays as flat HDF5 attributes."""

        return {
            f"latency_injection_{f.name}": float(getattr(self, f.name))
            for f in fields(self)
        }


def apply_override(config: LatencyInjectionConfig, text: str) -> LatencyInjectionConfig:
    """``config`` with ``name=ms`` pairs applied, e.g. ``"wrist_1=50,robot=20"``.

    Names: ``robot_state`` (or ``robot``), ``wrist_1``, ``wrist_2``, ``cameras``
    (both cameras) and ``all`` (all three). Later pairs win. Empty text
    returns ``config`` unchanged.
    """

    values: dict[str, float] = {}
    for pair in (part.strip() for part in text.replace(";", ",").split(",")):
        if not pair:
            continue
        name, separator, raw = pair.partition("=")
        name = name.strip()
        if not separator or name not in OVERRIDE_TARGETS:
            raise LatencyInjectionError(
                f"latency override {pair!r} is not name=ms with name in "
                f"{sorted(OVERRIDE_TARGETS)}"
            )
        try:
            delay_ms = float(raw)
        except ValueError as error:
            raise LatencyInjectionError(
                f"latency override {pair!r} has a non-numeric delay"
            ) from error
        for field_name in OVERRIDE_TARGETS[name]:
            values[field_name] = delay_ms
    updated = replace(config, **values)
    problems = updated.errors()
    if problems:
        raise LatencyInjectionError("; ".join(problems))
    return updated


T = TypeVar("T")


@dataclass(frozen=True)
class TimedSample(Generic[T]):
    stamp_ns: int
    receive_monotonic_ns: int
    value: T


class StateHistory(Generic[T]):
    """Recent robot states by stamp, to look up the one ``d`` ms ago.

    Not thread-safe; the collector calls it under its own lock.
    """

    def __init__(self, horizon_ns: int) -> None:
        if horizon_ns < 0:
            raise LatencyInjectionError("history horizon must be non-negative")
        self._horizon_ns = int(horizon_ns)
        self._samples: Deque[TimedSample[T]] = deque()

    def __len__(self) -> int:
        return len(self._samples)

    def append(self, stamp_ns: int, receive_monotonic_ns: int, value: T) -> None:
        """Add the newest state. A stamp that goes backwards restarts the history."""

        if self._samples and stamp_ns < self._samples[-1].stamp_ns:
            self._samples.clear()
        self._samples.append(TimedSample(int(stamp_ns), int(receive_monotonic_ns), value))
        oldest_kept = stamp_ns - self._horizon_ns
        # Keep one sample at or before the horizon so a lookup there still resolves.
        while len(self._samples) > 1 and self._samples[1].stamp_ns <= oldest_kept:
            self._samples.popleft()

    def at_or_before(self, stamp_ns: int) -> Optional[TimedSample[T]]:
        """Newest state stamped at or before ``stamp_ns``.

        Falls back to the oldest state while the history is still shorter than
        the delay (just after start-up), and to None when it is empty.
        """

        for sample in reversed(self._samples):
            if sample.stamp_ns <= stamp_ns:
                return sample
        return self._samples[0] if self._samples else None


def describe(config: Any) -> str:
    """One line for the log."""

    if not config.enabled:
        return "latency injection: off"
    return (
        "latency injection: ON, policy observations delayed by "
        f"robot_state={config.robot_state_ms:g} ms, wrist_1={config.wrist_1_ms:g} ms, "
        f"wrist_2={config.wrist_2_ms:g} ms (guards, success check and resets use "
        "undelayed data)"
    )
