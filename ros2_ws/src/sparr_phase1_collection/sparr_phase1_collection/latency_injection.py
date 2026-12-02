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

That is ``mode: observation``. ``mode: transport`` instead models samples that
arrive ``d`` ms late but keep their stamps: a stream's *available* samples are
those stamped at or before ``reference - d``. ``sync: latest`` gives the policy
the newest available sample of each stream; ``sync: aligned`` takes the oldest
of those newest stamps as a pivot and gives each stream's available sample
nearest the pivot. No stream ever gets a sample newer than its limit.

Independently of the streams, ``inference_delay_ms`` sleeps before the command
is published, ``stale_action_discard_ms`` drops a command that is published
too long after its tick started, and ``compose_on_true_pose`` builds the
command from the newest robot pose instead of the observed (delayed) one.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Deque, Generic, Optional, Sequence, TypeVar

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

#: The fields that are a per-stream delay in ms.
STREAM_FIELDS = ("robot_state_ms", "wrist_1_ms", "wrist_2_ms")
MODES = ("observation", "transport")
SYNCS = ("latest", "aligned")

#: ``name=value`` names for the settings that are not a stream delay.
SETTING_OVERRIDES: dict[str, str] = {
    "mode": "mode",
    "sync": "sync",
    "inference_delay": "inference_delay_ms",
    "inference_delay_p": "inference_delay_probability",
    "sad": "stale_action_discard_ms",
    "compose_true_pose": "compose_on_true_pose",
    "seed": "seed",
}
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


class LatencyInjectionError(ValueError):
    """An injected-latency setting is invalid."""


@dataclass(frozen=True)
class LatencyInjectionConfig:
    """Injected latency settings. Everything is off by default."""

    #: Delay added to each observation stream, in milliseconds. 0 is off.
    robot_state_ms: float = 0.0
    wrist_1_ms: float = 0.0
    wrist_2_ms: float = 0.0
    #: How the stream delays are applied: "observation" or "transport".
    mode: str = "observation"
    #: Transport mode only: "latest" or "aligned".
    sync: str = "latest"
    #: Sleep this long between composing the action and publishing it.
    inference_delay_ms: float = 0.0
    #: Chance, per tick, that the inference delay is applied.
    inference_delay_probability: float = 1.0
    #: Drop a command published later than this after its tick began. 0 is off.
    stale_action_discard_ms: float = 0.0
    #: Build the command from the newest robot pose, not the observed one.
    compose_on_true_pose: bool = False
    #: Seed of the inference-delay draw.
    seed: int = 0

    @property
    def streams_enabled(self) -> bool:
        """Whether any observation stream is delayed."""

        return any(_positive(getattr(self, name)) for name in STREAM_FIELDS)

    @property
    def action_enabled(self) -> bool:
        """Whether the inference delay or the stale-action discard is on."""

        return _positive(self.inference_delay_ms) or _positive(self.stale_action_discard_ms)

    @property
    def enabled(self) -> bool:
        return self.streams_enabled or self.action_enabled

    @property
    def transport(self) -> bool:
        return self.streams_enabled and self.mode == "transport"

    @property
    def aligned(self) -> bool:
        return self.transport and self.sync == "aligned"

    @property
    def needs_state_history(self) -> bool:
        """Whether an older robot state than the newest can be observed."""

        return _positive(self.robot_state_ms) or self.aligned

    @property
    def robot_state_ns(self) -> int:
        return int(round(self.robot_state_ms * 1.0e6))

    def camera_ns(self, camera_name: str) -> int:
        """Delay of one camera; 0 for a camera this section does not name."""

        if f"{camera_name}_ms" not in STREAM_FIELDS:
            return 0
        return int(round(float(getattr(self, f"{camera_name}_ms")) * 1.0e6))

    @property
    def max_ns(self) -> int:
        return int(round(max(getattr(self, name) for name in STREAM_FIELDS) * 1.0e6))

    @property
    def inference_delay_ns(self) -> int:
        return int(round(self.inference_delay_ms * 1.0e6))

    @property
    def stale_action_discard_ns(self) -> int:
        return int(round(self.stale_action_discard_ms * 1.0e6))

    def errors(self) -> list[str]:
        """Human-readable problems; empty when the section is valid."""

        problems = []
        for name in (*STREAM_FIELDS, "inference_delay_ms", "stale_action_discard_ms"):
            value = getattr(self, name)
            if not _is_number(value):
                problems.append(f"latency_injection.{name} must be a number")
            elif not math.isfinite(value) or not 0.0 <= value <= MAX_DELAY_MS:
                problems.append(
                    f"latency_injection.{name} must be between 0 and "
                    f"{MAX_DELAY_MS:g} ms, got {value!r}"
                )
        if self.mode not in MODES:
            problems.append(f"latency_injection.mode must be one of {MODES}, got {self.mode!r}")
        if self.sync not in SYNCS:
            problems.append(f"latency_injection.sync must be one of {SYNCS}, got {self.sync!r}")
        probability = self.inference_delay_probability
        if not _is_number(probability) or not 0.0 <= probability <= 1.0:
            problems.append(
                "latency_injection.inference_delay_probability must be between 0 and 1, "
                f"got {probability!r}"
            )
        if not isinstance(self.compose_on_true_pose, bool):
            problems.append("latency_injection.compose_on_true_pose must be true or false")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            problems.append(
                f"latency_injection.seed must be a non-negative integer, got {self.seed!r}"
            )
        return problems

    def as_attrs(self) -> dict[str, float]:
        """The stream delays as flat HDF5 attributes."""

        return {f"latency_injection_{name}": float(getattr(self, name)) for name in STREAM_FIELDS}

    def setting_attrs(self) -> dict[str, Any]:
        """Every other setting as flat HDF5 attributes (strings and scalars)."""

        return {
            "latency_setting_mode": str(self.mode),
            "latency_setting_sync": str(self.sync),
            "latency_setting_inference_delay_ms": float(self.inference_delay_ms),
            "latency_setting_inference_delay_probability": float(
                self.inference_delay_probability
            ),
            "latency_setting_stale_action_discard_ms": float(self.stale_action_discard_ms),
            "latency_setting_compose_on_true_pose": bool(self.compose_on_true_pose),
            "latency_setting_seed": int(self.seed),
        }


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _positive(value: Any) -> bool:
    return _is_number(value) and value > 0.0


def _parse_setting(field_name: str, pair: str, raw: str) -> Any:
    text = raw.strip().lower()
    try:
        if field_name in ("mode", "sync"):
            return text
        if field_name == "compose_on_true_pose":
            if text in _TRUE:
                return True
            if text in _FALSE:
                return False
            raise ValueError(text)
        if field_name == "seed":
            return int(text)
        return float(text)
    except ValueError as error:
        raise LatencyInjectionError(f"latency override {pair!r} has an invalid value") from error


def apply_override(config: LatencyInjectionConfig, text: str) -> LatencyInjectionConfig:
    """``config`` with ``name=value`` pairs applied, e.g. ``"wrist_1=50,robot=20"``.

    Stream delays in ms: ``robot_state`` (or ``robot``), ``wrist_1``,
    ``wrist_2``, ``cameras`` (both cameras) and ``all`` (all three). Settings:
    ``mode=observation|transport``, ``sync=latest|aligned``,
    ``inference_delay=<ms>``, ``inference_delay_p=<0..1>``, ``sad=<ms>``,
    ``compose_true_pose=0|1`` and ``seed=<int>``. Later pairs win. Empty text
    returns ``config`` unchanged.
    """

    values: dict[str, Any] = {}
    for pair in (part.strip() for part in text.replace(";", ",").split(",")):
        if not pair:
            continue
        name, separator, raw = pair.partition("=")
        name = name.strip()
        if separator and name in SETTING_OVERRIDES:
            field_name = SETTING_OVERRIDES[name]
            values[field_name] = _parse_setting(field_name, pair, raw)
            continue
        if not separator or name not in OVERRIDE_TARGETS:
            raise LatencyInjectionError(
                f"latency override {pair!r} is not name=value with name in "
                f"{sorted((*OVERRIDE_TARGETS, *SETTING_OVERRIDES))}"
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


def newest_at_or_before(stamps: Sequence[int], limit_ns: int) -> Optional[int]:
    """Index of the newest of the ascending ``stamps`` at or before ``limit_ns``.

    Falls back to the oldest (index 0) when every stamp is newer, as just
    after start-up, and to None when there are no stamps.
    """

    if not stamps:
        return None
    return max(bisect_right(stamps, limit_ns) - 1, 0)


def nearest_at_or_before(stamps: Sequence[int], target_ns: int, limit_ns: int) -> Optional[int]:
    """Index of the stamp nearest ``target_ns`` among those at or before ``limit_ns``.

    A tie goes to the older stamp. Same fallbacks as :func:`newest_at_or_before`.
    """

    last = newest_at_or_before(stamps, limit_ns)
    if last is None:
        return None
    upper = min(bisect_right(stamps, target_ns), last)
    lower = max(upper - 1, 0)
    if abs(stamps[upper] - target_ns) < abs(stamps[lower] - target_ns):
        return upper
    return lower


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

    def nearest_at_or_before(self, target_ns: int, limit_ns: int) -> Optional[TimedSample[T]]:
        """State nearest ``target_ns`` among those stamped at or before ``limit_ns``."""

        index = nearest_at_or_before(
            [sample.stamp_ns for sample in self._samples], target_ns, limit_ns
        )
        return None if index is None else self._samples[index]


def describe(config: Any) -> str:
    """One line for the log."""

    if not config.enabled and not config.compose_on_true_pose:
        return "latency injection: off"
    parts = []
    if config.streams_enabled:
        how = "observation mode"
        if config.transport:
            how = f"transport mode, sync={config.sync}"
        parts.append(
            f"policy observations delayed ({how}) by "
            f"robot_state={config.robot_state_ms:g} ms, wrist_1={config.wrist_1_ms:g} ms, "
            f"wrist_2={config.wrist_2_ms:g} ms"
        )
    if config.inference_delay_ms > 0.0:
        parts.append(
            f"inference delay {config.inference_delay_ms:g} ms with probability "
            f"{config.inference_delay_probability:g} (seed {config.seed})"
        )
    if config.stale_action_discard_ms > 0.0:
        parts.append(
            f"commands later than {config.stale_action_discard_ms:g} ms after their tick "
            "are discarded"
        )
    if config.compose_on_true_pose:
        parts.append("commands composed on the newest robot pose")
    return (
        "latency injection: ON, " + "; ".join(parts)
        + " (guards, success check and resets use undelayed data)"
    )
