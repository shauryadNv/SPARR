"""Raise task difficulty in steps as the policy earns it.

Collecting the whole of Phase 2 at the final difficulty wastes the early run:
the policy fails almost everything, the online buffer fills with failures that
share no structure, and the critic has little to separate. Collecting it all at
the easy setting produces a policy that has never seen the distribution it will
be evaluated on. A curriculum walks between the two -- start where the base
policy already mostly succeeds, and widen the randomization each time the
success rate says the current level is solved.

A level is a point on one or more linear ramps. ``start`` is level 0, ``end`` is
the last level, and the levels in between are evenly spaced, so

    start_xy_half_range_m: [0.005, 0.015] over 5 levels

gives 5, 7.5, 10, 12.5, 15 mm. Every ramped parameter advances together: a
level is a single difficulty setting, not an independent knob per parameter.

Two things this deliberately does NOT do.

It never lowers the difficulty. A level that turns out to be too hard stalls the
curriculum rather than reversing it, which keeps the recorded sequence
monotonic and easy to reason about after the fact.

It does not reuse the retry policy's window even though the gate logic is
nearly identical. The two ask different questions of the same number -- "is a
failure informative yet" versus "is this level solved" -- and want independent
thresholds, so sharing one window would couple them in a way that is invisible
at the config level.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Mapping, Optional


class CurriculumError(ValueError):
    """Raised when a curriculum cannot be configured as written."""


#: The parameters a level can ramp, and where each is applied. Every one is a
#: randomization half-range in metres, so a level is always "how much spread".
RAMPABLE = ("start_xy_half_range_m", "socket_obs_xy_half_range_m")


@dataclass(frozen=True)
class Ramp:
    """One parameter's linear walk from ``start`` to ``end`` across the levels."""

    name: str
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.name not in RAMPABLE:
            raise CurriculumError(
                f"unknown curriculum parameter {self.name!r}; "
                f"expected one of {sorted(RAMPABLE)}"
            )
        for label, value in (("start", self.start), ("end", self.end)):
            if value < 0.0:
                raise CurriculumError(f"{self.name}.{label} must not be negative")
        if self.end < self.start:
            raise CurriculumError(
                f"{self.name} must not decrease: start {self.start} > end {self.end}. "
                "The curriculum only ever raises difficulty."
            )

    def value_at(self, level: int, levels: int) -> float:
        if levels == 1:
            return self.end
        fraction = level / (levels - 1)
        return self.start + fraction * (self.end - self.start)


@dataclass(frozen=True)
class CurriculumDecision:
    """What one completed attempt did to the curriculum."""

    advanced: bool
    level: int
    levels: int
    values: Mapping[str, float]
    reason: str
    success_rate: Optional[float]

    def __str__(self) -> str:
        rate = "n/a" if self.success_rate is None else f"{self.success_rate:.0%}"
        shown = ", ".join(
            f"{name}={value * 1000.0:.2f}mm" for name, value in sorted(self.values.items())
        )
        return (
            f"{self.reason} (level {self.level + 1}/{self.levels}, "
            f"success rate {rate}){f' -> {shown}' if shown else ''}"
        )


@dataclass
class Curriculum:
    """Tracks the success rate and advances the level when it clears the bar."""

    enabled: bool = False
    levels: int = 1
    success_rate_threshold: float = 0.8
    window: int = 20
    ramps: tuple[Ramp, ...] = ()
    level: int = 0

    _outcomes: Deque[bool] = field(default_factory=deque, init=False)

    def __post_init__(self) -> None:
        if int(self.levels) < 1:
            raise CurriculumError(f"levels must be at least 1, got {self.levels}")
        if not 0.0 <= float(self.success_rate_threshold) <= 1.0:
            raise CurriculumError(
                "success_rate_threshold must be in [0, 1], got "
                f"{self.success_rate_threshold}"
            )
        if int(self.window) < 1:
            raise CurriculumError(f"window must be at least 1, got {self.window}")
        if self.enabled and not self.ramps:
            raise CurriculumError(
                "an enabled curriculum needs at least one ramped parameter"
            )
        names = [ramp.name for ramp in self.ramps]
        if len(names) != len(set(names)):
            raise CurriculumError(f"a parameter is ramped twice: {sorted(names)}")
        if not 0 <= int(self.level) < int(self.levels):
            raise CurriculumError(
                f"level {self.level} is outside 0..{self.levels - 1}"
            )
        self._outcomes = deque(maxlen=int(self.window))

    # -- state -----------------------------------------------------------

    @property
    def success_rate(self) -> Optional[float]:
        """Windowed rate, or None until the window has filled.

        None rather than 0.0 while filling, for the same reason the retry gate
        does it: a half-full window reads 100% off a few lucky trials, and
        advancing on that would skip a level the policy has not actually solved.
        """
        if len(self._outcomes) < self._outcomes.maxlen:
            return None
        return sum(self._outcomes) / len(self._outcomes)

    @property
    def final(self) -> bool:
        return self.level >= self.levels - 1

    def values(self) -> dict[str, float]:
        """The randomization half-ranges for the current level."""
        return {
            ramp.name: ramp.value_at(self.level, self.levels) for ramp in self.ramps
        }

    # -- the decision ----------------------------------------------------

    def consider(self, *, succeeded: bool) -> CurriculumDecision:
        """Judge one completed attempt. Call once per attempt with a verdict."""
        if not self.enabled:
            return self._decision(False, "curriculum disabled")

        self._outcomes.append(bool(succeeded))
        rate = self.success_rate

        if self.final:
            return self._decision(False, "already at the final level")
        if rate is None:
            return self._decision(
                False,
                f"success rate not established yet "
                f"({len(self._outcomes)}/{self._outcomes.maxlen} attempts)",
            )
        if rate < self.success_rate_threshold:
            return self._decision(
                False,
                f"success rate {rate:.0%} below the "
                f"{self.success_rate_threshold:.0%} threshold",
            )

        self.level += 1
        # Start the next level's measurement from nothing. Carrying the window
        # over would leave it full of the previous level's successes and
        # advance again on the very next attempt, walking through every level
        # in a handful of trials without ever measuring one of them.
        self._outcomes.clear()
        # Report the rate that CAUSED the advance, not the post-reset None --
        # the log line is the only record of why a level was declared solved.
        return self._decision(True, "level solved, raising difficulty", rate=rate)

    def _decision(
        self, advanced: bool, reason: str, *, rate: Optional[float] = None
    ) -> CurriculumDecision:
        return CurriculumDecision(
            advanced=advanced,
            level=self.level,
            levels=self.levels,
            values=self.values(),
            reason=reason,
            success_rate=self.success_rate if rate is None else rate,
        )

    def abandon(self) -> None:
        """Drop the attempt in progress from the window (a discard, not a verdict)."""
        # Nothing to undo: consider() is simply not called for a trial that
        # produced no verdict. Present so the collector can say so explicitly.

    # -- diagnostics -----------------------------------------------------

    def describe(self) -> str:
        if not self.enabled:
            return "curriculum: disabled"
        shown = ", ".join(
            f"{name} {value * 1000.0:.2f}mm" for name, value in sorted(self.values().items())
        )
        rate = self.success_rate
        return (
            f"curriculum: level {self.level + 1}/{self.levels} ({shown}), "
            f"advance at {self.success_rate_threshold:.0%} over {self.window} "
            f"attempts (have {len(self._outcomes)}, rate "
            f"{'n/a' if rate is None else f'{rate:.0%}'})"
        )

    def state(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "level": self.level,
            "levels": self.levels,
            "success_rate_threshold": self.success_rate_threshold,
            "window": self.window,
            "outcomes": list(self._outcomes),
            "values": self.values(),
        }


__all__ = ["Curriculum", "CurriculumDecision", "CurriculumError", "RAMPABLE", "Ramp"]
