"""Executing a recovery: segments of motion turned into per-tick normalized actions.

A recovery is a list of :class:`Segment`\\ s run in order by a
:class:`PlanExecutor`. Every tick produces one normalized action in the
policy's own action space, limited per axis, so each recovery step is a valid
transition. A segment that cannot go on raises :class:`SegmentFailed`; the
executor then swaps the rest of the plan for the method's failure handling
(typically: lift clear and hand back to the policy).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

#: Recorded per action: 0 for the policy, otherwise the recovery phase. Codes
#: are stored in HDF5 (``labels/extra/intervention_phase``); never renumber.
PHASES = {
    "policy": 0, "pause": 1, "retract": 2, "move": 3, "settle": 4,
    "replay": 5, "insert": 6, "plan": 7,
    # The base policy alone after a recovery (resume_policy: base_stochastic).
    "base": 8,
}
PHASE_NAMES = {code: name for name, code in PHASES.items()}
#: Phases in which the recovery itself may finish the insertion, so the
#: success check stays on.
COMPLETING_PHASES = frozenset({"replay", "insert"})


class RecoveryTimeout(RuntimeError):
    """A recovery did not finish within ``max_steps``."""


class SegmentFailed(RuntimeError):
    """A segment cannot continue (jammed, lagging, no plan)."""


@dataclass(frozen=True)
class RecoveryStep:
    action: np.ndarray
    phase: str
    done: bool


@dataclass
class Feedback:
    """What segments may consult besides the measured pose."""

    #: :class:`~.features.TrialTrace` of the trial so far, or None.
    trace: Any = None
    #: The success check has fired; guards must not abort now.
    success_pending: bool = False


@dataclass(frozen=True)
class Scales:
    """The action pipeline's normalization: metres and radians per unit action."""

    position: np.ndarray
    orientation: np.ndarray

    def toward(self, observed: Any, target: Any, limit: float) -> np.ndarray:
        """The action heading straight for ``target``, scaled so max |a| <= limit."""
        from sparr_phase1_collection.pose_math import world_pose_delta

        translation, rotation = world_pose_delta(observed, target)
        action = np.concatenate([
            np.asarray(translation) / self.position,
            np.asarray(rotation) / self.orientation,
        ])
        peak = float(np.max(np.abs(action)))
        if peak > limit:
            # Scale the whole vector, so the arm still heads straight for the target.
            action = action * (limit / peak)
        return action


def pose_reached(observed: Any, target: Any, position_m: float, orientation_rad: float) -> bool:
    from sparr_phase1_collection.pose_math import world_pose_delta

    translation, rotation = world_pose_delta(observed, target)
    return (float(np.linalg.norm(translation)) <= position_m
            and float(np.linalg.norm(rotation)) <= orientation_rad)


class Segment:
    """One part of a plan. ``step`` returns this tick's action, or None when complete."""

    phase = "move"
    #: Set by ``step`` when the action it just returned completes the segment.
    finished = False

    def step(self, observed: Any, feedback: Feedback, scales: Scales) -> Optional[np.ndarray]:
        raise NotImplementedError

    def describe(self) -> str:
        return self.phase


class Hold(Segment):
    """Hold the current pose (zero action) for ``steps`` ticks."""

    def __init__(self, steps: int, phase: str) -> None:
        self.remaining = int(steps)
        self.phase = phase

    def step(self, observed, feedback, scales):
        if self.remaining <= 0:
            return None
        self.remaining -= 1
        self.finished = self.remaining == 0
        return np.zeros(6)

    def describe(self) -> str:
        return f"{self.phase} {self.remaining} ticks"


class MoveTo(Segment):
    """Go straight to ``target`` (a flange pose); complete once within tolerance.

    ``guard`` may raise :class:`SegmentFailed` (e.g. a stalled insertion);
    it is not consulted once the success check has fired.
    """

    def __init__(self, target: Any, phase: str, *, limit: float, position_m: float,
                 orientation_rad: float,
                 guard: Optional[Callable[[Any, Feedback], None]] = None) -> None:
        self.target = target
        self.phase = phase
        self.limit = float(limit)
        self.position_m = float(position_m)
        self.orientation_rad = float(orientation_rad)
        self.guard = guard

    def step(self, observed, feedback, scales):
        if pose_reached(observed, self.target, self.position_m, self.orientation_rad):
            return None
        if self.guard is not None and not feedback.success_pending:
            self.guard(observed, feedback)
        return scales.toward(observed, self.target, self.limit)

    def describe(self) -> str:
        p = self.target.position
        return f"{self.phase} to ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})"


class Track(Segment):
    """Command a recorded trajectory's flange targets, one per tick (a replay).

    ``references`` are where the recorded arm was when it issued each target. The
    replay stays on the known-good track only while the arm is within
    ``max_deviation_m`` of them; beyond that it fails (jammed, or the world
    differs from the recording).
    """

    def __init__(self, targets: Sequence[Any], references: Sequence[Any], phase: str, *,
                 limit: float, max_deviation_m: float) -> None:
        if len(references) != len(targets):
            raise ValueError("one reference pose per target")
        self.targets = list(targets)
        self.references = list(references)
        self.phase = phase
        self.limit = float(limit)
        self.max_deviation_m = float(max_deviation_m)
        self.index = 0

    def step(self, observed, feedback, scales):
        if self.index >= len(self.targets):
            return None
        deviation = float(np.linalg.norm(self.references[self.index].position
                                         - observed.position))
        if deviation > self.max_deviation_m and not feedback.success_pending:
            raise SegmentFailed(
                f"replay {deviation * 1e3:.1f} mm off the recorded trajectory at step "
                f"{self.index + 1}/{len(self.targets)}"
            )
        target = self.targets[self.index]
        self.index += 1
        self.finished = self.index >= len(self.targets)
        return scales.toward(observed, target, self.limit)

    def describe(self) -> str:
        return f"{self.phase} {len(self.targets)} recorded steps"


class Verify(Segment):
    """No motion: fails unless the arm is within tolerance of ``target``."""

    def __init__(self, target: Any, phase: str, *, position_m: float,
                 orientation_rad: float, what: str) -> None:
        self.target = target
        self.phase = phase
        self.position_m = float(position_m)
        self.orientation_rad = float(orientation_rad)
        self.what = what

    def step(self, observed, feedback, scales):
        from sparr_phase1_collection.pose_math import world_pose_delta

        if pose_reached(observed, self.target, self.position_m, self.orientation_rad):
            return None
        translation, rotation = world_pose_delta(observed, self.target)
        raise SegmentFailed(
            f"not at {self.what}: {np.linalg.norm(translation) * 1e3:.2f} mm / "
            f"{np.degrees(np.linalg.norm(rotation)):.2f} deg away after settling "
            f"(threshold {self.position_m * 1e3:.2f} mm)"
        )


class PlanExecutor:
    """Runs segments in order, one action per tick.

    ``on_failure(reason, observed)`` returns the segments that replace the
    rest of the plan when one fails (by default: none, i.e. the recovery
    ends there). Ticks spent in the ``plan`` phase (waiting for a planner)
    are bounded by the planner's own timeout and do not count toward
    ``max_steps``.
    """

    def __init__(
        self,
        segments: Sequence[Segment],
        *,
        scales: Scales,
        max_steps: int,
        on_failure: Optional[Callable[[str, Any], Sequence[Segment]]] = None,
    ) -> None:
        self.segments: list[Segment] = list(segments)
        self.scales = scales
        self.max_steps = int(max_steps)
        self.on_failure = on_failure
        self.index = 0
        self.steps = 0
        self.motion_steps = 0
        self.failures: list[str] = []
        self.phase = self.segments[0].phase if self.segments else "settle"

    @property
    def current(self) -> Optional[Segment]:
        return self.segments[self.index] if self.index < len(self.segments) else None

    def insert_next(self, segments: Sequence[Segment]) -> None:
        """Run ``segments`` right after the current one."""
        self.segments[self.index + 1:self.index + 1] = list(segments)

    def _fail(self, reason: str, observed: Any) -> None:
        self.failures.append(reason)
        replacement = list(self.on_failure(reason, observed)) if self.on_failure else []
        self.segments = self.segments[:self.index] + replacement

    def step(self, observed: Any, feedback: Optional[Feedback] = None) -> RecoveryStep:
        feedback = feedback or Feedback()
        self.steps += 1
        while self.index < len(self.segments):
            segment = self.segments[self.index]
            if segment.phase != "plan":
                self.motion_steps += 1
                if self.motion_steps > self.max_steps:
                    raise RecoveryTimeout(
                        f"recovery did not finish within {self.max_steps} steps "
                        f"(at segment {self.index + 1}/{len(self.segments)}: "
                        f"{segment.describe()})"
                    )
            try:
                action = segment.step(observed, feedback, self.scales)
            except SegmentFailed as exc:
                if segment.phase != "plan":
                    self.motion_steps -= 1
                self._fail(str(exc), observed)
                continue
            if action is None:
                if segment.phase != "plan":
                    self.motion_steps -= 1
                self.index += 1
                continue
            self.phase = segment.phase
            last = self.index == len(self.segments) - 1
            if segment.finished:
                self.index += 1
            return RecoveryStep(np.asarray(action, np.float64), segment.phase,
                                bool(last and segment.finished))
        self.phase = "settle"
        return RecoveryStep(np.zeros(6), "settle", True)


class RecoveryController(PlanExecutor):
    """Pause, visit ``waypoints`` (``(flange pose, phase)``), settle.

    The original recovery: a fixed list of waypoints between a pause and a
    settle, as :func:`~.methods.recovery_waypoints` builds them.
    """

    def __init__(
        self,
        waypoints: Sequence[tuple[Any, str]],
        *,
        pause_steps: int,
        settle_steps: int,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
        position_scale: np.ndarray,
        orientation_scale: np.ndarray,
        action_limit: float,
        max_steps: int,
    ) -> None:
        self.waypoints = list(waypoints)
        segments: list[Segment] = [Hold(pause_steps, "pause")] if pause_steps else []
        segments += [
            MoveTo(target, phase, limit=action_limit, position_m=position_tolerance_m,
                   orientation_rad=orientation_tolerance_rad)
            for target, phase in self.waypoints
        ]
        if settle_steps:
            segments.append(Hold(settle_steps, "settle"))
        super().__init__(
            segments,
            scales=Scales(np.asarray(position_scale, np.float64),
                          np.asarray(orientation_scale, np.float64)),
            max_steps=max_steps,
        )
