"""Recovery methods: what to do once a detector fires.

``retract_resume``  lift clear, go to a good state, hand back to the policy.
                    The good state is the trial's start pose, a topic, your
                    function, or (``good_state: library``) a good pre-contact
                    state of a successful training trial.
``replay``          lift clear, go to a successful trial's pre-contact state
                    (or start) and replay its commanded trajectory from there.
``waypoints``       lift clear, then the template successes follow: above the
                    hole centre, down to the approach height, insert slowly.
``agent``           lift clear, then a planner (see :mod:`.agent`) proposes
                    waypoints from the library's successful trajectories and
                    the situation; failed attempts are fed back for a new plan.

Every method starts by pausing and lifting along the socket axis (levelling
about the plug tip first, as the reset does), so the plug never sweeps
sideways at the socket. A method that would finish the insertion itself
(``replay``, ``waypoints``, ``agent``) keeps the success check on while it
inserts; if its insertion fails, it lifts clear and the policy takes over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .config import InterventionConfig
from .control import Hold, MoveTo, Scales, Segment, SegmentFailed, Track, Verify
from .features import Calibration, SocketFrame, TaskGeometry, TrialTrace


class MethodUnavailable(RuntimeError):
    """The method cannot plan this recovery (e.g. an empty library)."""


def recovery_waypoints(
    current: Any,
    good: Any,
    *,
    axis: np.ndarray,
    retract_m: float,
    level: Optional[Callable[[Any, np.ndarray], Optional[Any]]] = None,
) -> list[tuple[Any, str]]:
    """Level (optional), lift ``retract_m`` along ``axis``, then go to ``good``.

    Going to ``good`` happens at the lifted height first, then straight down
    (or up) to it, so the plug never sweeps sideways near the socket.
    """
    from sparr_phase1_collection.pose_math import Pose

    waypoints: list[tuple[Any, str]] = []
    start = current
    if level is not None:
        levelled = level(current, axis)
        if levelled is not None:
            waypoints.append((levelled, "retract"))
            start = levelled
    lifted = Pose(start.position + np.asarray(axis) * float(retract_m), start.quaternion_xyzw)
    waypoints.append((lifted, "retract"))
    # Above the good pose at the lifted height (along the axis), then onto it.
    axis_unit = np.asarray(axis, np.float64) / max(float(np.linalg.norm(axis)), 1e-9)
    height = float(np.dot(lifted.position - good.position, axis_unit))
    if height > 0:
        hover = Pose(good.position + axis_unit * height, good.quaternion_xyzw)
        waypoints.append((hover, "move"))
    waypoints.append((good, "move"))
    return waypoints


@dataclass
class RecoveryRequest:
    """Everything a method may use to plan one recovery."""

    reason: str
    #: Measured flange pose now (world).
    flange: Any
    #: Today's exact socket keypoint pose, and its socket frame.
    socket_keypoint: Any
    frame: SocketFrame
    geometry: TaskGeometry
    #: Where the hole is today (None until a run has been calibrated).
    calibration: Optional[Calibration]
    trace: Optional[TrialTrace]
    #: The configured non-library good state (start pose, topic, function).
    good_state: Callable[[], Any]
    level: Optional[Callable[[Any, np.ndarray], Optional[Any]]]
    rng: np.random.Generator
    control_rate_hz: float = 15.0


@dataclass
class Plan:
    segments: list[Segment]
    description: str
    #: Replaces the rest of the plan when a segment fails.
    on_failure: Optional[Callable[[str, Any], Sequence[Segment]]] = None
    max_steps: int = 300
    #: Logged with the intervention.
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HoleFrame:
    """Tool-tip positions relative to the hole centre and seat <-> flange poses today."""

    frame: SocketFrame
    calibration: Calibration
    geometry: TaskGeometry
    #: Flange orientation to insert with (world, xyzw).
    orientation: np.ndarray

    def flange(self, relative_tip_m: Sequence[float]) -> Any:
        from sparr_phase1_collection.pose_math import Pose
        from .features import quat_to_matrix

        tip = self.frame.to_world(self.calibration.absolute(np.asarray(relative_tip_m, float)))
        rotation = quat_to_matrix(np.asarray(self.orientation, np.float64))
        return Pose(tip - rotation @ np.asarray(self.geometry.eef_offset), self.orientation)

    def relative(self, flange: Any) -> np.ndarray:
        tip = self.geometry.tool_tip(flange.as_vector())
        return self.calibration.relative(self.frame.to_local(tip))


class Toolkit:
    """Segments with the session's limits and tolerances baked in."""

    def __init__(self, config: InterventionConfig, *, action_limit: float,
                 action_clip: float) -> None:
        self.config = config
        self.limit = float(action_limit)
        self.clip = float(action_clip)
        self.insert_limit = min(float(config.insert_action_limit), self.limit)

    def move(self, target: Any, phase: str = "move", limit: Optional[float] = None,
             guard: Optional[Callable[[Any, Any], None]] = None) -> MoveTo:
        return MoveTo(target, phase, limit=self.limit if limit is None else limit,
                      position_m=self.config.position_tolerance_m,
                      orientation_rad=self.config.orientation_tolerance_rad, guard=guard)

    def stall_guard(self, observed: Any, feedback: Any) -> None:
        trace = feedback.trace
        if trace is not None and trace.stalled(self.config.stall_steps,
                                               self.config.stall_progress_m):
            raise SegmentFailed(
                f"insertion stalled: in contact {trace.run} ticks without going "
                f"{self.config.stall_progress_m * 1e3:g} mm deeper"
            )

    def insert(self, target: Any, limit: Optional[float] = None) -> MoveTo:
        return self.move(target, "insert",
                         limit=self.insert_limit if limit is None else min(limit, self.limit),
                         guard=self.stall_guard)

    def pause(self) -> list[Segment]:
        return [Hold(self.config.pause_steps, "pause")] if self.config.pause_steps else []

    def settle(self) -> list[Segment]:
        return [Hold(self.config.settle_steps, "settle")] if self.config.settle_steps else []

    def to(self, request: RecoveryRequest, good: Any, start: Optional[Any] = None,
           final_tolerance_m: Optional[float] = None) -> list[Segment]:
        """Level, lift, and go to ``good`` from above (the last stretch to
        ``final_tolerance_m``, if given)."""
        level = request.level if self.config.level_before_retract else None
        segments = [self.move(target, phase) for target, phase in recovery_waypoints(
            start or request.flange, good, axis=request.frame.axis,
            retract_m=self.config.retract_m, level=level)]
        if final_tolerance_m is not None:
            segments[-1].position_m = min(segments[-1].position_m, float(final_tolerance_m))
        return segments

    def lift(self, request: RecoveryRequest, observed: Any,
             height: Optional[float] = None) -> list[Segment]:
        """Level and lift clear (``retract_m``, or ``height``), from wherever the arm is."""
        from sparr_phase1_collection.pose_math import Pose

        level = request.level if self.config.level_before_retract else None
        start, out = observed, []
        if level is not None:
            levelled = level(observed, request.frame.axis)
            if levelled is not None:
                out.append(self.move(levelled, "retract"))
                start = levelled
        rise = self.config.retract_m if height is None else float(height)
        lifted = Pose(start.position + request.frame.axis * rise, start.quaternion_xyzw)
        return out + [self.move(lifted, "retract")]

    def abort(self, request: RecoveryRequest) -> Callable[[str, Any], list[Segment]]:
        """Failure handling: lift clear, settle, hand back to the policy."""
        return lambda reason, observed: self.lift(request, observed) + self.settle()


class Method:
    name = ""
    #: The method may finish the insertion itself.
    completes = False

    def __init__(self, config: InterventionConfig, tools: Toolkit, library: Any) -> None:
        self.config = config
        self.tools = tools
        self.library = library

    def plan(self, request: RecoveryRequest) -> Plan:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def _match(self, request: RecoveryRequest) -> tuple[Any, Any]:
        """The closest known good pre-contact state, confident or not at all.

        Returns (entry, match). Raises :class:`MethodUnavailable` when no
        state is within the thresholds, or too few successful trials agree.
        """
        from sparr_phase1_collection.pose_math import (
            quaternion_conjugate_xyzw,
            quaternion_multiply_xyzw,
        )

        if self.library is None or request.calibration is None:
            raise MethodUnavailable("no calibrated library to match the current state against")
        config = self.config
        current = HoleFrame(request.frame, request.calibration, request.geometry,
                            request.flange.quaternion_xyzw).relative(request.flange)
        orientation = quaternion_multiply_xyzw(
            quaternion_conjugate_xyzw(request.socket_keypoint.quaternion_xyzw),
            request.flange.quaternion_xyzw)
        match = self.library.match(
            current, orientation, lead_steps=config.lead_steps,
            max_lateral_m=config.match_max_lateral_m,
            max_angle_rad=config.match_max_angle_rad, min_support=config.match_min_support)
        if match.entry is None:
            if not match.candidates:
                raise MethodUnavailable("the library has no calibrated successful trajectory yet")
            raise MethodUnavailable(
                f"no confident match (need {config.match_min_support} successful trials within "
                f"{config.match_max_lateral_m * 1e3:g} mm / {config.match_max_angle_deg:g} deg; "
                f"closest: {match.describe()})")
        return match.entry, match

    def _pose(self, request: RecoveryRequest, entry: Any, index: int, target: bool = False) -> Any:
        return self.library.entry_pose(entry, index, socket_keypoint=request.socket_keypoint,
                                       calibration=request.calibration, target=target)

    def _arrive(self, request: RecoveryRequest, good: Any, what: str) -> list[Segment]:
        """Lift, go to ``good`` (the last stretch to ``match_arrival_m``), settle, verify."""
        config = self.config
        segments = self.tools.to(request, good, final_tolerance_m=config.match_arrival_m)
        return segments + self.tools.settle() + [Verify(
            good, "settle", position_m=config.match_arrival_m,
            orientation_rad=config.orientation_tolerance_rad, what=what)]


def _match_detail(entry: Any, index: int, match: Any) -> dict[str, Any]:
    return {"library_entry": f"{entry.run}/{entry.trial}@{index}",
            "match_lateral_mm": round(match.lateral_m * 1e3, 3),
            "match_angle_deg": round(float(np.degrees(match.angle_rad)), 2),
            "match_support": match.support}


class RetractResume(Method):
    name = "retract_resume"

    def plan(self, request: RecoveryRequest) -> Plan:
        detail: dict[str, Any] = {}
        if self.config.good_state == "library":
            try:
                entry, match = self._match(request)
            except MethodUnavailable as exc:
                detail["fallback"] = f"{exc}; recovering to the trial's start pose"
            else:
                index = entry.good_index(self.config.lead_steps)
                good = self._pose(request, entry, index)
                detail.update(_match_detail(entry, index, match))
                detail["good_flange_pose"] = [round(float(v), 6) for v in good.as_vector()]
                return Plan(self.tools.pause() + self._arrive(request, good, "the good state"),
                            f"retract to the closest known good state "
                            f"({entry.run}/{entry.trial}, {match.describe()})",
                            on_failure=self.tools.abort(request),
                            max_steps=self.config.max_steps, detail=detail)
        good = request.good_state()
        detail["good_flange_pose"] = [round(float(v), 6) for v in good.as_vector()]
        segments = self.tools.pause() + self.tools.to(request, good) + self.tools.settle()
        source = "start_pose" if detail else self.config.good_state
        return Plan(segments, f"retract to {source}", max_steps=self.config.max_steps,
                    detail=detail)


class Replay(Method):
    """Replay the successful trial whose good pre-contact state is closest to now."""

    name = "replay"
    completes = True

    def plan(self, request: RecoveryRequest) -> Plan:
        entry, match = self._match(request)
        start = entry.good_index(self.config.lead_steps)
        stop = min(len(entry.targets), len(entry.poses) - 1)
        if stop > start:
            # The commanded targets, as demo_replay's absolute mode.
            commands = [self._pose(request, entry, i, target=True) for i in range(start, stop)]
        else:  # a recording without them: the measured poses
            stop = len(entry.poses) - 1
            commands = [self._pose(request, entry, i + 1) for i in range(start, stop)]
        # Where the recorded arm was when it issued each command.
        references = [self._pose(request, entry, i) for i in range(start, stop)]
        first = self._pose(request, entry, start)
        segments = (self.tools.pause()
                    + self._arrive(request, first, "the replay's starting state")
                    + [Track(commands, references, "replay", limit=self.tools.clip,
                             max_deviation_m=self.config.replay_max_deviation_m)]
                    + self.tools.settle())
        return Plan(segments, f"replay {entry.run}/{entry.trial} from step {start} "
                              f"({match.describe()})",
                    on_failure=self.tools.abort(request), max_steps=self.config.max_steps,
                    detail={**_match_detail(entry, start, match),
                            "replay_steps": len(commands)})


def hole_frame(library: Any, config: InterventionConfig,
               request: RecoveryRequest) -> tuple[HoleFrame, Any]:
    """Today's hole frame, inserting with the successes' orientation; and the template."""
    if library is None or request.calibration is None:
        raise MethodUnavailable("no calibration of where the hole is")
    template = library.template(config.lead_steps)
    if template is None:
        raise MethodUnavailable("the library has no calibrated successful trajectory yet")
    from sparr_phase1_collection.pose_math import quaternion_multiply_xyzw

    socket = np.asarray(request.socket_keypoint.as_vector())
    orientation = quaternion_multiply_xyzw(socket[3:], template.orientation)
    return HoleFrame(request.frame, request.calibration, request.geometry,
                     orientation), template


class Waypoints(Method):
    name = "waypoints"
    completes = True

    def plan(self, request: RecoveryRequest) -> Plan:
        hole, template = hole_frame(self.library, self.config, request)
        approach_h = max(float(template.approach[2]),
                         float(template.contact[2]) + self.config.approach_clearance_m)
        hover = hole.flange([0.0, 0.0, approach_h + self.config.approach_clearance_m])
        approach = hole.flange([0.0, 0.0, approach_h])
        seated = hole.flange([0.0, 0.0, -self.config.insert_depth_margin_m])
        segments = (self.tools.pause() + self.tools.to(request, hover)
                    + [self.tools.move(approach), self.tools.insert(seated)]
                    + self.tools.settle())
        return Plan(segments,
                    f"waypoints: hole centre, approach {approach_h * 1e3:.1f} mm above the seat",
                    on_failure=self.tools.abort(request), max_steps=self.config.max_steps,
                    detail={"approach_height_mm": round(approach_h * 1e3, 2),
                            "template_entries": template.entries})


def make_method(config: InterventionConfig, *, tools: Toolkit, library: Any,
                planner: Any = None) -> Method:
    if config.method == "retract_resume":
        return RetractResume(config, tools, library)
    if config.method == "replay":
        return Replay(config, tools, library)
    if config.method == "waypoints":
        return Waypoints(config, tools, library)
    from .agent import AgentMethod

    return AgentMethod(config, tools, library, planner=planner)
