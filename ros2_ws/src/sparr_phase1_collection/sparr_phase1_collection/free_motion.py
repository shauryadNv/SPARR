"""Random free-space motion of the arm, commanded the way SPARR commands it.

A separate tool, not part of collection or training: data for learning the
arm's own dynamics under SPARR's controller. With the plug in the gripper and
well clear of the socket, every control tick composes a flange target onto the
measured flange pose from a normalized 6-D action, exactly as the policy's
actions are composed (world translation, world rotation vector, both scaled by
the action scale), but the actions are random:

``held``    a random action held for a random number of ticks, then the next.
            One-tick holds give the step-to-step chatter the policy shows.
``smooth``  each axis ramps along a half cosine to a new random action every
            random number of ticks, starting from zero.

Each axis of a random action is 0, saturated (+-``max_action``, where the policy
spends most of its time) or uniform in between. A run is a list of segments:
every (action scale, mode) pair once per cycle, in shuffled order, then a final
``park`` segment. A segment first brings the arm back to the start pose
(``recenter``) and holds it there with zero action (``rest``), so every segment
starts from rest at the same pose.

The motion stays in a box around the start pose: random actions are chosen to
end inside it, and an axis whose next target would leave it is turned back. A
target further out than the box's hard margin, a step larger than one full
action, or a tool keypoint below the floor above the socket stops the run, and
so does contact force.

This module is ROS-free; :mod:`free_motion_node` runs it on the robot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .observations import offset_point_world
from .pose_math import (
    Pose,
    quaternion_multiply_xyzw,
    rotvec_to_quaternion_xyzw,
    world_pose_delta,
)
from .robot_state import Vector3
from .safety import PoseCommandLimits, guard_pose_command

#: Random-motion modes. Every run ends with a ``park`` segment, which has none.
MODES = ("held", "smooth")
PARK = "park"

#: What a command did; recorded with every action.
PHASE_RECENTER = 0
PHASE_REST = 1
PHASE_RANDOM = 2
PHASE_STOP = 3
PHASE_NAMES = ("recenter", "rest", "random", "stop")

AXES = ("x", "y", "z", "rx", "ry", "rz")

#: Largest accepted action scale: 1 cm per tick is 15 cm/s at 15 Hz.
MAX_ACTION_SCALE = 0.01

#: Slack on the per-step limit for rounding in the pose math.
_STEP_TOLERANCE = 1.0e-6


class FreeMotionConfigError(ValueError):
    """Raised when the free-motion configuration is unusable."""


def _floats(value: Any, size: int, name: str) -> tuple[float, ...]:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise FreeMotionConfigError(f"{name} must be numeric, got {value!r}") from exc
    if array.size == 1:
        array = np.full(size, array[0])
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise FreeMotionConfigError(f"{name} must be one number or {size} numbers")
    return tuple(float(v) for v in array)


def _positive(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise FreeMotionConfigError(f"{name} must be positive, got {value!r}")
    return number


def _non_negative(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise FreeMotionConfigError(f"{name} must be >= 0, got {value!r}")
    return number


def _steps(value: Any, name: str, minimum: int) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise FreeMotionConfigError(f"{name} must be [min, max], got {value!r}")
    low, high = int(value[0]), int(value[1])
    if low < minimum or high < low:
        raise FreeMotionConfigError(
            f"{name} must satisfy {minimum} <= min <= max, got {list(value)}"
        )
    return low, high


def _nested(kind: type, value: Any, name: str) -> Any:
    if isinstance(value, kind):
        return value
    if not isinstance(value, Mapping):
        raise FreeMotionConfigError(f"free_motion.{name} must be a mapping")
    unknown = set(value) - set(kind.__dataclass_fields__)
    if unknown:
        raise FreeMotionConfigError(f"unknown key(s) under free_motion.{name}: {sorted(unknown)}")
    return kind(**value)


@dataclass(frozen=True)
class WorkspaceConfig:
    """``free_motion.workspace``: where the motion may go."""

    #: Half sizes of the box around the start pose that the random motion
    #: stays in: position (m), and world-frame rotation-vector components (rad).
    half_extent_m: tuple[float, ...] = (0.03, 0.03, 0.025)
    half_extent_rad: tuple[float, ...] = (0.08, 0.08, 0.08)
    #: A target further than this outside the box stops the run.
    hard_margin_m: float = 0.015
    hard_margin_rad: float = 0.03
    #: Lowest allowed height of the tool keypoint above the socket opening.
    #: The keypoint sits ~4 cm behind the plug tip; the plug meets the rim at
    #: ~44 mm.
    min_keypoint_height_above_socket_m: float = 0.07

    def __post_init__(self) -> None:
        for name in ("half_extent_m", "half_extent_rad"):
            values = _floats(getattr(self, name), 3, f"workspace.{name}")
            if min(values) <= 0.0:
                raise FreeMotionConfigError(f"workspace.{name} must be positive")
            object.__setattr__(self, name, values)
        for name in ("hard_margin_m", "hard_margin_rad"):
            object.__setattr__(
                self, name, _non_negative(getattr(self, name), f"workspace.{name}")
            )
        object.__setattr__(
            self,
            "min_keypoint_height_above_socket_m",
            _positive(
                self.min_keypoint_height_above_socket_m,
                "workspace.min_keypoint_height_above_socket_m",
            ),
        )


@dataclass(frozen=True)
class ContactGuardConfig:
    """``free_motion.contact_guard``: stop when the plug touches something."""

    #: Limits on the external wrench estimate (ext_wrench_in_world). Free
    #: motion in the recorded SPARR sessions reads up to ~17 N and ~1.4 Nm.
    max_force_n: float = 30.0
    max_torque_nm: float = 3.0
    #: Consecutive control ticks over a limit before the run stops.
    consecutive_ticks: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_force_n", _positive(self.max_force_n, "contact_guard.max_force_n")
        )
        object.__setattr__(
            self,
            "max_torque_nm",
            _positive(self.max_torque_nm, "contact_guard.max_torque_nm"),
        )
        if int(self.consecutive_ticks) < 1:
            raise FreeMotionConfigError("contact_guard.consecutive_ticks must be >= 1")
        object.__setattr__(self, "consecutive_ticks", int(self.consecutive_ticks))


@dataclass(frozen=True)
class FreeMotionConfig:
    """``free_motion`` in free_motion_live.yaml."""

    #: Where runs are written; relative to the repository root.
    output_directory: str = "data/free_motion"
    seed: int = 0
    #: Metres and radians per unit action, i.e. the policy's position_scale
    #: and orientation_scale. Each segment uses one.
    action_scales: tuple[float, ...] = (0.002, 0.004)
    modes: tuple[str, ...] = MODES
    #: Random motion per segment, after its recenter and rest.
    segment_duration_s: float = 60.0
    #: Each cycle runs every (scale, mode) pair once, in shuffled order.
    cycles: int = 6
    #: Bound on |action| per axis, one value or six; 1 is the policy's clip.
    max_action: tuple[float, ...] = (1.0,) * 6
    #: held: ticks each random action is held, [min, max].
    held_steps: tuple[int, int] = (1, 8)
    #: smooth: ticks between consecutive random actions, [min, max].
    smooth_knot_steps: tuple[int, int] = (4, 15)
    #: Per axis of each random action: 0 with zero_probability, +-max_action
    #: with saturate_probability, otherwise uniform in between.
    zero_probability: float = 0.1
    saturate_probability: float = 0.4
    #: Zero action at the start pose before each segment's random motion.
    rest_s: float = 1.0
    #: Recentering ends within these, or after the timeout (then the segment
    #: goes on from where the arm is).
    recenter_tolerance_m: float = 0.0015
    recenter_tolerance_rad: float = 0.002
    recenter_timeout_s: float = 10.0
    #: Also record every RobotStates message, not only the control ticks.
    record_stream: bool = True
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    contact_guard: ContactGuardConfig = field(default_factory=ContactGuardConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_directory", str(self.output_directory))
        if int(self.seed) < 0:
            raise FreeMotionConfigError("free_motion.seed must be >= 0")
        object.__setattr__(self, "seed", int(self.seed))
        try:
            scales = tuple(
                float(s) for s in np.asarray(self.action_scales, np.float64).reshape(-1)
            )
        except (TypeError, ValueError) as exc:
            raise FreeMotionConfigError("free_motion.action_scales must be numbers") from exc
        if not scales or not all(0.0 < s <= MAX_ACTION_SCALE for s in scales):
            raise FreeMotionConfigError(
                f"free_motion.action_scales must be in (0, {MAX_ACTION_SCALE}], got {scales}"
            )
        if len(set(scales)) != len(scales):
            raise FreeMotionConfigError("free_motion.action_scales has duplicates")
        object.__setattr__(self, "action_scales", scales)
        modes = (self.modes,) if isinstance(self.modes, str) else tuple(self.modes)
        if not modes or any(m not in MODES for m in modes) or len(set(modes)) != len(modes):
            raise FreeMotionConfigError(
                f"free_motion.modes must be distinct entries of {MODES}, got {list(modes)}"
            )
        object.__setattr__(self, "modes", tuple(str(m) for m in modes))
        object.__setattr__(
            self,
            "segment_duration_s",
            _positive(self.segment_duration_s, "free_motion.segment_duration_s"),
        )
        if int(self.cycles) < 1:
            raise FreeMotionConfigError("free_motion.cycles must be >= 1")
        object.__setattr__(self, "cycles", int(self.cycles))
        bound = _floats(self.max_action, 6, "free_motion.max_action")
        if not all(0.0 < b <= 1.0 for b in bound):
            raise FreeMotionConfigError("free_motion.max_action must be in (0, 1]")
        object.__setattr__(self, "max_action", bound)
        object.__setattr__(self, "held_steps", _steps(self.held_steps, "held_steps", 1))
        object.__setattr__(
            self, "smooth_knot_steps", _steps(self.smooth_knot_steps, "smooth_knot_steps", 2)
        )
        for name in ("zero_probability", "saturate_probability"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise FreeMotionConfigError(f"free_motion.{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        if self.zero_probability + self.saturate_probability > 1.0:
            raise FreeMotionConfigError(
                "free_motion.zero_probability + saturate_probability must be <= 1"
            )
        object.__setattr__(self, "rest_s", _non_negative(self.rest_s, "free_motion.rest_s"))
        for name in ("recenter_tolerance_m", "recenter_tolerance_rad", "recenter_timeout_s"):
            object.__setattr__(self, name, _positive(getattr(self, name), f"free_motion.{name}"))
        object.__setattr__(self, "record_stream", bool(self.record_stream))
        object.__setattr__(self, "workspace", _nested(WorkspaceConfig, self.workspace, "workspace"))
        object.__setattr__(
            self,
            "contact_guard",
            _nested(ContactGuardConfig, self.contact_guard, "contact_guard"),
        )

    @classmethod
    def from_mapping(cls, data: Any) -> "FreeMotionConfig":
        values = dict((data or {}).get("free_motion") or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise FreeMotionConfigError(f"unknown key(s) under 'free_motion': {sorted(unknown)}")
        for name in ("workspace", "contact_guard"):
            if values.get(name) is None:
                values.pop(name, None)
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> "FreeMotionConfig":
        import yaml

        source = Path(path).expanduser()
        if not source.is_file():
            raise FreeMotionConfigError(f"no free-motion configuration at {source}")
        with source.open() as handle:
            return cls.from_mapping(yaml.safe_load(handle) or {})


@dataclass(frozen=True)
class Segment:
    """One stretch of motion at one action scale, in one mode."""

    index: int
    cycle: int
    mode: str
    #: Metres and radians per unit action, for position and orientation alike.
    action_scale: float
    #: Ticks of random motion after the recenter and rest; 0 for ``park``.
    random_steps: int
    #: The run's seed; the segment's random actions derive from (seed, index).
    seed: int

    @property
    def label(self) -> str:
        return f"{self.mode} @ {self.action_scale:g}"


def plan(config: FreeMotionConfig, control_rate_hz: float) -> list[Segment]:
    """Every segment in run order.

    Each cycle runs every (action scale, mode) pair once, shuffled, so slow
    drifts over the run (temperature, cable) are spread over all of them. A
    final ``park`` segment returns to the start pose and rests.
    """
    steps = max(1, int(round(config.segment_duration_s * control_rate_hz)))
    pairs = [(scale, mode) for scale in config.action_scales for mode in config.modes]
    rng = np.random.default_rng(config.seed)
    segments: list[Segment] = []
    for cycle in range(config.cycles):
        for k in rng.permutation(len(pairs)):
            scale, mode = pairs[int(k)]
            segments.append(Segment(len(segments), cycle, mode, scale, steps, config.seed))
    segments.append(
        Segment(len(segments), config.cycles, PARK, config.action_scales[0], 0, config.seed)
    )
    return segments


def pose_deviation(reference: Pose, pose: Pose) -> np.ndarray:
    """``pose`` relative to ``reference``: world translation and rotation vector."""
    translation, rotation = world_pose_delta(reference, pose)
    return np.concatenate([translation, rotation])


class ActionSequence:
    """The random normalized actions of one ``held`` or ``smooth`` segment.

    ``held``: one random action, held on every axis for a random number of
    ticks, then the next. A new action is mirrored on any axis where that
    keeps the predicted pose inside the box.

    ``smooth``: each axis ramps along a half cosine from its current action to
    a random one over a random number of ticks, starting from zero. A ramp is
    chosen so that the predicted pose stays inside the box until it ends and
    the arm can still be turned round smoothly afterwards: the drawn action,
    else its mirror, else the quickest turn back inward.

    The box is ``soft_limit`` around the start pose, and the prediction moves
    ``step_size`` per tick per unit action, which overestimates the arm (it
    lags its targets). As a last resort ``next_action`` turns an axis back at once,
    for the rest of its hold or ramp, if its next target would leave the box.
    """

    def __init__(
        self,
        mode: str,
        rng: np.random.Generator,
        *,
        max_action: Sequence[float],
        held_steps: tuple[int, int],
        knot_steps: tuple[int, int],
        zero_probability: float,
        saturate_probability: float,
        step_size: Sequence[float],
        soft_limit: Sequence[float],
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self._mode = mode
        self._rng = rng
        self._max = np.asarray(max_action, np.float64).reshape(6)
        self._range = held_steps if mode == "held" else knot_steps
        self._zero = float(zero_probability)
        self._saturate = float(saturate_probability)
        self._step_size = np.asarray(step_size, np.float64).reshape(6)
        self._soft = np.asarray(soft_limit, np.float64).reshape(6)
        # Per axis: the current hold or ramp, from start to end over length ticks.
        self._start = np.zeros(6)
        self._end = np.zeros(6)
        self._length = np.zeros(6, dtype=np.int64)
        self._tick = np.zeros(6, dtype=np.int64)

    def _level(self) -> np.ndarray:
        draw = self._rng.random(6)
        sign = np.where(self._rng.random(6) < 0.5, -1.0, 1.0)
        uniform = self._rng.uniform(-1.0, 1.0, 6)
        level = np.where(
            draw < self._zero,
            0.0,
            np.where(draw < self._zero + self._saturate, sign, uniform),
        )
        return level * self._max

    @staticmethod
    def _ramp(length: int) -> np.ndarray:
        """Half-cosine weights of a ramp's ticks; the last is 1."""
        return 0.5 * (1.0 - np.cos(np.pi * np.arange(1, length + 1) / length))

    def _begin_hold(self, deviation: np.ndarray) -> None:
        low, high = self._range
        length = int(self._rng.integers(low, high + 1))
        level = self._level()
        ahead = deviation + length * level * self._step_size
        mirrored = deviation - length * level * self._step_size
        flip = (np.abs(ahead) > self._soft) & (np.abs(mirrored) < np.abs(ahead))
        level = np.where(flip, -level, level)
        self._start, self._end = level.copy(), level.copy()
        self._length[:] = length
        self._tick[:] = 0

    def _path(self, axis: int, deviation: float, start: float, end: float, length: int):
        """Predicted positions over a ramp, then over the quickest turn-around."""
        step = self._step_size[axis]
        path = deviation + step * np.cumsum(start + (end - start) * self._ramp(length))
        if end != 0.0:
            brake = -math.copysign(self._max[axis], end)
            turn = self._range[0]
            path = np.concatenate(
                [path, path[-1] + step * np.cumsum(end + (brake - end) * self._ramp(turn))]
            )
        return path

    def _begin_ramp(self, axis: int, deviation: float) -> None:
        low, high = self._range
        start = float(self._end[axis])
        length = int(self._rng.integers(low, high + 1))
        level = float(self._level()[axis])
        away = deviation if deviation else (start or level)
        inward = -math.copysign(self._max[axis], away)
        for ticks, end in ((length, level), (length, -level), (low, inward)):
            path = self._path(axis, deviation, start, end, ticks)
            if np.all(np.abs(path) <= self._soft[axis]):
                break
        self._start[axis], self._end[axis] = start, end
        self._length[axis], self._tick[axis] = ticks, 0

    def next_action(self, deviation: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """The next action and the axes turned back at the box edge.

        ``deviation`` is the measured pose relative to the start pose
        (:func:`pose_deviation`).
        """
        deviation = np.asarray(deviation, np.float64).reshape(6)
        if self._mode == "held":
            if self._tick[0] >= self._length[0]:
                self._begin_hold(deviation)
        else:
            for axis in np.flatnonzero(self._tick >= self._length):
                self._begin_ramp(int(axis), float(deviation[axis]))
        weights = 0.5 * (1.0 - np.cos(np.pi * (self._tick + 1) / np.maximum(self._length, 1)))
        action = self._start + (self._end - self._start) * weights
        target = deviation + action * self._step_size
        outward = ((target > self._soft) & (action > 0.0)) | (
            (target < -self._soft) & (action < 0.0)
        )
        if np.any(outward):
            # Mirror the rest of the hold or ramp on those axes, not just this tick.
            self._start = np.where(outward, -self._start, self._start)
            self._end = np.where(outward, -self._end, self._end)
            action = np.where(outward, -action, action)
        self._tick += 1
        return np.clip(action, -self._max, self._max), outward


@dataclass(frozen=True)
class Command:
    """One tick's command, as a normalized action at the segment's scale."""

    phase: int
    action: np.ndarray
    #: Axes the box turned back this tick (random phase only).
    mirrored: np.ndarray


class SegmentRunner:
    """The ticks of one segment: recenter, rest, then random motion.

    ``step`` returns each tick's command, or None once the segment is over.
    """

    def __init__(
        self,
        segment: Segment,
        config: FreeMotionConfig,
        *,
        center: Pose,
        control_rate_hz: float,
    ) -> None:
        self.segment = segment
        self._config = config
        self._center = center
        self._scale = np.full(6, float(segment.action_scale))
        self._max = np.asarray(config.max_action, np.float64)
        self._rest_steps = int(round(config.rest_s * control_rate_hz))
        self._recenter_limit = max(1, int(round(config.recenter_timeout_s * control_rate_hz)))
        self._random_remaining = int(segment.random_steps)
        self._sequence: Optional[ActionSequence] = None
        if segment.mode in MODES:
            workspace = config.workspace
            self._sequence = ActionSequence(
                segment.mode,
                np.random.default_rng([segment.seed, segment.index]),
                max_action=config.max_action,
                held_steps=config.held_steps,
                knot_steps=config.smooth_knot_steps,
                zero_probability=config.zero_probability,
                saturate_probability=config.saturate_probability,
                step_size=self._scale,
                soft_limit=(*workspace.half_extent_m, *workspace.half_extent_rad),
            )
        self.phase = PHASE_RECENTER
        self._phase_ticks = 0
        #: None until recentering ends; False if it timed out.
        self.recenter_converged: Optional[bool] = None
        self.phase_counts = [0] * len(PHASE_NAMES)
        self.mirrored_ticks = 0

    def _enter(self, phase: int) -> None:
        self.phase = phase
        self._phase_ticks = 0

    def _command(self, phase: int, action: np.ndarray, mirrored: Optional[np.ndarray] = None):
        self._phase_ticks += 1
        self.phase_counts[phase] += 1
        if mirrored is None:
            mirrored = np.zeros(6, bool)
        elif np.any(mirrored):
            self.mirrored_ticks += 1
        return Command(phase, np.asarray(action, np.float64), np.asarray(mirrored, bool))

    def step(self, measured: Pose) -> Optional[Command]:
        """The command for this tick, given the measured flange pose."""
        if self.phase == PHASE_RECENTER:
            translation, rotation = world_pose_delta(measured, self._center)
            if (
                np.linalg.norm(translation) <= self._config.recenter_tolerance_m
                and np.linalg.norm(rotation) <= self._config.recenter_tolerance_rad
            ):
                self.recenter_converged = True
                self._enter(PHASE_REST)
            elif self._phase_ticks >= self._recenter_limit:
                self.recenter_converged = False
                self._enter(PHASE_REST)
            else:
                # The policy's own clipping: each axis saturates on its own.
                error = np.concatenate([translation, rotation]) / self._scale
                return self._command(PHASE_RECENTER, np.clip(error, -self._max, self._max))
        if self.phase == PHASE_REST:
            if self._phase_ticks < self._rest_steps:
                return self._command(PHASE_REST, np.zeros(6))
            self._enter(PHASE_RANDOM)
        if self._sequence is not None and self._random_remaining > 0:
            self._random_remaining -= 1
            action, mirrored = self._sequence.next_action(pose_deviation(self._center, measured))
            return self._command(PHASE_RANDOM, action, mirrored)
        return None


class Workspace:
    """The box around the start pose and the floor above the socket.

    Positions are flange positions; the floor applies to the tool keypoint
    (``eef_offset`` in the flange frame), the point the policy observes.
    """

    def __init__(
        self,
        center: Pose,
        config: WorkspaceConfig,
        *,
        eef_offset: Sequence[float],
        socket_keypoint_z: float,
    ) -> None:
        self.center = center
        self.config = config
        self.soft = np.asarray((*config.half_extent_m, *config.half_extent_rad), np.float64)
        margins = np.repeat((config.hard_margin_m, config.hard_margin_rad), 3)
        self.hard = self.soft + margins
        self.socket_keypoint_z = float(socket_keypoint_z)
        self.floor_z = self.socket_keypoint_z + config.min_keypoint_height_above_socket_m
        self._eef_offset = tuple(float(v) for v in eef_offset)

    def keypoint_z(self, flange: Pose) -> float:
        return float(offset_point_world(flange, self._eef_offset)[2])

    def lowest_keypoint_z(self) -> float:
        """The lowest the tool keypoint gets anywhere in the hard box."""
        position = self.center.position - np.array((0.0, 0.0, self.hard[2]))
        lowest = math.inf
        for fractions in itertools.product(np.linspace(-1.0, 1.0, 5), repeat=3):
            rotation = rotvec_to_quaternion_xyzw(self.hard[3:] * np.asarray(fractions))
            pose = Pose(position, quaternion_multiply_xyzw(rotation, self.center.quaternion_xyzw))
            lowest = min(lowest, self.keypoint_z(pose))
        return lowest

    def arming_errors(self) -> list[str]:
        """Why the run cannot start from ``center``; empty if it can."""
        shortfall = self.floor_z - self.lowest_keypoint_z()
        if shortfall <= 0.0:
            return []
        height = self.config.min_keypoint_height_above_socket_m
        return [
            f"the workspace reaches {shortfall * 1e3:.0f} mm below the floor (tool keypoint "
            f"{height * 1e3:.0f} mm above the socket opening): start at least "
            f"{shortfall * 1e3:.0f} mm higher, or shrink workspace.half_extent_m z / hard_margin_m"
        ]

    def command_errors(
        self, target: Pose, measured: Pose, *, max_step_m: float, max_step_rad: float
    ) -> list[str]:
        """Why ``target`` must not be commanded from ``measured``; empty if it may."""
        low = self.center.position - self.hard[:3]
        high = self.center.position + self.hard[:3]
        decision = guard_pose_command(
            target,
            measured,
            PoseCommandLimits(
                workspace_min=Vector3(*(float(v) for v in low)),
                workspace_max=Vector3(*(float(v) for v in high)),
                max_translation_step_m=max_step_m + _STEP_TOLERANCE,
                max_rotation_step_rad=max_step_rad + _STEP_TOLERANCE,
            ),
        )
        errors = list(decision.reasons)
        rotation = world_pose_delta(self.center, target)[1]
        for axis, value, limit in zip(AXES[3:], rotation, self.hard[3:]):
            if abs(value) > limit:
                errors.append(
                    f"target {axis} is {value * 1e3:+.1f} mrad from the start pose "
                    f"(limit {limit * 1e3:.1f})"
                )
        below = self.floor_z - self.keypoint_z(target)
        if below > 0.0:
            errors.append(f"target tool keypoint is {below * 1e3:.1f} mm below the floor")
        return errors


def max_step(action_scale: float, max_action: Sequence[float]) -> tuple[float, float]:
    """Largest translation (m) and rotation (rad) one action can command."""
    bound = np.asarray(max_action, np.float64).reshape(6)
    return (
        float(action_scale * np.linalg.norm(bound[:3])),
        float(action_scale * np.linalg.norm(bound[3:])),
    )


class ContactGuard:
    """Trips when the external wrench stays over a limit for consecutive ticks."""

    def __init__(self, config: ContactGuardConfig) -> None:
        self._config = config
        self._count = 0

    def update(self, wrench: Sequence[float]) -> str:
        """This tick's wrench [fx, fy, fz, tx, ty, tz]; a reason once tripped, else ''."""
        values = np.asarray(wrench, np.float64).reshape(6)
        if not np.all(np.isfinite(values)):
            return "external wrench is unavailable"
        force = float(np.linalg.norm(values[:3]))
        torque = float(np.linalg.norm(values[3:]))
        over = force > self._config.max_force_n or torque > self._config.max_torque_nm
        self._count = self._count + 1 if over else 0
        if self._count < self._config.consecutive_ticks:
            return ""
        return (
            f"contact: external force {force:.1f} N, torque {torque:.2f} Nm for "
            f"{self._count} ticks (limits {self._config.max_force_n:g} N, "
            f"{self._config.max_torque_nm:g} Nm)"
        )


__all__ = [
    "AXES",
    "ActionSequence",
    "Command",
    "ContactGuard",
    "ContactGuardConfig",
    "FreeMotionConfig",
    "FreeMotionConfigError",
    "MODES",
    "PARK",
    "PHASE_NAMES",
    "PHASE_RANDOM",
    "PHASE_RECENTER",
    "PHASE_REST",
    "PHASE_STOP",
    "Segment",
    "SegmentRunner",
    "Workspace",
    "WorkspaceConfig",
    "max_step",
    "plan",
    "pose_deviation",
]
