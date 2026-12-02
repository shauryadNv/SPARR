"""Where the plug is relative to the hole, from recorded poses and wrenches.

One implementation for both sides: the live detectors read a record at a
time through :class:`TrialTrace`, the library builder reads whole HDF5
trials through :func:`trial_features`, and both get the same numbers.

The **socket frame** has its origin at the socket keypoint (the exact,
never-noised one), its z axis along the insertion axis pointing out of the
socket, and x/y in the socket's own orientation. In it, a tool tip's ``z`` is
its *height* above the keypoint and ``x, y`` its *lateral* position. Poses kept
in the library are relative to the socket keypoint pose, so they map onto a
socket that has moved since they were recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

#: Contact ends after this many ticks below the force threshold.
RELEASE_STEPS = 3


def _unit(vector: Any) -> np.ndarray:
    v = np.asarray(vector, np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        raise ValueError("zero-length axis")
    return v / n


def quat_to_matrix(quaternions_xyzw: np.ndarray) -> np.ndarray:
    """``(..., 4)`` xyzw -> ``(..., 3, 3)`` rotation matrices."""
    q = np.asarray(quaternions_xyzw, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


@dataclass(frozen=True)
class TaskGeometry:
    """The checkpoint's keypoint offsets: the tool tip on the flange, the axis in the socket."""

    eef_offset: tuple[float, float, float]
    socket_keypoint_offset: tuple[float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "eef_offset", tuple(float(v) for v in self.eef_offset))
        object.__setattr__(
            self, "socket_keypoint_offset", tuple(float(v) for v in self.socket_keypoint_offset)
        )

    @property
    def axis_local(self) -> np.ndarray:
        """The insertion axis (out of the socket) in the socket's own frame."""
        offset = np.asarray(self.socket_keypoint_offset, np.float64)
        if float(np.linalg.norm(offset)) <= 1e-9:
            return np.array([0.0, 0.0, 1.0])
        return _unit(offset)

    @property
    def frame_rotation_local(self) -> np.ndarray:
        """Socket-frame axes as columns, in the socket's own frame (z = axis)."""
        axis = self.axis_local
        # The socket axis least aligned with the insertion axis becomes x.
        basis = np.eye(3)
        u = basis[int(np.argmin(np.abs(basis @ axis)))]
        x = _unit(u - np.dot(u, axis) * axis)
        return np.stack([x, np.cross(axis, x), axis], axis=1)

    def compatible(self, other: "TaskGeometry", tolerance_m: float = 1e-4) -> bool:
        return bool(
            np.allclose(self.eef_offset, other.eef_offset, atol=tolerance_m)
            and np.allclose(self.socket_keypoint_offset, other.socket_keypoint_offset,
                            atol=tolerance_m)
        )

    def frame(self, socket_keypoint_xyzw: Any) -> "SocketFrame":
        vector = np.asarray(socket_keypoint_xyzw, np.float64).reshape(7)
        rotation = quat_to_matrix(vector[3:]) @ self.frame_rotation_local
        return SocketFrame(origin=vector[:3].copy(), rotation=rotation)

    def tool_tip(self, flange_xyzw: np.ndarray) -> np.ndarray:
        """``(..., 7)`` flange poses -> ``(..., 3)`` tool-tip positions, world."""
        poses = np.asarray(flange_xyzw, np.float64)
        return poses[..., :3] + quat_to_matrix(poses[..., 3:]) @ np.asarray(self.eef_offset)

    def as_dict(self) -> dict[str, list[float]]:
        return {"eef_offset": list(self.eef_offset),
                "socket_keypoint_offset": list(self.socket_keypoint_offset)}


@dataclass(frozen=True)
class SocketFrame:
    """World <-> socket frame. ``rotation`` holds the frame's axes as columns."""

    origin: np.ndarray
    rotation: np.ndarray

    @property
    def axis(self) -> np.ndarray:
        """The insertion axis in the world, pointing out of the socket."""
        return self.rotation[:, 2]

    def to_local(self, points_world: Any) -> np.ndarray:
        return (np.asarray(points_world, np.float64) - self.origin) @ self.rotation

    def to_world(self, points_local: Any) -> np.ndarray:
        return np.asarray(points_local, np.float64) @ self.rotation.T + self.origin

    def vectors_to_local(self, vectors_world: Any) -> np.ndarray:
        return np.asarray(vectors_world, np.float64) @ self.rotation


def relative_pose(socket_keypoint: Any, pose: Any) -> Any:
    """``pose`` (world) expressed relative to the socket keypoint pose."""
    from sparr_phase1_collection.pose_math import Pose, compose_poses, invert_pose

    return compose_poses(invert_pose(_pose(socket_keypoint)), _pose(pose))


def absolute_pose(socket_keypoint: Any, relative: Any) -> Any:
    """Inverse of :func:`relative_pose`, onto a (possibly different) socket."""
    from sparr_phase1_collection.pose_math import compose_poses

    return compose_poses(_pose(socket_keypoint), _pose(relative))


def _pose(value: Any) -> Any:
    from sparr_phase1_collection.pose_math import Pose

    return value if isinstance(value, Pose) else Pose.from_vector(value)


@dataclass(frozen=True)
class Calibration:
    """Where the hole is, in the socket frame, as one run's successes show it.

    The configured socket pose is never exact, and the grasp moves the tip;
    so the hole centre and the heights of a seated plug and of the rim are
    measured from the run's own successful (and stalled) trials.
    """

    hole_xy: tuple[float, float]
    seated_height: float
    rim_height: float
    #: Successful trials it was measured from.
    support: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "hole_xy", tuple(float(v) for v in self.hole_xy))

    def relative(self, tip_local: Any) -> np.ndarray:
        """Tip position as (lateral x, lateral y) from the hole and height above the seat."""
        tip = np.asarray(tip_local, np.float64)
        return np.concatenate([tip[..., :2] - np.asarray(self.hole_xy),
                               tip[..., 2:3] - self.seated_height], axis=-1)

    def absolute(self, relative: Any) -> np.ndarray:
        rel = np.asarray(relative, np.float64)
        return np.concatenate([rel[..., :2] + np.asarray(self.hole_xy),
                               rel[..., 2:3] + self.seated_height], axis=-1)

    def as_dict(self) -> dict[str, Any]:
        return {"hole_xy": list(self.hole_xy), "seated_height": self.seated_height,
                "rim_height": self.rim_height, "support": self.support}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Calibration":
        return cls(hole_xy=tuple(data["hole_xy"]), seated_height=float(data["seated_height"]),
                   rim_height=float(data["rim_height"]), support=int(data.get("support", 0)))


#: Rim above the seat when no stalled trial measured it (the recordings' median).
DEFAULT_RIM_ABOVE_SEAT_M = 0.0076
#: Below the rim by more than this, the plug is in the opening.
INSERTED_BELOW_RIM_M = 0.0012


def calibrate(
    final_tips: np.ndarray,
    stall_heights: Optional[np.ndarray] = None,
) -> Calibration:
    """A calibration from successes' final tip positions (N, 3) and, optionally,
    the heights at which failed trials rested in contact (the rim)."""
    tips = np.asarray(final_tips, np.float64).reshape(-1, 3)
    if len(tips) == 0:
        raise ValueError("no successful trial to calibrate from")
    seated = float(np.median(tips[:, 2]))
    rim = seated + DEFAULT_RIM_ABOVE_SEAT_M
    if stall_heights is not None:
        h = np.asarray(stall_heights, np.float64)
        # Rim stalls sit 5-10.5 mm above the seat; deeper ones are jams.
        h = h[(h > seated + 0.005) & (h < seated + 0.0105)]
        if h.size >= 20:
            rim = float(np.median(h))
    return Calibration(hole_xy=tuple(np.median(tips[:, :2], axis=0)), seated_height=seated,
                       rim_height=rim, support=len(tips))


class ContactCounter:
    """Ticks into the current contact; contact ends after RELEASE_STEPS quiet ticks."""

    def __init__(self, release_steps: int = RELEASE_STEPS) -> None:
        self._release = int(release_steps)
        self.run = 0
        self._quiet = 0

    def update(self, in_contact: bool) -> int:
        if in_contact:
            self.run += 1
            self._quiet = 0
        elif self.run:
            self._quiet += 1
            if self._quiet >= self._release:
                self.run = 0
                self._quiet = 0
            else:
                self.run += 1
        return self.run


def contact_runs(force: np.ndarray, threshold_n: float,
                 release_steps: int = RELEASE_STEPS) -> np.ndarray:
    """Per step: ticks into the current contact (0 when not in contact)."""
    counter = ContactCounter(release_steps)
    return np.asarray([counter.update(bool(f > threshold_n)) for f in force], np.int64)


def stalled(height: np.ndarray, run: int, steps: int, progress_m: float) -> bool:
    """In contact ``steps`` ticks, and the tip went down less than ``progress_m`` in them."""
    if run < steps or len(height) <= steps:
        return False
    descent = float(height[-1 - steps] - height[-1])
    return bool(np.isfinite(descent) and descent < progress_m)


@dataclass
class TrialFeatures:
    """Per observation, in the socket frame: tool tip (m) and force change (N)."""

    tip: np.ndarray          # (N, 3): lateral x, lateral y, height
    force: np.ndarray        # (N, 3): F - F at the first observation
    contact_run: np.ndarray  # (N,)

    @property
    def height(self) -> np.ndarray:
        return self.tip[:, 2]

    @property
    def force_norm(self) -> np.ndarray:
        return np.linalg.norm(self.force, axis=1)

    def first_contact(self) -> Optional[int]:
        hits = np.flatnonzero(self.contact_run == 1)
        return int(hits[0]) if hits.size else None


def trial_features(
    geometry: TaskGeometry,
    flange_xyzw: np.ndarray,
    wrench_world: np.ndarray,
    socket_keypoint_xyzw: Any,
    *,
    contact_force_n: float,
) -> TrialFeatures:
    """Whole-trial features from recorded arrays (the builder's path)."""
    frame = geometry.frame(socket_keypoint_xyzw)
    tip = frame.to_local(geometry.tool_tip(flange_xyzw))
    wrench = np.asarray(wrench_world, np.float64)[:, :3]
    force = frame.vectors_to_local(wrench - wrench[0])
    force = np.where(np.isfinite(force), force, 0.0)
    runs = contact_runs(np.linalg.norm(force, axis=1), contact_force_n)
    return TrialFeatures(tip=tip, force=force, contact_run=runs)


@dataclass
class TrialTrace:
    """The live counterpart of :func:`trial_features`, one record at a time."""

    geometry: TaskGeometry
    contact_force_n: float
    frame: Optional[SocketFrame] = None
    socket_keypoint: Optional[np.ndarray] = None
    flange: list = field(default_factory=list)
    #: Commanded flange targets, one per action.
    targets: list = field(default_factory=list)
    tip: list = field(default_factory=list)
    force: list = field(default_factory=list)
    contact_run: list = field(default_factory=list)
    _bias: Optional[np.ndarray] = None
    _counter: ContactCounter = field(default_factory=ContactCounter)

    def command(self, flange_target_xyzw: Any) -> None:
        self.targets.append(np.asarray(flange_target_xyzw, np.float64).reshape(7))

    def observe(self, record: Mapping[str, Any]) -> None:
        robot, task = record.get("robot", {}), record.get("task", {})
        flange = np.asarray(robot.get("flange_pose_world_xyzw", np.full(7, np.nan)), np.float64)
        if self.frame is None:
            keypoint = task.get("socket_keypoint_exact_world_xyzw")
            if keypoint is not None and np.all(np.isfinite(keypoint)):
                self.socket_keypoint = np.asarray(keypoint, np.float64).reshape(7)
                self.frame = self.geometry.frame(self.socket_keypoint)
        wrench = np.asarray(robot.get("ext_wrench_world", np.full(6, np.nan)), np.float64)[:3]
        if self._bias is None and np.all(np.isfinite(wrench)):
            self._bias = wrench.copy()
        if self.frame is not None and np.all(np.isfinite(flange)):
            tip = self.frame.to_local(self.geometry.tool_tip(flange))
        else:
            tip = np.full(3, np.nan)
        if self.frame is not None and self._bias is not None and np.all(np.isfinite(wrench)):
            force = self.frame.vectors_to_local(wrench - self._bias)
        else:
            force = np.zeros(3)
        self.flange.append(flange)
        self.tip.append(tip)
        self.force.append(force)
        self.contact_run.append(
            self._counter.update(bool(np.linalg.norm(force) > self.contact_force_n))
        )

    @property
    def steps(self) -> int:
        return len(self.tip)

    @property
    def run(self) -> int:
        """Ticks into the current contact."""
        return int(self.contact_run[-1]) if self.contact_run else 0

    def heights(self) -> np.ndarray:
        return np.asarray([t[2] for t in self.tip], np.float64)

    def stalled(self, steps: int, progress_m: float) -> bool:
        return stalled(self.heights(), self.run, steps, progress_m)

    def features(self) -> TrialFeatures:
        return TrialFeatures(
            tip=np.asarray(self.tip, np.float64).reshape(-1, 3),
            force=np.asarray(self.force, np.float64).reshape(-1, 3),
            contact_run=np.asarray(self.contact_run, np.int64),
        )

    def current_tip(self) -> Optional[np.ndarray]:
        if not self.tip or not np.all(np.isfinite(self.tip[-1])):
            return None
        return np.asarray(self.tip[-1])
