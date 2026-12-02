"""A simulated arm and socket for the intervention tests (not a test module).

The tool points straight down; the socket keypoint sits at KEYPOINT with the
insertion axis along world +z, so the socket frame is the world's axes moved
to the keypoint. The tip reaches every commanded target, except that the
socket stops it: within ``clearance`` of the hole it goes down to SEATED
(sliding contact on the way in, below RIM), elsewhere it rests on the RIM.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from sparr_phase1_collection.pose_math import Pose, apply_world_pose_delta
from sparr_phase2_residual.interventions import InterventionContext, TaskGeometry

DOWN = np.array([1.0, 0.0, 0.0, 0.0])
SCALE = np.full(3, 0.002)
ROT_SCALE = np.full(3, 0.01)
EEF = 0.1925
GEOMETRY = TaskGeometry((0.0, 0.0, EEF), (0.0, 0.0, 0.04))
KEYPOINT = np.array([0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0])
SEATED, RIM = 0.035, 0.043
#: Contact force on the rim / at the seat, and while sliding in.
PUSH_N, SLIDE_N = 30.0, 8.0


def flange_for_tip(x: float, y: float, h: float) -> Pose:
    """The flange pose putting the tip at (x, y, h) relative to the keypoint."""
    return Pose(np.array([KEYPOINT[0] + x, KEYPOINT[1] + y, KEYPOINT[2] + h + EEF]), DOWN)


def tip_of(flange: Pose) -> np.ndarray:
    return GEOMETRY.tool_tip(flange.as_vector()) - KEYPOINT[:3]


def descend(flange: Pose) -> np.ndarray:
    """A policy that only goes straight down, at half speed."""
    return np.array([0.0, 0.0, -0.5, 0.0, 0.0, 0.0])


@dataclass
class Socket:
    hole: np.ndarray = field(default_factory=lambda: np.zeros(2))
    clearance: float = 0.001
    force: float = 0.0

    def in_hole(self, tip: np.ndarray) -> bool:
        return float(np.linalg.norm(tip[:2] - self.hole)) <= self.clearance

    def clamp(self, target: Pose) -> Pose:
        tip = tip_of(target)
        floor = SEATED if self.in_hole(tip) else RIM
        if tip[2] < floor:
            target = Pose(target.position + np.array([0.0, 0.0, floor - tip[2]]),
                          target.quaternion_xyzw)
            self.force = PUSH_N
        else:
            self.force = SLIDE_N if self.in_hole(tip) and tip[2] < RIM else 0.0
        return target

    def record(self, flange: Pose) -> dict:
        wrench = np.array([0.0, 0.0, self.force, 0.0, 0.0, 0.0])
        return {"robot": {"flange_pose_world_xyzw": flange.as_vector(),
                          "tcp_pose_world_xyzw": flange.as_vector(),
                          "ext_wrench_world": wrench, "ext_wrench_tcp": wrench},
                "task": {"socket_keypoint_exact_world_xyzw": KEYPOINT.copy()}}

    def seated(self, flange: Pose) -> bool:
        tip = tip_of(flange)
        return self.in_hole(tip) and tip[2] <= SEATED + 0.0005


@dataclass
class Trial:
    succeeded: bool
    phases: list
    flange: Pose
    flanges: list
    targets: list
    forces: list


def run_trial(supervisor, socket: Socket, start: Pose, policy: Callable = descend, *,
              max_ticks: int = 400, hold: int = 3, dwell: int = 5) -> Trial:
    """One rollout, in the collector's order: observe, check success, decide, act."""
    flange, run, left = start, 0, None
    socket.force = 0.0
    phases, flanges, targets, forces = [], [], [], []
    for step in range(max_ticks):
        record = socket.record(flange)
        flanges.append(flange.as_vector())
        forces.append(socket.force)
        if supervisor is not None:
            supervisor.observe(record)
        allowed = supervisor is None or supervisor.allows_success()
        if left is not None:
            if left == 0:
                return Trial(True, phases, flange, flanges, targets, forces)
            left -= 1
        else:
            run = run + 1 if socket.seated(flange) and allowed else 0
            if run >= hold:
                left = dwell
        out = None
        if supervisor is not None:
            context = InterventionContext(
                step=step, record=record, flange_pose=flange, tcp_pose=flange,
                targets=types.SimpleNamespace(randomized_start=start),
                interventions_so_far=supervisor.count)
            out = supervisor.step(context, success_pending=left is not None)
        action = policy(flange) if out is None else out.action
        phases.append("policy" if out is None else out.phase)
        target = apply_world_pose_delta(flange, action[:3] * SCALE, action[3:] * ROT_SCALE)
        targets.append(target.as_vector())
        if supervisor is not None:
            supervisor.command(target.as_vector())
        flange = socket.clamp(target)
    return Trial(False, phases, flange, flanges, targets, forces)


def write_recording(path: Path, trials: Sequence[tuple[Trial, bool]], *,
                    created: str = "2026-10-01T00:00:00+00:00", replay: bool = False,
                    eef: Sequence[float] = (0.0, 0.0, EEF),
                    keypoint_offset: Sequence[float] = (0.0, 0.0, 0.04),
                    z_tolerance: float = 0.037,
                    interventions: Optional[set] = None) -> Path:
    """A minimal recording in the collector's HDF5 layout, one group per trial."""
    import h5py

    with h5py.File(path, "w") as f:
        f.attrs["closed_cleanly"] = True
        f.attrs["created_utc"] = created
        if replay:
            f.attrs["replay"] = True
        f["metadata/policy_spec/eef_offset"] = np.asarray(eef, float)
        f["metadata/policy_spec/socket_keypoint_offset"] = np.asarray(keypoint_offset, float)
        f["metadata/policy_spec/position_scale"] = SCALE
        f["metadata/policy_spec/orientation_scale"] = ROT_SCALE
        f["metadata/collection_config/policy/control_rate_hz"] = 15.0
        f["metadata/collection_config/success/axis_tolerances_m"] = [0.008, 0.008, z_tolerance]
        f["metadata/collection_config/success/hold_steps"] = 3
        f["metadata/collection_config/success/post_success_steps"] = 5
        for number, (trial, accepted) in enumerate(trials):
            g = f.create_group(f"trials/trial_{number:06d}")
            n = len(trial.flanges)
            g.attrs.update(complete=True, action_count=n - 1, accepted=bool(accepted),
                           auto_outcome="success_candidate" if accepted else "timeout",
                           trial_uuid=f"{path.stem}-{number}",
                           randomized_start_flange_pose_world_xyzw=trial.flanges[0])
            g["observations/robot/flange_pose_world_xyzw"] = np.asarray(trial.flanges)
            g["observations/robot/ext_wrench_world"] = np.asarray(
                [[0, 0, fz, 0, 0, 0] for fz in trial.forces], float)
            g["observations/task/socket_keypoint_exact_world_xyzw"] = np.tile(KEYPOINT, (n, 1))
            g["actions/action/effective_software_flange_target_world_xyzw"] = np.asarray(
                trial.targets[:n - 1])
            if interventions is not None:
                g["labels/extra/intervention"] = np.asarray(
                    [number in interventions] * (n - 1), bool)
    return path
