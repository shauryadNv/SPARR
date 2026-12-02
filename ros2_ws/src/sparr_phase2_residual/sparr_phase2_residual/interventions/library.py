"""The intervention library: what successful training runs teach about recovering.

Built offline from recordings (:mod:`.builder`), grown online from the
session's own successes. Per **run** (one recording) it holds a calibration --
where the hole is, how high a seated plug and the rim are -- and per
successful trial an **entry**: the flange trajectory relative to the socket
keypoint and the step of first contact. From those:

* **good pre-contact states** -- each entry's pose ``lead_steps`` before its
  first contact. A recovery uses the one closest to the current state, and only
  within thresholds that enough successful trials share (:meth:`match`):
  ``retract_resume`` goes there, ``replay`` replays that trial from there;
* a **waypoint template** -- approach and contact heights, the orientation
  successes insert with (``waypoints``, ``agent``);
* the early-failure **predictor** and detector statistics (offline only).

Stored as ``.npz`` (no pickle): arrays plus one JSON metadata string.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from .features import (
    INSERTED_BELOW_RIM_M,
    Calibration,
    TaskGeometry,
    TrialTrace,
    calibrate,
    quat_to_matrix,
    relative_pose,
)
from .predictor import FailurePredictor

LIBRARY_VERSION = 1
#: A success is kept only if it ended this close to the run's hole centre ...
SEAT_LATERAL_M = 0.003
#: ... and no higher than this above the run's seated height.
SEAT_HEIGHT_M = 0.0025
#: Runs need this many successes to be calibrated (and used).
MIN_RUN_SUCCESSES = 3
#: Final tip position: the mean over this many last observations.
TAIL = 5


class LibraryError(RuntimeError):
    """Raised for a missing, unreadable or incompatible library."""


@dataclass(frozen=True)
class RunInfo:
    """One training run (recording) the library learned from."""

    name: str
    geometry: TaskGeometry
    calibration: Optional[Calibration]
    trials: int = 0
    successes: int = 0
    validated: int = 0
    failures: int = 0
    created_utc: str = ""
    notes: tuple[str, ...] = ()
    #: "phase1" (base policy only), "phase2" (a residual session, incl. this
    #: session's online successes), or "" (a library built before runs were tagged).
    phase: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "geometry": self.geometry.as_dict(),
            "calibration": self.calibration.as_dict() if self.calibration else None,
            "trials": self.trials, "successes": self.successes, "validated": self.validated,
            "failures": self.failures, "created_utc": self.created_utc, "notes": list(self.notes),
            "phase": self.phase,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunInfo":
        calibration = data.get("calibration")
        return cls(
            name=str(data["name"]), geometry=TaskGeometry(**data["geometry"]),
            calibration=Calibration.from_dict(calibration) if calibration else None,
            trials=int(data.get("trials", 0)), successes=int(data.get("successes", 0)),
            validated=int(data.get("validated", 0)), failures=int(data.get("failures", 0)),
            created_utc=str(data.get("created_utc", "")), notes=tuple(data.get("notes", ())),
            phase=str(data.get("phase", "")),
        )


@dataclass(frozen=True)
class LibraryEntry:
    """One successful trial, relative to the socket keypoint: the measured flange
    pose per observation, and the commanded flange target per action (may be
    empty for a recording without them)."""

    run: str
    trial: str
    trial_uuid: str
    poses: np.ndarray
    contact_index: int
    targets: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))

    def good_index(self, lead_steps: int) -> int:
        """The pre-contact state ``lead_steps`` before first contact."""
        return max(int(self.contact_index) - int(lead_steps), 0)

    def tips(self, geometry: TaskGeometry) -> np.ndarray:
        """Tool-tip positions in the socket frame, (N, 3)."""
        poses = np.asarray(self.poses, np.float64)
        tips_keypoint = poses[:, :3] + quat_to_matrix(poses[:, 3:]) @ np.asarray(geometry.eef_offset)
        return tips_keypoint @ geometry.frame_rotation_local


@dataclass(frozen=True)
class MatchResult:
    """The closest known good pre-contact state, or why there is none to trust."""

    #: The matched entry; None when no state is within the thresholds or too
    #: few successful trials agree (low confidence).
    entry: Optional["LibraryEntry"]
    #: Distance to the closest state within the thresholds (or, without one, the closest overall).
    lateral_m: float
    angle_rad: float
    #: Successful trials with a good state within the thresholds.
    support: int
    candidates: int

    def describe(self) -> str:
        return (f"{self.lateral_m * 1e3:.2f} mm / {np.degrees(self.angle_rad):.1f} deg away, "
                f"{self.support} of {self.candidates} successful trials within the thresholds")


@dataclass(frozen=True)
class WaypointTemplate:
    """How successes approach the hole, relative to the hole centre and the seat (m)."""

    #: Median tip (x, y, height) at the good pre-contact state.
    approach: np.ndarray
    #: Median tip at first contact.
    contact: np.ndarray
    #: Flange orientation relative to the socket keypoint pose at first contact (xyzw).
    orientation: np.ndarray
    entries: int


def average_quaternion(quaternions: np.ndarray) -> np.ndarray:
    """Principal eigenvector of sum(q q^T) (sign-invariant average)."""
    q = np.asarray(quaternions, np.float64).reshape(-1, 4)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(q.T @ q)
    mean = vectors[:, -1]
    return mean if mean[3] >= 0 else -mean


def quaternion_angle(a: Any, b: Any) -> float:
    """Rotation angle (rad) between two xyzw orientations."""
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    return 2.0 * float(np.arccos(min(abs(float(np.dot(a, b))), 1.0)))


def final_tip(tips: np.ndarray) -> np.ndarray:
    return np.asarray(tips[-TAIL:], np.float64).mean(axis=0)


def relative_poses(socket_keypoint: Any, flange_xyzw: np.ndarray) -> np.ndarray:
    """World flange poses ``(N, 7)`` relative to the socket keypoint pose."""
    return np.asarray([relative_pose(socket_keypoint, row).as_vector()
                       for row in np.asarray(flange_xyzw, np.float64)]).reshape(-1, 7)


def seated_ok(tip: np.ndarray, calibration: Calibration) -> bool:
    """Whether a final tip position is a seated plug in this run's hole."""
    lateral = float(np.linalg.norm(np.asarray(tip[:2]) - np.asarray(calibration.hole_xy)))
    return lateral <= SEAT_LATERAL_M and float(tip[2]) <= calibration.seated_height + SEAT_HEIGHT_M


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class InterventionLibrary:
    """Runs, entries and the offline models; see the module docstring."""

    def __init__(
        self,
        runs: Iterable[RunInfo] = (),
        entries: Iterable[LibraryEntry] = (),
        *,
        predictor: Optional[FailurePredictor] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.runs: dict[str, RunInfo] = {run.name: run for run in runs}
        self.entries: list[LibraryEntry] = list(entries)
        self.predictor = predictor
        self.meta: dict[str, Any] = dict(meta or {})
        #: Final tips of the online run's successes, for its calibration.
        self._online_tips: dict[str, list[np.ndarray]] = {}
        #: Only trajectories from runs of these phases serve as good states,
        #: templates and planner examples (None: all). The hole calibration
        #: is not restricted: it measures where the hole is, not how to move.
        self.good_state_phases: Optional[frozenset[str]] = None

    # -- persistence -------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            **self.meta, "version": LIBRARY_VERSION,
            "runs": [run.as_dict() for run in self.runs.values()],
            "predictor": self.predictor.as_dict() if self.predictor else None,
        }

        def packed(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)
            rows = (np.concatenate(arrays).astype(np.float32) if arrays
                    else np.zeros((0, 7), np.float32))
            return rows.reshape(-1, 7), offsets

        poses, pose_offsets = packed([e.poses for e in self.entries])
        targets, target_offsets = packed([e.targets for e in self.entries])
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(
            tmp,
            meta=np.asarray(json.dumps(meta, sort_keys=True)),
            entry_run=np.asarray([e.run for e in self.entries], dtype=str),
            entry_trial=np.asarray([e.trial for e in self.entries], dtype=str),
            entry_uuid=np.asarray([e.trial_uuid for e in self.entries], dtype=str),
            entry_contact=np.asarray([e.contact_index for e in self.entries], np.int64),
            entry_offsets=pose_offsets,
            poses=poses,
            target_offsets=target_offsets,
            targets=targets,
        )
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "InterventionLibrary":
        path = Path(path)
        if not path.is_file():
            raise LibraryError(
                f"no intervention library at {path}; build one with "
                "'sparr_phase2_interventions build <recordings> --out <file.npz>'"
            )
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                offsets = data["entry_offsets"]
                poses = data["poses"].astype(np.float64)
                target_offsets = data["target_offsets"]
                targets = data["targets"].astype(np.float64)
                entries = [
                    LibraryEntry(run=str(run), trial=str(trial), trial_uuid=str(uuid),
                                 poses=poses[offsets[i]:offsets[i + 1]],
                                 contact_index=int(contact),
                                 targets=targets[target_offsets[i]:target_offsets[i + 1]])
                    for i, (run, trial, uuid, contact) in enumerate(zip(
                        data["entry_run"], data["entry_trial"], data["entry_uuid"],
                        data["entry_contact"]))
                ]
        except (OSError, KeyError, ValueError) as exc:
            raise LibraryError(f"unreadable intervention library {path}: {exc}") from exc
        if meta.get("version") != LIBRARY_VERSION:
            raise LibraryError(
                f"{path} is library version {meta.get('version')}; this code reads "
                f"version {LIBRARY_VERSION} -- rebuild it"
            )
        runs = [RunInfo.from_dict(run) for run in meta.pop("runs", [])]
        predictor = meta.pop("predictor", None)
        return cls(runs, entries,
                   predictor=FailurePredictor.from_dict(predictor) if predictor else None,
                   meta=meta)

    # -- views ----------------------------------------------------------------------

    def _subset(self, keep: set[str]) -> "InterventionLibrary":
        view = InterventionLibrary(
            [run for name, run in self.runs.items() if name in keep],
            [entry for entry in self.entries if entry.run in keep],
            predictor=self.predictor, meta=self.meta,
        )
        view._online_tips = self._online_tips
        view.good_state_phases = self.good_state_phases
        return view

    def compatible(self, geometry: TaskGeometry) -> tuple["InterventionLibrary", list[str]]:
        """Only the runs recorded with the same keypoint offsets; and the names dropped."""
        keep = {name for name, run in self.runs.items() if run.geometry.compatible(geometry)}
        return self._subset(keep), sorted(set(self.runs) - keep)

    def restrict(self, patterns: Sequence[str]) -> "InterventionLibrary":
        if not patterns:
            return self
        return self._subset({name for name in self.runs if any(p in name for p in patterns)})

    # -- calibration -----------------------------------------------------------------

    def latest_run(self) -> Optional[RunInfo]:
        """The most recent calibrated run."""
        calibrated = [run for run in self.runs.values() if run.calibration is not None]
        return max(calibrated, key=lambda run: run.created_utc) if calibrated else None

    def calibration(self, run: Optional[str] = None) -> Optional[Calibration]:
        """A run's calibration; by default the most recent calibrated run's."""
        if run is not None:
            info = self.runs.get(run)
            if info is not None and info.calibration is not None:
                return info.calibration
        latest = self.latest_run()
        return latest.calibration if latest else None

    # -- entries -------------------------------------------------------------------

    def _relative_tips(self, lead_steps: int) -> list[tuple[LibraryEntry, np.ndarray, np.ndarray]]:
        """Per usable entry: tips relative to its run's hole and seat, at good and contact."""
        out = []
        for entry in self.entries:
            run = self.runs.get(entry.run)
            if run is None or run.calibration is None:
                continue
            if self.good_state_phases is not None and run.phase not in self.good_state_phases:
                continue
            tips = run.calibration.relative(entry.tips(run.geometry))
            if not 0 <= entry.contact_index < len(tips):
                continue
            out.append((entry, tips[entry.good_index(lead_steps)], tips[entry.contact_index]))
        return out

    def match(
        self,
        current_relative: np.ndarray,
        current_orientation: np.ndarray,
        *,
        lead_steps: int,
        max_lateral_m: float,
        max_angle_rad: float,
        min_support: int,
    ) -> "MatchResult":
        """The known good pre-contact state closest to the current state.

        ``current_relative`` is the tool tip relative to today's hole and seat;
        ``current_orientation`` the flange orientation relative to today's
        socket keypoint (xyzw). A state *matches* when it is within
        ``max_lateral_m`` laterally (relative to its run's hole) and
        ``max_angle_rad`` in orientation. Height is not compared: every good
        state lies a few mm above contact and the arm is lifted to it. The
        result is confident when at least ``min_support`` successful trials
        match; the closest (laterally, then by angle) is then the one to use.
        """
        candidates = self._relative_tips(lead_steps)
        if not candidates:
            return MatchResult(None, float("inf"), float("inf"), 0, 0)
        lateral = np.asarray([float(np.linalg.norm(good[:2] - current_relative[:2]))
                              for _, good, _ in candidates])
        angle = np.asarray([quaternion_angle(current_orientation,
                                             e.poses[e.good_index(lead_steps), 3:])
                            for e, _, _ in candidates])
        within = (lateral <= max_lateral_m) & (angle <= max_angle_rad)
        order = np.lexsort((angle, lateral))
        nearest = int(order[0])
        support = int(within.sum())
        best = next((int(i) for i in order if within[i]), None)
        chosen = best if best is not None else nearest
        return MatchResult(
            entry=candidates[best][0] if best is not None and support >= min_support else None,
            lateral_m=float(lateral[chosen]), angle_rad=float(angle[chosen]),
            support=support, candidates=len(candidates))

    def template(self, lead_steps: int) -> Optional[WaypointTemplate]:
        candidates = self._relative_tips(lead_steps)
        if not candidates:
            return None
        return WaypointTemplate(
            approach=np.median([good for _, good, _ in candidates], axis=0),
            contact=np.median([contact for _, _, contact in candidates], axis=0),
            orientation=average_quaternion(
                [entry.poses[entry.contact_index, 3:] for entry, _, _ in candidates]),
            entries=len(candidates),
        )

    def entry_pose(self, entry: LibraryEntry, index: int, *, socket_keypoint: Any,
                   calibration: Optional[Calibration], target: bool = False) -> Any:
        """An entry's measured flange pose (or commanded ``target``) at ``index``,
        placed on today's socket.

        Shifted by the difference between today's calibration and the entry's
        run's, so the pose keeps its place relative to the *hole* (not the
        configured socket pose, which differs between setups).
        """
        from sparr_phase1_collection.pose_math import Pose

        from .features import absolute_pose

        pose = absolute_pose(socket_keypoint, (entry.targets if target else entry.poses)[index])
        run = self.runs[entry.run]
        if calibration is None or run.calibration is None:
            return pose
        shift_local = (calibration.absolute(np.zeros(3))
                       - run.calibration.absolute(np.zeros(3)))
        keypoint = socket_keypoint.as_vector() if isinstance(socket_keypoint, Pose) \
            else socket_keypoint
        frame = run.geometry.frame(np.asarray(keypoint, np.float64))
        return Pose(pose.position + frame.rotation @ shift_local, pose.quaternion_xyzw)

    # -- online learning ---------------------------------------------------------

    def learn(self, trace: TrialTrace, *, run: str, trial: str, trial_uuid: str = "") -> str:
        """Add a successful trial of this session. Returns what happened, for the log."""
        if trace.socket_keypoint is None or not trace.flange:
            return "not learned: the trial has no socket pose or poses"
        flange = np.asarray(trace.flange, np.float64)
        finite = np.all(np.isfinite(flange), axis=1)
        if not finite.all():
            return "not learned: the trial has invalid poses"
        features = trace.features()
        contact = features.first_contact()
        if contact is None:
            return "not learned: no contact was recorded"
        info = self.runs.get(run) or RunInfo(name=run, geometry=trace.geometry,
                                             calibration=None, created_utc=_now(),
                                             notes=("learned online",), phase="phase2")
        tip = final_tip(features.tip)
        if info.calibration is not None and info.calibration.support >= MIN_RUN_SUCCESSES \
                and not seated_ok(tip, info.calibration):
            self.runs[run] = replace(info, trials=info.trials + 1, successes=info.successes + 1)
            return "not learned: it ended away from where this run's plugs seat"
        tips = self._online_tips.setdefault(run, [])
        tips.append(tip)
        calibration = calibrate(np.asarray(tips)) if len(tips) >= MIN_RUN_SUCCESSES else None
        self.runs[run] = replace(info, calibration=calibration, trials=info.trials + 1,
                                 successes=info.successes + 1, validated=info.validated + 1)
        poses = relative_poses(trace.socket_keypoint, flange)
        targets = (relative_poses(trace.socket_keypoint, np.asarray(trace.targets))
                   if trace.targets else np.zeros((0, 7)))
        self.entries.append(LibraryEntry(run=run, trial=trial, trial_uuid=trial_uuid,
                                         poses=poses, contact_index=contact, targets=targets))
        return f"learned ({len(tips)} success(es) this run)"

    # -- summaries ---------------------------------------------------------------------

    def summary_for_planner(self, calibration: Calibration, *, lead_steps: int,
                            trajectories: int) -> dict[str, Any]:
        """What the agent is told about successful trajectories (mm, socket frame)."""
        candidates = self._relative_tips(lead_steps)
        template = self.template(lead_steps)
        summary: dict[str, Any] = {
            "successful_trials": len(candidates),
            "runs": len({entry.run for entry, _, _ in candidates}),
            "rim_height_above_seat_mm": round((calibration.rim_height
                                               - calibration.seated_height) * 1e3, 2),
            "inserted_when_below_rim_by_mm": INSERTED_BELOW_RIM_M * 1e3,
        }
        if template is not None:
            summary["approach_mm"] = [round(v * 1e3, 2) for v in template.approach]
            summary["first_contact_mm"] = [round(v * 1e3, 2) for v in template.contact]
        if candidates:
            landing = np.asarray([np.linalg.norm(c[:2]) for _, _, c in candidates]) * 1e3
            summary["landing_offset_mm_percentiles"] = {
                str(p): round(float(np.percentile(landing, p)), 2) for p in (10, 50, 90)}
            ticks = [len(e.poses) - e.contact_index for e, _, _ in candidates]
            summary["ticks_from_contact_to_end_median"] = int(np.median(ticks))
        best = sorted(candidates, key=lambda c: float(np.linalg.norm(c[2][:2])))[:trajectories]
        paths = []
        for entry, _, _ in best:
            run = self.runs[entry.run]
            tips = run.calibration.relative(entry.tips(run.geometry))
            start = entry.good_index(lead_steps)
            idx = np.unique(np.linspace(start, len(tips) - 1, 10).round().astype(int))
            paths.append({
                "contact_tick": int(entry.contact_index - start),
                "points_mm": [[round(float(v) * 1e3, 2) for v in tips[i]] for i in idx],
                "ticks": [int(i - start) for i in idx],
            })
        summary["example_trajectories"] = paths
        stats = self.meta.get("detector_stats")
        if stats:
            summary["detector_stats"] = stats
        return summary

    def describe(self) -> str:
        calibrated = sum(run.calibration is not None for run in self.runs.values())
        text = (f"{len(self.entries)} successful trajectories from {len(self.runs)} run(s) "
                f"({calibrated} calibrated)")
        if self.predictor is not None:
            text += f"; {self.predictor.describe()}"
        return text
