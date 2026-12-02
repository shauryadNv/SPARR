"""What a finished trial was: a success, or which kind of failure.

Classified from the trial's tool tip and force in the socket frame (the same
:class:`~..interventions.features.TrialTrace` the interventions use), against
a calibration -- hole centre, seated height, rim height -- measured from the
session's own successes, since the configured socket pose is millimetres off.

``rim_stall``        contact, but the tip never went below the rim: it landed
                     beside the opening (87% of recorded failures).
``jam``              entered the opening, did not seat (2-3 mm in, high force).
``no_contact``       never touched anything (wandered off, or timed out above).
``runaway``          the lateral runaway guard ended it.
``contact_failure``  contact without seating, before the session has the
                     successes to tell a rim stall from a jam.
``other``            no usable trace.

A trial that needed an automated intervention is a failure of the policy; it
is classified from the part before the first intervention.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Mapping, Optional

import numpy as np

from ..interventions.features import (
    INSERTED_BELOW_RIM_M,
    Calibration,
    TrialFeatures,
    calibrate,
)

SUCCESS = "success"
#: Phase 1 termination reason of the lateral runaway guard.
RUNAWAY_REASON = "max_lateral_offset_exceeded"
#: Ticks at the end of a failed contact whose heights say where the plug rested.
REST_TICKS = 10


@dataclass(frozen=True)
class TrialOutcome:
    """One finished trial, as the curriculum analyses it."""

    index: int
    #: Unassisted success (a recovered trial is a failure of the policy).
    succeeded: bool
    mode: str
    #: "baseline" or the experiment the trial ran.
    experiment: str
    #: Sampled offsets and the half-ranges they were drawn from: x, y, z (m),
    #: roll, pitch, yaw (rad), world frame.
    start_offset: np.ndarray
    socket_offset: np.ndarray
    start_noise: np.ndarray
    socket_noise: np.ndarray
    detail: Mapping[str, Any] = field(default_factory=dict)
    #: Kept so a trial classified before the session was calibrated
    #: (``contact_failure``) can be classified again once it is.
    features: Optional[TrialFeatures] = field(default=None, repr=False, compare=False)
    frame_rotation: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    termination_reason: str = ""

    @property
    def baseline(self) -> bool:
        return self.experiment == "baseline"

    def offsets(self, source: str) -> tuple[np.ndarray, np.ndarray]:
        """(offset, half-ranges) of ``start`` or ``socket``."""
        if source == "start":
            return self.start_offset, self.start_noise
        return self.socket_offset, self.socket_noise


def classify(
    features: Optional[TrialFeatures],
    *,
    succeeded: bool,
    termination_reason: str,
    calibration: Optional[Calibration],
    frame_rotation: Optional[np.ndarray] = None,
) -> tuple[str, dict[str, Any]]:
    """``(mode, detail)`` for one trial. ``frame_rotation`` (socket axes as
    columns, world frame) turns the lateral miss into world x, y."""
    if succeeded:
        return SUCCESS, {}
    if features is None or len(features.tip) == 0 or not np.any(np.isfinite(features.tip)):
        return ("runaway" if termination_reason == RUNAWAY_REASON else "other"), {}
    detail: dict[str, Any] = {
        "peak_force_n": round(float(np.max(features.force_norm)), 2),
        "steps": int(len(features.tip)),
    }
    contact = features.first_contact()
    if termination_reason == RUNAWAY_REASON:
        return "runaway", detail
    if contact is None:
        return "no_contact", detail
    detail["contact_step"] = int(contact)
    if calibration is None:
        return "contact_failure", detail
    tip = features.tip[contact]
    miss_local = np.array([tip[0] - calibration.hole_xy[0], tip[1] - calibration.hole_xy[1], 0.0])
    detail["miss_at_contact_mm"] = round(float(np.linalg.norm(miss_local)) * 1e3, 2)
    if frame_rotation is not None:
        miss_world = np.asarray(frame_rotation, np.float64) @ miss_local
        detail["miss_world_xy_mm"] = [round(float(v) * 1e3, 2) for v in miss_world[:2]]
    heights = features.height[contact:]
    deepest = float(np.nanmin(heights)) if np.any(np.isfinite(heights)) else np.nan
    detail["deepest_above_seat_mm"] = round((deepest - calibration.seated_height) * 1e3, 2)
    if np.isfinite(deepest) and deepest < calibration.rim_height - INSERTED_BELOW_RIM_M:
        return "jam", detail
    return "rim_stall", detail


class SessionCalibration:
    """Hole centre, seat and rim from this session's own trials, as they finish."""

    def __init__(self, *, min_successes: int, keep: int = 100) -> None:
        self.min_successes = int(min_successes)
        self._tips: Deque[np.ndarray] = deque(maxlen=keep)
        self._rests: Deque[float] = deque(maxlen=keep)

    def add(self, features: Optional[TrialFeatures], *, succeeded: bool) -> None:
        if features is None or len(features.tip) == 0:
            return
        finite = np.all(np.isfinite(features.tip), axis=1)
        if not np.any(finite):
            return
        if succeeded:
            # The last finite tip: seated, after the post-success dwell.
            self._tips.append(features.tip[np.flatnonzero(finite)[-1]].copy())
        elif features.first_contact() is not None:
            touching = np.flatnonzero(features.contact_run > 0)
            heights = features.height[touching[-REST_TICKS:]]
            if np.any(np.isfinite(heights)):
                self._rests.append(float(np.nanmedian(heights)))

    @property
    def successes(self) -> int:
        return len(self._tips)

    def calibration(self) -> Optional[Calibration]:
        if len(self._tips) < self.min_successes:
            return None
        return calibrate(np.asarray(self._tips), np.asarray(self._rests, np.float64))


__all__ = ["REST_TICKS", "RUNAWAY_REASON", "SUCCESS", "SessionCalibration", "TrialOutcome",
           "classify"]
