"""Automated interventions during a Phase 2 rollout: detect, recover, resume.

HIL-SERL with the human replaced. When a detector says the rollout is failing
(or confidently predicts it will), the collector stops following the policy
and a recovery method takes over; its actions are recorded as interventions
and, as in HIL-SERL, sent to the learner (and its demo buffer).

**When** -- ``interventions.detector``, any of (:mod:`.detectors`):

``service``          external requests only (``~/request_intervention``).
``contact_force``    |F| at the TCP above a threshold for N ticks (a jam).
``stall``            in contact without going deeper (resting on the rim).
``predictor``        the library's early-failure model, a few ticks into a
                     contact, at a threshold chosen for high precision.
``python:mod:func``  ``func(context) -> bool | str | None``.

**How** -- ``interventions.method`` (:mod:`.methods`, :mod:`.agent`):
``retract_resume`` (to a good pre-contact state, then the policy again),
``replay`` (a successful trajectory), ``waypoints`` (the successes' template)
and ``agent`` (plan from successful trajectories, act, observe, replan).

**From what** -- the library (:mod:`.library`), built offline from training
runs (``sparr_phase2_interventions build``, :mod:`.builder`) and grown online
from the session's own successes.

Recovery is commanded as normalized actions through the normal action
pipeline, so every step is a valid transition in the policy's action space.
Steps are flagged in HDF5 (``labels/extra/intervention*``) and in the
learner's transitions (``infos["intervention"]``).
"""

from __future__ import annotations

from .config import AgentConfig, InterventionConfig, InterventionError
from .control import (
    COMPLETING_PHASES,
    PHASE_NAMES,
    PHASES,
    Feedback,
    Hold,
    MoveTo,
    PlanExecutor,
    RecoveryController,
    RecoveryStep,
    RecoveryTimeout,
    Scales,
    Segment,
    SegmentFailed,
    Track,
    Verify,
)
from .detectors import (
    AnyDetector,
    ContactForceDetector,
    InterventionContext,
    PredictorDetector,
    StallDetector,
    as_reason,
    load_callable,
    make_detector,
)
from .features import Calibration, SocketFrame, TaskGeometry, TrialTrace
from .library import InterventionLibrary, LibraryEntry, LibraryError, RunInfo
from .methods import recovery_waypoints
from .supervisor import InterventionSupervisor


def orientation_tolerance_rad(config: InterventionConfig) -> float:
    return config.orientation_tolerance_rad


__all__ = [
    "AgentConfig", "AnyDetector", "COMPLETING_PHASES", "Calibration", "ContactForceDetector",
    "Feedback", "Hold", "InterventionConfig", "InterventionContext", "InterventionError",
    "InterventionLibrary", "InterventionSupervisor", "LibraryEntry", "LibraryError", "MoveTo",
    "PHASES", "PHASE_NAMES", "PlanExecutor", "PredictorDetector", "RecoveryController",
    "RecoveryStep", "RecoveryTimeout", "RunInfo", "Scales", "Segment", "SegmentFailed",
    "SocketFrame", "StallDetector", "TaskGeometry", "Track", "TrialTrace", "Verify", "as_reason",
    "load_callable", "make_detector", "orientation_tolerance_rad", "recovery_waypoints",
]
