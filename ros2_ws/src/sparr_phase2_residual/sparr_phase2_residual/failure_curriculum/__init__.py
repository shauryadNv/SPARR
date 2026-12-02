"""A curriculum that follows the policy's failures.

The ramp curriculum (:mod:`..curriculum`) widens randomization when the policy
succeeds; this one looks at *how* it fails. After every few trials it analyses
the last ``window`` of them:

1. each trial is classified (:mod:`.modes`): success, rim stall, jam, no
   contact, runaway;
2. for each failure mode, the regions of the randomization space it is
   concentrated in are found (:mod:`.regions`, :mod:`.planner`) -- e.g. rim
   stalls when the socket-pose noise points -x+y, or when the start is far;
3. the next trials are planned: a fixed share stays nominal (the unbiased
   success rate), the rest are drawn inside the blamed regions (``focus``) or,
   for a mode no region explains, with the configured wider randomization
   (``probe``).

Focused trials give the learner more of exactly what it fails at; as it
learns them, those regions stop standing out and the plan moves on.

``method: continuous`` replaces steps 2-3 with a smooth failure density
(:mod:`.density`): every trial leaves a bump around its offsets, failures
raising the failure probability there and successes lowering it, and the
non-nominal share of trials is drawn in proportion to it.

Only the policy's own trials are evidence: a recovery's steps, retry replays of
a failed attempt and trials without a verdict never enter the window, and the
learner's augmented data never reaches the curriculum. The recording analysis
also skips demo replays (including replays of augmented demos).

Off by default (``failure_curriculum.enabled``), and off in evaluation.
``sparr_phase2_curriculum analyze <recordings>`` runs the same analysis on
recorded sessions.
"""

from __future__ import annotations

from .config import (
    FAILURE_MODES,
    METHODS,
    ContinuousConfig,
    FailureCurriculumConfig,
    FailureCurriculumError,
)
from .controller import Assignment, FailureCurriculum, noise_vector, widen
from .modes import SessionCalibration, TrialOutcome, classify
from .planner import Analysis, Attribution, Experiment, Plan, analyze, plan
from .regions import Region, sample_in

__all__ = [
    "Analysis", "Assignment", "Attribution", "ContinuousConfig", "Experiment", "FAILURE_MODES",
    "FailureCurriculum", "METHODS",
    "FailureCurriculumConfig", "FailureCurriculumError", "Plan", "Region", "SessionCalibration",
    "TrialOutcome", "analyze", "classify", "noise_vector", "plan", "sample_in", "widen",
]
