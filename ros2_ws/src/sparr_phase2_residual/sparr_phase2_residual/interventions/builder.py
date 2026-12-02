"""Building the intervention library from training-run recordings (offline).

Per recording (one training run):

1. every complete policy rollout is read -- replays, duplicated trials (merged
   files) and trials that already had an intervention are skipped;
2. the run is calibrated from its accepted trials: the hole centre and seated
   height are the median final tip position, and successes that did not end
   seated there (beside the socket, or not inserted -- the success check's
   lateral tolerance lets those through) are dropped as not physically valid;
3. each remaining success becomes an entry: its trajectory relative to the
   socket keypoint, and the step of first contact. Its good pre-contact state
   is ``lead_steps`` before that contact.

Across runs, successes and failures (timeouts, runaways) then give the
early-failure predictor and the stall detector's track record. Nothing is
written to the recordings.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .features import (
    TaskGeometry,
    TrialFeatures,
    calibrate,
    stalled,
    trial_features,
)
from .library import (
    MIN_RUN_SUCCESSES,
    InterventionLibrary,
    LibraryEntry,
    RunInfo,
    final_tip,
    relative_poses,
    seated_ok,
)
from .predictor import contact_features, fit_predictor

#: auto_outcome values that are a policy failure (others say nothing about the policy).
FAILURE_OUTCOMES = frozenset({"timeout", "runaway", "operator_stopped"})


@dataclass(frozen=True)
class BuildOptions:
    #: |F - F at rollout start| above this is contact (the analysis' 5 N).
    contact_force_n: float = 5.0
    #: Used for the summary; the runtime picks its own (interventions.lead_steps).
    lead_steps: int = 5
    predictor_contact_steps: int = 10
    target_precision: float = 0.9
    #: The stall detector's settings to report a track record for.
    stall_steps: int = 30
    stall_progress_m: float = 0.001
    min_run_successes: int = MIN_RUN_SUCCESSES


@dataclass
class _Trial:
    run: str
    name: str
    uuid: str
    succeeded: bool
    flange: np.ndarray
    #: Commanded flange targets, (M, 7); empty if not recorded.
    targets: np.ndarray
    socket_keypoint: np.ndarray
    features: TrialFeatures
    #: First observation at which the success check would have fired.
    success_index: Optional[int]


@dataclass
class _Run:
    name: str
    geometry: TaskGeometry
    created_utc: str
    trials: list[_Trial] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: "phase2" for a residual (Phase 2) session, else "phase1" (base policy only).
    phase: str = "phase1"


def _attr(group: Any, name: str, default: Any = None) -> Any:
    value = group.attrs.get(name, default)
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return value


def _metadata(handle: Any, path: str) -> Any:
    node = handle.get(f"metadata/{path}")
    if node is None:
        return None
    value = node[()]
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return value


def success_index(tool_world: np.ndarray, socket_keypoint_world: np.ndarray,
                  tolerances: Optional[np.ndarray], hold_steps: int) -> Optional[int]:
    """First observation where the per-axis success check has held ``hold_steps`` ticks."""
    if tolerances is None or not np.all(np.isfinite(tolerances)):
        return None
    inside = np.all(np.abs(tool_world - socket_keypoint_world[:3]) <= tolerances, axis=1)
    run = 0
    for index, ok in enumerate(inside):
        run = run + 1 if ok else 0
        if run >= hold_steps:
            return index
    return None


def _read_run(path: Path, options: BuildOptions, seen: set[str],
              log: Callable[[str], None]) -> Optional[_Run]:
    import h5py

    try:
        handle = h5py.File(path, "r")
    except OSError as exc:
        log(f"  {path.name}: unreadable ({exc}); skipped")
        return None
    with handle:
        if not bool(handle.attrs.get("closed_cleanly", False)):
            log(f"  {path.name}: not closed cleanly; skipped")
            return None
        if bool(handle.attrs.get("replay", False)):
            log(f"  {path.name}: a replay session, not a policy run; skipped")
            return None
        eef = _metadata(handle, "policy_spec/eef_offset")
        keypoint_offset = _metadata(handle, "policy_spec/socket_keypoint_offset")
        if eef is None or keypoint_offset is None:
            log(f"  {path.name}: no keypoint offsets in metadata/policy_spec; skipped")
            return None
        run = _Run(name=path.name,
                   geometry=TaskGeometry(tuple(np.asarray(eef, float)),
                                         tuple(np.asarray(keypoint_offset, float))),
                   created_utc=str(_attr(handle, "created_utc", "")),
                   phase=("phase2" if ("phase2_target" in handle.attrs
                                       or "residual_mode" in handle.attrs) else "phase1"))
        tolerances = _metadata(handle, "collection_config/success/axis_tolerances_m")
        tolerances = np.asarray(tolerances, float) if tolerances is not None else None
        hold = int(_metadata(handle, "collection_config/success/hold_steps") or 3)
        post_success = int(_metadata(handle, "collection_config/success/post_success_steps") or 0)
        skipped: dict[str, int] = {}
        trials = handle.get("trials")
        for name in sorted(trials.keys()) if trials is not None else []:
            group = trials[name]
            uuid = str(_attr(group, "trial_uuid", ""))
            outcome = str(_attr(group, "auto_outcome", ""))
            accepted = bool(_attr(group, "accepted", False))
            if not bool(_attr(group, "complete", False)) or not int(_attr(group, "action_count", 0) or 0):
                reason = "no rollout"
            elif uuid and uuid in seen:
                reason = "duplicate of a trial in another file"
            elif not accepted and outcome not in FAILURE_OUTCOMES:
                reason = f"no verdict ({outcome or 'unknown'})"
            elif "labels/extra/intervention" in group and \
                    bool(np.any(group["labels/extra/intervention"][:])):
                reason = "had an intervention"
            else:
                reason = ""
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            try:
                flange = np.asarray(group["observations/robot/flange_pose_world_xyzw"][:], float)
                wrench = np.asarray(group["observations/robot/ext_wrench_world"][:], float)
                keypoint = np.asarray(
                    group["observations/task/socket_keypoint_exact_world_xyzw"][0], float)
            except KeyError as exc:
                skipped[f"missing {exc}"] = skipped.get(f"missing {exc}", 0) + 1
                continue
            if len(flange) < 3 or not np.all(np.isfinite(flange)) \
                    or not np.all(np.isfinite(keypoint)):
                skipped["invalid poses"] = skipped.get("invalid poses", 0) + 1
                continue
            if uuid:
                seen.add(uuid)
            features = trial_features(run.geometry, flange, wrench, keypoint,
                                      contact_force_n=options.contact_force_n)
            fired = None
            if accepted:
                fired = success_index(run.geometry.tool_tip(flange), keypoint, tolerances, hold)
                if fired is None:  # no per-axis check to replay: the dwell's start
                    fired = max(len(flange) - 1 - post_success, 0)
            node = group.get("actions/action/effective_software_flange_target_world_xyzw")
            targets = np.asarray(node[:], float) if node is not None else np.zeros((0, 7))
            if not np.all(np.isfinite(targets)):
                targets = np.zeros((0, 7))
            run.trials.append(_Trial(
                run=run.name, name=name, uuid=uuid, succeeded=accepted, flange=flange,
                targets=targets, socket_keypoint=keypoint, features=features,
                success_index=fired,
            ))
        for reason, count in sorted(skipped.items()):
            run.notes.append(f"{count} trial(s) skipped: {reason}")
    return run


def _merged(path: Path) -> bool:
    """Whether a recording was merged from others (``combine`` sets these attributes)."""
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            return "combined_from_base" in handle.attrs
    except OSError:
        return False


def _stall_record(trial: _Trial, options: BuildOptions) -> Optional[int]:
    """Observation at which the stall detector would first fire, or None."""
    heights = trial.features.height
    end = trial.success_index if trial.success_index is not None else len(heights)
    for t in range(min(end, len(heights))):
        if stalled(heights[:t + 1], int(trial.features.contact_run[t]),
                   options.stall_steps, options.stall_progress_m):
            return t
    return None


def build_library(
    paths: Sequence[Path],
    options: BuildOptions = BuildOptions(),
    log: Callable[[str], None] = print,
) -> InterventionLibrary:
    from ..demo_export import resolve_sessions

    files, notes = resolve_sessions([Path(p).expanduser() for p in paths])
    for note in notes:
        log(f"  {note}")
    # Originals before merges of them, so a trial is credited to its own run
    # (merged copies are then skipped as duplicates).
    files.sort(key=_merged)
    runs_out: list[RunInfo] = []
    entries: list[LibraryEntry] = []
    rows: list[np.ndarray] = []
    labels: list[bool] = []
    groups: list[str] = []
    stall = {"failures": 0, "failures_caught": 0, "successes": 0, "successes_flagged": 0,
             "ticks_after_contact": [], "ticks_saved": []}
    seen: set[str] = set()
    for path in files:
        run = _read_run(path, options, seen, log)
        if run is None:
            continue
        successes = [t for t in run.trials if t.succeeded]
        failures = [t for t in run.trials if not t.succeeded]
        if len(successes) < options.min_run_successes:
            run.notes.append(f"only {len(successes)} success(es): not calibrated, not used")
            runs_out.append(RunInfo(name=run.name, geometry=run.geometry, calibration=None,
                                    trials=len(run.trials), successes=len(successes),
                                    failures=len(failures), created_utc=run.created_utc,
                                    notes=tuple(run.notes), phase=run.phase))
            log(f"  {run.name}: {'; '.join(run.notes)}")
            continue
        rough = calibrate(np.asarray([final_tip(t.features.tip) for t in successes]))
        valid = [t for t in successes if seated_ok(final_tip(t.features.tip), rough)]
        rim_heights = np.concatenate(
            [t.features.height[t.features.contact_run > 0] for t in failures]
        ) if failures else None
        calibration = calibrate(
            np.asarray([final_tip(t.features.tip) for t in (valid or successes)]), rim_heights)
        if len(valid) < len(successes):
            run.notes.append(f"{len(successes) - len(valid)} accepted trial(s) did not end "
                             "seated in the hole; not used")
        for trial in valid:
            contact = trial.features.first_contact()
            if contact is None:
                continue
            entries.append(LibraryEntry(
                run=run.name, trial=trial.name, trial_uuid=trial.uuid,
                poses=relative_poses(trial.socket_keypoint, trial.flange),
                contact_index=contact,
                targets=(relative_poses(trial.socket_keypoint, trial.targets)
                         if len(trial.targets) else np.zeros((0, 7)))))
        for trial, failed in [(t, False) for t in valid] + [(t, True) for t in failures]:
            hits = np.flatnonzero(trial.features.contact_run == options.predictor_contact_steps)
            if hits.size and (failed or trial.success_index is None
                              or hits[0] < trial.success_index):
                x = contact_features(trial.features, int(hits[0]),
                                     options.predictor_contact_steps, calibration)
                if x is not None:
                    rows.append(x)
                    labels.append(failed)
                    groups.append(run.name)
            fired = _stall_record(trial, options)
            if failed:
                stall["failures"] += 1
                if fired is not None:
                    stall["failures_caught"] += 1
                    first = trial.features.first_contact() or 0
                    stall["ticks_after_contact"].append(fired - first)
                    stall["ticks_saved"].append(len(trial.features.height) - 1 - fired)
            else:
                stall["successes"] += 1
                stall["successes_flagged"] += int(fired is not None)
        runs_out.append(RunInfo(name=run.name, geometry=run.geometry, calibration=calibration,
                                trials=len(run.trials), successes=len(successes),
                                validated=len(valid), failures=len(failures),
                                created_utc=run.created_utc, notes=tuple(run.notes),
                                phase=run.phase))
        log(f"  {run.name}: {len(valid)}/{len(successes)} successes kept, "
            f"{len(failures)} failures"
            + (f"; {'; '.join(run.notes)}" if run.notes else ""))

    predictor, note = (None, "no contact examples")
    if rows:
        predictor, note = fit_predictor(
            np.asarray(rows), np.asarray(labels), groups,
            contact_steps=options.predictor_contact_steps,
            target_precision=options.target_precision)
    log(f"  predictor: {note}")
    stats = {
        "stall": {
            "steps": options.stall_steps, "progress_m": options.stall_progress_m,
            "failures": stall["failures"], "failures_caught": stall["failures_caught"],
            "successes": stall["successes"], "successes_flagged": stall["successes_flagged"],
            "median_ticks_after_contact": (float(np.median(stall["ticks_after_contact"]))
                                           if stall["ticks_after_contact"] else None),
            "median_ticks_saved": (float(np.median(stall["ticks_saved"]))
                                   if stall["ticks_saved"] else None),
        },
        "predictor_note": note,
    }
    meta = {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "sources": [str(p) for p in paths],
        "options": asdict(options),
        "detector_stats": stats,
    }
    return InterventionLibrary(runs_out, entries, predictor=predictor, meta=meta)


def describe_stats(stats: dict[str, Any]) -> list[str]:
    """Human-readable detector track record (for ``show``)."""
    lines = []
    s = stats.get("stall")
    if s and s.get("failures"):
        caught = s["failures_caught"] / max(s["failures"], 1)
        flagged = s["successes_flagged"] / max(s["successes"], 1)
        lines.append(
            f"stall ({s['steps']} ticks, < {s['progress_m'] * 1e3:g} mm): catches "
            f"{caught:.0%} of {s['failures']} failures, median {s['median_ticks_after_contact']} "
            f"ticks after contact, saving {s['median_ticks_saved']} ticks each; would have "
            f"interrupted {flagged:.1%} of {s['successes']} successes"
        )
    if stats.get("predictor_note"):
        lines.append(f"predictor: {stats['predictor_note']}")
    return lines
