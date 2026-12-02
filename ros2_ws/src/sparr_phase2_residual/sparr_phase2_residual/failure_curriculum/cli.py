"""``sparr_phase2_curriculum``: run the failure curriculum's analysis on recordings.

  sparr_phase2_curriculum analyze data/runs/latest/sessions/*.h5 --window 30

Each recording is one session (its own calibration and window), read trial by
trial in order, as the live curriculum would have seen it. Prints every
re-plan (``--quiet``: only each session's last), then the failure modes and
plan for the final window. Recordings are only read.

Only the policy's own trials are evidence, as in a live session. Skipped, with
the count of each printed: demo replays (``sparr_demo_replay``: recorded
or augmented commands run open loop, and an augmented demo's offsets are the
augmentation's), shadow-mode trials (the robot did not run the policy), retry
replays of a failed attempt (classified, not counted), trials without a
verdict, and every step from a trial's first automated intervention on.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

#: auto_outcome values that are a policy failure; others say nothing about it.
FAILURE_OUTCOMES = frozenset({"timeout", "runaway", "operator_stopped"})


def _text(value: Any) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


def _noise(group: Any, path: str) -> np.ndarray:
    def get(name: str) -> Any:
        node = group.get(f"{path}/{name}")
        return 0.0 if node is None else node[()]

    xy = np.asarray(get("xy_half_range_m"), np.float64).reshape(-1)
    xy = np.resize(xy, 2) if xy.size else np.zeros(2)
    return np.array([xy[0], xy[1], get("z_half_range_m"), get("roll_half_range_rad"),
                     get("pitch_half_range_rad"), get("yaw_half_range_rad")], np.float64)


def skip_reason(attrs: Any) -> Optional[str]:
    """Why a recorded trial is not evidence about the policy, or None if it is."""
    if "replay_source_file" in attrs or "replay_mode" in attrs:
        if _text(attrs.get("replay_actions_from", "")) == "augmented file":
            return "replays of augmented demos"
        return "demo replays"
    mode = _text(attrs.get("execution_mode", "live"))
    if mode != "live":
        return f"{mode}-mode trials"
    outcome = _text(attrs.get("auto_outcome", ""))
    if not int(attrs.get("action_count", 0) or 0) or not (
            bool(attrs.get("accepted", False)) or outcome in FAILURE_OUTCOMES):
        return "without a verdict"
    return None


def _trial_noise(group: Any, start: np.ndarray, socket: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ranges a trial was drawn from: its own attributes if a curriculum set them."""
    attrs = group.attrs
    if "failure_curriculum_start_noise" in attrs:
        return (np.asarray(attrs["failure_curriculum_start_noise"], np.float64),
                np.asarray(attrs["failure_curriculum_socket_noise"], np.float64))
    start, socket = start.copy(), socket.copy()
    if "active_start_xy_half_range_m" in attrs:  # the ramp curriculum
        start[:2] = np.asarray(attrs["active_start_xy_half_range_m"], np.float64)
    if "active_socket_obs_xy_half_range_m" in attrs:
        socket[:2] = np.asarray(attrs["active_socket_obs_xy_half_range_m"], np.float64)
    return start, socket


def analyze_recording(path: Path, config: Any, *, quiet: bool = False,
                      log: Any = print) -> Optional[Any]:
    """Feed one recording through a :class:`FailureCurriculum`; returns it."""
    import h5py

    from ..interventions.features import TaskGeometry, trial_features
    from .controller import Assignment, FailureCurriculum

    try:
        handle = h5py.File(path, "r")
    except OSError as exc:
        log(f"{path.name}: unreadable ({exc})")
        return None
    with handle:
        spec = handle.get("metadata/policy_spec")
        if spec is None or "eef_offset" not in spec:
            log(f"{path.name}: no keypoint offsets in metadata/policy_spec; skipped")
            return None
        geometry = TaskGeometry(tuple(spec["eef_offset"][()]),
                                tuple(spec["socket_keypoint_offset"][()]))
        randomization = "metadata/collection_config/randomization"
        start = _noise(handle, f"{randomization}/start")
        socket = _noise(handle, f"{randomization}/socket_policy_observation")
        lines: list[str] = []
        curriculum = FailureCurriculum(config, geometry=geometry, log=lines.append)
        trials = handle.get("trials")
        counted = 0
        skipped: dict[str, int] = {}
        for name in sorted(trials.keys()) if trials is not None else []:
            group = trials[name]
            accepted = bool(group.attrs.get("accepted", False))
            reason = skip_reason(group.attrs)
            if reason is None:
                try:
                    flange = np.asarray(
                        group["observations/robot/flange_pose_world_xyzw"][:], float)
                    wrench = np.asarray(group["observations/robot/ext_wrench_world"][:], float)
                    keypoint = np.asarray(
                        group["observations/task/socket_keypoint_exact_world_xyzw"][0], float)
                except KeyError:
                    reason = "without a robot trace"
            if reason is not None:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            assisted = False
            node = group.get("labels/extra/intervention")
            if node is not None:
                flags = np.asarray(node[:], bool)
                if flags.any():
                    assisted = True
                    first = int(np.argmax(flags))
                    flange, wrench = flange[:first + 1], wrench[:first + 1]
            features = trial_features(geometry, flange, wrench, keypoint,
                                      contact_force_n=config.contact_force_n)
            trial_start, trial_socket = _trial_noise(group, start, socket)
            assignment = Assignment(
                trial_index=int(group.attrs.get("attempt_index", counted)),
                experiment=_text(group.attrs.get("failure_curriculum_experiment", "baseline")),
                plan_version=0, start_noise=trial_start, socket_noise=trial_socket)
            repeat = int(group.attrs.get("repeat_index", 0) or 0) != 0
            curriculum.add(
                assignment, features, frame_rotation=geometry.frame(keypoint).rotation,
                succeeded=accepted and not assisted,
                termination_reason=_text(group.attrs.get("termination_reason", "")),
                start_offset=group.attrs.get("start_offset_xyz_rpy", np.zeros(6)),
                socket_offset=group.attrs.get("socket_policy_offset_xyz_rpy", np.zeros(6)),
                counted=not repeat)
            if repeat:
                skipped["retry replays (classified, not counted)"] = skipped.get(
                    "retry replays (classified, not counted)", 0) + 1
            else:
                counted += 1
    others = ", ".join(f"{n} {why}" for why, n in sorted(skipped.items(), key=lambda i: -i[1]))
    log(f"\n== {path.name}: {counted} policy trials counted"
        + (f"; skipped {others}" if others else ""))
    if not quiet:
        for line in lines:
            log(line)
    if curriculum.window:
        if curriculum.since_plan or quiet:
            curriculum.replan()
            log(lines[-1])
    return curriculum


def _analyze(args: argparse.Namespace) -> int:
    from ..config import Phase2Config
    from .config import FailureCurriculumConfig

    if args.config is not None and args.config.is_file():
        config = Phase2Config.load(args.config).failure_curriculum
    else:
        config = FailureCurriculumConfig()
    overrides = {name: getattr(args, name)
                 for name in ("window", "replan_every", "min_trials", "method")
                 if getattr(args, name) is not None}
    config = dataclasses.replace(config, enabled=True, **overrides)
    print(config.describe())
    sources = []
    for source in args.recordings:
        if source.is_dir():
            sources += sorted(source.rglob("*.h5"))
        elif source.exists():
            sources.append(source)
        else:
            print(f"no such recording or directory: {source}", file=sys.stderr)
            return 2
    for path in sources:
        if path.name.endswith(".partial.h5") and not args.partial:
            print(f"\n== {path.name}: unfinished recording; skipped (--partial reads it)")
            continue
        analyze_recording(path, config, quiet=args.quiet)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sparr_phase2_curriculum",
        description="Run the failure curriculum's analysis on recorded sessions.")
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="failure modes and the plan they lead to")
    analyze.add_argument("recordings", nargs="+", type=Path, help=".h5 recordings or directories")
    analyze.add_argument("--config", type=Path, default=Path("phase2_live.yaml"),
                         help="failure_curriculum settings (default: phase2_live.yaml)")
    analyze.add_argument("--window", type=int, help="override failure_curriculum.window")
    analyze.add_argument("--replan-every", dest="replan_every", type=int)
    analyze.add_argument("--min-trials", dest="min_trials", type=int)
    analyze.add_argument("--method", choices=("regions", "continuous"),
                         help="override failure_curriculum.method")
    analyze.add_argument("--quiet", action="store_true", help="only each session's final plan")
    analyze.add_argument("--partial", action="store_true", help="also read .partial.h5 files")
    analyze.set_defaults(handler=_analyze)
    args = parser.parse_args(argv)
    return int(args.handler(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
