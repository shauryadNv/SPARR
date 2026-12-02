"""``sparr_phase2_interventions``: build or inspect an intervention library.

  sparr_phase2_interventions build data/phase1 data/runs/... --out data/interventions/library.npz
  sparr_phase2_interventions show data/interventions/library.npz

``build`` reads recordings (files or directories) and never modifies them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np


def _build(args: argparse.Namespace) -> int:
    from .builder import BuildOptions, build_library

    options = BuildOptions(
        contact_force_n=args.contact_force_n, lead_steps=args.lead_steps,
        predictor_contact_steps=args.predictor_contact_steps,
        target_precision=args.target_precision, stall_steps=args.stall_steps,
        stall_progress_m=args.stall_progress_m,
    )
    for source in args.sources:
        if not source.exists():
            print(f"no such recording or directory: {source}", file=sys.stderr)
            return 2
    print(f"Building an intervention library from {len(args.sources)} source(s)")
    library = build_library(args.sources, options)
    if not library.entries:
        print("No usable successful trial was found; nothing written.", file=sys.stderr)
        return 1
    path = library.save(args.out)
    print(f"\nWrote {path}")
    _show(library, args.lead_steps)
    return 0


def _show(library, lead_steps: int) -> None:
    from .builder import describe_stats

    print(f"\n{library.describe()}\n")
    print(f"{'run':<48} {'trials':>6} {'succ':>5} {'kept':>5} {'fail':>5} "
          f"{'hole x,y mm':>14} {'seat mm':>8} {'rim mm':>7}")
    for run in sorted(library.runs.values(), key=lambda r: r.created_utc):
        cal = run.calibration
        where = (f"{cal.hole_xy[0] * 1e3:6.2f},{cal.hole_xy[1] * 1e3:6.2f} "
                 f"{cal.seated_height * 1e3:8.2f} {cal.rim_height * 1e3:7.2f}"
                 if cal else f"{'(not calibrated)':>31}")
        print(f"{run.name[:48]:<48} {run.trials:>6} {run.successes:>5} {run.validated:>5} "
              f"{run.failures:>5} {where}")
    template = library.template(lead_steps)
    if template is not None:
        approach, contact = template.approach * 1e3, template.contact * 1e3
        print(f"\nwaypoint template ({template.entries} entries, relative to hole and seat, mm):"
              f"\n  good pre-contact state ({lead_steps} ticks before contact): "
              f"{np.round(approach, 2).tolist()}"
              f"\n  first contact: {np.round(contact, 2).tolist()}")
    for line in describe_stats(library.meta.get("detector_stats") or {}):
        print(line)


def _dry_run(args: argparse.Namespace) -> int:
    """Feed a recorded trial to the supervisor; print the recovery it would command.

    The recorded observations are replayed until a detector fires (or the
    trial ends); from there the arm is simulated as following every command
    exactly, in free space -- no contact, so this shows the commanded path,
    not whether it would insert. Nothing is sent anywhere.
    """
    import dataclasses
    import types

    import h5py
    from sparr_phase1_collection.pose_math import Pose, apply_world_pose_delta

    from ..config import Phase2Config
    from .detectors import InterventionContext
    from .features import TaskGeometry
    from .library import InterventionLibrary
    from .supervisor import InterventionSupervisor

    config = Phase2Config.load(args.config).interventions
    overrides: dict = {"enabled": True, "library_path": str(args.library)}
    if args.method:
        overrides["method"] = args.method
    if args.detector:
        overrides["detector"] = tuple(args.detector)
    if args.good_state:
        overrides["good_state"] = args.good_state
    if config.agent.backend == "claude":
        overrides["agent"] = dataclasses.replace(config.agent, backend="heuristic")
        print("dry run: the claude planner is replaced by the heuristic (nothing is sent)")
    config = dataclasses.replace(config, **overrides)
    with h5py.File(args.recording, "r") as handle:
        spec = handle["metadata/policy_spec"]
        geometry = TaskGeometry(tuple(spec["eef_offset"][()]),
                                tuple(spec["socket_keypoint_offset"][()]))
        recorded = handle.get("metadata/collection_config/policy/action_scale_multiplier")
        multiplier = 1.0 if recorded is None else float(recorded[()])
        scales = (multiplier * np.asarray(spec["position_scale"][()], float),
                  multiplier * np.asarray(spec["orientation_scale"][()], float))
        rate = float(handle["metadata/collection_config/policy/control_rate_hz"][()])
        clip = float(handle.attrs.get("training_action_clip", 1.0))
        group = handle["trials"][args.trial]
        flange = np.asarray(group["observations/robot/flange_pose_world_xyzw"][:], float)
        wrench = np.asarray(group["observations/robot/ext_wrench_world"][:], float)
        keypoint = np.asarray(group["observations/task/socket_keypoint_exact_world_xyzw"][0])
        start = Pose.from_vector(group.attrs["randomized_start_flange_pose_world_xyzw"])
    supervisor = InterventionSupervisor(
        config, geometry=geometry, position_scale=scales[0], orientation_scale=scales[1],
        action_clip=clip, control_rate_hz=rate, library=InterventionLibrary.load(args.library),
        # As a live session would be once it has calibrated itself: the
        # recording's own run, if the library has it.
        run_name=args.recording.name, log=print)
    calibration = supervisor.calibration()
    if calibration is None:
        print("the library has no calibrated run for this geometry", file=sys.stderr)
        return 1

    def relative(pose_vector: np.ndarray) -> np.ndarray:
        tip = supervisor.trace.frame.to_local(geometry.tool_tip(pose_vector))
        return calibration.relative(tip) * 1e3

    def record(pose_vector: np.ndarray, force: np.ndarray) -> dict:
        return {"robot": {"flange_pose_world_xyzw": pose_vector, "ext_wrench_world": force},
                "task": {"socket_keypoint_exact_world_xyzw": keypoint}}

    targets = types.SimpleNamespace(randomized_start=start)
    step, index = None, 0
    for index, (pose_vector, force) in enumerate(zip(flange, wrench)):
        supervisor.observe(record(pose_vector, force))
        context = InterventionContext(index, None, Pose.from_vector(pose_vector), None,
                                      targets, supervisor.count)
        step = supervisor.step(context, success_pending=False)
        if step is not None:
            break
    if step is None:
        print(f"{args.trial}: no detector fired in {len(flange)} recorded steps")
        return 0
    entry = supervisor.entries[-1]
    print(f"{args.trial}: step {index}: {entry['reason']}\n  {entry['method']}: {entry['plan']}")
    for key in ("note", "fallback"):
        if entry.get(key):
            print(f"  {key}: {entry[key]}")
    print(f"  tip now (mm from the hole, height above the seat): "
          f"{np.round(relative(flange[index]), 1).tolist()}")
    pose = Pose.from_vector(flange[index])
    last, ticks = None, 0
    while step is not None and ticks < args.max_ticks:
        if step.phase != last:
            print(f"  tick {ticks:4d}  {step.phase:<8} tip {np.round(relative(pose.as_vector()), 1).tolist()}")
            last = step.phase
        pose = apply_world_pose_delta(pose, step.action[:3] * scales[0], step.action[3:] * scales[1])
        supervisor.command(pose.as_vector())
        if step.done:
            break
        ticks += 1
        supervisor.observe(record(pose.as_vector(), wrench[0]))
        step = supervisor.step(InterventionContext(index + ticks, None, pose, None, targets,
                                                   supervisor.count), success_pending=False)
    for failure in supervisor.entries[-1]["failures"]:
        print(f"  failed: {failure}")
        if "off the recorded trajectory" in failure:
            print("    (expected here once the recording touched the socket: the dry run "
                  "has no socket to stop the arm where the recorded one stopped)")
    print(f"  tick {ticks:4d}  end      tip {np.round(relative(pose.as_vector()), 1).tolist()}"
          f"  ({'plan finished' if step is not None and step.done else 'tick limit'})")
    supervisor.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sparr_phase2_interventions",
        description="Build or inspect the automated-intervention library.")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="mine recordings of training runs")
    build.add_argument("sources", nargs="+", type=Path, help=".h5 recordings or directories")
    build.add_argument("--out", "-o", type=Path, required=True, help="library .npz to write")
    build.add_argument("--contact-force-n", type=float, default=5.0,
                       help="|F - F at rollout start| that marks contact (default 5 N)")
    build.add_argument("--lead-steps", type=int, default=5,
                       help="good state: ticks before first contact, for the summary")
    build.add_argument("--predictor-contact-steps", type=int, default=10,
                       help="predict failure this many ticks into a contact (default 10)")
    build.add_argument("--target-precision", type=float, default=0.9,
                       help="precision the predictor's threshold must reach out of fold")
    build.add_argument("--stall-steps", type=int, default=30)
    build.add_argument("--stall-progress-m", type=float, default=0.001)
    build.set_defaults(handler=_build)

    show = commands.add_parser("show", help="summarize a library")
    show.add_argument("library", type=Path)
    show.add_argument("--lead-steps", type=int, default=5)
    show.set_defaults(handler=lambda args: _show_file(args.library, args.lead_steps))

    dry = commands.add_parser(
        "dry-run", help="print the recovery a recorded trial would get (no robot)")
    dry.add_argument("recording", type=Path)
    dry.add_argument("trial", help="trial group name, e.g. trial_000003")
    dry.add_argument("--library", type=Path, required=True)
    dry.add_argument("--config", type=Path, default=Path("phase2_live.yaml"))
    dry.add_argument("--method", choices=("retract_resume", "replay", "waypoints", "agent"))
    dry.add_argument("--detector", nargs="+", help="override interventions.detector")
    dry.add_argument("--good-state", help="override interventions.good_state")
    dry.add_argument("--max-ticks", type=int, default=600)
    dry.set_defaults(handler=_dry_run)

    args = parser.parse_args(argv)
    return int(args.handler(args) or 0)


def _show_file(path: Path, lead_steps: int) -> int:
    from .library import InterventionLibrary, LibraryError

    try:
        library = InterventionLibrary.load(path)
    except LibraryError as exc:
        print(exc, file=sys.stderr)
        return 1
    _show(library, lead_steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
