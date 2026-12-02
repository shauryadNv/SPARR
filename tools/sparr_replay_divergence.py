#!/usr/bin/env python3
"""How far demo replays diverged from the trials they replayed.

Reads replay sessions written by ``session.sh replay`` and compares every
finished replay with its source trial (for an augmented demo, its original
recorded trial), step by step: replay step k commanded
the same target as source step k, so any difference in where the arm went is
the divergence. Per replay it reports:

* outcome, and steps run (replay / source; more steps means it took longer
  to reach the success check, or held the last target waiting for it);
* flange position deviation from the source at the same step (mean, max, and
  at the source's last step), and the largest orientation deviation;
* final tool-keypoint-to-socket distance, replay vs source;
* peak contact force |F| at the TCP, replay vs source.

Attempts whose reset failed before the replay began are not counted (the node
reruns them). Then a per-source-trial summary (successes over replays, mean deviation).

Run inside the container:

  ./docker/phase1/session.sh shell -c \\
    'python3 "$SPARR_REPO"/tools/sparr_replay_divergence.py data/replay [--json out.json]'
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np

FLANGE = "observations/robot/flange_pose_world_xyzw"
WRENCH = "observations/robot/ext_wrench_tcp"
DISTANCE = "observations/task/eef_keypoint_to_socket_keypoint_distance_m"
ACTIONS = "actions/action/effective_software_action_normalized"


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _replay_files(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if path.is_dir():
            out += sorted(p for p in path.glob("*.h5") if not p.name.endswith(".partial.h5"))
        else:
            out.append(path)
    return out


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(a * b, axis=-1)) / (
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    )
    return np.degrees(2.0 * np.arccos(np.clip(dot, -1.0, 1.0)))


def _last(group: h5py.Group, path: str) -> float:
    values = np.asarray(group[path][:], np.float64) if path in group else np.array([])
    values = values[np.isfinite(values)]
    return float(values[-1]) if values.size else float("nan")


def _peak_force(group: h5py.Group) -> float:
    if WRENCH not in group:
        return float("nan")
    force = np.asarray(group[WRENCH][:, :3], np.float64)
    norms = np.linalg.norm(force[np.all(np.isfinite(force), axis=1)], axis=1)
    return float(norms.max()) if norms.size else float("nan")


def compare(replay: h5py.Group, source: h5py.Group) -> dict[str, Any]:
    replay_flange = np.asarray(replay[FLANGE][:], np.float64)
    source_flange = np.asarray(source[FLANGE][:], np.float64)
    n = min(len(replay_flange), len(source_flange))
    rf, sf = replay_flange[:n], source_flange[:n]
    ok = np.all(np.isfinite(rf), axis=1) & np.all(np.isfinite(sf), axis=1)
    position = np.linalg.norm(rf[ok, :3] - sf[ok, :3], axis=1) * 1e3
    angle = _angle_deg(rf[ok, 3:], sf[ok, 3:])
    return {
        "succeeded": bool(replay.attrs.get("accepted", False)),
        "label": _text(replay.attrs.get("operator_label", "")),
        "termination": _text(replay.attrs.get("termination_reason", "")),
        "steps": int(len(replay[ACTIONS])) if ACTIONS in replay else 0,
        "source_steps": int(len(source[ACTIONS])) if ACTIONS in source else 0,
        "position_dev_mean_mm": float(position.mean()) if position.size else float("nan"),
        "position_dev_max_mm": float(position.max()) if position.size else float("nan"),
        "position_dev_end_mm": float(position[-1]) if position.size else float("nan"),
        "orientation_dev_max_deg": float(angle.max()) if angle.size else float("nan"),
        "final_socket_distance_mm": 1e3 * _last(replay, DISTANCE),
        "source_final_socket_distance_mm": 1e3 * _last(source, DISTANCE),
        "peak_force_n": _peak_force(replay),
        "source_peak_force_n": _peak_force(source),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("replays", nargs="+", type=Path,
                        help="replay .h5 files or directories (e.g. data/replay)")
    parser.add_argument("--json", type=Path, default=None, help="also write the rows here")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    resets_failed = 0
    sources: dict[str, h5py.File] = {}
    try:
        for path in _replay_files(args.replays):
            with h5py.File(path, "r") as handle:
                if not bool(handle.attrs.get("replay", False)):
                    print(f"skipping {path.name}: not a replay session")
                    continue
                for name in sorted(handle["trials"]):
                    trial = handle["trials"][name]
                    if not bool(trial.attrs.get("complete", False)):
                        continue
                    if "replay_source_file" not in trial.attrs:
                        continue  # e.g. an aborted attempt with no replay attached
                    if ACTIONS not in trial or len(trial[ACTIONS]) == 0:
                        # The reset failed before the replay began (e.g. a
                        # reposition timeout); the node ran that replay again.
                        resets_failed += 1
                        continue
                    # An augmented demo's replay is compared with its original trial.
                    original = _text(trial.attrs.get("replay_original_file", ""))
                    source_file = original or _text(trial.attrs["replay_source_file"])
                    source_trial = _text(trial.attrs.get("replay_original_trial", "")) \
                        if original else _text(trial.attrs["replay_source_trial"])
                    if source_file not in sources:
                        sources[source_file] = h5py.File(source_file, "r")
                    try:
                        row = compare(trial, sources[source_file]["trials"][source_trial])
                    except KeyError as exc:  # a trial still being written
                        print(f"skipping {path.name}/{name}: {exc}")
                        continue
                    label = (f"{Path(_text(trial.attrs['replay_source_file'])).name}/"
                             f"{_text(trial.attrs['replay_source_trial'])}")
                    row.update({
                        "replay_file": path.name,
                        "replay_trial": name,
                        "source": label,
                        "original": f"{Path(source_file).name}/{source_trial}",
                        "repeat": int(trial.attrs.get("replay_repeat", -1)),
                    })
                    rows.append(row)
    finally:
        for handle in sources.values():
            handle.close()

    if not rows:
        print("no finished replays found")
        return 1

    width = max(52, *(len(r["source"]) for r in rows))
    print(f"{'source trial':<{width}} {'rep':>3} {'result':<8} {'steps':>9} "
          f"{'dev mean/max/end mm':>21} {'rot max':>8} {'final dist mm':>15} {'peak |F| N':>13}")
    for r in rows:
        print(f"{r['source']:<{width}} {r['repeat']:>3} {'success' if r['succeeded'] else r['label'][:8]:<8} "
              f"{r['steps']:>4}/{r['source_steps']:<4} "
              f"{r['position_dev_mean_mm']:6.2f}/{r['position_dev_max_mm']:6.2f}/{r['position_dev_end_mm']:6.2f} "
              f"{r['orientation_dev_max_deg']:7.2f}° "
              f"{r['final_socket_distance_mm']:6.1f}/{r['source_final_socket_distance_mm']:<6.1f} "
              f"{r['peak_force_n']:5.1f}/{r['source_peak_force_n']:<5.1f}")

    per_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        per_source[r["source"]].append(r)
    print("\nper source trial: successes/replays, mean position deviation")
    for source, group in per_source.items():
        hits = sum(r["succeeded"] for r in group)
        mean_dev = np.nanmean([r["position_dev_mean_mm"] for r in group])
        print(f"  {source:<{width}} {hits}/{len(group)}   {mean_dev:5.2f} mm")
    hits = sum(r["succeeded"] for r in rows)
    always = sum(all(r["succeeded"] for r in g) for g in per_source.values())
    print(f"\noverall: {hits}/{len(rows)} replays succeeded ({100.0 * hits / len(rows):.1f}%); "
          f"{always}/{len(per_source)} source trials succeeded on every replay; "
          f"mean position deviation {np.nanmean([r['position_dev_mean_mm'] for r in rows]):.2f} mm")
    if resets_failed:
        print(f"({resets_failed} attempt(s) whose reset failed before the replay began "
              "are not counted; those replays were run again)")

    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"rows written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
