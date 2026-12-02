# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Success, cycle time, smoothness, force and timing metrics per experiment condition.

    python3 -m sparr_phase1_collection.experiment_metrics <session .h5 or folder> ...
        [--group-by folder|file] [--csv OUT.csv] [--trials-csv OUT.csv]
        [--json] [--retrospective]

Reads SPARR session files (Phase 1 collection, Phase 2 collection and eval all
share one layout) and reports one row per trial and one row per condition,
where a condition is a session folder (default) or a single session file.
``--retrospective`` relates the timing features of every trial to its outcome.

Only numeric datasets and attributes are read, never images. Definitions and
units of every column are in ``notes/experiment_metrics.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

import h5py
import numpy as np

from .hdf5_schema import SUPPORTED_CAMERA_NAMES, decode_enabled_cameras

#: Control rate assumed when a trial has no usable tick timestamps.
NOMINAL_RATE_HZ = 15.0
#: Fewest position samples for which acceleration and jerk are reported.
MIN_SMOOTHNESS_SAMPLES = 4
#: ``operator_label`` values that count as an attempt in the success rate.
COUNTED_LABELS = ("success", "failure")
PERMUTATIONS = 2000
PERMUTATION_SEED = 0
SMALL_SAMPLE = 30

LATENCY_ATTRS = (
    "latency_injection_robot_state_ms",
    "latency_injection_wrist_1_ms",
    "latency_injection_wrist_2_ms",
    "latency_discarded_action_count",
    "latency_delayed_tick_count",
)
STEP_TIMERS = ("inference", "composition", "publish")
MOTION_COLUMNS = (
    "n_steps",
    "cycle_time_s",
    "path_length_m",
    "accel_rms_m_s2",
    "accel_peak_m_s2",
    "jerk_rms_m_s3",
    "cmd_accel_rms_m_s2",
    "action_second_diff_rms",
    "peak_force_n",
    "rms_force_n",
    "peak_torque_nm",
)


def timing_columns(cameras: Sequence[str]) -> list[str]:
    """Names of the per-trial timing features, for the given cameras."""

    columns: list[str] = []
    for camera in cameras:
        columns += [f"{camera}_age_mean_ms", f"{camera}_age_max_ms"]
    columns += ["camera_skew_mean_ms", "camera_skew_max_ms", "held_tick_count"]
    columns += [f"{camera}_repeated_frame_count" for camera in cameras]
    for timer in STEP_TIMERS:
        columns += [f"{timer}_mean_ms", f"{timer}_p95_ms"]
    columns += ["control_period_mean_ms", "control_period_jitter_ms"]
    columns += list(LATENCY_ATTRS)
    return columns


# --------------------------------------------------------------------------
# Reading


def find_sessions(paths: Iterable[str]) -> list[Path]:
    """Session files named directly, or found anywhere under a folder."""

    found: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            found.extend(sorted(path.rglob("*.h5")))
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(f"no such session file or folder: {path}")
    return list(dict.fromkeys(found))


def _python(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _array(trial: h5py.Group, path: str) -> np.ndarray | None:
    """A numeric dataset as float64, or None when absent or not numeric."""

    item = trial.get(path)
    if not isinstance(item, h5py.Dataset) or item.dtype.kind not in "biuf":
        return None
    return np.asarray(item, dtype=np.float64)


def _number(attrs: Any, name: str, default: float = float("nan")) -> float:
    try:
        return float(_python(attrs[name])) if name in attrs else default
    except (TypeError, ValueError):
        return default


def _finite(values: np.ndarray | None) -> np.ndarray:
    if values is None:
        return np.empty(0)
    values = np.asarray(values, dtype=np.float64).ravel()
    return values[np.isfinite(values)]


def _stat(values: np.ndarray | None, how: str) -> float:
    values = _finite(values)
    if values.size == 0:
        return float("nan")
    if how == "mean":
        return float(values.mean())
    if how == "max":
        return float(values.max())
    if how == "p95":
        return float(np.percentile(values, 95))
    if how == "std":
        return float(values.std())
    if how == "rms":
        return float(np.sqrt(np.mean(values**2)))
    raise ValueError(how)


def _difference_norms(values: np.ndarray | None, order: int, dt_s: float) -> np.ndarray:
    """Norm of the ``order``-th difference of the rows of ``values``, over dt^order."""

    if values is None or values.ndim != 2 or len(values) < MIN_SMOOTHNESS_SAMPLES:
        return np.empty(0)
    return np.linalg.norm(np.diff(values, n=order, axis=0), axis=1) / dt_s**order


def trial_metrics(trial: h5py.Group, cameras: Sequence[str]) -> dict[str, Any]:
    """The metrics of one trial group. Missing data gives NaN, never an error."""

    attrs = trial.attrs
    label = str(_python(attrs.get("operator_label", "unknown")))
    accepted = bool(_python(attrs.get("accepted", False)))
    row: dict[str, Any] = {
        "trial": trial.name.rsplit("/", 1)[-1],
        "attempt_index": int(_number(attrs, "attempt_index", -1)),
        "success": int(accepted),
        "counted": int(accepted or label in COUNTED_LABELS),
        "accepted": int(accepted),
        "operator_label": label,
        "auto_outcome": str(_python(attrs.get("auto_outcome", ""))),
        "termination_reason": str(_python(attrs.get("termination_reason", ""))),
        "export_eligible": int(bool(_python(attrs.get("export_eligible", False)))),
        "complete": int(bool(_python(attrs.get("complete", False)))),
    }

    # Control ticks: one per observation (N = steps + 1), else one per action.
    ticks = _array(trial, "observations/timing/control_tick_monotonic_ns")
    step_starts = _array(trial, "actions/timing/step_start_monotonic_ns")
    if ticks is None or len(ticks) < 2:
        ticks = step_starts
    if step_starts is not None:
        row["n_steps"] = int(len(step_starts))
    else:
        row["n_steps"] = int(_number(attrs, "action_count", 0))
    periods_s = np.diff(ticks) / 1e9 if ticks is not None and len(ticks) >= 2 else np.empty(0)
    row["cycle_time_s"] = float(ticks[-1] - ticks[0]) / 1e9 if periods_s.size else float("nan")
    row["control_period_mean_ms"] = _stat(periods_s * 1e3, "mean")
    row["control_period_jitter_ms"] = _stat(periods_s * 1e3, "std")
    dt_s = float(periods_s.mean()) if periods_s.size and periods_s.mean() > 0 else 1 / NOMINAL_RATE_HZ

    # Motion of the flange, from the 15 Hz observations.
    pose = _array(trial, "observations/robot/flange_pose_world_xyzw")
    position = pose[:, :3] if pose is not None and pose.ndim == 2 else None
    if position is not None and len(position) >= 2:
        row["path_length_m"] = float(np.linalg.norm(np.diff(position, axis=0), axis=1).sum())
    else:
        row["path_length_m"] = float("nan")
    accel = _difference_norms(position, 2, dt_s)
    row["accel_rms_m_s2"] = _stat(accel, "rms")
    row["accel_peak_m_s2"] = _stat(accel, "max")
    row["jerk_rms_m_s3"] = _stat(_difference_norms(position, 3, dt_s), "rms")

    # The same second difference on what was commanded.
    target = _array(trial, "actions/action/effective_software_flange_target_world_xyzw")
    target_xyz = target[:, :3] if target is not None and target.ndim == 2 else None
    row["cmd_accel_rms_m_s2"] = _stat(_difference_norms(target_xyz, 2, dt_s), "rms")
    action = _array(trial, "actions/action/effective_software_action_normalized")
    row["action_second_diff_rms"] = _stat(_difference_norms(action, 2, 1.0), "rms")

    # External wrench at the TCP: force (N) then torque (Nm).
    wrench = _array(trial, "observations/robot/ext_wrench_tcp")
    if wrench is not None and wrench.ndim == 2 and wrench.shape[1] >= 3 and len(wrench):
        force = np.linalg.norm(wrench[:, :3], axis=1)
        row["peak_force_n"] = _stat(force, "max")
        row["rms_force_n"] = _stat(force, "rms")
        torque = np.linalg.norm(wrench[:, 3:6], axis=1) if wrench.shape[1] >= 6 else None
        row["peak_torque_nm"] = _stat(torque, "max")
    else:
        row["peak_force_n"] = row["rms_force_n"] = row["peak_torque_nm"] = float("nan")

    # Timing features.
    for camera in cameras:
        age = _array(trial, f"observations/timing/{camera}_age_ns")
        row[f"{camera}_age_mean_ms"] = _stat(None if age is None else age / 1e6, "mean")
        row[f"{camera}_age_max_ms"] = _stat(None if age is None else age / 1e6, "max")
        row[f"{camera}_repeated_frame_count"] = _number(attrs, f"{camera}_repeated_frame_count")
    skew = _array(trial, "observations/timing/camera_skew_ns")
    row["camera_skew_mean_ms"] = _stat(None if skew is None else np.abs(skew) / 1e6, "mean")
    row["camera_skew_max_ms"] = _stat(None if skew is None else np.abs(skew) / 1e6, "max")
    row["held_tick_count"] = _number(attrs, "held_tick_count")
    row["held_guard_bitmask"] = int(_number(attrs, "held_guard_bitmask", 0))
    for timer in STEP_TIMERS:
        values = _array(trial, f"actions/timing/{timer}_ns")
        row[f"{timer}_mean_ms"] = _stat(None if values is None else values / 1e6, "mean")
        row[f"{timer}_p95_ms"] = _stat(None if values is None else values / 1e6, "p95")
    for name in LATENCY_ATTRS:
        row[name] = _number(attrs, name, 0.0)
    return row


def _group_labels(files: Sequence[Path], group_by: str) -> dict[Path, str]:
    keys = {path: (path.parent if group_by == "folder" else path) for path in files}
    distinct = sorted(set(keys.values()))
    if len(distinct) <= 1:
        return {path: (key.name or str(key)) for path, key in keys.items()}
    common = Path(os.path.commonpath([str(key.resolve()) for key in distinct]))
    return {path: str(key.resolve().relative_to(common)) for path, key in keys.items()}


def load_trials(
    files: Sequence[Path], group_by: str = "folder"
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Per-trial rows from ``files``, the cameras seen, and notes on skipped files."""

    labels = _group_labels(files, group_by)
    rows: list[dict[str, Any]] = []
    cameras: list[str] = []
    notes: list[str] = []
    for path in files:
        try:
            with h5py.File(path, "r") as file:
                trials = file.get("trials")
                if not isinstance(trials, h5py.Group):
                    notes.append(f"skipped {path}: no 'trials' group")
                    continue
                try:
                    enabled = list(decode_enabled_cameras(file.attrs["enabled_cameras"]))
                except Exception:  # absent or unreadable: look for every camera
                    enabled = list(SUPPORTED_CAMERA_NAMES)
                cameras += [name for name in enabled if name not in cameras]
                for name in sorted(trials):
                    trial = trials[name]
                    if not isinstance(trial, h5py.Group):
                        continue
                    try:
                        row = trial_metrics(trial, enabled)
                    except Exception as error:  # one damaged trial must not end the report
                        notes.append(f"skipped {path.name}/{name}: {type(error).__name__}: {error}")
                        continue
                    rows.append({"group": labels[path], "session_file": path.name, **row})
        except OSError as error:
            notes.append(f"skipped {path}: cannot open ({error})")
    return rows, cameras, notes


# --------------------------------------------------------------------------
# Statistics


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% by default)."""

    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _nan_stat(values: Sequence[float], how: str) -> float:
    finite = _finite(np.asarray(list(values), dtype=np.float64))
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite)) if how == "median" else float(finite.mean())


def summarize_conditions(
    rows: Sequence[dict[str, Any]], cameras: Sequence[str]
) -> list[dict[str, Any]]:
    """One row per group. Rates and means are over counted trials only."""

    metric_names = [name for name in MOTION_COLUMNS if name != "cycle_time_s"]
    metric_names += timing_columns(cameras)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    summary = []
    for group, members in groups.items():
        counted = [row for row in members if row["counted"]]
        wins = [row for row in counted if row["success"]]
        low, high = wilson_interval(len(wins), len(counted))
        entry: dict[str, Any] = {
            "group": group,
            "n_trials": len(members),
            "n_counted": len(counted),
            "n_success": len(wins),
            "success_rate": len(wins) / len(counted) if counted else float("nan"),
            "success_rate_wilson95_low": low,
            "success_rate_wilson95_high": high,
            "cycle_time_success_mean_s": _nan_stat([r["cycle_time_s"] for r in wins], "mean"),
            "cycle_time_success_median_s": _nan_stat([r["cycle_time_s"] for r in wins], "median"),
            "cycle_time_all_mean_s": _nan_stat([r["cycle_time_s"] for r in counted], "mean"),
            "cycle_time_all_median_s": _nan_stat([r["cycle_time_s"] for r in counted], "median"),
        }
        for name in metric_names:
            entry[f"mean_{name}"] = _nan_stat([row.get(name, float("nan")) for row in counted], "mean")
        summary.append(entry)
    return summary


def point_biserial(feature: np.ndarray, outcome: np.ndarray) -> float:
    """Pearson correlation of a feature with a 0/1 outcome; NaN if either is constant."""

    feature = np.asarray(feature, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    if feature.size < 3 or np.ptp(feature) == 0 or np.ptp(outcome) == 0:
        return float("nan")
    x = feature - feature.mean()
    y = outcome - outcome.mean()
    return float((x @ y) / math.sqrt((x @ x) * (y @ y)))


def permutation_p_value(
    feature: np.ndarray,
    outcome: np.ndarray,
    permutations: int = PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
) -> float:
    """Two-sided p-value of the point-biserial correlation, by shuffling outcomes."""

    observed = point_biserial(feature, outcome)
    if not math.isfinite(observed):
        return float("nan")
    rng = np.random.default_rng(seed)
    x = np.asarray(feature, dtype=np.float64)
    x = x - x.mean()
    y = np.asarray(outcome, dtype=np.float64)
    y = y - y.mean()
    scale = math.sqrt((x @ x) * (y @ y))
    hits = 0
    for _ in range(permutations):
        if abs(float(x @ rng.permutation(y)) / scale) >= abs(observed) - 1e-12:
            hits += 1
    return (hits + 1) / (permutations + 1)


def _quartile_rates(feature: np.ndarray, outcome: np.ndarray) -> list[dict[str, Any]]:
    edges = np.quantile(feature, [0.25, 0.5, 0.75])
    bins = np.searchsorted(edges, feature, side="left")
    result = []
    for quartile in range(4):
        mask = bins == quartile
        n = int(mask.sum())
        result.append(
            {
                "quartile": quartile + 1,
                "n": n,
                "feature_min": float(feature[mask].min()) if n else float("nan"),
                "feature_max": float(feature[mask].max()) if n else float("nan"),
                "success_rate": float(outcome[mask].mean()) if n else float("nan"),
            }
        )
    return result


def retrospective(
    rows: Sequence[dict[str, Any]],
    cameras: Sequence[str],
    permutations: int = PERMUTATIONS,
    strongest: int = 3,
) -> dict[str, Any]:
    """How each timing feature relates to success, over counted trials."""

    counted = [row for row in rows if row["counted"]]
    outcome = np.array([row["success"] for row in counted], dtype=np.float64)
    cautions = []
    if len(counted) < SMALL_SAMPLE:
        cautions.append(
            f"only {len(counted)} trials (< {SMALL_SAMPLE}): correlations and p-values "
            "are unreliable"
        )
    if len(counted) and np.ptp(outcome) == 0:
        cautions.append("every trial has the same outcome: nothing can be related to success")
    features = []
    for name in timing_columns(cameras):
        values = np.array([row.get(name, float("nan")) for row in counted], dtype=np.float64)
        keep = np.isfinite(values)
        x, y = values[keep], outcome[keep]
        features.append(
            {
                "feature": name,
                "n": int(keep.sum()),
                "mean_success": float(x[y == 1].mean()) if (y == 1).any() else float("nan"),
                "mean_failure": float(x[y == 0].mean()) if (y == 0).any() else float("nan"),
                "point_biserial_r": point_biserial(x, y),
                "permutation_p": permutation_p_value(x, y, permutations),
            }
        )
    ranked = sorted(
        (f for f in features if math.isfinite(f["point_biserial_r"])),
        key=lambda f: -abs(f["point_biserial_r"]),
    )
    quartiles = {}
    for feature in ranked[:strongest]:
        values = np.array([row.get(feature["feature"], float("nan")) for row in counted])
        keep = np.isfinite(values)
        quartiles[feature["feature"]] = _quartile_rates(values[keep], outcome[keep])
    return {
        "n_trials": len(counted),
        "n_success": int(outcome.sum()),
        "permutations": permutations,
        "tests": len(ranked),
        "cautions": cautions,
        "features": features,
        "quartiles": quartiles,
    }


# --------------------------------------------------------------------------
# Output


def _cell(value: Any) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "-"
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value)


def _table(header: Sequence[str], body: Sequence[Sequence[Any]]) -> list[str]:
    cells = [list(header)] + [[_cell(value) for value in line] for line in body]
    widths = [max(len(line[column]) for line in cells) for column in range(len(header))]
    lines = []
    for line in cells:
        parts = [line[0].ljust(widths[0])]
        parts += [text.rjust(width) for text, width in zip(line[1:], widths[1:])]
        lines.append("  " + "  ".join(parts).rstrip())
    return lines


def format_report(
    rows: Sequence[dict[str, Any]],
    conditions: Sequence[dict[str, Any]],
    cameras: Sequence[str],
    retro: dict[str, Any] | None = None,
    notes: Sequence[str] = (),
) -> str:
    files = len({(row["group"], row["session_file"]) for row in rows})
    lines = [f"Experiment metrics: {len(rows)} trial(s) in {files} session file(s)", ""]
    lines.append("Outcome (rate over counted trials = labelled success or failure; Wilson 95%)")
    lines += _table(
        ["condition", "trials", "counted", "success", "rate", "ci_low", "ci_high",
         "cycle_s(succ)", "median_s(succ)", "cycle_s(all)", "median_s(all)"],
        [
            [c["group"], c["n_trials"], c["n_counted"], c["n_success"], c["success_rate"],
             c["success_rate_wilson95_low"], c["success_rate_wilson95_high"],
             c["cycle_time_success_mean_s"], c["cycle_time_success_median_s"],
             c["cycle_time_all_mean_s"], c["cycle_time_all_median_s"]]
            for c in conditions
        ],
    )
    motion = ["path_length_m", "accel_rms_m_s2", "accel_peak_m_s2", "jerk_rms_m_s3",
              "cmd_accel_rms_m_s2", "peak_force_n", "rms_force_n", "peak_torque_nm"]
    lines += ["", "Motion and force (mean per trial; jerk is coarse at 15 Hz)"]
    lines += _table(
        ["condition"] + motion,
        [[c["group"]] + [c[f"mean_{name}"] for name in motion] for c in conditions],
    )
    timing = [f"{camera}_age_mean_ms" for camera in cameras]
    timing += ["camera_skew_mean_ms", "camera_skew_max_ms", "held_tick_count",
               "inference_mean_ms", "inference_p95_ms", "control_period_mean_ms",
               "control_period_jitter_ms"]
    lines += ["", "Timing (mean per trial)"]
    lines += _table(
        ["condition"] + timing,
        [[c["group"]] + [c[f"mean_{name}"] for name in timing] for c in conditions],
    )
    injected = [name for name in LATENCY_ATTRS if any(c[f"mean_{name}"] for c in conditions)]
    if injected:
        lines += ["", "Injected latency (mean per trial)"]
        lines += _table(
            ["condition"] + injected,
            [[c["group"]] + [c[f"mean_{name}"] for name in injected] for c in conditions],
        )
    if retro is not None:
        lines += [
            "",
            f"Retrospective: timing features vs success, n = {retro['n_trials']} counted "
            f"trials ({retro['n_success']} successes), {retro['permutations']} permutations",
        ]
        lines += [f"  CAUTION: {text}" for text in retro["cautions"]]
        lines += _table(
            ["feature", "n", "mean(success)", "mean(failure)", "r_pb", "perm_p"],
            [
                [f["feature"], f["n"], f["mean_success"], f["mean_failure"],
                 f["point_biserial_r"], f["permutation_p"]]
                for f in retro["features"]
            ],
        )
        lines.append(
            f"  p-values are not corrected for the {retro['tests']} features tested; "
            "an association is not a cause."
        )
        lines.append(
            "  Maxima, p95s and counts grow with trial length, and failed trials usually "
            "run longer: prefer the *_mean_* features."
        )
        for name, quartiles in retro["quartiles"].items():
            lines += ["", f"  Success rate by quartile of {name}"]
            lines += [
                "  " + line
                for line in _table(
                    ["quartile", "n", "from", "to", "success_rate"],
                    [[f"Q{q['quartile']}", q["n"], q["feature_min"], q["feature_max"],
                      q["success_rate"]] for q in quartiles],
                )
            ]
    if notes:
        lines += [""] + [f"note: {text}" for text in notes]
    return "\n".join(lines)


def write_csv(path: str, rows: Sequence[dict[str, Any]]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: ("" if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
            )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+", help="session .h5 file(s) or folder(s)")
    parser.add_argument("--group-by", choices=("folder", "file"), default="folder",
                        help="what one condition is (default: each session folder)")
    parser.add_argument("--csv", help="write the per-condition table here")
    parser.add_argument("--trials-csv", help="write the per-trial table here")
    parser.add_argument("--json", action="store_true", help="print everything as JSON")
    parser.add_argument("--retrospective", action="store_true",
                        help="relate the timing features of each trial to success")
    args = parser.parse_args(argv)
    try:
        files = find_sessions(args.paths)
    except FileNotFoundError as error:
        print(f"experiment_metrics: {error}", file=sys.stderr)
        return 1
    rows, cameras, notes = load_trials(files, args.group_by)
    if not rows:
        for text in notes:
            print(f"experiment_metrics: {text}", file=sys.stderr)
        print("experiment_metrics: no trials found", file=sys.stderr)
        return 1
    conditions = summarize_conditions(rows, cameras)
    retro = retrospective(rows, cameras) if args.retrospective else None
    if args.csv:
        write_csv(args.csv, conditions)
    if args.trials_csv:
        write_csv(args.trials_csv, rows)
    if args.json:
        result = {"conditions": conditions, "trials": rows, "notes": notes}
        if retro is not None:
            result["retrospective"] = retro
        print(json.dumps(_json_safe(result), indent=2))
    else:
        print(format_report(rows, conditions, cameras, retro, notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
