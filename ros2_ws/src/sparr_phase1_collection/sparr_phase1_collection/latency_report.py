# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Latency and synchronisation of the observation streams, from Pilot traces.

    python3 -m sparr_phase1_collection.latency_report <session folder or .npz> ...

Reads the ``pilot_trace/*.npz`` files the collector writes per trial (one row
per policy tick) and prints, per stream and per pair of streams, how late and
how well aligned the data was. All times are in milliseconds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

import numpy as np

STALE = 1


def find_traces(paths: Iterable[str]) -> list[Path]:
    """Trace files named directly, or found anywhere under a folder."""

    found: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            found.extend(sorted(path.rglob("pilot_trace/*.npz")))
            found.extend(sorted(p for p in path.glob("*.npz") if p not in found))
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(f"no such trace file or folder: {path}")
    return [path for path in dict.fromkeys(found) if not path.name.endswith(".tmp.npz")]


def summarize(values: Any) -> dict[str, float] | None:
    """Count, mean, median, 95th percentile and maximum, or None when empty."""

    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def analyze(files: Sequence[Path]) -> dict[str, Any]:
    """Statistics over every tick in ``files``."""

    if not files:
        raise ValueError("no Pilot trace files found")
    names: list[str] | None = None
    columns: dict[str, list[np.ndarray]] = {
        key: [] for key in ("external", "ingress", "used", "tick", "status")
    }
    rates: dict[str, list[float]] = {}
    injected: dict[str, set[float]] = {}
    for path in files:
        with np.load(path) as data:
            file_names = [str(name) for name in data["sensor_names"]]
            if names is None:
                names = file_names
                rates = {name: [] for name in names}
            elif file_names != names:
                raise ValueError(f"{path} has streams {file_names}, expected {names}")
            if len(data["request_id"]) == 0:
                continue
            columns["external"].append(data["external_ns"].astype(np.float64))
            columns["ingress"].append(data["ingress_ns"].astype(np.float64))
            columns["used"].append(data["used_ns"].astype(np.float64))
            columns["tick"].append(data["tick_ns"].astype(np.float64))
            columns["status"].append(data["status"])
            for column, name in enumerate(names):
                seq = data["seq_num"][:, column]
                span_s = (data["ingress_ns"][-1, column] - data["ingress_ns"][0, column]) / 1e9
                if span_s > 0 and seq[-1] > seq[0]:
                    rates[name].append(float(seq[-1] - seq[0]) / span_s)
            for key in data.files:
                if key.startswith("attr_latency_injection_"):
                    injected.setdefault(key[len("attr_latency_injection_") :], set()).add(
                        float(data[key])
                    )
    assert names is not None
    if not columns["tick"]:
        raise ValueError("the trace files contain no policy ticks")
    external = np.concatenate(columns["external"])
    ingress = np.concatenate(columns["ingress"])
    used = np.concatenate(columns["used"])
    tick = np.concatenate(columns["tick"])
    status = np.concatenate(columns["status"])
    has_tick = tick >= 0
    used = np.where(used >= 0, used, np.nan)
    tick_column = np.where(has_tick, tick, np.nan)[:, None]

    streams = {}
    for column, name in enumerate(names):
        streams[name] = {
            # Sample stamp -> arrival in the collector: transport and processing.
            "arrival_latency_ms": summarize((ingress[:, column] - external[:, column]) / 1e6),
            # How old the newest sample is when the policy ticks.
            "newest_age_at_tick_ms": summarize(
                (tick_column[:, 0] - external[:, column]) / 1e6
            ),
            # How old the sample the policy was given is (includes injected delay).
            "observed_age_at_tick_ms": summarize((tick_column[:, 0] - used[:, column]) / 1e6),
            # Newest stamp minus the stamp used: the delay actually injected.
            "measured_injected_delay_ms": summarize((external[:, column] - used[:, column]) / 1e6),
            "rate_hz": float(np.mean(rates[name])) if rates[name] else None,
            "stale_tick_fraction": float(np.mean(status[:, column] == STALE)),
        }
    pairs = {}
    for first in range(len(names)):
        for second in range(first + 1, len(names)):
            pairs[f"{names[first]} - {names[second]}"] = {
                # Positive: the first stream's sample is newer than the second's.
                "newest_skew_ms": summarize((external[:, first] - external[:, second]) / 1e6),
                "observed_skew_ms": summarize((used[:, first] - used[:, second]) / 1e6),
                "observed_abs_skew_ms": summarize(
                    np.abs(used[:, first] - used[:, second]) / 1e6
                ),
            }
    return {
        "files": len(files),
        "ticks": int(has_tick.sum()),
        "snapshots": int(len(tick)),
        "configured_injection_ms": {key: sorted(value) for key, value in sorted(injected.items())},
        "streams": streams,
        "pairs": pairs,
    }


def _row(label: str, stats: dict[str, float] | None) -> str:
    if stats is None:
        return f"  {label:<34} (no data)"
    return (
        f"  {label:<34} {stats['mean']:9.2f} {stats['p50']:9.2f} "
        f"{stats['p95']:9.2f} {stats['max']:9.2f}   n={stats['n']}"
    )


def format_report(result: dict[str, Any]) -> str:
    lines = [
        f"Pilot latency report: {result['files']} trial file(s), {result['ticks']} policy ticks",
    ]
    injection = result["configured_injection_ms"]
    if injection:
        lines.append(
            "Configured injected delay (ms): "
            + ", ".join(f"{key.removesuffix('_ms')}={values}" for key, values in injection.items())
        )
    header = f"  {'':<34} {'mean':>9} {'p50':>9} {'p95':>9} {'max':>9}"
    for name, stream in result["streams"].items():
        rate = stream["rate_hz"]
        lines += [
            "",
            f"{name}  (rate {'n/a' if rate is None else f'{rate:.1f} Hz'}, "
            f"repeated on {100 * stream['stale_tick_fraction']:.1f}% of ticks)",
            header,
            _row("arrival latency: stamp -> node", stream["arrival_latency_ms"]),
            _row("age of newest sample at tick", stream["newest_age_at_tick_ms"]),
            _row("age of sample given to policy", stream["observed_age_at_tick_ms"]),
            _row("injected delay, as measured", stream["measured_injected_delay_ms"]),
        ]
    lines += ["", "Skew between streams (first minus second; positive = first is newer)", header]
    for name, pair in result["pairs"].items():
        lines += [
            _row(f"{name}: newest samples", pair["newest_skew_ms"]),
            _row(f"{name}: given to policy", pair["observed_skew_ms"]),
            _row(f"{name}: |given to policy|", pair["observed_abs_skew_ms"]),
        ]
    lines += [
        "",
        "All values in ms. Stamps are each message's header stamp, so arrival latency",
        "is from that stamp to the collector; it excludes any delay before the stamp",
        "was taken (camera exposure and readout, robot driver).",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+", help="session folder(s) or pilot_trace .npz file(s)")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    try:
        result = analyze(find_traces(args.paths))
    except (FileNotFoundError, ValueError) as error:
        print(f"latency_report: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2) if args.json else format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
