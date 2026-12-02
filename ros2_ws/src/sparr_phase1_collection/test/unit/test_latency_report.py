# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

import json

import numpy as np
import pytest

from sparr_phase1_collection.latency_report import analyze, find_traces, format_report, main
from sparr_phase1_collection.pilot_bridge import save_trace

MS = 1_000_000
STREAMS = ("robot_state", "wrist_1", "wrist_2")


def write_trial(folder, name="attempt_00000_r0", ticks=30, wrist_1_delay_ms=66.0):
    """A trial at 15 Hz: robot 2 ms old on arrival, cameras 30 ms; wrist_1 delayed."""
    rows = np.arange(ticks)
    tick_ns = 1_000_000_000 + rows * 66_666_667
    external = np.stack([tick_ns - 3 * MS, tick_ns - 40 * MS, tick_ns - 45 * MS], axis=1)
    arrival = np.array([2, 30, 30]) * MS
    trace = {
        "request_id": rows + 1,
        "seq_num": np.stack([rows * 66, rows * 2, rows * 2], axis=1),
        "status": np.zeros((ticks, 3), dtype=np.int8),
        "external_ns": external,
        "ingress_ns": external + arrival,
        "capture_ns": external + arrival,
    }
    used = external.copy()
    used[:, 1] -= int(wrist_1_delay_ms * MS)
    tick_rows = [
        {
            "request_id": int(request_id),
            "tick_ns": int(tick_ns[row]),
            "used_ns": {name: int(used[row, col]) for col, name in enumerate(STREAMS)},
        }
        for row, request_id in enumerate(trace["request_id"])
    ]
    return save_trace(
        folder / "pilot_trace" / f"{name}.npz",
        sensor_names=STREAMS,
        trace=trace,
        ticks=tick_rows,
        attrs={
            "latency_injection_robot_state_ms": 0.0,
            "latency_injection_wrist_1_ms": wrist_1_delay_ms,
            "latency_injection_wrist_2_ms": 0.0,
        },
    )


def test_latency_age_and_skew_are_recovered_from_the_trace(tmp_path):
    write_trial(tmp_path)
    write_trial(tmp_path, name="attempt_00001_r0")
    result = analyze(find_traces([str(tmp_path)]))
    assert result["files"] == 2 and result["ticks"] == 60
    assert result["configured_injection_ms"]["wrist_1_ms"] == [66.0]

    robot, wrist_1, wrist_2 = (result["streams"][name] for name in STREAMS)
    assert robot["arrival_latency_ms"]["mean"] == pytest.approx(2.0)
    assert wrist_1["arrival_latency_ms"]["p95"] == pytest.approx(30.0)
    assert robot["newest_age_at_tick_ms"]["mean"] == pytest.approx(3.0)
    assert wrist_2["newest_age_at_tick_ms"]["mean"] == pytest.approx(45.0)
    # What the policy was given: wrist_1 is 66 ms older than the newest frame.
    assert wrist_1["measured_injected_delay_ms"]["mean"] == pytest.approx(66.0)
    assert wrist_1["observed_age_at_tick_ms"]["mean"] == pytest.approx(106.0)
    assert wrist_2["measured_injected_delay_ms"]["max"] == pytest.approx(0.0)
    assert robot["rate_hz"] == pytest.approx(990.0, rel=0.01)
    assert wrist_1["rate_hz"] == pytest.approx(30.0, rel=0.01)

    cameras = result["pairs"]["wrist_1 - wrist_2"]
    assert cameras["newest_skew_ms"]["mean"] == pytest.approx(5.0)
    assert cameras["observed_skew_ms"]["mean"] == pytest.approx(-61.0)
    assert cameras["observed_abs_skew_ms"]["mean"] == pytest.approx(61.0)
    assert result["pairs"]["robot_state - wrist_2"]["newest_skew_ms"]["mean"] == pytest.approx(42.0)

    text = format_report(result)
    assert "wrist_1" in text and "injected delay, as measured" in text


def test_the_command_prints_a_report_or_json(tmp_path, capsys):
    path = write_trial(tmp_path)
    assert main([str(path)]) == 0
    assert "Pilot latency report: 1 trial file(s), 30 policy ticks" in capsys.readouterr().out
    assert main([str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ticks"] == 30


def test_missing_or_empty_input_is_reported(tmp_path, capsys):
    assert main([str(tmp_path / "nowhere")]) == 1
    assert main([str(tmp_path)]) == 1
    assert "no Pilot trace files found" in capsys.readouterr().err
