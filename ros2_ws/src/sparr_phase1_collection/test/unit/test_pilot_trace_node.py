# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""The collector's Pilot calls for one trial, end to end, against the real library."""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sparr_phase1_collection import pilot_bridge  # noqa: E402
from sparr_phase1_collection.collector_node import Phase1CollectorNode  # noqa: E402
from sparr_phase1_collection.latency_injection import LatencyInjectionConfig  # noqa: E402
from sparr_phase1_collection.latency_report import analyze, find_traces  # noqa: E402

REPO = Path(__file__).resolve().parents[5]
MS = 1_000_000


def test_a_trial_is_traced_and_reported(tmp_path):
    try:
        pilot_bridge.resolve_library_path("", REPO)
    except pilot_bridge.PilotError as error:
        pytest.skip(str(error))
    node = object.__new__(Phase1CollectorNode)
    node._enabled_camera_names = ("wrist_1", "wrist_2")
    node._repository_root = REPO
    node._latency = LatencyInjectionConfig(wrist_1_ms=66.0)
    node._config = types.SimpleNamespace(
        pilot=types.SimpleNamespace(library_path="", ring_size=8, staleness_threshold=0),
        policy=types.SimpleNamespace(control_rate_hz=15.0),
    )
    node._attempt_index, node._attempt_repeat_index = 7, 0
    node._writer = types.SimpleNamespace(partial_path=tmp_path / "session.partial.h5")
    logged = []
    node.get_logger = lambda: types.SimpleNamespace(
        info=logged.append, warning=lambda *a, **k: logged.append(a)
    )
    node._pilot_ticks = []
    node._setup_pilot()
    try:
        assert node._pilot.sensor_names == ("robot_state", "wrist_1", "wrist_2")
        node._pilot_begin_trial()
        for _ in range(4):
            now = time.time_ns()
            node._pilot.ingest("robot_state", now - 1 * MS)
            node._pilot.ingest("wrist_1", now - 30 * MS)
            node._pilot.ingest("wrist_2", now - 30 * MS)
            frames = (
                types.SimpleNamespace(camera_id="wrist_1", timestamp_ns=now - 96 * MS),
                types.SimpleNamespace(camera_id="wrist_2", timestamp_ns=now - 30 * MS),
            )
            bundle = types.SimpleNamespace(
                snapshot=types.SimpleNamespace(ros_timestamp_ns=now - 1 * MS),
                cameras=types.SimpleNamespace(frames=frames),
            )
            node._pilot_snapshot(bundle, time.monotonic_ns())
        node._pilot_save_trial()
    finally:
        node._pilot.close()

    files = find_traces([str(tmp_path)])
    assert [path.name.split("_r0_")[0] for path in files] == ["attempt_00007"]
    result = analyze(files)
    assert result["ticks"] == 4
    assert result["configured_injection_ms"]["wrist_1_ms"] == [66.0]
    wrist_1 = result["streams"]["wrist_1"]
    assert wrist_1["measured_injected_delay_ms"]["mean"] == pytest.approx(66.0, abs=1.0)
    assert 30.0 <= wrist_1["arrival_latency_ms"]["mean"] < 60.0
    assert result["streams"]["wrist_2"]["measured_injected_delay_ms"]["mean"] == pytest.approx(
        0.0, abs=1.0
    )
    skew = result["pairs"]["wrist_1 - wrist_2"]["observed_skew_ms"]["mean"]
    assert skew == pytest.approx(-66.0, abs=1.0)
