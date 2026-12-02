# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Against the real Pilot library; skipped until tools/build_pilot.sh has built it."""

import gc
from pathlib import Path
import time

import numpy as np
import pytest

from sparr_phase1_collection.pilot_bridge import (
    PilotBridge,
    PilotError,
    realtime_minus_monotonic_ns,
    resolve_library_path,
    save_trace,
)

REPO = Path(__file__).resolve().parents[5]
STREAMS = ("robot_state", "wrist_1", "wrist_2")


@pytest.fixture
def bridge():
    try:
        library = resolve_library_path("", REPO)
    except PilotError as error:
        pytest.skip(str(error))
    bridge = PilotBridge(library, STREAMS, ring_size=8)
    yield bridge
    bridge.close()


def test_no_snapshot_until_every_stream_has_a_sample(bridge):
    assert bridge.snapshot() is None
    assert bridge.ingest("robot_state", time.time_ns())
    assert bridge.ingest("wrist_1", time.time_ns())
    assert bridge.snapshot() is None
    assert bridge.ingest("wrist_2", time.time_ns())
    assert bridge.snapshot() is not None


def test_a_snapshot_reports_each_streams_newest_sample_on_one_clock(bridge):
    now = time.time_ns()
    ages_ms = {"robot_state": 2, "wrist_1": 40, "wrist_2": 65}
    for name, age_ms in ages_ms.items():
        assert bridge.ingest(name, now - 5_000_000_000)  # an older sample first
        assert bridge.ingest(name, now - age_ms * 1_000_000)
    snapshot = bridge.snapshot()
    assert set(snapshot["streams"]) == set(STREAMS)
    for name, age_ms in ages_ms.items():
        stream = snapshot["streams"][name]
        assert stream["seq_num"] == 1
        assert stream["status"] == "fresh"
        # Arrival minus the sample's own stamp, both on the monotonic clock.
        latency_ms = (stream["ingress_ns"] - stream["external_ns"]) / 1e6
        assert age_ms <= latency_ms < age_ms + 50
    # Span of the newest samples' stamps: 65 ms - 2 ms.
    assert snapshot["span_ns"] == pytest.approx(63e6, abs=2e6)


def test_a_repeated_sample_is_marked_stale(bridge):
    for name in STREAMS:
        bridge.ingest(name, time.time_ns())
    assert bridge.snapshot()["streams"]["wrist_1"]["status"] == "fresh"
    bridge.ingest("robot_state", time.time_ns())
    second = bridge.snapshot()["streams"]
    assert second["robot_state"]["status"] == "fresh"
    assert second["wrist_1"]["status"] == "stale"


def test_the_trace_has_one_row_per_snapshot(bridge):
    offset = realtime_minus_monotonic_ns()
    stamps = []
    for step in range(5):
        stamp = time.time_ns()
        stamps.append(stamp)
        for name in STREAMS:
            assert bridge.ingest(name, stamp)
        assert bridge.snapshot()["request_id"] == step + 1
    assert bridge.trace_length() == 5
    trace = bridge.trace()
    assert trace["request_id"].tolist() == [1, 2, 3, 4, 5]
    assert trace["seq_num"].shape == (5, 3)
    assert trace["seq_num"][:, 0].tolist() == [0, 1, 2, 3, 4]
    assert np.all(trace["ingress_ns"] >= trace["external_ns"])
    assert np.allclose(trace["external_ns"][:, 1], np.array(stamps) - offset, atol=5e6)
    # Rows from a start index, as used per trial.
    assert bridge.trace(start=3)["request_id"].tolist() == [4, 5]
    assert len(bridge.trace(start=5)["request_id"]) == 0


def test_many_samples_cycle_through_the_ring_without_errors(bridge):
    for _ in range(200):
        for name in STREAMS:
            assert bridge.ingest(name, time.time_ns())
        assert bridge.snapshot() is not None
    gc.collect()
    assert bridge.ingest_errors == {name: 0 for name in STREAMS}


def test_a_trial_trace_is_saved_joined_with_the_collectors_ticks(bridge, tmp_path):
    ticks = []
    for step in range(3):
        for name in STREAMS:
            bridge.ingest(name, time.time_ns())
        snapshot = bridge.snapshot()
        ticks.append(
            {
                "request_id": snapshot["request_id"],
                "tick_ns": 1000 + step,
                "used_ns": {"robot_state": 10 + step, "wrist_1": 20 + step, "wrist_2": 30 + step},
            }
        )
    path = save_trace(
        tmp_path / "pilot_trace" / "attempt_00000.npz",
        sensor_names=STREAMS,
        trace=bridge.trace(),
        ticks=ticks[:2],  # the last snapshot has no collector row
        attrs={"latency_injection_wrist_1_ms": 50.0},
    )
    data = np.load(path)
    assert data["sensor_names"].tolist() == list(STREAMS)
    assert data["tick_ns"].tolist() == [1000, 1001, -1]
    assert data["used_ns"].tolist() == [[10, 20, 30], [11, 21, 31], [-1, -1, -1]]
    assert float(data["attr_latency_injection_wrist_1_ms"]) == 50.0


def test_a_missing_library_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("SPARR_PILOT_LIB", raising=False)
    with pytest.raises(PilotError, match="build_pilot.sh"):
        resolve_library_path("", tmp_path)
