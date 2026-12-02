# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Transport-mode latency injection: samples arrive late but keep their stamps."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sparr_phase1_collection.latency_injection import LatencyInjectionConfig  # noqa: E402
from test_latency_injection_node import MS, NOW, camera_stamps, make_node  # noqa: E402

# make_node: robot states every 1 ms and camera frames every 33 ms, up to NOW.


def transport(sync="latest", **delays):
    return LatencyInjectionConfig(mode="transport", sync=sync, **delays)


def test_latest_gives_the_newest_frame_that_has_arrived_not_the_closest(monkeypatch):
    delays = {"wrist_1_ms": 40.0, "wrist_2_ms": 40.0}
    # Observation mode re-matches to NOW - 40 ms; the closest frame, 33 ms old,
    # would not have arrived yet under a 40 ms transport delay.
    observed = make_node(monkeypatch, LatencyInjectionConfig(**delays))._make_input_bundle(1)
    assert camera_stamps(observed) == {"wrist_1": NOW - 33 * MS, "wrist_2": NOW - 33 * MS}
    bundle = make_node(monkeypatch, transport(**delays))._make_input_bundle(1)
    assert camera_stamps(bundle) == {"wrist_1": NOW - 66 * MS, "wrist_2": NOW - 66 * MS}
    assert bundle.snapshot.ros_timestamp_ns == NOW


def test_latest_delays_each_stream_by_its_own_amount(monkeypatch):
    config = transport(robot_state_ms=20.5, wrist_1_ms=33.0, wrist_2_ms=100.0)
    bundle = make_node(monkeypatch, config)._make_input_bundle(1)
    # The newest state stamped at or before NOW - 20.5 ms.
    assert bundle.snapshot.ros_timestamp_ns == NOW - 21 * MS
    assert bundle.receive_monotonic_ns == NOW - 21 * MS + 1
    assert camera_stamps(bundle) == {"wrist_1": NOW - 33 * MS, "wrist_2": NOW - 132 * MS}
    assert np.all(bundle.policy_input == NOW - 21 * MS)


def test_latest_with_an_undelayed_robot_needs_no_state_history(monkeypatch):
    node = make_node(monkeypatch, transport(wrist_1_ms=66.0))
    node._state_history = None
    bundle = node._make_input_bundle(1)
    assert bundle.snapshot.ros_timestamp_ns == NOW
    assert camera_stamps(bundle) == {"wrist_1": NOW - 66 * MS, "wrist_2": NOW}


def test_aligned_brings_every_stream_to_the_slowest_one(monkeypatch):
    bundle = make_node(monkeypatch, transport("aligned", wrist_1_ms=100.0))._make_input_bundle(1)
    # wrist_1's newest arrived frame is 132 ms old; that is the pivot.
    assert camera_stamps(bundle) == {"wrist_1": NOW - 132 * MS, "wrist_2": NOW - 132 * MS}
    assert bundle.snapshot.ros_timestamp_ns == NOW - 132 * MS
    assert bundle.cameras.camera_skew_ns == 0
    assert dict(bundle.cameras.per_camera_delta_ns) == {"wrist_1": 0, "wrist_2": 0}
    # The same delays without alignment leave the streams 132 ms apart.
    latest = make_node(monkeypatch, transport(wrist_1_ms=100.0))._make_input_bundle(1)
    assert camera_stamps(latest) == {"wrist_1": NOW - 132 * MS, "wrist_2": NOW}
    assert latest.snapshot.ros_timestamp_ns == NOW


def test_aligned_takes_the_frame_nearest_a_delayed_robot_state(monkeypatch):
    bundle = make_node(monkeypatch, transport("aligned", robot_state_ms=20.0))._make_input_bundle(1)
    # Pivot NOW - 20 ms: the frame 33 ms old is nearer to it than the newest.
    assert bundle.snapshot.ros_timestamp_ns == NOW - 20 * MS
    assert camera_stamps(bundle) == {"wrist_1": NOW - 33 * MS, "wrist_2": NOW - 33 * MS}


@pytest.mark.parametrize("sync", ["latest", "aligned"])
def test_a_single_camera_setup_works_in_transport_mode(monkeypatch, sync):
    node = make_node(monkeypatch, transport(sync, wrist_1_ms=40.0), cameras=("wrist_1",))
    bundle = node._make_input_bundle(1)
    assert camera_stamps(bundle) == {"wrist_1": NOW - 66 * MS}
    assert bundle.snapshot.ros_timestamp_ns == (NOW if sync == "latest" else NOW - 66 * MS)


@pytest.mark.parametrize("sync", ["latest", "aligned"])
@pytest.mark.parametrize(
    "delays",
    [
        {"robot_state_ms": 7.3},
        {"wrist_1_ms": 1.0},
        {"wrist_2_ms": 49.9},
        {"robot_state_ms": 50.0, "wrist_2_ms": 10.0},
        {"robot_state_ms": 12.0, "wrist_1_ms": 35.0, "wrist_2_ms": 250.0},
        {"robot_state_ms": 300.0, "wrist_1_ms": 16.0, "wrist_2_ms": 17.0},
    ],
)
def test_no_stream_gets_a_sample_newer_than_its_availability_limit(monkeypatch, sync, delays):
    config = transport(sync, **delays)
    bundle = make_node(monkeypatch, config)._make_input_bundle(1)
    assert bundle.snapshot.ros_timestamp_ns <= NOW - config.robot_state_ns
    for name, stamp in camera_stamps(bundle).items():
        assert stamp <= NOW - config.camera_ns(name)
    if sync == "aligned":
        # Every stream is within one sample period of the oldest stream.
        stamps = [bundle.snapshot.ros_timestamp_ns, *camera_stamps(bundle).values()]
        assert max(stamps) - min(stamps) <= 33 * MS


@pytest.mark.parametrize("sync", ["latest", "aligned"])
def test_guards_and_recorded_extras_use_the_newest_data_in_transport_mode(monkeypatch, sync):
    config = transport(sync, robot_state_ms=500.0, wrist_1_ms=500.0, wrist_2_ms=500.0)
    node = make_node(monkeypatch, config)
    bundle = node._make_input_bundle(1)
    assert node.guarded == [NOW]
    assert bundle.guard.accepted and bundle.camera_pair_valid and bundle.guard_bitmask == 0
    assert bundle.record["camera_validity"] == {"wrist_1": True, "wrist_2": True}
    assert bundle.current_snapshot.ros_timestamp_ns == NOW
    assert bundle.snapshot.ros_timestamp_ns <= NOW - 500 * MS
    assert int(bundle.record["extra"]["latency_reference_ros_stamp_ns"]) == NOW
    assert bundle.record["extra"]["latency_true_flange_pose_world_xyzw"].shape == (7,)


def test_observation_mode_ignores_sync_and_is_unchanged(monkeypatch):
    delays = {"robot_state_ms": 20.0, "wrist_1_ms": 40.0, "wrist_2_ms": 132.0}
    for config in (
        LatencyInjectionConfig(**delays),
        LatencyInjectionConfig(mode="observation", sync="aligned", **delays),
    ):
        bundle = make_node(monkeypatch, config)._make_input_bundle(1)
        assert bundle.snapshot.ros_timestamp_ns == NOW - 20 * MS
        # Closest to NOW - 40 ms is the frame 33 ms old (newer than the target).
        assert camera_stamps(bundle) == {"wrist_1": NOW - 33 * MS, "wrist_2": NOW - 132 * MS}


def test_transport_mode_without_delays_injects_nothing(monkeypatch):
    node = make_node(monkeypatch, transport("aligned"))
    bundle = node._make_input_bundle(1)
    assert bundle.snapshot.ros_timestamp_ns == NOW
    assert camera_stamps(bundle) == {"wrist_1": NOW, "wrist_2": NOW}
    assert "extra" not in bundle.record


def test_inference_delay_alone_leaves_the_observation_untouched(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig(inference_delay_ms=30.0))
    node._state_history = None
    bundle = node._make_input_bundle(1)
    assert bundle.snapshot.ros_timestamp_ns == NOW
    assert camera_stamps(bundle) == {"wrist_1": NOW, "wrist_2": NOW}
    assert "extra" not in bundle.record
