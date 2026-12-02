# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Latency injection in the collector: what the policy observes, and what it must not touch."""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sparr_phase1_collection import collector_node  # noqa: E402
from sparr_phase1_collection.camera_buffer import CameraBuffer  # noqa: E402
from sparr_phase1_collection.collector_node import Phase1CollectorNode  # noqa: E402
from sparr_phase1_collection.latency_injection import (  # noqa: E402
    LatencyInjectionConfig,
    StateHistory,
)
from sparr_phase1_collection.safety import GuardDecision, GuardStatus  # noqa: E402

MS = 1_000_000
NOW = 10_000 * MS  # stamp of the newest robot state
CAMERAS = ("wrist_1", "wrist_2")


def robot_state(stamp_ns):
    """A stand-in snapshot whose pose encodes its own stamp."""
    return types.SimpleNamespace(
        ros_timestamp_ns=stamp_ns, anchor_pose=("pose", stamp_ns), flange_pose=None
    )


def make_node(monkeypatch, config, cameras=CAMERAS):
    """A collector stripped to what ``_make_input_bundle`` touches.

    Robot states arrive every 1 ms and camera frames every 33 ms, up to NOW.
    """
    node = object.__new__(Phase1CollectorNode)
    node._lock = threading.RLock()
    node._latency = config
    node._state_history = (
        StateHistory(config.max_ns + 500 * MS) if config.enabled else None
    )
    for stamp in range(NOW - 600 * MS, NOW + 1, MS):
        node._latest_snapshot = robot_state(stamp)
        node._latest_receive_monotonic_ns = stamp + 1
        if node._state_history is not None:
            node._state_history.append(stamp, stamp + 1, node._latest_snapshot)
    node._camera_buffer = CameraBuffer(cameras, (4, 4))
    for name in cameras:
        for stamp in range(NOW - 30 * 33 * MS, NOW + 1, 33 * MS):
            node._camera_buffer.add_frame(name, stamp, np.zeros((4, 4, 3), np.uint8))
    node._enabled_cameras = tuple(
        types.SimpleNamespace(name=name, max_age_ms=120.0) for name in cameras
    )
    node._config = types.SimpleNamespace(
        synchronization=types.SimpleNamespace(max_camera_pair_skew_ms=35.0)
    )
    node._targets = types.SimpleNamespace(socket_root_policy="socket")
    node._observation_config = None
    node.guarded = []
    node._state_guard = types.SimpleNamespace(
        evaluate=lambda snapshot, now: (
            node.guarded.append(snapshot.ros_timestamp_ns),
            GuardDecision(GuardStatus.ACCEPT),
        )[1]
    )
    node.get_clock = lambda: types.SimpleNamespace(
        now=lambda: types.SimpleNamespace(nanoseconds=NOW)
    )
    monkeypatch.setattr(
        collector_node,
        "encode_phase1_observation",
        lambda pose, socket, config: np.full(18, pose[1], dtype=np.float64),
    )
    monkeypatch.setattr(
        collector_node,
        "build_observation_record",
        lambda **kwargs: {
            "robot_stamp": kwargs["snapshot"].ros_timestamp_ns,
            "receive": kwargs["receive_monotonic_ns"],
            "camera_stamps": {f.camera_id: f.timestamp_ns for f in kwargs["cameras"].frames},
            "camera_validity": dict(kwargs["camera_validity"]),
            "policy_input_valid": kwargs["policy_input_valid"],
        },
    )
    return node


def camera_stamps(bundle):
    return {frame.camera_id: frame.timestamp_ns for frame in bundle.cameras.frames}


def test_without_injection_the_newest_samples_are_used(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig())
    bundle = node._make_input_bundle(123)
    assert bundle.snapshot.ros_timestamp_ns == NOW
    assert bundle.current_snapshot is bundle.snapshot
    assert camera_stamps(bundle) == {"wrist_1": NOW, "wrist_2": NOW}
    assert bundle.record["receive"] == NOW + 1
    assert "extra" not in bundle.record


def test_one_camera_alone_is_delayed_which_skews_the_two_cameras(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig(wrist_1_ms=66.0))
    bundle = node._make_input_bundle(123)
    assert bundle.snapshot.ros_timestamp_ns == NOW
    assert camera_stamps(bundle) == {"wrist_1": NOW - 66 * MS, "wrist_2": NOW}
    assert bundle.cameras.camera_skew_ns == 66 * MS
    # 66 ms is past the 35 ms pair limit, but the guards judge the undelayed
    # frames, so the tick is not held.
    assert bundle.camera_pair_valid and bundle.policy_input_valid
    assert bundle.guard_bitmask == 0


def test_both_cameras_are_delayed_against_the_robot(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig(wrist_1_ms=99.0, wrist_2_ms=99.0))
    bundle = node._make_input_bundle(123)
    assert bundle.snapshot.ros_timestamp_ns == NOW
    assert camera_stamps(bundle) == {"wrist_1": NOW - 99 * MS, "wrist_2": NOW - 99 * MS}
    assert bundle.cameras.camera_skew_ns == 0
    assert dict(bundle.cameras.per_camera_delta_ns) == {"wrist_1": 99 * MS, "wrist_2": 99 * MS}


def test_the_robot_state_is_delayed_and_the_policy_sees_the_old_pose(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig(robot_state_ms=40.0))
    bundle = node._make_input_bundle(123)
    assert bundle.snapshot.ros_timestamp_ns == NOW - 40 * MS
    assert bundle.receive_monotonic_ns == NOW - 40 * MS + 1
    assert bundle.record["robot_stamp"] == NOW - 40 * MS
    # The base policy's input, and so the action composed from it, use the old pose.
    assert np.all(bundle.policy_input == NOW - 40 * MS)
    assert bundle.snapshot.anchor_pose == ("pose", NOW - 40 * MS)
    # Cameras are not dragged along with the robot.
    assert camera_stamps(bundle) == {"wrist_1": NOW, "wrist_2": NOW}


def test_all_three_streams_take_their_own_delay(monkeypatch):
    config = LatencyInjectionConfig(robot_state_ms=20.0, wrist_1_ms=33.0, wrist_2_ms=132.0)
    bundle = make_node(monkeypatch, config)._make_input_bundle(123)
    assert bundle.snapshot.ros_timestamp_ns == NOW - 20 * MS
    assert camera_stamps(bundle) == {"wrist_1": NOW - 33 * MS, "wrist_2": NOW - 132 * MS}


def test_guards_and_the_success_check_use_the_undelayed_state(monkeypatch):
    config = LatencyInjectionConfig(robot_state_ms=500.0, wrist_1_ms=500.0, wrist_2_ms=500.0)
    node = make_node(monkeypatch, config)
    bundle = node._make_input_bundle(123)
    # 500 ms is far past the 20 ms state and 120 ms camera limits.
    assert node.guarded == [NOW]
    assert bundle.guard.accepted and bundle.camera_pair_valid
    assert bundle.record["camera_validity"] == {"wrist_1": True, "wrist_2": True}
    assert bundle.snapshot.ros_timestamp_ns == NOW - 500 * MS
    assert bundle.current_snapshot.ros_timestamp_ns == NOW

    judged = []
    node._targets = types.SimpleNamespace(
        evaluate_success=lambda state, **_: judged.append(state.ros_timestamp_ns)
    )
    node._config = types.SimpleNamespace(
        success=types.SimpleNamespace(
            distance_threshold_m=0.01, metric="m", axis_tolerances_m=None
        )
    )
    node._evaluate_success(bundle)
    assert judged == [NOW]


def test_the_undelayed_state_is_recorded_for_offline_checks(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig(robot_state_ms=40.0))
    extra = node._make_input_bundle(123).record["extra"]
    assert int(extra["latency_reference_ros_stamp_ns"]) == NOW
    assert extra["latency_true_flange_pose_world_xyzw"].shape == (7,)


def test_a_single_camera_setup_is_delayed_too(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig(wrist_1_ms=33.0), cameras=("wrist_1",))
    bundle = node._make_input_bundle(123)
    assert camera_stamps(bundle) == {"wrist_1": NOW - 33 * MS}


def test_trial_attrs_name_the_injected_delays_only_when_on(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig())
    node._hold_tick_count = node._hold_guard_bits = 0
    node._repeated_frame_counts = {}
    assert not any(key.startswith("latency") for key in node._sync_trial_attrs())
    node._latency = LatencyInjectionConfig(wrist_2_ms=25.0)
    assert node._sync_trial_attrs()["latency_injection_wrist_2_ms"] == 25.0
