# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

import pytest

from sparr_phase1_collection.latency_injection import (
    LatencyInjectionConfig,
    LatencyInjectionError,
    StateHistory,
    apply_override,
)

MS = 1_000_000


def test_the_default_is_off():
    config = LatencyInjectionConfig()
    assert not config.enabled
    assert config.errors() == []
    assert config.max_ns == 0


def test_delays_are_reported_per_stream_in_nanoseconds():
    config = LatencyInjectionConfig(robot_state_ms=20.0, wrist_1_ms=50.0)
    assert config.enabled
    assert config.robot_state_ns == 20 * MS
    assert config.camera_ns("wrist_1") == 50 * MS
    assert config.camera_ns("wrist_2") == 0
    assert config.camera_ns("some_other_camera") == 0
    assert config.max_ns == 50 * MS
    assert config.as_attrs() == {
        "latency_injection_robot_state_ms": 20.0,
        "latency_injection_wrist_1_ms": 50.0,
        "latency_injection_wrist_2_ms": 0.0,
    }


@pytest.mark.parametrize("value", [-1.0, 1000.5, float("nan"), float("inf"), "50", True])
def test_out_of_range_or_non_numeric_delays_are_reported(value):
    assert LatencyInjectionConfig(wrist_2_ms=value).errors()


def test_overrides_set_single_streams_and_groups():
    base = LatencyInjectionConfig(robot_state_ms=5.0)
    assert apply_override(base, "") == base
    assert apply_override(base, "wrist_1=50") == LatencyInjectionConfig(5.0, 50.0, 0.0)
    assert apply_override(base, "cameras=40, robot=0") == LatencyInjectionConfig(0.0, 40.0, 40.0)
    assert apply_override(base, "all=100") == LatencyInjectionConfig(100.0, 100.0, 100.0)
    # Later pairs win, so a group can be refined.
    assert apply_override(base, "all=100,wrist_2=30") == LatencyInjectionConfig(100.0, 100.0, 30.0)


@pytest.mark.parametrize("text", ["wrist_3=10", "wrist_1", "wrist_1=fast", "all=5000"])
def test_bad_overrides_are_rejected(text):
    with pytest.raises(LatencyInjectionError):
        apply_override(LatencyInjectionConfig(), text)


def filled_history(period_ms=1, count=500, horizon_ms=200):
    history = StateHistory(horizon_ms * MS)
    for index in range(count):
        history.append(index * period_ms * MS, 10_000 + index, f"state{index}")
    return history


def test_history_returns_the_newest_state_at_or_before_the_target():
    history = filled_history()
    newest = 499 * MS
    assert history.at_or_before(newest).value == "state499"
    assert history.at_or_before(newest - 20 * MS).value == "state479"
    # Between two stamps: the older one, never one from the future.
    assert history.at_or_before(newest - 20 * MS + MS // 2).value == "state479"
    assert history.at_or_before(newest - 20 * MS).receive_monotonic_ns == 10_479


def test_history_keeps_the_horizon_and_no_more():
    history = filled_history(horizon_ms=200)
    assert history.at_or_before(499 * MS - 200 * MS).value == "state299"
    assert len(history) <= 202


def test_history_falls_back_to_the_oldest_state_while_it_is_still_short():
    history = StateHistory(200 * MS)
    assert history.at_or_before(0) is None
    history.append(1000 * MS, 1, "first")
    history.append(1001 * MS, 2, "second")
    assert history.at_or_before(1001 * MS - 50 * MS).value == "first"


def test_a_backwards_stamp_restarts_the_history():
    history = filled_history()
    history.append(5 * MS, 1, "restarted")
    assert len(history) == 1
    assert history.at_or_before(10 * MS).value == "restarted"
