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
    describe,
    nearest_at_or_before,
    newest_at_or_before,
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


# ---- settings beyond the per-stream delays (transport mode, inference delay,
# ---- stale-action discard, composing on the true pose)


def test_new_settings_default_to_off_and_do_not_change_the_stream_attrs():
    config = LatencyInjectionConfig()
    assert (config.mode, config.sync) == ("observation", "latest")
    assert config.inference_delay_ms == 0.0 and config.inference_delay_probability == 1.0
    assert config.stale_action_discard_ms == 0.0 and config.seed == 0
    assert config.compose_on_true_pose is False
    assert not config.enabled and not config.streams_enabled and not config.action_enabled
    assert not config.needs_state_history
    assert set(config.as_attrs()) == {
        "latency_injection_robot_state_ms",
        "latency_injection_wrist_1_ms",
        "latency_injection_wrist_2_ms",
    }


def test_inference_delay_or_discard_alone_enable_injection_without_a_state_history():
    for config in (
        LatencyInjectionConfig(inference_delay_ms=30.0),
        LatencyInjectionConfig(stale_action_discard_ms=80.0),
    ):
        assert config.enabled and config.action_enabled
        assert not config.streams_enabled and not config.needs_state_history
    # Composing on the true pose changes nothing by itself.
    assert not LatencyInjectionConfig(compose_on_true_pose=True).enabled


def test_a_state_history_is_needed_only_when_an_older_robot_state_can_be_observed():
    assert LatencyInjectionConfig(robot_state_ms=10.0).needs_state_history
    assert not LatencyInjectionConfig(wrist_1_ms=50.0).needs_state_history
    assert not LatencyInjectionConfig(wrist_1_ms=50.0, mode="transport").needs_state_history
    assert LatencyInjectionConfig(
        wrist_1_ms=50.0, mode="transport", sync="aligned"
    ).needs_state_history
    # Transport mode without any delay injects nothing.
    idle = LatencyInjectionConfig(mode="transport", sync="aligned")
    assert not idle.enabled and not idle.transport and not idle.needs_state_history


def test_setting_attrs_are_flat_scalars_and_strings():
    config = LatencyInjectionConfig(
        wrist_1_ms=50.0,
        mode="transport",
        sync="aligned",
        inference_delay_ms=30.0,
        inference_delay_probability=0.25,
        stale_action_discard_ms=80.0,
        compose_on_true_pose=True,
        seed=7,
    )
    assert config.setting_attrs() == {
        "latency_setting_mode": "transport",
        "latency_setting_sync": "aligned",
        "latency_setting_inference_delay_ms": 30.0,
        "latency_setting_inference_delay_probability": 0.25,
        "latency_setting_stale_action_discard_ms": 80.0,
        "latency_setting_compose_on_true_pose": True,
        "latency_setting_seed": 7,
    }
    assert config.inference_delay_ns == 30 * MS
    assert config.stale_action_discard_ns == 80 * MS


def test_overrides_set_the_new_settings():
    base = LatencyInjectionConfig()
    config = apply_override(
        base,
        "cameras=66, mode=transport, sync=aligned, inference_delay=30, "
        "inference_delay_p=0.5, sad=80, compose_true_pose=1, seed=3",
    )
    assert config == LatencyInjectionConfig(
        0.0, 66.0, 66.0, "transport", "aligned", 30.0, 0.5, 80.0, True, 3
    )
    assert apply_override(config, "compose_true_pose=false").compose_on_true_pose is False
    assert apply_override(base, "compose_true_pose=True").compose_on_true_pose is True
    assert apply_override(config, "mode=observation").mode == "observation"
    # The other settings are kept.
    assert apply_override(config, "sad=0").inference_delay_ms == 30.0


@pytest.mark.parametrize(
    "text",
    [
        "mode=fast",
        "sync=pivot",
        "inference_delay=slow",
        "inference_delay=-1",
        "inference_delay=5000",
        "inference_delay_p=1.5",
        "inference_delay_p=-0.1",
        "sad=-5",
        "sad=x",
        "compose_true_pose=maybe",
        "seed=1.5",
        "seed=-1",
        "mode",
    ],
)
def test_bad_setting_overrides_are_rejected(text):
    with pytest.raises(LatencyInjectionError):
        apply_override(LatencyInjectionConfig(), text)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "other"},
        {"sync": 3},
        {"inference_delay_ms": "30"},
        {"inference_delay_probability": 2.0},
        {"inference_delay_probability": True},
        {"stale_action_discard_ms": -1.0},
        {"compose_on_true_pose": 1},
        {"seed": 1.5},
        {"seed": True},
    ],
)
def test_invalid_new_settings_are_reported(kwargs):
    assert LatencyInjectionConfig(**kwargs).errors()


def test_describe_names_what_is_on():
    assert describe(LatencyInjectionConfig()) == "latency injection: off"
    text = describe(
        LatencyInjectionConfig(
            wrist_1_ms=50.0, mode="transport", sync="aligned",
            inference_delay_ms=30.0, stale_action_discard_ms=80.0,
            compose_on_true_pose=True,
        )
    )
    for part in ("transport mode, sync=aligned", "inference delay 30 ms", "80 ms", "newest robot pose"):
        assert part in text
    assert "observation mode" in describe(LatencyInjectionConfig(wrist_1_ms=50.0))


def test_newest_and_nearest_never_pass_the_limit():
    stamps = [0, 10, 20, 30]
    assert newest_at_or_before(stamps, 25) == 2
    assert newest_at_or_before(stamps, 30) == 3
    assert newest_at_or_before(stamps, 99) == 3
    assert nearest_at_or_before(stamps, 16, 30) == 2
    assert nearest_at_or_before(stamps, 14, 30) == 1
    # A tie goes to the older stamp.
    assert nearest_at_or_before(stamps, 15, 30) == 1
    # 30 is nearest to 29, but it is past the limit.
    assert nearest_at_or_before(stamps, 29, 20) == 2
    # Start-up: nothing is old enough yet, so the oldest is used.
    assert newest_at_or_before(stamps, -5) == 0
    assert nearest_at_or_before(stamps, -5, -5) == 0
    assert newest_at_or_before([], 5) is None and nearest_at_or_before([], 5, 5) is None


def test_history_finds_the_state_nearest_a_pivot_within_the_limit():
    history = filled_history()
    newest = 499 * MS
    pivot = newest - 20 * MS + (6 * MS) // 10
    assert history.nearest_at_or_before(pivot, newest).value == "state480"
    assert history.nearest_at_or_before(pivot, newest - 30 * MS).value == "state469"
    assert StateHistory(MS).nearest_at_or_before(0, 0) is None
