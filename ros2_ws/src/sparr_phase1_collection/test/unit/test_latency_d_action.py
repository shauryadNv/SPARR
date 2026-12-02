# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Injected inference delay, stale-action discard and composing on the true pose."""

from __future__ import annotations

import random
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sparr_phase1_collection import collector_node  # noqa: E402
from sparr_phase1_collection.collector_node import (  # noqa: E402
    GUARD_COMMAND_PUBLISH,
    Phase1CollectorNode,
)
from sparr_phase1_collection.hdf5_schema import (  # noqa: E402
    is_extension_path,
    normalize_record_paths,
)
from sparr_phase1_collection.latency_injection import LatencyInjectionConfig  # noqa: E402
from sparr_phase1_collection.safety import GuardStatus  # noqa: E402
from sparr_phase1_collection.trial_state_machine import TrialState  # noqa: E402
from test_latency_injection_node import MS, NOW, make_node  # noqa: E402

COMPUTE_NS = 5 * MS  # what the stand-in policy "takes" per tick


class FakeTime:
    """A monotonic clock that only moves when something sleeps or computes."""

    def __init__(self):
        self.now = 1_000_000 * MS
        self.slept = []

    def monotonic_ns(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += int(round(seconds * 1.0e9))


def rollout_node(monkeypatch, config, mode="live", publish_fails=False):
    """A collector stripped to one accepted ``_tick_rollout`` step."""
    clock = FakeTime()
    monkeypatch.setattr(collector_node, "time", clock)
    node = object.__new__(Phase1CollectorNode)
    node.clock = clock
    node._latency = config
    node._mode = mode
    node._rollout_start_ns = clock.now
    bundle = types.SimpleNamespace(
        guard=types.SimpleNamespace(status=GuardStatus.ACCEPT, reason=""),
        camera_pair_valid=True,
        policy_input_valid=True,
        policy_input="input",
        record={"observation": True},
        guard_bitmask=0,
    )
    node._make_input_bundle = lambda tick_ns: bundle
    node.transitions = []
    node._state_machine = types.SimpleNamespace(
        state=TrialState.RUNNING,
        transition=lambda event, now, reason="": node.transitions.append(event),
    )
    node._count_repeated_frames = lambda bundle: None
    node.observations, node.actions, node.published = [], [], []
    node._append_observation = node.observations.append
    node._append_action = node.actions.append
    node._targets = object()
    node._evaluate_success = lambda bundle: types.SimpleNamespace(succeeded=False)
    node._success_hold_steps = 0
    node._post_success_remaining = None
    node._lateral_offset_m = lambda bundle: None
    node._config = types.SimpleNamespace(
        success=types.SimpleNamespace(hold_steps=3, post_success_steps=0),
        trial_control=types.SimpleNamespace(max_lateral_offset_m=None),
        recording=types.SimpleNamespace(trial_timeout_s=60.0),
    )

    def sample_once(policy_input):
        clock.now += COMPUTE_NS
        return types.SimpleNamespace(
            raw_std=None, recurrent_state_in=None, recurrent_state_out=None
        )

    node._policy = types.SimpleNamespace(sample_once=sample_once)
    node._policy_spec = types.SimpleNamespace(recurrent_num_layers=1, recurrent_hidden_dim=1)
    node._compose_action = lambda sample, bundle: types.SimpleNamespace(
        submitted_controller_tcp_target="target"
    )

    def publish(target):
        if publish_fails:
            raise RuntimeError("no publisher")
        node.published.append((target, clock.now))
        return 42

    node._publish_tcp_target = publish
    node._writer = types.SimpleNamespace(queue_depth=0)
    node._publish_policy_goal = lambda: None
    node._ensure_terminal_observation = lambda **kwargs: None
    node._trial_export_eligible = True
    monkeypatch.setattr(
        collector_node,
        "build_action_record",
        lambda **kwargs: {
            "action": {
                "command_published": kwargs["command_published"],
                "guard_bitmask": kwargs["guard_bitmask"],
            },
            "timing": {"inference_ns": kwargs["inference_ns"]},
            "labels": {"command_valid": kwargs["command_valid"]},
        },
    )
    return node


def test_without_the_features_the_step_is_published_and_has_no_latency_fields(monkeypatch):
    node = rollout_node(monkeypatch, LatencyInjectionConfig(wrist_1_ms=50.0))
    node._tick_rollout()
    assert node.clock.slept == []
    assert len(node.published) == 1 and len(node.actions) == 1
    assert node.actions[0]["action"]["command_published"] is True
    assert "extra" not in node.actions[0]["labels"]
    assert node._latency_delayed_tick_count == 0 and node._latency_discarded_action_count == 0


def test_the_inference_delay_is_slept_after_inference_and_before_the_publish(monkeypatch):
    node = rollout_node(monkeypatch, LatencyInjectionConfig(inference_delay_ms=30.0))
    start = node.clock.now
    node._tick_rollout()
    assert node.clock.slept == [0.03]
    # Published 5 ms of inference plus the 30 ms injected delay after the tick began.
    assert node.published == [("target", start + COMPUTE_NS + 30 * MS)]
    record = node.actions[0]
    # The measured inference time excludes the injected delay.
    assert record["timing"]["inference_ns"] == COMPUTE_NS
    assert record["labels"]["extra"]["latency_inference_delay_ns"] == 30 * MS
    assert record["labels"]["extra"]["latency_action_discarded"] is False
    assert record["action"]["command_published"] and record["labels"]["command_valid"]
    assert node._latency_delayed_tick_count == 1


def test_the_inference_delay_follows_the_seeded_probability(monkeypatch):
    config = LatencyInjectionConfig(
        inference_delay_ms=30.0, inference_delay_probability=0.3, seed=11
    )
    reference = random.Random(11)
    expected = [reference.random() < 0.3 for _ in range(50)]
    assert 0 < sum(expected) < 50

    def run():
        node = rollout_node(monkeypatch, config)
        for _ in range(50):
            node._tick_rollout()
        return node

    node = run()
    delayed = [
        int(record["labels"]["extra"]["latency_inference_delay_ns"]) > 0
        for record in node.actions
    ]
    assert delayed == expected
    assert node._latency_delayed_tick_count == sum(expected) == len(node.clock.slept)
    # Every tick is published and recorded, delayed or not.
    assert len(node.published) == len(node.actions) == len(node.observations) == 50
    # The same seed gives the same ticks again.
    again = run()
    assert [
        int(record["labels"]["extra"]["latency_inference_delay_ns"]) > 0
        for record in again.actions
    ] == expected


def test_probability_zero_never_delays_and_one_always_does(monkeypatch):
    never = rollout_node(
        monkeypatch,
        LatencyInjectionConfig(inference_delay_ms=30.0, inference_delay_probability=0.0),
    )
    always = rollout_node(monkeypatch, LatencyInjectionConfig(inference_delay_ms=30.0))
    for _ in range(20):
        never._tick_rollout()
    assert never._latency_delayed_tick_count == 0
    # `always` was built last, so the patched clock is its own.
    for _ in range(20):
        always._tick_rollout()
    assert always._latency_delayed_tick_count == 20


def test_a_stale_action_is_not_published_but_is_recorded_and_the_trial_goes_on(monkeypatch):
    config = LatencyInjectionConfig(inference_delay_ms=30.0, stale_action_discard_ms=20.0)
    node = rollout_node(monkeypatch, config)
    node._tick_rollout()
    assert node.published == []
    assert len(node.observations) == 1 and len(node.actions) == 1
    record = node.actions[0]
    assert record["action"]["command_published"] is False
    assert record["labels"]["command_valid"] is False
    # Not a publish failure: no guard bit, no rejection, still export-eligible.
    assert record["action"]["guard_bitmask"] == 0
    assert record["labels"]["extra"]["latency_action_discarded"] is True
    assert node.transitions == []
    assert node._trial_export_eligible is True
    assert node._latency_discarded_action_count == 1
    # The next tick is taken as usual.
    node._tick_rollout()
    assert len(node.observations) == 2 and len(node.actions) == 2
    assert node._latency_discarded_action_count == 2


def test_an_action_inside_the_limit_is_published(monkeypatch):
    # 5 ms of inference + 30 ms delay = 35 ms, inside a 40 ms limit.
    config = LatencyInjectionConfig(inference_delay_ms=30.0, stale_action_discard_ms=40.0)
    node = rollout_node(monkeypatch, config)
    node._tick_rollout()
    assert len(node.published) == 1
    assert node.actions[0]["labels"]["extra"]["latency_action_discarded"] is False
    assert node._latency_discarded_action_count == 0


def test_discard_works_without_an_injected_delay_on_slow_inference_alone(monkeypatch):
    node = rollout_node(monkeypatch, LatencyInjectionConfig(stale_action_discard_ms=4.0))
    node._tick_rollout()  # inference alone takes 5 ms
    assert node.published == [] and node.clock.slept == []
    assert node.actions[0]["labels"]["extra"]["latency_action_discarded"] is True
    assert int(node.actions[0]["labels"]["extra"]["latency_inference_delay_ns"]) == 0


def test_only_some_ticks_are_discarded_when_only_some_are_delayed(monkeypatch):
    config = LatencyInjectionConfig(
        inference_delay_ms=30.0,
        inference_delay_probability=0.5,
        stale_action_discard_ms=20.0,
        seed=5,
    )
    reference = random.Random(5)
    expected = [reference.random() < 0.5 for _ in range(40)]
    node = rollout_node(monkeypatch, config)
    for _ in range(40):
        node._tick_rollout()
    discarded = [r["labels"]["extra"]["latency_action_discarded"] for r in node.actions]
    assert discarded == expected
    assert len(node.published) == 40 - sum(expected)
    assert len(node.observations) == len(node.actions) == 40


def test_a_real_publish_failure_still_rejects_the_trial(monkeypatch):
    config = LatencyInjectionConfig(inference_delay_ms=1.0, stale_action_discard_ms=500.0)
    node = rollout_node(monkeypatch, config, publish_fails=True)
    node._tick_rollout()
    assert node.actions[0]["action"]["guard_bitmask"] == GUARD_COMMAND_PUBLISH
    assert node.actions[0]["labels"]["extra"]["latency_action_discarded"] is False
    assert node._trial_export_eligible is False
    assert node._terminal_reason == "command_publish_failed"
    assert len(node.transitions) == 1


def test_shadow_mode_sleeps_but_discards_nothing(monkeypatch):
    config = LatencyInjectionConfig(inference_delay_ms=30.0, stale_action_discard_ms=20.0)
    node = rollout_node(monkeypatch, config, mode="shadow")
    node._tick_rollout()
    assert node.clock.slept == [0.03] and node.published == []
    assert node.actions[0]["labels"]["extra"]["latency_action_discarded"] is False
    assert node._latency_discarded_action_count == 0 and node.transitions == []


def test_the_per_step_fields_are_valid_extension_paths():
    paths = normalize_record_paths(
        {"labels": {"extra": {"latency_action_discarded": True, "latency_inference_delay_ns": 0}}},
        record_kind="action",
    )
    assert set(paths) == {
        "labels/extra/latency_action_discarded",
        "labels/extra/latency_inference_delay_ns",
    }
    assert all(is_extension_path(path, record_kind="action") for path in paths)


def test_trial_attrs_carry_the_settings_and_counts_and_reset_per_trial(monkeypatch):
    node = make_node(monkeypatch, LatencyInjectionConfig())
    node._hold_tick_count = node._hold_guard_bits = 0
    node._repeated_frame_counts = {}
    assert not any(key.startswith("latency") for key in node._sync_trial_attrs())
    node._latency = LatencyInjectionConfig(inference_delay_ms=30.0, stale_action_discard_ms=20.0)
    node._latency_discarded_action_count = 4
    node._latency_delayed_tick_count = 9
    attrs = node._sync_trial_attrs()
    assert attrs["latency_discarded_action_count"] == 4
    assert attrs["latency_delayed_tick_count"] == 9
    assert attrs["latency_setting_stale_action_discard_ms"] == 20.0
    assert attrs["latency_setting_mode"] == "observation"
    assert attrs["latency_injection_wrist_1_ms"] == 0.0
    node._reset_trial_sync_counters()
    attrs = node._sync_trial_attrs()
    assert attrs["latency_discarded_action_count"] == 0
    assert attrs["latency_delayed_tick_count"] == 0
    # Stream delays alone also report the (zero) counts.
    node._latency = LatencyInjectionConfig(wrist_1_ms=50.0)
    assert node._sync_trial_attrs()["latency_discarded_action_count"] == 0


# ---- composing the command on the true pose --------------------------------


def composed_pose(monkeypatch, config, bundle=None):
    node = make_node(monkeypatch, config)
    if bundle is None:
        bundle = node._make_input_bundle(1)
    node._flange_to_tcp = node._action_config = None
    node._deterministic_inference = True
    captured = {}
    monkeypatch.setattr(
        collector_node, "build_action_trace", lambda **kwargs: captured.update(kwargs)
    )
    node._compose_action(types.SimpleNamespace(raw_mean=0, raw_sample=0), bundle)
    return captured["observed_flange_pose"], bundle


def test_by_default_the_action_is_composed_on_the_observed_delayed_pose(monkeypatch):
    pose, bundle = composed_pose(monkeypatch, LatencyInjectionConfig(robot_state_ms=40.0))
    assert pose == ("pose", NOW - 40 * MS)
    assert bundle.snapshot.anchor_pose == pose


@pytest.mark.parametrize("mode", ["observation", "transport"])
def test_compose_on_true_pose_uses_the_newest_pose_but_the_policy_still_sees_the_old_one(
    monkeypatch, mode
):
    config = LatencyInjectionConfig(robot_state_ms=40.0, mode=mode, compose_on_true_pose=True)
    pose, bundle = composed_pose(monkeypatch, config)
    assert pose == ("pose", NOW)
    assert bundle.snapshot.anchor_pose == ("pose", NOW - 40 * MS)
    assert (bundle.policy_input == NOW - 40 * MS).all()


def test_compose_on_true_pose_falls_back_to_the_observed_pose_of_a_plain_bundle(monkeypatch):
    plain = types.SimpleNamespace(snapshot=types.SimpleNamespace(anchor_pose="observed"))
    pose, _ = composed_pose(
        monkeypatch, LatencyInjectionConfig(compose_on_true_pose=True), bundle=plain
    )
    assert pose == "observed"
    with_true = types.SimpleNamespace(
        snapshot=types.SimpleNamespace(anchor_pose="observed"),
        current_snapshot=types.SimpleNamespace(anchor_pose="true"),
    )
    pose, _ = composed_pose(
        monkeypatch, LatencyInjectionConfig(compose_on_true_pose=True), bundle=with_true
    )
    assert pose == "true"
    pose, _ = composed_pose(monkeypatch, LatencyInjectionConfig(), bundle=with_true)
    assert pose == "observed"
