"""Showcase: a fixed list of conditions instead of the randomizer, and the action trace."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from sparr_phase1_collection.trial_state_machine import SampledPoseOffset
from sparr_phase2_residual.collector_node import ACTION_TRACE_TOPIC, Phase2CollectorNode
from sparr_phase2_residual.curriculum import Curriculum


def _condition(i: int) -> dict:
    return {
        "id": f"c{i}",
        "start_offset_xyz_rpy": [0.001 * i, -0.001 * i, 0.0, 0.0, 0.0, 0.0],
        "socket_policy_offset_xyz_rpy": [0.0001 * i, 0.0, 0.0, 0.0, 0.0, 0.0],
    }


class _Randomizer:
    def __init__(self) -> None:
        self.drawn: list = []

    def sample(self, index, nominal, socket):
        self.drawn.append(("phase1", index))
        return "phase1-targets"

    def targets_from_offsets(self, index, nominal, socket, *, start_offset, socket_offset):
        self.drawn.append(("fixed", index, start_offset, socket_offset))
        return "fixed-targets"


class _Logger:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, text: str) -> None:
        self.lines.append(text)

    warning = info


class _Param:
    def __init__(self, value) -> None:
        self.value = value


@pytest.fixture
def node():
    instance = object.__new__(Phase2CollectorNode)
    instance._fixed_conditions = [_condition(i) for i in range(3)]
    instance._failure_curriculum = None
    instance._randomizer = _Randomizer()
    instance._attempt_index = 0
    instance._nominal_reset_flange = None
    instance._exact_socket_root = None
    instance._curriculum = Curriculum(enabled=False)
    instance._targets = None
    logger = _Logger()
    instance.get_logger = lambda: logger  # type: ignore[method-assign]
    return instance


class TestFixedConditions:
    def test_attempts_cycle_through_the_list(self, node):
        for attempt in range(7):
            node._attempt_index = attempt
            assert node._sample_targets() == "fixed-targets"
        drawn = node._randomizer.drawn
        assert [d[1] for d in drawn] == list(range(7))
        for attempt, (_, _, start, socket) in enumerate(drawn):
            expected = _condition(attempt % 3)
            assert isinstance(start, SampledPoseOffset)
            assert start == SampledPoseOffset(*expected["start_offset_xyz_rpy"])
            assert socket == SampledPoseOffset(*expected["socket_policy_offset_xyz_rpy"])

    def test_without_a_list_the_randomizer_draws(self, node):
        node._fixed_conditions = None
        node._attempt_index = 4
        assert node._sample_targets() == "phase1-targets"
        assert node._randomizer.drawn == [("phase1", 4)]

    def test_each_trial_records_its_condition(self, node):
        node._attempt_index = 7
        attrs = node._extra_trial_attrs()
        assert attrs["fixed_condition_index"] == 1
        assert attrs["fixed_condition_id"] == "c1"
        assert attrs["fixed_condition_pass"] == 2
        assert attrs["fixed_condition_count"] == 3

    def test_loading_validates_the_file(self, node, tmp_path):
        good = tmp_path / "good.json"
        good.write_text(json.dumps({"conditions": [_condition(0), _condition(1)]}))
        node._repository_root = str(tmp_path)
        node.get_parameter = lambda name: _Param("good.json")  # relative to the repo root
        assert [c["id"] for c in node._load_fixed_conditions()] == ["c0", "c1"]

        bad = tmp_path / "bad.json"
        broken = _condition(0)
        broken["socket_policy_offset_xyz_rpy"] = [0.0, 0.0]
        bad.write_text(json.dumps({"conditions": [broken]}))
        node.get_parameter = lambda name: _Param(str(bad))
        with pytest.raises(ValueError, match="socket_policy_offset_xyz_rpy"):
            node._load_fixed_conditions()

        node.get_parameter = lambda name: _Param("")
        assert node._load_fixed_conditions() is None


class TestReload:
    def test_edits_apply_from_the_next_trial_and_bad_edits_are_ignored(self, node, tmp_path):
        import os

        path = tmp_path / "conditions.json"
        path.write_text(json.dumps({"conditions": [_condition(0), _condition(1)]}))
        node._repository_root = str(tmp_path)
        node.get_parameter = lambda name: _Param(str(path))
        node._fixed_conditions = node._load_fixed_conditions()

        path.write_text(json.dumps({"conditions": [_condition(5), _condition(6), _condition(7)]}))
        os.utime(path, ns=(1, 10**18))
        node._attempt_index = 4
        node._sample_targets()
        assert [c["id"] for c in node._fixed_conditions] == ["c5", "c6", "c7"]
        assert node._randomizer.drawn[-1][2] == SampledPoseOffset(*_condition(6)["start_offset_xyz_rpy"])

        path.write_text("{not json")
        os.utime(path, ns=(1, 2 * 10**18))
        node._sample_targets()
        assert [c["id"] for c in node._fixed_conditions] == ["c5", "c6", "c7"]


class _Publisher:
    def __init__(self) -> None:
        self.messages: list = []

    def publish(self, message) -> None:
        self.messages.append(message)


class TestActionTrace:
    def _trace(self, *, applied: bool):
        return types.SimpleNamespace(
            raw_mean=np.arange(6) * 0.5,
            requested_residual=np.full(6, 0.25),
            residual_applied=applied,
            effective_software_action=np.full(6, -0.5),
        )

    def test_publishes_attempt_base_residual_executed(self, node):
        node._attempt_index = 12
        node._action_trace_publisher = _Publisher()
        node._publish_action_trace(self._trace(applied=True))
        data = list(node._action_trace_publisher.messages[0].data)
        assert len(data) == 31
        assert data[0] == 12
        assert data[1:7] == pytest.approx(list(np.arange(6) * 0.5))
        assert data[7:13] == pytest.approx([0.25] * 6)
        assert data[13:19] == pytest.approx([-0.5] * 6)
        assert data[19:31] == [0.0] * 12  # no trial targets yet

    def test_carries_the_trials_start_offset_and_socket_noise(self, node):
        node._action_trace_publisher = _Publisher()
        node._targets = types.SimpleNamespace(
            start_offset=SampledPoseOffset(0.004, -0.003, 0.0, 0.0, 0.0, 0.01),
            socket_policy_offset=SampledPoseOffset(0.0005, 0.0002, 0.0, 0.0, 0.0, 0.0),
        )
        node._publish_action_trace(self._trace(applied=True))
        data = list(node._action_trace_publisher.messages[0].data)
        assert data[19:25] == pytest.approx([0.004, -0.003, 0.0, 0.0, 0.0, 0.01])
        assert data[25:31] == pytest.approx([0.0005, 0.0002, 0.0, 0.0, 0.0, 0.0])

    def test_an_unapplied_residual_is_published_as_zero(self, node):
        node._action_trace_publisher = _Publisher()
        node._publish_action_trace(self._trace(applied=False))
        assert list(node._action_trace_publisher.messages[0].data[7:13]) == [0.0] * 6

    def test_compose_publishes_only_when_enabled(self, node):
        trace = self._trace(applied=True)
        node._compose_residual_action = lambda sample, bundle: trace  # type: ignore[method-assign]
        node._action_trace_publisher = None
        assert node._compose_action(None, None) is trace
        node._action_trace_publisher = _Publisher()
        assert node._compose_action(None, None) is trace
        assert len(node._action_trace_publisher.messages) == 1
        assert ACTION_TRACE_TOPIC.startswith("/sparr/")
