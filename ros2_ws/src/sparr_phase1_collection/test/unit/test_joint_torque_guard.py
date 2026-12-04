# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Joint-torque guard: end the attempt before the controller's torque limit faults the robot."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sparr_phase1_collection import collector_node  # noqa: E402
from sparr_phase1_collection.collector_node import (  # noqa: E402
    GUARD_JOINT_TORQUE,
    Phase1CollectorNode,
)
from sparr_phase1_collection.configuration import (  # noqa: E402
    CollectionConfig,
    ConfigurationError,
)
from sparr_phase1_collection.safety import joint_torque_violations  # noqa: E402
from sparr_phase1_collection.trial_state_machine import TrialEvent, TrialState  # noqa: E402

LIMITS = (105.0, 105.0, 55.0, 55.0, 33.0, 33.0, 33.0)
NORMAL = (5.0, -40.0, 3.0, -30.0, 2.0, 4.0, 0.1)


def test_violations_by_magnitude_and_skipped_joints():
    assert joint_torque_violations(NORMAL, LIMITS) == []
    tau = list(NORMAL)
    tau[3] = -57.1
    assert joint_torque_violations(tau, LIMITS) == [(3, -57.1, 55.0)]
    assert joint_torque_violations(tau, (None, None, None, None, 33.0, 33.0, 33.0)) == []
    # Exactly at the limit is allowed; a NaN is not.
    assert joint_torque_violations([55.0], [55.0]) == []
    out = joint_torque_violations([math.nan], [55.0])
    assert out[0][0] == 0 and math.isnan(out[0][1])


def test_config_parses_and_validates():
    config = CollectionConfig.from_mapping(
        {"trial_control": {"max_joint_torque_nm": [105, None, 55, 55, 33, 33, 33]}}
    )
    assert config.trial_control.max_joint_torque_nm == (105.0, None, 55.0, 55.0, 33.0, 33.0, 33.0)
    assert CollectionConfig.from_mapping({}).trial_control.max_joint_torque_nm is None
    for bad in (55.0, [None, None], [55.0, -1.0], [55.0, "x"], [math.inf]):
        with pytest.raises(ConfigurationError):
            CollectionConfig.from_mapping({"trial_control": {"max_joint_torque_nm": bad}})


def test_repo_config_sets_the_guard():
    repo = Path(__file__).resolve().parents[5]
    config = CollectionConfig.load(repo / "phase1_live.yaml")
    assert config.trial_control.max_joint_torque_nm == LIMITS


def guard_node(state, limits=LIMITS, publisher=True):
    node = object.__new__(Phase1CollectorNode)
    node._config = types.SimpleNamespace(
        trial_control=types.SimpleNamespace(max_joint_torque_nm=limits)
    )
    node._torque_guard_tripped = False
    node.transitions, node.published, node.rejected, node.logged = [], [], [], []

    def transition(event, now, reason=""):
        node.transitions.append(event)
        if event is TrialEvent.TIMEOUT:
            node._state_machine.state = TrialState.TIMED_OUT

    node._state_machine = types.SimpleNamespace(state=state, transition=transition)
    node._command_publisher = object() if publisher else None
    node._flange_to_tcp = "flange_to_tcp"
    node._publish_tcp_target = node.published.append
    node._reject_trial = lambda reason, bits: node.rejected.append((reason, bits))
    node._auto_outcome = "in_progress"
    node._terminal_reason = ""
    node._last_diagnostic_reason = ""
    node.get_logger = lambda: types.SimpleNamespace(error=node.logged.append)
    return node


@pytest.fixture(autouse=True)
def compose(monkeypatch):
    monkeypatch.setattr(collector_node, "compose_poses", lambda a, b: ("hold", a, b))


def snapshot(a4):
    tau = list(NORMAL)
    tau[3] = a4
    return types.SimpleNamespace(tau=tuple(tau), anchor_pose="current_flange")


def test_rollout_overload_holds_and_stops_as_failure():
    node = guard_node(TrialState.RUNNING)
    node._joint_torque_guard(snapshot(-57.1))
    assert node.published == [("hold", "current_flange", "flange_to_tcp")]
    assert node.transitions == [TrialEvent.TIMEOUT]
    assert node.rejected == []
    assert node._auto_outcome == "torque_guard"
    assert node._terminal_reason == "joint_torque_guard"
    assert "A4 -57.1 Nm" in node._last_diagnostic_reason
    # run_trials.py must label it a failure, not an input abort.
    for marker in ("synchronization hold timed out", "robot state age", "not fresh",
                   "camera frame age", "exceed configured age or skew"):
        assert marker not in node._last_diagnostic_reason
    # Later samples in the same attempt change nothing (no second hold or stop).
    node._joint_torque_guard(snapshot(-60.0))
    assert len(node.published) == 1 and len(node.transitions) == 1


@pytest.mark.parametrize("state", [TrialState.RETRACTING, TrialState.MOVING_TO_START,
                                   TrialState.SETTLING, TrialState.READY])
def test_reposition_overload_holds_and_rejects(state):
    node = guard_node(state)
    node._joint_torque_guard(snapshot(-66.0))
    assert len(node.published) == 1
    assert node.rejected == [("joint_torque_guard", GUARD_JOINT_TORQUE)]
    assert node.transitions == []


@pytest.mark.parametrize("state", [TrialState.IDLE, TrialState.SUCCEEDED,
                                   TrialState.TIMED_OUT, TrialState.REJECTED])
def test_idle_or_terminal_states_are_left_alone(state):
    node = guard_node(state)
    node._joint_torque_guard(snapshot(-66.0))
    assert node.published == node.rejected == node.transitions == []


def test_disabled_or_within_limits_does_nothing():
    node = guard_node(TrialState.RUNNING, limits=None)
    node._joint_torque_guard(snapshot(-66.0))
    node2 = guard_node(TrialState.RUNNING)
    node2._joint_torque_guard(snapshot(-50.0))
    for n in (node, node2):
        assert n.published == n.transitions == [] and not n._torque_guard_tripped


def test_shadow_mode_still_stops_without_publishing():
    node = guard_node(TrialState.RUNNING, publisher=False)
    node._joint_torque_guard(snapshot(-66.0))
    assert node.published == [] and node.transitions == [TrialEvent.TIMEOUT]
