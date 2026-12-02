"""How the Phase 2 collector turns its record stream into training transitions.

Driven through the real recording hooks on a bare instance (constructing the
node needs ROS and a robot). Per control step the collector sees the
observation first and the action (with that step's base mean) after it.
"""

from __future__ import annotations

import numpy as np
import pytest

from sparr_phase2_residual.base_agent import ACTOR_KEY, base_spec
from sparr_phase2_residual.collector_node import Phase2CollectorNode
from sparr_phase2_residual.episode import EpisodeAccumulator
from sparr_phase2_residual.observation_spec import ResidualObservationSpec

H = W = 4
STEPS = 5


class _Writer:
    def append_observation(self, record):
        pass

    append_action = append_observation


def _node(spec, *, base=False):
    node = object.__new__(Phase2CollectorNode)
    node._writer = _Writer()
    node._trial_observation_count = 0
    node._trial_action_count = 0
    node._episode = EpisodeAccumulator(spec)
    node._last_mean = None
    node._last_recurrent_out = None
    node._pending_observation = False
    node._pending_record = None
    node._base_arch = object() if base else None
    node._deterministic_inference = False
    return node


def _observation(step):
    return {
        "robot": {"flange_pose_world_xyzw": np.full(7, float(step)),
                  "ext_wrench_tcp": np.full(6, float(step)),
                  "tcp_pose_world_xyzw": np.r_[step * 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
        "task": {"socket_root_exact_world_xyzw": np.zeros(7)},
        "policy": {"input": np.full(18, float(step))},
        "camera": {"wrist_1": {"rgb": np.full((H, W, 3), step, np.uint8)}},
    }


def _action(step, *, valid=True):
    return {
        "policy": {
            "mu_raw_normalized": np.full(6, 10.0 + step, np.float32),
            "sample_raw_normalized": np.full(6, 20.0 + step, np.float32),
            "recurrent_hidden_in": np.full((1, 2), 100.0 + step),
            "recurrent_cell_in": np.full((1, 2), 200.0 + step),
            "recurrent_hidden_out": np.full((1, 2), 101.0 + step),
            "recurrent_cell_out": np.full((1, 2), 201.0 + step),
        },
        "action": {"effective_software_action_normalized": np.full(6, 0.5, np.float32)},
        "labels": {"residual_effective_software_action_minus_raw_mean":
                   np.full(6, 0.1 if valid else np.nan, np.float32)},
    }


def _run(node, *, invalid_step=None):
    for step in range(STEPS):
        node._append_observation(_observation(step))
        node._append_action(_action(step, valid=step != invalid_step))
    node._append_observation(_observation(STEPS))  # terminal, no action follows
    node._flush_pending_observation()
    return node._episode.finish(accepted=True)


def test_each_observation_carries_its_own_steps_base_mean():
    """Observation j pairs with mean j (as demo_export and the live residual
    see it); only the terminal observation carries the previous step's."""
    transitions = _run(_node(ResidualObservationSpec()))
    means = [t["observations"]["state"][0, 13] for t in transitions]
    assert means == [10.0 + j for j in range(len(transitions))]
    flange = [t["observations"]["state"][0, 0] for t in transitions]
    assert flange == [float(j) for j in range(len(transitions))]
    last = transitions[-1]["next_observations"]["state"][0]
    assert last[0] == STEPS and last[13] == 10.0 + STEPS - 1


def test_an_ineligible_step_drops_its_observation_and_action():
    transitions = _run(_node(ResidualObservationSpec()), invalid_step=2)
    observed = [t["observations"]["state"][0, 0] for t in transitions]
    assert 2.0 not in observed
    for t in transitions:
        step = int(t["observations"]["state"][0, 0])
        assert t["observations"]["state"][0, 13] == 10.0 + step


def test_base_finetune_transitions_carry_the_lstm_state_and_raw_sample():
    """The critic's state and images are the residual's; the actor's input is
    the policy input plus the LSTM state going into that step."""
    spec = base_spec(ResidualObservationSpec(), recurrent_width=4)
    transitions = _run(_node(spec, base=True))
    assert len(transitions) == STEPS
    for j, t in enumerate(transitions):
        observation = t["observations"]
        assert observation["state"].shape == (1, 19)
        assert observation["state"][0, 0] == j and observation["state"][0, 13] == 10.0 + j
        assert observation["wrist_1"].shape == (1, H, W, 3)
        actor = observation[ACTOR_KEY]
        assert actor.shape == (1, 22) and actor.dtype == np.float32
        assert np.all(actor[0, :18] == j)
        assert np.array_equal(actor[0, 18:], [100 + j, 100 + j, 200 + j, 200 + j])
        assert np.all(t["actions"] == 20.0 + j)
    # the terminal observation gets the LSTM state after the last step
    last = transitions[-1]["next_observations"][ACTOR_KEY][0]
    step = STEPS - 1
    assert np.all(last[:18] == STEPS)
    assert np.array_equal(last[18:], [101 + step, 101 + step, 201 + step, 201 + step])


@pytest.mark.parametrize("deterministic", [False, True])
def test_base_finetune_trains_on_what_was_commanded(deterministic):
    node = _node(base_spec(ResidualObservationSpec(), recurrent_width=4), base=True)
    node._deterministic_inference = deterministic
    transitions = _run(node)
    expected = 10.0 if deterministic else 20.0
    assert transitions[0]["actions"][0] == expected
