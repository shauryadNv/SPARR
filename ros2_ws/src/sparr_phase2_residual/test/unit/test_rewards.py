"""Optional per-step reward terms."""

import numpy as np
import pytest

from sparr_phase2_residual.config import Phase2Config, Phase2ConfigError
from sparr_phase2_residual.episode import AUG_SOURCE_KEY
from sparr_phase2_residual.rewards import (
    RewardShaper,
    RewardShapingConfig,
    ShapingStore,
    penalty_terms,
)

IDENTITY = [0.0, 0.0, 0.0, 1.0]


def source(**overrides):
    base = {
        "effective_action": np.full(6, 0.5, np.float32),
        "prev_effective_action": np.full(6, -0.5, np.float32),
        "flange_pose": np.array([0.0, 0.0, 0.010, *IDENTITY]),
        "next_flange_pose": np.array([0.0, 0.0, 0.008, *IDENTITY]),
        "prev_flange_pose": np.array([0.0, 0.0, 0.011, *IDENTITY]),
        "next_wrench": np.array([0.0, 0.0, 70.0, 0.0, 0.0, 4.5]),
    }
    base.update(overrides)
    return base


def transition(reward=0.0, **src):
    return {"rewards": reward, "dones": False, "masks": 1.0,
            "infos": {AUG_SOURCE_KEY: source(**src), "succeed": reward > 0}}


ALL_ON = RewardShapingConfig(
    force_weight=1, torque_weight=1, action_magnitude_weight=1, action_rate_weight=1,
    eef_velocity_weight=1, eef_acceleration_weight=1,
)


def test_each_term_matches_its_definition():
    terms = penalty_terms(source(), ALL_ON)
    assert terms["force"] == pytest.approx(((70 - 20) / 50) ** 2)
    assert terms["torque"] == pytest.approx(((4.5 - 2) / 5) ** 2)
    assert terms["action_magnitude"] == pytest.approx(0.25)
    assert terms["action_rate"] == pytest.approx(1.0)
    assert terms["eef_velocity"] == pytest.approx(4.0)       # 2 mm step, squared
    assert terms["eef_acceleration"] == pytest.approx(1.0)   # (8 - 20 + 11) mm = -1


def test_a_force_under_the_threshold_costs_nothing():
    terms = penalty_terms(source(next_wrench=np.array([5.0, 0, 10, 0, 0, 0.5])), ALL_ON)
    assert terms["force"] == 0.0 and terms["torque"] == 0.0


def test_only_weighted_terms_are_computed_and_missing_fields_are_skipped():
    config = RewardShapingConfig(force_weight=0.01)
    assert set(penalty_terms(source(), config)) == {"force"}
    assert penalty_terms(source(next_wrench=None), config) == {}


def test_shaping_weights_caps_and_keeps_the_original():
    shaper = RewardShaper(RewardShapingConfig(action_rate_weight=0.01, eef_velocity_weight=0.001))
    original = transition(reward=1.0)
    shaped = shaper.shape(original)
    assert shaped["rewards"] == pytest.approx(1.0 - 0.01 * 1.0 - 0.001 * 4.0)
    assert shaped["infos"]["reward_unshaped"] == 1.0
    assert original["rewards"] == 1.0  # untouched
    capped = RewardShaper(RewardShapingConfig(force_weight=100.0, max_penalty_per_step=0.4))
    assert capped.shape(transition(reward=1.0))["rewards"] == pytest.approx(0.6)
    stats = shaper.drain_stats()
    assert stats["reward/action_rate"] == pytest.approx(0.01)
    assert shaper.drain_stats() == {}


def test_the_store_wrapper_shapes_what_it_forwards():
    seen = []

    class Store:
        def insert(self, data):
            seen.append(data)

        def __len__(self):
            return len(seen)

    store = ShapingStore(Store(), RewardShaper(RewardShapingConfig(action_magnitude_weight=0.1)))
    store.batch_insert([transition(), transition(reward=1.0)])
    assert [t["rewards"] for t in seen] == pytest.approx([-0.025, 0.975])
    assert len(store) == 2


def test_config_parsing_and_validation():
    config = Phase2Config.from_mapping({"reward_shaping": {"force_weight": 0.01}})
    assert config.reward_shaping.enabled and "force x0.01" in config.reward_shaping.describe()
    assert not Phase2Config.from_mapping({}).reward_shaping.enabled
    for bad in ({"force_wieght": 1}, {"force_weight": -1}, {"max_penalty_per_step": 1.0}):
        with pytest.raises(Phase2ConfigError):
            Phase2Config.from_mapping({"reward_shaping": bad})


def test_exported_transitions_carry_the_fields_the_terms_need():
    from sparr_phase2_residual.episode import EpisodeAccumulator
    from sparr_phase2_residual.observation_spec import ResidualObservationSpec

    rng = np.random.default_rng(0)
    accumulator = EpisodeAccumulator(ResidualObservationSpec())
    for step in range(4):
        accumulator.observe({
            "robot": {"flange_pose_world_xyzw": np.r_[0, 0, 0.01 * step, IDENTITY],
                      "ext_wrench_tcp": np.full(6, float(step)),
                      "tcp_pose_world_xyzw": np.r_[step * 0.01, 0, 0, IDENTITY]},
            "task": {"socket_root_exact_world_xyzw": np.zeros(7),
                     "socket_root_policy_world_xyzw": np.zeros(7)},
            "policy": {"input": np.zeros(18)},
            "camera": {"wrist_1": {"rgb": rng.integers(0, 255, (4, 4, 3), dtype=np.uint8)}},
        }, np.zeros(6))
        if step < 3:
            accumulator.act(np.zeros(6), effective=np.full(6, 0.1 * step))
    transitions = accumulator.finish(accepted=True)
    second = transitions[1]["infos"][AUG_SOURCE_KEY]
    assert np.allclose(second["prev_effective_action"], 0.0)
    assert np.allclose(second["effective_action"], 0.1)
    assert np.allclose(second["next_wrench"], 2.0)
    assert np.allclose(second["prev_flange_pose"][2], 0.0)
    first = transitions[0]["infos"][AUG_SOURCE_KEY]
    assert np.array_equal(first["prev_effective_action"], first["effective_action"])
    terms = penalty_terms(second, ALL_ON)
    assert set(terms) == {"force", "torque", "action_magnitude", "action_rate",
                          "eef_velocity", "eef_acceleration"}
