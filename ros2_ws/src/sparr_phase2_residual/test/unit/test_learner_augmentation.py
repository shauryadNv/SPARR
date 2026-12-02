"""The learner with the augmentation worker and its third buffer, against the real agent."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("gymnasium")

from sparr_phase2_residual.augmentation import (  # noqa: E402
    AugmentationConfig,
    OffsetAugmentationConfig,
)
from sparr_phase2_residual.learner import (  # noqa: E402
    AUGMENTED_DIRNAME,
    LearnerConfig,
    ResidualLearner,
)

from test_augmentation import SPEC, make_episode  # noqa: E402  (same directory)

IMG = 4


def test_augmented_successes_are_generated_sampled_and_saved(tmp_path):
    rng = np.random.default_rng(0)
    demos = tmp_path / "demos.pkl"
    demos.write_bytes(pickle.dumps(
        [t for _ in range(3) for t in make_episode(8, rng=rng)]
    ))
    augmentation = AugmentationConfig(
        offset=OffsetAugmentationConfig(enabled=True, samples_per_source=2),
        batch_fraction=0.25,
        save_every=10,
    )
    learner = ResidualLearner(
        SPEC,
        LearnerConfig(image_size=IMG, batch_size=8, training_starts=1, seed=0),
        checkpoint_dir=tmp_path / "run",
        augmentation=augmentation,
    )
    learner.load_demonstrations([demos])
    worker = learner.augmentation_worker
    assert worker.pending == 3

    # A live failure is ignored, a live success becomes a source; both reach
    # the online buffer through the transport's tap.
    tap = learner.online_data_store()
    tap.batch_insert(make_episode(8, success=False, rng=rng) + make_episode(8, rng=rng))
    # 8 + 8 transitions, plus the one leading frame row the buffer adds per episode
    assert len(learner.online_store) == 18 and worker.pending == 4

    while worker.process_one():
        pass
    assert worker.stats.transitions == 4 * 2 * 8
    assert len(learner.aug_store) > 0 and learner.sampler.aug_ready

    learner.run(steps=3)
    assert learner.state.step == 3 and learner.sampler.aug_draws > 0
    assert "augmented" in learner.describe()

    saved = worker.stop()
    files = sorted((tmp_path / "run" / AUGMENTED_DIRNAME).glob("augmented_*.pkl"))
    assert saved is not None and files
    total = sum(len(pickle.loads(f.read_bytes())) for f in files)
    assert total == worker.stats.transitions


def test_without_augmentation_nothing_changes(tmp_path):
    learner = ResidualLearner(
        SPEC, LearnerConfig(image_size=IMG, batch_size=8, training_starts=1),
        checkpoint_dir=tmp_path, augmentation=AugmentationConfig(),
    )
    assert learner.aug_store is None and learner.augmentation_worker is None
    assert learner.online_data_store() is learner.online_store
    assert learner.sampler.aug_store is None


@pytest.mark.parametrize("recency", ["off", "decay"])
def test_augmentation_composes_with_the_outcome_split_and_recency(tmp_path, recency):
    """The tap wraps the outcome router, and the online part of an augmented
    batch still comes through the split (and recency) sampler."""
    rng = np.random.default_rng(1)
    demos = tmp_path / "demos.pkl"
    demos.write_bytes(pickle.dumps([t for _ in range(2) for t in make_episode(8, rng=rng)]))
    learner = ResidualLearner(
        SPEC,
        LearnerConfig(image_size=IMG, batch_size=16, training_starts=1, seed=0,
                      online_success_fraction=0.5, online_recency_mode=recency),
        checkpoint_dir=tmp_path / "run",
        augmentation=AugmentationConfig(
            offset=OffsetAugmentationConfig(enabled=True, samples_per_source=1),
            batch_fraction=0.25, save=False,
        ),
    )
    learner.load_demonstrations([demos])
    tap = learner.online_data_store()
    for success in (False, True, False, True):
        tap.batch_insert(make_episode(8, success=success, rng=rng))
    assert len(learner.online_success_store) > 0 and len(learner.online_failure_store) > 0
    worker = learner.augmentation_worker
    assert worker.pending == 2 + 2  # two demos, two live successes
    while worker.process_one():
        pass
    assert learner.sampler.ready and learner.sampler.aug_ready
    batch = learner.sampler.sample()
    assert np.asarray(batch["actions"]).shape == (16, 6) and learner.sampler.aug_draws == 1
    text = learner.sampler.describe()
    assert "augmented" in text and ("decay" in text if recency == "decay" else "online-success" in text)


def test_training_runs_with_online_vision_augmentation_and_reward_shaping(tmp_path):
    from sparr_phase2_residual.rewards import RewardShapingConfig
    from sparr_phase2_residual.vision_augment import ImageAugmentParams, OnlineVisionAugmentation

    rng = np.random.default_rng(2)
    demos = tmp_path / "demos.pkl"
    demos.write_bytes(pickle.dumps([t for _ in range(2) for t in make_episode(8, rng=rng)]))
    learner = ResidualLearner(
        SPEC,
        LearnerConfig(image_size=IMG, batch_size=8, training_starts=1, seed=0),
        checkpoint_dir=tmp_path / "run",
        reward_shaping=RewardShapingConfig(action_rate_weight=0.01, force_weight=0.01),
        vision_augmentation=OnlineVisionAugmentation(
            enabled=True, params=ImageAugmentParams(shift_px=1, brightness=0.2, hue=0.02)),
    )
    learner.load_demonstrations([demos])
    learner.online_data_store().batch_insert(make_episode(8, rng=rng))
    # every stored reward was shaped on the way in
    rewards = np.asarray(learner.demo_store.dataset_dict["rewards"][: len(learner.demo_store)])
    assert rewards.min() < 0 and rewards.max() < 1.0
    learner.run(steps=2)
    assert learner.state.step == 2
    assert np.isfinite(learner.metrics.get("critic/critic_loss", 0.0))
    assert learner.reward_shaper.drain_stats()["reward/action_rate"] > 0
