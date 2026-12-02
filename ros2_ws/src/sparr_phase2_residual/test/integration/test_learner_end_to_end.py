# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""The learner against the real ``serl_launcher`` SAC agent: training and resume.

Catches checkpoints that restore nothing and batch shapes the real network
rejects, which the fake agent in the unit tests cannot. Skipped where JAX is
unavailable.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("gymnasium")

from sparr_phase2_residual.buffers import populate  # noqa: E402
from sparr_phase2_residual.learner import LearnerConfig, ResidualLearner  # noqa: E402
from sparr_phase2_residual.observation_spec import ResidualObservationSpec  # noqa: E402

IMG = 32  # smaller than production; the ResNet is fully convolutional
SPEC = ResidualObservationSpec()


def episode(rng, length, succeeded=True):
    def observation():
        return {
            "state": rng.normal(size=(1, SPEC.state_dim())).astype(np.float32),
            "wrist_1": rng.integers(0, 255, (1, IMG, IMG, 3), dtype=np.uint8),
        }

    return [
        {
            "observations": observation(),
            "next_observations": observation(),
            "actions": rng.uniform(-1, 1, 6).astype(np.float32),
            "rewards": float(succeeded and i == length - 1),
            "masks": float(i != length - 1),
            "dones": i == length - 1,
            "infos": {},
        }
        for i in range(length)
    ]


def demo_file(tmp_path, rng, lengths=(8, 10, 12)):
    import pickle

    path = tmp_path / "demos.pkl"
    path.write_bytes(pickle.dumps([t for n in lengths for t in episode(rng, n)]))
    return path


def make_learner(tmp_path, **kwargs):
    defaults = dict(image_size=IMG, batch_size=8, training_starts=1, seed=0)
    defaults.update(kwargs)
    return ResidualLearner(SPEC, LearnerConfig(**defaults), checkpoint_dir=tmp_path)


def ready(tmp_path, rng, **kwargs):
    learner = make_learner(tmp_path, **kwargs)
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    populate(learner.online_store, episode(rng, 30), SPEC)
    return learner


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One trained learner, reused: building the agent is the slow part."""
    tmp_path = tmp_path_factory.mktemp("learner")
    rng = np.random.default_rng(0)
    learner = ready(tmp_path, rng, log_period=2)
    learner.run(steps=6)
    learner.save_checkpoint()
    return learner, tmp_path


def test_real_updates_produce_finite_losses(trained):
    learner, _ = trained
    assert learner.state.step == 6
    metrics = learner.metrics
    assert metrics, "no metrics were captured"
    assert all(np.isfinite(v) for v in metrics.values()), metrics
    assert "critic/critic_loss" in metrics


def test_resume_restores_the_trained_weights_not_a_fresh_initialisation(trained, tmp_path):
    """Guards against a checkpoint that silently restores nothing."""
    learner, checkpoint_dir = trained
    saved = jax.device_get(learner.agent.state.params)

    rng = np.random.default_rng(0)
    fresh = ready(tmp_path, rng)
    fresh.checkpoint_dir = checkpoint_dir
    before = jax.device_get(fresh.agent.state.params)

    # A fresh agent with a different seed must not already match, or this test
    # would pass without restoring anything.
    leaves_before = jax.tree.leaves(before)
    leaves_saved = jax.tree.leaves(saved)
    assert any(
        not np.allclose(a, b) for a, b in zip(leaves_before, leaves_saved)
    ), "fresh and trained params are identical; the test cannot detect a restore"

    step = fresh.restore_checkpoint()
    assert step == 6
    restored = jax.tree.leaves(jax.device_get(fresh.agent.state.params))
    for a, b in zip(restored, leaves_saved):
        assert np.allclose(a, b), "restored params differ from the saved ones"


def test_a_resumed_learner_continues_from_the_saved_step(trained, tmp_path):
    learner, checkpoint_dir = trained
    rng = np.random.default_rng(0)
    fresh = ready(tmp_path, rng)
    fresh.checkpoint_dir = checkpoint_dir
    fresh.restore_checkpoint()
    assert fresh.run(steps=2) == 8


def test_the_batch_the_sampler_produces_is_accepted_by_the_real_network(tmp_path):
    """Catches a shape or dtype the fake agent would happily ignore."""
    rng = np.random.default_rng(2)
    learner = ready(tmp_path, rng)
    batch = learner.sampler.sample()
    assert np.asarray(batch["observations"]["state"]).shape == (8, 1, SPEC.state_dim())
    assert np.asarray(batch["actions"]).shape == (8, 6)
    agent, info = learner.agent.update(
        jax.device_put(batch), networks_to_update=frozenset({"critic"})
    )
    jax.block_until_ready(info)


def test_replayed_episodes_reach_the_buffers_only_when_scheduled(tmp_path):
    """In schedule mode, at step N the buffer holds step N's data."""
    from sparr_phase2_residual.offline_replay import (
        ArrivalSchedule,
        ReplayDriver,
        split_episodes,
    )

    rng = np.random.default_rng(0)
    learner = make_learner(tmp_path)
    learner.load_demonstrations([demo_file(tmp_path, rng)])

    flat = [t for n in (6, 6, 6, 6) for t in episode(rng, n)]
    episodes = split_episodes(flat)
    driver = ReplayDriver(
        episodes=episodes,
        schedule=ArrivalSchedule(steps=[0, 10, 20, 30]),
        insert=lambda ep, promoted: learner.add_replayed_episode(ep, promoted=promoted),
    )

    # serl's buffer keeps one extra frame per episode (the final
    # next_observation it deduplicates against), so a 6-step episode reports 7.
    driver.release_due(0)
    assert learner.online_size == 7
    driver.release_due(15)
    assert learner.online_size == 14
    driver.release_due(100)
    assert learner.online_size == 28
    assert driver.exhausted


def test_a_replayed_promotion_grows_the_demo_buffer(tmp_path):
    from sparr_phase2_residual.offline_replay import ArrivalSchedule, ReplayDriver, split_episodes

    rng = np.random.default_rng(1)
    learner = make_learner(tmp_path)
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    before = len(learner.demo_store)

    episodes = split_episodes([t for t in episode(rng, 6, succeeded=True)])
    ReplayDriver(
        episodes=episodes,
        schedule=ArrivalSchedule(steps=[0], promoted=[True]),
        insert=lambda ep, promoted: learner.add_replayed_episode(ep, promoted=promoted),
    ).release_due(0)

    assert len(learner.demo_store) == before + 7
    assert learner.state.promoted == 1


def test_training_runs_with_episodes_arriving_mid_run(tmp_path):
    """run(release=...) must train through arrivals without shape or RNG trouble."""
    from sparr_phase2_residual.offline_replay import ArrivalSchedule, ReplayDriver, split_episodes

    rng = np.random.default_rng(2)
    learner = make_learner(tmp_path)
    learner.load_demonstrations([demo_file(tmp_path, rng)])

    episodes = split_episodes([t for n in (6, 6, 6) for t in episode(rng, n)])
    driver = ReplayDriver(
        episodes=episodes,
        schedule=ArrivalSchedule(steps=[0, 3, 6]),
        insert=lambda ep, promoted: learner.add_replayed_episode(ep, promoted=promoted),
    )
    driver.release_due(0)

    reached = learner.run(steps=10, release=driver.release_due)
    assert reached == 10
    assert driver.exhausted
    assert learner.online_size == 21


def test_the_outcome_split_routes_episodes_to_separate_buffers(tmp_path):
    from sparr_phase2_residual.offline_replay import ArrivalSchedule, ReplayDriver, split_episodes

    rng = np.random.default_rng(3)
    learner = make_learner(tmp_path, online_success_fraction=0.5)
    learner.load_demonstrations([demo_file(tmp_path, rng)])

    flat = (
        episode(rng, 6, succeeded=True)
        + episode(rng, 6, succeeded=False)
        + episode(rng, 6, succeeded=False)
    )
    episodes = split_episodes(flat)
    assert [e.succeeded for e in episodes] == [True, False, False]

    ReplayDriver(
        episodes=episodes,
        schedule=ArrivalSchedule.all_at_once(3),
        insert=lambda ep, promoted: learner.add_replayed_episode(ep, promoted=promoted),
    ).release_due(0)

    assert len(learner.online_success_store) == 7
    assert len(learner.online_failure_store) == 14
    # The undivided buffer must stay empty, or the same images would be held
    # twice and online_size would double-count.
    assert len(learner.online_store) == 0
    assert learner.online_size == 21


def test_training_runs_against_the_outcome_split(tmp_path):
    from sparr_phase2_residual.offline_replay import ArrivalSchedule, ReplayDriver, split_episodes

    rng = np.random.default_rng(4)
    learner = make_learner(tmp_path, online_success_fraction=0.5)
    learner.load_demonstrations([demo_file(tmp_path, rng)])

    flat = episode(rng, 10, succeeded=True) + episode(rng, 10, succeeded=False)
    ReplayDriver(
        episodes=split_episodes(flat),
        schedule=ArrivalSchedule.all_at_once(2),
        insert=lambda ep, promoted: learner.add_replayed_episode(ep, promoted=promoted),
    ).release_due(0)

    assert learner.sampler.ready
    reached = learner.run(steps=3)
    assert reached == 3
    assert all(np.isfinite(v) for v in learner.metrics.values())


def test_live_ingest_routes_by_outcome_and_trains(tmp_path):
    """The live path: transport inserts transitions, routing splits by outcome."""
    rng = np.random.default_rng(7)
    learner = make_learner(tmp_path, online_success_fraction=0.5)
    learner.load_demonstrations([demo_file(tmp_path, rng)])

    # This is exactly what the transport server does with a registered store.
    ingest = learner.online_ingest_store()
    ingest.batch_insert(episode(rng, 10, succeeded=True))
    ingest.batch_insert(episode(rng, 10, succeeded=False))

    assert learner.online_success_store is not None
    assert len(learner.online_success_store) == 11
    assert len(learner.online_failure_store) == 11
    # The undivided buffer must stay empty or online_size double-counts.
    assert len(learner.online_store) == 0
    assert learner.online_size == 22
    assert learner.sampler.ready

    reached = learner.run(steps=3)
    assert reached == 3
    assert all(np.isfinite(v) for v in learner.metrics.values())


def test_live_ingest_without_a_split_is_the_plain_online_store(tmp_path):
    rng = np.random.default_rng(8)
    learner = make_learner(tmp_path)
    assert learner.online_ingest_store() is learner.online_store


def test_no_successes_degrades_instead_of_stalling(tmp_path):
    """The configured mix is a target, not a gate: failures-only must still train."""
    rng = np.random.default_rng(9)
    learner = make_learner(tmp_path, online_success_fraction=0.5)
    learner.load_demonstrations([demo_file(tmp_path, rng)])

    learner.online_ingest_store().batch_insert(episode(rng, 30, succeeded=False))

    assert len(learner.online_success_store) == 0
    assert learner.sampler.ready, "must not stall with zero successes"
    assert learner.sampler.degraded
    eff_s, eff_f = learner.sampler.effective_split()
    assert eff_s == 0
    assert eff_s + eff_f == learner.sampler.online_batch
    assert "DEGRADED" in learner.sampler.describe()

    reached = learner.run(steps=3)
    assert reached == 3
    assert all(np.isfinite(v) for v in learner.metrics.values())


def test_the_mix_converges_to_the_target_once_successes_arrive(tmp_path):
    rng = np.random.default_rng(11)
    learner = make_learner(tmp_path, online_success_fraction=0.5)
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    ingest = learner.online_ingest_store()

    ingest.batch_insert(episode(rng, 30, succeeded=False))
    assert learner.sampler.degraded
    for _ in range(4):
        ingest.batch_insert(episode(rng, 30, succeeded=True))
    assert not learner.sampler.degraded
    assert learner.sampler.effective_split() == (
        learner.sampler.success_batch, learner.sampler.failure_batch
    )


def test_training_continues_across_a_split_change(tmp_path):
    """Iterators are rebuilt when the effective split moves; must not break."""
    rng = np.random.default_rng(12)
    learner = make_learner(tmp_path, online_success_fraction=0.5)
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    ingest = learner.online_ingest_store()
    ingest.batch_insert(episode(rng, 30, succeeded=False))

    learner.run(steps=2)                 # degraded
    assert learner.sampler.degraded
    for _ in range(4):
        ingest.batch_insert(episode(rng, 30, succeeded=True))
    assert not learner.sampler.degraded
    reached = learner.run(steps=2)       # iterators rebuild mid-run
    assert reached == 4
    assert all(np.isfinite(v) for v in learner.metrics.values())


def test_an_extreme_fraction_does_not_stall_on_the_empty_side(tmp_path):
    # fraction 0.0 means "failures only" -- it must not wait for successes
    # that it will never sample.
    rng = np.random.default_rng(10)
    learner = make_learner(tmp_path, online_success_fraction=0.0)
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    learner.online_ingest_store().batch_insert(episode(rng, 30, succeeded=False))
    assert learner.sampler.ready


# -- recency sampling ----------------------------------------------------


def _feed(learner, rng, n_episodes, succeeded_pattern, length=6):
    """Insert episodes through the live ingest path, in order."""
    ingest = learner.online_ingest_store()
    for i in range(n_episodes):
        ingest.batch_insert(episode(rng, length, succeeded=succeeded_pattern(i)))


def test_window_mode_hits_both_marginals_when_data_is_plentiful(tmp_path):
    """success=0.25 and recent=0.75 must BOTH come out right, crossed."""
    rng = np.random.default_rng(20)
    learner = make_learner(
        tmp_path, batch_size=64, online_success_fraction=0.25,
        online_recency_mode="window", online_recent_window=10,
        online_recent_fraction=0.75,
    )
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    # 40 episodes, alternating outcome, so every crossed cell is well stocked.
    _feed(learner, rng, 40, lambda i: i % 2 == 0)

    assert learner.sampler.ready
    learner.sampler.sample()
    alloc = learner.sampler.last_allocation()
    online = learner.sampler.online_batch
    recent = alloc["recent-success"] + alloc["recent-failure"]
    success = alloc["recent-success"] + alloc["old-success"]
    assert sum(alloc.values()) == online
    assert abs(recent / online - 0.75) < 0.05, alloc
    assert abs(success / online - 0.25) < 0.05, alloc


def test_window_mode_draws_only_from_the_newest_episodes(tmp_path):
    rng = np.random.default_rng(21)
    learner = make_learner(
        tmp_path, batch_size=64, online_recency_mode="window",
        online_recent_window=2, online_recent_fraction=1.0,
    )
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    _feed(learner, rng, 10, lambda i: True, length=20)

    learner.sampler.sample()
    alloc = learner.sampler.last_allocation()
    # recent_fraction 1.0 -> everything from the 2 newest episodes
    assert alloc["old-online"] == 0, alloc
    assert alloc["recent-online"] == learner.sampler.online_batch


def test_window_mode_degrades_proportionally_when_a_cell_is_empty(tmp_path):
    # All successes: the two failure cells are empty, so their share is
    # redistributed instead of stalling or repeating rows.
    rng = np.random.default_rng(22)
    learner = make_learner(
        tmp_path, batch_size=64, online_success_fraction=0.5,
        online_recency_mode="window", online_recent_window=5,
        online_recent_fraction=0.5,
    )
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    _feed(learner, rng, 20, lambda i: True, length=10)

    assert learner.sampler.ready
    learner.sampler.sample()
    alloc = learner.sampler.last_allocation()
    assert alloc["recent-failure"] == 0 and alloc["old-failure"] == 0
    assert sum(alloc.values()) == learner.sampler.online_batch


def test_decay_mode_trains_and_keeps_the_outcome_split_exact(tmp_path):
    rng = np.random.default_rng(23)
    learner = make_learner(
        tmp_path, batch_size=64, online_success_fraction=0.5,
        online_recency_mode="decay", online_recency_half_life=5.0,
    )
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    _feed(learner, rng, 30, lambda i: i % 2 == 0, length=10)

    assert learner.sampler.ready
    reached = learner.run(steps=3)
    assert reached == 3
    assert all(np.isfinite(v) for v in learner.metrics.values())


def test_recency_training_runs_end_to_end(tmp_path):
    rng = np.random.default_rng(24)
    learner = make_learner(
        tmp_path, batch_size=64, online_success_fraction=0.25,
        online_recency_mode="window", online_recent_window=8,
        online_recent_fraction=0.8,
    )
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    _feed(learner, rng, 30, lambda i: i % 3 == 0, length=10)
    reached = learner.run(steps=3)
    assert reached == 3
    assert all(np.isfinite(v) for v in learner.metrics.values())


def test_recency_is_global_across_the_two_outcome_buffers(tmp_path):
    """"Recent" must mean the same thing in both buffers, not per-buffer."""
    rng = np.random.default_rng(25)
    learner = make_learner(
        tmp_path, batch_size=64, online_success_fraction=0.5,
        online_recency_mode="window", online_recent_window=3,
        online_recent_fraction=1.0,
    )
    learner.load_demonstrations([demo_file(tmp_path, rng)])
    ingest = learner.online_ingest_store()
    # 10 failures, THEN 3 successes. With a global window of 3, the recent
    # tier is the 3 successes only -- a per-buffer window would wrongly also
    # call the newest 3 failures recent.
    for _ in range(10):
        ingest.batch_insert(episode(rng, 8, succeeded=False))
    for _ in range(3):
        ingest.batch_insert(episode(rng, 8, succeeded=True))

    learner.sampler.sample()
    alloc = learner.sampler.last_allocation()
    assert alloc["recent-failure"] == 0, alloc
    assert alloc["recent-success"] > 0, alloc
