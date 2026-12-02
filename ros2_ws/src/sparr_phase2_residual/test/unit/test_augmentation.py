"""Augmentations of successful episodes that keep the commanded action exact."""

import numpy as np
import pytest

from sparr_phase2_residual.augmentation import (
    AugmentationConfig,
    AugmentationError,
    AugmentationWorker,
    AugmentedWriter,
    Augmenter,
    EpisodeTap,
    OffsetAugmentationConfig,
    SocketNoiseAugmentationConfig,
    episode_means,
    offset_augment,
    rebase,
    socket_noise_augment,
    split_success_episodes,
    verify_against_recording,
)
from sparr_phase2_residual.config import Phase2Config, Phase2ConfigError
from sparr_phase2_residual.episode import AUG_SOURCE_KEY, EpisodeAccumulator
from sparr_phase2_residual.observation_spec import ResidualObservationSpec

SPEC = ResidualObservationSpec()  # flange 7 | wrench 6 | base_mean 6
H = W = 4
IDENTITY = (0.0, 0.0, 0.0, 1.0)


class FakeOracle:
    """A recurrent stand-in for the base policy: the mean depends on history."""

    def encode(self, flange, socket):
        flange, socket = np.asarray(flange), np.asarray(socket)
        return np.concatenate([flange[:3], np.zeros(6), socket[:3], np.zeros(6)]).astype(np.float32)

    def means(self, inputs):
        inputs = np.asarray(inputs, np.float64)
        out, memory = [], np.zeros(6)
        for x in inputs:
            memory = 0.5 * memory + np.concatenate([x[9:12], x[0:3]])
            out.append(3.0 * memory)
        return np.asarray(out)


def make_episode(steps=6, *, oracle=None, success=True, rng=None, carried=True):
    """A source episode whose recorded means are what ``oracle`` produces."""
    rng = rng or np.random.default_rng(0)
    oracle = oracle or FakeOracle()
    flange = np.concatenate(
        [np.arange(steps + 1)[:, None] * np.array([[0.01, 0.0, -0.002]]) + [0.5, 0.1, 0.3],
         np.tile(IDENTITY, (steps + 1, 1))], axis=1)
    socket = np.tile(np.array([0.52, 0.11, 0.25, *IDENTITY]), (steps + 1, 1))
    inputs = np.asarray([oracle.encode(f, s) for f, s in zip(flange, socket)])
    means = oracle.means(inputs).astype(np.float32)
    if carried:
        means[-1] = means[-2]
    effective = np.clip(means[:-1] + rng.uniform(-0.3, 0.3, (steps, 6)), -1, 1).astype(np.float32)
    wrench = rng.normal(size=(steps + 1, 6))
    states = [np.concatenate([flange[i], wrench[i], means[i]]).astype(np.float32)[None] for i in range(steps + 1)]
    frames = [{"wrist_1": rng.integers(0, 255, (1, H, W, 3), dtype=np.uint8)} for _ in range(steps + 1)]
    episode = []
    for i in range(steps):
        terminal = i == steps - 1
        source = {
            "effective_action": effective[i],
            "policy_input": inputs[i], "next_policy_input": inputs[i + 1],
            "flange_pose": flange[i], "next_flange_pose": flange[i + 1],
            "socket_root_policy": socket[i], "next_socket_root_policy": socket[i + 1],
            "socket_root_exact": socket[i], "next_socket_root_exact": socket[i + 1],
            "base_mean": means[i], "next_base_mean": means[i + 1],
            "next_mean_carried": bool(terminal and carried),
            "wrench": wrench[i], "next_wrench": wrench[i + 1] * 30.0,
            "prev_effective_action": effective[max(i - 1, 0)],
            "prev_flange_pose": flange[max(i - 1, 0)],
        }
        episode.append({
            "observations": {"state": states[i], **frames[i]},
            "next_observations": {"state": states[i + 1], **frames[i + 1]},
            "actions": (effective[i].astype(np.float64) - means[i]).astype(np.float32),
            "rewards": 1.0 if (terminal and success) else 0.0,
            "masks": 0.0 if (terminal and success) else 1.0,
            "dones": terminal,
            "infos": {"data_source": "collected", "succeed": bool(terminal and success),
                      AUG_SOURCE_KEY: source},
        })
    return episode


def composed_error(transitions, spec=SPEC):
    slot = spec.slices()["base_mean"]
    return max(
        float(np.max(np.abs(
            t["observations"]["state"][0, slot].astype(np.float64)
            + t["actions"].astype(np.float64)
            - t["infos"][AUG_SOURCE_KEY]["effective_action"].astype(np.float64)
        )))
        for t in transitions
    )


def chained(transitions):
    return all(
        np.array_equal(a["next_observations"]["state"], b["observations"]["state"])
        for a, b in zip(transitions, transitions[1:])
    )


# -- offset ----------------------------------------------------------------


def test_offset_keeps_the_composed_action_and_moves_the_split():
    episode = make_episode()
    out = offset_augment(episode, SPEC, OffsetAugmentationConfig(enabled=True, max_offset=0.2),
                         np.random.default_rng(1))
    assert composed_error(out) < 1e-6
    shift = episode_means(out) - episode_means(episode)
    assert np.all(np.abs(shift) <= 0.2 + 1e-6) and np.abs(shift).max() > 0.01
    for new, old in zip(out, episode):
        # label moves opposite to the base mean
        delta = new["observations"]["state"][0, 13:19] - old["observations"]["state"][0, 13:19]
        assert np.allclose(new["actions"] - old["actions"], -delta, atol=1e-6)
        # everything but the base mean is untouched
        assert np.array_equal(new["observations"]["state"][0, :13], old["observations"]["state"][0, :13])
        assert new["observations"]["wrist_1"] is old["observations"]["wrist_1"]
        assert new["infos"]["data_source"] == "augmented"
        assert new["infos"]["augmentation"]["kind"] == "offset"
    assert chained(out)
    # the source is not modified
    assert all(o["infos"]["data_source"] == "collected" for o in episode)


def test_labels_are_not_clipped():
    episode = make_episode()
    out = offset_augment(episode, SPEC, OffsetAugmentationConfig(enabled=True, max_offset=5.0),
                         np.random.default_rng(3))
    assert max(np.abs(t["actions"]).max() for t in out) > 1.0
    assert composed_error(out) < 1e-5


def test_a_per_episode_offset_is_one_offset():
    episode = make_episode(carried=False)
    out = offset_augment(
        episode, SPEC, OffsetAugmentationConfig(enabled=True, max_offset=0.1, per_step=False),
        np.random.default_rng(2))
    shift = episode_means(out) - episode_means(episode)
    assert np.allclose(shift, shift[0], atol=1e-6)


def test_a_carried_terminal_mean_stays_carried():
    episode = make_episode(carried=True)
    out = offset_augment(episode, SPEC, OffsetAugmentationConfig(enabled=True), np.random.default_rng(0))
    last = out[-1]
    assert np.array_equal(last["next_observations"]["state"][0, 13:19],
                          last["observations"]["state"][0, 13:19])


def test_rebase_rejects_a_wrong_number_of_means():
    with pytest.raises(AugmentationError, match="base means"):
        rebase(make_episode(4), np.zeros((3, 6)), SPEC, augmentation={})


# -- socket noise ------------------------------------------------------------


def test_socket_noise_requeries_the_base_and_keeps_the_action():
    oracle = FakeOracle()
    episode = make_episode(oracle=oracle)
    assert verify_against_recording(episode, oracle, 1e-5) < 1e-5
    config = SocketNoiseAugmentationConfig(enabled=True, xy_half_range_m=(0.004, 0.004))
    out = socket_noise_augment(episode, SPEC, config, oracle, np.random.default_rng(5))
    assert composed_error(out) < 1e-5
    assert chained(out)
    offset = out[0]["infos"]["augmentation"]["socket_offset_xyz_yaw"]
    assert max(abs(offset[0]), abs(offset[1])) > 0
    # the new means are what the base policy says for the noisier socket
    sockets = [t["infos"][AUG_SOURCE_KEY]["socket_root_policy"] for t in out]
    old = [t["infos"][AUG_SOURCE_KEY]["socket_root_policy"] for t in episode]
    assert np.allclose(np.asarray(sockets)[:, :2] - np.asarray(old)[:, :2], offset[:2])
    inputs = [t["infos"][AUG_SOURCE_KEY]["policy_input"] for t in out]
    inputs.append(out[-1]["infos"][AUG_SOURCE_KEY]["next_policy_input"])
    expected = oracle.means(inputs)
    expected[-1] = expected[-2]  # carried terminal mean
    assert np.allclose(episode_means(out), expected, atol=1e-5)


def test_replace_mode_measures_noise_from_the_exact_socket():
    oracle = FakeOracle()
    episode = make_episode(oracle=oracle)
    for t in episode:  # the collected policy socket carried 3 mm of noise
        src = t["infos"][AUG_SOURCE_KEY]
        src["socket_root_policy"] = src["socket_root_policy"] + np.array([0.003, 0, 0, 0, 0, 0, 0])
    config = SocketNoiseAugmentationConfig(enabled=True, mode="replace", xy_half_range_m=(0.0, 0.0))
    out = socket_noise_augment(episode, SPEC, config, oracle, np.random.default_rng(0))
    got = out[0]["infos"][AUG_SOURCE_KEY]["socket_root_policy"]
    assert np.allclose(got, episode[0]["infos"][AUG_SOURCE_KEY]["socket_root_exact"])


def test_a_different_base_policy_is_detected():
    episode = make_episode()

    class Other(FakeOracle):
        def means(self, inputs):
            return super().means(inputs) + 0.01

    with pytest.raises(AugmentationError, match="not the checkpoint"):
        verify_against_recording(episode, Other(), 1e-3)


# -- units, sources, worker --------------------------------------------------


def test_transition_units_are_lone_transitions_marked_done():
    config = AugmentationConfig(
        offset=OffsetAugmentationConfig(enabled=True, unit="transition", samples_per_source=3))
    units = Augmenter(config, SPEC).from_source(make_episode())
    assert len(units) == 3
    assert all(len(u) == 1 and u[0]["dones"] for u in units)


def test_only_successful_episodes_with_sources_are_used():
    good = make_episode()
    failed = make_episode(success=False)
    bare = make_episode()
    for t in bare:
        del t["infos"][AUG_SOURCE_KEY]
    episodes, skipped = split_success_episodes(good + failed + bare)
    assert len(episodes) == 1 and skipped == 1


def test_the_worker_augments_sources_and_saves_them(tmp_path):
    import pickle

    inserted = []
    config = AugmentationConfig(
        offset=OffsetAugmentationConfig(enabled=True, samples_per_source=2), save_every=5)
    worker = AugmentationWorker(
        Augmenter(config, SPEC), inserted.append,
        writer=AugmentedWriter(tmp_path / "augmented", config.save_every), log=lambda _: None)
    assert worker.add_sources(make_episode() + make_episode(success=False), "demo") == 1
    assert not worker.add_source(make_episode(success=False), "online")
    while worker.process_one():
        pass
    assert len(inserted) == 2 and worker.stats.transitions == 12
    worker.stop()
    files = sorted((tmp_path / "augmented").glob("augmented_*.pkl"))
    saved = [t for f in files for t in pickle.loads(f.read_bytes())]
    assert len(saved) == 12 and all(t["infos"]["data_source"] == "augmented" for t in saved)


def test_the_worker_stops_at_max_transitions():
    inserted = []
    config = AugmentationConfig(
        offset=OffsetAugmentationConfig(enabled=True, samples_per_source=1), max_transitions=6)
    worker = AugmentationWorker(Augmenter(config, SPEC), inserted.append, log=lambda _: None)
    for _ in range(3):
        worker.add_source(make_episode(), "online")
    while worker.process_one():
        pass
    assert worker.stats.transitions == 6 and len(inserted) == 1


def test_a_rejected_source_is_counted_not_fatal():
    episode = make_episode()

    class Other(FakeOracle):
        def means(self, inputs):
            return super().means(inputs) + 1.0

    config = AugmentationConfig(socket_noise=SocketNoiseAugmentationConfig(enabled=True))
    worker = AugmentationWorker(Augmenter(config, SPEC, oracle=Other()), lambda _: None,
                                log=lambda _: None)
    worker.add_source(episode, "online")
    assert worker.process_one()
    assert worker.stats.rejected == 1 and worker.stats.transitions == 0


def test_the_tap_forwards_every_transition_and_hands_on_episodes():
    stored, episodes = [], []

    class Store:
        def insert(self, data):
            stored.append(data)

        def __len__(self):
            return len(stored)

    tap = EpisodeTap(Store(), episodes.append)
    tap.batch_insert(make_episode(3) + make_episode(4))
    assert len(stored) == 7 and len(tap) == 7
    assert [len(e) for e in episodes] == [3, 4]


def test_the_live_accumulator_records_sources():
    rng = np.random.default_rng(0)
    accumulator = EpisodeAccumulator(SPEC)
    for step in range(4):
        record = {
            "robot": {"flange_pose_world_xyzw": rng.normal(size=7),
                      "ext_wrench_tcp": rng.normal(size=6),
                      "tcp_pose_world_xyzw": np.r_[step * 0.01, 0, 0, IDENTITY]},
            "task": {"socket_root_exact_world_xyzw": rng.normal(size=7),
                     "socket_root_policy_world_xyzw": rng.normal(size=7)},
            "policy": {"input": rng.normal(size=18)},
            "camera": {"wrist_1": {"rgb": rng.integers(0, 255, (H, W, 3), dtype=np.uint8)}},
        }
        accumulator.observe(record, rng.normal(size=6))
        if step < 3:
            accumulator.act(rng.normal(size=6), effective=rng.uniform(-1, 1, 6))
    transitions = accumulator.finish(accepted=True)
    source = transitions[0]["infos"][AUG_SOURCE_KEY]
    assert set(source) >= {"effective_action", "policy_input", "next_base_mean", "next_mean_carried"}
    assert transitions[-1]["infos"][AUG_SOURCE_KEY]["next_mean_carried"] is True
    assert transitions[0]["infos"]["data_source"] == "collected"


# -- config ------------------------------------------------------------------


def test_augmentation_config_round_trip_and_errors():
    config = Phase2Config.from_mapping({"residual": {"augmentation": {
        "offset": {"enabled": True, "max_offset": [0.1, 0.1, 0.1, 0.0, 0.0, 0.0]},
        "socket_noise": {"enabled": True, "xy_half_range_m": [0.002, 0.003]},
        "batch_fraction": 0.2,
    }}})
    assert config.augmentation.enabled
    assert config.augmentation.offset.max_offset[3] == 0.0
    assert config.augmentation.socket_noise.xy_half_range_m == (0.002, 0.003)
    assert not Phase2Config.from_mapping({}).augmentation.enabled
    with pytest.raises(Phase2ConfigError, match="unknown"):
        Phase2Config.from_mapping({"residual": {"augmentation": {"ofset": {}}}})
    with pytest.raises(Phase2ConfigError, match="base_mean"):
        Phase2Config.from_mapping({"residual": {
            "state_terms": {"base_mean": False},
            "augmentation": {"offset": {"enabled": True}}}})
    with pytest.raises(Phase2ConfigError, match="batch_fraction"):
        Phase2Config.from_mapping({"residual": {"augmentation": {"batch_fraction": 0.0}}})


# -- the third buffer ----------------------------------------------------------


def test_the_sampler_mixes_in_augmented_data_once_it_can():
    from sparr_phase2_residual.buffers import RLPDSampler, make_data_store, populate

    spec = ResidualObservationSpec()
    stores = [make_data_store(spec, 200, image_size=H, seed=i) for i in range(3)]
    demo, online, aug = stores
    for store in (demo, online):
        populate(store, make_episode(10), spec)
    sampler = RLPDSampler(demo, online, batch_size=16, demo_fraction=0.5,
                          aug_store=aug, aug_fraction=0.25)
    assert (sampler.demo_batch, sampler.aug_batch, sampler.online_batch) == (8, 4, 8)
    batch = sampler.sample()  # augmented buffer empty: demos fill its share
    assert batch["actions"].shape == (16, 6) and sampler.aug_draws == 0
    marked = make_episode(10)
    for t in marked:
        t["actions"] = np.full(6, 9.0, np.float32)
    populate(aug, marked, spec)
    batch = sampler.sample()
    assert batch["actions"].shape == (16, 6) and sampler.aug_draws == 1
    assert np.all(np.asarray(batch["actions"])[-4:] == 9.0)
    assert not np.any(np.asarray(batch["actions"])[:-4] == 9.0)
    assert np.asarray(next(sampler.iterator())["actions"]).shape == (16, 6)
