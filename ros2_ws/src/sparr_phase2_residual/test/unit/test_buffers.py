# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Replay buffers and the RLPD demo/online split."""

import numpy as np
import pytest

from sparr_phase2_residual.buffers import (
    ACTION_DIM,
    BufferError,
    RLPDSampler,
    load_demo_transitions,
    make_data_store,
    populate,
    residual_spaces,
    validate_transition,
)
from sparr_phase2_residual.observation_spec import ResidualObservationSpec

pytest.importorskip("gymnasium")

IMG = 16  # small frames keep the fixtures fast; the code is size-agnostic
SPEC = ResidualObservationSpec()


def transition(rng, *, done=False, spec=SPEC, image_size=IMG):
    def observation():
        out = {"state": rng.normal(size=(1, spec.state_dim())).astype(np.float32)}
        for key in spec.image_keys:
            out[key] = rng.integers(
                0, 255, (1, image_size, image_size, 3), dtype=np.uint8
            )
        return out

    return {
        "observations": observation(),
        "next_observations": observation(),
        "actions": rng.uniform(-1, 1, ACTION_DIM).astype(np.float32),
        "rewards": float(done),
        "masks": float(not done),
        "dones": done,
        "infos": {},
    }


def episode(rng, length=5, **kwargs):
    return [transition(rng, done=(i == length - 1), **kwargs) for i in range(length)]


def test_spaces_carry_the_frame_stack_axis():
    """serl reads the stack depth off shape[0]; it must be 1, not the batch."""
    observation_space, action_space = residual_spaces(SPEC, image_size=IMG)
    assert observation_space["state"].shape == (1, 19)
    assert observation_space["state"].dtype == np.float32
    assert observation_space["wrist_1"].shape == (1, IMG, IMG, 3)
    assert observation_space["wrist_1"].dtype == np.uint8
    assert action_space.shape == (ACTION_DIM,)
    assert (action_space.low == -1).all() and (action_space.high == 1).all()


@pytest.mark.parametrize(
    "kwargs,dim", [({}, 19), ({"wrench": False}, 13), ({"socket_pose": True}, 26)]
)
def test_spaces_follow_the_configured_layout(kwargs, dim):
    spec = ResidualObservationSpec(**kwargs)
    observation_space, _ = residual_spaces(spec, image_size=IMG)
    assert observation_space["state"].shape == (1, dim)


def test_two_cameras_each_get_a_space():
    spec = ResidualObservationSpec(image_keys=("wrist_1", "wrist_2"))
    observation_space, _ = residual_spaces(spec, image_size=IMG)
    assert {"state", "wrist_1", "wrist_2"} == set(observation_space.spaces)


def test_transitions_round_trip_into_a_store():
    rng = np.random.default_rng(0)
    store = make_data_store(SPEC, capacity=200, image_size=IMG, seed=0)
    inserted = populate(store, episode(rng, 10), SPEC)
    assert inserted == 10
    # The memory-efficient buffer pads each episode start with frame-stack rows
    # that it marks unsamplable, so len() exceeds the count inserted.
    assert len(store) >= inserted

    batch = store.sample(4)
    assert np.asarray(batch["observations"]["state"]).shape == (4, 1, 19)
    assert np.asarray(batch["observations"]["wrist_1"]).shape == (4, 1, IMG, IMG, 3)
    assert np.asarray(batch["actions"]).shape == (4, ACTION_DIM)


def test_a_zero_capacity_store_is_rejected():
    with pytest.raises(BufferError):
        make_data_store(SPEC, capacity=0, image_size=IMG)


def test_a_well_formed_transition_validates():
    validate_transition(transition(np.random.default_rng(0)), SPEC)


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda t: t.pop("masks"), "masks"),
        (lambda t: t["observations"].__setitem__("state", np.zeros((1, 18), np.float32)), "state"),
        (lambda t: t["observations"].__setitem__("state", np.zeros((1, 19), np.float64)), "float32"),
        (lambda t: t["observations"].pop("wrist_1"), "wrist_1"),
        (lambda t: t["observations"].__setitem__("wrist_1", np.zeros((IMG, IMG, 3), np.uint8)), "wrist_1"),
        (lambda t: t["observations"].__setitem__("wrist_1", np.zeros((1, IMG, IMG, 3), np.float32)), "uint8"),
        (lambda t: t.__setitem__("actions", np.zeros(7, np.float32)), "actions"),
        (lambda t: t.__setitem__("actions", np.full(6, np.nan, np.float32)), "finite"),
        (lambda t: t["next_observations"].__setitem__("state", np.zeros((1, 5), np.float32)), "next_observations"),
    ],
)
def test_a_malformed_transition_is_rejected_before_it_reaches_the_buffer(mutate, message):
    """The buffer copies into preallocated arrays, so a bad shape would either
    raise thousands of inserts later or be silently truncated."""
    item = transition(np.random.default_rng(0))
    mutate(item)
    with pytest.raises(BufferError, match=message):
        validate_transition(item, SPEC)


def test_populate_validates_the_first_transition_of_every_episode():
    rng = np.random.default_rng(0)
    store = make_data_store(SPEC, capacity=200, image_size=IMG)
    good = episode(rng, 3)
    bad = episode(rng, 3)
    bad[0]["actions"] = np.zeros(7, np.float32)  # first of the second episode
    with pytest.raises(BufferError, match="actions"):
        populate(store, good + bad, SPEC)


def test_validation_can_be_skipped_for_bulk_loads():
    rng = np.random.default_rng(0)
    store = make_data_store(SPEC, capacity=200, image_size=IMG)
    assert populate(store, episode(rng, 4), SPEC, validate=False) == 4


def test_demo_files_load_and_concatenate(tmp_path):
    import pickle

    rng = np.random.default_rng(0)
    for name, length in (("a.pkl", 3), ("b.pkl", 4)):
        (tmp_path / name).write_bytes(pickle.dumps(episode(rng, length)))
    loaded = load_demo_transitions([tmp_path / "a.pkl", tmp_path / "b.pkl"])
    assert len(loaded) == 7


def test_a_missing_demo_file_is_reported_with_its_path(tmp_path):
    with pytest.raises(BufferError, match="absent.pkl"):
        load_demo_transitions([tmp_path / "absent.pkl"])


def test_an_empty_demo_file_is_rejected(tmp_path):
    import pickle

    (tmp_path / "empty.pkl").write_bytes(pickle.dumps([]))
    with pytest.raises(BufferError, match="non-empty"):
        load_demo_transitions([tmp_path / "empty.pkl"])


def stores(rng, demo_steps=40, online_steps=40):
    demo = make_data_store(SPEC, capacity=500, image_size=IMG, seed=0)
    online = make_data_store(SPEC, capacity=500, image_size=IMG, seed=1)
    populate(demo, episode(rng, demo_steps), SPEC)
    populate(online, episode(rng, online_steps), SPEC)
    return demo, online


def test_each_batch_is_exactly_half_demonstrations():
    """Exact per batch, not merely in expectation, as RLPD specifies."""
    rng = np.random.default_rng(0)
    sampler = RLPDSampler(*stores(rng), batch_size=32)
    assert sampler.demo_batch == 16 and sampler.online_batch == 16
    batch = sampler.sample()
    assert np.asarray(batch["actions"]).shape == (32, ACTION_DIM)
    assert np.asarray(batch["observations"]["state"]).shape == (32, 1, 19)
    assert np.asarray(batch["observations"]["wrist_1"]).shape == (32, 1, IMG, IMG, 3)


def test_the_demo_fraction_is_configurable():
    rng = np.random.default_rng(0)
    sampler = RLPDSampler(
        *stores(rng, demo_steps=40, online_steps=100), batch_size=100, demo_fraction=0.25
    )
    assert sampler.demo_batch == 25 and sampler.online_batch == 75
    assert np.asarray(sampler.sample()["actions"]).shape == (100, ACTION_DIM)


def test_an_odd_batch_size_still_sums_correctly():
    rng = np.random.default_rng(0)
    sampler = RLPDSampler(*stores(rng), batch_size=33)
    assert sampler.demo_batch + sampler.online_batch == 33


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_a_degenerate_demo_fraction_is_rejected(fraction):
    """0 or 1 would silently turn RLPD into plain SAC or pure offline BC."""
    rng = np.random.default_rng(0)
    with pytest.raises(BufferError):
        RLPDSampler(*stores(rng), batch_size=32, demo_fraction=fraction)


def test_a_batch_too_small_to_split_is_rejected():
    rng = np.random.default_rng(0)
    with pytest.raises(BufferError):
        RLPDSampler(*stores(rng), batch_size=1)


def test_sampling_before_either_buffer_is_ready_fails_loudly():
    rng = np.random.default_rng(0)
    demo = make_data_store(SPEC, capacity=500, image_size=IMG, seed=0)
    online = make_data_store(SPEC, capacity=500, image_size=IMG, seed=1)
    populate(demo, episode(rng, 40), SPEC)  # online stays empty
    sampler = RLPDSampler(demo, online, batch_size=32)
    assert sampler.ready is False
    with pytest.raises(BufferError, match="not enough data"):
        sampler.sample()


def test_ready_flips_once_both_sides_have_enough():
    rng = np.random.default_rng(0)
    demo, online = stores(rng, demo_steps=40, online_steps=40)
    assert RLPDSampler(demo, online, batch_size=32).ready is True


def test_the_online_half_comes_first_in_the_batch():
    """Batch position is load-bearing, so the half order is pinned.

    ``batched_random_crop`` splits its key per batch index and the actor's
    action noise is one (B, A) draw, so both are bound to position rather than
    content; reversing the halves changes every loss.
    """
    # Mark the two buffers apart so the halves are identifiable in the batch.
    demo_marked = make_data_store(SPEC, capacity=500, image_size=IMG, seed=0)
    online_marked = make_data_store(SPEC, capacity=500, image_size=IMG, seed=1)
    for store, value in ((demo_marked, 1.0), (online_marked, -1.0)):
        marked = episode(np.random.default_rng(7), 40)
        for item in marked:
            item["observations"]["state"] = np.full((1, 19), value, np.float32)
            item["next_observations"]["state"] = np.full((1, 19), value, np.float32)
        populate(store, marked, SPEC)

    batch = RLPDSampler(demo_marked, online_marked, batch_size=8).sample()
    state = np.asarray(batch["observations"]["state"])[:, 0, 0]
    assert (state[:4] == -1.0).all(), "the first half must be online data"
    assert (state[4:] == 1.0).all(), "the second half must be demonstrations"


class _FakeStore:
    """Minimal stand-in: length and a sample() that records what was asked."""

    def __init__(self, n):
        self.n = n
        self.asked = []

    def __len__(self):
        return self.n

    def sample(self, k):
        self.asked.append(k)
        return {"batch": k}


class TestOnlineOutcomeSplit:
    @staticmethod
    def _sampler(fraction, *, batch_size=256, success=1000, failure=1000, demo=1000):
        return RLPDSampler(
            demo_store=_FakeStore(demo),
            online_store=_FakeStore(0),
            batch_size=batch_size,
            demo_fraction=0.5,
            online_success_store=_FakeStore(success),
            online_failure_store=_FakeStore(failure),
            online_success_fraction=fraction,
        )

    def test_unsplit_by_default(self):
        sampler = RLPDSampler(
            demo_store=_FakeStore(500), online_store=_FakeStore(500), batch_size=256
        )
        assert sampler.split_online is False
        assert sampler.demo_batch + sampler.online_batch == 256

    def test_the_online_half_is_divided_by_the_fraction(self):
        sampler = self._sampler(0.25)
        # 256 total -> 128 demo + 128 online -> 32 success + 96 failure
        assert (sampler.demo_batch, sampler.online_batch) == (128, 128)
        assert (sampler.success_batch, sampler.failure_batch) == (32, 96)

    def test_the_split_always_sums_to_the_online_half(self):
        for fraction in (0.0, 0.1, 0.33, 0.5, 0.75, 1.0):
            sampler = self._sampler(fraction)
            assert sampler.success_batch + sampler.failure_batch == sampler.online_batch

    @pytest.mark.parametrize("fraction", [0.0, 1.0])
    def test_an_extreme_fraction_is_allowed(self, fraction):
        # 0.0 (failures only) and 1.0 (successes only) are meaningful requests,
        # unlike an empty demo half, which means the RLPD split has collapsed.
        sampler = self._sampler(fraction)
        assert sampler.split_online

    @pytest.mark.parametrize("fraction", [-0.1, 1.5])
    def test_an_out_of_range_fraction_is_rejected(self, fraction):
        with pytest.raises(BufferError):
            self._sampler(fraction)

    def test_the_fraction_needs_both_stores(self):
        with pytest.raises(BufferError):
            RLPDSampler(
                demo_store=_FakeStore(500),
                online_store=_FakeStore(500),
                batch_size=256,
                online_success_fraction=0.5,
            )

    def test_readiness_asks_only_whether_the_two_together_can_fill_a_batch(self):
        # The configured share is a preference that degrades, not a gate -- a
        # starved side must not stall training.
        sampler = self._sampler(0.5, success=1000, failure=1000)
        assert sampler.ready and not sampler.degraded

        starved = self._sampler(0.5, success=1000, failure=10)
        assert starved.ready, "a starved side must degrade, not block"
        assert starved.degraded
        s, f = starved.effective_split()
        assert f == 10 and s == starved.online_batch - 10

        # Only too little data OVERALL blocks.
        empty = self._sampler(0.5, success=5, failure=5)
        assert not empty.ready

    def test_degradation_shifts_the_shortfall_to_the_other_side(self):
        sampler = self._sampler(0.5, success=0, failure=5000)
        s, f = sampler.effective_split()
        assert s == 0
        assert f == sampler.online_batch, "the whole online half comes from failures"
        assert sampler.ready and sampler.degraded

    def test_the_split_always_sums_to_the_online_half_even_when_degraded(self):
        for succ, fail in ((0, 5000), (5, 5000), (5000, 0), (5000, 7), (64, 64)):
            sampler = self._sampler(0.5, success=succ, failure=fail)
            if not sampler.ready:
                continue
            s, f = sampler.effective_split()
            assert s + f == sampler.online_batch, (succ, fail, s, f)
            assert s <= succ and f <= fail

    def test_not_degraded_once_both_sides_can_cover_their_share(self):
        sampler = self._sampler(0.3, success=1000, failure=1000)
        assert not sampler.degraded
        assert sampler.effective_split() == (sampler.success_batch, sampler.failure_batch)

    def test_a_side_with_a_zero_batch_need_not_be_populated(self):
        # Asking for successes only must not demand failure data that will
        # never be sampled.
        sampler = self._sampler(1.0, success=1000, failure=0)
        assert sampler.ready

    def test_describe_names_both_halves(self):
        text = self._sampler(0.5).describe()
        assert "online-success" in text and "online-failure" in text


class TestOutcomeRoutingStore:
    """Live insert-side routing: hold an episode until its outcome is known."""

    @staticmethod
    def _stores():
        from sparr_phase2_residual.buffers import OutcomeRoutingStore
        spec = ResidualObservationSpec(image_keys=("wrist_1",))
        succ = make_data_store(spec, 500, image_size=8, seed=0)
        fail = make_data_store(spec, 500, image_size=8, seed=1)
        warnings = []
        return (OutcomeRoutingStore(succ, fail, spec, max_pending=10,
                                    on_warning=warnings.append),
                succ, fail, warnings)

    @staticmethod
    def _episode(length, succeeded, rng=None):
        rng = rng or np.random.default_rng(0)
        spec = ResidualObservationSpec(image_keys=("wrist_1",))
        def obs():
            return {"state": rng.normal(size=(1, spec.state_dim())).astype(np.float32),
                    "wrist_1": rng.integers(0, 255, (1, 8, 8, 3), dtype=np.uint8)}
        return [{
            "observations": obs(), "next_observations": obs(),
            "actions": rng.uniform(-1, 1, 6).astype(np.float32),
            "rewards": float(succeeded and i == length - 1),
            "masks": float(i != length - 1),
            "dones": i == length - 1,
            "infos": {"succeed": bool(succeeded and i == length - 1)},
        } for i in range(length)]

    def test_a_successful_episode_goes_to_the_success_store(self):
        router, succ, fail, _ = self._stores()
        router.batch_insert(self._episode(4, True))
        assert len(succ) > 0 and len(fail) == 0
        assert router.routed_success == 1 and router.routed_failure == 0

    def test_a_failed_episode_goes_to_the_failure_store(self):
        router, succ, fail, _ = self._stores()
        router.batch_insert(self._episode(4, False))
        assert len(fail) > 0 and len(succ) == 0
        assert router.routed_failure == 1

    def test_nothing_is_inserted_until_the_terminal_transition_arrives(self):
        # The whole reason routing works live: the outcome only exists on the
        # last step, so a partial episode must be held, not routed early.
        router, succ, fail, _ = self._stores()
        episode = self._episode(4, True)
        router.batch_insert(episode[:-1])
        assert len(succ) == 0 and len(fail) == 0
        router.batch_insert(episode[-1:])
        assert len(succ) > 0

    def test_an_episode_split_across_batches_is_reassembled(self):
        router, succ, fail, _ = self._stores()
        episode = self._episode(6, True)
        router.batch_insert(episode[:2])
        router.batch_insert(episode[2:4])
        router.batch_insert(episode[4:])
        assert router.routed_success == 1
        assert len(fail) == 0

    def test_consecutive_episodes_route_independently(self):
        router, succ, fail, _ = self._stores()
        rng = np.random.default_rng(1)
        router.batch_insert(self._episode(3, True, rng) + self._episode(3, False, rng))
        assert router.routed_success == 1 and router.routed_failure == 1

    def test_an_unterminated_episode_is_dropped_not_merged_into_the_next(self):
        # Merging would corrupt both episodes; dropping matches what
        # split_episodes and the HDF5 recovery tool do with a boundary-less tail.
        router, succ, fail, warnings = self._stores()
        orphan = [t for t in self._episode(12, True)][:-1]   # no dones, > max_pending
        router.batch_insert(orphan)
        assert router.dropped_fragments == 1
        assert warnings and "no terminal step" in warnings[0]
        assert len(succ) == 0 and len(fail) == 0

    def test_a_self_contradicting_terminal_routes_to_failure(self):
        # rewards says success, infos.succeed says failure. Guessing upward
        # would put a mislabelled positive in the buffer the critic draws
        # positives from, which is the more damaging error.
        router, succ, fail, warnings = self._stores()
        ep = self._episode(3, True)
        ep[-1]["infos"] = {"succeed": False}
        router.batch_insert(ep)
        assert router.routed_failure == 1
        assert len(succ) == 0
        assert warnings

    def test_len_reports_the_sum_of_both_stores(self):
        router, succ, fail, _ = self._stores()
        rng = np.random.default_rng(2)
        router.batch_insert(self._episode(3, True, rng))
        router.batch_insert(self._episode(3, False, rng))
        assert len(router) == len(succ) + len(fail)
