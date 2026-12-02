# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Replay buffers for the residual learner, and the RLPD demo/online split.

Builds ``serl_launcher`` buffers from a :class:`ResidualObservationSpec`, loads
demonstration pickles, and mixes demo and online batches. Does not import ROS.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence

import numpy as np

from .observation_spec import ResidualObservationSpec

DEFAULT_IMAGE_SIZE = 256
ACTION_DIM = 6


class BufferError(RuntimeError):
    """Raised when demonstrations or buffers cannot be prepared."""


def residual_spaces(
    spec: ResidualObservationSpec, *, image_size: int = DEFAULT_IMAGE_SIZE
) -> tuple[Any, Any]:
    """The ``gymnasium`` observation and action spaces for one transition.

    The leading ``1`` is serl's frame-stack axis, not a batch axis:
    ``MemoryEfficientReplayBuffer`` reads the stack depth from ``shape[0]``, so
    it must match the ``(1, ...)`` rows the demo converter writes.
    """
    from gymnasium.spaces import Box, Dict as DictSpace

    entries: dict[str, Any] = {
        "state": Box(
            low=-np.inf,
            high=np.inf,
            shape=(1, spec.state_dim()),
            dtype=np.float32,
        )
    }
    for key, width in _extra_observations(spec).items():
        entries[key] = Box(low=-np.inf, high=np.inf, shape=(1, width), dtype=np.float32)
    for key in spec.image_keys:
        entries[key] = Box(
            low=0, high=255, shape=(1, image_size, image_size, 3), dtype=np.uint8
        )
    observation_space = DictSpace(entries)
    action_space = Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
    return observation_space, action_space


def _extra_observations(spec: Any) -> dict[str, int]:
    """Observation keys besides ``state`` and images (base fine-tuning's actor input)."""
    extra = getattr(spec, "extra_observations", None)
    return dict(extra()) if extra is not None else {}


def make_data_store(
    spec: ResidualObservationSpec,
    capacity: int,
    *,
    image_size: int = DEFAULT_IMAGE_SIZE,
    seed: Optional[int] = None,
) -> Any:
    """A thread-safe, image-deduplicating replay buffer for residual data.

    Transitions must be inserted in episode order with ``dones`` marking the
    boundaries, since only one frame is stored per transition.
    """
    if capacity < 1:
        raise BufferError(f"buffer capacity must be positive, got {capacity}")
    from .indexed_store import make_indexed_store

    observation_space, action_space = residual_spaces(spec, image_size=image_size)
    # The indexed store is a strict superset: uniform sampling delegates to the
    # same parent code and consumes the RNG identically, so a run that uses no
    # recency or outcome split behaves exactly as it always did.
    return make_indexed_store(
        observation_space,
        action_space,
        capacity,
        image_keys=tuple(spec.image_keys),
        seed=seed,
    )


def load_demo_transitions(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Read the transition lists written by ``sparr_phase2_make_demos``."""
    transitions: list[dict[str, Any]] = []
    for path in paths:
        source = Path(path)
        if not source.is_file():
            raise BufferError(f"no demonstration file at {source}")
        with source.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, list) or not loaded:
            raise BufferError(f"{source} does not contain a non-empty transition list")
        transitions.extend(loaded)
    return transitions


def validate_transition(
    transition: Any, spec: ResidualObservationSpec, *, where: str = "transition"
) -> None:
    """Reject a transition whose shapes or dtypes would silently corrupt the buffer."""
    required = {
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "masks",
        "dones",
    }
    missing = required - set(transition)
    if missing:
        raise BufferError(f"{where} is missing {sorted(missing)}")

    for field in ("observations", "next_observations"):
        observation = transition[field]
        state = np.asarray(observation["state"])
        if state.shape != (1, spec.state_dim()):
            raise BufferError(
                f"{where}.{field}.state has shape {state.shape}, "
                f"expected (1, {spec.state_dim()})"
            )
        if state.dtype != np.float32:
            raise BufferError(f"{where}.{field}.state must be float32, got {state.dtype}")
        for key, width in _extra_observations(spec).items():
            value = np.asarray(observation.get(key))
            if value.shape != (1, width) or value.dtype != np.float32:
                raise BufferError(
                    f"{where}.{field}.{key} must be float32 (1, {width}), got "
                    f"{value.dtype} {value.shape}"
                )
        for key in spec.image_keys:
            if key not in observation:
                raise BufferError(f"{where}.{field} is missing image {key!r}")
            image = np.asarray(observation[key])
            if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
                raise BufferError(
                    f"{where}.{field}.{key} has shape {image.shape}, expected (1,H,W,3)"
                )
            if image.dtype != np.uint8:
                raise BufferError(
                    f"{where}.{field}.{key} must be uint8, got {image.dtype}"
                )

    action = np.asarray(transition["actions"])
    if action.shape != (ACTION_DIM,):
        raise BufferError(f"{where}.actions has shape {action.shape}, expected (6,)")
    if not np.all(np.isfinite(action)):
        raise BufferError(f"{where}.actions is not finite")


def populate(
    store: Any,
    transitions: Iterable[dict[str, Any]],
    spec: ResidualObservationSpec,
    *,
    validate: bool = True,
) -> int:
    """Insert transitions in order, validating the first of each episode."""
    inserted = 0
    check_next = True
    for index, transition in enumerate(transitions):
        if validate and check_next:
            validate_transition(transition, spec, where=f"transition[{index}]")
            check_next = False
        store.insert(transition)
        inserted += 1
        if bool(transition.get("dones", False)):
            check_next = True
    return inserted


def allocate_batch(
    targets: Sequence[float], capacities: Sequence[int], total: int
) -> list[int]:
    """Integer counts summing to ``total``, as close to ``targets`` as the data allows.

    ``targets`` are fractions of ``total`` (they need not sum to exactly 1; they
    are normalised). ``capacities`` is how many distinct rows each pool can
    offer. A pool that cannot cover its share keeps what it has and the
    shortfall is redistributed across the pools that still have room, in
    proportion to their targets -- so neither dimension of a crossed split is
    privileged when the data runs out.

    Returns counts that sum to ``total`` whenever the capacities allow it, and
    to the largest achievable total otherwise.
    """
    n = len(targets)
    if n != len(capacities):
        raise BufferError("targets and capacities must be the same length")
    if total <= 0:
        return [0] * n
    weight_sum = float(sum(targets))
    if weight_sum <= 0.0:
        raise BufferError("targets must not all be zero")

    # Largest-remainder apportionment, so the counts sum to `total` exactly
    # rather than drifting by a row or two from independent rounding.
    exact = [total * (t / weight_sum) for t in targets]
    alloc = [int(x) for x in exact]
    remainder = total - sum(alloc)
    order = sorted(range(n), key=lambda i: exact[i] - alloc[i], reverse=True)
    for i in order[:remainder]:
        alloc[i] += 1

    # Clamp to what each pool actually holds, then give the shortfall to the
    # pools with room, proportionally to their targets.
    alloc = [min(a, c) for a, c in zip(alloc, capacities)]
    deficit = total - sum(alloc)
    while deficit > 0:
        spare = [i for i in range(n) if alloc[i] < capacities[i]]
        if not spare:
            break
        spare_weight = sum(targets[i] for i in spare)
        handed_out = 0
        for i in spare:
            if deficit - handed_out <= 0:
                break
            share = (
                targets[i] / spare_weight if spare_weight > 0 else 1.0 / len(spare)
            )
            give = max(1, int((deficit) * share))
            give = min(give, capacities[i] - alloc[i], deficit - handed_out)
            alloc[i] += give
            handed_out += give
        if handed_out == 0:
            break
        deficit -= handed_out
    return alloc


class OutcomeRoutingStore:
    """Insert-side shim that sends each live episode to a success/failure buffer.

    The learner server hands a registered data store whole batches of
    transitions (``batch_insert``); it has no concept of an episode. An
    episode's outcome, though, only exists on its TERMINAL transition -- the
    reward is 0.0 on every step before it. So routing by outcome means holding
    a partial episode until ``dones`` arrives, then inserting the whole thing
    into whichever buffer the verdict selects.

    That buffering is the only reason this is possible live at all. Routing
    transition-by-transition as they stream in cannot work: at the moment the
    first transition of an episode arrives, nothing in it says whether the
    episode will succeed.

    Not a DataStoreBase subclass: it stores nothing itself and its ``__len__``
    is the sum of what it has forwarded, which is what the learner's readiness
    checks and buffer logging want to see.
    """

    def __init__(
        self,
        success_store: Any,
        failure_store: Any,
        spec: ResidualObservationSpec,
        *,
        max_pending: int = 500,
        on_warning: Optional[Any] = None,
        single_store: Any = None,
        seq_source: Optional[Any] = None,
    ) -> None:
        #: When set, outcome routing is off and every episode goes here. The
        #: shim is still needed: recency sampling needs episode boundaries and
        #: a sequence stamp, and the raw store sees only loose transitions.
        self.single_store = single_store
        self.success_store = success_store
        self.failure_store = failure_store
        self.spec = spec
        #: Called with no arguments to get the next GLOBAL episode sequence.
        #: Global rather than per-store so "the 20 most recent episodes" means
        #: the same thing in the success buffer and the failure buffer.
        self._seq_source = seq_source
        self._next_seq = 0
        #: An episode that never terminates would otherwise grow without bound
        #: and, worse, concatenate itself with the NEXT episode's transitions.
        #: Roughly 10x a normal episode; see batch_insert for what happens.
        self.max_pending = int(max_pending)
        self._pending: list[dict[str, Any]] = []
        self._on_warning = on_warning
        self.routed_success = 0
        self.routed_failure = 0
        self.dropped_fragments = 0

    def __len__(self) -> int:
        if self.single_store is not None:
            return len(self.single_store)
        return len(self.success_store) + len(self.failure_store)

    def _take_seq(self) -> int:
        if self._seq_source is not None:
            return int(self._seq_source())
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def insert(self, data: Any) -> None:
        self.batch_insert([data])

    def batch_insert(self, batch_data: Sequence[dict[str, Any]]) -> None:
        for transition in batch_data:
            self._pending.append(transition)
            if bool(transition.get("dones", False)):
                self._flush()
            elif len(self._pending) > self.max_pending:
                # An episode with no terminal transition. Dropping matches what
                # split_episodes and the HDF5 recovery tool both do with a
                # boundary-less tail -- and is far better than letting it merge
                # into the next episode, which would corrupt both.
                self.dropped_fragments += 1
                self._warn(
                    f"dropping {len(self._pending)} buffered transitions with no "
                    f"terminal step (exceeded max_pending={self.max_pending}); "
                    "an episode was shipped without its 'dones' marker"
                )
                self._pending = []

    def _flush(self) -> None:
        from .offline_replay import ReplayError, episode_succeeded

        episode, self._pending = self._pending, []
        try:
            succeeded = episode_succeeded(episode[-1])
        except ReplayError as exc:
            # The terminal transition contradicts itself. Route to failure
            # rather than guess upward: a mislabelled success in the buffer the
            # critic draws positives from is the more damaging of the two.
            self._warn(f"{exc}; routing to the failure buffer")
            succeeded = False
        if self.single_store is not None:
            target = self.single_store
        else:
            target = self.success_store if succeeded else self.failure_store
        seq = self._take_seq()
        if hasattr(target, "set_episode_seq"):
            target.set_episode_seq(seq)
        populate(target, episode, self.spec, validate=False)
        if succeeded:
            self.routed_success += 1
        else:
            self.routed_failure += 1

    def _warn(self, message: str) -> None:
        if self._on_warning is not None:
            self._on_warning(message)

    def describe(self) -> str:
        return (
            f"outcome routing: {self.routed_success} success / "
            f"{self.routed_failure} failure episodes"
            + (f", {self.dropped_fragments} fragment(s) dropped"
               if self.dropped_fragments else "")
        )


@dataclass
class RLPDSampler:
    """Draws every training batch from demonstrations and online data (RLPD).

    The demo fraction is exact per batch, not in expectation.

    With an ``aug_store``, ``aug_fraction`` of each batch comes from augmented
    data, taken out of the demonstration share; while the augmented buffer
    cannot supply it, the demonstrations do. Batch shape never changes.
    """

    demo_store: Any
    online_store: Any
    batch_size: int = 256
    demo_fraction: float = 0.5
    aug_store: Any = None
    aug_fraction: float = 0.0
    #: Optional outcome-split online buffers. When both are set together with
    #: ``online_success_fraction``, the online half of each batch is drawn from
    #: them in that proportion instead of uniformly from ``online_store``.
    #:
    #: This exists because a uniform draw from one online buffer gives the
    #: successes whatever share the robot happened to produce -- 90% late in a
    #: good run -- and that share is then a property of the session rather than
    #: a choice. Splitting makes it a knob: the critic's negative examples stop
    #: being crowded out as the policy improves.
    online_success_store: Any = None
    online_failure_store: Any = None
    online_success_fraction: Optional[float] = None
    #: "off" | "window" | "decay". See _sample_online.
    recency_mode: str = "off"
    #: window mode: how many of the newest episodes count as "recent", and what
    #: share of the online half they supply.
    recent_window: int = 20
    recent_fraction: float = 0.5
    #: decay mode: episodes of age at which an episode is half as likely.
    recency_half_life: float = 20.0

    def __post_init__(self) -> None:
        if self.batch_size < 2:
            raise BufferError("batch_size must be at least 2 to split")
        if not 0.0 < self.demo_fraction < 1.0:
            raise BufferError(
                f"demo_fraction must be strictly between 0 and 1, "
                f"got {self.demo_fraction}"
            )
        self.demo_batch = int(round(self.batch_size * self.demo_fraction))
        self.online_batch = self.batch_size - self.demo_batch
        if self.demo_batch < 1 or self.online_batch < 1:
            raise BufferError(
                f"batch_size {self.batch_size} at demo_fraction "
                f"{self.demo_fraction} leaves one side empty"
            )
        self.aug_batch = 0
        #: Batches that included augmented data.
        self.aug_draws = 0
        if self.aug_store is not None:
            self.aug_batch = int(round(self.batch_size * self.aug_fraction))
            if not 1 <= self.aug_batch < self.demo_batch:
                raise BufferError(
                    f"augmented share {self.aug_fraction} of batch {self.batch_size} "
                    f"must be at least one sample and less than the demo share "
                    f"({self.demo_batch})"
                )

        if self.recency_mode not in {"off", "window", "decay"}:
            raise BufferError(
                f"recency_mode must be 'off', 'window' or 'decay', "
                f"got {self.recency_mode!r}"
            )
        if self.recency_mode == "window":
            if not 0.0 <= float(self.recent_fraction) <= 1.0:
                raise BufferError(
                    f"recent_fraction must be in [0, 1], got {self.recent_fraction}"
                )
            if int(self.recent_window) < 1:
                raise BufferError("recent_window must be at least 1 episode")
        if self.recency_mode == "decay" and float(self.recency_half_life) <= 0:
            raise BufferError("recency_half_life must be positive")
        self.success_batch = 0
        self.failure_batch = 0
        if self.online_success_fraction is not None:
            if not 0.0 <= self.online_success_fraction <= 1.0:
                raise BufferError(
                    "online_success_fraction must be in [0, 1], got "
                    f"{self.online_success_fraction}"
                )
            if self.online_success_store is None or self.online_failure_store is None:
                raise BufferError(
                    "online_success_fraction needs both online_success_store "
                    "and online_failure_store"
                )
            self.success_batch = int(
                round(self.online_batch * self.online_success_fraction)
            )
            self.failure_batch = self.online_batch - self.success_batch
            # 0.0 and 1.0 are meaningful (train on failures only / successes
            # only), so an empty side is allowed here -- unlike demo_fraction,
            # where an empty side means the RLPD split has collapsed.

    @property
    def aug_ready(self) -> bool:
        return self.aug_store is not None and len(self.aug_store) >= self.aug_batch

    @property
    def split_online(self) -> bool:
        return self.online_success_fraction is not None

    @property
    def recency_on(self) -> bool:
        return self.recency_mode != "off"

    def _online_stores(self) -> list[Any]:
        """The physical online buffers, in a fixed order."""
        if self.split_online:
            return [self.online_success_store, self.online_failure_store]
        return [self.online_store]

    def _global_cutoff(self) -> int:
        """Lowest episode sequence that still counts as recent.

        Taken from the newest episode across ALL online buffers, so a buffer
        holding only rare successes does not get a longer idea of "recent"
        than the one holding frequent failures.
        """
        latest = max(
            (st.latest_episode_seq() for st in self._online_stores()
             if hasattr(st, "latest_episode_seq")),
            default=-1,
        )
        return latest - int(self.recent_window) + 1

    def _crossed_pools(self) -> tuple[list[str], list[Any], list[np.ndarray], list[float]]:
        """``(labels, stores, index pools, target fractions)`` for window mode.

        Targets are the PRODUCT of the two marginals, which is what makes both
        of them come out right at once when the data allows it: asking for 20%
        success and 80% recent means 16% recent-success, 64% recent-failure,
        4% old-success, 16% old-failure.
        """
        cutoff = self._global_cutoff()
        r_frac = float(self.recent_fraction)
        labels: list[str] = []
        stores: list[Any] = []
        pools: list[np.ndarray] = []
        targets: list[float] = []
        if self.split_online:
            s_frac = float(self.online_success_fraction)
            outcome = [("success", self.online_success_store, s_frac),
                       ("failure", self.online_failure_store, 1.0 - s_frac)]
        else:
            outcome = [("online", self.online_store, 1.0)]
        for name, store, o_frac in outcome:
            recent, old = store.split_by_recency(cutoff)
            labels += [f"recent-{name}", f"old-{name}"]
            stores += [store, store]
            pools += [recent, old]
            targets += [o_frac * r_frac, o_frac * (1.0 - r_frac)]
        return labels, stores, pools, targets

    def effective_split(self) -> tuple[int, int]:
        """``(success, failure)`` counts for the NEXT batch, after degradation.

        The configured fraction is a target, not a precondition. A policy that
        has not succeeded yet has an empty success buffer, and refusing to train
        until it fills would stall the learner exactly when it most needs to
        learn -- so a side that cannot supply its share gives the shortfall to
        the other side instead.

        Degradation is self-correcting: buffers only grow, so once a side can
        cover its target share it keeps covering it, and the effective split
        converges to the configured one and stays there.
        """
        if not self.split_online:
            return (0, 0)
        s_have = len(self.online_success_store)
        f_have = len(self.online_failure_store)
        s = min(self.success_batch, s_have)
        f = min(self.failure_batch, f_have)
        deficit = self.online_batch - (s + f)
        if deficit > 0:
            take = min(deficit, s_have - s)
            s += take
            deficit -= take
        if deficit > 0:
            take = min(deficit, f_have - f)
            f += take
            deficit -= take
        # Any remaining deficit means the two together cannot fill the online
        # half at all; `ready` reports that, and the caller waits.
        return (s, f)

    @property
    def degraded(self) -> bool:
        """Whether the next batch would differ from the configured mix."""
        if not self.split_online:
            return False
        return self.effective_split() != (self.success_batch, self.failure_batch)

    @property
    def ready(self) -> bool:
        """Whether the buffers can fill a batch at all.

        With a split this asks whether the two online buffers TOGETHER hold
        enough, not whether each covers its configured share -- the share is a
        preference that degrades, not a gate.
        """
        if len(self.demo_store) < self.demo_batch:
            return False
        if self.recency_on:
            # Without replacement, so readiness is about DISTINCT sampleable
            # rows, not raw buffer length.
            available = sum(
                st.valid_indices().size for st in self._online_stores()
                if hasattr(st, "valid_indices")
            )
            return available >= self.online_batch
        if not self.split_online:
            return len(self.online_store) >= self.online_batch
        return (
            len(self.online_success_store) + len(self.online_failure_store)
            >= self.online_batch
        )

    def sample(self) -> Any:
        """One combined batch, as the FrozenDict serl_launcher expects."""
        if not self.ready:
            raise BufferError(
                f"not enough data: demos={len(self.demo_store)}/{self.demo_batch}, "
                f"online={len(self.online_store)}/{self.online_batch}"
            )
        from serl_launcher.utils.train_utils import concat_batches

        if self.aug_store is not None:
            return self._sample_with_augmented()
        demo_batch = self.demo_store.sample(self.demo_batch)
        online_batch = self._sample_online(concat_batches)
        # Online first, then demos: augmentation and action-noise RNGs are
        # indexed by batch position, so the order changes every loss.
        # axis=0 is the batch axis; serl's default axis=1 gives a wrong shape.
        return concat_batches(online_batch, demo_batch, axis=0)

    def _sample_with_augmented(self) -> Any:
        """Online, then demos, then augmented (when the buffer can supply it)."""
        from serl_launcher.utils.train_utils import concat_batches

        online_batch = self._sample_online(concat_batches)
        if not self.aug_ready:
            return concat_batches(
                online_batch, self.demo_store.sample(self.demo_batch), axis=0
            )
        self.aug_draws += 1
        demo_batch = self.demo_store.sample(self.demo_batch - self.aug_batch)
        aug_batch = self.aug_store.sample(self.aug_batch)
        return concat_batches(
            concat_batches(online_batch, demo_batch, axis=0), aug_batch, axis=0
        )

    def _sample_online(self, concat_batches: Any) -> Any:
        """The online half, either uniform or split by outcome.

        Successes first, then failures -- a fixed order, because batch position
        feeds the augmentation and action-noise RNGs (see sample()). Splitting
        changes batch composition by design, so a split run is not
        step-comparable with an unsplit one even at the same fraction.
        """
        if self.recency_mode == "window":
            return self._sample_windowed(concat_batches)
        if self.recency_mode == "decay":
            return self._sample_decayed(concat_batches)
        if not self.split_online:
            return self.online_store.sample(self.online_batch)
        success_batch, failure_batch = self.effective_split()
        parts = []
        if success_batch:
            parts.append(self.online_success_store.sample(success_batch))
        if failure_batch:
            parts.append(self.online_failure_store.sample(failure_batch))
        batch = parts[0]
        for extra in parts[1:]:
            batch = concat_batches(batch, extra, axis=0)
        return batch

    def last_allocation(self) -> dict[str, int]:
        """Row counts per pool from the most recent batch, for logging."""
        return dict(getattr(self, "_last_alloc", {}))

    def _sample_windowed(self, concat_batches: Any) -> Any:
        labels, stores, pools, targets = self._crossed_pools()
        counts = allocate_batch(
            targets, [p.size for p in pools], self.online_batch
        )
        self._last_alloc = {l: c for l, c in zip(labels, counts)}
        parts = [
            store.sample_at(pool, n)
            for store, pool, n in zip(stores, pools, counts)
            if n > 0
        ]
        if not parts:
            raise BufferError(f"no online data to sample: {self.describe()}")
        batch = parts[0]
        for extra in parts[1:]:
            batch = concat_batches(batch, extra, axis=0)
        return batch

    def _sample_decayed(self, concat_batches: Any) -> Any:
        """Outcome split stays exact; age decides probability WITHIN each side.

        Unlike window mode there is no cutoff and no recency proportion -- old
        data stays reachable, just increasingly unlikely.
        """
        if self.split_online:
            success_batch, failure_batch = self.effective_split()
            pairs = [
                (self.online_success_store, success_batch),
                (self.online_failure_store, failure_batch),
            ]
        else:
            pairs = [(self.online_store, self.online_batch)]
        self._last_alloc = {}
        parts = []
        for store, n in pairs:
            if n <= 0:
                continue
            pool = store.valid_indices()
            n = min(n, pool.size)
            if n <= 0:
                continue
            parts.append(
                store.sample_by_age(pool, n, half_life=self.recency_half_life)
            )
        if not parts:
            raise BufferError(f"no online data to sample: {self.describe()}")
        batch = parts[0]
        for extra in parts[1:]:
            batch = concat_batches(batch, extra, axis=0)
        return batch

    def iterator(self, *, queue_size: int = 2, device: Any = None) -> Iterator[Any]:
        """Prefetching :meth:`sample`, keeping ``queue_size`` batches on ``device``."""
        from serl_launcher.utils.train_utils import concat_batches

        if self.aug_store is not None:
            yield from self._prefetch(queue_size, device)
            return

        demo = self.demo_store.get_iterator(
            queue_size=queue_size,
            sample_args={"batch_size": self.demo_batch},
            device=device,
        )
        if self.recency_on:
            # No prefetch for the online half: the index pools shift every time
            # an episode arrives, and get_iterator bakes its sample_args in at
            # construction. The demo half keeps its prefetch, so only part of
            # the throughput benefit is lost -- the cost of recency sampling.
            while True:
                yield concat_batches(
                    self._sample_online(concat_batches), next(demo), axis=0
                )
        if not self.split_online:
            online = self.online_store.get_iterator(
                queue_size=queue_size,
                sample_args={"batch_size": self.online_batch},
                device=device,
            )
            while True:
                # Online first, then demos. See sample() -- batch position feeds
                # the augmentation and action-noise RNGs, so the order is not
                # cosmetic.
                yield concat_batches(next(online), next(demo), axis=0)

        # The sub-iterators are rebuilt whenever the effective split changes,
        # which under degradation happens a bounded number of times: the split
        # only ever moves toward the configured target and then stops. Rebuilding
        # discards that side's prefetched batches, which is why it is done on
        # change rather than every step.
        current: Optional[tuple[int, int]] = None
        success = failure = None
        while True:
            split = self.effective_split()
            if split != current:
                current = split
                success_batch, failure_batch = split
                success = (
                    self.online_success_store.get_iterator(
                        queue_size=queue_size,
                        sample_args={"batch_size": success_batch},
                        device=device,
                    )
                    if success_batch
                    else None
                )
                failure = (
                    self.online_failure_store.get_iterator(
                        queue_size=queue_size,
                        sample_args={"batch_size": failure_batch},
                        device=device,
                    )
                    if failure_batch
                    else None
                )
            parts = []
            if success is not None:
                parts.append(next(success))
            if failure is not None:
                parts.append(next(failure))
            online_batch = parts[0]
            for extra in parts[1:]:
                online_batch = concat_batches(online_batch, extra, axis=0)
            yield concat_batches(online_batch, next(demo), axis=0)

    def _prefetch(self, queue_size: int, device: Any) -> Iterator[Any]:
        """:meth:`sample` with ``queue_size`` batches kept on ``device``."""
        import collections

        import jax

        pending: collections.deque = collections.deque()
        while True:
            while len(pending) < queue_size:
                pending.append(jax.device_put(self.sample(), device=device))
            yield pending.popleft()

    def describe(self) -> str:
        text = self._describe_mix()
        if self.aug_store is None:
            return text
        return (
            f"{text}; {self.aug_batch} of the {self.demo_batch} demo rows from "
            f"augmented data once it can supply them (augmented={len(self.aug_store)})"
        )

    def _describe_mix(self) -> str:
        if self.recency_on:
            alloc = self.last_allocation()
            mix = (", ".join(f"{k}={v}" for k, v in alloc.items())
                   if alloc else "pools not yet sampled")
            extra = (
                f"window={self.recent_window} ep, recent_fraction="
                f"{self.recent_fraction}"
                if self.recency_mode == "window"
                else f"half_life={self.recency_half_life} ep"
            )
            held = " + ".join(
                str(st.valid_indices().size) for st in self._online_stores()
                if hasattr(st, "valid_indices")
            )
            return (
                f"batch {self.batch_size} = {self.demo_batch} demo + "
                f"{self.online_batch} online [{self.recency_mode}: {extra}] "
                f"({mix}; sampleable online rows {held})"
            )
        if not self.split_online:
            return (
                f"batch {self.batch_size} = {self.demo_batch} demo "
                f"+ {self.online_batch} online "
                f"(demos={len(self.demo_store)}, online={len(self.online_store)})"
            )
        eff_s, eff_f = self.effective_split()
        target = (
            f"{self.success_batch} online-success + {self.failure_batch} online-failure"
        )
        actual = f"{eff_s} online-success + {eff_f} online-failure"
        mix = target if not self.degraded else f"{actual}  [DEGRADED from {target}]"
        return (
            f"batch {self.batch_size} = {self.demo_batch} demo + {mix} "
            f"(demos={len(self.demo_store)}, "
            f"success={len(self.online_success_store)}, "
            f"failure={len(self.online_failure_store)})"
        )
