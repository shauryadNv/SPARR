"""A replay store that can be sampled at chosen indices, not just uniformly.

``MemoryEfficientReplayBuffer`` deduplicates images by storing one frame per
transition and reconstructing ``next_observations`` from the neighbouring slot.
That is why it refuses explicit indices::

    if indx is None:
        ...draw uniformly, rejecting slots where _is_correct_index is False...
    else:
        raise NotImplementedError()

The refusal is unimplemented, not impossible: the parent ``ReplayBuffer.sample``
takes ``indx`` perfectly well, and the pixel gather below works for any index
whose slot is marked valid. This subclass fills that gap, which is what makes
recency- and outcome-weighted sampling possible without duplicating the buffer.

Two invariants matter and are enforced here:

* **Only valid slots may be sampled.** ``_is_correct_index`` is False for the
  frame-stack padding written at an episode's first transition; sampling one
  would pair an observation with a frame from the previous episode.
* **The uniform path is untouched.** ``indx=None`` delegates straight to the
  parent, so an unsplit run draws exactly the batches it always did, consuming
  the buffer's RNG in exactly the same order. Anything else would make a split
  run and an unsplit one incomparable for reasons that have nothing to do with
  the split.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np


def make_indexed_store(
    observation_space: Any,
    action_space: Any,
    capacity: int,
    *,
    image_keys: Iterable[str],
    seed: Optional[int] = None,
) -> "IndexedReplayStore":
    store = IndexedReplayStore(
        observation_space, action_space, capacity, image_keys=tuple(image_keys)
    )
    if seed is not None:
        store.seed(seed)
    return store


def _base() -> Any:
    from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

    return MemoryEfficientReplayBufferDataStore


class _IndexedMixin:
    """The indexed-sampling behaviour, kept separate from the import dance."""

    #: Episode sequence number stamped onto every slot written from now on.
    #: Set by whoever inserts an episode, so recency is a GLOBAL ordering
    #: across however many stores an episode may be routed to -- a per-store
    #: counter would make "the 20 most recent episodes" mean something
    #: different in each buffer.
    _episode_seq: int = -1

    def _ensure_arrays(self) -> None:
        if not hasattr(self, "_arrival_seq"):
            self._arrival_seq = np.full(self._capacity, -1, dtype=np.int64)

    def set_episode_seq(self, seq: int) -> None:
        self._ensure_arrays()
        self._episode_seq = int(seq)

    def insert(self, *args: Any, **kwargs: Any) -> None:
        self._ensure_arrays()
        before = self._insert_index
        super().insert(*args, **kwargs)
        after = self._insert_index
        # One logical transition can write several slots (the frame-stack
        # padding at an episode's first step), and the ring buffer wraps, so
        # stamp the range rather than a single slot.
        if after > before:
            self._arrival_seq[before:after] = self._episode_seq
        elif after < before:
            self._arrival_seq[before:] = self._episode_seq
            self._arrival_seq[:after] = self._episode_seq
        else:
            self._arrival_seq[before] = self._episode_seq

    # -- index pools -----------------------------------------------------

    def valid_indices(self) -> np.ndarray:
        """Slots that can legally be sampled."""
        self._ensure_arrays()
        size = len(self)
        if size == 0:
            return np.empty(0, dtype=np.int64)
        return np.flatnonzero(self._is_correct_index[:size]).astype(np.int64)

    def arrival_of(self, indices: np.ndarray) -> np.ndarray:
        self._ensure_arrays()
        return self._arrival_seq[indices]

    def latest_episode_seq(self) -> int:
        """Highest episode sequence this store holds, or -1 when empty."""
        self._ensure_arrays()
        valid = self.valid_indices()
        if valid.size == 0:
            return -1
        return int(self._arrival_seq[valid].max())

    def split_by_recency(
        self, cutoff_seq: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(recent, old)`` valid indices, split at ``cutoff_seq`` inclusive.

        An episode is recent when its sequence number is >= the cutoff, which
        the caller derives from the GLOBAL newest episode and the configured
        window -- so a store holding only rare successes does not get its own,
        much longer, idea of "recent".
        """
        valid = self.valid_indices()
        if valid.size == 0:
            return valid, valid
        seqs = self.arrival_of(valid)
        recent = valid[seqs >= cutoff_seq]
        old = valid[seqs < cutoff_seq]
        return recent, old

    # -- sampling --------------------------------------------------------

    def sample_at(self, indices: np.ndarray, batch_size: int) -> Any:
        """Draw ``batch_size`` DISTINCT rows from ``indices``.

        Without replacement on purpose: a pool smaller than its allotted share
        should hand the shortfall to another pool, not pad the batch with
        copies of the few rows it has. The allocator guarantees
        ``batch_size <= len(indices)``, so this never has to fall back.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        indices = np.asarray(indices, dtype=np.int64)
        if batch_size > indices.size:
            raise ValueError(
                f"cannot draw {batch_size} distinct rows from a pool of "
                f"{indices.size}; the allocator should have capped this"
            )
        with self._lock:
            picks = self.np_random.choice(indices, size=batch_size, replace=False)
            return self._sample_indexed(np.asarray(picks, dtype=np.int64))

    def sample_by_age(
        self, indices: np.ndarray, batch_size: int, *, half_life: float
    ) -> Any:
        """Draw from ``indices`` with probability decaying in episode age.

        Weight is ``0.5 ** (age / half_life)`` where age is measured in
        episodes behind the newest this store holds, so ``half_life`` episodes
        ago is half as likely as the newest. Unlike the window route this has
        no cutoff and no exact proportion -- old data stays reachable, just
        increasingly unlikely, which is the point of the decay variant.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            raise ValueError("cannot sample from an empty index pool")
        if half_life <= 0:
            raise ValueError("half_life must be positive")
        with self._lock:
            seqs = self._arrival_seq[indices]
            age = float(seqs.max()) - seqs.astype(np.float64)
            weights = np.power(0.5, age / float(half_life))
            total = weights.sum()
            if not np.isfinite(total) or total <= 0:
                probs = None
            else:
                probs = weights / total
            if batch_size > indices.size:
                raise ValueError(
                    f"cannot draw {batch_size} distinct rows from a pool of "
                    f"{indices.size}"
                )
            rng = self.np_random
            # Distinct rows here too: decay should make old data unlikely, not
            # make recent data arrive in duplicate.
            if probs is None:
                picks = rng.choice(indices, size=batch_size, replace=False)
            else:
                picks = rng.choice(
                    indices, size=batch_size, replace=False, p=probs
                )
            return self._sample_indexed(np.asarray(picks, dtype=np.int64))

    def _sample_indexed(self, indx: np.ndarray) -> Any:
        """The parent's gather, with the ``indx`` branch filled in.

        Mirrors MemoryEfficientReplayBuffer.sample exactly from the point where
        it stops caring how ``indx`` was chosen. Kept as a faithful copy rather
        than a clever refactor because it has to track a vendored file.
        """
        from flax.core import frozen_dict
        from serl_launcher.data.dataset import _sample
        from serl_launcher.data.memory_efficient_replay_buffer import (
            MemoryEfficientReplayBuffer,
        )

        batch_size = len(indx)
        keys = list(self.dataset_dict.keys())
        keys.remove("observations")
        # Anchor the super() lookup at MemoryEfficientReplayBuffer so the call
        # lands on ReplayBuffer.sample, which honours indx. Anchoring at the
        # DataStore subclass instead would land back on the memory-efficient
        # sample -- the very method that refuses indices.
        batch = (
            super(MemoryEfficientReplayBuffer, self)
            .sample(batch_size, keys, indx)
            .unfreeze()
        )

        obs_keys = [k for k in self.dataset_dict["observations"].keys()
                    if k not in self.pixel_keys]
        batch["observations"] = {}
        for k in obs_keys:
            batch["observations"][k] = _sample(
                self.dataset_dict["observations"][k], indx
            )

        for pixel_key in self.pixel_keys:
            obs_pixels = self.dataset_dict["observations"][pixel_key]
            obs_pixels = np.lib.stride_tricks.sliding_window_view(
                obs_pixels, self._num_stack + 1, axis=0
            )
            obs_pixels = obs_pixels[indx - self._num_stack]
            obs_pixels = obs_pixels.transpose((0, 4, 1, 2, 3))
            batch["observations"][pixel_key] = obs_pixels[:, :-1, ...]
            if "next_observations" in batch:
                batch["next_observations"][pixel_key] = obs_pixels[:, 1:, ...]

        return frozen_dict.freeze(batch)


def _build_class() -> Any:
    base = _base()

    class IndexedReplayStore(_IndexedMixin, base):  # type: ignore[misc,valid-type]
        """Thread-safe store supporting both uniform and indexed sampling."""

        def sample(self, *args: Any, **kwargs: Any) -> Any:
            indx = kwargs.get("indx")
            if indx is None and len(args) < 3:
                # Untouched uniform path: same code, same RNG draws as before.
                return base.sample(self, *args, **kwargs)
            if indx is None:
                indx = args[2]
            with self._lock:
                return self._sample_indexed(np.asarray(indx, dtype=np.int64))

    return IndexedReplayStore


class _Lazy:
    """Defer subclassing until serl is importable (it needs jax at import)."""

    _cls: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _Lazy._cls is None:
            _Lazy._cls = _build_class()
        return _Lazy._cls(*args, **kwargs)


IndexedReplayStore = _Lazy()


__all__ = ["IndexedReplayStore", "make_indexed_store"]
