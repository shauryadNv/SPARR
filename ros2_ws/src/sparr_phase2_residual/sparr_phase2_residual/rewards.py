"""Optional per-step reward terms added to the sparse success reward.

The learner's reward is 1 on the terminal transition of a successful episode
and 0 otherwise. ``reward_shaping`` in phase2_live.yaml adds penalties, each
with its own weight (0 = off):

``force``             contact force/torque above a free threshold, as a
                      normalized squared hinge on the wrench the step led to:
                      ``max(0, |F| - threshold) / scale`` squared (torque alike).
``action_magnitude``  size of the composed, clipped action actually commanded
                      (base + residual): ``mean(a**2)``.
``action_rate``       change of that action from the previous step:
                      ``mean((a_t - a_{t-1})**2)``. Punishes the step-to-step
                      chatter seen at the rim.
``eef_velocity``      flange travel over the step, mm: ``|p_{t+1} - p_t|**2``.
``eef_acceleration``  flange jerkiness, mm: ``|p_{t+1} - 2 p_t + p_{t-1}|**2``.
                      Unlike velocity it does not punish steady motion.

Shaping happens in the learner as transitions arrive (demos, live episodes,
offline replay, augmented data), from the fields every transition carries in
``infos[aug_source]``, so changing a weight needs no re-export or re-collection.
The terminal success reward is never removed: the total penalty per step is
capped at ``max_penalty_per_step`` (< 1), so a success still nets a positive
reward and a failure a non-positive one.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, fields
from typing import Any, Iterable, Mapping, Optional

import numpy as np

from .episode import AUG_SOURCE_KEY

TERMS = ("force", "torque", "action_magnitude", "action_rate", "eef_velocity", "eef_acceleration")


class RewardShapingError(ValueError):
    """Raised when the reward shaping config is unusable."""


@dataclass(frozen=True)
class RewardShapingConfig:
    """``reward_shaping`` in phase2_live.yaml. Every weight 0 = off."""

    force_weight: float = 0.0
    #: Contact force (N) below which there is no penalty, and the excess that
    #: counts as 1.
    force_threshold_n: float = 20.0
    force_scale_n: float = 50.0
    torque_weight: float = 0.0
    torque_threshold_nm: float = 2.0
    torque_scale_nm: float = 5.0
    action_magnitude_weight: float = 0.0
    action_rate_weight: float = 0.0
    eef_velocity_weight: float = 0.0
    eef_acceleration_weight: float = 0.0
    #: Cap on the summed penalty of one step. Must stay below the success reward.
    max_penalty_per_step: float = 0.5

    def __post_init__(self) -> None:
        for f in fields(self):
            value = float(getattr(self, f.name))
            if not np.isfinite(value) or value < 0:
                raise RewardShapingError(f"reward_shaping.{f.name} must be >= 0, got {value}")
        for name in ("force_scale_n", "torque_scale_nm"):
            if float(getattr(self, name)) <= 0:
                raise RewardShapingError(f"reward_shaping.{name} must be positive")
        if not 0 < float(self.max_penalty_per_step) < 1:
            raise RewardShapingError(
                "reward_shaping.max_penalty_per_step must be in (0, 1) so a success "
                "still earns a positive reward"
            )

    @classmethod
    def from_mapping(cls, data: Any) -> "RewardShapingConfig":
        values = dict(data or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise RewardShapingError(f"unknown key(s) under 'reward_shaping': {sorted(unknown)}")
        return cls(**values)

    @property
    def weights(self) -> dict[str, float]:
        return {
            "force": self.force_weight,
            "torque": self.torque_weight,
            "action_magnitude": self.action_magnitude_weight,
            "action_rate": self.action_rate_weight,
            "eef_velocity": self.eef_velocity_weight,
            "eef_acceleration": self.eef_acceleration_weight,
        }

    @property
    def enabled(self) -> bool:
        return any(w > 0 for w in self.weights.values())

    def describe(self) -> str:
        on = [f"{k} x{w:g}" for k, w in self.weights.items() if w > 0]
        return "reward shaping: " + (", ".join(on) if on else "off")


def _hinge(value: float, threshold: float, scale: float) -> float:
    return (max(0.0, value - threshold) / scale) ** 2


def penalty_terms(source: Mapping[str, Any], config: RewardShapingConfig) -> dict[str, float]:
    """Unweighted penalty of each enabled term; a term whose fields are missing is absent."""
    weights = config.weights
    out: dict[str, float] = {}

    def vec(name: str) -> Optional[np.ndarray]:
        value = source.get(name)
        if value is None:
            return None
        array = np.asarray(value, np.float64).reshape(-1)
        return array if np.all(np.isfinite(array)) else None

    wrench = vec("next_wrench")
    if wrench is not None and wrench.size == 6:
        if weights["force"] > 0:
            out["force"] = _hinge(float(np.linalg.norm(wrench[:3])),
                                  config.force_threshold_n, config.force_scale_n)
        if weights["torque"] > 0:
            out["torque"] = _hinge(float(np.linalg.norm(wrench[3:])),
                                   config.torque_threshold_nm, config.torque_scale_nm)
    action = vec("effective_action")
    if action is not None:
        if weights["action_magnitude"] > 0:
            out["action_magnitude"] = float(np.mean(action ** 2))
        previous = vec("prev_effective_action")
        if weights["action_rate"] > 0 and previous is not None:
            out["action_rate"] = float(np.mean((action - previous) ** 2))
    now, nxt, prev = vec("flange_pose"), vec("next_flange_pose"), vec("prev_flange_pose")
    if now is not None and nxt is not None:
        step_mm = 1e3 * (nxt[:3] - now[:3])
        if weights["eef_velocity"] > 0:
            out["eef_velocity"] = float(step_mm @ step_mm)
        if weights["eef_acceleration"] > 0 and prev is not None:
            accel_mm = 1e3 * (nxt[:3] - 2.0 * now[:3] + prev[:3])
            out["eef_acceleration"] = float(accel_mm @ accel_mm)
    return out


@dataclass
class ShapingStats:
    """Sums since the last :meth:`RewardShaper.drain_stats`, for TensorBoard."""

    transitions: int = 0
    missing: int = 0
    sums: dict[str, float] = field(default_factory=dict)
    total: float = 0.0


class RewardShaper:
    """Applies the configured penalties to transitions. Thread-safe."""

    def __init__(self, config: RewardShapingConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stats = ShapingStats()

    def shape(self, transition: dict[str, Any]) -> dict[str, Any]:
        """A copy of ``transition`` with the shaped reward; the original is untouched."""
        infos = transition.get("infos") or {}
        source = infos.get(AUG_SOURCE_KEY)
        terms = penalty_terms(source, self.config) if source is not None else {}
        weights = self.config.weights
        expected = {k for k, w in weights.items() if w > 0}
        penalty = min(
            sum(weights[k] * v for k, v in terms.items()), self.config.max_penalty_per_step
        )
        with self._lock:
            self._stats.transitions += 1
            self._stats.missing += int(bool(expected - set(terms)))
            for k, v in terms.items():
                self._stats.sums[k] = self._stats.sums.get(k, 0.0) + weights[k] * v
            self._stats.total += penalty
        base = float(transition["rewards"])
        return {
            **transition,
            "rewards": base - penalty,
            "infos": {**infos, "reward_unshaped": base,
                      "reward_terms": {k: weights[k] * v for k, v in terms.items()}},
        }

    def shape_all(self, transitions: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.shape(t) for t in transitions]

    def drain_stats(self) -> dict[str, float]:
        """Mean weighted penalty per transition, per term, since the last call."""
        with self._lock:
            stats, self._stats = self._stats, ShapingStats()
        n = max(stats.transitions, 1)
        out = {f"reward/{k}": v / n for k, v in stats.sums.items()}
        if stats.transitions:
            out["reward/penalty_total"] = stats.total / n
            out["reward/missing_fields_fraction"] = stats.missing / n
        return out


class ShapingStore:
    """A data store that shapes each transition before forwarding it."""

    def __init__(self, store: Any, shaper: RewardShaper) -> None:
        self._store = store
        self._shaper = shaper

    def insert(self, data: Any) -> None:
        self._store.insert(self._shaper.shape(data))

    def batch_insert(self, batch: Any) -> None:
        for data in batch:
            self.insert(data)

    def __len__(self) -> int:
        return len(self._store)

    def latest_data_id(self) -> Any:
        return self._store.latest_data_id()

    def get_latest_data(self, from_id: Any) -> Any:
        return self._store.get_latest_data(from_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)
