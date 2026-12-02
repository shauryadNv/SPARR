"""Augmenting successful episodes without changing the action that was commanded.

The learner's action is the realized residual ``label = effective - base_mean``,
where ``effective`` is the composed, clipped action the robot was sent. Both
augmentations give a step a new base mean and recompute the label against the
same ``effective``, so ``new base_mean + new label == effective`` (to float32
rounding) and the augmented step still describes an action known to succeed:

``offset``
    ``base_mean += d`` and ``label -= d`` for a random ``d``.

``socket_noise``
    Perturb the socket pose the base policy observed, re-run the (recurrent)
    base policy over the episode, and take its new means. Expands the data to
    harder perception settings than the ones collected in.

Labels are not clipped: a recomputed residual may exceed what the residual
actor can output (``action_scale`` bounds it), and is kept as is.

Episodes need ``infos[AUG_SOURCE_KEY]`` on every transition (written by
``demo_export`` and the live collector). Augmented transitions are marked
``infos["data_source"] = "augmented"``; collected ones are ``"collected"``.
"""

from __future__ import annotations

import pickle
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .episode import AUG_SOURCE_KEY
from .observation_spec import ResidualObservationSpec
from .vision_augment import VisionAugmentationError, VisionCopyConfig, augment_frames

KINDS = ("offset", "socket_noise", "vision")
UNITS = ("episode", "transition")

#: Largest |new base_mean + new label - effective| accepted, in normalized units.
COMPOSITION_TOLERANCE = 1e-5


class AugmentationError(ValueError):
    """Raised when an episode cannot be augmented, or the config is unusable."""


def _vector6(value: Any, name: str) -> tuple[float, ...]:
    array = np.asarray(value, np.float64).reshape(-1)
    if array.size == 1:
        array = np.full(6, float(array[0]))
    if array.shape != (6,) or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise AugmentationError(f"{name} must be a non-negative scalar or 6-vector")
    return tuple(float(v) for v in array)


def _check_common(name: str, unit: str, samples_per_source: int) -> None:
    if unit not in UNITS:
        raise AugmentationError(f"{name}.unit must be one of {UNITS}, got {unit!r}")
    if int(samples_per_source) < 1:
        raise AugmentationError(f"{name}.samples_per_source must be >= 1")


@dataclass(frozen=True)
class OffsetAugmentationConfig:
    enabled: bool = False
    #: Per-axis bound on the base-mean offset, normalized action units.
    max_offset: Any = 0.1
    #: True: an independent offset per step. False: one offset per episode.
    per_step: bool = True
    #: Augmented episodes (unit: episode) or transitions (unit: transition)
    #: generated from each successful source episode.
    samples_per_source: int = 4
    unit: str = "episode"

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_offset", _vector6(self.max_offset, "offset.max_offset"))
        _check_common("offset", self.unit, self.samples_per_source)


@dataclass(frozen=True)
class SocketNoiseAugmentationConfig:
    enabled: bool = False
    #: Extra socket-pose noise, +/- half range, sampled once per augmented episode.
    xy_half_range_m: tuple[float, float] = (0.003, 0.003)
    z_half_range_m: float = 0.0
    yaw_half_range_rad: float = 0.0
    #: add: on top of the noise the episode was collected with.
    #: replace: around the exact socket pose, discarding the collected noise.
    mode: str = "add"
    samples_per_source: int = 4
    unit: str = "episode"
    #: Re-running the base policy on the recorded inputs must reproduce the
    #: recorded means to this tolerance, or the episode is not used: a larger
    #: gap means a different checkpoint or observation encoding.
    verify_tolerance: float = 1e-3
    #: Where the re-queried base policy runs.
    device: str = "cpu"

    def __post_init__(self) -> None:
        xy = tuple(float(v) for v in self.xy_half_range_m)
        if len(xy) != 2 or min(xy) < 0:
            raise AugmentationError("socket_noise.xy_half_range_m must be two values >= 0")
        object.__setattr__(self, "xy_half_range_m", xy)
        if self.z_half_range_m < 0 or self.yaw_half_range_rad < 0:
            raise AugmentationError("socket_noise half ranges must be >= 0")
        if self.mode not in {"add", "replace"}:
            raise AugmentationError(
                f"socket_noise.mode must be 'add' or 'replace', got {self.mode!r}"
            )
        _check_common("socket_noise", self.unit, self.samples_per_source)


@dataclass(frozen=True)
class AugmentationConfig:
    """``residual.augmentation`` in phase2_live.yaml."""

    offset: OffsetAugmentationConfig = field(default_factory=OffsetAugmentationConfig)
    #: Copies of whole episodes with augmented camera images (labels unchanged).
    vision: VisionCopyConfig = field(default_factory=VisionCopyConfig)
    socket_noise: SocketNoiseAugmentationConfig = field(
        default_factory=SocketNoiseAugmentationConfig
    )
    #: Share of every training batch drawn from augmented data, taken out of
    #: the demonstration share. Until the augmented buffer can supply it, the
    #: demonstrations do.
    batch_fraction: float = 0.25
    buffer_capacity: int = 100_000
    #: Stop generating after this many augmented transitions; 0 never stops.
    max_transitions: int = 0
    #: Write augmented episodes to <checkpoint-dir>/augmented/*.pkl.
    save: bool = True
    #: Transitions per saved file.
    save_every: int = 2000
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < float(self.batch_fraction) < 1.0:
            raise AugmentationError("augmentation.batch_fraction must be in (0, 1)")
        if int(self.buffer_capacity) < 1:
            raise AugmentationError("augmentation.buffer_capacity must be positive")
        if int(self.max_transitions) < 0 or int(self.save_every) < 1:
            raise AugmentationError(
                "augmentation.max_transitions must be >= 0 and save_every >= 1"
            )

    @property
    def enabled(self) -> bool:
        return self.offset.enabled or self.socket_noise.enabled or self.vision.enabled

    @property
    def relabels(self) -> bool:
        """Whether an enabled augmentation changes the base/residual split."""
        return self.offset.enabled or self.socket_noise.enabled

    @classmethod
    def from_mapping(cls, data: Any) -> "AugmentationConfig":
        data = dict(data or {})
        sections = {
            "offset": OffsetAugmentationConfig,
            "socket_noise": SocketNoiseAugmentationConfig,
        }
        kwargs: dict[str, Any] = {}
        try:
            kwargs["vision"] = VisionCopyConfig.from_mapping(data.pop("vision", None))
        except VisionAugmentationError as exc:
            raise AugmentationError(str(exc)) from exc
        for name, section in sections.items():
            values = dict(data.pop(name, None) or {})
            unknown = set(values) - set(section.__dataclass_fields__)
            if unknown:
                raise AugmentationError(
                    f"unknown key(s) under 'augmentation.{name}': {sorted(unknown)}"
                )
            if "xy_half_range_m" in values:
                values["xy_half_range_m"] = tuple(values["xy_half_range_m"])
            kwargs[name] = section(**values)
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise AugmentationError(f"unknown key(s) under 'augmentation': {sorted(unknown)}")
        return cls(**kwargs, **data)

    def validate_for(self, spec: ResidualObservationSpec) -> None:
        if self.offset.enabled and not spec.base_mean:
            raise AugmentationError(
                "the offset augmentation needs the base_mean state term: with it "
                "off the residual never sees the base action being offset"
            )

    def describe(self) -> str:
        parts = []
        if self.offset.enabled:
            o = self.offset
            parts.append(
                f"offset (max {max(o.max_offset):g}, "
                f"{'per step' if o.per_step else 'per episode'}, "
                f"{o.samples_per_source} {o.unit}(s)/source)"
            )
        if self.socket_noise.enabled:
            s = self.socket_noise
            parts.append(
                f"socket_noise ({s.mode} xy +/-{s.xy_half_range_m[0] * 1e3:g}/"
                f"{s.xy_half_range_m[1] * 1e3:g} mm, "
                f"{s.samples_per_source} {s.unit}(s)/source)"
            )
        if self.vision.enabled:
            v = self.vision
            parts.append(
                f"vision ({v.params.describe()}, "
                f"{'per episode' if v.per_episode else 'per frame'}, "
                f"{v.samples_per_source} {v.unit}(s)/source)"
            )
        return (
            "augmentation: " + "; ".join(parts)
            + f" | {self.batch_fraction:.0%} of each batch"
            if parts
            else "augmentation: off"
        )


# -- episodes ------------------------------------------------------------


def _source(transition: dict[str, Any]) -> dict[str, Any]:
    try:
        return transition["infos"][AUG_SOURCE_KEY]
    except (KeyError, TypeError):
        raise AugmentationError(
            "transition has no augmentation source fields; re-export the "
            "demonstrations with this version of sparr_phase2_make_demos"
        ) from None


def split_success_episodes(
    transitions: Sequence[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], int]:
    """Successful, augmentable episodes in a flat transition list.

    Returns ``(episodes, skipped)``; ``skipped`` counts successful episodes
    without source fields.
    """
    episodes: list[list[dict[str, Any]]] = []
    skipped = 0
    current: list[dict[str, Any]] = []
    for transition in transitions:
        current.append(transition)
        if not bool(transition.get("dones", False)):
            continue
        if is_success(current):
            if all(AUG_SOURCE_KEY in (t.get("infos") or {}) for t in current):
                episodes.append(current)
            else:
                skipped += 1
        current = []
    return episodes, skipped


def is_success(episode: Sequence[dict[str, Any]]) -> bool:
    return bool(episode) and float(episode[-1].get("rewards", 0.0)) > 0.0


def episode_means(episode: Sequence[dict[str, Any]]) -> np.ndarray:
    """The recorded base mean of each observation: ``len(episode) + 1`` rows."""
    means = [_source(t)["base_mean"] for t in episode]
    means.append(_source(episode[-1])["next_base_mean"])
    return np.asarray(means, np.float64)


def rebase(
    episode: Sequence[dict[str, Any]],
    new_means: np.ndarray,
    spec: ResidualObservationSpec,
    *,
    augmentation: dict[str, Any],
    source_updates: Optional[Sequence[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """``episode`` with each observation's base mean replaced by ``new_means``.

    Each label becomes ``effective - new mean``, so the composed action is
    unchanged. ``new_means`` has one row per observation (``len(episode) + 1``).
    A terminal next_observation whose mean was carried forward keeps carrying
    the new one, as the recording convention does. ``source_updates`` (one per
    transition) are merged into the copied source fields.
    """
    count = len(episode)
    means = np.array(new_means, np.float64, copy=True)
    if means.shape != (count + 1, 6) or not np.all(np.isfinite(means)):
        raise AugmentationError(
            f"expected {count + 1} finite base means, got {means.shape}"
        )
    if _source(episode[-1]).get("next_mean_carried", False):
        means[-1] = means[-2]
    means32 = means.astype(np.float32)
    slot = spec.slices().get("base_mean")

    out: list[dict[str, Any]] = []
    for index, transition in enumerate(episode):
        source = dict(_source(transition))
        effective = np.asarray(source["effective_action"], np.float64)
        label = (effective - means32[index].astype(np.float64)).astype(np.float32)
        composed = means32[index].astype(np.float64) + label.astype(np.float64)
        error = float(np.max(np.abs(composed - effective)))
        if error > COMPOSITION_TOLERANCE:
            raise AugmentationError(
                f"composed action drifted by {error:.3g} at step {index}"
            )
        observation = dict(transition["observations"])
        next_observation = dict(transition["next_observations"])
        if slot is not None:
            for target, row in ((observation, index), (next_observation, index + 1)):
                state = np.array(target["state"], np.float32, copy=True)
                state[0, slot] = means32[row]
                target["state"] = state
        source["base_mean"] = means32[index]
        source["next_base_mean"] = means32[index + 1]
        if source_updates is not None:
            source.update(source_updates[index])
        infos = dict(transition.get("infos") or {})
        infos[AUG_SOURCE_KEY] = source
        infos["data_source"] = "augmented"
        infos["augmentation"] = dict(augmentation)
        out.append(
            {
                **transition,
                "observations": observation,
                "next_observations": next_observation,
                "actions": label,
                "infos": infos,
            }
        )
    return out


def offset_augment(
    episode: Sequence[dict[str, Any]],
    spec: ResidualObservationSpec,
    config: OffsetAugmentationConfig,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Shift the base means by a random offset; the labels absorb it."""
    bound = np.asarray(config.max_offset, np.float64)
    rows = len(episode) + 1
    if config.per_step:
        offsets = rng.uniform(-bound, bound, size=(rows, 6))
    else:
        offsets = np.repeat(rng.uniform(-bound, bound, size=(1, 6)), rows, axis=0)
    return rebase(
        episode,
        episode_means(episode) + offsets,
        spec,
        augmentation={
            "kind": "offset",
            "max_offset": list(config.max_offset),
            "per_step": bool(config.per_step),
        },
    )


class BasePolicyOracle:
    """The base policy, re-run offline over a recorded episode's inputs."""

    def __init__(self, runtime: Any, observation_config: Any) -> None:
        self._runtime = runtime
        self._observation_config = observation_config
        self._lock = threading.Lock()

    @classmethod
    def load(cls, phase1_config: str | Path, *, device: str = "cpu") -> "BasePolicyOracle":
        """Load the checkpoint named in phase1_live.yaml, as the collector does."""
        from sparr_phase1_collection.configuration import CollectionConfig
        from sparr_phase1_collection.observations import ObservationConfig
        from sparr_phase1_collection.provenance import resolve_artifact_path
        from sparr_phase1_collection.rsl_rl_runtime import load_rsl_rl_policy

        config_path = Path(phase1_config).expanduser().resolve()
        policy = CollectionConfig.load(config_path).policy
        paths = {
            name: resolve_artifact_path(value or "", config_path=config_path)
            for name, value in (
                ("checkpoint", policy.checkpoint),
                ("agent_yaml", policy.agent_yaml),
                ("env_yaml", policy.env_yaml),
            )
        }
        if device == "cpu":
            import torch

            # Leave the CPU to the learner's data pipeline.
            torch.set_num_threads(1)
        runtime = load_rsl_rl_policy(
            paths["checkpoint"],
            agent_yaml=paths["agent_yaml"],
            env_yaml=paths["env_yaml"],
            device=device,
        )
        return cls(runtime, ObservationConfig.from_policy_spec(runtime.spec))

    def encode(self, flange_pose: np.ndarray, socket_root: np.ndarray) -> np.ndarray:
        from sparr_phase1_collection.observations import encode_phase1_observation
        from sparr_phase1_collection.pose_math import Pose

        return encode_phase1_observation(
            Pose.from_vector(flange_pose),
            Pose.from_vector(socket_root),
            self._observation_config,
        )

    def means(self, inputs: np.ndarray) -> np.ndarray:
        """Raw means for consecutive inputs, from a freshly reset policy."""
        with self._lock:
            self._runtime.reset()
            return np.asarray(
                [self._runtime.sample_once(np.asarray(x, np.float32)).raw_mean
                 for x in inputs],
                np.float64,
            )


def _sources_by_observation(episode: Sequence[dict[str, Any]], name: str) -> np.ndarray:
    values = [_source(t)[name] for t in episode]
    values.append(_source(episode[-1])[f"next_{name}"])
    return np.asarray(values, np.float64)


def verify_against_recording(
    episode: Sequence[dict[str, Any]], oracle: BasePolicyOracle, tolerance: float
) -> float:
    """Re-run the base policy on the recorded inputs; raise if it disagrees.

    Returns the largest mean error. The terminal observation is left out: its
    recorded mean may be carried forward rather than computed.
    """
    flange = _sources_by_observation(episode, "flange_pose")
    socket = _sources_by_observation(episode, "socket_root_policy")
    recorded_inputs = _sources_by_observation(episode, "policy_input")
    encoded = np.asarray([oracle.encode(f, s) for f, s in zip(flange, socket)])
    input_error = float(np.max(np.abs(encoded - recorded_inputs)))
    if input_error > 1e-4:
        raise AugmentationError(
            f"re-encoding the recorded poses differs from the recorded policy "
            f"input by {input_error:.3g}: the base policy's observation "
            "encoding does not match the one the data was collected with"
        )
    means = oracle.means(recorded_inputs[:-1])
    error = float(np.max(np.abs(means - episode_means(episode)[:-1])))
    if error > tolerance:
        raise AugmentationError(
            f"re-running the base policy differs from the recorded means by "
            f"{error:.3g} (> {tolerance:g}): this is not the checkpoint the "
            "episode was collected with"
        )
    return error


def socket_noise_augment(
    episode: Sequence[dict[str, Any]],
    spec: ResidualObservationSpec,
    config: SocketNoiseAugmentationConfig,
    oracle: BasePolicyOracle,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Re-query the base policy with a noisier socket pose; labels keep the action."""
    from sparr_phase1_collection.trial_state_machine import (
        SampledPoseOffset,
        _offset_pose,
    )
    from sparr_phase1_collection.pose_math import Pose

    offset = SampledPoseOffset(
        x_m=float(rng.uniform(-config.xy_half_range_m[0], config.xy_half_range_m[0])),
        y_m=float(rng.uniform(-config.xy_half_range_m[1], config.xy_half_range_m[1])),
        z_m=float(rng.uniform(-config.z_half_range_m, config.z_half_range_m)),
        roll_rad=0.0,
        pitch_rad=0.0,
        yaw_rad=float(rng.uniform(-config.yaw_half_range_rad, config.yaw_half_range_rad)),
    )
    base_field = "socket_root_policy" if config.mode == "add" else "socket_root_exact"
    flange = _sources_by_observation(episode, "flange_pose")
    sockets = _sources_by_observation(episode, base_field)
    noisy = np.asarray(
        [_offset_pose(Pose.from_vector(s), offset).as_vector() for s in sockets]
    )
    inputs = np.asarray(
        [oracle.encode(f, s) for f, s in zip(flange, noisy)], np.float32
    )
    means = oracle.means(inputs)
    updates = [
        {
            "policy_input": inputs[i],
            "next_policy_input": inputs[i + 1],
            "socket_root_policy": noisy[i],
            "next_socket_root_policy": noisy[i + 1],
        }
        for i in range(len(episode))
    ]
    return rebase(
        episode,
        means,
        spec,
        augmentation={
            "kind": "socket_noise",
            "mode": config.mode,
            "socket_offset_xyz_yaw": [offset.x_m, offset.y_m, offset.z_m, offset.yaw_rad],
        },
        source_updates=updates,
    )


def vision_augment(
    episode: Sequence[dict[str, Any]],
    image_keys: Sequence[str],
    config: VisionCopyConfig,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """``episode`` with every camera frame augmented; actions and rewards unchanged.

    Each frame is transformed once, so a transition's next image is still the
    following transition's image.
    """
    frames: dict[str, list[np.ndarray]] = {}
    for key in image_keys:
        sequence = [t["observations"][key] for t in episode]
        sequence.append(episode[-1]["next_observations"][key])
        frames[key] = augment_frames(sequence, config.params, rng, per_episode=config.per_episode)
    out: list[dict[str, Any]] = []
    for index, transition in enumerate(episode):
        observation = dict(transition["observations"])
        next_observation = dict(transition["next_observations"])
        for key in image_keys:
            observation[key] = frames[key][index]
            next_observation[key] = frames[key][index + 1]
        infos = dict(transition.get("infos") or {})
        infos["data_source"] = "augmented"
        infos["augmentation"] = {"kind": "vision", "ops": config.params.describe(),
                                 "per_episode": bool(config.per_episode)}
        out.append({**transition, "observations": observation,
                    "next_observations": next_observation, "infos": infos})
    return out


def as_unit(
    augmented: list[dict[str, Any]], unit: str, rng: np.random.Generator
) -> list[dict[str, Any]]:
    """The whole augmented episode, or one random transition of it.

    A lone transition is marked ``dones`` so the replay buffer stores its
    image pair; ``masks`` (bootstrapping) is left as it was.
    """
    if unit == "episode":
        return augmented
    pick = augmented[int(rng.integers(len(augmented)))]
    return [{**pick, "dones": True}]


class Augmenter:
    """Generates augmented episodes from successful source episodes."""

    def __init__(
        self,
        config: AugmentationConfig,
        spec: ResidualObservationSpec,
        *,
        oracle: Optional[BasePolicyOracle] = None,
        seed: Optional[int] = None,
    ) -> None:
        config.validate_for(spec)
        if config.socket_noise.enabled and oracle is None:
            raise AugmentationError("the socket_noise augmentation needs the base policy")
        self.config = config
        self.spec = spec
        self.oracle = oracle
        self.rng = np.random.default_rng(config.seed if seed is None else seed)

    def generate(
        self, episode: Sequence[dict[str, Any]], kind: str, *, unit: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """One augmented unit (episode or transition) of one source episode."""
        section = getattr(self.config, kind)
        if kind == "offset":
            augmented = offset_augment(episode, self.spec, section, self.rng)
        elif kind == "socket_noise":
            augmented = socket_noise_augment(
                episode, self.spec, section, self.oracle, self.rng
            )
        elif kind == "vision":
            augmented = vision_augment(episode, self.spec.image_keys, section, self.rng)
        else:
            raise AugmentationError(f"unknown augmentation {kind!r}")
        return as_unit(augmented, unit or section.unit, self.rng)

    def check_source(self, episode: Sequence[dict[str, Any]]) -> None:
        """Raise if the enabled augmentations cannot use this episode."""
        if self.config.socket_noise.enabled:
            verify_against_recording(
                episode, self.oracle, self.config.socket_noise.verify_tolerance
            )

    def from_source(self, episode: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Every enabled augmentation, ``samples_per_source`` units each."""
        self.check_source(episode)
        out: list[list[dict[str, Any]]] = []
        for kind in KINDS:
            section = getattr(self.config, kind)
            if section.enabled:
                out.extend(
                    self.generate(episode, kind) for _ in range(section.samples_per_source)
                )
        return out


class AugmentedWriter:
    """Saves augmented transitions as demo-format pickles, ``save_every`` per file."""

    def __init__(self, directory: Path, save_every: int) -> None:
        self.directory = Path(directory)
        self.save_every = int(save_every)
        self._pending: list[dict[str, Any]] = []
        self._files = (
            len(list(self.directory.glob("augmented_*.pkl"))) if self.directory.is_dir() else 0
        )
        self.saved = 0
        #: The most recently written file, if any.
        self.last_path: Optional[Path] = None

    def add(self, transitions: Sequence[dict[str, Any]]) -> None:
        self._pending.extend(transitions)
        if len(self._pending) >= self.save_every:
            self.flush()

    def flush(self) -> Optional[Path]:
        if not self._pending:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"augmented_{self._files:04d}.pkl"
        staging = path.with_suffix(".pkl.partial")
        with staging.open("wb") as handle:
            pickle.dump(self._pending, handle, protocol=4)
        staging.replace(path)
        self._files += 1
        self.saved += len(self._pending)
        self._pending = []
        self.last_path = path
        return path


@dataclass
class AugmentationStats:
    sources: int = 0
    rejected: int = 0
    episodes: int = 0
    transitions: int = 0
    last_error: str = ""


class AugmentationWorker:
    """Background thread: augments each successful source episode as it arrives.

    Sources are the demonstrations (at startup) and every successful online
    episode; augmented units go into ``store`` (the learner's third buffer)
    and, if ``writer`` is set, to disk.
    """

    def __init__(
        self,
        augmenter: Augmenter,
        insert: Callable[[list[dict[str, Any]]], None],
        *,
        writer: Optional[AugmentedWriter] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.augmenter = augmenter
        self._insert = insert
        self.writer = writer
        self._log = log
        self._queue: "queue.Queue[tuple[list[dict[str, Any]], str]]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.stats = AugmentationStats()

    def add_source(self, episode: Sequence[dict[str, Any]], origin: str) -> bool:
        """Queue one episode; non-successful ones are ignored. Thread-safe."""
        if not is_success(episode):
            return False
        self._queue.put((list(episode), origin))
        return True

    def add_sources(self, transitions: Sequence[dict[str, Any]], origin: str) -> int:
        episodes, skipped = split_success_episodes(transitions)
        if skipped:
            self._log(
                f"augmentation: {skipped} successful {origin} episode(s) lack "
                "source fields and are not augmented; re-export them with this "
                "version of sparr_phase2_make_demos"
            )
        for episode in episodes:
            self.add_source(episode, origin)
        return len(episodes)

    @property
    def capped(self) -> bool:
        cap = self.augmenter.config.max_transitions
        return bool(cap) and self.stats.transitions >= cap

    def process_one(self, timeout_s: float = 0.0) -> bool:
        """Augment one queued source. Returns False if the queue was empty."""
        try:
            episode, origin = self._queue.get(timeout=timeout_s) if timeout_s else self._queue.get_nowait()
        except queue.Empty:
            return False
        if self.capped:
            return True
        self.stats.sources += 1
        try:
            units = self.augmenter.from_source(episode)
        except AugmentationError as exc:
            self.stats.rejected += 1
            self.stats.last_error = str(exc)
            self._log(f"augmentation: {origin} episode not augmented: {exc}")
            return True
        for unit in units:
            self._insert(unit)
            self.stats.episodes += 1
            self.stats.transitions += len(unit)
            if self.writer is not None:
                self.writer.add(unit)
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.process_one(timeout_s=0.5)
            except Exception as exc:  # noqa: BLE001 - never take the learner down
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                self._log(f"augmentation worker error: {self.stats.last_error}")
                time.sleep(1.0)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="augmentation", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 10.0) -> Optional[Path]:
        """Stop the thread and write what is pending. Returns the last file written."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        if self.writer is None:
            return None
        self.writer.flush()
        return self.writer.last_path

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def describe(self) -> str:
        s = self.stats
        return (
            f"augmented {s.transitions} transitions in {s.episodes} unit(s) from "
            f"{s.sources} source(s), {s.rejected} rejected, {self.pending} queued"
        )


class EpisodeTap:
    """A data store that forwards to ``store`` and hands finished episodes on.

    Registered with the transport in place of the online store, so successful
    live episodes reach the augmentation worker with their ``infos`` intact
    (the replay buffer itself drops them).
    """

    def __init__(self, store: Any, on_episode: Callable[[list[dict[str, Any]]], Any]) -> None:
        self._store = store
        self._on_episode = on_episode
        self._current: list[dict[str, Any]] = []

    def insert(self, data: Any) -> None:
        self._store.insert(data)
        self._current.append(data)
        if bool(data.get("dones", False)):
            episode, self._current = self._current, []
            self._on_episode(episode)

    def batch_insert(self, batch: Sequence[Any]) -> None:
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
