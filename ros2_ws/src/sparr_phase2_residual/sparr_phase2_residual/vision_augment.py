"""Image augmentations for the residual's (and the base-finetune critic's) cameras.

Two uses:

* **Online** (``vision_augmentation`` in phase2_live.yaml): applied to every
  training batch in the learner, observations and next observations drawn
  independently, as DrQ/RAD do. Replaces serl's built-in 4-pixel random crop.
* **Offline** (``residual.augmentation.vision``): augmented copies of whole
  demonstration episodes, from ``session.sh augment --kinds vision`` or the
  learner's background augmenter. Each copy can use one set of parameters for
  the whole episode, as a lighting or camera-mount change would.

Operations, each off at 0:

``shift_px``          random translation by up to N pixels (edge-padded crop).
                      The most effective augmentation for sample-efficient
                      visual RL (DrQ, RAD); on by default with 4, as before.
``brightness``        scale intensity by U(1-b, 1+b).
``contrast``          scale deviation from the mean gray level by U(1-c, 1+c).
``saturation``        scale deviation from per-pixel gray by U(1-s, 1+s).
``hue``               rotate hue by up to ``hue`` of a full turn (YIQ).
``noise_std``         additive Gaussian noise, in 0-255 units.
``cutout_prob``       chance of filling a random square (side ``cutout_frac``
                      of the image) with a random colour.

Photometric operations make the policy robust to lighting changes; the
literature finds them weaker than shifts for sample efficiency, so they are
applied with probability ``photometric_prob``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Optional, Sequence

import numpy as np

#: RGB -> YIQ and back, for hue rotation.
_TO_YIQ = np.array(
    [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], np.float32
)
_FROM_YIQ = np.linalg.inv(_TO_YIQ).astype(np.float32)
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


class VisionAugmentationError(ValueError):
    """Raised when a vision augmentation config is unusable."""


@dataclass(frozen=True)
class ImageAugmentParams:
    shift_px: int = 4
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue: float = 0.0
    noise_std: float = 0.0
    cutout_prob: float = 0.0
    cutout_frac: float = 0.25
    photometric_prob: float = 1.0

    def __post_init__(self) -> None:
        if int(self.shift_px) < 0:
            raise VisionAugmentationError("shift_px must be >= 0")
        for name in ("brightness", "contrast", "saturation"):
            if not 0.0 <= float(getattr(self, name)) < 1.0:
                raise VisionAugmentationError(f"{name} must be in [0, 1)")
        if not 0.0 <= float(self.hue) <= 0.5:
            raise VisionAugmentationError("hue must be in [0, 0.5] (fraction of a turn)")
        if float(self.noise_std) < 0:
            raise VisionAugmentationError("noise_std must be >= 0")
        for name in ("cutout_prob", "photometric_prob"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise VisionAugmentationError(f"{name} must be in [0, 1]")
        if not 0.0 < float(self.cutout_frac) < 1.0:
            raise VisionAugmentationError("cutout_frac must be in (0, 1)")

    @property
    def photometric(self) -> bool:
        return bool(self.brightness or self.contrast or self.saturation or self.hue
                    or self.noise_std)

    def describe(self) -> str:
        on = [f"{f.name}={getattr(self, f.name):g}" for f in fields(ImageAugmentParams)
              if f.name not in {"cutout_frac", "photometric_prob"} and getattr(self, f.name)]
        if self.photometric and self.photometric_prob < 1:
            on.append(f"photometric_prob={self.photometric_prob:g}")
        return ", ".join(on) or "none"


_PARAM_NAMES = {f.name for f in fields(ImageAugmentParams)}


def _params_from(values: dict[str, Any], default: ImageAugmentParams) -> ImageAugmentParams:
    """``default`` with the operations named in ``values`` (removed from it) replaced."""
    picked = {k: values.pop(k) for k in list(values) if k in _PARAM_NAMES}
    return replace(default, **picked)


@dataclass(frozen=True)
class OnlineVisionAugmentation:
    """``vision_augmentation`` in phase2_live.yaml (learner batches)."""

    enabled: bool = False
    params: ImageAugmentParams = ImageAugmentParams()

    @classmethod
    def from_mapping(cls, data: Any) -> "OnlineVisionAugmentation":
        values = dict(data or {})
        enabled = bool(values.pop("enabled", False))
        params = _params_from(values, ImageAugmentParams())
        if values:
            raise VisionAugmentationError(
                f"unknown key(s) under 'vision_augmentation': {sorted(values)}"
            )
        return cls(enabled=enabled, params=params)

    def describe(self) -> str:
        return ("online vision augmentation: " + self.params.describe()) if self.enabled \
            else "online vision augmentation: serl default (4 px random shift)"


@dataclass(frozen=True)
class VisionCopyConfig:
    """``residual.augmentation.vision``: augmented copies of demo episodes."""

    enabled: bool = False
    samples_per_source: int = 2
    unit: str = "episode"
    #: One parameter draw per episode (a consistent lighting/camera change)
    #: rather than per frame.
    per_episode: bool = True
    params: ImageAugmentParams = ImageAugmentParams(brightness=0.2, contrast=0.2,
                                                    saturation=0.2, hue=0.02)

    def __post_init__(self) -> None:
        if int(self.samples_per_source) < 1:
            raise VisionAugmentationError("vision.samples_per_source must be >= 1")
        if self.unit not in ("episode", "transition"):
            raise VisionAugmentationError("vision.unit must be 'episode' or 'transition'")

    @classmethod
    def from_mapping(cls, data: Any) -> "VisionCopyConfig":
        values = dict(data or {})
        own = {k: values.pop(k) for k in ("enabled", "samples_per_source", "unit", "per_episode")
               if k in values}
        params = _params_from(values, cls.params)
        if values:
            raise VisionAugmentationError(
                f"unknown key(s) under 'augmentation.vision': {sorted(values)}"
            )
        return cls(**own, params=params)


# -- the operations, on float32 images (N, H, W, 3), for numpy or jax.numpy --


def photometric(images: Any, factors: dict[str, Any], xp: Any) -> Any:
    """Apply per-image photometric parameters; each factor has shape (N,)."""
    out = images
    if "brightness" in factors:
        out = out * factors["brightness"][:, None, None, None]
    if "contrast" in factors:
        mean = xp.mean(out @ xp.asarray(_LUMA), axis=(1, 2))[:, None, None, None]
        out = (out - mean) * factors["contrast"][:, None, None, None] + mean
    if "saturation" in factors:
        gray = (out @ xp.asarray(_LUMA))[..., None]
        out = (out - gray) * factors["saturation"][:, None, None, None] + gray
    if "hue" in factors:
        angle = factors["hue"] * 2.0 * np.pi
        cos, sin = xp.cos(angle), xp.sin(angle)
        zero, one = xp.zeros_like(cos), xp.ones_like(cos)
        rotation = xp.stack([
            xp.stack([one, zero, zero], -1),
            xp.stack([zero, cos, -sin], -1),
            xp.stack([zero, sin, cos], -1),
        ], -2)  # (N, 3, 3) acting on YIQ
        to_yiq, from_yiq = xp.asarray(_TO_YIQ), xp.asarray(_FROM_YIQ)
        transform = xp.einsum("ij,njk,kl->nil", from_yiq, rotation, to_yiq)
        out = xp.einsum("nhwc,ndc->nhwd", out, transform)
    if "noise" in factors:
        out = out + factors["noise"]
    if "cutout_mask" in factors:
        mask = factors["cutout_mask"][..., None]
        out = out * (1.0 - mask) + factors["cutout_color"][:, None, None, :] * mask
    return xp.clip(out, 0.0, 255.0)


def _cutout_mask(xp: Any, cy: Any, cx: Any, half: int, on: Any, height: int, width: int) -> Any:
    rows = xp.arange(height)[None, :, None]
    cols = xp.arange(width)[None, None, :]
    inside = (xp.abs(rows - cy[:, None, None]) <= half) & (xp.abs(cols - cx[:, None, None]) <= half)
    return (inside & on[:, None, None]).astype(xp.float32)


# -- numpy (offline) ---------------------------------------------------------


def sample_numpy_factors(
    rng: np.random.Generator, n: int, height: int, width: int, params: ImageAugmentParams,
    *, apply: Optional[np.ndarray] = None, scalars_from: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Per-image parameters for :func:`photometric`, and shift offsets.

    ``apply`` (shape (n,)) decides which images get photometric changes; drawn
    with ``photometric_prob`` when omitted. ``scalars_from`` reuses the scalar
    parameters of an earlier one-image draw for all ``n`` images (one draw per
    episode); noise is still drawn per image.
    """
    if apply is None:
        apply = rng.random(n) < params.photometric_prob
    factors: dict[str, Any] = {}
    if scalars_from is not None:
        for key, value in scalars_from.items():
            if key not in {"noise"}:
                factors[key] = np.repeat(value, n, axis=0)
    else:
        def scale(amount: float) -> np.ndarray:
            return np.where(apply, rng.uniform(1 - amount, 1 + amount, n), 1.0).astype(np.float32)

        if params.brightness:
            factors["brightness"] = scale(params.brightness)
        if params.contrast:
            factors["contrast"] = scale(params.contrast)
        if params.saturation:
            factors["saturation"] = scale(params.saturation)
        if params.hue:
            factors["hue"] = np.where(
                apply, rng.uniform(-params.hue, params.hue, n), 0.0).astype(np.float32)
        if params.cutout_prob:
            on = rng.random(n) < params.cutout_prob
            half = int(round(params.cutout_frac * min(height, width) / 2))
            factors["cutout_mask"] = _cutout_mask(
                np, rng.integers(0, height, n), rng.integers(0, width, n), half, on, height, width)
            factors["cutout_color"] = rng.uniform(0, 255, (n, 3)).astype(np.float32)
        if params.shift_px:
            factors["shift"] = rng.integers(0, 2 * params.shift_px + 1, (n, 2))
    if params.noise_std:
        factors["noise"] = (rng.normal(0, params.noise_std, (n, height, width, 3))
                            * np.asarray(apply)[:, None, None, None]).astype(np.float32)
    return factors


def augment_numpy(images: np.ndarray, factors: dict[str, Any], params: ImageAugmentParams) -> np.ndarray:
    """Augment uint8 images (N, H, W, 3) with pre-sampled ``factors``."""
    images = np.asarray(images)
    n, height, width, _ = images.shape
    out = images.astype(np.float32)
    if "shift" in factors:
        p = params.shift_px
        padded = np.pad(out, ((0, 0), (p, p), (p, p), (0, 0)), mode="edge")
        out = np.stack([padded[i, y:y + height, x:x + width]
                        for i, (y, x) in enumerate(factors["shift"])])
    photo = {k: v for k, v in factors.items() if k != "shift"}
    if photo:
        out = photometric(out, photo, np)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def augment_frames(
    frames: Sequence[np.ndarray], params: ImageAugmentParams, rng: np.random.Generator,
    *, per_episode: bool,
) -> list[np.ndarray]:
    """Augment one camera's frames of an episode, each ``(1, H, W, 3)``."""
    stack = np.concatenate([np.asarray(f) for f in frames], axis=0)
    n, height, width, _ = stack.shape
    if per_episode:
        applied = bool(rng.random() < params.photometric_prob)
        one = sample_numpy_factors(rng, 1, height, width, params, apply=np.array([applied]))
        factors = sample_numpy_factors(rng, n, height, width, params,
                                       apply=np.full(n, applied), scalars_from=one)
    else:
        factors = sample_numpy_factors(rng, n, height, width, params)
    out = augment_numpy(stack, factors, params)
    return [out[i:i + 1] for i in range(n)]


# -- jax (online, inside the jitted update) -------------------------------------


def augment_jax(rng: Any, images: Any, params: ImageAugmentParams) -> Any:
    """Augment uint8 images of shape (..., H, W, 3), each image independently."""
    import jax
    import jax.numpy as jnp

    lead = images.shape[:-3]
    height, width, channels = images.shape[-3:]
    flat = images.reshape((-1, height, width, channels)).astype(jnp.float32)
    n = flat.shape[0]
    keys = jax.random.split(rng, 10)
    if params.shift_px:
        p = params.shift_px
        padded = jnp.pad(flat, ((0, 0), (p, p), (p, p), (0, 0)), mode="edge")
        offsets = jax.random.randint(keys[0], (n, 2), 0, 2 * p + 1)
        flat = jax.vmap(
            lambda image, o: jax.lax.dynamic_slice(image, (o[0], o[1], 0), (height, width, channels))
        )(padded, offsets)
    apply = jax.random.uniform(keys[1], (n,)) < params.photometric_prob
    factors: dict[str, Any] = {}

    def scale(key: Any, amount: float) -> Any:
        return jnp.where(apply, jax.random.uniform(key, (n,), minval=1 - amount, maxval=1 + amount), 1.0)

    if params.brightness:
        factors["brightness"] = scale(keys[2], params.brightness)
    if params.contrast:
        factors["contrast"] = scale(keys[3], params.contrast)
    if params.saturation:
        factors["saturation"] = scale(keys[4], params.saturation)
    if params.hue:
        factors["hue"] = jnp.where(
            apply, jax.random.uniform(keys[5], (n,), minval=-params.hue, maxval=params.hue), 0.0)
    if params.noise_std:
        factors["noise"] = (jax.random.normal(keys[6], flat.shape) * params.noise_std
                            * apply[:, None, None, None])
    if params.cutout_prob:
        on = jax.random.uniform(keys[7], (n,)) < params.cutout_prob
        half = int(round(params.cutout_frac * min(height, width) / 2))
        centers = jax.random.randint(keys[8], (n, 2), 0, jnp.array([height, width]))
        factors["cutout_mask"] = _cutout_mask(jnp, centers[:, 0], centers[:, 1], half, on, height, width)
        factors["cutout_color"] = jax.random.uniform(keys[9], (n, 3), minval=0.0, maxval=255.0)
    if factors:
        flat = photometric(flat, factors, jnp)
    out = jnp.clip(jnp.round(flat), 0, 255).astype(images.dtype)
    return out.reshape(lead + (height, width, channels))


def make_online_augmentation(
    image_keys: Sequence[str], params: ImageAugmentParams
) -> Callable[[Any, Any], Any]:
    """A serl ``augmentation_function(batch, rng)`` applying ``params``."""
    import jax

    keys = tuple(image_keys)

    def augment_observations(rng: Any, observations: Any) -> Any:
        for key in keys:
            if key not in observations:
                continue
            rng, sub = jax.random.split(rng)
            observations = observations.copy(
                add_or_replace={key: augment_jax(sub, observations[key], params)}
            )
        return observations

    def augment_batch(batch: Any, rng: Any) -> Any:
        rng, obs_rng, next_rng = jax.random.split(rng, 3)
        return batch.copy(add_or_replace={
            "observations": augment_observations(obs_rng, batch["observations"]),
            "next_observations": augment_observations(next_rng, batch["next_observations"]),
        })

    return augment_batch


def with_online_augmentation(agent: Any, image_keys: Sequence[str],
                             config: Optional[OnlineVisionAugmentation]) -> Any:
    """``agent`` with its batch augmentation replaced, when ``config`` is enabled."""
    if config is None or not config.enabled:
        return agent
    return agent.replace(config={
        **agent.config,
        "augmentation_function": make_online_augmentation(image_keys, config.params),
    })
