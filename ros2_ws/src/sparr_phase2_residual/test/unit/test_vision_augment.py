"""Image augmentations: offline (numpy) and online (jax) agree, and keep structure."""

import numpy as np
import pytest

from sparr_phase2_residual.config import Phase2Config, Phase2ConfigError
from sparr_phase2_residual.vision_augment import (
    ImageAugmentParams,
    OnlineVisionAugmentation,
    augment_frames,
    augment_numpy,
    photometric,
    sample_numpy_factors,
)

H = W = 16
ALL = ImageAugmentParams(shift_px=2, brightness=0.3, contrast=0.3, saturation=0.3,
                         hue=0.1, noise_std=5.0, cutout_prob=0.5)


def images(n=6, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (n, H, W, 3), dtype=np.uint8)


def test_numpy_and_jax_photometric_agree_on_the_same_factors():
    jnp = pytest.importorskip("jax.numpy")
    rng = np.random.default_rng(1)
    factors = sample_numpy_factors(rng, 6, H, W, ALL, apply=np.ones(6, bool))
    factors = {k: v for k, v in factors.items() if k != "shift"}
    x = images().astype(np.float32)
    a = photometric(x, factors, np)
    b = np.asarray(photometric(jnp.asarray(x), {k: jnp.asarray(v) for k, v in factors.items()}, jnp))
    assert np.allclose(a, b, atol=1e-2)


def test_identity_factors_leave_an_image_unchanged():
    x = images()
    ones = np.ones(len(x), np.float32)
    factors = {"brightness": ones, "contrast": ones, "saturation": ones, "hue": 0 * ones}
    assert np.array_equal(augment_numpy(x, factors, ImageAugmentParams(shift_px=0)), x)


def test_a_shift_moves_content_without_changing_it():
    x = images(1)
    out = augment_numpy(x, {"shift": np.array([[0, 4]])}, ImageAugmentParams(shift_px=2))
    # offset (0, 4) with 2 px padding: up 2 px... rows shift by -2, columns by +2
    assert np.array_equal(out[0, 2:, : W - 2], x[0, : H - 2, 2:])


def test_hue_rotation_keeps_gray_pixels_gray():
    gray = np.full((1, H, W, 3), 128, np.uint8)
    out = augment_numpy(gray, {"hue": np.array([0.25], np.float32)}, ImageAugmentParams(shift_px=0))
    assert np.abs(out.astype(int) - 128).max() <= 1


def test_online_augmentation_shapes_dtype_and_variety():
    jax = pytest.importorskip("jax")
    from sparr_phase2_residual.vision_augment import augment_jax

    batch = images(8).reshape(4, 2, H, W, 3)
    out = np.asarray(augment_jax(jax.random.PRNGKey(0), batch, ALL))
    assert out.shape == batch.shape and out.dtype == np.uint8
    assert not np.array_equal(out, batch)
    again = np.asarray(augment_jax(jax.random.PRNGKey(0), batch, ALL))
    assert np.array_equal(out, again)  # deterministic given the key


def test_per_episode_copies_use_one_draw_and_keep_frames_paired():
    from sparr_phase2_residual.augmentation import vision_augment
    from sparr_phase2_residual.vision_augment import VisionCopyConfig

    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (1, H, W, 3), dtype=np.uint8) for _ in range(5)]
    episode = [
        {"observations": {"state": np.zeros((1, 3), np.float32), "wrist_1": frames[i]},
         "next_observations": {"state": np.zeros((1, 3), np.float32), "wrist_1": frames[i + 1]},
         "actions": np.full(6, i, np.float32), "rewards": float(i == 3), "masks": 1.0,
         "dones": i == 3, "infos": {"data_source": "collected"}}
        for i in range(4)
    ]
    config = VisionCopyConfig(enabled=True, params=ImageAugmentParams(shift_px=0, brightness=0.5))
    out = vision_augment(episode, ("wrist_1",), config, np.random.default_rng(3))
    for a, b in zip(out, out[1:]):
        assert np.array_equal(a["next_observations"]["wrist_1"], b["observations"]["wrist_1"])
    for new, old in zip(out, episode):
        assert np.array_equal(new["actions"], old["actions"]) and new["rewards"] == old["rewards"]
        assert new["infos"]["augmentation"]["kind"] == "vision"
        assert old["infos"]["data_source"] == "collected"
    # one brightness factor for the whole episode: the ratio is the same everywhere
    ratios = [out[i]["observations"]["wrist_1"].astype(float).sum()
              / frames[i].astype(float).sum() for i in range(4)]
    assert np.ptp(ratios) < 0.02


def test_per_frame_draws_differ():
    frames = [np.full((1, H, W, 3), 100, np.uint8)] * 6
    out = augment_frames(frames, ImageAugmentParams(shift_px=0, brightness=0.5),
                         np.random.default_rng(0), per_episode=False)
    assert len({int(o.mean()) for o in out}) > 1


def test_configs_parse_and_validate():
    config = Phase2Config.from_mapping({
        "vision_augmentation": {"enabled": True, "brightness": 0.2, "hue": 0.02},
        "residual": {"augmentation": {"vision": {"enabled": True, "noise_std": 3.0}}},
    })
    online = config.vision_augmentation
    assert online.enabled and online.params.shift_px == 4 and online.params.brightness == 0.2
    copy = config.augmentation.vision
    assert copy.enabled and copy.params.noise_std == 3.0 and copy.params.brightness == 0.2
    assert config.augmentation.enabled and not config.augmentation.relabels
    assert not OnlineVisionAugmentation.from_mapping({}).enabled
    for bad in ({"vision_augmentation": {"brightnes": 0.2}},
                {"vision_augmentation": {"brightness": 1.5}},
                {"residual": {"augmentation": {"vision": {"unit": "frame"}}}}):
        with pytest.raises(Phase2ConfigError):
            Phase2Config.from_mapping(bad)
    # vision copies are allowed with base fine-tuning; relabelling ones are not
    Phase2Config.from_mapping({"base_finetune": {"enabled": True},
                               "residual": {"augmentation": {"vision": {"enabled": True}}}})


def test_the_agent_uses_the_configured_augmentation():
    pytest.importorskip("jax")
    from sparr_phase2_residual.observation_spec import ResidualObservationSpec
    from sparr_phase2_residual.residual_agent import make_residual_agent

    spec = ResidualObservationSpec()
    default = make_residual_agent(spec, image_size=32)
    online = OnlineVisionAugmentation(enabled=True, params=ImageAugmentParams(brightness=0.2))
    agent = make_residual_agent(spec, image_size=32, vision=online)
    assert agent.config["augmentation_function"] is not default.config["augmentation_function"]
    assert agent.config["augmentation_function"].__qualname__.endswith("augment_batch")
