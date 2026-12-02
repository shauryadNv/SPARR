"""Torch inference for the wrist-camera ``RecurrentCNNModel`` base policies.

The policies in ``vision_policies_bundle/`` were trained with isaaclab_training at
commit fee68c638a (``isaaclab_training.rl.recurrent_cnn_model:RecurrentCNNModel``,
rsl-rl-lib 5.x). This image ships rsl-rl-lib 3.x and no timm, so the actor's
inference path is re-implemented here in plain torch with the checkpoint's own
module names; the actor state dict is loaded strictly, so any architecture
mismatch fails at load time instead of producing wrong actions.

Supported (what the bundle uses):
  * ``image_encoder: cnn_spatial_softmax`` (per-camera CNN + spatial soft-argmax)
  * ``image_encoder: dextrah`` with ``fusion_cfg.backbone: dinov2_vits14``
  * LSTM, optional LayerNorm on its output, optional input concatenation
  * Heteroscedastic (mean and log-std from the MLP) or Gaussian (learned
    log-std) action distributions

Observation contract (env.yaml ``observations.policy`` and image groups):
  policy 1-D input = ``eef_pos`` (flange + 0.1925 m tool offset, world) and
  ``eef_rot_6d`` (first two rows of the flange rotation). These are the first
  nine values of the collector's 18-D encoding, which is still what gets
  recorded. Images: each group's full-resolution RGB frame is cropped at
  ``crop_xywh`` (native sensor pixels), resized with ``cv2.INTER_AREA`` to
  ``output_size`` (the LEAPP deploy contract) and passed as channels-first uint8.

Actions are returned unscaled, as the RSL-RL runtime returns them; the
collector's action pipeline clips them to ``clip_actions`` and applies the
checkpoint's ``position_scale``/``orientation_scale`` (0.025), exactly as the
OSC action term does in simulation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .checkpoint import (
    PHASE1_ACTION_DIM,
    PHASE1_OBSERVATION_DIM,
    PHASE1_OBSERVATION_ORDER,
    CheckpointConfigError,
    Phase1PolicySpec,
    _mapping,
    _symmetric_action_clip,
    _task_space_scales,
    _term_offset,
    load_yaml_mapping,
    resolve_config_paths,
)

VISION_MODEL_CLASS = "RecurrentCNNModel"
#: 1-D policy terms the vision policies observe, in order; they are the first
#: nine values of the collector's 18-D observation.
VISION_POLICY_TERMS = ("eef_pos", "eef_rot_6d")
VISION_STATE_DIM = 9
_META_KEYS = {
    "concatenate_terms",
    "concatenate_dim",
    "enable_corruption",
    "history_length",
    "flatten_history_dim",
}
_DINOV2 = {"dinov2_vits14": dict(embed_dim=384, depth=12, heads=6, patch=14, grid=37)}


class VisionPolicyError(RuntimeError):
    """Raised when a vision checkpoint cannot be loaded or run exactly."""


# ---------------------------------------------------------------------------
# Config detection and the Phase 1 contract
# ---------------------------------------------------------------------------


def _actor_section(agent_config: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    """The actor's agent.yaml section: ``actor`` (PPO/AACD) or ``student`` (distillation)."""

    for name in ("actor", "student"):
        section = agent_config.get(name)
        if isinstance(section, Mapping):
            return name, section
    return "", {}


def is_vision_policy_config(agent_config: Mapping[str, Any]) -> bool:
    """True when agent.yaml describes an isaaclab_training ``RecurrentCNNModel`` actor."""

    _, actor = _actor_section(agent_config)
    return VISION_MODEL_CLASS in str(actor.get("class_name", ""))


def _image_groups(agent_config: Mapping[str, Any]) -> tuple[str, ...]:
    section, _ = _actor_section(agent_config)
    groups = (agent_config.get("obs_groups") or {}).get(section) or []
    return tuple(str(group) for group in groups if str(group) != "policy")


def _image_term_params(env_config: Mapping[str, Any], group: str) -> Mapping[str, Any]:
    observations = _mapping(env_config.get("observations"), "env.observations")
    terms = _mapping(observations.get(group), f"env.observations.{group}")
    image_terms = [
        term for name, term in terms.items() if name not in _META_KEYS and isinstance(term, Mapping)
    ]
    if len(image_terms) != 1:
        raise CheckpointConfigError(f"image group {group!r} must have exactly one term")
    term = image_terms[0]
    if "cropped_camera_image" not in str(term.get("func", "")):
        raise CheckpointConfigError(
            f"image group {group!r} uses {term.get('func')!r}; only cropped_camera_image is supported"
        )
    return _mapping(term.get("params"), f"env.observations.{group} params")


def build_vision_policy_spec(
    agent_config: Mapping[str, Any], env_config: Mapping[str, Any]
) -> Phase1PolicySpec:
    """Phase 1 contract for a vision checkpoint.

    The collector keeps recording its 18-D observation (eef, eef 6-D rotation,
    socket keypoint, socket 6-D rotation); the policy consumes the first nine
    values. The socket keypoint offset (used by the success check) comes from
    the privileged critic/teacher groups, which observe it.
    """

    observations = _mapping(env_config.get("observations"), "env.observations")
    policy = _mapping(observations.get("policy"), "env.observations.policy")
    terms = tuple(
        name for name, term in policy.items() if name not in _META_KEYS and term is not None
    )
    if terms != VISION_POLICY_TERMS:
        raise CheckpointConfigError(
            f"vision policy 1-D observation must be {VISION_POLICY_TERMS}, got {terms}"
        )
    if not _image_groups(agent_config):
        raise CheckpointConfigError("vision policy agent.yaml lists no image observation groups")

    socket_offset = None
    for group in ("teacher", "critic", "aux"):
        terms_mapping = observations.get(group)
        if isinstance(terms_mapping, Mapping) and isinstance(
            terms_mapping.get("socket_kp_pos"), Mapping
        ):
            socket_offset = _term_offset(terms_mapping, ("socket_kp_pos",), "socket keypoint offset")
            break
    if socket_offset is None:
        raise CheckpointConfigError("no socket_kp_pos term in the critic/teacher groups")

    actions = _mapping(env_config.get("actions"), "env.actions")
    arm_action = _mapping(actions.get("arm_action"), "env.actions.arm_action")
    if str(arm_action.get("body_name", "")) != "flange":
        raise CheckpointConfigError("vision policy arm_action.body_name must be 'flange'")
    position_scale, orientation_scale = _task_space_scales(arm_action)
    sim = _mapping(env_config.get("sim"), "env.sim")
    control_period_s = float(sim["dt"]) * int(env_config["decimation"])
    if not math.isfinite(control_period_s) or control_period_s <= 0.0:
        raise CheckpointConfigError(f"control period must be positive, got {control_period_s}")

    _, actor = _actor_section(agent_config)
    if str(actor.get("rnn_type", "")).lower() != "lstm":
        raise CheckpointConfigError("vision policy actor must use an LSTM")
    distribution = actor.get("distribution_cfg") or {}
    return Phase1PolicySpec(
        observation_order=PHASE1_OBSERVATION_ORDER,
        observation_dim=PHASE1_OBSERVATION_DIM,
        action_dim=PHASE1_ACTION_DIM,
        eef_offset=_term_offset(policy, ("eef_pos",), "EEF offset"),
        socket_keypoint_offset=socket_offset,
        position_scale=position_scale,
        orientation_scale=orientation_scale,
        training_action_clip=_symmetric_action_clip(agent_config, arm_action),
        ee_body_frame="flange",
        quaternion_order="xyzw",
        control_period_s=control_period_s,
        recurrent_type="lstm",
        recurrent_hidden_dim=int(actor.get("rnn_hidden_dim", 0)),
        recurrent_num_layers=int(actor.get("rnn_num_layers", 0)),
        distribution_class=str(distribution.get("class_name", "")),
    )


# ---------------------------------------------------------------------------
# Image preprocessing (real camera -> policy input)
# ---------------------------------------------------------------------------


class ImagePreprocessor:
    """Crop a full-resolution RGB frame in sensor pixels, then INTER_AREA-resize."""

    def __init__(self, group: str, params: Mapping[str, Any]) -> None:
        self.group = group
        native_w, native_h = (int(v) for v in params["sensor_resolution"])
        x, y, w, h = (float(v) for v in (params.get("crop_xywh") or (0, 0, native_w, native_h)))
        self.native_hw = (native_h, native_w)
        self.cols = (int(round(x)), int(round(x + w)))
        self.rows = (int(round(y)), int(round(y + h)))
        if not (0 <= self.cols[0] < self.cols[1] <= native_w and 0 <= self.rows[0] < self.rows[1] <= native_h):
            raise CheckpointConfigError(f"{group}: crop {params.get('crop_xywh')} exceeds the sensor")
        self.output_hw = tuple(int(v) for v in params["output_size"])

    def __call__(self, rgb: Any) -> np.ndarray:
        import cv2

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint8:
            raise VisionPolicyError(f"{self.group}: expected an HxWx3 uint8 RGB frame, got {image.shape} {image.dtype}")
        if tuple(image.shape[:2]) != self.native_hw:
            raise VisionPolicyError(
                f"{self.group}: frame is {image.shape[1]}x{image.shape[0]}, the policy was trained on "
                f"{self.native_hw[1]}x{self.native_hw[0]} sensor crops"
            )
        crop = image[self.rows[0]:self.rows[1], self.cols[0]:self.cols[1], :3]
        out_h, out_w = self.output_hw
        resized = cv2.resize(np.ascontiguousarray(crop), (out_w, out_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(resized.transpose(2, 0, 1))


# ---------------------------------------------------------------------------
# The actor (module names mirror the checkpoint's actor state dict)
# ---------------------------------------------------------------------------


def _build_actor(agent_config: Mapping[str, Any], image_hw: Sequence[tuple[int, int]], action_dim: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _, cfg = _actor_section(agent_config)
    activations = {"elu": nn.ELU, "relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}

    def act() -> nn.Module:
        return activations[str(cfg.get("activation", "elu")).lower()]()

    class EmpiricalNormalization(nn.Module):
        def __init__(self, dim: int, eps: float = 1.0e-2) -> None:
            super().__init__()
            self.eps = eps
            self.register_buffer("_mean", torch.zeros(1, dim))
            self.register_buffer("_var", torch.ones(1, dim))
            self.register_buffer("_std", torch.ones(1, dim))
            self.register_buffer("count", torch.tensor(0, dtype=torch.long))

        def forward(self, x):
            return (x - self._mean) / (self._std + self.eps)

    class ImageToFloat(nn.Module):
        def forward(self, x):
            return x.float() / 255.0 - 0.5 if x.dtype == torch.uint8 else x

    class SpatialSoftArgmax(nn.Module):
        def __init__(self, height: int, width: int) -> None:
            super().__init__()
            ys, xs = torch.meshgrid(torch.linspace(-1.0, 1.0, height), torch.linspace(-1.0, 1.0, width), indexing="ij")
            self.register_buffer("xs", xs.reshape(1, 1, -1))
            self.register_buffer("ys", ys.reshape(1, 1, -1))

        def forward(self, x):
            weights = torch.softmax(x.flatten(2), dim=-1)
            return torch.cat([(weights * self.xs).sum(-1), (weights * self.ys).sum(-1)], dim=-1)

    def cnn(hw: tuple[int, int], cnn_cfg: Mapping[str, Any]) -> tuple[nn.Sequential, tuple[int, int], int]:
        if str(cnn_cfg.get("padding", "none")) != "none" or str(cnn_cfg.get("norm", "none")) != "none" \
                or cnn_cfg.get("max_pool") or str(cnn_cfg.get("global_pool", "none")) != "none":
            raise VisionPolicyError("only unpadded, unnormalized, unpooled CNNs are supported")
        layers, channels, (h, w) = [], 3, hw
        dilation = int(cnn_cfg.get("dilation", 1))
        for out, k, s in zip(cnn_cfg["output_channels"], cnn_cfg["kernel_size"], cnn_cfg["stride"], strict=True):
            layers += [nn.Conv2d(channels, int(out), int(k), int(s), 0, dilation), act()]
            h = (h - dilation * (int(k) - 1) - 1) // int(s) + 1
            w = (w - dilation * (int(k) - 1) - 1) // int(s) + 1
            channels = int(out)
        return nn.Sequential(*layers), (h, w), channels

    class TransformerBlock(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.heads = heads
            self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.qkv = nn.Linear(dim, 3 * dim)
            self.proj = nn.Linear(dim, dim)
            self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Identity())

        def forward(self, x, bias):
            b, t, d = x.shape
            qkv = self.qkv(self.ln1(x)).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = torch.softmax((q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(d // self.heads)) + bias, dim=-1)
            x = x + self.proj((att @ v).transpose(1, 2).reshape(b, t, d))
            return x + self.mlp(self.ln2(x))

    class LayerScale(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return x * self.gamma

    class ViTBlock(nn.Module):
        """timm ``Block`` of a DINOv2 ViT (pre-norm, LayerScale, GELU MLP)."""

        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.heads = heads
            self.norm1 = nn.LayerNorm(dim, eps=1.0e-6)
            self.attn = nn.Module()
            self.attn.qkv = nn.Linear(dim, 3 * dim)
            self.attn.proj = nn.Linear(dim, dim)
            self.ls1 = LayerScale(dim)
            self.norm2 = nn.LayerNorm(dim, eps=1.0e-6)
            self.mlp = nn.Module()
            self.mlp.fc1 = nn.Linear(dim, 4 * dim)
            self.mlp.fc2 = nn.Linear(4 * dim, dim)
            self.ls2 = LayerScale(dim)

        def forward(self, x):
            b, t, d = x.shape
            qkv = self.attn.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
            x = x + self.ls1(self.attn.proj(y.transpose(1, 2).reshape(b, t, d)))
            return x + self.ls2(self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x)))))

    class DinoV2ViT(nn.Module):
        """timm ``vit_small_patch14_dinov2.lvd142m`` with ``dynamic_img_size=True``, ``forward_features``."""

        def __init__(self, embed_dim: int, depth: int, heads: int, patch: int, grid: int) -> None:
            super().__init__()
            self.patch, self.grid = patch, grid
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1 + grid * grid, embed_dim))
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Conv2d(3, embed_dim, patch, patch)
            self.blocks = nn.ModuleList([ViTBlock(embed_dim, heads) for _ in range(depth)])
            self.norm = nn.LayerNorm(embed_dim, eps=1.0e-6)
            self._pos_cache: dict[tuple[int, int], Any] = {}

        def _patch_pos_embed(self, gh: int, gw: int):
            # timm resample_abs_pos_embed: bicubic, antialias, prefix (CLS) token kept as is.
            key = (gh, gw)
            if key not in self._pos_cache:
                grid = self.pos_embed[:, 1:].reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2).float()
                if (gh, gw) != (self.grid, self.grid):
                    grid = F.interpolate(grid, size=(gh, gw), mode="bicubic", antialias=True)
                self._pos_cache[key] = grid.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)
            return self._pos_cache[key]

        def forward(self, x):
            x = self.patch_embed.proj(x)
            b, d, gh, gw = x.shape
            x = x.flatten(2).transpose(1, 2) + self._patch_pos_embed(gh, gw).to(x.dtype)
            cls = (self.cls_token + self.pos_embed[:, :1]).expand(b, -1, -1).to(x.dtype)
            x = torch.cat([cls, x], dim=1)
            for block in self.blocks:
                x = block(x)
            return self.norm(x)

    class DinoV2Trunk(nn.Module):
        def __init__(self, name: str, autocast_bf16: bool) -> None:
            super().__init__()
            spec = _DINOV2.get(name)
            if spec is None:
                raise VisionPolicyError(f"unsupported dextrah backbone {name!r} (supported: {sorted(_DINOV2)})")
            self.vit = DinoV2ViT(**spec)
            self.patch = spec["patch"]
            self.out_channels = spec["embed_dim"]
            self.autocast_bf16 = autocast_bf16

        def forward(self, x):
            h, w = (x.shape[-2] // self.patch) * self.patch, (x.shape[-1] // self.patch) * self.patch
            if (h, w) != tuple(x.shape[-2:]):
                x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                enabled=self.autocast_bf16 and x.is_cuda):
                tokens = self.vit(x)[:, 1:]
            grid = tokens.float().reshape(x.shape[0], h // self.patch, w // self.patch, self.out_channels)
            return grid.permute(0, 3, 1, 2)

    class DextrahStereoEncoder(nn.Module):
        def __init__(self, num_views: int, out_features: int = 128, n_embd: int = 128, heads: int = 4,
                     layers: int = 2, pooled_hw: Sequence[int] = (8, 16), backbone: str = "resnet18",
                     autocast_bf16: bool = True, **_unused: Any) -> None:
            super().__init__()
            self.backbone = DinoV2Trunk(backbone, autocast_bf16)
            self.downproject = nn.Sequential(nn.Conv2d(self.backbone.out_channels, n_embd, 1), nn.ReLU(),
                                             nn.AdaptiveAvgPool2d(tuple(int(v) for v in pooled_hw)))
            self.num_views, self.n_embd = num_views, n_embd
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.token_in = nn.Sequential(nn.Linear(int(pooled_hw[0]) * int(pooled_hw[1]), n_embd), nn.Identity())
            self.pos_emb = nn.Parameter(torch.zeros(1, n_embd, n_embd))
            self.cls = nn.Parameter(torch.zeros(1, 1, n_embd))
            self.blocks = nn.ModuleList([TransformerBlock(n_embd, heads) for _ in range(layers)])
            self.ln_out, self.out = nn.LayerNorm(n_embd), nn.Linear(n_embd, n_embd)
            self.head = nn.Sequential(nn.Linear(n_embd, n_embd), nn.GELU(), nn.Linear(n_embd, out_features))
            tokens = 1 + num_views * n_embd
            self.register_buffer("attn_bias", torch.zeros(1, 1, tokens, tokens))
            self.output_dim = out_features

        def forward(self, images):
            batch = images[0].shape[0]
            x = torch.cat(images, dim=0)
            x = x.float() / 255.0 if x.dtype == torch.uint8 else x
            x = self.downproject(self.backbone((x - self.mean) / self.std))
            tokens = self.token_in(x.reshape(self.num_views, batch, self.n_embd, -1)) + self.pos_emb.unsqueeze(0)
            tokens = tokens.permute(1, 0, 2, 3).reshape(batch, self.num_views * self.n_embd, self.n_embd)
            x = torch.cat([self.cls.expand(batch, -1, -1), tokens], dim=1)
            for block in self.blocks:
                x = block(x, self.attn_bias)
            return self.head(self.out(self.ln_out(x))[:, 0])

    class RNN(nn.Module):
        def __init__(self, input_size: int, hidden: int, layers: int) -> None:
            super().__init__()
            self.rnn = nn.LSTM(input_size, hidden, layers)

    class Actor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            groups = _image_groups(agent_config)
            self.image_groups = groups
            self.obs_normalizer = (
                EmpiricalNormalization(VISION_STATE_DIM) if bool(cfg.get("obs_normalization", False)) else nn.Identity()
            )
            encoder = str(cfg.get("image_encoder", "cnn"))
            self.fusion = None
            image_latent = 0
            cnns = {}
            if encoder == "dextrah":
                fusion_cfg = dict(cfg.get("fusion_cfg") or {})
                self.fusion = DextrahStereoEncoder(len(groups), **fusion_cfg)
                image_latent = self.fusion.output_dim
            elif encoder == "cnn_spatial_softmax":
                if cfg.get("image_latent_dim") is not None:
                    raise VisionPolicyError("image_latent_dim projections are not supported")
                for group, hw in zip(groups, image_hw, strict=True):
                    body, out_hw, channels = cnn(hw, cfg["cnn_cfg"])
                    cnns[group] = nn.Sequential(ImageToFloat(), body, SpatialSoftArgmax(*out_hw))
                    image_latent += 2 * channels
            else:
                raise VisionPolicyError(f"unsupported image_encoder {encoder!r}")
            self.cnns = nn.ModuleDict(cnns)
            hidden, layers = int(cfg["rnn_hidden_dim"]), int(cfg.get("rnn_num_layers", 1))
            rnn_input = VISION_STATE_DIM + image_latent
            self.rnn = RNN(rnn_input, hidden, layers)
            self.rnn_norm = nn.LayerNorm(hidden) if bool(cfg.get("rnn_layer_norm", False)) else nn.Identity()
            self.concat_input = bool(cfg.get("rnn_concat_input", False))
            latent = hidden + (rnn_input if self.concat_input else 0)
            distribution = str((cfg.get("distribution_cfg") or {}).get("class_name", ""))
            dist_cfg = dict(cfg.get("distribution_cfg") or {})
            if str(dist_cfg.get("std_type", "scalar")) != "log":
                raise VisionPolicyError("only std_type='log' distributions are supported")
            self.heteroscedastic = "Heteroscedastic" in distribution
            if not self.heteroscedastic and "Gaussian" not in distribution:
                raise VisionPolicyError(f"unsupported action distribution {distribution!r}")
            out = 2 * action_dim if self.heteroscedastic else action_dim
            dims = [latent, *[int(v) for v in cfg["hidden_dims"]]]
            mlp: list[nn.Module] = []
            for a, b in zip(dims[:-1], dims[1:]):
                mlp += [nn.Linear(a, b), act()]
            mlp.append(nn.Linear(dims[-1], out))
            self.mlp = nn.Sequential(*mlp)
            self.action_dim = action_dim
            if not self.heteroscedastic:
                self.distribution = nn.Module()
                self.distribution.log_std_param = nn.Parameter(torch.zeros(action_dim))
            # rsl-rl default std_range (1e-6, 1e6), clamped in log space.
            self.log_std_range = (math.log(1.0e-6), math.log(1.0e6))

        def forward(self, state, images, hidden):
            latents = [self.obs_normalizer(state)]
            if self.fusion is not None:
                latents.append(self.fusion(images))
            else:
                latents.append(torch.cat([self.cnns[g](img) for g, img in zip(self.image_groups, images)], dim=-1))
            rnn_input = torch.cat(latents, dim=-1)
            x, hidden = self.rnn.rnn(rnn_input.unsqueeze(0), hidden)
            latent = self.rnn_norm(x.squeeze(0))
            if self.concat_input:
                latent = torch.cat([latent, rnn_input], dim=-1)
            out = self.mlp(latent)
            if self.heteroscedastic:
                mean, log_std = out[..., : self.action_dim], out[..., self.action_dim:]
            else:
                mean, log_std = out, self.distribution.log_std_param.expand_as(out)
            std = torch.exp(log_std.clamp(*self.log_std_range))
            return mean, std, hidden

    return Actor()


def _actor_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    for key in ("actor_state_dict", "student_state_dict"):
        state = checkpoint.get(key)
        if isinstance(state, Mapping):
            # The auxiliary head only trains distillation; it is not part of the policy.
            return {k: v for k, v in state.items() if not k.startswith("aux_head.")}
    raise VisionPolicyError(f"checkpoint has no actor/student state dict; keys={list(checkpoint)}")


# ---------------------------------------------------------------------------
# Runtime (same interface as rsl_rl_runtime.RslRlPolicyRuntime)
# ---------------------------------------------------------------------------


class VisionPolicyRuntime:
    """Recurrent vision policy with explicit reset and one forward per sample.

    ``sample_once(observation, cameras=...)`` takes the collector's 18-D
    observation and a :class:`CameraFrameSet` whose frames retain their
    full-resolution source image. ``cameras=None`` feeds black images; it
    exists only for smoke tests (preflight) and warm-up.
    """

    needs_cameras = True

    def __init__(self, *, model: Any, device: Any, spec: Phase1PolicySpec,
                 preprocessors: Mapping[str, ImagePreprocessor], seed: int) -> None:
        import torch

        self._torch = torch
        self._model = model
        self._device = device
        self.spec = spec
        self.preprocessors = dict(preprocessors)
        self.image_groups = tuple(model.image_groups)
        self._generator = torch.Generator(device=device)
        self._generator.manual_seed(int(seed))
        layers, hidden = spec.recurrent_num_layers, spec.recurrent_hidden_dim
        self._zero_state = (
            torch.zeros(layers, 1, hidden, device=device),
            torch.zeros(layers, 1, hidden, device=device),
        )
        self._hidden = None
        self._reset_count = 0
        self._sample_count = 0
        #: Policy images of the last sample, channels-first uint8, for inspection.
        self.last_images: dict[str, np.ndarray] = {}

    @property
    def reset_count(self) -> int:
        return self._reset_count

    @property
    def sample_count(self) -> int:
        return self._sample_count

    def reset(self) -> None:
        self._hidden = None
        self._reset_count += 1

    def _recurrent_vector(self) -> np.ndarray:
        h, c = self._hidden if self._hidden is not None else self._zero_state
        return np.concatenate([
            h.detach().float().cpu().numpy().reshape(-1), c.detach().float().cpu().numpy().reshape(-1)
        ]).astype(np.float32)

    def policy_images(self, cameras: Any | None) -> dict[str, np.ndarray]:
        images = {}
        for group in self.image_groups:
            pre = self.preprocessors[group]
            if cameras is None:
                images[group] = np.zeros((3, *pre.output_hw), dtype=np.uint8)
                continue
            frame = cameras.by_camera(group)
            source = getattr(frame, "source_image", None)
            if source is None:
                raise VisionPolicyError(
                    f"camera {group!r} frame has no full-resolution source image; the camera buffer "
                    "must be built with retain_source=True"
                )
            images[group] = pre(source)
        return images

    def forward(self, state: np.ndarray, images: Mapping[str, np.ndarray]):
        torch = self._torch
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self._device).reshape(1, -1)
        image_t = [torch.as_tensor(images[g], device=self._device).unsqueeze(0) for g in self.image_groups]
        hidden = self._hidden if self._hidden is not None else self._zero_state
        with torch.inference_mode():
            mean, std, hidden = self._model(state_t, image_t, hidden)
        return mean, std, hidden

    def sample_once(self, observation: np.ndarray, cameras: Any | None = None):
        from .rsl_rl_runtime import RuntimePolicySample

        torch = self._torch
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (self.spec.observation_dim,):
            raise ValueError(f"policy observation must have shape ({self.spec.observation_dim},), got {values.shape}")
        state = values[:VISION_STATE_DIM]
        if not np.all(np.isfinite(state)):
            raise ValueError("policy observation contains a non-finite value")
        images = self.policy_images(cameras)
        recurrent_in = self._recurrent_vector()
        mean, std, hidden = self.forward(state, images)
        with torch.inference_mode():
            sample = mean + std * torch.randn(mean.shape, generator=self._generator, device=mean.device)
        self._hidden = hidden
        self.last_images = images
        if not (torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise VisionPolicyError("policy produced a non-finite mean or std")
        self._sample_count += 1
        as_np = lambda t: t.detach().float().cpu().numpy().reshape(-1).astype(np.float32)  # noqa: E731
        return RuntimePolicySample(
            raw_mean=as_np(mean),
            raw_std=as_np(std),
            raw_sample=as_np(sample),
            recurrent_state_in=recurrent_in,
            recurrent_state_out=self._recurrent_vector(),
        )

    def warm_up(self, passes: int = 2) -> None:
        """Run the first (slow, CUDA-initializing) forwards before the robot moves."""

        zeros = np.zeros(self.spec.observation_dim, dtype=np.float32)
        for _ in range(max(1, int(passes))):
            images = self.policy_images(None)
            self.forward(zeros[:VISION_STATE_DIM], images)
        self._hidden = None


def load_vision_policy(
    checkpoint_path: str | Path,
    *,
    agent_yaml: str | Path | None = None,
    env_yaml: str | Path | None = None,
    device: str = "cuda:0",
    seed: int = 0,
    autocast_bf16: bool | None = None,
) -> VisionPolicyRuntime:
    """Load a ``RecurrentCNNModel`` checkpoint as a one-pass stochastic policy.

    ``autocast_bf16`` (DINOv2 backbones only): run the ViT in bf16 autocast on
    CUDA as training did. Defaults to the trained behaviour (on); fp32 is used
    on CPU regardless.
    """

    import torch

    checkpoint_path = Path(checkpoint_path).expanduser().resolve(strict=True)
    if agent_yaml is None or env_yaml is None:
        resolved_agent, resolved_env = resolve_config_paths(checkpoint_path)
        agent_yaml = agent_yaml or resolved_agent
        env_yaml = env_yaml or resolved_env
    agent_config = load_yaml_mapping(agent_yaml)
    env_config = load_yaml_mapping(env_yaml)
    if not is_vision_policy_config(agent_config):
        raise VisionPolicyError("agent.yaml does not describe a RecurrentCNNModel actor")
    spec = build_vision_policy_spec(agent_config, env_config)
    groups = _image_groups(agent_config)
    preprocessors = {g: ImagePreprocessor(g, _image_term_params(env_config, g)) for g in groups}

    if autocast_bf16 is not None:
        section, actor_cfg = _actor_section(agent_config)
        agent_config = dict(agent_config)
        actor_cfg = dict(actor_cfg)
        actor_cfg["fusion_cfg"] = {**dict(actor_cfg.get("fusion_cfg") or {}), "autocast_bf16": bool(autocast_bf16)}
        agent_config[section] = actor_cfg

    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise VisionPolicyError(f"configured device {device!r} requires CUDA")
    try:
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise VisionPolicyError(f"failed to load checkpoint {checkpoint_path}: {exc}") from exc
    try:
        model = _build_actor(agent_config, [p.output_hw for p in preprocessors.values()], spec.action_dim)
        model.load_state_dict(_actor_state_dict(loaded), strict=True)
    except VisionPolicyError:
        raise
    except Exception as exc:
        raise VisionPolicyError(f"checkpoint does not match the vision actor architecture: {exc}") from exc
    model.to(selected).eval()
    torch.manual_seed(int(seed))
    runtime = VisionPolicyRuntime(model=model, device=selected, spec=spec, preprocessors=preprocessors, seed=seed)
    try:
        runtime.warm_up()
    except Exception as exc:
        raise VisionPolicyError(f"policy warm-up failed: {exc}") from exc
    return runtime


__all__ = [
    "ImagePreprocessor",
    "VisionPolicyError",
    "VisionPolicyRuntime",
    "build_vision_policy_spec",
    "is_vision_policy_config",
    "load_vision_policy",
]
