"""Fine-tuning the base policy itself with RL, with no residual anywhere.

Enabled by ``base_finetune.enabled`` in phase2_live.yaml. The robot keeps
running the RSL-RL base policy exactly as in Phase 1 (Torch, stochastic); the
learner trains a JAX mirror of its actor with the same SAC/RLPD machinery the
residual uses, and its broadcasts are written back into the robot's Torch
model at episode boundaries.

* Actor: the base policy, state only: the checkpoint's observation normalizer
  (frozen), LSTM, MLP and Gaussian head, initialised from its weights, so step
  0 reproduces it. It is recurrent; each transition stores the LSTM state the
  robot's policy had at that step, so an update runs a single LSTM step from
  the stored state (no backpropagation through time). Its distribution is the
  unsquashed Gaussian the robot samples from.
* Critic: the residual's, unchanged: the pretrained ResNet-10 encoder over
  ``residual.image_keys`` plus the ``residual.state_terms`` vector, with the
  same networks and image augmentation.
* Action: the raw (unclipped) sample, as in RSL-RL training: the robot clips
  it to the checkpoint's bound when composing the command. The recorded base
  means often sit far outside that bound, so scoring clipped actions would
  leave the actor no gradient in those dimensions.
* Observation: the residual's ``state`` and images (for the critic) plus
  ``base_policy = [policy_input (18) | LSTM (h, c)]`` (for the actor).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

POLICY_INPUT_WIDTH = 18
ACTION_DIM = 6

#: Observation key holding the actor's input.
ACTOR_KEY = "base_policy"


class BaseFinetuneError(ValueError):
    """Raised when the base policy cannot be fine-tuned as configured."""


@dataclass(frozen=True)
class BaseFinetuneConfig:
    """``base_finetune`` in phase2_live.yaml."""

    enabled: bool = False
    #: Small: the actor starts from a working policy, and a large step can undo it.
    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 3e-4
    temperature_init: float = 1e-2
    #: Learner steps that update only the critic, so the actor is not steered
    #: by an untrained critic.
    critic_warmup_steps: int = 5000
    #: Bounds on the actor's standard deviation during training.
    std_min: float = 1e-3
    std_max: float = 5.0

    def __post_init__(self) -> None:
        for name in ("actor_learning_rate", "critic_learning_rate", "temperature_init"):
            if not float(getattr(self, name)) > 0:
                raise BaseFinetuneError(f"base_finetune.{name} must be positive")
        if int(self.critic_warmup_steps) < 0:
            raise BaseFinetuneError("base_finetune.critic_warmup_steps must be >= 0")
        if not 0 < float(self.std_min) < float(self.std_max):
            raise BaseFinetuneError("base_finetune needs 0 < std_min < std_max")

    @classmethod
    def from_mapping(cls, data: Any) -> "BaseFinetuneConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise BaseFinetuneError(f"unknown key(s) under 'base_finetune': {sorted(unknown)}")
        return cls(**values)


@dataclass(frozen=True)
class BaseObservationSpec:
    """The base-finetune observation; duck-types ``ResidualObservationSpec``.

    ``state``, ``terms`` and ``image_keys`` are the critic's, taken from the
    residual's spec; the actor reads its own key, :data:`ACTOR_KEY`.
    ``recurrent_width`` is ``2 * layers * hidden`` (LSTM h then c, layer-major,
    as the recordings store them).
    """

    critic: Any
    recurrent_width: int

    def __post_init__(self) -> None:
        if int(self.recurrent_width) < 2 or int(self.recurrent_width) % 2:
            raise BaseFinetuneError(
                f"recurrent_width must be a positive even number, got {self.recurrent_width}"
            )

    @property
    def image_keys(self) -> tuple[str, ...]:
        return self.critic.image_keys

    @property
    def base_mean(self) -> bool:
        return self.critic.base_mean

    @property
    def socket_pose(self) -> bool:
        return self.critic.socket_pose

    def terms(self) -> tuple[tuple[str, int], ...]:
        return self.critic.terms()

    def state_dim(self) -> int:
        return self.critic.state_dim()

    def slices(self) -> dict[str, slice]:
        return self.critic.slices()

    @property
    def actor_width(self) -> int:
        return POLICY_INPUT_WIDTH + int(self.recurrent_width)

    def extra_observations(self) -> dict[str, int]:
        """Observation keys besides ``state`` and images, with their widths."""
        return {ACTOR_KEY: self.actor_width}

    def describe(self) -> str:
        return (
            f"critic state {self.critic.describe()}; actor {ACTOR_KEY} "
            f"[0:{POLICY_INPUT_WIDTH}] policy_input, "
            f"[{POLICY_INPUT_WIDTH}:{self.actor_width}] recurrent"
        )


def base_spec(critic_spec: Any, recurrent_width: int) -> BaseObservationSpec:
    """The base-finetune spec around the residual's observation (the critic's)."""
    return BaseObservationSpec(critic=critic_spec, recurrent_width=int(recurrent_width))


def actor_input(policy_input: Any, hidden: Any, cell: Any) -> np.ndarray:
    """One ``ACTOR_KEY`` row: the base policy's input and its LSTM state going in."""
    return np.concatenate(
        [np.asarray(policy_input, np.float32).reshape(-1), recurrent_vector(hidden, cell)]
    )


def recurrent_vector(hidden: Any, cell: Any) -> np.ndarray:
    """``[h, c]`` flattened layer-major, as the runtime traces them."""
    return np.concatenate(
        [np.asarray(hidden, np.float32).reshape(-1), np.asarray(cell, np.float32).reshape(-1)]
    )


# -- the Torch checkpoint, as plain arrays ---------------------------------


@dataclass(frozen=True)
class ActorArchitecture:
    """What the JAX mirror needs to know about the RSL-RL actor."""

    layers: int
    hidden: int
    mlp_dims: tuple[int, ...]
    activation: str
    #: "state_log" | "state_scalar" (from the MLP) or "log_std" | "std" (a parameter).
    std_source: str
    normalizer_eps: Optional[float]
    action_clip: float

    @property
    def recurrent_width(self) -> int:
        return 2 * self.layers * self.hidden


def _np(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, np.float32)


def actor_architecture(
    state: Mapping[str, Any], *, activation: str, action_clip: float, normalizer_eps: float = 1e-2
) -> ActorArchitecture:
    """Read the actor's shape from an RSL-RL ``ActorCriticRecurrent`` state dict."""
    if "memory_a.rnn.weight_hh_l0" not in state:
        raise BaseFinetuneError(
            "the base policy is not a recurrent RSL-RL actor (no memory_a.rnn weights)"
        )
    layers = sum(1 for key in state if key.startswith("memory_a.rnn.weight_hh_l"))
    hidden = int(np.shape(state["memory_a.rnn.weight_hh_l0"])[1])
    if np.shape(state["memory_a.rnn.weight_hh_l0"])[0] != 4 * hidden:
        raise BaseFinetuneError("only LSTM base policies can be fine-tuned")
    linear = sorted(
        int(key.split(".")[1]) for key in state
        if key.startswith("actor.") and key.endswith(".weight")
    )
    dims = tuple(int(np.shape(state[f"actor.{i}.weight"])[0]) for i in linear)
    if dims[-1] == 2 * ACTION_DIM:
        # Log or linear std is not visible in the weights; the caller refines it.
        std_source = "state_log"
    elif dims[-1] == ACTION_DIM:
        std_source = "log_std" if "log_std" in state else "std"
    else:
        raise BaseFinetuneError(f"unexpected actor output width {dims[-1]}")
    return ActorArchitecture(
        layers=layers,
        hidden=hidden,
        mlp_dims=dims[:-1],
        activation=activation,
        std_source=std_source,
        normalizer_eps=(
            float(normalizer_eps) if "actor_obs_normalizer._mean" in state else None
        ),
        action_clip=float(action_clip),
    )


def torch_actor_to_flax(state: Mapping[str, Any], arch: ActorArchitecture) -> dict[str, Any]:
    """The ``actor`` parameter subtree of :class:`BaseActor`, from Torch weights."""
    params: dict[str, Any] = {}
    if arch.normalizer_eps is not None:
        params["obs_mean"] = _np(state["actor_obs_normalizer._mean"]).reshape(-1)
        params["obs_std"] = _np(state["actor_obs_normalizer._std"]).reshape(-1)
    for layer in range(arch.layers):
        params[f"lstm_{layer}"] = {
            "w_ih": _np(state[f"memory_a.rnn.weight_ih_l{layer}"]).T,
            "w_hh": _np(state[f"memory_a.rnn.weight_hh_l{layer}"]).T,
            "b_ih": _np(state[f"memory_a.rnn.bias_ih_l{layer}"]),
            "b_hh": _np(state[f"memory_a.rnn.bias_hh_l{layer}"]),
        }
    linear = sorted(
        int(key.split(".")[1]) for key in state
        if key.startswith("actor.") and key.endswith(".weight")
    )
    for position, index in enumerate(linear):
        params[f"dense_{position}"] = {
            "kernel": _np(state[f"actor.{index}.weight"]).T,
            "bias": _np(state[f"actor.{index}.bias"]),
        }
    if arch.std_source in {"log_std", "std"}:
        params[arch.std_source] = _np(state[arch.std_source]).reshape(-1)
    return params


def flax_actor_to_torch(params: Mapping[str, Any], arch: ActorArchitecture) -> dict[str, np.ndarray]:
    """Torch state-dict entries for the actor, from :class:`BaseActor` params.

    Inverse of :func:`torch_actor_to_flax`; the frozen normalizer is left out.
    """
    out: dict[str, np.ndarray] = {}
    for layer in range(arch.layers):
        block = params[f"lstm_{layer}"]
        out[f"memory_a.rnn.weight_ih_l{layer}"] = np.asarray(block["w_ih"]).T
        out[f"memory_a.rnn.weight_hh_l{layer}"] = np.asarray(block["w_hh"]).T
        out[f"memory_a.rnn.bias_ih_l{layer}"] = np.asarray(block["b_ih"])
        out[f"memory_a.rnn.bias_hh_l{layer}"] = np.asarray(block["b_hh"])
    count = len(arch.mlp_dims) + 1
    for position in range(count):
        block = params[f"dense_{position}"]
        # RSL-RL's MLP interleaves Linear and activation modules.
        out[f"actor.{2 * position}.weight"] = np.asarray(block["kernel"]).T
        out[f"actor.{2 * position}.bias"] = np.asarray(block["bias"])
    if arch.std_source in {"log_std", "std"}:
        out[arch.std_source] = np.asarray(params[arch.std_source])
    return out


def actor_params_of(agent_params: Mapping[str, Any]) -> Mapping[str, Any]:
    """The actor subtree of a full agent parameter tree (as broadcast/saved)."""
    tree = agent_params.get("modules_actor", agent_params)
    return tree


def load_into_torch_model(model: Any, agent_params: Mapping[str, Any], arch: ActorArchitecture) -> None:
    """Write learner-published actor weights into the robot's Torch model."""
    import torch

    entries = flax_actor_to_torch(actor_params_of(agent_params), arch)
    current = model.state_dict()
    for key, value in entries.items():
        if key not in current:
            raise BaseFinetuneError(f"the Torch base policy has no parameter {key!r}")
        if tuple(current[key].shape) != tuple(value.shape):
            raise BaseFinetuneError(
                f"{key}: learner shape {value.shape} != base policy shape "
                f"{tuple(current[key].shape)}"
            )
    with torch.no_grad():
        for key, value in entries.items():
            current[key].copy_(torch.as_tensor(np.array(value), dtype=current[key].dtype))


# -- JAX modules -----------------------------------------------------------


def _activation(name: str) -> Any:
    import flax.linen as nn

    table = {"elu": nn.elu, "relu": nn.relu, "tanh": nn.tanh, "selu": nn.selu,
             "lrelu": nn.leaky_relu, "silu": nn.silu, "gelu": nn.gelu}
    if name not in table:
        raise BaseFinetuneError(f"unsupported actor activation {name!r}")
    return table[name]


def _actor_rows(observations: Mapping[str, Any]) -> Any:
    rows = observations[ACTOR_KEY]
    # serl's frame-stack axis (T=1) sits between batch and features.
    if rows.ndim >= 2 and rows.shape[-2] == 1:
        rows = rows.reshape(rows.shape[:-2] + (rows.shape[-1],))
    return rows


def _make_actor(arch: ActorArchitecture, config: BaseFinetuneConfig):
    import distrax
    import flax.linen as nn
    import jax
    import jax.numpy as jnp

    activation = _activation(arch.activation)

    class LSTMWeights(nn.Module):
        """Torch-layout LSTM weights for one layer (gate order i, f, g, o)."""

        input_size: int
        hidden: int

        @nn.compact
        def __call__(self):
            init = nn.initializers.lecun_normal()
            return {
                "w_ih": self.param("w_ih", init, (self.input_size, 4 * self.hidden)),
                "w_hh": self.param("w_hh", init, (self.hidden, 4 * self.hidden)),
                "b_ih": self.param("b_ih", nn.initializers.zeros, (4 * self.hidden,)),
                "b_hh": self.param("b_hh", nn.initializers.zeros, (4 * self.hidden,)),
            }

    class BaseActor(nn.Module):
        """One step of the RSL-RL recurrent actor, from a stored LSTM state."""

        @nn.compact
        def __call__(self, observations, temperature: float = 1.0, train: bool = False):
            x = _actor_rows(observations)
            obs = x[..., :POLICY_INPUT_WIDTH]
            recurrent = x[..., POLICY_INPUT_WIDTH:]
            if arch.normalizer_eps is not None:
                mean = self.param("obs_mean", nn.initializers.zeros, (POLICY_INPUT_WIDTH,))
                std = self.param("obs_std", nn.initializers.ones, (POLICY_INPUT_WIDTH,))
                # Frozen: the checkpoint's statistics, never trained.
                obs = (obs - jax.lax.stop_gradient(mean)) / (
                    jax.lax.stop_gradient(std) + arch.normalizer_eps
                )
            half = arch.layers * arch.hidden
            h_all = recurrent[..., :half].reshape(recurrent.shape[:-1] + (arch.layers, arch.hidden))
            c_all = recurrent[..., half:].reshape(recurrent.shape[:-1] + (arch.layers, arch.hidden))
            inputs = obs
            for layer in range(arch.layers):
                params = LSTMWeights(inputs.shape[-1], arch.hidden, name=f"lstm_{layer}")()
                gates = (
                    inputs @ params["w_ih"] + params["b_ih"]
                    + h_all[..., layer, :] @ params["w_hh"] + params["b_hh"]
                )
                i, f, g, o = jnp.split(gates, 4, axis=-1)
                c = jax.nn.sigmoid(f) * c_all[..., layer, :] + jax.nn.sigmoid(i) * jnp.tanh(g)
                inputs = jax.nn.sigmoid(o) * jnp.tanh(c)
            out = inputs
            for position, size in enumerate(arch.mlp_dims):
                out = activation(nn.Dense(size, name=f"dense_{position}")(out))
            last = len(arch.mlp_dims)
            if arch.std_source.startswith("state"):
                head = nn.Dense(2 * ACTION_DIM, name=f"dense_{last}")(out)
                means, raw = head[..., :ACTION_DIM], head[..., ACTION_DIM:]
                stds = jnp.exp(raw) if arch.std_source == "state_log" else raw
            else:
                means = nn.Dense(ACTION_DIM, name=f"dense_{last}")(out)
                value = self.param(arch.std_source, nn.initializers.zeros, (ACTION_DIM,))
                stds = jnp.exp(value) if arch.std_source == "log_std" else value
                stds = jnp.broadcast_to(stds, means.shape)
            stds = jnp.clip(stds, config.std_min, config.std_max) * jnp.sqrt(temperature)
            return distrax.MultivariateNormalDiag(loc=means, scale_diag=stds)

    return BaseActor


def _make_critic(image_keys: tuple[str, ...]):
    """The residual's critic: ResNet-10 encoder + state, as ``make_sac_pixel_agent`` builds it."""
    from functools import partial

    import flax.linen as nn
    from serl_launcher.common.encoding import EncodingWrapper
    from serl_launcher.networks.actor_critic_nets import Critic, ensemblize
    from serl_launcher.networks.mlp import MLP
    from serl_launcher.vision.resnet_v1 import PreTrainedResNetEncoder, resnetv1_configs

    pretrained = resnetv1_configs["resnetv1-10-frozen"](pre_pooling=True, name="pretrained_encoder")
    encoders = {
        key: PreTrainedResNetEncoder(
            pooling_method="spatial_learned_embeddings",
            num_spatial_blocks=8,
            bottleneck_dim=256,
            pretrained_encoder=pretrained,
            name=f"encoder_{key}",
        )
        for key in image_keys
    }
    encoder = EncodingWrapper(
        encoder=encoders, use_proprio=True, enable_stacking=True, image_keys=image_keys
    )
    backbone = ensemblize(
        partial(MLP, activations=nn.tanh, use_layer_norm=True, hidden_dims=[256, 256],
                activate_final=True),
        2,
    )(name="critic_ensemble")
    return Critic(encoder=encoder, network=backbone, name="critic")


def _load_pretrained_encoder(agent: Any, image_keys: tuple[str, ...]) -> Any:
    """serl's ``load_resnet10_params``, for an encoder that lives in the critic."""
    import pickle

    from .residual_agent import ensure_resnet10_cached
    from .serl_compat import resnet10_pickle_compat

    path = ensure_resnet10_cached()
    if not path.is_file():
        from serl_launcher.utils.train_utils import load_resnet10_params

        # Let serl download it; it only writes the actor's encoder, so ignore that result.
        with resnet10_pickle_compat():
            try:
                load_resnet10_params(agent, image_keys)
            except KeyError:
                pass
    with resnet10_pickle_compat(), path.open("rb") as handle:
        weights = pickle.load(handle)
    params = agent.state.params
    for key in image_keys:
        encoder = params["modules_critic"]["encoder"][f"encoder_{key}"]
        # The ResNet is one module shared by every camera; its parameters sit
        # under the first camera's encoder only.
        encoder = encoder.get("pretrained_encoder", encoder)
        for name in list(encoder):
            if name in weights:
                encoder[name] = weights[name]
    return agent.replace(state=agent.state.replace(params=params, target_params=params))


def make_base_agent(
    spec: BaseObservationSpec,
    arch: ActorArchitecture,
    config: BaseFinetuneConfig,
    *,
    torch_state: Optional[Mapping[str, Any]] = None,
    seed: int = 0,
    image_size: int = 256,
    discount: float = 0.97,
    reward_bias: float = 0.0,
    target_entropy: Optional[float] = None,
    pretrained_encoder: bool = True,
    vision: Any = None,
) -> Any:
    """The SAC agent whose actor is the base policy, initialised from ``torch_state``."""
    import jax
    import jax.numpy as jnp
    from flax.core import freeze, unfreeze
    from serl_launcher.agents.continuous.sac import SACAgent
    from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
    from serl_launcher.utils.launcher import make_batch_augmentation_func

    if spec.recurrent_width != arch.recurrent_width:
        raise BaseFinetuneError(
            f"recorded recurrent state is {spec.recurrent_width} wide but the "
            f"checkpoint's LSTM needs {arch.recurrent_width}"
        )
    image_keys = tuple(spec.image_keys)
    # Leading axis is serl's frame-stack axis (T=1), not a batch axis.
    sample = {
        "state": jnp.zeros((1, spec.state_dim()), jnp.float32),
        ACTOR_KEY: jnp.zeros((1, spec.actor_width), jnp.float32),
        **{key: jnp.zeros((1, image_size, image_size, 3), jnp.uint8) for key in image_keys},
    }
    agent = SACAgent.create(
        jax.random.PRNGKey(seed),
        sample,
        jnp.zeros((ACTION_DIM,), jnp.float32),
        actor_def=_make_actor(arch, config)(name="actor"),
        critic_def=_make_critic(image_keys),
        temperature_def=GeqLagrangeMultiplier(
            init_value=config.temperature_init,
            constraint_shape=(),
            constraint_type="geq",
            name="temperature",
        ),
        actor_optimizer_kwargs={"learning_rate": config.actor_learning_rate},
        critic_optimizer_kwargs={"learning_rate": config.critic_learning_rate},
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        image_keys=image_keys,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )
    if pretrained_encoder:
        agent = _load_pretrained_encoder(agent, image_keys)
    from .vision_augment import with_online_augmentation

    # ``vision`` replaces the critic's 4 px random shift when enabled.
    agent = with_online_augmentation(agent, image_keys, vision)
    if torch_state is None:
        return agent
    params = unfreeze(agent.state.params)
    actor = params["modules_actor"]
    for key, value in torch_actor_to_flax(torch_state, arch).items():
        if not isinstance(value, dict):
            if np.shape(actor[key]) != np.shape(value):
                raise BaseFinetuneError(f"{key}: shape {np.shape(value)} != {np.shape(actor[key])}")
            actor[key] = jnp.asarray(value)
            continue
        for name, array in value.items():
            if np.shape(actor[key][name]) != np.shape(array):
                raise BaseFinetuneError(
                    f"actor {key}/{name}: checkpoint {np.shape(array)} != {np.shape(actor[key][name])}"
                )
            actor[key][name] = jnp.asarray(array)
    params = freeze(params) if not isinstance(agent.state.params, dict) else params
    # Adam's state is zero-initialised and shape-only, so it carries over.
    return agent.replace(state=agent.state.replace(params=params, target_params=params))


def load_base_checkpoint(phase1_config: str, *, device: str = "cpu") -> tuple[dict, ActorArchitecture]:
    """The base policy's Torch actor weights and architecture, via phase1_live.yaml."""
    from pathlib import Path

    from sparr_phase1_collection.checkpoint import load_yaml_mapping
    from sparr_phase1_collection.configuration import CollectionConfig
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
    runtime = load_rsl_rl_policy(
        paths["checkpoint"], agent_yaml=paths["agent_yaml"], env_yaml=paths["env_yaml"],
        device=device,
    )
    return torch_model_architecture(runtime, load_yaml_mapping(paths["agent_yaml"]))


def torch_model_architecture(runtime: Any, agent_config: Mapping[str, Any]) -> tuple[dict, ActorArchitecture]:
    """``(state_dict, architecture)`` of a loaded ``RslRlPolicyRuntime``."""
    model = runtime._model
    actor = agent_config.get("actor") or agent_config.get("policy") or {}
    activation = str(actor.get("activation", "elu"))
    distribution = actor.get("distribution_cfg") or {}
    std_type = str(distribution.get("std_type", actor.get("noise_std_type", "scalar")))
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    arch = actor_architecture(state, activation=activation,
                              action_clip=runtime.spec.training_action_clip)
    if arch.std_source.startswith("state"):
        arch = ActorArchitecture(**{**arch.__dict__,
                                    "std_source": "state_log" if std_type == "log" else "state_scalar"})
    eps = getattr(getattr(model, "actor_obs_normalizer", None), "eps", None)
    if eps is not None:
        arch = ActorArchitecture(**{**arch.__dict__, "normalizer_eps": float(eps)})
    return state, arch
