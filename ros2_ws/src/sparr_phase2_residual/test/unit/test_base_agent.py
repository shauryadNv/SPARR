"""Fine-tuning the base policy: the JAX actor must be the RSL-RL actor."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")

from sparr_phase2_residual.base_agent import (  # noqa: E402
    ACTOR_KEY,
    BaseFinetuneConfig,
    BaseFinetuneError,
    actor_architecture,
    actor_input,
    base_spec,
    flax_actor_to_torch,
    load_into_torch_model,
    make_base_agent,
    recurrent_vector,
)
from sparr_phase2_residual.observation_spec import ResidualObservationSpec  # noqa: E402
from sparr_phase2_residual.config import Phase2Config, Phase2ConfigError  # noqa: E402

LAYERS, HIDDEN = 2, 8
CONFIG = BaseFinetuneConfig(enabled=True, std_min=1e-6, std_max=100.0)
IMG = 32  # the ResNet is fully convolutional
CRITIC = ResidualObservationSpec(image_keys=("wrist_1", "wrist_2"))


def rsl_model(seed=0):
    from rsl_rl.modules import ActorCriticRecurrent
    from tensordict import TensorDict

    torch.manual_seed(seed)
    obs = TensorDict({"policy": torch.zeros(1, 18), "critic": torch.zeros(1, 20)}, batch_size=[1])
    model = ActorCriticRecurrent(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 6,
        actor_obs_normalization=True, actor_hidden_dims=[16, 8], critic_hidden_dims=[8],
        rnn_hidden_dim=HIDDEN, rnn_num_layers=LAYERS, state_dependent_std=True,
        noise_std_type="log", activation="elu",
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.3)
        model.actor_obs_normalizer._mean.normal_()
        model.actor_obs_normalizer._std.uniform_(0.5, 2.0)
    model.eval()
    return model


def setup(seed=0):
    model = rsl_model(seed)
    state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    arch = actor_architecture(state, activation="elu", action_clip=1.0)
    spec = base_spec(CRITIC, arch.recurrent_width)
    agent = make_base_agent(spec, arch, CONFIG, torch_state=state, image_size=IMG)
    return model, arch, spec, agent


@pytest.fixture(scope="module")
def built():
    return setup()


def torch_step(model, obs, h, c):
    from tensordict import TensorDict

    model.memory_a.hidden_state = (torch.as_tensor(h), torch.as_tensor(c))
    with torch.no_grad():
        model.act(TensorDict({"policy": torch.as_tensor(obs)[None]}, batch_size=[1]))
    return model.action_mean.numpy()[0], model.action_std.numpy()[0]


def jax_step(agent, spec, obs, h, c, rng):
    """The actor's distribution; the critic-only inputs are random, and must not matter."""
    import jax.numpy as jnp

    observation = {
        ACTOR_KEY: jnp.asarray(actor_input(obs, h, c)[None, None]),
        "state": jnp.asarray(rng.normal(size=(1, 1, spec.state_dim())).astype(np.float32)),
        **{k: jnp.asarray(rng.integers(0, 255, (1, 1, IMG, IMG, 3), dtype=np.uint8))
           for k in spec.image_keys},
    }
    dist = agent.forward_policy(observation, train=False)
    return np.asarray(dist.mean())[0], np.asarray(dist.stddev())[0]


def test_the_jax_actor_reproduces_the_torch_actor_from_a_stored_state(built):
    model, arch, spec, agent = built
    assert (arch.layers, arch.hidden, arch.mlp_dims) == (LAYERS, HIDDEN, (16, 8))
    rng = np.random.default_rng(0)
    for _ in range(5):
        obs = rng.normal(size=18).astype(np.float32)
        h = rng.normal(size=(LAYERS, 1, HIDDEN)).astype(np.float32)
        c = rng.normal(size=(LAYERS, 1, HIDDEN)).astype(np.float32)
        mean_t, std_t = torch_step(model, obs, h, c)
        mean_j, std_j = jax_step(agent, spec, obs, h, c, rng)
        assert np.allclose(mean_j, mean_t, atol=1e-5)
        assert np.allclose(std_j, std_t, rtol=1e-5)


def test_weights_round_trip_and_reach_the_robots_torch_model():
    import jax

    model, arch, spec, agent = setup(seed=1)
    actor = jax.device_get(agent.state.params["modules_actor"])
    back = flax_actor_to_torch(actor, arch)
    for key, value in back.items():
        assert np.array_equal(value, model.state_dict()[key].numpy()), key

    # Perturb the learner's actor and push it into a differently seeded model.
    moved = {
        k: (v if k.startswith("obs_") else jax.tree_util.tree_map(lambda x: np.asarray(x) * 1.1, v))
        for k, v in actor.items()
    }
    params = {**jax.device_get(agent.state.params), "modules_actor": moved}
    target = rsl_model(seed=7)
    with torch.no_grad():  # the normalizer is frozen and not transferred
        target.actor_obs_normalizer._mean.copy_(model.actor_obs_normalizer._mean)
        target.actor_obs_normalizer._std.copy_(model.actor_obs_normalizer._std)
    load_into_torch_model(target, params, arch)
    moved_agent = agent.replace(state=agent.state.replace(params=params))
    rng = np.random.default_rng(3)
    obs = rng.normal(size=18).astype(np.float32)
    h = rng.normal(size=(LAYERS, 1, HIDDEN)).astype(np.float32)
    c = rng.normal(size=(LAYERS, 1, HIDDEN)).astype(np.float32)
    assert np.allclose(torch_step(target, obs, h, c)[0],
                       jax_step(moved_agent, spec, obs, h, c, rng)[0], atol=1e-5)


def test_the_critic_is_the_residuals_and_its_encoder_is_pretrained(built):
    import pickle

    from sparr_phase2_residual.residual_agent import ensure_resnet10_cached
    from sparr_phase2_residual.serl_compat import resnet10_pickle_compat

    _, _, _, agent = built
    params = agent.state.params
    assert "encoder" not in params["modules_actor"]  # the actor sees no images
    encoders = params["modules_critic"]["encoder"]
    assert set(encoders) >= {"encoder_wrist_1", "encoder_wrist_2"}
    with resnet10_pickle_compat(), ensure_resnet10_cached().open("rb") as handle:
        weights = pickle.load(handle)
    loaded = encoders["encoder_wrist_1"]["pretrained_encoder"]
    name = next(k for k in loaded if k in weights)
    assert jax_tree_equal(loaded[name], weights[name])
    assert agent.config["image_keys"] == ("wrist_1", "wrist_2")
    assert agent.config["augmentation_function"] is not None


def jax_tree_equal(a, b):
    import jax

    return jax.tree_util.tree_all(
        jax.tree_util.tree_map(lambda x, y: np.array_equal(np.asarray(x), np.asarray(y)), a, b)
    )


def test_an_update_is_finite_and_warmup_leaves_the_actor_alone(built):
    import jax
    from flax.core import freeze

    from sparr_phase2_residual.learner import ALL_NETWORKS, CRITIC_ONLY

    _, _, spec, agent = built
    rng = np.random.default_rng(0)
    n = 8

    def observation(with_images=True):
        out = {
            "state": rng.normal(size=(n, 1, spec.state_dim())).astype(np.float32),
            ACTOR_KEY: rng.normal(size=(n, 1, spec.actor_width)).astype(np.float32),
        }
        if with_images:  # obs and next frames packed, as the buffer samples them
            for key in spec.image_keys:
                out[key] = rng.integers(0, 255, (n, 2, IMG, IMG, 3), dtype=np.uint8)
        return out

    batch = freeze({
        "observations": observation(),
        "next_observations": observation(with_images=False),
        "actions": rng.normal(size=(n, 6)).astype(np.float32),
        "rewards": np.zeros(n, np.float32), "masks": np.ones(n, np.float32),
        "dones": np.zeros(n, bool),
    })
    before = jax.device_get(agent.state.params["modules_actor"])
    critic_before = jax.device_get(agent.state.params["modules_critic"])
    warm, info = agent.update(batch, networks_to_update=CRITIC_ONLY)
    after = jax.device_get(warm.state.params["modules_actor"])
    assert jax_tree_equal(before, after)
    assert not jax_tree_equal(critic_before, jax.device_get(warm.state.params["modules_critic"]))
    assert np.isfinite(float(info["critic"]["critic_loss"]))
    trained, info = warm.update(batch, networks_to_update=ALL_NETWORKS)
    moved = jax.device_get(trained.state.params["modules_actor"])
    assert not np.array_equal(moved["dense_0"]["kernel"], before["dense_0"]["kernel"])
    # the frozen observation normalizer never trains
    assert np.array_equal(moved["obs_mean"], before["obs_mean"])
    assert np.isfinite(float(info["actor"]["actor_loss"]))


def test_a_recurrent_width_mismatch_is_refused(built):
    model, arch, _, _ = built
    state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    with pytest.raises(BaseFinetuneError, match="recurrent"):
        make_base_agent(base_spec(CRITIC, 4), arch, CONFIG, torch_state=state, image_size=IMG)


def test_base_finetune_config_and_its_exclusions():
    config = Phase2Config.from_mapping({"base_finetune": {"enabled": True, "actor_learning_rate": 1e-5}})
    assert config.finetunes_base and config.base_finetune.actor_learning_rate == 1e-5
    assert "critic images: wrist_1" in config.describe()
    assert not Phase2Config.from_mapping({}).finetunes_base
    with pytest.raises(Phase2ConfigError, match="disable them or base_finetune"):
        Phase2Config.from_mapping({
            "base_finetune": {"enabled": True},
            "residual": {"augmentation": {"offset": {"enabled": True}}},
        })
    with pytest.raises(Phase2ConfigError, match="unknown"):
        Phase2Config.from_mapping({"base_finetune": {"enable": True}})


def test_base_spec_layout():
    spec = base_spec(CRITIC, 1024)
    assert spec.state_dim() == 19 and spec.image_keys == ("wrist_1", "wrist_2")
    assert spec.extra_observations() == {ACTOR_KEY: 1042}
    assert "actor base_policy [0:18] policy_input, [18:1042] recurrent" in spec.describe()


def test_demo_export_writes_base_transitions(tmp_path):
    import h5py

    from sparr_phase2_residual.demo_export import export_demos, recurrent_width

    steps, n_obs = 4, 5
    rng = np.random.default_rng(0)
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        f.attrs["closed_cleanly"] = True
        trial = f.create_group("trials").create_group("trial_000000")
        trial.attrs.update({"accepted": True, "complete": True, "export_eligible": True})
        trial["observations/policy/input"] = rng.normal(size=(n_obs, 18)).astype(np.float32)
        trial["observations/robot/flange_pose_world_xyzw"] = rng.normal(size=(n_obs, 7))
        trial["observations/robot/ext_wrench_tcp"] = rng.normal(size=(n_obs, 6))
        trial["observations/robot/tcp_pose_world_xyzw"] = np.c_[
            np.arange(n_obs) * 0.01, np.zeros((n_obs, 5)), np.ones(n_obs)]
        trial["observations/camera/wrist_1/rgb"] = rng.integers(0, 255, (n_obs, 8, 8, 3), dtype=np.uint8)
        for name in ("hidden_in", "cell_in", "hidden_out", "cell_out"):
            trial[f"actions/policy/recurrent_{name}"] = rng.normal(size=(steps, LAYERS, HIDDEN)).astype(np.float32)
        trial["actions/policy/sample_raw_normalized"] = rng.normal(size=(steps, 6)).astype(np.float32)
        trial["actions/policy/mu_raw_normalized"] = rng.normal(size=(steps, 6)).astype(np.float32)
        trial["actions/mapping/observation_index"] = np.arange(steps)
        trial["labels/residual_effective_software_action_minus_raw_mean"] = np.zeros((steps, 6), np.float32)
        trial["labels/command_valid"] = np.ones(steps, bool)

    assert recurrent_width([path]) == 2 * LAYERS * HIDDEN
    spec = base_spec(ResidualObservationSpec(), 2 * LAYERS * HIDDEN)
    demos, stats = export_demos([path], spec)
    assert stats.trials_exported == 1 and len(demos) == steps
    with h5py.File(path, "r") as f:
        t = f["trials/trial_000000"]
        first = demos[0]["observations"]
        # the critic gets the residual's state (base mean included) and images
        assert first["state"].shape == (1, 19)
        assert np.allclose(first["state"][0, 13:19], t["actions/policy/mu_raw_normalized"][0])
        assert first["wrist_1"].shape == (1, 8, 8, 3)
        # the actor gets the policy input and the LSTM state going into the step
        assert np.allclose(first[ACTOR_KEY][0], actor_input(
            t["observations/policy/input"][0], t["actions/policy/recurrent_hidden_in"][0],
            t["actions/policy/recurrent_cell_in"][0]))
        assert np.array_equal(demos[1]["actions"], t["actions/policy/sample_raw_normalized"][1])
        terminal = demos[-1]["next_observations"][ACTOR_KEY][0]
        assert np.allclose(terminal[18:], recurrent_vector(
            t["actions/policy/recurrent_hidden_out"][-1], t["actions/policy/recurrent_cell_out"][-1]))
