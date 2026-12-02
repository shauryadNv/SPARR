"""Open-loop replay of recorded trials: selection, planning and per-step commands."""

import json

import h5py
import numpy as np
import pytest

from sparr_phase1_collection.demo_replay import (
    DemoReplayConfig,
    ReplayConfigError,
    ReplayTally,
    describe_mismatch,
    RecordedPolicy,
    load_trials,
    plan,
    replay_step,
    trial_attrs,
)
from sparr_phase1_collection.pose_math import Pose, apply_world_pose_delta

SCALE = np.full(3, 0.002)
IDENTITY = [0.0, 0.0, 0.0, 1.0]


def write_session(path, trials):
    """``trials``: list of dicts with accepted/complete/steps/invalid_from."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        group = f.create_group("trials")
        for index, spec in enumerate(trials):
            steps = spec.get("steps", 5)
            t = group.create_group(f"trial_{index:06d}")
            t.attrs["accepted"] = spec.get("accepted", True)
            t.attrs["complete"] = spec.get("complete", True)
            t.attrs["trial_uuid"] = f"uuid-{index}"
            t.attrs["taught_reset_flange_pose_world_xyzw"] = [0.5, 0.1, 0.35] + IDENTITY
            t.attrs["randomized_start_flange_pose_world_xyzw"] = [0.5 + index * 0.001, 0.1, 0.35] + IDENTITY
            t.attrs["start_offset_xyz_rpy"] = [index * 0.001, 0, 0, 0, 0, 0]
            t.attrs["socket_policy_offset_xyz_rpy"] = [0.0] * 6
            flange = np.c_[0.5 + np.arange(steps + 1) * 0.001, np.full(steps + 1, 0.1),
                           np.full(steps + 1, 0.35), np.tile(IDENTITY, (steps + 1, 1))]
            actions = rng.uniform(-1, 1, (steps, 6))
            targets = np.asarray([
                apply_world_pose_delta(Pose.from_vector(flange[k]), actions[k, :3] * SCALE,
                                       actions[k, 3:] * SCALE).as_vector()
                for k in range(steps)
            ])
            t["observations/robot/flange_pose_world_xyzw"] = flange
            t["observations/task/socket_root_exact_world_xyzw"] = np.tile([0.52, 0.1, 0.25] + IDENTITY, (steps + 1, 1))
            t["observations/task/socket_root_policy_world_xyzw"] = np.tile([0.521, 0.1, 0.25] + IDENTITY, (steps + 1, 1))
            t["actions/action/effective_software_flange_target_world_xyzw"] = targets
            t["actions/action/effective_software_action_normalized"] = actions.astype(np.float32)
            valid = np.ones(steps, bool)
            if "invalid_from" in spec:
                valid[spec["invalid_from"]:] = False
            t["labels/command_valid"] = valid
            t["actions/timing/step_start_monotonic_ns"] = np.arange(steps, dtype=np.int64) * 66_666_667
            for name in ("mu_raw_normalized", "std_raw_normalized", "sample_raw_normalized"):
                t[f"actions/policy/{name}"] = rng.normal(size=(steps, 6)).astype(np.float32)
            for name in ("hidden_in", "cell_in", "hidden_out", "cell_out"):
                t[f"actions/policy/recurrent_{name}"] = rng.normal(size=(steps, 2, 3)).astype(np.float32)
    return path


def test_successful_complete_trials_are_selected(tmp_path):
    path = write_session(tmp_path / "a.h5", [
        {}, {"accepted": False}, {"complete": False}, {"invalid_from": 3}, {"invalid_from": 0},
    ])
    trials, notes = load_trials([tmp_path])
    assert [t.trial_name for t in trials] == ["trial_000000", "trial_000003"]
    assert trials[1].steps == 3  # only the commanded prefix
    assert any("incomplete" in n for n in notes) and any("no commanded step" in n for n in notes)
    assert trials[0].control_period_s == pytest.approx(1 / 15, rel=1e-3)
    everything, _ = load_trials([path], successful_only=False)
    assert len(everything) == 3
    assert len(load_trials([path], max_trials=1)[0]) == 1


def test_partial_files_are_ignored_in_a_directory(tmp_path):
    write_session(tmp_path / "a.h5", [{}])
    write_session(tmp_path / "b.partial.h5", [{}])
    assert len(load_trials([tmp_path])[0]) == 1


def test_a_missing_source_is_an_error(tmp_path):
    with pytest.raises(ReplayConfigError, match="no such"):
        load_trials([tmp_path / "nope.h5"])


def test_plans_repeat_each_trial(tmp_path):
    write_session(tmp_path / "a.h5", [{}, {}])
    trials, _ = load_trials([tmp_path])
    grouped = [(p.trial.trial_name[-1], p.repeat) for p in plan(trials, 2, "grouped")]
    assert grouped == [("0", 0), ("0", 1), ("1", 0), ("1", 1)]
    interleaved = [(p.trial.trial_name[-1], p.repeat) for p in plan(trials, 2, "interleaved")]
    assert interleaved == [("0", 0), ("1", 0), ("0", 1), ("1", 1)]
    assert [p.index for p in plan(trials, 2, "grouped")] == [0, 1, 2, 3]


@pytest.mark.parametrize("mode", ["absolute", "relative"])
def test_on_the_recorded_trajectory_both_modes_reproduce_the_recording(tmp_path, mode):
    write_session(tmp_path / "a.h5", [{"steps": 6}])
    (trial,), _ = load_trials([tmp_path])
    with h5py.File(tmp_path / "a.h5") as f:
        flange = f["trials/trial_000000/observations/robot/flange_pose_world_xyzw"][:]
    for k in range(trial.steps):
        step = replay_step(trial, k, Pose.from_vector(flange[k]), mode=mode,
                           position_scale=SCALE, orientation_scale=SCALE)
        assert step.recorded
        assert np.allclose(step.flange_target.as_vector(), trial.flange_targets[k], atol=1e-9)
        assert np.allclose(step.normalized_action, trial.normalized_actions[k], atol=1e-6)


def test_absolute_mode_aims_at_the_recorded_target_from_anywhere(tmp_path):
    write_session(tmp_path / "a.h5", [{}])
    (trial,), _ = load_trials([tmp_path])
    elsewhere = Pose.from_vector([0.49, 0.11, 0.36] + IDENTITY)
    step = replay_step(trial, 2, elsewhere, mode="absolute", position_scale=SCALE, orientation_scale=SCALE)
    assert np.allclose(step.flange_target.as_vector(), trial.flange_targets[2])
    reached = apply_world_pose_delta(elsewhere, step.normalized_action[:3] * SCALE,
                                     step.normalized_action[3:] * SCALE)
    assert np.allclose(reached.as_vector(), trial.flange_targets[2], atol=1e-9)


def test_past_the_recording_absolute_holds_the_target_and_relative_holds_still(tmp_path):
    write_session(tmp_path / "a.h5", [{"steps": 3}])
    (trial,), _ = load_trials([tmp_path])
    here = Pose.from_vector([0.5, 0.1, 0.35] + IDENTITY)
    held = replay_step(trial, 10, here, mode="absolute", position_scale=SCALE, orientation_scale=SCALE)
    assert not held.recorded and np.allclose(held.flange_target.as_vector(), trial.flange_targets[-1])
    still = replay_step(trial, 10, here, mode="relative", position_scale=SCALE, orientation_scale=SCALE)
    assert np.allclose(still.flange_target.as_vector(), here.as_vector())


def test_config_parsing_and_validation(tmp_path):
    config = DemoReplayConfig.from_mapping({"replay": {"sources": ["a"], "repeats": 5, "mode": "relative"}})
    assert config.sources == ("a",) and config.repeats == 5
    assert DemoReplayConfig.from_mapping({"replay": {"sources": None}}).sources == ()
    for bad in ({"repeats": 0}, {"mode": "loose"}, {"order": "random"}, {"repetas": 2}):
        with pytest.raises(ReplayConfigError):
            DemoReplayConfig.from_mapping({"replay": bad})
    (tmp_path / "r.yaml").write_text("replay:\n  repeats: 2\n")
    assert DemoReplayConfig.load(tmp_path / "r.yaml").repeats == 2


def test_the_tally_reports_per_trial_success(tmp_path):
    write_session(tmp_path / "a.h5", [{}, {}])
    trials, _ = load_trials([tmp_path])
    tally = ReplayTally()
    for ok in (True, True, False):
        tally.record(trials[0], ok)
    tally.record(trials[1], False)
    summary = tally.summary()
    assert summary["replays"] == 4 and summary["successes"] == 2
    assert summary["per_trial"]["a.h5/trial_000000"]["success_rate"] == pytest.approx(2 / 3)
    assert tally.lines()[-1].startswith("overall: 2/4")
    json.dumps(summary)


def test_a_moved_socket_is_reported(tmp_path):
    write_session(tmp_path / "a.h5", [{}])
    (trial,), _ = load_trials([tmp_path])
    assert describe_mismatch(trial, trial.socket_root_exact) is None
    moved = Pose.from_vector([0.53, 0.1, 0.25] + IDENTITY)
    assert "10.0 mm" in describe_mismatch(trial, moved)
    attrs = trial_attrs(plan([trial], 1, "grouped")[0], DemoReplayConfig())
    assert attrs["replay_source_trial"] == "trial_000000" and attrs["replay_mode"] == "absolute"


def test_the_recorded_policy_replays_the_sources_policy_fields(tmp_path):
    """No inference: every policy field comes from the source, step by step."""
    write_session(tmp_path / "a.h5", [{"steps": 4}])
    (trial,), _ = load_trials([tmp_path])
    cursor = {"trial": None, "step": 0}
    policy = RecordedPolicy(lambda: (cursor["trial"], cursor["step"]))
    policy.reset()
    with pytest.raises(RuntimeError, match="no replay"):
        policy.sample_once(None)
    cursor["trial"] = trial
    with h5py.File(tmp_path / "a.h5") as f:
        g = f["trials/trial_000000/actions/policy"]
        for step in range(6):  # past the end it holds the last recorded step
            k = min(step, 3)
            cursor["step"] = step
            sample = policy.sample_once(None)
            assert np.array_equal(sample.raw_mean, g["mu_raw_normalized"][k])
            assert np.array_equal(sample.raw_std, g["std_raw_normalized"][k])
            assert np.array_equal(sample.raw_sample, g["sample_raw_normalized"][k])
            assert np.array_equal(sample.recurrent_state_in, np.concatenate(
                [g["recurrent_hidden_in"][k].ravel(), g["recurrent_cell_in"][k].ravel()]))
            assert np.array_equal(sample.recurrent_state_out, np.concatenate(
                [g["recurrent_hidden_out"][k].ravel(), g["recurrent_cell_out"][k].ravel()]))


def test_augmented_demo_files_replay_their_own_commands(tmp_path):
    import pickle

    originals = tmp_path / "phase1"
    originals.mkdir()
    write_session(originals / "a.h5", [{"steps": 6}, {"steps": 5}])
    with h5py.File(originals / "a.h5", "a") as f:
        f["metadata/policy_spec/position_scale"] = SCALE
        f["metadata/policy_spec/orientation_scale"] = SCALE
        trial = f["trials/trial_000001"]
        recorded_mean = trial["actions/policy/mu_raw_normalized"][:]
        flange = trial["observations/robot/flange_pose_world_xyzw"][:]
        actions = trial["actions/action/effective_software_action_normalized"][:]
        original_targets = trial["actions/action/effective_software_flange_target_world_xyzw"][:]

    def augmented(uuid, steps, shift, action_change=0.0):
        return [{"dones": i == steps - 1, "rewards": float(i == steps - 1),
                 "infos": {"trial_uuid": uuid, "augmentation": {"kind": "offset"},
                           "aug_source": {"base_mean": recorded_mean[i] + shift,
                                          "effective_action": actions[i] + action_change,
                                          "flange_pose": flange[i],
                                          "socket_root_policy": np.r_[0.53, 0.1, 0.25, IDENTITY]}}}
                for i in range(steps)]

    pkl = tmp_path / "aug.pkl"
    # two copies of trial 1 (truncated to 4 steps), one whose actions were
    # changed, and one of a trial that does not exist
    pkl.write_bytes(pickle.dumps(augmented("uuid-1", 4, 0.5) + augmented("uuid-1", 4, -0.5)
                                 + augmented("uuid-1", 4, 0.0, action_change=0.25)
                                 + augmented("uuid-9", 3, 0.0)))
    trials, notes = load_trials([pkl], originals=[originals])
    assert len(trials) == 3 and any("uuid-9" in n for n in notes)
    first, second, changed = trials
    assert first.steps == 4 and first.original_trial == "trial_000001"
    assert first.trial_name.endswith("copy0") and second.trial_name.endswith("copy1")
    # unchanged actions rebuild the original's targets exactly
    assert np.allclose(first.flange_targets, original_targets[:4], atol=1e-9)
    assert np.allclose(first.normalized_actions, actions[:4])
    # changed actions are replayed as changed: they are read from the augmented file
    assert np.allclose(changed.normalized_actions, actions[:4] + 0.25)
    expected = apply_world_pose_delta(Pose.from_vector(flange[0]), (actions[0][:3] + 0.25) * SCALE,
                                      (actions[0][3:] + 0.25) * SCALE).as_vector()
    assert np.allclose(changed.flange_targets[0], expected)
    assert any("differ from the original" in n for n in notes)
    assert np.allclose(first.policy_mean, recorded_mean[:4] + 0.5)
    assert np.allclose(first.socket_root_policy.position, [0.53, 0.1, 0.25])
    attrs = trial_attrs(plan(trials, 1, "grouped")[0], DemoReplayConfig())
    assert attrs["replay_original_trial"] == "trial_000001" and "offset" in attrs["replay_augmentation"]
    assert attrs["replay_actions_from"] == "augmented file"
    assert load_trials([pkl], originals=[originals], max_trials=1)[0][0].steps == 4
