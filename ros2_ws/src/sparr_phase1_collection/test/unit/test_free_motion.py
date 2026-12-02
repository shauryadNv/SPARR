"""Free-motion recording: configuration, plan, random actions, workspace and guards."""

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from sparr_phase1_collection.free_motion import (
    MODES,
    PARK,
    PHASE_RANDOM,
    PHASE_RECENTER,
    PHASE_REST,
    ActionSequence,
    ContactGuard,
    ContactGuardConfig,
    FreeMotionConfig,
    FreeMotionConfigError,
    SegmentRunner,
    Workspace,
    WorkspaceConfig,
    max_step,
    plan,
    pose_deviation,
)
from sparr_phase1_collection.pose_math import (
    Pose,
    apply_world_pose_delta,
    quaternion_multiply_xyzw,
    rotvec_to_quaternion_xyzw,
)

RATE_HZ = 15.0
#: Tool pointing down, as on the rig: flange z axis along world -z.
DOWN = [1.0, 0.0, 0.0, 0.0]
EEF_OFFSET = (0.0, 0.0, 0.1925)
SOCKET_Z = 0.071


def _center(keypoint_height: float = 0.12) -> Pose:
    """A start pose whose tool keypoint is ``keypoint_height`` above the socket."""
    return Pose([0.48, 0.12, SOCKET_Z + keypoint_height + EEF_OFFSET[2]], DOWN)


def _workspace(center: Pose, config: WorkspaceConfig = WorkspaceConfig()) -> Workspace:
    return Workspace(center, config, eef_offset=EEF_OFFSET, socket_keypoint_z=SOCKET_Z)


def _sequence(mode, *, seed=0, soft=1.0e3, **overrides):
    settings = {
        "max_action": np.ones(6),
        "held_steps": (1, 8),
        "knot_steps": (4, 15),
        "zero_probability": 0.1,
        "saturate_probability": 0.4,
        "step_size": np.full(6, 0.002),
        "soft_limit": np.full(6, soft),
        **overrides,
    }
    return ActionSequence(mode, np.random.default_rng(seed), **settings)


# ---- configuration ---------------------------------------------------------


def test_shipped_config_matches_the_defaults():
    path = Path(__file__).resolve().parents[5] / "free_motion_live.yaml"
    assert FreeMotionConfig.load(path) == FreeMotionConfig()


def test_config_broadcasts_and_converts():
    config = FreeMotionConfig.from_mapping(
        {"free_motion": {"max_action": 0.5, "modes": "held", "workspace": {"half_extent_m": 0.02}}}
    )
    assert config.max_action == (0.5,) * 6
    assert config.modes == ("held",)
    assert config.workspace.half_extent_m == (0.02, 0.02, 0.02)
    assert config.contact_guard == ContactGuardConfig()


@pytest.mark.parametrize(
    "values",
    [
        {"bogus": 1},
        {"workspace": {"bogus": 1}},
        {"action_scales": [0.0]},
        {"action_scales": [0.02]},
        {"action_scales": [0.002, 0.002]},
        {"modes": ["held", "random"]},
        {"held_steps": [0, 3]},
        {"smooth_knot_steps": [1, 3]},
        {"zero_probability": 0.7, "saturate_probability": 0.4},
        {"max_action": 1.5},
        {"cycles": 0},
        {"workspace": {"hard_margin_m": -0.001}},
        {"contact_guard": {"consecutive_ticks": 0}},
    ],
)
def test_config_rejects_bad_values(values):
    with pytest.raises(FreeMotionConfigError):
        FreeMotionConfig.from_mapping({"free_motion": values})


# ---- plan ------------------------------------------------------------------


def test_plan_runs_every_pair_once_per_cycle_then_parks():
    config = replace(FreeMotionConfig(), cycles=3, segment_duration_s=2.0)
    segments = plan(config, RATE_HZ)
    pairs = {(s, m) for s in config.action_scales for m in config.modes}
    assert len(segments) == 3 * len(pairs) + 1
    for cycle in range(3):
        in_cycle = [s for s in segments if s.cycle == cycle]
        assert {(s.action_scale, s.mode) for s in in_cycle} == pairs
        assert all(s.random_steps == 30 for s in in_cycle)
    assert segments[-1].mode == PARK and segments[-1].random_steps == 0
    assert [s.index for s in segments] == list(range(len(segments)))
    assert plan(config, RATE_HZ) == segments


# ---- random actions ----------------------------------------------------------


def test_held_actions_are_piecewise_constant_with_holds_in_range():
    sequence = _sequence("held", held_steps=(2, 5))
    actions = np.array([sequence.next_action(np.zeros(6))[0] for _ in range(2000)])
    changes = np.flatnonzero(np.any(np.diff(actions, axis=0) != 0.0, axis=1)) + 1
    runs = np.diff(np.concatenate([[0], changes]))
    # A run can only look longer when two draws happen to coincide.
    assert runs.min() >= 2
    assert np.percentile(runs, 90) <= 5
    assert np.abs(actions).max() <= 1.0


def test_level_distribution_follows_zero_and_saturate_probabilities():
    sequence = _sequence("held", held_steps=(1, 1), max_action=np.full(6, 0.5))
    actions = np.array([sequence.next_action(np.zeros(6))[0] for _ in range(5000)])
    assert np.mean(actions == 0.0) == pytest.approx(0.1, abs=0.02)
    assert np.mean(np.abs(actions) == 0.5) == pytest.approx(0.4, abs=0.02)
    assert np.abs(actions).max() == 0.5


def test_smooth_actions_start_from_zero_and_change_gradually():
    sequence = _sequence("smooth", knot_steps=(4, 15))
    actions = np.array([sequence.next_action(np.zeros(6))[0] for _ in range(3000)])
    # A half-cosine ramp over L >= 4 ticks moves at most pi / L per tick.
    assert np.abs(actions[0]).max() <= 0.5 * (1.0 - math.cos(math.pi / 4)) + 1e-12
    assert np.abs(np.diff(actions, axis=0)).max() <= math.pi / 4 + 1e-9
    assert np.abs(actions).max() <= 1.0
    # Saturated knots are reached, so the motion covers the full action range.
    assert np.mean(np.abs(actions) > 0.99) > 0.05


@pytest.mark.parametrize("mode", MODES)
def test_actions_never_push_further_out_at_the_box_edge(mode):
    soft = np.full(6, 0.01)
    for side in (1.0, -1.0):
        sequence = _sequence(mode, soft=0.01, seed=3)
        deviation = np.zeros(6)
        deviation[0] = side * soft[0]
        for _ in range(500):
            action, mirrored = sequence.next_action(deviation)
            assert side * action[0] <= 0.0
            assert not np.any(mirrored[1:])


@pytest.mark.parametrize("mode", MODES)
def test_sequences_are_reproducible(mode):
    a, b, other = _sequence(mode, seed=7), _sequence(mode, seed=7), _sequence(mode, seed=8)
    first = np.array([a.next_action(np.zeros(6))[0] for _ in range(200)])
    np.testing.assert_array_equal(first, [b.next_action(np.zeros(6))[0] for _ in range(200)])
    assert not np.array_equal(first, [other.next_action(np.zeros(6))[0] for _ in range(200)])


# ---- segment phases ------------------------------------------------------------


def test_segment_recenters_rests_then_moves_and_ends():
    config = replace(FreeMotionConfig(), segment_duration_s=1.0, rest_s=0.2)
    segment = plan(config, RATE_HZ)[0]
    center = _center()
    runner = SegmentRunner(segment, config, center=center, control_rate_hz=RATE_HZ)
    away = Pose(
        center.position + [0.01, 0.0, 0.0],
        quaternion_multiply_xyzw(rotvec_to_quaternion_xyzw([0, 0, 0.01]), center.quaternion_xyzw),
    )
    command = runner.step(away)
    assert command.phase == PHASE_RECENTER
    # Back towards the start, each axis saturating on its own like the policy's.
    np.testing.assert_allclose(command.action, [-1, 0, 0, 0, 0, -1], atol=1e-9)
    # Within one step (and outside the tolerance) the target is the start pose itself.
    near = Pose(center.position + [segment.action_scale, 0.0, 0.0], center.quaternion_xyzw)
    command = runner.step(near)
    assert command.phase == PHASE_RECENTER
    target = apply_world_pose_delta(near, command.action[:3] * segment.action_scale, np.zeros(3))
    np.testing.assert_allclose(target.position, center.position, atol=1e-12)
    phases = [runner.step(center) for _ in range(3 + 15 + 2)]
    assert [c.phase for c in phases[:3]] == [PHASE_REST] * 3
    assert all(not c.action.any() for c in phases[:3])
    assert [c.phase for c in phases[3:18]] == [PHASE_RANDOM] * 15
    assert phases[18] is None and phases[19] is None
    assert runner.recenter_converged is True
    assert runner.phase_counts[:3] == [2, 3, 15]


def test_recentering_gives_up_after_its_timeout():
    config = replace(FreeMotionConfig(), recenter_timeout_s=0.2, rest_s=0.0)
    segment = plan(config, RATE_HZ)[-1]
    center = _center()
    runner = SegmentRunner(segment, config, center=center, control_rate_hz=RATE_HZ)
    stuck = Pose(center.position + [0.01, 0.0, 0.0], center.quaternion_xyzw)
    phases = [runner.step(stuck) for _ in range(4)]
    assert [c.phase for c in phases[:3]] == [PHASE_RECENTER] * 3
    assert phases[3] is None  # a park segment has no random motion
    assert runner.recenter_converged is False


def _simulate(config, center, workspace, *, seed=0):
    """Drive every segment against a damped-spring arm that overshoots.

    Returns the per-tick (deviation of the arm, command errors, mirrored) and
    the runners.
    """
    rng = np.random.default_rng(seed)
    natural, damping, substeps = 30.0, 0.5, 66
    dt = 1.0 / RATE_HZ / substeps
    position = np.zeros(6)  # arm deviation from the start pose (m, rad)
    velocity = np.zeros(6)
    deviations, errors, runners = [], [], []
    for segment in plan(config, RATE_HZ):
        runner = SegmentRunner(segment, config, center=center, control_rate_hz=RATE_HZ)
        runners.append(runner)
        while True:
            measured = Pose(
                center.position + position[:3],
                quaternion_multiply_xyzw(
                    rotvec_to_quaternion_xyzw(position[3:]), center.quaternion_xyzw
                ),
            )
            deviations.append(pose_deviation(center, measured))
            command = runner.step(measured)
            if command is None:
                break
            scale = segment.action_scale
            target = apply_world_pose_delta(
                measured, command.action[:3] * scale, command.action[3:] * scale
            )
            step_m, step_rad = max_step(scale, config.max_action)
            errors.extend(
                workspace.command_errors(target, measured, max_step_m=step_m, max_step_rad=step_rad)
            )
            goal = pose_deviation(center, target)
            for _ in range(substeps):
                acceleration = natural**2 * (goal - position) - 2 * damping * natural * velocity
                velocity += acceleration * dt
                position += velocity * dt
            position[:3] += rng.normal(0.0, 1e-5, 3)
    return np.array(deviations), errors, runners


def test_simulated_arm_stays_inside_the_hard_box_at_both_scales():
    config = replace(FreeMotionConfig(), cycles=2, segment_duration_s=40.0)
    center = _center()
    workspace = _workspace(center)
    deviations, errors, runners = _simulate(config, center, workspace)
    assert errors == []
    assert np.all(np.abs(deviations) <= workspace.hard)
    # The motion reaches the box edges rather than hovering at the centre.
    assert np.all(np.abs(deviations).max(axis=0) > 0.6 * workspace.soft)
    for runner in runners:
        if runner.segment.mode != PARK:
            assert runner.recenter_converged
            assert runner.phase_counts[PHASE_RANDOM] == runner.segment.random_steps
            random_ticks = runner.phase_counts[PHASE_RANDOM]
            # Turning back at once is a last resort; the chosen holds and ramps
            # keep the motion inside, so smooth segments stay smooth.
            assert runner.mirrored_ticks <= 0.02 * random_ticks


# ---- workspace and guards ----------------------------------------------------------


def test_arming_requires_the_whole_box_above_the_floor():
    assert _workspace(_center(0.12)).arming_errors() == []
    errors = _workspace(_center(0.09)).arming_errors()
    assert len(errors) == 1 and "20 mm below the floor" in errors[0]
    lowest = _workspace(_center(0.12)).lowest_keypoint_z()
    # Pointing down, tilting only lifts the keypoint: the lowest is straight down.
    assert lowest == pytest.approx(SOCKET_Z + 0.12 - 0.04)


def test_command_errors_cover_box_step_rotation_and_floor():
    center = _center()
    workspace = _workspace(center)
    limits = {"max_step_m": max_step(0.002, np.ones(6))[0], "max_step_rad": 0.0035}

    def offset(translation, rotation=(0.0, 0.0, 0.0), base=center):
        return apply_world_pose_delta(base, np.asarray(translation), np.asarray(rotation))

    def errors_from(base, translation, rotation=(0.0, 0.0, 0.0)):
        return workspace.command_errors(offset(translation, rotation, base), base, **limits)

    assert errors_from(center, [0.002, 0.002, 0.002]) == []
    errors = errors_from(offset([0.044, 0.0, 0.0]), [0.002, 0.0, 0.0])
    assert errors and "outside" in errors[0]
    assert "translation step" in errors_from(center, [0.004, 0.0, 0.0])[0]
    errors = errors_from(offset([0, 0, 0], [0.109, 0.0, 0.0]), [0, 0, 0], [0.002, 0, 0])
    assert errors and "rx" in errors[0]
    low = Workspace(
        center,
        replace(WorkspaceConfig(), half_extent_m=0.1),
        eef_offset=EEF_OFFSET,
        socket_keypoint_z=SOCKET_Z,
    )
    deep = offset([0.0, 0.0, -0.06])
    errors = low.command_errors(offset([0, 0, -0.002], base=deep), deep, **limits)
    assert errors == ["target tool keypoint is 12.0 mm below the floor"]


def test_max_step_is_one_full_action():
    assert max_step(0.004, np.ones(6)) == pytest.approx((0.004 * math.sqrt(3),) * 2)


def test_contact_guard_needs_consecutive_ticks_and_rejects_missing_wrench():
    guard = ContactGuard(ContactGuardConfig(max_force_n=30.0, max_torque_nm=3.0))
    high = [0.0, 0.0, 35.0, 0.0, 0.0, 0.0]
    assert guard.update(high) == ""
    assert guard.update([0.0] * 6) == ""
    assert guard.update(high) == ""
    assert "35.0 N" in guard.update(high)
    assert guard.update([0, 0, 0, 0, 0, 3.5]) != ""
    assert "unavailable" in ContactGuard(ContactGuardConfig()).update([np.nan] * 6)
