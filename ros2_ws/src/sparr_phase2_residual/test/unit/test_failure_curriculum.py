"""The failure curriculum: regions, classification, analysis, planning, and the collector seam."""

from __future__ import annotations

import json
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from intervention_sim import GEOMETRY, KEYPOINT, RIM, SEATED, flange_for_tip
from sparr_phase1_collection.trial_state_machine import PoseNoise, SampledPoseOffset
from sparr_phase2_residual.collector_node import Phase2CollectorNode
from sparr_phase2_residual.config import Phase2Config, Phase2ConfigError, evaluation_config
from sparr_phase2_residual.curriculum import Curriculum
from sparr_phase2_residual.failure_curriculum import (
    FailureCurriculum,
    FailureCurriculumConfig,
    FailureCurriculumError,
    Experiment,
    Plan,
    Region,
    TrialOutcome,
    analyze,
    classify,
    plan,
    sample_in,
)
from sparr_phase2_residual.failure_curriculum import density
from sparr_phase2_residual.failure_curriculum.cli import analyze_recording, skip_reason
from sparr_phase2_residual.failure_curriculum.config import ContinuousConfig
from sparr_phase2_residual.failure_curriculum.controller import Assignment
from sparr_phase2_residual.failure_curriculum.regions import bin_of
from sparr_phase2_residual.interventions.features import Calibration
from sparr_phase2_residual.retry import RetryPolicy

START = np.array([0.01, 0.01, 0, 0, 0, 0], float)
SOCKET = np.array([0.0015, 0.0015, 0, 0, 0, 0], float)
CALIBRATION = Calibration(hole_xy=(0.0, 0.0), seated_height=SEATED,
                          rim_height=SEATED + 0.0076, support=10)


def _record(x: float, y: float, h: float, force: float) -> dict:
    return {"robot": {"flange_pose_world_xyzw": flange_for_tip(x, y, h).as_vector(),
                      "ext_wrench_world": np.array([0.0, 0.0, force, 0.0, 0.0, 0.0])},
            "task": {"socket_keypoint_exact_world_xyzw": KEYPOINT}}


def _records(x: float, y: float, floor: float, *, steps: int = 60) -> list[dict]:
    """Straight down to (x, y) until ``floor`` stops the tip; 30 N while stopped."""
    out = []
    for t in range(steps):
        h = 0.08 - 0.002 * t
        out.append(_record(x, y, max(h, floor), 30.0 if h <= floor else 0.0))
    return out


def _features(records):
    from sparr_phase2_residual.interventions.features import TrialTrace

    trace = TrialTrace(GEOMETRY, 5.0)
    for record in records:
        trace.observe(record)
    return trace.features()


def _outcome(mode: str, socket_offset=(0.0, 0.0), start_offset=(0.0, 0.0), *,
             experiment: str = "baseline", index: int = 0) -> TrialOutcome:
    return TrialOutcome(
        index=index, succeeded=mode == "success", mode=mode, experiment=experiment,
        start_offset=np.array([*start_offset, 0, 0, 0, 0], float),
        socket_offset=np.array([*socket_offset, 0, 0, 0, 0], float),
        start_noise=START, socket_noise=SOCKET)


def _window(rng, n, fails_in, mode="rim_stall", rate_in=0.8, rate_out=0.05):
    """n trials, socket offsets uniform; ``mode`` mostly inside region ``fails_in``."""
    outcomes = []
    for i in range(n):
        offset = rng.uniform(-1, 1, 2) * SOCKET[:2]
        inside = fails_in.contains(np.array([*offset, 0, 0, 0, 0]), SOCKET)
        failed = rng.random() < (rate_in if inside else rate_out)
        outcomes.append(_outcome(mode if failed else "success", socket_offset=offset, index=i))
    return outcomes


# -- regions -----------------------------------------------------------------------


class TestRegions:
    def test_directions_are_compass_sectors_in_the_world_frame(self):
        def label(x, y):
            b = bin_of("direction", np.array([x, y, 0, 0, 0, 0]), SOCKET, sectors=8,
                       min_fraction=0.35)
            return None if b is None else Region("socket", "direction", b).label()

        assert label(0.0015, 0.0) == "socket.direction=+x"
        assert label(-0.001, 0.001) == "socket.direction=-x+y"
        assert label(0.0, -0.0012) == "socket.direction=-y"
        # Too close to nominal to have a direction.
        assert label(0.0003, 0.0002) is None

    def test_distance_thirds_hold_a_third_of_the_draws_each(self):
        rng = np.random.default_rng(0)
        draws = rng.uniform(-1, 1, (30000, 6)) * START
        bins = [bin_of("distance", d, START, sectors=8, min_fraction=0.35) for d in draws]
        shares = np.bincount(bins, minlength=3) / len(bins)
        assert np.allclose(shares, 1 / 3, atol=0.015)

    def test_unrandomized_dimensions_have_no_region(self):
        assert bin_of("yaw", np.zeros(6), START, sectors=8, min_fraction=0.35) is None

    def test_sampling_in_a_region_stays_in_it_and_in_the_ranges(self):
        rng = np.random.default_rng(1)
        region = Region("socket", "direction", 3)  # -x+y
        for _ in range(200):
            offset = sample_in(rng, SOCKET, region)
            assert region.contains(offset, SOCKET)
            assert np.all(np.abs(offset) <= SOCKET + 1e-12)

    def test_an_unreachable_region_returns_none(self):
        noise = np.zeros(6)
        assert sample_in(np.random.default_rng(0), noise, Region("socket", "direction", 0)) is None


# -- classification ------------------------------------------------------------------


class TestClassify:
    def test_landing_beside_the_hole_is_a_rim_stall_with_its_miss(self):
        mode, detail = classify(_features(_records(0.002, -0.001, RIM)), succeeded=False,
                                termination_reason="trial_timeout", calibration=CALIBRATION,
                                frame_rotation=np.eye(3))
        assert mode == "rim_stall"
        assert detail["miss_world_xy_mm"] == pytest.approx([2.0, -1.0], abs=0.01)

    def test_entering_without_seating_is_a_jam(self):
        mode, _ = classify(_features(_records(0.0003, 0.0, RIM - 0.003)), succeeded=False,
                           termination_reason="trial_timeout", calibration=CALIBRATION)
        assert mode == "jam"

    def test_no_contact_runaway_and_success(self):
        free = _features([_record(0.0, 0.0, 0.08 - 0.001 * t, 0.0) for t in range(20)])
        assert classify(free, succeeded=False, termination_reason="trial_timeout",
                        calibration=CALIBRATION)[0] == "no_contact"
        assert classify(free, succeeded=False, termination_reason="max_lateral_offset_exceeded",
                        calibration=CALIBRATION)[0] == "runaway"
        assert classify(free, succeeded=True, termination_reason="",
                        calibration=None)[0] == "success"

    def test_without_a_calibration_contact_failures_are_not_split(self):
        mode, _ = classify(_features(_records(0.002, 0.0, RIM)), succeeded=False,
                           termination_reason="trial_timeout", calibration=None)
        assert mode == "contact_failure"


# -- analysis and plan -----------------------------------------------------------------


class TestAnalysis:
    config = FailureCurriculumConfig(window=40, min_trials=20)

    def test_a_concentrated_failure_mode_is_blamed_on_its_region_and_focused(self):
        region = Region("socket", "direction", 3)
        outcomes = _window(np.random.default_rng(2), 40, region)
        analysis = analyze(outcomes, self.config)
        labels = [a.region.label() for a in analysis.attributions if a.mode == "rim_stall"]
        assert labels[0] == "socket.direction=-x+y"
        result = plan(analysis, self.config, version=1)
        assert result.experiments[0].name == "focus:socket.direction=-x+y"
        assert result.shares()["baseline"] == pytest.approx(self.config.baseline_fraction)

    def test_failures_spread_evenly_are_blamed_on_nothing(self):
        rng = np.random.default_rng(3)
        blamed = 0
        for _ in range(20):
            outcomes = [_outcome("rim_stall" if rng.random() < 0.3 else "success",
                                 socket_offset=rng.uniform(-1, 1, 2) * SOCKET[:2],
                                 start_offset=rng.uniform(-1, 1, 2) * START[:2])
                        for _ in range(40)]
            blamed += bool(analyze(outcomes, self.config).attributions)
        # Bonferroni over ~22 regions per mode: rarely fooled by noise (~6%).
        assert blamed <= 3

    def test_an_unexplained_mode_gets_its_probe(self):
        probes = {"jam": {"start": {"yaw_half_range_rad": 0.01}}}
        config = replace(self.config, probes=probes)
        rng = np.random.default_rng(4)
        outcomes = [_outcome("jam" if i % 5 == 0 else "success",
                             socket_offset=rng.uniform(-1, 1, 2) * SOCKET[:2])
                    for i in range(40)]
        analysis = analyze(outcomes, config)
        assert "jam" in analysis.unexplained
        experiment = plan(analysis, config, version=1).experiments[0]
        assert experiment.name == "probe:jam"
        assert experiment.probe == {"start": {"yaw_half_range_rad": 0.01}}

    def test_too_few_trials_plan_nothing(self):
        outcomes = _window(np.random.default_rng(5), 10, Region("socket", "direction", 3))
        assert plan(analyze(outcomes, self.config), self.config, version=1).empty

    def test_a_region_already_focused_on_stays_blamed_on_weaker_evidence(self):
        # 3 of 5 trials in the region stalled, 4 of 35 elsewhere: not enough to
        # pick it out of ~20 regions, enough to keep focusing on it.
        region = Region("socket", "direction", 3)
        compass = [(0.0012, 0.0), (0.0012, 0.0012), (0.0, 0.0012), (-0.0012, 0.0012),
                   (-0.0012, 0.0), (-0.0012, -0.0012), (0.0, -0.0012), (0.0012, -0.0012)]
        others = compass[:3] + compass[4:]
        outcomes = [_outcome("rim_stall" if i < 3 else "success", socket_offset=compass[3])
                    for i in range(5)]
        outcomes += [_outcome("rim_stall" if i in (0, 8, 16, 24) else "success",
                              socket_offset=others[i % 7]) for i in range(35)]

        def blamed(current):
            return [a for a in analyze(outcomes, self.config, current=current).attributions
                    if a.region == region]

        assert blamed(()) == []
        kept = blamed([region])
        assert kept and kept[0].continued
        assert "continued" in kept[0].describe()

    def test_the_baseline_success_rate_counts_only_baseline_trials(self):
        outcomes = [_outcome("success"), _outcome("rim_stall"),
                    _outcome("rim_stall", experiment="focus:x")]
        analysis = analyze(outcomes, self.config)
        assert (analysis.baseline_trials, analysis.baseline_successes) == (2, 1)
        assert analysis.experiments["focus:x"] == (1, 0)


# -- the controller ---------------------------------------------------------------------


def _curriculum(*, planner=None, log=lambda _: None, **overrides) -> FailureCurriculum:
    values = dict(enabled=True, window=30, min_trials=20, replan_every=5)
    values.update(overrides)
    return FailureCurriculum(FailureCurriculumConfig(**values), geometry=GEOMETRY,
                             planner=planner, log=log)


def _run(curriculum, index, socket_offset, *, fails):
    assignment = curriculum.assign(index, START, SOCKET)
    if assignment.socket_offset is not None:
        socket_offset = assignment.socket_offset[:2]
    x, y = (0.0025, 0.0) if fails else (0.0, 0.0)
    for record in _records(x, y, RIM if fails else SEATED):
        curriculum.observe(record)
    return assignment, curriculum.finish(
        succeeded=not fails, termination_reason="trial_timeout" if fails else "",
        start_offset=np.zeros(6), socket_offset=[*socket_offset, 0, 0, 0, 0])


class TestController:
    def test_it_learns_where_the_policy_fails_and_sends_trials_there(self):
        curriculum = _curriculum()
        rng = np.random.default_rng(6)
        hard = Region("socket", "direction", 3)
        experiments = []
        for index in range(60):
            offset = rng.uniform(-1, 1, 2) * SOCKET[:2]
            assignment = curriculum.assign(index, START, SOCKET)
            if assignment.socket_offset is not None:
                offset = assignment.socket_offset[:2]
            inside = hard.contains(np.array([*offset, 0, 0, 0, 0]), SOCKET)
            _, outcome = _run(curriculum, index, offset, fails=inside and rng.random() < 0.9)
            experiments.append(assignment.experiment)
        assert any(e.name == "focus:socket.direction=-x+y" for e in curriculum.plan.experiments)
        late = experiments[-20:]
        assert "baseline" in late and "focus:socket.direction=-x+y" in late
        # The calibration came from the session's successes, so stalls are split out.
        assert curriculum.analysis.modes.get("rim_stall", 0) > 0

    def test_choices_are_repeatable(self):
        a, b = _curriculum(), _curriculum()
        for curriculum in (a, b):
            curriculum.plan = plan(analyze(_window(np.random.default_rng(7), 30,
                                                   Region("socket", "direction", 3)),
                                           curriculum.config), curriculum.config, version=3)
        for index in range(20):
            first, second = a.assign(index, START, SOCKET), b.assign(index, START, SOCKET)
            assert first.experiment == second.experiment
            if first.socket_offset is not None:
                assert np.array_equal(first.socket_offset, second.socket_offset)

    def test_a_probe_widens_the_ranges_for_its_trials(self):
        curriculum = _curriculum(baseline_fraction=0.0,
                                 probes={"jam": {"socket": {"yaw_half_range_rad": 0.02}}})
        curriculum.plan = plan(analyze(
            [_outcome("jam" if i % 4 == 0 else "success") for i in range(30)],
            curriculum.config), curriculum.config, version=1)
        assignment = curriculum.assign(0, START, SOCKET)
        assert assignment.experiment == "probe:jam"
        assert assignment.socket_noise[5] == pytest.approx(0.02)
        assert abs(assignment.socket_offset[5]) <= 0.02

    def test_replays_are_classified_but_not_counted(self):
        curriculum = _curriculum()
        curriculum.assign(0, START, SOCKET)
        outcome = curriculum.finish(succeeded=False, termination_reason="trial_timeout",
                                    start_offset=np.zeros(6), socket_offset=np.zeros(6),
                                    counted=False)
        assert outcome is not None and not curriculum.window

    def test_it_replans_every_n_trials_and_records_it(self):
        curriculum = _curriculum()
        for index in range(5):
            _run(curriculum, index, (0.0, 0.0), fails=False)
        assert curriculum.plan.version == 1
        attrs = curriculum.end_attrs()
        assert attrs["failure_mode"] == "success"
        assert json.loads(attrs["failure_curriculum_replanned"])["version"] == 1

    def test_contact_failures_before_calibration_are_split_once_it_exists(self):
        curriculum = _curriculum(min_calibration_successes=3)
        _run(curriculum, 0, (0.0, 0.0), fails=True)
        assert curriculum.window[0].mode == "contact_failure"
        for index in range(1, 5):
            _run(curriculum, index, (0.0, 0.0), fails=False)
        assert curriculum.window[0].mode == "rim_stall"
        assert curriculum.analysis.modes == {"rim_stall": 1}

    def test_a_discarded_trial_leaves_no_trace(self):
        curriculum = _curriculum()
        curriculum.assign(0, START, SOCKET)
        curriculum.discard()
        assert curriculum.finish(succeeded=True, termination_reason="", start_offset=np.zeros(6),
                                 socket_offset=np.zeros(6)) is None
        assert curriculum.end_attrs() == {} and not curriculum.window


class TestSuccessRateGate:
    def _fail_in_one_sector(self, curriculum, start, n, *, base_fail=0.0, seed=6):
        rng = np.random.default_rng(seed)
        hard = Region("socket", "direction", 3)
        experiments = []
        for index in range(start, start + n):
            offset = rng.uniform(-1, 1, 2) * SOCKET[:2]
            assignment = curriculum.assign(index, START, SOCKET)
            if assignment.socket_offset is not None:
                offset = assignment.socket_offset[:2]
            inside = hard.contains(np.array([*offset, 0, 0, 0, 0]), SOCKET)
            fails = (inside and rng.random() < 0.9) or rng.random() < base_fail
            _run(curriculum, index, offset, fails=fails)
            experiments.append(assignment.experiment)
        return experiments

    def test_every_trial_stays_nominal_until_the_rate_is_reached(self):
        lines = []
        curriculum = _curriculum(min_success_rate=0.95, success_rate_trials=20,
                                 log=lines.append)
        experiments = self._fail_in_one_sector(curriculum, 0, 60, base_fail=0.3)
        assert set(experiments) == {"baseline"}
        assert not curriculum.active and curriculum.plan.empty
        assert "waiting for 95% success over the last 20 nominal trials" in curriculum.plan.note

    def test_once_reached_it_runs_and_stays_on(self):
        lines = []
        curriculum = _curriculum(min_success_rate=0.5, success_rate_trials=10,
                                 log=lines.append)
        experiments = self._fail_in_one_sector(curriculum, 0, 60)
        assert curriculum.active
        assert any("failure curriculum: on" in line for line in lines)
        assert any(e.startswith("focus:") for e in experiments[-20:])
        # A run of nominal failures afterwards does not switch it off.
        for index in range(60, 70):
            _run(curriculum, index, (0.0, 0.0), fails=True)
        assert curriculum.active

    def test_only_nominal_trials_count(self):
        curriculum = _curriculum(min_success_rate=0.5, success_rate_trials=3)
        curriculum.assign(0, START, SOCKET)
        assignment = Assignment(0, "focus:x", 1, SOCKET, SOCKET, np.zeros(6), np.zeros(6))
        for _ in range(3):
            curriculum.add(assignment, None, frame_rotation=None, succeeded=True,
                           termination_reason="", start_offset=np.zeros(6),
                           socket_offset=np.zeros(6))
        assert not curriculum.active

    def test_without_a_rate_there_is_no_gate(self):
        assert _curriculum().active

    def test_continuous_waits_too(self):
        curriculum = _curriculum(method="continuous", min_success_rate=0.99,
                                 success_rate_trials=20, baseline_fraction=0.0)
        experiments = self._fail_in_one_sector(curriculum, 0, 40, base_fail=0.3)
        assert set(experiments) == {"baseline"}
        assert curriculum.plan.empty and "waiting for" in curriculum.plan.note


class TestPlannerPlugin:
    def _replan_with(self, planner):
        lines = []
        curriculum = _curriculum(planner=planner, log=lines.append, min_trials=5)
        for index in range(5):
            _run(curriculum, index, (0.0, 0.0), fails=False)
        return curriculum, lines

    def test_its_plan_is_used(self):
        curriculum, _ = self._replan_with(lambda analysis, config: {
            "experiments": [{"name": "far starts", "mode": "rim_stall",
                             "region": {"source": "start", "kind": "distance", "bin": 2}}],
            "baseline_fraction": 0.5})
        experiment = curriculum.plan.experiments[0]
        assert (experiment.name, experiment.region.label()) == ("far starts",
                                                                "start.distance=large")
        assert curriculum.plan.baseline_fraction == 0.5

    @pytest.mark.parametrize("returned", [
        "not a plan",
        {"experiments": [{"name": "nothing to do"}]},
        {"experiments": [{"name": "x", "region": {"source": "start", "kind": "direction",
                                                  "bin": 9}}]},
        {"experiments": [{"name": "x", "probe": {"start": {"spin": 1.0}}}]},
        {"experiments": [{"name": "x", "weight": -1,
                          "region": {"source": "socket", "kind": "distance", "bin": 0}}]},
        {"baseline_fraction": 2.0},
    ])
    def test_a_malformed_plan_falls_back_to_the_heuristic(self, returned):
        curriculum, lines = self._replan_with(lambda analysis, config: returned)
        assert curriculum.plan.version == 1 and curriculum.plan.empty  # no failures
        assert any("planner plugin failed" in line for line in lines)

    def test_a_plugin_that_raises_falls_back_to_the_heuristic(self):
        def planner(analysis, config):
            raise RuntimeError("boom")

        curriculum, lines = self._replan_with(planner)
        assert curriculum.plan.version == 1
        assert any("RuntimeError: boom" in line for line in lines)

    def test_zero_weights_keep_every_trial_nominal(self):
        curriculum, _ = self._replan_with(lambda analysis, config: {"experiments": [
            {"name": "x", "weight": 0.0,
             "region": {"source": "socket", "kind": "distance", "bin": 0}}]})
        assert curriculum.plan.shares() == {"baseline": 1.0, "x": 0.0}
        assert curriculum.assign(100, START, SOCKET).experiment == "baseline"


# -- config ------------------------------------------------------------------------------


class TestConfig:
    @pytest.mark.parametrize("values", [
        {"window": 0}, {"min_trials": 50, "window": 30}, {"baseline_fraction": 1.5},
        {"planner": "claude"}, {"probes": {"tilt": {}}},
        {"probes": {"jam": {"start": {"spin": 1.0}}}},
        {"probes": {"jam": {"start": {"xy_half_range_m": 0.01}}}},
        {"unknown": 1}, {"min_success_rate": 1.2}, {"success_rate_trials": 0},
    ])
    def test_bad_values_raise(self, values):
        with pytest.raises(FailureCurriculumError):
            FailureCurriculumConfig.from_mapping(values)

    def test_the_live_config_loads_with_it_off(self):
        config = Phase2Config.load(Path(__file__).parents[5] / "phase2_live.yaml")
        assert config.failure_curriculum.enabled is False

    def test_it_is_reported_as_a_phase2_config_error(self):
        with pytest.raises(Phase2ConfigError):
            Phase2Config.from_mapping({"failure_curriculum": {"window": -1}})

    def test_evaluation_turns_it_off(self, tmp_path):
        params = tmp_path / "actor_params.pkl"
        params.write_bytes(b"")
        base = Phase2Config.from_mapping({"failure_curriculum": {"enabled": True}})
        config, _ = evaluation_config(base, params)
        assert config.failure_curriculum.enabled is False


# -- the collector seam -------------------------------------------------------------------


class _Logger:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, message: str) -> None:
        self.lines.append(message)

    warning = info


class _Randomizer:
    start_noise = PoseNoise(xy_half_range_m=(0.01, 0.01))
    socket_policy_noise = PoseNoise(xy_half_range_m=(0.0015, 0.0015))

    def __init__(self) -> None:
        self.drawn: list = []

    def sample(self, index, nominal, socket):
        self.drawn.append(("phase1", index))
        return "phase1-targets"

    def targets_from_offsets(self, index, nominal, socket, *, start_offset, socket_offset):
        self.drawn.append(("curriculum", index, socket_offset))
        return types.SimpleNamespace(start_offset=start_offset, socket_policy_offset=socket_offset)


@pytest.fixture
def node():
    instance = object.__new__(Phase2CollectorNode)
    instance._failure_curriculum = _curriculum(baseline_fraction=0.0)
    instance._randomizer = _Randomizer()
    instance._attempt_index = 7
    instance._attempt_repeat_index = 0
    instance._nominal_reset_flange = None
    instance._exact_socket_root = None
    instance._rejected_before_rollout = False
    instance._supervisor = None
    instance._retry = RetryPolicy(enabled=False)
    instance._curriculum = Curriculum(enabled=False)
    logger = _Logger()
    instance.get_logger = lambda: logger  # type: ignore[method-assign]
    return instance


class TestCollectorSeam:
    def test_baseline_trials_use_phase1s_own_draw(self, node):
        node._failure_curriculum.plan = replace(node._failure_curriculum.plan, experiments=())
        assert node._sample_targets() == "phase1-targets"
        assert node._randomizer.drawn == [("phase1", 7)]

    def test_experiment_trials_use_the_curriculums_offsets(self, node):
        curriculum = node._failure_curriculum
        curriculum.plan = Plan(1, (Experiment("focus:socket.direction=-x+y", "focus", "rim_stall",
                                              1.0, "test", Region("socket", "direction", 3)),),
                               baseline_fraction=0.0)
        node._targets = node._sample_targets()
        kind, index, offset = node._randomizer.drawn[0]
        assert (kind, index) == ("curriculum", 7)
        assert isinstance(offset, SampledPoseOffset)
        assert node._extra_trial_attrs()["failure_curriculum_experiment"].startswith("focus:")

    def test_a_finished_trial_is_classified_and_recorded(self, node):
        node._failure_curriculum.assign(7, START, SOCKET)
        node._targets = types.SimpleNamespace(start_offset=SampledPoseOffset(0, 0, 0, 0, 0, 0),
                                              socket_policy_offset=SampledPoseOffset(0, 0, 0, 0, 0, 0))
        for record in _records(0.0, 0.0, SEATED):
            node._failure_curriculum.observe(record)
        node._finish_failure_curriculum(accepted=True, termination_reason="")
        assert node._failure_curriculum.last.mode == "success"
        assert len(node._failure_curriculum.window) == 1

    @pytest.mark.parametrize("reason", ["operator_discarded", "node_shutdown"])
    def test_no_verdict_endings_are_discarded(self, node, reason):
        node._targets = node._sample_targets()
        node._finish_failure_curriculum(accepted=False, termination_reason=reason)
        assert not node._failure_curriculum.window

    def test_a_steered_trial_does_not_move_the_retry_window(self, node):
        node._retry = RetryPolicy(enabled=True, success_rate_threshold=0.5, window=3)
        node._targets = types.SimpleNamespace()
        node._repeat_targets = None
        node._failure_curriculum._last = _outcome("rim_stall", experiment="focus:x")
        node._decide_retry(accepted=False, termination_reason="trial_timeout")
        assert node._retry.state()["outcomes"] == []
        node._failure_curriculum._last = _outcome("rim_stall")
        node._decide_retry(accepted=False, termination_reason="trial_timeout")
        assert node._retry.state()["outcomes"] == [False]

    def test_a_steered_trial_does_not_move_the_ramp_curriculum(self, node):
        node._curriculum = Curriculum(enabled=True, levels=2, window=1,
                                      success_rate_threshold=0.5,
                                      ramps=Phase2Config.from_mapping({"residual": {"curriculum": {
                                          "params": {"start_xy_half_range_m": [0.005, 0.01]}}}}
                                      ).curriculum.ramps())
        node._targets = types.SimpleNamespace()
        node._repeat_targets = None
        node._failure_curriculum._last = _outcome("success", experiment="focus:x")
        node._decide_retry(accepted=True, termination_reason="distance_threshold_reached")
        assert node._curriculum.level == 0
        node._failure_curriculum._last = _outcome("success")
        node._apply_curriculum_level = lambda: None  # type: ignore[method-assign]
        node._decide_retry(accepted=True, termination_reason="distance_threshold_reached")
        assert node._curriculum.level == 1


# -- method: continuous ----------------------------------------------------------------

NOISE = {"start": START, "socket": SOCKET}
#: A cluster of the socket-noise square: 13% of nominal draws.
CENTER, RADIUS = np.array([0.0008, 0.0008]), 0.0006


def _near(socket_offset) -> bool:
    return bool(np.hypot(*(np.asarray(socket_offset)[:2] - CENTER)) < RADIUS)


def _cluster_window(rng, n=60):
    """Socket offsets uniform; failing 90% near CENTER, 5% elsewhere; start irrelevant."""
    outcomes = []
    for i in range(n):
        socket = rng.uniform(-1, 1, 2) * SOCKET[:2]
        start = rng.uniform(-1, 1, 2) * START[:2]
        failed = rng.random() < (0.9 if _near(socket) else 0.05)
        outcomes.append(_outcome("rim_stall" if failed else "success", socket_offset=socket,
                                 start_offset=start, index=i))
    return outcomes


def _at(socket_xy, mode, n=1):
    return [_outcome(mode, socket_offset=socket_xy) for _ in range(n)]


class TestDensity:
    def test_with_no_trials_or_all_alike_it_is_flat(self):
        for outcomes in ([], _at((0.001, 0.0), "success", 20), _at((0.001, 0.0), "jam", 20)):
            maps = density.fit(outcomes, NOISE, ContinuousConfig())
            assert all(m.flat for m in maps.values())

    def test_a_failure_cluster_bends_the_socket_draws_toward_it(self):
        maps = density.fit(_cluster_window(np.random.default_rng(3)), NOISE, ContinuousConfig())
        assert not maps["socket"].flat
        rng = np.random.default_rng(0)
        draws = [density.draw(rng, maps, NOISE)["socket"][0] for _ in range(400)]
        share = np.mean([_near(d) for d in draws])
        assert share > 0.4  # 13% under the nominal draw

    def test_failures_spread_evenly_mostly_leave_it_flat(self):
        rng = np.random.default_rng(9)
        flat = []
        for _ in range(40):
            outcomes = [_outcome("rim_stall" if rng.random() < 0.3 else "success",
                                 socket_offset=rng.uniform(-1, 1, 2) * SOCKET[:2],
                                 start_offset=rng.uniform(-1, 1, 2) * START[:2])
                        for _ in range(40)]
            maps = density.fit(outcomes, NOISE, ContinuousConfig())
            flat += [maps["start"].flat, maps["socket"].flat]
        assert np.mean(flat) > 0.6  # about one source in five steers by chance

    def test_failures_raise_it_successes_lower_it_and_both_fade_with_distance(self):
        config = ContinuousConfig(bandwidth=0.3)
        spread = [_outcome("success" if i % 2 else "rim_stall",
                           socket_offset=(x * 0.0015, y * 0.0015))
                  for i, (x, y) in enumerate(np.random.default_rng(4).uniform(-1, 1, (30, 2)))]
        here, far = np.array([0.0012, -0.0012, 0, 0, 0, 0]), np.array([-0.0012, 0.0012, 0, 0, 0, 0])

        def f(outcomes):
            m = density.fit(outcomes, NOISE, config)["socket"]
            return m.failure_probability([here, far])

        before = f(spread)
        failed = f(spread + _at(here[:2], "rim_stall", 3))
        succeeded = f(spread + _at(here[:2], "success", 3))
        assert failed[0] > before[0] + 0.1 and succeeded[0] < 0.75 * before[0]
        # Far away the same trials barely move it.
        assert abs(failed[1] - before[1]) < 0.05 and abs(succeeded[1] - before[1]) < 0.05

    def test_a_lone_failure_tapers_off(self):
        outcomes = _at((0.0, 0.0), "rim_stall") + [
            _outcome("success", socket_offset=(x * 0.0015, y * 0.0015))
            for x, y in np.random.default_rng(5).uniform(-1, 1, (30, 2))]
        m = density.fit(outcomes, NOISE, ContinuousConfig(bandwidth=0.3))["socket"]
        ray = np.zeros((6, 6))
        ray[:, 0] = np.linspace(0.0, 0.0015, 6)
        f = m.failure_probability(ray)
        assert f[0] > f[1] > f[2] and f[0] > 3 * f[5]

    def test_sampling_an_area_more_does_not_raise_it(self):
        # Half the trials fail everywhere; ten of them sit at one spot.
        spot = (0.001, 0.001)
        outcomes = [_outcome("rim_stall" if i % 2 else "success", socket_offset=spot)
                    for i in range(10)]
        outcomes += [_outcome("rim_stall" if i % 2 else "success",
                              socket_offset=(x * 0.0015, y * 0.0015))
                     for i, (x, y) in enumerate(np.random.default_rng(6).uniform(-1, 1, (20, 2)))]
        m = density.fit(outcomes, NOISE, ContinuousConfig(bandwidth=0.3))["socket"]
        assert m.failure_probability([[*spot, 0, 0, 0, 0]])[0] == pytest.approx(0.5, abs=0.05)

    def test_draws_stay_in_the_ranges_and_off_unrandomized_axes(self):
        maps = density.fit(_cluster_window(np.random.default_rng(3)), NOISE,
                           ContinuousConfig(bandwidth=0.2))
        rng = np.random.default_rng(1)
        for _ in range(200):
            drawn = density.draw(rng, maps, NOISE)
            for source, (offset, ratio) in drawn.items():
                assert np.all(np.abs(offset) <= NOISE[source] + 1e-12) and ratio > 0
                assert np.all(offset[2:] == 0)

    def test_a_fixed_bandwidth_always_uses_bumps(self):
        outcomes = [_outcome("rim_stall" if i % 3 == 0 else "success",
                             socket_offset=(x * 0.0015, y * 0.0015))
                    for i, (x, y) in enumerate(np.random.default_rng(7).uniform(-1, 1, (30, 2)))]
        maps = density.fit(outcomes, NOISE, ContinuousConfig(bandwidth=0.3))
        assert not maps["socket"].flat and maps["socket"].bandwidth == 0.3

    def test_it_says_where_the_draws_go(self):
        config = FailureCurriculumConfig(method="continuous")
        maps = density.fit(_cluster_window(np.random.default_rng(3)), NOISE, config.continuous)
        lines = density.describe(maps, NOISE, config)
        assert lines[0].startswith("start: ")
        socket = lines.index(next(line for line in lines if line.startswith("socket: ")))
        assert lines[socket].startswith("socket: bumps")
        assert "most drawn: socket." in lines[socket + 1]


def _continuous(**overrides) -> FailureCurriculum:
    return _curriculum(method="continuous", window=40, **overrides)


class TestContinuous:
    def test_nominal_until_min_trials_then_drawn_toward_the_failures(self):
        curriculum = _continuous()
        rng = np.random.default_rng(8)
        experiments, near = [], {"baseline": [], "density": []}
        for index in range(100):
            offset = rng.uniform(-1, 1, 2) * SOCKET[:2]
            assignment = curriculum.assign(index, START, SOCKET)
            if assignment.socket_offset is not None:
                offset = assignment.socket_offset[:2]
            _run(curriculum, index, offset, fails=_near(offset) and rng.random() < 0.9)
            experiments.append(assignment.experiment)
            if index >= 40:
                near[assignment.experiment].append(_near(offset))
        assert set(experiments[:20]) == {"baseline"}
        assert {"baseline", "density"} <= set(experiments[40:])
        assert np.mean(near["density"]) > 2 * np.mean(near["baseline"])

    def test_a_flat_density_keeps_trials_nominal(self):
        curriculum = _continuous(baseline_fraction=0.0, min_trials=5)
        for index in range(10):
            _run(curriculum, index, (0.0, 0.0), fails=False)
        assert curriculum.assign(10, START, SOCKET).experiment == "baseline"

    def test_density_trials_record_how_steered_they_were(self):
        curriculum = _continuous(baseline_fraction=0.0, min_trials=5)
        curriculum.window.extend(_cluster_window(np.random.default_rng(3)))
        assignment = curriculum.assign(0, START, SOCKET)
        assert assignment.experiment == "density"
        ratio = curriculum.start_attrs()["failure_curriculum_density_ratio"]
        assert len(ratio) == 2 and all(r > 0 for r in ratio)

    def test_each_replan_logs_the_density(self):
        lines = []
        curriculum = _continuous(log=lines.append, min_trials=5, replan_every=40)
        curriculum.window.extend(_cluster_window(np.random.default_rng(3), n=39))
        curriculum.since_plan = 39
        _run(curriculum, 39, (0.0, 0.0), fails=False)
        assert "density (refit after every trial): start: " in lines[-1]
        assert "socket: bumps" in lines[-1]
        assert "blamed" not in lines[-1]
        assert curriculum.plan.experiments[0].kind == "density"
        replanned = json.loads(curriculum.end_attrs()["failure_curriculum_replanned"])
        assert replanned["density"][0].startswith("density")


class TestContinuousConfig:
    @pytest.mark.parametrize("values", [
        {"method": "gmm"}, {"continuous": {"bandwidth": 0}}, {"continuous": {"bandwidth": "wide"}},
        {"continuous": {"sharpness": -1}}, {"continuous": {"min_gain": -0.5}},
        {"continuous": {"prior_trials": 0}}, {"continuous": {"spread": 1}}, {"continuous": 3},
    ])
    def test_bad_values_raise(self, values):
        with pytest.raises(FailureCurriculumError):
            FailureCurriculumConfig.from_mapping(values)

    def test_it_loads_and_says_what_it_does(self):
        config = FailureCurriculumConfig.from_mapping({
            "enabled": True, "method": "continuous", "continuous": {"bandwidth": 0.3},
            "probes": {"jam": {"start": {"yaw_half_range_rad": 0.01}}}})
        assert config.continuous.bandwidth == 0.3
        assert "continuous failure density" in config.describe()
        assert "probes apply to method regions only" in config.describe()

    def test_the_live_config_has_the_defaults(self):
        config = Phase2Config.load(Path(__file__).parents[5] / "phase2_live.yaml")
        assert config.failure_curriculum.method == "regions"
        assert config.failure_curriculum.continuous == ContinuousConfig()


# -- what counts as evidence ------------------------------------------------------------


class TestEvidence:
    POLICY = {"action_count": 40, "accepted": True, "auto_outcome": "success_candidate",
              "execution_mode": "live"}

    @pytest.mark.parametrize("extra, reason", [
        ({}, None),
        ({"replay_source_file": "a.h5", "replay_mode": "absolute"}, "demo replays"),
        ({"replay_mode": "relative", "replay_actions_from": "augmented file"},
         "replays of augmented demos"),
        ({"execution_mode": "shadow"}, "shadow-mode trials"),
        ({"action_count": 0}, "without a verdict"),
        ({"accepted": False, "auto_outcome": "session_aborted"}, "without a verdict"),
    ])
    def test_only_the_policys_own_trials_are_evidence(self, extra, reason):
        assert skip_reason({**self.POLICY, **extra}) == reason

    def test_a_recording_is_read_without_its_replays(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "session.h5"
        records = _records(0.0, 0.0, SEATED)
        with h5py.File(path, "w") as f:
            spec = f.create_group("metadata/policy_spec")
            spec["eef_offset"] = np.array(GEOMETRY.eef_offset)
            spec["socket_keypoint_offset"] = np.array(GEOMETRY.socket_keypoint_offset)
            f["metadata/collection_config/randomization/start/xy_half_range_m"] = START[:2]
            f["metadata/collection_config/randomization/socket_policy_observation/"
              "xy_half_range_m"] = SOCKET[:2]
            kinds = [{}, {"replay_source_file": "a.h5", "replay_mode": "absolute"},
                     {"replay_mode": "absolute", "replay_actions_from": "augmented file"},
                     {"execution_mode": "shadow"}, {"repeat_index": 1}]
            for i, extra in enumerate(kinds):
                trial = f.create_group(f"trials/trial_{i:06d}")
                for key, value in {**self.POLICY, "attempt_index": i, "repeat_index": 0,
                                   "start_offset_xyz_rpy": np.zeros(6),
                                   "socket_policy_offset_xyz_rpy": np.zeros(6), **extra}.items():
                    trial.attrs[key] = value
                trial["observations/robot/flange_pose_world_xyzw"] = np.array(
                    [r["robot"]["flange_pose_world_xyzw"] for r in records])
                trial["observations/robot/ext_wrench_world"] = np.array(
                    [r["robot"]["ext_wrench_world"] for r in records])
                trial["observations/task/socket_keypoint_exact_world_xyzw"] = np.array(
                    [KEYPOINT] * len(records))
        lines = []
        curriculum = analyze_recording(path, FailureCurriculumConfig(enabled=True), log=lines.append)
        assert len(curriculum.window) == 1 and curriculum.window[0].succeeded
        summary = next(line for line in lines if "policy trials counted" in line)
        for expected in ("1 policy trials counted", "1 demo replays", "1 replays of augmented demos",
                         "1 shadow-mode trials", "1 retry replays"):
            assert expected in summary
