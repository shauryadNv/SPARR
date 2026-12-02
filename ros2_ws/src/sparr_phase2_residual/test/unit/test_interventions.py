"""Automated interventions: recovery control, detectors, flags and episode splits."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from sparr_phase1_collection.action_pipeline import ActionPipelineConfig
from sparr_phase1_collection.observations import ObservationConfig
from sparr_phase1_collection.pose_math import Pose, apply_world_pose_delta
from sparr_phase2_residual.config import Phase2Config, Phase2ConfigError
from sparr_phase2_residual.episode import EpisodeAccumulator
from sparr_phase2_residual.interventions import (
    PHASES,
    ContactForceDetector,
    Hold,
    InterventionConfig,
    InterventionContext,
    InterventionSupervisor,
    PlanExecutor,
    RecoveryController,
    RecoveryTimeout,
    Scales,
    TaskGeometry,
    recovery_waypoints,
)
from sparr_phase2_residual.observation_spec import ResidualObservationSpec

DOWN = np.array([1.0, 0.0, 0.0, 0.0])  # tool axis pointing -z, i.e. into the socket
SCALE = np.full(3, 0.002)
ROT_SCALE = np.full(3, 0.01)


def pose(x, y, z, q=DOWN):
    return Pose(np.array([x, y, z], float), np.asarray(q, float))


def track(controller, start, limit=400):
    """A perfectly tracking arm: the next pose is the commanded target."""
    current, phases, actions = start, [], []
    for _ in range(limit):
        step = controller.step(current)
        phases.append(step.phase)
        actions.append(step.action)
        current = apply_world_pose_delta(current, step.action[:3] * SCALE, step.action[3:] * ROT_SCALE)
        if step.done:
            return current, phases, np.asarray(actions)
    raise AssertionError("recovery never finished")


def controller(waypoints, **kw):
    args = dict(pause_steps=2, settle_steps=3, position_tolerance_m=0.0005,
                orientation_tolerance_rad=np.radians(0.5), position_scale=SCALE,
                orientation_scale=ROT_SCALE, action_limit=1.0, max_steps=500)
    args.update(kw)
    return RecoveryController(waypoints, **args)


def test_recovery_lifts_then_reaches_the_good_pose_within_the_action_limit():
    jammed, good = pose(0.50, 0.10, 0.05), pose(0.49, 0.11, 0.09)
    waypoints = recovery_waypoints(jammed, good, axis=np.array([0, 0, 1.0]), retract_m=0.03)
    assert [p for _, p in waypoints] == ["retract", "move"]  # good is above the lift
    end, phases, actions = track(controller(waypoints), jammed)
    assert np.linalg.norm(end.position - good.position) < 0.0006
    assert phases[:2] == ["pause", "pause"] and phases[-3:] == ["settle"] * 3
    assert "retract" in phases and "move" in phases
    assert np.max(np.abs(actions)) <= 1.0 + 1e-9
    # retracting moves straight up first: no lateral motion before the lift is done
    retract = actions[[p == "retract" for p in phases]]
    assert np.allclose(retract[:, :2], 0.0)


def test_a_good_pose_below_the_lift_is_approached_from_above():
    jammed, good = pose(0.50, 0.10, 0.05), pose(0.47, 0.10, 0.06)
    waypoints = recovery_waypoints(jammed, good, axis=np.array([0, 0, 1.0]), retract_m=0.03)
    hover = waypoints[1][0]
    assert hover.position[2] == pytest.approx(0.08) and hover.position[0] == pytest.approx(0.47)
    end, *_ = track(controller(waypoints), jammed)
    assert np.linalg.norm(end.position - good.position) < 0.0006


def test_a_recovery_that_cannot_finish_times_out():
    stuck = controller([(pose(0.5, 0.1, 0.2), "move")], max_steps=5)
    with pytest.raises(RecoveryTimeout):
        for _ in range(10):
            stuck.step(pose(0.5, 0.1, 0.0))  # the arm never moves


def test_the_contact_force_detector_needs_consecutive_steps():
    detector = ContactForceDetector(50.0, 3)

    def ctx(force):
        return InterventionContext(0, {"robot": {"ext_wrench_tcp": [0, 0, force, 0, 0, 0]}},
                                   None, None, None, 0)

    assert [detector(ctx(f)) is not None for f in (60, 60, 10, 60, 60, 60)] == \
        [False, False, False, False, False, True]


def test_config_parsing_and_validation():
    config = Phase2Config.from_mapping({"interventions": {
        "enabled": True, "detector": "contact_force", "good_state": "topic",
        "good_state_frame": "tcp", "send_to_learner": False}})
    assert config.interventions.enabled and "contact_force" in config.interventions.describe()
    assert not Phase2Config.from_mapping({}).interventions.enabled
    for bad in ({"detecter": "service"}, {"detector": "magic"}, {"good_state_frame": "base"},
                {"action_limit": 2.0}, {"max_per_trial": 0}):
        with pytest.raises(Phase2ConfigError):
            Phase2Config.from_mapping({"interventions": bad})


# -- episode segments -----------------------------------------------------------

H = W = 4


def record(step):
    return {
        "robot": {"flange_pose_world_xyzw": np.full(7, float(step)),
                  "ext_wrench_tcp": np.zeros(6),
                  "ext_wrench_world": np.zeros(6),
                  "tcp_pose_world_xyzw": np.r_[step * 0.01, 0, 0, 0, 0, 0, 1.0]},
        "task": {"socket_root_exact_world_xyzw": np.zeros(7),
                 "socket_keypoint_exact_world_xyzw": np.r_[0.5, 0.1, 0.04, 0, 0, 0, 1.0]},
        "camera": {"wrist_1": {"rgb": np.full((H, W, 3), step, np.uint8)}},
    }


def test_leaving_out_a_recovery_splits_the_episode():
    accumulator = EpisodeAccumulator(ResidualObservationSpec())
    flagged = {3, 4, 5}
    for step in range(10):
        accumulator.observe(record(step), np.zeros(6))
        accumulator.act(np.full(6, step, np.float32),
                        info={"intervention": step in flagged})
    accumulator.observe(record(10), np.zeros(6))
    first, second = accumulator.finish_segments(accepted=True, flag="intervention")
    assert [t["actions"][0] for t in first] == [0, 1]  # last step of a truncated run is held back
    assert first[-1]["dones"] and first[-1]["masks"] == 1.0 and first[-1]["rewards"] == 0.0
    assert [t["actions"][0] for t in second] == [6, 7, 8, 9]
    assert second[-1]["rewards"] == 1.0 and second[-1]["masks"] == 0.0
    assert not any(t["infos"]["intervention"] for t in first + second)


def test_kept_recovery_steps_are_flagged_in_the_transitions():
    accumulator = EpisodeAccumulator(ResidualObservationSpec())
    for step in range(6):
        accumulator.observe(record(step), np.zeros(6))
        info = {"intervention": step == 2}
        if step == 2:
            info.update(intervention_phase="retract", intervention_index=0)
        accumulator.act(np.zeros(6), info=info)
    accumulator.observe(record(6), np.zeros(6))
    transitions = accumulator.finish(accepted=True)
    assert [t["infos"]["intervention"] for t in transitions] == [False, False, True, False, False, False]
    assert transitions[2]["infos"]["intervention_phase"] == "retract"


# -- the collector, on a bare instance with a simulated arm ---------------------------


class _Writer:
    queue_depth = 0

    def __init__(self):
        self.actions = []

    def append_observation(self, record):
        pass

    def append_action(self, record):
        self.actions.append(record)


class _Logger:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(message)

    warning = error = info


@pytest.fixture
def node():
    from sparr_phase1_collection.trial_state_machine import TrialState
    from sparr_phase2_residual.collector_node import Phase2CollectorNode

    n = object.__new__(Phase2CollectorNode)
    n._interventions = InterventionConfig(enabled=True, detector="contact_force",
                                          contact_force_n=50.0, contact_force_steps=2,
                                          retract_m=0.02, pause_steps=1, settle_steps=2)
    n._tick_intervention = None
    n._good_pose_message = None
    n._good_state_fn = None
    n._action_config = ActionPipelineConfig(position_scale=SCALE, orientation_scale=ROT_SCALE,
                                            action_clip=1.0)
    n._observation_config = ObservationConfig(eef_offset_flange=(0, 0, 0.04),
                                              socket_keypoint_offset=(0, 0, 0.04))
    n._exact_socket_root = pose(0.5, 0.1, 0.0, q=[0, 0, 0, 1.0])
    n._flange_to_tcp = pose(0, 0, 0.1, q=[0, 0, 0, 1.0])
    n._targets = types.SimpleNamespace(randomized_start=pose(0.5, 0.1, 0.09))
    n._config = types.SimpleNamespace(policy=types.SimpleNamespace(control_rate_hz=15.0))
    n._policy = types.SimpleNamespace(resets=0)
    n._policy.reset = lambda: setattr(n._policy, "resets", n._policy.resets + 1)
    n._deterministic_inference = False
    n._rollout_start_ns = 0
    n._trial_action_count = 0
    n._trial_observation_count = 0
    n._post_success_remaining = None
    n._success_hold_steps = 0
    n._state_machine = types.SimpleNamespace(state=TrialState.RUNNING)
    n._writer = _Writer()
    n._episode = EpisodeAccumulator(ResidualObservationSpec())
    n._residual = None
    n._base_arch = None
    n._last_mean = None
    n._last_recurrent_out = None
    n._pending_observation = False
    n._pending_record = None
    logger = _Logger()
    n.get_logger = lambda: logger
    n._supervisor = InterventionSupervisor(
        n._interventions, geometry=TaskGeometry((0, 0, 0.04), (0, 0, 0.04)),
        position_scale=SCALE, orientation_scale=ROT_SCALE, action_clip=1.0,
        control_rate_hz=15.0, good_state=n._good_pose, level=n._level_about_tool_tip,
        log=logger.warning)
    return n


def tick(node, current, force):
    """One control tick: observe, compose, record. Returns the commanded flange target."""
    from sparr_phase1_collection.records import build_action_record

    rec = record(node._trial_action_count)
    rec["robot"]["ext_wrench_tcp"] = np.array([0, 0, force, 0, 0, 0.0])
    rec["robot"]["flange_pose_world_xyzw"] = current.as_vector()
    rec["robot"]["tcp_pose_world_xyzw"] = current.as_vector()
    bundle = types.SimpleNamespace(record=rec, snapshot=types.SimpleNamespace(
        anchor_pose=current, tcp_pose=current))
    node._append_observation(rec)
    sample = types.SimpleNamespace(raw_mean=np.full(6, 0.3), raw_sample=np.full(6, 0.3))
    trace = node._compose_action(sample, bundle)
    action = build_action_record(
        trace=trace, raw_std=np.ones(6), recurrent_state_in=np.zeros(4),
        recurrent_state_out=np.zeros(4), recurrent_num_layers=1, recurrent_hidden_dim=2,
        step_start_monotonic_ns=0, command_ros_stamp_ns=0, inference_ns=0, composition_ns=0,
        publish_ns=0, recorder_enqueue_ns=0, writer_queue_depth=0, command_published=True,
        command_valid=True)
    node._append_action(action)
    return trace.effective_flange_target


def test_the_collector_detects_recovers_flags_and_resumes(node, monkeypatch):
    from sparr_phase1_collection.collector_node import Phase1CollectorNode

    # With no residual the policy's action is Phase 1's composition; give it a
    # fixed base action, so policy ticks are easy to tell from recovery ones.
    from sparr_phase1_collection.action_pipeline import build_action_trace

    def base_only(self, sample, bundle):
        return build_action_trace(raw_mean=sample.raw_mean, raw_sample=sample.raw_sample,
                                  observed_flange_pose=bundle.snapshot.anchor_pose,
                                  flange_to_tcp=self._flange_to_tcp, config=self._action_config,
                                  deterministic=True)
    monkeypatch.setattr(Phase1CollectorNode, "_compose_action", base_only)

    current = pose(0.5, 0.1, 0.041)  # jammed 1 mm into the socket
    forces = [80.0, 80.0]  # two ticks over 50 N -> detector fires on the 2nd
    phases = []
    for _ in range(80):
        force = forces.pop(0) if forces else 0.0
        target = tick(node, current, force)
        phases.append(node._tick_intervention[1] if node._tick_intervention else "policy")
        current = target
        if not node._supervisor.active and node._supervisor.count and phases[-1] == "policy":
            break
    # policy, then pause/retract/move/settle, then the policy again
    assert phases[0] == "policy" and phases[1] == "pause"
    assert {"retract", "move", "settle"} <= set(phases)
    assert phases[-1] == "policy" and node._policy.resets == 1
    assert node._supervisor.count == 1 and node._supervisor.entries[0]["end_step"] is not None
    assert node._supervisor.entries[0]["outcome"] == "resumed"
    # back at the start pose
    assert np.linalg.norm(current.position - node._targets.randomized_start.position) < 0.002
    # HDF5 rows carry the flags on every action
    rows = node._writer.actions
    flags = [r["labels"]["extra"]["intervention"] for r in rows]
    codes = [int(r["labels"]["extra"]["intervention_phase"]) for r in rows]
    assert flags[0] is False and any(flags) and flags[-1] is False
    assert set(codes) >= {PHASES["pause"], PHASES["retract"], PHASES["move"], PHASES["settle"]}
    # recovery actions stay in the action space, and were commanded exactly
    for r in rows:
        if r["labels"]["extra"]["intervention"]:
            assert np.max(np.abs(r["action"]["effective_software_action_normalized"])) <= 1.0 + 1e-6
    # the learner's transitions are flagged too
    node._flush_pending_observation()
    infos = [i or {} for i in node._episode.step_infos]
    assert sum(bool(i.get("intervention")) for i in infos) == sum(flags)
    # the trial's attributes record the count and a log of each intervention
    monkeypatch.setattr(Phase1CollectorNode, "_sync_trial_attrs", lambda self: {})
    attrs = node._sync_trial_attrs()
    assert attrs["interventions"] == 1 and attrs["intervention_method"] == "retract_resume"
    assert attrs["intervention_assisted"] is False
    log = json.loads(attrs["intervention_log"])
    assert log[0]["reason"].startswith("contact force") and log[0]["start_step"] == 1
    assert log[0]["method"] == "retract_resume" and log[0]["good_flange_pose"]


def test_success_and_the_runaway_guard_are_off_while_recovering(node, monkeypatch):
    from sparr_phase1_collection.collector_node import Phase1CollectorNode

    monkeypatch.setattr(Phase1CollectorNode, "_lateral_offset_m", lambda self, b: 0.05)
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class Success:
        succeeded: bool

    monkeypatch.setattr(Phase1CollectorNode, "_evaluate_success", lambda self, b: Success(True))
    assert node._evaluate_success(None).succeeded and node._lateral_offset_m(None) == 0.05

    def recovering(phase):
        node._supervisor.executor = PlanExecutor([Hold(5, phase)], scales=Scales(SCALE, ROT_SCALE),
                                                 max_steps=10)

    recovering("retract")
    assert not node._evaluate_success(None).succeeded and node._lateral_offset_m(None) is None
    # a method finishing the insertion itself may succeed; the guard stays off
    recovering("insert")
    assert node._evaluate_success(None).succeeded and node._lateral_offset_m(None) is None


def test_requests_are_refused_outside_a_rollout_and_past_the_limit(node):
    from sparr_phase1_collection.trial_state_machine import TrialState

    node._lock = None
    assert node.request_intervention("x") is True
    assert node.request_intervention("again") is False  # one pending already
    node._supervisor.pending = None
    node._supervisor.count = node._interventions.max_per_trial
    assert node.request_intervention("x") is False
    node._supervisor.count = 0
    node._state_machine.state = TrialState.READY
    assert node.request_intervention("x") is False


@pytest.mark.parametrize("routing, send, online_flagged, demos", [
    ("success", True, True, "intervention"),   # HIL-SERL: corrections also as demos
    ("never", True, True, "none"),
    ("success", False, False, "none"),          # the learner never sees the recovery
])
def test_where_intervention_transitions_go(node, monkeypatch, routing, send, online_flagged,
                                           demos):
    import dataclasses

    from sparr_phase1_collection.action_pipeline import build_action_trace
    from sparr_phase1_collection.collector_node import Phase1CollectorNode
    from sparr_phase2_residual.residual_policy import ResidualOutputStats

    def base_only(self, sample, bundle):
        return build_action_trace(raw_mean=sample.raw_mean, raw_sample=sample.raw_sample,
                                  observed_flange_pose=bundle.snapshot.anchor_pose,
                                  flange_to_tcp=self._flange_to_tcp, config=self._action_config,
                                  deterministic=True)
    monkeypatch.setattr(Phase1CollectorNode, "_compose_action", base_only)
    current, forces = pose(0.5, 0.1, 0.041), [80.0, 80.0]
    for _ in range(80):
        current = tick(node, current, forces.pop(0) if forces else 0.0)
        if not node._supervisor.active and node._supervisor.count and \
                node._tick_intervention is None:
            break
    for _ in range(5):  # enough policy motion after it for an episode of its own
        current = tick(node, current, 0.0)

    class Store:
        def __init__(self):
            self.items = []

        def insert(self, item):
            self.items.append(item)

    node._interventions = dataclasses.replace(node._interventions, demo_buffer=routing,
                                              send_to_learner=send)
    node._actor_online, node._actor_demo = Store(), Store()
    node._client = node._promoter = node._pending_params = None
    node._mode, node._episodes_sent = "live", 0
    node._residual_stats = ResidualOutputStats()
    node._phase2 = types.SimpleNamespace(runtime=types.SimpleNamespace(action_scale=0.5))
    node.get_name = lambda: "test"
    node._ship_episode(accepted=True)

    flagged = [t["infos"].get("intervention", False) for t in node._actor_online.items]
    assert node._actor_online.items and any(flagged) is online_flagged
    demo = node._actor_demo.items
    if demos == "none":
        assert not demo
    else:
        assert demo and all(t["infos"]["intervention"] for t in demo)
        assert len(demo) == sum(flagged)


# -- success-rate gate --------------------------------------------------------------


def _supervisor(config, lines=None):
    return InterventionSupervisor(
        config, geometry=TaskGeometry((0, 0, 0.04), (0, 0, 0.04)),
        position_scale=SCALE, orientation_scale=ROT_SCALE, action_clip=1.0,
        control_rate_hz=15.0, log=(lines.append if lines is not None else (lambda m: None)))


def test_gate_config_parsing_and_validation():
    config = Phase2Config.from_mapping({"interventions": {
        "enabled": True, "detector": "stall", "min_success_rate": 0.6,
        "success_rate_trials": 10}}).interventions
    assert config.gated and "starts once 60% of the last 10 counted trials" in config.describe()
    assert not InterventionConfig().gated  # default: no gate, behaviour unchanged
    for bad in ({"min_success_rate": 1.5}, {"min_success_rate": -0.1},
                {"success_rate_trials": 0}):
        with pytest.raises(Phase2ConfigError):
            Phase2Config.from_mapping({"interventions": bad})


def test_the_gate_waits_for_a_full_window_then_stays_open():
    lines = []
    sup = _supervisor(InterventionConfig(enabled=True, detector="contact_force",
                                         min_success_rate=0.6, success_rate_trials=5), lines)
    assert not sup.gate_open and "waiting for 60%" in sup.describe()
    # Uncounted trials (retry replays, steered, no verdict) never move the window.
    for _ in range(10):
        sup.next_trial(accepted=True, counted=False)
    assert not sup.gate_open and "no trials yet" in sup.gate_line()
    # A success the recovery produced is not the policy's: it counts as a failure.
    sup.count = 1
    sup.next_trial(accepted=True)
    for ok in (True, True, False):
        sup.next_trial(accepted=ok)
    assert not sup.gate_open and "2/4" in sup.gate_line() and "4/5 trials" in sup.gate_line()
    sup.next_trial(accepted=True)  # window full: 3/5 = 60%
    assert sup.gate_open and any("interventions: on" in m for m in lines)
    for _ in range(10):  # it stays open however the policy does afterwards
        sup.next_trial(accepted=False)
    assert sup.gate_open and sup.trial_attrs()["intervention_gate_open"] is True


def test_an_ungated_supervisor_is_open_from_the_start():
    sup = _supervisor(InterventionConfig(enabled=True, detector="contact_force"))
    assert sup.gate_open and sup.trial_attrs()["intervention_gate_open"] is True


def test_which_trials_count_for_the_gate(node):
    from sparr_phase2_residual.collector_node import _NO_VERDICT_REASONS

    node._rejected_before_rollout = False
    node._attempt_repeat_index = 0
    node._failure_curriculum = None
    assert node._counts_for_intervention_gate("operator_confirmed_success")
    assert node._counts_for_intervention_gate("trial_timeout")
    assert not node._counts_for_intervention_gate(next(iter(_NO_VERDICT_REASONS)))
    node._attempt_repeat_index = 1  # a retry replay
    assert not node._counts_for_intervention_gate("trial_timeout")
    node._attempt_repeat_index = 0
    node._rejected_before_rollout = True
    assert not node._counts_for_intervention_gate("trial_timeout")
    node._rejected_before_rollout = False
    node._failure_curriculum = types.SimpleNamespace(last=types.SimpleNamespace(baseline=False))
    assert not node._counts_for_intervention_gate("trial_timeout")  # steered
    node._failure_curriculum.last.baseline = True
    assert node._counts_for_intervention_gate("trial_timeout")


def test_a_closed_gate_lets_the_policy_run_but_honours_requests(node, monkeypatch):
    import dataclasses

    from sparr_phase1_collection.action_pipeline import build_action_trace
    from sparr_phase1_collection.collector_node import Phase1CollectorNode

    def base_only(self, sample, bundle):
        return build_action_trace(raw_mean=sample.raw_mean, raw_sample=sample.raw_sample,
                                  observed_flange_pose=bundle.snapshot.anchor_pose,
                                  flange_to_tcp=self._flange_to_tcp, config=self._action_config,
                                  deterministic=True)
    monkeypatch.setattr(Phase1CollectorNode, "_compose_action", base_only)

    node._interventions = dataclasses.replace(node._interventions, min_success_rate=0.5,
                                              success_rate_trials=2)
    node._supervisor = InterventionSupervisor(
        node._interventions, geometry=TaskGeometry((0, 0, 0.04), (0, 0, 0.04)),
        position_scale=SCALE, orientation_scale=ROT_SCALE, action_clip=1.0,
        control_rate_hz=15.0, good_state=node._good_pose, level=node._level_about_tool_tip,
        log=node.get_logger().warning)
    jammed = pose(0.5, 0.1, 0.041)

    # Gate closed: a jam the detector would catch goes unhandled ...
    current = jammed
    for _ in range(5):
        current = tick(node, current, 80.0)
    assert node._supervisor.count == 0 and node._tick_intervention is None
    # ... but an explicit request is still honoured.
    node._lock = None
    assert node.request_intervention("operator") is True
    tick(node, current, 0.0)
    assert node._supervisor.count == 1 and node._supervisor.entries[0]["reason"] == "operator"

    # The operator-assisted trial counts as a failure; one unassisted success
    # then makes 1 of the last 2 (50%) and opens the gate. The same jam is caught.
    node._supervisor.next_trial(accepted=True)
    assert not node._supervisor.gate_open
    node._supervisor.next_trial(accepted=True)
    node._tick_intervention = None
    assert node._supervisor.gate_open
    current = jammed
    for _ in range(3):
        current = tick(node, current, 80.0)
    assert node._supervisor.count == 1
    assert node._supervisor.entries[0]["reason"].startswith("contact force")


# -- good-state source and what resumes after a recovery ----------------------------


def test_good_state_source_and_resume_policy_config():
    config = Phase2Config.from_mapping({"interventions": {
        "enabled": True, "detector": "stall", "good_state": "library", "learn_online": True,
        "good_state_source": "phase1", "resume_policy": "base_stochastic"}}).interventions
    text = config.describe()
    assert "good states from phase1 only" in text and "then base_stochastic" in text
    default = InterventionConfig()
    assert default.good_state_source == "any" and default.resume_policy == "residual"
    assert "base" in PHASES and PHASES["base"] == 8  # appended: earlier codes unchanged
    for bad in ({"good_state_source": "phase3"}, {"resume_policy": "base"}):
        with pytest.raises(Phase2ConfigError):
            Phase2Config.from_mapping({"interventions": bad})
    # "base" may be kept from the learner like any other phase.
    Phase2Config.from_mapping({"interventions": {"learner_exclude_phases": ["plan", "base"]}})


def _bundle(node, current, force=0.0):
    rec = record(node._trial_action_count)
    rec["robot"]["ext_wrench_tcp"] = np.array([0, 0, force, 0, 0, 0.0])
    rec["robot"]["flange_pose_world_xyzw"] = current.as_vector()
    rec["robot"]["tcp_pose_world_xyzw"] = current.as_vector()
    return rec, types.SimpleNamespace(record=rec, snapshot=types.SimpleNamespace(
        anchor_pose=current, tcp_pose=current))


@pytest.mark.parametrize("resume_policy", ["residual", "base_stochastic"])
def test_after_a_recovery_the_base_alone_drives_when_asked(node, monkeypatch, resume_policy):
    import dataclasses

    from sparr_phase1_collection.action_pipeline import build_action_trace
    from sparr_phase1_collection.collector_node import Phase1CollectorNode

    def mean_only(self, sample, bundle):  # stand-in for the policy path: the mean, no noise
        return build_action_trace(raw_mean=sample.raw_mean, raw_sample=sample.raw_sample,
                                  observed_flange_pose=bundle.snapshot.anchor_pose,
                                  flange_to_tcp=self._flange_to_tcp, config=self._action_config,
                                  deterministic=True)
    monkeypatch.setattr(Phase1CollectorNode, "_compose_action", mean_only)
    node._interventions = dataclasses.replace(node._interventions, resume_policy=resume_policy)
    node._supervisor = InterventionSupervisor(
        node._interventions, geometry=TaskGeometry((0, 0, 0.04), (0, 0, 0.04)),
        position_scale=SCALE, orientation_scale=ROT_SCALE, action_clip=1.0,
        control_rate_hz=15.0, good_state=node._good_pose, level=node._level_about_tool_tip,
        log=node.get_logger().warning)
    current = pose(0.5, 0.1, 0.09)
    sample = types.SimpleNamespace(raw_mean=np.full(6, 0.1), raw_sample=np.full(6, 0.6))

    # Before any recovery: the policy path, whatever resume_policy says.
    rec, bundle = _bundle(node, current)
    node._append_observation(rec)
    trace = node._compose_residual_action(sample, bundle)
    assert node._tick_intervention is None
    assert np.allclose(trace.effective_software_action, 0.1)

    # After a recovery has handed back control.
    node._supervisor.count = 1
    rec, bundle = _bundle(node, current)
    node._append_observation(rec)
    trace = node._compose_residual_action(sample, bundle)
    if resume_policy == "base_stochastic":
        # The base's stochastic sample, no residual; flagged as intervention phase "base".
        assert np.allclose(trace.effective_software_action, 0.6)
        assert trace.requested_residual is None and node._tick_intervention == (0, "base")
        assert node._supervisor.trial_attrs()["intervention_resume_policy"] == "base_stochastic"
    else:
        assert np.allclose(trace.effective_software_action, 0.1)
        assert node._tick_intervention is None
    # While a recovery is running the recovery controls, not the base.
    node._supervisor.executor = PlanExecutor([Hold(3, "settle")], scales=Scales(SCALE, ROT_SCALE),
                                             max_steps=10)
    assert not node._supervisor.base_in_control


def test_base_steps_are_recorded_with_their_own_phase(node):
    import dataclasses

    node._interventions = dataclasses.replace(node._interventions, resume_policy="base_stochastic")
    node._supervisor = InterventionSupervisor(
        node._interventions, geometry=TaskGeometry((0, 0, 0.04), (0, 0, 0.04)),
        position_scale=SCALE, orientation_scale=ROT_SCALE, action_clip=1.0,
        control_rate_hz=15.0, good_state=node._good_pose, level=node._level_about_tool_tip,
        log=node.get_logger().warning)
    node._supervisor.count = 1
    tick(node, pose(0.5, 0.1, 0.09), 0.0)
    extra = node._writer.actions[-1]["labels"]["extra"]
    assert extra["intervention"] is True and int(extra["intervention_phase"]) == PHASES["base"]
