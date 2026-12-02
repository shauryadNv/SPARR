"""Automated recovery end to end, on a simulated arm and socket (see intervention_sim).

A session first learns from a few successful trials (online), then a trial
lands 3 mm beside the hole and stalls on the rim; each method must recover.
"""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

from intervention_sim import (
    GEOMETRY,
    ROT_SCALE,
    SCALE,
    SEATED,
    Socket,
    flange_for_tip,
    run_trial,
    tip_of,
)
from sparr_phase2_residual.interventions import (
    InterventionConfig,
    InterventionError,
    InterventionLibrary,
    InterventionSupervisor,
    RecoveryTimeout,
)
from sparr_phase2_residual.interventions.agent import (
    ClaudePlanner,
    HeuristicPlanner,
    PlanError,
    PlanRequest,
    make_planner,
    validate_plan,
)
from sparr_phase2_residual.interventions.config import AgentConfig
from sparr_phase2_residual.interventions.predictor import FEATURE_NAMES, FailurePredictor

START_HEIGHT = 0.055


def supervisor(planner=None, library=None, **overrides):
    values = dict(enabled=True, detector=("stall",), method="retract_resume",
                  # The simulated policy cannot correct sideways, so its
                  # successes all start centred: match generously here.
                  good_state="library", match_max_lateral_m=0.004, match_min_support=1,
                  pause_steps=1, settle_steps=2, retract_m=0.02, lead_steps=5)
    values.update(overrides)
    lines = []
    sup = InterventionSupervisor(
        InterventionConfig(**values), geometry=GEOMETRY, position_scale=SCALE,
        orientation_scale=ROT_SCALE, action_clip=1.0, control_rate_hz=15.0,
        library=library, run_name="online:test", planner=planner, log=lines.append)
    sup.lines = lines
    return sup


def train(sup, trials=4):
    """Successful, unassisted trials the supervisor learns good states from."""
    for number in range(trials):
        trial = run_trial(sup, Socket(), flange_for_tip(0.0, 0.0, START_HEIGHT))
        assert trial.succeeded and sup.count == 0
        sup.end_trial(len(trial.phases))
        assert sup.next_trial(accepted=True, trial=f"t{number}").startswith("learned")
    cal = sup.calibration()
    assert cal is not None and cal.seated_height == pytest.approx(SEATED, abs=1e-4)


def failing_trial(sup, socket=None, **kw):
    """Lands 3 mm beside the hole: on the rim until something intervenes."""
    return run_trial(sup, socket or Socket(), flange_for_tip(0.003, 0.0, START_HEIGHT), **kw)


def test_retract_to_a_learned_good_state_then_the_policy_inserts():
    sup = supervisor()
    train(sup)
    trial = failing_trial(sup)
    assert trial.succeeded
    entry = sup.entries[0]
    assert sup.count == 1 and entry["reason"].startswith("stalled")
    assert entry["method"] == "retract_resume" and entry["library_entry"].startswith("online:test/")
    assert entry["outcome"] == "resumed" and not sup.assisted  # the policy did the insertion
    phases = trial.phases
    first = phases.index("pause")
    assert {"retract", "move", "settle"} <= set(phases[first:])
    assert phases[-1] == "policy"
    # The good state was above the hole, so the straight-down policy went in.
    assert np.linalg.norm(tip_of(trial.flange)[:2]) < 0.001
    attrs = sup.trial_attrs()
    assert attrs["interventions"] == 1 and json.loads(attrs["intervention_log"])[0]["end_step"]
    # Not learned from: the trial needed help.
    sup.end_trial(len(phases))
    assert sup.next_trial(accepted=True) is None and len(sup.library.entries) == 4


def test_replay_finishes_the_insertion_and_counts_as_assisted():
    sup = supervisor(method="replay")
    train(sup)
    trial = failing_trial(sup)
    assert trial.succeeded and sup.assisted
    assert "replay" in trial.phases and trial.phases[-1] == "replay"
    sup.end_trial(len(trial.phases))
    assert sup.entries[0]["outcome"] == "completed the insertion"
    assert sup.entries[0]["replay_steps"] > 5


def test_waypoints_insert_at_the_calibrated_hole_centre():
    sup = supervisor(method="waypoints")
    train(sup)
    trial = failing_trial(sup)
    assert trial.succeeded and sup.assisted and "insert" in trial.phases
    assert sup.entries[0]["approach_height_mm"] > (0.043 - SEATED) * 1e3


def test_a_waypoint_insertion_that_stalls_lifts_clear_and_hands_back():
    sup = supervisor(method="waypoints", max_per_trial=1)
    train(sup)
    # The socket moved 2 mm since the successes were recorded: the template misses.
    socket = Socket(hole=np.array([0.002, 0.0]))
    trial = failing_trial(sup, socket, max_ticks=250)
    entry = sup.entries[0]
    assert entry["failures"] and entry["failures"][0].startswith("insertion stalled")
    assert entry["outcome"] == "resumed" and not trial.succeeded
    # It lifted clear before handing back.
    after = trial.phases.index("insert") + trial.phases[trial.phases.index("insert"):].index("retract")
    assert "policy" in trial.phases[after:]


class ScriptedPlanner:
    """Plans at the given hole offsets (mm), one per request; records the requests."""

    name = "scripted"

    def __init__(self, *offsets, give_up_after=None):
        self.offsets = list(offsets)
        self.requests = []
        self.give_up_after = give_up_after

    def __call__(self, request: PlanRequest) -> dict:
        self.requests.append(request)
        if self.give_up_after is not None and len(self.requests) > self.give_up_after:
            return {"rationale": "no luck", "give_up": True, "waypoints": []}
        x, y = self.offsets[min(len(self.requests), len(self.offsets)) - 1]
        return {"rationale": f"try ({x}, {y})", "give_up": False, "waypoints": [
            {"x_mm": x, "y_mm": y, "height_mm": 12.0, "kind": "move", "speed": 1.0},
            {"x_mm": x, "y_mm": y, "height_mm": -2.0, "kind": "insert", "speed": 1.0}]}


def test_the_agent_replans_from_the_outcome_of_a_failed_attempt():
    planner = ScriptedPlanner((0.0, 0.0), (1.5, 0.0))
    sup = supervisor(method="agent", planner=planner)
    train(sup)
    trial = failing_trial(sup, Socket(hole=np.array([0.0015, 0.0])), max_ticks=600)
    assert trial.succeeded and sup.assisted
    first, second = planner.requests
    assert first.attempt == 1 and first.reason.startswith("stalled")
    assert first.tip_mm[0] == pytest.approx(3.0, abs=0.2)  # where it stalled, rel. to the hole
    assert first.library["successful_trials"] == 4 and first.library["example_trajectories"]
    assert second.attempt == 2 and second.previous[0]["outcome"].startswith("insertion stalled")
    plans = sup.entries[0]["plans"]
    assert [p["source"] for p in plans] == ["planner", "planner"]
    assert plans[0]["outcome"].startswith("insertion stalled") and plans[1]["outcome"] is None


def test_the_arm_holds_while_a_plan_is_awaited_then_falls_back():
    from concurrent.futures import Future

    from sparr_phase2_residual.interventions import Feedback, Hold, Scales
    from sparr_phase2_residual.interventions.agent import AwaitPlan

    sources = []
    wait = AwaitPlan(Future(), fallback=lambda source: {"from": source},
                     expand=lambda plan, at, source: sources.append(source) or [Hold(1, "move")],
                     timeout_ticks=3)
    phases, actions = [], []
    for _ in range(4):
        actions.append(wait.step(None, Feedback(), Scales(SCALE, ROT_SCALE)))
        phases.append(wait.phase)
    assert phases[:3] == ["plan"] * 3 and np.allclose(actions, 0.0)
    assert sources == ["heuristic (planner failed: no plan within 3 ticks)"]
    assert wait.finished


def test_the_agent_stops_when_the_planner_gives_up():
    planner = ScriptedPlanner((0.0, 0.0), give_up_after=1)
    sup = supervisor(method="agent", planner=planner, max_per_trial=1)
    train(sup)
    trial = failing_trial(sup, Socket(hole=np.array([0.0015, 0.0])), max_ticks=300)
    assert not trial.succeeded and sup.entries[0]["outcome"] == "resumed"
    assert sup.entries[0]["failures"][-1] == "the planner gave up"
    assert len(planner.requests) == 2


def test_a_failing_planner_falls_back_to_the_heuristic():
    def broken(request):
        raise RuntimeError("no network")

    sup = supervisor(method="agent", planner=broken)
    train(sup)
    trial = failing_trial(sup)
    assert trial.succeeded and sup.assisted
    assert sup.entries[0]["plans"][0]["source"].startswith("heuristic (planner failed: no network")


def test_an_invalid_plan_is_rejected_and_replaced():
    def wild(request):
        return {"rationale": "", "give_up": False, "waypoints": [
            {"x_mm": 40.0, "y_mm": 0.0, "height_mm": 5.0, "kind": "move", "speed": 1.0}]}

    sup = supervisor(method="agent", planner=wild)
    train(sup)
    assert failing_trial(sup).succeeded
    assert "mm from the hole" in sup.entries[0]["plans"][0]["source"]


def test_the_heuristic_searches_outward_from_the_hole_centre():
    config = InterventionConfig(enabled=True, method="agent", learn_online=True)
    planner = HeuristicPlanner(config)
    limits = {"max_offset_mm": 6.0, "min_height_mm": -2.0, "max_height_mm": 40.0,
              "max_waypoints": 8}
    offsets = []
    for attempt in range(1, 6):
        request = PlanRequest(attempt, 5, "x", (0, 0, 20), (0, 0, 0), (),
                              {"approach_mm": [0, 0, 12.0], "first_contact_mm": [0, 0, 7.0]},
                              limits)
        waypoints, give_up = validate_plan(planner(request), limits)
        assert not give_up and waypoints[-1].kind == "insert"
        offsets.append(waypoints[-1].relative_m[:2] * 1e3)
    radii = [np.linalg.norm(o) for o in offsets]
    assert radii[0] == 0 and radii == sorted(radii) and radii[-1] == pytest.approx(2.0)
    assert len({tuple(np.round(o, 3)) for o in offsets}) == 5


def test_plan_validation():
    limits = {"max_offset_mm": 6.0, "min_height_mm": -2.0, "max_height_mm": 40.0,
              "max_waypoints": 2}
    ok = {"x_mm": 1.0, "y_mm": 0.0, "height_mm": 5.0, "kind": "move", "speed": 0.5}
    assert len(validate_plan({"waypoints": [ok]}, limits)[0]) == 1
    for bad in ({**ok, "height_mm": -3.0}, {**ok, "speed": 0.0}, {**ok, "kind": "jump"},
                {**ok, "x_mm": float("nan")}, {"x_mm": 1.0}):
        with pytest.raises(PlanError):
            validate_plan({"waypoints": [bad]}, limits)
    with pytest.raises(PlanError):
        validate_plan({"waypoints": [ok, ok, ok]}, limits)
    with pytest.raises(PlanError):
        validate_plan({"waypoints": []}, limits)
    assert validate_plan({"waypoints": [], "give_up": True}, limits) == ([], True)


# -- the Claude planner, with a stand-in client --------------------------------------------


class _Messages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _client(stop_reason="end_turn", text=None):
    content = [types.SimpleNamespace(type="text", text=text)] if text is not None else []
    response = types.SimpleNamespace(stop_reason=stop_reason, content=content,
                                     stop_details=types.SimpleNamespace(category="cyber"))
    messages = _Messages(response)
    return types.SimpleNamespace(beta=types.SimpleNamespace(messages=messages)), messages


def _request():
    return PlanRequest(1, 4, "stalled", (3.0, 0.0, 8.0), (0.0, 0.0, 30.0), (),
                       {"successful_trials": 4}, {"max_offset_mm": 6.0})


def test_the_claude_planner_asks_for_a_structured_plan():
    plan = {"rationale": "centre", "give_up": False, "waypoints": []}
    client, messages = _client(text=json.dumps(plan))
    agent = AgentConfig(backend="claude", effort="low")
    assert ClaudePlanner(agent, client=client)(_request()) == plan
    call = messages.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["fallbacks"] == "default"
    assert call["output_config"]["effort"] == "low"
    assert call["output_config"]["format"]["schema"]["required"] == ["rationale", "give_up",
                                                                      "waypoints"]
    sent = json.loads(call["messages"][0]["content"])
    assert sent["tip_mm"] == [3.0, 0.0, 8.0] and sent["reason"] == "stalled"


@pytest.mark.parametrize("stop_reason, text, message", [
    ("refusal", None, r"declined \(cyber\)"),
    ("max_tokens", "{", "cut off"),
    ("end_turn", "not json", "not valid JSON"),
])
def test_the_claude_planner_reports_unusable_responses(stop_reason, text, message):
    client, _ = _client(stop_reason, text)
    with pytest.raises(PlanError, match=message):
        ClaudePlanner(AgentConfig(backend="claude"), client=client)(_request())


def test_the_claude_backend_needs_the_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    config = InterventionConfig(enabled=True, method="agent",
                                agent={"backend": "claude"})
    with pytest.raises(InterventionError, match="anthropic package"):
        make_planner(config)


# -- detection, limits and fallbacks ---------------------------------------------------------


def test_the_predictor_fires_before_the_stall_does():
    weights = np.zeros(len(FEATURE_NAMES))
    weights[FEATURE_NAMES.index("lateral_mm")] = 4.0
    predictor = FailurePredictor(
        contact_steps=5, mean=(0.0,) * 9, scale=(1.0,) * 9, weights=tuple(weights), bias=-6.0,
        threshold=0.9, target_precision=0.9, cv_precision=0.95, cv_recall=0.6, cv_auc=0.9,
        failures=50, successes=50)
    sup = supervisor(detector=("predictor", "stall"), library_path="unused.npz",
                     library=InterventionLibrary(predictor=predictor))
    train(sup)
    trial = failing_trial(sup)
    assert trial.succeeded and sup.entries[0]["reason"].startswith("predicted failure p=")
    # Fired 5 contact ticks in, where the stall detector needs 21.
    contact = int(np.flatnonzero(np.asarray(trial.forces) > 5)[0])
    assert sup.entries[0]["start_step"] == contact + 4


def test_a_method_without_its_data_falls_back_to_retract_resume():
    sup = supervisor(method="replay", good_state="start_pose")
    trial = failing_trial(sup, max_ticks=150)
    entry = sup.entries[0]
    assert entry["method"] == "retract_resume" and "unavailable" in entry["note"]


def test_at_most_max_per_trial_interventions():
    sup = supervisor(good_state="start_pose", max_per_trial=2)
    trial = failing_trial(sup, max_ticks=400)
    assert not trial.succeeded and sup.count == 2
    assert all(e["outcome"] == "resumed" for e in sup.entries)


def test_a_recovery_that_runs_too_long_is_logged_and_raised():
    sup = supervisor(good_state="start_pose", max_steps=3)
    with pytest.raises(RecoveryTimeout):
        failing_trial(sup)
    assert sup.entries[0]["outcome"].startswith("timeout")
    sup.end_trial(0)
    assert sup.next_trial(accepted=False) is None and sup.count == 0 and not sup.entries


def test_external_requests():
    sup = supervisor(detector=("service",), good_state="start_pose", max_per_trial=1)
    assert sup.request("operator") and not sup.request("twice")
    trial = run_trial(sup, Socket(), flange_for_tip(0.0, 0.0, START_HEIGHT))
    assert sup.entries[0]["reason"] == "operator" and sup.entries[0]["start_step"] == 0
    assert trial.succeeded  # back at the (centred) start, the policy goes in
    assert not sup.request("after the limit")


def test_config_validation_of_the_new_options():
    with pytest.raises(InterventionError, match="need a library"):
        InterventionConfig(enabled=True, method="replay", learn_online=False)
    with pytest.raises(InterventionError, match="predictor"):
        InterventionConfig(enabled=True, detector=["stall", "predictor"])
    with pytest.raises(InterventionError, match="unknown phase"):
        InterventionConfig(learner_exclude_phases=["thinking"])
    with pytest.raises(InterventionError, match="unknown key"):
        InterventionConfig.from_mapping({"agent": {"backend": "heuristic", "temperature": 1}})
    config = InterventionConfig.from_mapping({
        "enabled": True, "detector": ["stall", "contact_force"], "method": "agent",
        "agent": {"max_plans": 2}})
    assert config.detector == ("stall", "contact_force") and config.agent.max_plans == 2
    assert config.completes_insertion and "agent (heuristic, up to 2 plans)" in config.describe()


def test_without_a_confident_match_it_goes_to_the_start_pose_instead():
    sup = supervisor(match_max_lateral_m=0.001)  # the stall is 3 mm off every success
    train(sup)
    failing_trial(sup, max_ticks=150)
    entry = sup.entries[0]
    assert entry["plan"] == "retract to start_pose"
    assert "no confident match" in entry["fallback"] and "3.00 mm" in entry["fallback"]
    # replay has nothing to replay either: it falls back the same way.
    sup = supervisor(method="replay", match_max_lateral_m=0.001)
    train(sup)
    failing_trial(sup, max_ticks=150)
    assert sup.entries[0]["method"] == "retract_resume"
    assert "no confident match" in sup.entries[0]["note"]


def test_a_retract_reports_how_close_the_match_was_and_arrives_precisely():
    sup = supervisor()
    train(sup)
    trial = failing_trial(sup)
    entry = sup.entries[0]
    assert entry["match_lateral_mm"] == pytest.approx(3.0, abs=0.1)
    assert entry["match_support"] == 4 and entry["match_angle_deg"] < 0.1
    # Handed over within match_arrival_m of the known good state.
    handover = trial.phases.index("policy", trial.phases.index("settle"))
    good = np.asarray(entry["good_flange_pose"][:3])
    assert np.linalg.norm(trial.flanges[handover][:3] - good) <= 0.0005


def test_a_replay_that_leaves_the_recorded_path_is_abandoned():
    sup = supervisor(method="replay", max_per_trial=1)
    train(sup)
    # The socket moved 2 mm: the replayed plug lands on the rim, falls behind
    # the recording, and the replay is given up.
    trial = failing_trial(sup, Socket(hole=np.array([0.002, 0.0])), max_ticks=250)
    entry = sup.entries[0]
    assert entry["failures"][0].startswith("replay") and "off the recorded trajectory" in \
        entry["failures"][0]
    assert entry["outcome"] == "resumed" and not trial.succeeded and not sup.assisted
