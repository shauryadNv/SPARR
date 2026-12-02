"""``replay.reset: reverse``: retracing the previous replay's path between replays."""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sparr_phase1_collection.collector_node import Phase1CollectorNode  # noqa: E402
from sparr_phase1_collection.demo_replay import (  # noqa: E402
    DemoReplayConfig,
    ReplayConfigError,
    reverse_reset_poses,
    summary_json,
    ReplayTally,
)
from sparr_phase1_collection.demo_replay_node import DemoReplayNode  # noqa: E402
from sparr_phase1_collection.motion import PoseSequenceTrajectory, TimedPoseTrajectory  # noqa: E402
from sparr_phase1_collection.pose_math import Pose, compose_poses  # noqa: E402

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def pose(z_mm: float, x_mm: float = 0.0) -> Pose:
    return Pose(np.array([x_mm, 0.0, z_mm]) * 1e-3, IDENTITY)


def descent(n: int = 5) -> list[Pose]:
    """A replay path: straight down 1 mm per step."""
    return [pose(-float(i)) for i in range(n)]


def test_reset_config_defaults_to_retract_and_is_validated():
    assert DemoReplayConfig().reset == "retract"
    assert DemoReplayConfig.from_mapping({"replay": {"reset": "reverse"}}).reset == "reverse"
    with pytest.raises(ReplayConfigError):
        DemoReplayConfig(reset="teleport")
    with pytest.raises(ReplayConfigError):
        DemoReplayConfig(reverse_time_scale=0.5)
    with pytest.raises(ReplayConfigError):
        DemoReplayConfig(reverse_max_start_distance_m=0.0)
    assert '"reset": "reverse"' in summary_json(ReplayTally(), DemoReplayConfig(reset="reverse"))


def test_the_reverse_path_runs_from_here_back_to_where_the_replay_began():
    path = descent()
    poses, why_not = reverse_reset_poses(path, pose(-4.2), 0.005)
    assert why_not == ""
    z = [p.position[2] * 1e3 for p in poses]
    assert np.allclose(z, [-4.2, -4, -3, -2, -1, 0])


def test_steps_where_the_arm_stood_still_are_skipped():
    path = descent() + [pose(-4.0)] * 20  # held the last target for the success check
    poses, _ = reverse_reset_poses(path, pose(-4.0), 0.005)
    assert len(poses) == 6


def test_no_reverse_without_a_path_or_after_the_arm_moved():
    poses, why_not = reverse_reset_poses([], pose(0.0), 0.005)
    assert poses is None and "no path" in why_not
    poses, why_not = reverse_reset_poses(descent(), pose(-4.0, x_mm=8.0), 0.005)
    assert poses is None and "from where the previous replay ended" in why_not


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(("info", msg))

    def warning(self, msg):
        self.lines.append(("warning", msg))

    def error(self, msg):
        self.lines.append(("error", msg))


def make_node(reset: str, previous_path, here: Pose):
    node = object.__new__(DemoReplayNode)
    log = _Log()
    node.get_logger = lambda: log
    node._replay_config = DemoReplayConfig(sources=("x",), reset=reset)
    node._config = types.SimpleNamespace(
        policy=types.SimpleNamespace(control_rate_hz=10.0),
        trial_control=types.SimpleNamespace(reposition_timeout_s=2.0),
    )
    node._latest_snapshot = types.SimpleNamespace(anchor_pose=here)
    node._previous_path = list(previous_path)
    node._path = []
    # What Phase 1's _start_trial planned: a two-stage retraction.
    node._trajectory = TimedPoseTrajectory(here, pose(30.0), 0, 10**9)
    node._retraction_queue = [(pose(60.0), "lift")]
    node._trajectory_deadline_ns = 0
    node._segment_stable_steps = 3
    node._last_diagnostic_reason = ""
    node._mode = "live"
    node._current = None
    node._writer = None
    return node, log


def test_reverse_reset_replaces_the_retraction():
    node, _ = make_node("reverse", descent(), pose(-4.0))
    node._begin_reset()
    assert isinstance(node._trajectory, PoseSequenceTrajectory)
    assert node._retraction_queue == []
    assert np.allclose(node._trajectory.goal.position, pose(0.0).position)
    assert node._trajectory.step_ns == 100_000_000  # 10 Hz, scale 1
    assert node._reset_used == "reverse" and node._reversing
    assert node._previous_path == []  # used once


def test_retract_mode_and_unusable_paths_keep_the_phase1_retraction():
    node, _ = make_node("retract", descent(), pose(-4.0))
    node._begin_reset()
    assert isinstance(node._trajectory, TimedPoseTrajectory)
    assert node._reset_used == "retract"

    node, log = make_node("reverse", descent(), pose(-4.0, x_mm=20.0))
    node._begin_reset()
    assert isinstance(node._trajectory, TimedPoseTrajectory)
    assert node._retraction_queue  # untouched
    assert node._reset_used == "retract"
    assert any(level == "warning" for level, _ in log.lines)

    node, log = make_node("reverse", [], pose(-4.0))  # first replay of a session
    node._begin_reset()
    assert node._reset_used == "retract" and not log.lines


def test_a_reverse_that_falls_behind_is_stopped(monkeypatch):
    calls = []
    monkeypatch.setattr(Phase1CollectorNode, "_tick_reposition", lambda self: calls.append(1))
    node, _ = make_node("reverse", descent(), pose(-4.0))
    node._begin_reset()
    rejected = []
    node._reject_trial = lambda reason, bit: rejected.append(reason)

    node._tick_reposition()  # on the path
    assert calls == [1] and not rejected

    node._latest_snapshot = types.SimpleNamespace(anchor_pose=pose(-4.0, x_mm=15.0))
    node._tick_reposition()
    assert rejected == ["reverse_reset_lagging"] and calls == [1]
    assert not node._reversing


def test_every_reverse_tick_is_recorded_with_what_was_commanded(monkeypatch):
    def fake_tick(self):
        target = self._trajectory.sample(time.monotonic_ns())
        self._publish_tcp_target(compose_poses(target, self._flange_to_tcp))
        if self._trajectory.complete(time.monotonic_ns()):
            # Phase 1 moves on to the start pose on the tick the path ends.
            self._trajectory = TimedPoseTrajectory(target, pose(0.0, x_mm=5.0), 0, 10**9)

    monkeypatch.setattr(Phase1CollectorNode, "_tick_reposition", fake_tick)
    monkeypatch.setattr(Phase1CollectorNode, "_publish_tcp_target", lambda self, tcp: 0)
    node, _ = make_node("reverse", descent(), pose(-4.0))
    rows = []
    node._writer = types.SimpleNamespace(
        append_reset_step=lambda obs, cmd: rows.append((obs, cmd))
    )
    node._flange_to_tcp = Pose(np.array([0.0, 0.0, 0.1]), IDENTITY)
    node._make_input_bundle = lambda now: types.SimpleNamespace(record={"robot": "state"})
    node._begin_reset()
    node._trajectory = PoseSequenceTrajectory(node._trajectory.poses, 0, 1)  # already over

    node._tick_reposition()  # the last tick of the reversed path
    assert len(rows) == 1
    obs, cmd = rows[0]
    assert obs == {"robot": "state"} and cmd["phase"] == "reverse" and cmd["published"]
    assert np.allclose(cmd["flange_target_world_xyzw"][:3], pose(0.0).position)
    assert np.allclose(cmd["tcp_target_world_xyzw"][:3], [0.0, 0.0, 0.1])

    node._tick_reposition()  # the move to the start pose: not part of the reverse
    assert len(rows) == 1 and not node._reversing
