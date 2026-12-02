"""Free-motion recording: row layout, the RobotStates stream and the HDF5 writer."""

import time
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sparr_phase1_collection.free_motion import PHASE_RANDOM, PHASE_STOP
from sparr_phase1_collection.free_motion_recording import (
    JOINT_FIELDS,
    SCHEMA_NAME,
    WRENCH_FIELDS,
    FreeMotionWriter,
    WriterError,
    action_record,
    observation_record,
    stream_block,
    wrench_world,
)
from sparr_phase1_collection.pose_math import Pose
from sparr_phase1_collection.robot_state import adapt_robot_states


def _stamp(ns):
    return SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def _vector(x, y, z):
    return SimpleNamespace(x=x, y=y, z=z)


def _header(ns):
    return SimpleNamespace(stamp=_stamp(ns), frame_id="world")


def _pose_stamped(ns, x):
    return SimpleNamespace(
        header=_header(ns),
        pose=SimpleNamespace(
            position=_vector(x, 0.1, 0.3), orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
        ),
    )


def _message(k):
    """A RobotStates-like message whose values encode ``k``."""
    ns = 1_000_000_000 + k * 1_000_000
    wrench = SimpleNamespace(
        header=_header(ns),
        wrench=SimpleNamespace(force=_vector(k, 0, 1), torque=_vector(0, 0, 0.1)),
    )
    return SimpleNamespace(
        header=_header(ns),
        robot_timestamp=_stamp(5 * ns),
        **{name: [float(k + j) for j in range(7)] for name in JOINT_FIELDS},
        tcp_pose=_pose_stamped(ns, 0.5 + k),
        tcp_vel=SimpleNamespace(
            header=_header(ns),
            accel=SimpleNamespace(linear=_vector(k, 0, 0), angular=_vector(0, 0, 1)),
        ),
        flange_pose=_pose_stamped(ns, 0.4 + k),
        **{source: wrench for source in WRENCH_FIELDS.values()},
    )


def _observation(k):
    return observation_record(
        adapt_robot_states(_message(k)),
        receive_monotonic_ns=10 + k,
        control_tick_monotonic_ns=20 + k,
        robot_state_valid=True,
    )


def _action(k, phase=PHASE_RANDOM):
    target = Pose([0.4 + k, 0.1, 0.3], [0, 0, 0, 1])
    return action_record(
        phase=phase,
        action=np.full(6, 0.5),
        mirrored=np.array([True, False, True, False, False, False]),
        action_scale=0.004,
        flange_target=target,
        tcp_target=Pose([0.4 + k, 0.1, 0.15], [0, 0, 0, 1]),
        step_start_monotonic_ns=20 + k,
        command_ros_stamp_ns=30 + k,
        composition_ns=1,
        publish_ns=2,
        command_published=True,
        command_valid=True,
    )


def _writer(path, **kwargs):
    return FreeMotionWriter(
        path,
        root_attrs={"execution_mode": "live", "action_scales": [0.002, 0.004]},
        metadata={"plan": [{"index": 0}], "workspace": {"floor_keypoint_z": 0.141}},
        **kwargs,
    )


def test_observation_uses_phase1_dataset_names():
    record = _observation(3)
    assert record["observations/timing/ros_stamp_ns"] == 1_003_000_000
    assert record["observations/timing/robot_stamp_ns"] == 5_015_000_000
    np.testing.assert_array_equal(record["observations/robot/q"], np.arange(3.0, 10.0))
    robot = {k.removeprefix("observations/robot/"): v for k, v in record.items()}
    np.testing.assert_array_equal(robot["flange_pose_world_xyzw"], [3.4, 0.1, 0.3, 0, 0, 0, 1])
    np.testing.assert_array_equal(robot["ext_wrench_world"], [3, 0, 1, 0, 0, 0.1])
    snapshot = adapt_robot_states(_message(3))
    np.testing.assert_array_equal(robot["ext_wrench_world"], wrench_world(snapshot))
    assert record["observations/validity/robot_state"] is True


def test_action_records_scaled_delta_and_mirrored_axes():
    record = _action(0)
    np.testing.assert_allclose(record["actions/action/delta_scaled_pose_rel"], np.full(6, 0.002))
    assert record["actions/extra/mirrored_axes"] == 0b101
    assert record["actions/extra/phase"] == PHASE_RANDOM
    assert record["labels/command_valid"] is True


def test_stream_block_matches_the_adapter():
    messages = [(100 + k, _message(k)) for k in range(4)]
    block = stream_block(messages)
    for k in range(len(messages)):
        expected = _observation(k)
        for name in ("flange_pose_world_xyzw", "tcp_pose_world_xyzw", "tcp_velocity_world",
                     *JOINT_FIELDS, *WRENCH_FIELDS):
            np.testing.assert_array_equal(
                block[f"stream/robot/{name}"][k], expected[f"observations/robot/{name}"]
            )
        for name in ("ros_stamp_ns", "robot_stamp_ns"):
            assert block[f"stream/timing/{name}"][k] == expected[f"observations/timing/{name}"]
    np.testing.assert_array_equal(block["stream/timing/monotonic_receive_ns"], [100, 101, 102, 103])


@pytest.mark.parametrize("rows_per_write", [1, 2, 15])
def test_writer_round_trip(tmp_path, rows_per_write):
    writer = _writer(tmp_path / "run.h5", rows_per_write=rows_per_write)
    writer.start_segment(0, {"mode": "held", "action_scale": 0.004})
    for k in range(5):
        writer.append_observation(_observation(k))
        writer.append_action(_action(k))
        writer.append_stream([(k, _message(k)), (k, _message(k))])
    writer.append_observation(_observation(5))
    writer.finish_segment({"termination_reason": "segment_complete"})
    # The next segment starts from the same observation.
    writer.start_segment(1, {"mode": "park"})
    writer.append_observation(_observation(5))
    writer.append_action(_action(5, phase=PHASE_STOP))
    writer.append_observation(_observation(6))
    writer.finish_segment({"termination_reason": "operator_interrupt"})
    writer.set_root_attrs({"termination_reason": "operator_interrupt"})
    path = writer.close(clean=True)

    assert path == tmp_path / "run.h5" and not (tmp_path / "run.partial.h5").exists()
    with h5py.File(path, "r") as f:
        assert f.attrs["schema_name"] == SCHEMA_NAME
        assert f.attrs["closed_cleanly"]
        assert f.attrs["termination_reason"] == "operator_interrupt"
        assert list(f.attrs["action_scales"]) == [0.002, 0.004]
        assert f.attrs["stream_rows"] == 10
        assert "floor_keypoint_z" in f["metadata/workspace"][()].decode()
        first, second = f["trials/trial_000000"], f["trials/trial_000001"]
        assert first.attrs["complete"] and second.attrs["complete"]
        assert first.attrs["observation_count"] == 6 and first.attrs["action_count"] == 5
        assert first.attrs["mode"] == "held"
        assert first["observations/robot/q"].shape == (6, 7)
        np.testing.assert_array_equal(first["observations/robot/q"][:, 0], np.arange(6.0))
        mapping = first["actions/mapping"]
        np.testing.assert_array_equal(mapping["observation_index"], np.arange(5))
        np.testing.assert_array_equal(mapping["next_observation_index"], np.arange(1, 6))
        np.testing.assert_array_equal(
            first["actions/action/effective_software_flange_target_world_xyzw"][:, 0],
            0.4 + np.arange(5.0),
        )
        assert second["actions/extra/phase"][()].tolist() == [PHASE_STOP]
        np.testing.assert_array_equal(
            second["observations/robot/q"][0], first["observations/robot/q"][-1]
        )
        assert second.attrs["termination_reason"] == "operator_interrupt"
        assert f["stream/robot/q"].shape == (10, 7)
        np.testing.assert_array_equal(f["stream/robot/q"][::2, 0], np.arange(5.0))


def test_unfinished_segment_is_marked_incomplete(tmp_path):
    writer = _writer(tmp_path / "run.h5")
    writer.start_segment(0, {})
    writer.append_observation(_observation(0))
    writer.append_action(_action(0))
    path = writer.close(clean=True)
    with h5py.File(path, "r") as f:
        trial = f["trials/trial_000000"]
        assert not trial.attrs["complete"]
        assert trial.attrs["termination_reason"] == "recording_closed"
        assert trial["actions/mapping/next_observation_index"][()].tolist() == [-1]


def test_unclean_close_keeps_the_partial_file(tmp_path):
    writer = _writer(tmp_path / "run.h5")
    path = writer.close(clean=False)
    assert path == tmp_path / "run.partial.h5" and path.exists()
    with h5py.File(path, "r") as f:
        assert not f.attrs["closed_cleanly"]


def test_writer_refuses_to_overwrite_and_reports_failures(tmp_path):
    (tmp_path / "run.h5").touch()
    with pytest.raises(FileExistsError):
        _writer(tmp_path / "run.h5")
    writer = _writer(tmp_path / "other.h5")
    writer.append_action(_action(0))  # no segment: the writer thread fails
    with pytest.raises(WriterError):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            writer.check_health()
            time.sleep(0.01)
    assert writer.close(clean=True) == tmp_path / "other.partial.h5"
