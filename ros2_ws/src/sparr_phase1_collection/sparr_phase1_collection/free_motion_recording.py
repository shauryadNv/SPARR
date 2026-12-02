"""HDF5 recording of a free-motion run (:mod:`free_motion`).

One file per run, ``sparr_free_motion_<UTC>.h5`` (``.partial.h5`` until it is
closed cleanly). Each segment is a trial group laid out like a SPARR Phase 1
trial, with the same dataset names, minus the cameras, socket and policy:

``trials/trial_NNNNNN/observations/{robot,timing,validity}/...``  N rows: the
    robot state at each control tick, as the collector records it.
``trials/trial_NNNNNN/actions/{action,timing,mapping,extra}/...`` and
``labels/command_valid``  M = N - 1 rows: the command composed from
    observation k; observation k + 1 is the state at the next tick.
    ``actions/extra/phase`` says what each command did (``PHASE_NAMES``) and
    ``actions/extra/mirrored_axes`` (bit i = axis i) which axes the box turned
    back.

A segment's last observation is also the next segment's first. Every
RobotStates message received during the run (about 1 kHz) is stored in arrival
order under ``stream/{robot,timing}/...``, with the same field names. Settings,
the start pose and provenance are JSON strings under ``metadata/``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock, Thread
from typing import Any, Mapping, Optional, Sequence
import uuid

import h5py
import numpy as np

from .hdf5_schema import ACTION_CONVENTION, POSE_CONVENTION
from .pose_math import Pose
from .robot_state import RobotStateSnapshot, SpatialVector, Wrench

SCHEMA_NAME = "sparr_free_motion"
SCHEMA_VERSION = "1.0.0"

#: RobotStates joint arrays, recorded under their own names.
JOINT_FIELDS = (
    "q",
    "theta",
    "dq",
    "dtheta",
    "tau",
    "tau_des",
    "tau_dot",
    "tau_ext",
    "tau_interact",
    "temperature",
)
#: Recorded name -> RobotStates field, for the stamped 6-D fields.
WRENCH_FIELDS = {
    "ft_sensor_raw_flange": "ft_sensor_raw",
    "ext_wrench_tcp": "ext_wrench_in_tcp",
    "ext_wrench_world": "ext_wrench_in_world",
    "ext_wrench_tcp_raw": "ext_wrench_in_tcp_raw",
    "ext_wrench_world_raw": "ext_wrench_in_world_raw",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pose(pose: Optional[Pose]) -> np.ndarray:
    return np.full(7, np.nan) if pose is None else pose.as_vector()


def _joints(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, np.float64).reshape(-1)
    return array if array.shape == (7,) else np.full(7, np.nan)


def _spatial(value: Optional[SpatialVector]) -> np.ndarray:
    if value is None:
        return np.full(6, np.nan)
    return np.asarray((*value.linear.as_tuple(), *value.angular.as_tuple()), np.float64)


def _wrench(value: Optional[Wrench]) -> np.ndarray:
    if value is None:
        return np.full(6, np.nan)
    return np.asarray((*value.force.as_tuple(), *value.torque.as_tuple()), np.float64)


def wrench_world(snapshot: RobotStateSnapshot) -> np.ndarray:
    """The external wrench estimate in the world frame, NaN if absent."""
    return _wrench(snapshot.ext_wrench_in_world)


def observation_record(
    snapshot: RobotStateSnapshot,
    *,
    receive_monotonic_ns: int,
    control_tick_monotonic_ns: int,
    robot_state_valid: bool,
) -> dict[str, Any]:
    """One tick's robot state, under the Phase 1 observation dataset names."""
    record: dict[str, Any] = {
        "observations/timing/ros_stamp_ns": np.int64(snapshot.ros_timestamp_ns),
        "observations/timing/robot_stamp_ns": np.int64(
            -1 if snapshot.robot_timestamp_ns is None else snapshot.robot_timestamp_ns
        ),
        "observations/timing/monotonic_receive_ns": np.int64(receive_monotonic_ns),
        "observations/timing/control_tick_monotonic_ns": np.int64(control_tick_monotonic_ns),
        "observations/validity/robot_state": bool(robot_state_valid),
        "observations/robot/flange_pose_world_xyzw": _pose(snapshot.flange_pose),
        "observations/robot/tcp_pose_world_xyzw": _pose(snapshot.tcp_pose),
        "observations/robot/tcp_velocity_world": _spatial(snapshot.tcp_velocity),
    }
    for name in JOINT_FIELDS:
        record[f"observations/robot/{name}"] = _joints(getattr(snapshot, name))
    for name, source in WRENCH_FIELDS.items():
        record[f"observations/robot/{name}"] = _wrench(getattr(snapshot, source))
    return record


def action_record(
    *,
    phase: int,
    action: np.ndarray,
    mirrored: np.ndarray,
    action_scale: float,
    flange_target: Pose,
    tcp_target: Pose,
    step_start_monotonic_ns: int,
    command_ros_stamp_ns: int,
    composition_ns: int,
    publish_ns: int,
    command_published: bool,
    command_valid: bool,
) -> dict[str, Any]:
    """One tick's command, under the Phase 1 action dataset names."""
    action = np.asarray(action, np.float64).reshape(6)
    mirrored_axes = int(np.dot(np.asarray(mirrored, bool).reshape(6), 1 << np.arange(6)))
    return {
        "actions/action/delta_scaled_pose_rel": action * float(action_scale),
        "actions/action/requested_flange_target_world_xyzw": flange_target.as_vector(),
        "actions/action/effective_software_flange_target_world_xyzw": flange_target.as_vector(),
        "actions/action/submitted_controller_tcp_target_world_xyzw": tcp_target.as_vector(),
        "actions/action/effective_software_action_normalized": action.astype(np.float32),
        "actions/action/command_wrench": np.zeros(6),
        "actions/action/command_velocity": np.zeros(6),
        "actions/action/command_acceleration": np.zeros(6),
        "actions/action/command_published": bool(command_published),
        "actions/action/guard_bitmask": np.uint32(0),
        "actions/timing/step_start_monotonic_ns": np.int64(step_start_monotonic_ns),
        "actions/timing/command_ros_stamp_ns": np.int64(command_ros_stamp_ns),
        "actions/timing/composition_ns": np.int64(composition_ns),
        "actions/timing/publish_ns": np.int64(publish_ns),
        "actions/extra/phase": np.int8(phase),
        "actions/extra/mirrored_axes": np.uint8(mirrored_axes),
        "labels/command_valid": bool(command_valid),
    }


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _xyz(vector: Any) -> tuple[float, float, float]:
    return (vector.x, vector.y, vector.z)


def stream_block(messages: Sequence[tuple[int, Any]]) -> dict[str, np.ndarray]:
    """RobotStates messages ``(monotonic receive ns, message)`` as arrays.

    Reads the message fields directly, with the same meaning as
    :func:`~sparr_phase1_collection.robot_state.adapt_robot_states`, which is
    too slow to run on every message.
    """
    count = len(messages)
    block: dict[str, np.ndarray] = {
        "stream/timing/ros_stamp_ns": np.empty(count, np.int64),
        "stream/timing/robot_stamp_ns": np.empty(count, np.int64),
        "stream/timing/monotonic_receive_ns": np.empty(count, np.int64),
        "stream/robot/flange_pose_world_xyzw": np.empty((count, 7)),
        "stream/robot/tcp_pose_world_xyzw": np.empty((count, 7)),
        "stream/robot/tcp_velocity_world": np.empty((count, 6)),
        **{f"stream/robot/{name}": np.empty((count, 7)) for name in JOINT_FIELDS},
        **{f"stream/robot/{name}": np.empty((count, 6)) for name in WRENCH_FIELDS},
    }
    for row, (received_ns, message) in enumerate(messages):
        block["stream/timing/ros_stamp_ns"][row] = _stamp_ns(message.header.stamp)
        block["stream/timing/robot_stamp_ns"][row] = _stamp_ns(message.robot_timestamp)
        block["stream/timing/monotonic_receive_ns"][row] = received_ns
        for name, source in (
            ("flange_pose_world_xyzw", message.flange_pose.pose),
            ("tcp_pose_world_xyzw", message.tcp_pose.pose),
        ):
            orientation = source.orientation
            block[f"stream/robot/{name}"][row] = (
                *_xyz(source.position),
                orientation.x,
                orientation.y,
                orientation.z,
                orientation.w,
            )
        accel = message.tcp_vel.accel
        block["stream/robot/tcp_velocity_world"][row] = (
            *_xyz(accel.linear),
            *_xyz(accel.angular),
        )
        for name in JOINT_FIELDS:
            block[f"stream/robot/{name}"][row] = getattr(message, name)
        for name, source in WRENCH_FIELDS.items():
            wrench = getattr(message, source).wrench
            block[f"stream/robot/{name}"][row] = (*_xyz(wrench.force), *_xyz(wrench.torque))
    return block


def _attr_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, (str, bool, int, float, np.generic)):
        return value
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.dtype.kind in "biuf":
            return array
    return json.dumps(value, sort_keys=True, default=str)


class WriterError(RuntimeError):
    """The recording failed or cannot keep up; the run must stop."""


class FreeMotionWriter:
    """Writes one run on a background thread, so the control tick never waits on disk.

    Calls are queued and return at once. Observation and action rows are
    buffered and written ``rows_per_write`` at a time; stream blocks are
    written as they come, or dropped (and counted) if the queue is full.
    """

    def __init__(
        self,
        final_path: str | Path,
        *,
        root_attrs: Mapping[str, Any],
        metadata: Mapping[str, Any],
        queue_size: int = 4096,
        rows_per_write: int = 15,
    ) -> None:
        self.final_path = Path(final_path)
        self.partial_path = self.final_path.with_name(
            self.final_path.name.removesuffix(".h5") + ".partial.h5"
        )
        for path in (self.final_path, self.partial_path):
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        self.partial_path.parent.mkdir(parents=True, exist_ok=True)
        self._rows_per_write = max(1, int(rows_per_write))
        self._file = h5py.File(self.partial_path, "w", libver="latest")
        attrs = {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "pose_convention": POSE_CONVENTION,
            "action_convention": ACTION_CONVENTION,
            "session_uuid": str(uuid.uuid4()),
            "created_utc": _utc_now(),
            "closed_cleanly": False,
            **root_attrs,
        }
        for key, value in attrs.items():
            self._file.attrs[str(key)] = _attr_value(value)
        group = self._file.create_group("metadata")
        for key, value in metadata.items():
            group.create_dataset(
                str(key),
                data=json.dumps(value, sort_keys=True, default=str),
                dtype=h5py.string_dtype("utf-8"),
            )
        self._file.create_group("trials")
        self._file.flush()

        self._queue: Queue = Queue(maxsize=int(queue_size))
        self._fatal: Optional[BaseException] = None
        self._fatal_lock = Lock()
        self._closed = False
        self.dropped_stream_messages = 0
        # Writer-thread state.
        self._trial: Optional[h5py.Group] = None
        self._datasets: dict[str, h5py.Dataset] = {}
        self._rows: list[dict[str, Any]] = []
        self._observations = 0
        self._actions = 0
        self._stream_rows = 0
        self._thread = Thread(target=self._run, name="sparr-free-motion-writer", daemon=False)
        self._thread.start()

    # ---- control thread ------------------------------------------------

    def check_health(self) -> None:
        with self._fatal_lock:
            error = self._fatal
        if error is not None:
            raise WriterError(f"recording failed: {error}") from error
        if self._closed:
            raise WriterError("recording is closed")

    def start_segment(self, index: int, attrs: Mapping[str, Any]) -> None:
        self._put(("start", int(index), dict(attrs)))

    def append_observation(self, record: Mapping[str, Any]) -> None:
        self._put(("observation", dict(record)))

    def append_action(self, record: Mapping[str, Any]) -> None:
        self._put(("action", dict(record)))

    def finish_segment(self, attrs: Mapping[str, Any]) -> None:
        self._put(("finish", dict(attrs)))

    def set_root_attrs(self, attrs: Mapping[str, Any]) -> None:
        self._put(("attrs", dict(attrs)))

    def append_stream(self, messages: Sequence[tuple[int, Any]]) -> None:
        if not messages:
            return
        try:
            self._queue.put_nowait(("stream", list(messages)))
        except Full:
            self.dropped_stream_messages += len(messages)

    def close(self, *, clean: bool, timeout_s: float = 60.0) -> Path:
        """Flush everything; a clean close renames the file to ``.h5``."""
        if self._closed:
            return self.final_path if self.final_path.exists() else self.partial_path
        self._closed = True
        self._queue.put(("close", bool(clean)), timeout=timeout_s)
        self._thread.join(timeout=timeout_s)
        if self._thread.is_alive():
            raise WriterError("the recording did not finish writing in time")
        with self._fatal_lock:
            error = self._fatal
        if error is not None or not clean:
            return self.partial_path
        return self.final_path

    def _put(self, command: tuple) -> None:
        self.check_health()
        try:
            self._queue.put_nowait(command)
        except Full as exc:
            raise WriterError(f"recording queue is full ({self._queue.maxsize})") from exc

    # ---- writer thread -------------------------------------------------

    def _run(self) -> None:
        while True:
            try:
                command = self._queue.get(timeout=0.25)
            except Empty:
                continue
            try:
                if command[0] == "close":
                    self._close(clean=command[1])
                    return
                with self._fatal_lock:
                    failed = self._fatal is not None
                if not failed:
                    getattr(self, f"_on_{command[0]}")(*command[1:])
            except BaseException as exc:  # noqa: BLE001 - reported via check_health
                with self._fatal_lock:
                    if self._fatal is None:
                        self._fatal = exc
                if command[0] == "close":
                    try:
                        self._file.close()
                    except Exception:  # noqa: BLE001
                        pass
                    return

    def _on_start(self, index: int, attrs: dict[str, Any]) -> None:
        if self._trial is not None:
            self._on_finish({"termination_reason": "superseded"})
        self._trial = self._file["trials"].create_group(f"trial_{index:06d}")
        defaults = {
            "attempt_index": index,
            "complete": False,
            "accepted": False,
            "start_utc": _utc_now(),
            "termination_reason": "in_progress",
        }
        for key, value in {**defaults, **attrs}.items():
            self._trial.attrs[key] = _attr_value(value)
        self._file["trials"].attrs["count"] = len(self._file["trials"])
        self._datasets = {}
        self._rows = []
        self._observations = 0
        self._actions = 0

    def _on_observation(self, record: dict[str, Any]) -> None:
        if self._trial is None:
            raise RuntimeError("observation outside a segment")
        if self._observations != self._actions:
            raise RuntimeError("an observation must follow each action")
        if self._rows and "actions/mapping/next_observation_index" in self._rows[-1]:
            self._rows[-1]["actions/mapping/next_observation_index"] = np.int64(
                self._observations
            )
        self._rows.append(record)
        self._observations += 1
        if len(self._rows) >= 2 * self._rows_per_write:
            self._write_rows()

    def _on_action(self, record: dict[str, Any]) -> None:
        if self._trial is None or self._observations != self._actions + 1:
            raise RuntimeError("an action needs exactly one unmatched observation")
        record["actions/mapping/observation_index"] = np.int64(self._observations - 1)
        record["actions/mapping/next_observation_index"] = np.int64(-1)
        self._rows.append(record)
        self._actions += 1

    def _on_finish(self, attrs: dict[str, Any]) -> None:
        if self._trial is None:
            return
        self._write_rows(final=True)
        complete = self._observations == self._actions + 1
        updates = {
            "complete": complete,
            "end_utc": _utc_now(),
            "observation_count": self._observations,
            "action_count": self._actions,
            **attrs,
        }
        for key, value in updates.items():
            self._trial.attrs[key] = _attr_value(value)
        self._trial = None
        self._file.flush()

    def _on_attrs(self, attrs: dict[str, Any]) -> None:
        for key, value in attrs.items():
            self._file.attrs[key] = _attr_value(value)

    def _on_stream(self, messages: list[tuple[int, Any]]) -> None:
        block = stream_block(messages)
        start = self._stream_rows
        for path, values in block.items():
            dataset = self._file.get(path)
            if dataset is None:
                dataset = self._file.create_dataset(
                    path,
                    shape=(0, *values.shape[1:]),
                    maxshape=(None, *values.shape[1:]),
                    chunks=(4096, *values.shape[1:]),
                    dtype=values.dtype,
                )
            dataset.resize(start + len(values), axis=0)
            dataset[start:] = values
        self._stream_rows = start + len(messages)

    def _write_rows(self, *, final: bool = False) -> None:
        """Append buffered rows; keeps an action whose next observation is pending."""
        rows = self._rows
        keep: list[dict[str, Any]] = []
        if not final and rows and "actions/mapping/observation_index" in rows[-1]:
            rows, keep = rows[:-1], rows[-1:]
        observations = [r for r in rows if "actions/mapping/observation_index" not in r]
        actions = [r for r in rows if "actions/mapping/observation_index" in r]
        for group in (observations, actions):
            if not group:
                continue
            for path in group[0]:
                values = np.stack([np.asarray(r[path]) for r in group])
                dataset = self._datasets.get(path)
                if dataset is None:
                    dataset = self._trial.create_dataset(
                        path,
                        shape=(0, *values.shape[1:]),
                        maxshape=(None, *values.shape[1:]),
                        chunks=(256, *values.shape[1:]),
                        dtype=values.dtype,
                    )
                    self._datasets[path] = dataset
                start = dataset.shape[0]
                dataset.resize(start + len(values), axis=0)
                dataset[start:] = values
        self._rows = keep

    def _close(self, *, clean: bool) -> None:
        with self._fatal_lock:
            failed = self._fatal is not None
        if not failed:
            if self._trial is not None:
                self._on_finish({"termination_reason": "recording_closed"})
            self._file.attrs["stream_rows"] = self._stream_rows
            self._file.attrs["stream_dropped_messages"] = self.dropped_stream_messages
            if clean:
                self._file.attrs["closed_cleanly"] = True
                self._file.attrs["completed_utc"] = _utc_now()
        self._file.flush()
        self._file.close()
        if clean and not failed:
            os.replace(self.partial_path, self.final_path)


__all__ = [
    "FreeMotionWriter",
    "JOINT_FIELDS",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "WRENCH_FIELDS",
    "WriterError",
    "action_record",
    "observation_record",
    "stream_block",
    "wrench_world",
]
