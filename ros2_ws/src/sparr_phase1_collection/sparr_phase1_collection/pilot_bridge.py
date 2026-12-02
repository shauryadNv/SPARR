# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Calls into the Pilot library (pilot.h) to trace observation-stream timing.

Three Pilot calls do the work, as in a Pilot inference node:

* ``pl_ingest_sensor`` when a robot state or camera frame arrives;
* ``pl_snapshot`` (then ``pl_snapshot_release``) at each policy tick;
* ``pl_get_trace`` to read back what every snapshot saw.

Each ingested sample is a one-element int64 tensor holding the sample's own
stamp, handed over through DLPack. Pilot stamps its arrival (ingress) on the
host's monotonic clock. The sample's stamp is converted to that same clock
before it is passed as the external timestamp, so every time in the trace is
directly comparable: ``ingress - external`` is how long a sample took to reach
the node, and the spread of ``external`` across streams is their skew.

Pilot allows one producer per sensor and one snapshot consumer; a lock here
keeps ROS callback threads within that.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

PL_MAX_SENSORS = 4
PL_MAX_TIMESTAMPS = 4
PL_NUM_MODES = 8
PL_MAX_TRACE_ENTRIES = 300000

PL_OK = 0
PL_QUEUE_FULL = 2
PL_ERRORS = {
    0: "PL_OK",
    1: "PL_ERROR",
    2: "PL_QUEUE_FULL",
    3: "PL_OUT_OF_ORDER",
    4: "PL_INVALID_ARGUMENT",
    5: "PL_UNSUPPORTED_BACKEND",
    6: "PL_OUT_OF_MEMORY",
}
PL_BACKEND_EMBEDDED = 0
PL_SENSOR_TIME = 1  # plClockType
PL_SYNC_LATEST = 0
PL_SAMPLE_STATUS = {0: "fresh", 1: "stale", 2: "missing"}

#: Name of the robot-state stream; cameras use their configured names.
ROBOT_STREAM = "robot_state"

_KDL_CPU = 1
_KDL_INT = 0
_USED_CAPSULE_NAME = b"used_dltensor"  # must outlive every renamed capsule


class PilotError(RuntimeError):
    """Pilot is unavailable or refused a call."""


class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class plOptions(ctypes.Structure):
    _fields_ = [
        ("sync_timestamp_type", ctypes.c_int),
        ("sync_strategy", ctypes.c_int),
        ("sync_epsilon", ctypes.c_int64),
    ]


class plSensorProfile(ctypes.Structure):
    _fields_ = [
        ("latency", ctypes.c_uint64),
        ("rb_sz", ctypes.c_int64),
        ("staleness_threshold", ctypes.c_int),
    ]


class plTimestamp(ctypes.Structure):
    _fields_ = [("time", ctypes.c_uint64), ("clock", ctypes.c_int)]


class plSensorData(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("timestamps", ctypes.POINTER(plTimestamp)),
        ("num_timestamps", ctypes.c_size_t),
        ("seq_num", ctypes.c_int),
    ]


class plSnapshotEntry(ctypes.Structure):
    _fields_ = [
        ("sensor_id", ctypes.c_int),
        ("sample", ctypes.POINTER(plSensorData)),
        ("status", ctypes.c_int),
        ("request_id", ctypes.c_int),
    ]


class plSnapshot(ctypes.Structure):
    _fields_ = [
        ("error", ctypes.c_int),
        ("request_id", ctypes.c_int),
        ("time", plTimestamp),
        ("entries", plSnapshotEntry * PL_MAX_SENSORS),
        ("num_entries", ctypes.c_size_t),
        ("span_ns", ctypes.c_int64),
        ("mode", ctypes.c_int),
    ]


class plTrace(ctypes.Structure):
    _fields_ = [
        ("request_id", ctypes.c_int),
        ("num_sensors", ctypes.c_int),
        ("sensor_ids", ctypes.c_int * PL_MAX_SENSORS),
        ("seq_nums", ctypes.c_int * PL_MAX_SENSORS),
        ("timestamps", (plTimestamp * PL_MAX_TIMESTAMPS) * PL_MAX_SENSORS),
        ("num_timestamps", ctypes.c_int * PL_MAX_SENSORS),
        ("statuses", ctypes.c_int * PL_MAX_SENSORS),
        ("modes", ctypes.c_int * PL_MAX_SENSORS),
        ("num_modes", ctypes.c_int),
        ("mode_values", ctypes.c_int * PL_NUM_MODES),
        ("mode_timestamps", plTimestamp * PL_NUM_MODES),
        ("action_timestamp", plTimestamp),
        ("is_action_valid", ctypes.c_int),
    ]


class plTraceHolder(ctypes.Structure):
    _fields_ = [("trace", ctypes.POINTER(plTrace)), ("num_entries", ctypes.c_size_t)]


def resolve_library_path(configured: str = "", repository_root: Optional[Path] = None) -> Path:
    """libpilot.so: the configured path, else $SPARR_PILOT_LIB, else <repo>/.pilot/."""

    candidates = [configured, os.environ.get("SPARR_PILOT_LIB", "")]
    if repository_root is not None:
        candidates.append(str(Path(repository_root) / ".pilot" / "libpilot.so"))
    for candidate in candidates:
        if candidate:
            path = Path(candidate).expanduser()
            if path.is_file():
                return path
    raise PilotError(
        "libpilot.so not found (looked at pilot.library_path, $SPARR_PILOT_LIB and "
        "<repo>/.pilot/libpilot.so). Build it with tools/build_pilot.sh <pilot checkout>."
    )


def _load(library_path: Path) -> ctypes.CDLL:
    try:
        lib = ctypes.CDLL(str(library_path))
    except OSError as error:
        raise PilotError(f"could not load {library_path}: {error}") from error
    lib.pl_create.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        plOptions,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pl_create.restype = ctypes.c_int
    lib.pl_register_sensor.argtypes = [
        ctypes.c_void_p,
        DLDataType,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        DLDevice,
        plSensorProfile,
    ]
    lib.pl_register_sensor.restype = ctypes.c_int
    lib.pl_ingest_sensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, plTimestamp]
    lib.pl_ingest_sensor.restype = ctypes.c_int
    lib.pl_snapshot.argtypes = [ctypes.c_void_p]
    lib.pl_snapshot.restype = plSnapshot
    lib.pl_snapshot_release.argtypes = [ctypes.c_void_p, ctypes.POINTER(plSnapshot)]
    lib.pl_snapshot_release.restype = ctypes.c_int
    lib.pl_get_trace.argtypes = [ctypes.c_void_p]
    lib.pl_get_trace.restype = plTraceHolder
    lib.pl_destroy.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.pl_destroy.restype = None
    return lib


_capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_capsule_pointer.restype = ctypes.c_void_p
_capsule_set_name = ctypes.pythonapi.PyCapsule_SetName
_capsule_set_name.argtypes = [ctypes.py_object, ctypes.c_char_p]
_capsule_set_name.restype = ctypes.c_int


def realtime_minus_monotonic_ns() -> int:
    """Offset that maps a wall-clock (ROS) stamp onto the host monotonic clock."""

    return time.time_ns() - time.monotonic_ns()


class PilotBridge:
    """One Pilot handle with one sensor per observation stream."""

    def __init__(
        self,
        library_path: Path,
        sensor_names: Sequence[str],
        *,
        ring_size: int = 64,
        staleness_threshold: int = 0,
    ) -> None:
        if not 1 <= len(sensor_names) <= PL_MAX_SENSORS:
            raise PilotError(f"Pilot takes 1 to {PL_MAX_SENSORS} sensors, got {len(sensor_names)}")
        self._lib = _load(Path(library_path))
        self._lock = threading.Lock()
        self._handle = ctypes.c_void_p()
        # PL_SENSOR_TIME: snapshot time and span compare the samples' own stamps.
        options = plOptions(PL_SENSOR_TIME, PL_SYNC_LATEST, 0)
        error = self._lib.pl_create(PL_BACKEND_EMBEDDED, None, options, ctypes.byref(self._handle))
        if error != PL_OK:
            raise PilotError(f"pl_create failed: {PL_ERRORS.get(error, error)}")
        self.sensor_names = tuple(sensor_names)
        self._sensor_ids: dict[str, int] = {}
        shape = (ctypes.c_int64 * 1)(1)
        for name in self.sensor_names:
            sensor_id = self._lib.pl_register_sensor(
                self._handle,
                DLDataType(_KDL_INT, 64, 1),
                1,
                shape,
                DLDevice(_KDL_CPU, 0),
                plSensorProfile(0, int(ring_size), int(staleness_threshold)),
            )
            if sensor_id < 0:
                self.close()
                raise PilotError(f"pl_register_sensor failed for {name!r}")
            self._sensor_ids[name] = sensor_id
        self.ingest_errors = {name: 0 for name in self.sensor_names}

    # ---- ingest ---------------------------------------------------------

    def ingest(self, name: str, stamp_ns: int) -> bool:
        """Hand Pilot one sample of stream ``name`` stamped ``stamp_ns`` (wall clock)."""

        payload = np.array([int(stamp_ns)], dtype=np.int64)
        capsule = payload.__dlpack__()
        tensor = _capsule_pointer(capsule, b"dltensor")
        external = plTimestamp(
            max(0, int(stamp_ns) - realtime_minus_monotonic_ns()), PL_SENSOR_TIME
        )
        with self._lock:
            if not self._handle:
                return False
            error = self._lib.pl_ingest_sensor(
                self._handle, self._sensor_ids[name], tensor, external
            )
        if error != PL_OK:
            # Ownership stayed here: the capsule frees the tensor when collected.
            self.ingest_errors[name] += 1
            return False
        # Pilot owns the tensor now and calls its deleter; stop the capsule doing so.
        _capsule_set_name(capsule, _USED_CAPSULE_NAME)
        return True

    # ---- snapshot -------------------------------------------------------

    def snapshot(self) -> Optional[dict[str, Any]]:
        """Take and release one snapshot. None until every stream has a sample."""

        with self._lock:
            if not self._handle:
                return None
            snap = self._lib.pl_snapshot(self._handle)
            if snap.error != PL_OK:
                return None
            result: dict[str, Any] = {
                "request_id": int(snap.request_id),
                "time_ns": int(snap.time.time),
                "span_ns": int(snap.span_ns),
                "streams": {},
            }
            for index in range(int(snap.num_entries)):
                entry = snap.entries[index]
                sample = entry.sample.contents
                stamps = [int(sample.timestamps[i].time) for i in range(sample.num_timestamps)]
                result["streams"][self.sensor_names[entry.sensor_id]] = {
                    "seq_num": int(sample.seq_num),
                    "status": PL_SAMPLE_STATUS.get(int(entry.status), str(entry.status)),
                    "external_ns": stamps[0],
                    "ingress_ns": stamps[1],
                }
            self._lib.pl_snapshot_release(self._handle, ctypes.byref(snap))
        return result

    # ---- trace ----------------------------------------------------------

    def trace_length(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            return int(self._lib.pl_get_trace(self._handle).num_entries)

    def trace(self, start: int = 0) -> dict[str, np.ndarray]:
        """Copy of trace rows from ``start``: one row per snapshot, columns per stream.

        ``external_ns`` is each sample's own stamp and ``ingress_ns`` its arrival
        in the node, both on the host monotonic clock.
        """

        count = len(self.sensor_names)
        with self._lock:
            holder = self._lib.pl_get_trace(self._handle) if self._handle else None
            total = int(holder.num_entries) if holder is not None else 0
            rows = max(0, total - int(start))
            if rows:
                address = ctypes.addressof(holder.trace.contents) + int(start) * ctypes.sizeof(
                    plTrace
                )
                raw = np.frombuffer(
                    ctypes.string_at(address, rows * ctypes.sizeof(plTrace)),
                    dtype=np.dtype(plTrace),
                )
            else:
                raw = np.zeros(0, dtype=np.dtype(plTrace))
        times = raw["timestamps"]["time"][:, :count, :].astype(np.int64)
        return {
            "request_id": raw["request_id"].astype(np.int64),
            "seq_num": raw["seq_nums"][:, :count].astype(np.int64),
            "status": raw["statuses"][:, :count].astype(np.int8),
            "external_ns": times[:, :, 0],
            "ingress_ns": times[:, :, 1],
            "capture_ns": times[:, :, 2],
        }

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.pl_destroy(self._handle, -1)
                self._handle = ctypes.c_void_p()


def save_trace(
    path: Path,
    *,
    sensor_names: Sequence[str],
    trace: Mapping[str, np.ndarray],
    ticks: Sequence[Mapping[str, Any]],
    attrs: Mapping[str, Any],
) -> Path:
    """Write one trial's Pilot trace joined with what the collector used per tick.

    ``ticks`` holds, per snapshot, the request id, the tick time and the stamps
    of the samples the policy was actually given (after any injected delay),
    all on the host monotonic clock.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(sensor_names)
    by_request = {int(tick["request_id"]): tick for tick in ticks}
    rows = len(trace["request_id"])
    tick_ns = np.full(rows, -1, dtype=np.int64)
    used_ns = np.full((rows, len(names)), -1, dtype=np.int64)
    for row, request_id in enumerate(trace["request_id"]):
        tick = by_request.get(int(request_id))
        if tick is None:
            continue
        tick_ns[row] = int(tick["tick_ns"])
        for column, name in enumerate(names):
            used_ns[row, column] = int(tick["used_ns"].get(name, -1))
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        sensor_names=np.array(names),
        tick_ns=tick_ns,
        used_ns=used_ns,
        **{key: np.asarray(value) for key, value in trace.items()},
        **{f"attr_{key}": np.asarray(value) for key, value in attrs.items()},
    )
    os.replace(temporary, path)
    return path
