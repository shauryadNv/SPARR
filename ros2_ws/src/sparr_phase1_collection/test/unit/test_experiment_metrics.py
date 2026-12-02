# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

import csv
import json
import math

import h5py
import numpy as np
import pytest

from sparr_phase1_collection import experiment_metrics as em

DT_NS = 100_000_000  # 0.1 s ticks keep the expected numbers round


def _add_trial(
    file,
    *,
    success,
    steps=10,
    label=None,
    positions=None,
    age_ms=30.0,
    skew_ms=5.0,
    force_n=2.0,
    attrs=None,
    cameras=("wrist_1", "wrist_2"),
    with_actions=True,
):
    trials = file.require_group("trials")
    trial = trials.create_group(f"trial_{len(trials):06d}")
    n = steps + 1
    label = label or ("success" if success else "failure")
    trial.attrs.update(
        {
            "attempt_index": len(trials) - 1,
            "accepted": bool(success),
            "operator_label": label,
            "auto_outcome": "success_candidate" if success else "timeout",
            "termination_reason": "operator_confirmed_success" if success else "trial_timeout",
            "export_eligible": True,
            "complete": True,
            "held_tick_count": 0,
            "held_guard_bitmask": 0,
        }
    )
    for camera in cameras:
        trial.attrs[f"{camera}_repeated_frame_count"] = 1
    trial.attrs.update(attrs or {})
    ticks = 1_000_000_000 + DT_NS * np.arange(n, dtype=np.int64)
    if positions is None:  # straight line along x at 0.1 m/s
        positions = np.zeros((n, 3))
        positions[:, 0] = 0.01 * np.arange(n)
    pose = np.zeros((n, 7))
    pose[:, :3] = positions
    pose[:, 6] = 1.0
    wrench = np.zeros((n, 6))
    wrench[:, 2] = force_n
    wrench[-1, 0] = 2 * force_n  # the peak, off-axis
    wrench[:, 4] = 0.5
    trial["observations/timing/control_tick_monotonic_ns"] = ticks
    trial["observations/robot/flange_pose_world_xyzw"] = pose
    trial["observations/robot/ext_wrench_tcp"] = wrench
    for camera in cameras:
        trial[f"observations/timing/{camera}_age_ns"] = np.full(n, int(age_ms * 1e6), np.int64)
    if len(cameras) > 1:
        trial["observations/timing/camera_skew_ns"] = np.full(n, int(skew_ms * 1e6), np.int64)
    # An image dataset the tool must never need.
    trial["observations/camera/wrist_1/rgb"] = np.zeros((n, 2, 2, 3), np.uint8)
    if with_actions and steps:
        trial["actions/timing/step_start_monotonic_ns"] = ticks[:-1]
        trial["actions/timing/inference_ns"] = np.full(steps, 4_000_000, np.int64)
        trial["actions/timing/composition_ns"] = np.full(steps, 1_000_000, np.int64)
        trial["actions/timing/publish_ns"] = np.full(steps, 500_000, np.int64)
        target = np.zeros((steps, 7))
        target[:, :3] = positions[1:]
        trial["actions/action/effective_software_flange_target_world_xyzw"] = target
        trial["actions/action/effective_software_action_normalized"] = np.zeros(
            (steps, 6), np.float32
        )
    return trial


def _session(path, outcomes, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.attrs["enabled_cameras"] = '["wrist_1","wrist_2"]'
        for success in outcomes:
            _add_trial(file, success=success, **kwargs)
    return path


def test_trial_metrics_of_a_known_trajectory(tmp_path):
    path = _session(tmp_path / "cond" / "s.h5", [True])
    rows, cameras, notes = em.load_trials([path])
    assert cameras == ["wrist_1", "wrist_2"] and notes == []
    (row,) = rows
    assert row["success"] == 1 and row["counted"] == 1 and row["operator_label"] == "success"
    assert row["termination_reason"] == "operator_confirmed_success"
    assert row["export_eligible"] == 1
    assert row["n_steps"] == 10
    assert row["cycle_time_s"] == pytest.approx(1.0)
    assert row["path_length_m"] == pytest.approx(0.10)
    # Constant velocity: no acceleration, no jerk, on the flange and the command.
    assert row["accel_rms_m_s2"] == pytest.approx(0.0, abs=1e-9)
    assert row["accel_peak_m_s2"] == pytest.approx(0.0, abs=1e-9)
    assert row["jerk_rms_m_s3"] == pytest.approx(0.0, abs=1e-9)
    assert row["cmd_accel_rms_m_s2"] == pytest.approx(0.0, abs=1e-9)
    assert row["action_second_diff_rms"] == pytest.approx(0.0)
    assert row["peak_force_n"] == pytest.approx(math.hypot(4.0, 2.0))
    assert row["rms_force_n"] == pytest.approx(math.sqrt((10 * 4.0 + 20.0) / 11))
    assert row["peak_torque_nm"] == pytest.approx(0.5)
    assert row["wrist_1_age_mean_ms"] == pytest.approx(30.0)
    assert row["wrist_2_age_max_ms"] == pytest.approx(30.0)
    assert row["camera_skew_mean_ms"] == pytest.approx(5.0)
    assert row["wrist_1_repeated_frame_count"] == 1
    assert row["inference_mean_ms"] == pytest.approx(4.0)
    assert row["inference_p95_ms"] == pytest.approx(4.0)
    assert row["publish_mean_ms"] == pytest.approx(0.5)
    assert row["control_period_mean_ms"] == pytest.approx(100.0)
    assert row["control_period_jitter_ms"] == pytest.approx(0.0, abs=1e-9)
    assert row["latency_injection_wrist_1_ms"] == 0.0


def test_constant_acceleration_is_recovered(tmp_path):
    n = 11
    t = 0.1 * np.arange(n)
    positions = np.zeros((n, 3))
    positions[:, 1] = 0.5 * 2.0 * t**2  # 2 m/s^2 along y
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as file:
        _add_trial(file, success=True, positions=positions)
    (row,) = em.load_trials([path])[0]
    assert row["accel_rms_m_s2"] == pytest.approx(2.0)
    assert row["accel_peak_m_s2"] == pytest.approx(2.0)
    assert row["jerk_rms_m_s3"] == pytest.approx(0.0, abs=1e-6)
    assert row["cmd_accel_rms_m_s2"] == pytest.approx(2.0)


def test_latency_attrs_are_read_when_present(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as file:
        _add_trial(
            file,
            success=True,
            attrs={
                "latency_injection_robot_state_ms": 0.0,
                "latency_injection_wrist_1_ms": 50.0,
                "latency_injection_wrist_2_ms": 20.0,
                "latency_discarded_action_count": 3,
            },
        )
    (row,) = em.load_trials([path])[0]
    assert row["latency_injection_wrist_1_ms"] == 50.0
    assert row["latency_injection_wrist_2_ms"] == 20.0
    assert row["latency_discarded_action_count"] == 3.0
    assert row["latency_delayed_tick_count"] == 0.0


def test_short_and_sparse_trials_give_nan_not_errors(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as file:
        _add_trial(file, success=False, steps=2)  # 3 samples: too few for smoothness
        _add_trial(file, success=False, steps=0, label="discarded", with_actions=False)
        _add_trial(file, success=True, cameras=("wrist_1",))  # one camera: no skew
        bare = file["trials"].create_group("trial_000003")  # nothing at all
        bare.attrs["operator_label"] = "failure"
    rows = em.load_trials([path])[0]
    short, discarded, single, bare_row = rows
    assert short["path_length_m"] == pytest.approx(0.02)
    assert math.isnan(short["accel_rms_m_s2"]) and math.isnan(short["jerk_rms_m_s3"])
    assert discarded["counted"] == 0 and discarded["n_steps"] == 0
    assert math.isnan(discarded["cycle_time_s"]) and math.isnan(discarded["inference_mean_ms"])
    assert math.isnan(single["camera_skew_mean_ms"])
    assert math.isnan(single["wrist_2_age_mean_ms"])
    assert bare_row["counted"] == 1 and bare_row["success"] == 0
    assert math.isnan(bare_row["peak_force_n"]) and math.isnan(bare_row["held_tick_count"])


def test_wilson_interval_matches_known_values():
    low, high = em.wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    low, high = em.wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    assert all(math.isnan(value) for value in em.wilson_interval(0, 0))


def test_conditions_group_by_folder_and_by_file(tmp_path):
    a1 = _session(tmp_path / "baseline" / "a1.h5", [True, True, True, False])
    a2 = _session(tmp_path / "baseline" / "a2.h5", [True] * 4 + [False])
    b = _session(tmp_path / "delay_50" / "b.h5", [True, False, False, False])
    with h5py.File(b, "a") as file:
        _add_trial(file, success=False, steps=0, label="discarded", with_actions=False)
    files = em.find_sessions([str(tmp_path)])
    assert files == [a1, a2, b]
    rows, cameras, _ = em.load_trials(files, "folder")
    conditions = {c["group"]: c for c in em.summarize_conditions(rows, cameras)}
    assert set(conditions) == {"baseline", "delay_50"}
    base = conditions["baseline"]
    assert (base["n_trials"], base["n_counted"], base["n_success"]) == (9, 9, 7)
    assert base["success_rate"] == pytest.approx(7 / 9)
    low, high = em.wilson_interval(7, 9)
    assert base["success_rate_wilson95_low"] == pytest.approx(low)
    assert base["success_rate_wilson95_high"] == pytest.approx(high)
    assert base["cycle_time_success_mean_s"] == pytest.approx(1.0)
    assert base["cycle_time_all_median_s"] == pytest.approx(1.0)
    assert base["mean_path_length_m"] == pytest.approx(0.10)
    delayed = conditions["delay_50"]
    # The discarded trial is listed but is not an attempt.
    assert (delayed["n_trials"], delayed["n_counted"], delayed["n_success"]) == (5, 4, 1)
    assert delayed["success_rate"] == pytest.approx(0.25)

    rows, cameras, _ = em.load_trials(files, "file")
    by_file = em.summarize_conditions(rows, cameras)
    assert [c["group"] for c in by_file] == ["baseline/a1.h5", "baseline/a2.h5", "delay_50/b.h5"]
    assert [c["n_success"] for c in by_file] == [3, 4, 1]


def test_retrospective_finds_a_perfectly_separating_feature(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as file:
        for index in range(40):
            success = index % 2 == 0
            # Camera age separates the outcomes exactly; skew is the same for all.
            _add_trial(file, success=success, age_ms=30.0 if success else 80.0 + index % 3)
    rows, cameras, _ = em.load_trials([path])
    result = em.retrospective(rows, cameras, permutations=500)
    assert result["n_trials"] == 40 and result["n_success"] == 20
    assert result["cautions"] == []
    features = {f["feature"]: f for f in result["features"]}
    age = features["wrist_1_age_mean_ms"]
    assert age["mean_success"] == pytest.approx(30.0)
    assert age["mean_failure"] > 79.0
    assert age["point_biserial_r"] < -0.99
    assert age["permutation_p"] == pytest.approx(1 / 501)
    # A constant feature has no correlation to report.
    assert math.isnan(features["camera_skew_mean_ms"]["point_biserial_r"])
    assert math.isnan(features["camera_skew_mean_ms"]["permutation_p"])
    quartiles = result["quartiles"]["wrist_1_age_mean_ms"]
    assert sum(q["n"] for q in quartiles) == 40
    assert quartiles[0]["success_rate"] == 1.0 and quartiles[-1]["success_rate"] == 0.0


def test_retrospective_cautions(tmp_path):
    path = _session(tmp_path / "s.h5", [True] * 5)
    rows, cameras, _ = em.load_trials([path])
    result = em.retrospective(rows, cameras, permutations=50)
    assert len(result["cautions"]) == 2
    assert "only 5 trials" in result["cautions"][0]
    assert "same outcome" in result["cautions"][1]
    assert all(math.isnan(f["point_biserial_r"]) for f in result["features"])
    assert result["quartiles"] == {}


def test_point_biserial_and_permutation_are_deterministic():
    feature = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    outcome = np.array([0, 0, 0, 1, 1, 1])
    assert em.point_biserial(feature, outcome) == pytest.approx(
        np.corrcoef(feature, outcome)[0, 1]
    )
    first = em.permutation_p_value(feature, outcome, 300)
    assert first == em.permutation_p_value(feature, outcome, 300)
    assert 0 < first <= 0.2  # exact two-sided value is 0.1


def test_main_text_csv_and_json(tmp_path, capsys):
    _session(tmp_path / "baseline" / "a.h5", [True, True, False])
    _session(tmp_path / "delay_50" / "b.h5", [True, False, False],
             attrs={"latency_injection_wrist_1_ms": 50.0})
    (tmp_path / "delay_50" / "broken.partial.h5").write_bytes(b"not an hdf5 file")
    conditions_csv = tmp_path / "conditions.csv"
    trials_csv = tmp_path / "trials.csv"
    code = em.main(
        [str(tmp_path), "--csv", str(conditions_csv), "--trials-csv", str(trials_csv),
         "--retrospective"]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "6 trial(s) in 2 session file(s)" in text
    assert "baseline" in text and "delay_50" in text
    assert "latency_injection_wrist_1_ms" in text
    assert "CAUTION: only 6 trials" in text
    assert "broken.partial.h5" in text and "cannot open" in text
    with open(conditions_csv, newline="") as handle:
        table = list(csv.DictReader(handle))
    assert [line["group"] for line in table] == ["baseline", "delay_50"]
    assert float(table[0]["success_rate"]) == pytest.approx(2 / 3)
    assert float(table[1]["mean_latency_injection_wrist_1_ms"]) == 50.0
    with open(trials_csv, newline="") as handle:
        trials = list(csv.DictReader(handle))
    assert len(trials) == 6 and trials[0]["cycle_time_s"] == "1.0"
    assert {"path_length_m", "peak_force_n", "jerk_rms_m_s3"} <= set(trials[0])

    assert em.main([str(tmp_path), "--json", "--retrospective"]) == 0
    result = json.loads(capsys.readouterr().out)  # strict JSON: no NaN tokens
    assert len(result["trials"]) == 6 and len(result["conditions"]) == 2
    assert result["retrospective"]["n_trials"] == 6
    assert any("broken.partial.h5" in note for note in result["notes"])


def test_main_reports_missing_paths_and_empty_input(tmp_path, capsys):
    assert em.main([str(tmp_path / "nope")]) == 1
    assert "no such session file or folder" in capsys.readouterr().err
    assert em.main([str(tmp_path)]) == 1
    assert "no trials found" in capsys.readouterr().err
