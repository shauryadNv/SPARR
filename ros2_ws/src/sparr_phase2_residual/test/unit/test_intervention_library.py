"""The intervention library: features, the failure predictor, building, storing, choosing."""

from __future__ import annotations

import numpy as np
import pytest

from intervention_sim import (
    GEOMETRY,
    KEYPOINT,
    RIM,
    SEATED,
    Socket,
    flange_for_tip,
    run_trial,
    write_recording,
)
from sparr_phase1_collection.pose_math import Pose
from sparr_phase2_residual.interventions import Calibration, TaskGeometry, TrialTrace
from sparr_phase2_residual.interventions.features import (
    ContactCounter,
    quat_to_matrix,
    stalled,
    trial_features,
)
from sparr_phase2_residual.interventions.library import (
    InterventionLibrary,
    LibraryEntry,
    LibraryError,
    RunInfo,
)
from sparr_phase2_residual.interventions.predictor import (
    FailurePredictor,
    auc,
    fit_predictor,
    pick_threshold,
)

# -- features -----------------------------------------------------------------------


def test_the_socket_frame_follows_the_socket_axis_wherever_it_points():
    # The axis is the socket's local +x (as in the checkpoints); the socket is
    # rotated so that axis points along world +z.
    geometry = TaskGeometry((0, 0, 0.1925), (0.0375, 0, 0))
    q = np.array([0.0, -np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)])  # -90 deg about y
    keypoint = np.r_[0.4, 0.1, 0.05, q]
    frame = geometry.frame(keypoint)
    assert np.allclose(frame.axis, [0, 0, 1], atol=1e-9)
    point = np.array([0.403, 0.098, 0.08])
    local = frame.to_local(point)
    assert local[2] == pytest.approx(0.03)  # height along the axis
    assert np.linalg.norm(local[:2]) == pytest.approx(np.hypot(0.003, 0.002))
    assert np.allclose(frame.to_world(local), point)


def test_contact_needs_quiet_ticks_to_end_and_a_stall_needs_no_progress():
    counter = ContactCounter(release_steps=3)
    runs = [counter.update(c) for c in (1, 1, 0, 1, 0, 0, 0, 1)]
    assert runs == [1, 2, 3, 4, 5, 6, 0, 1]  # a 1-2 tick gap does not end a contact
    heights = np.array([0.05, 0.044] + [0.043] * 21)
    assert not stalled(heights[:-1], run=20, steps=20, progress_m=0.001)  # 1 mm in the window
    assert stalled(heights, run=21, steps=20, progress_m=0.001)
    assert not stalled(heights, run=19, steps=20, progress_m=0.001)


def test_live_trace_and_recorded_features_agree():
    trial = run_trial(None, Socket(), flange_for_tip(0.003, 0.0, 0.06), max_ticks=60)
    trace = TrialTrace(GEOMETRY, contact_force_n=5.0)
    for flange, force in zip(trial.flanges, trial.forces):
        trace.observe({"robot": {"flange_pose_world_xyzw": flange,
                                 "ext_wrench_world": np.r_[0, 0, force, 0, 0, 0]},
                       "task": {"socket_keypoint_exact_world_xyzw": KEYPOINT}})
    offline = trial_features(GEOMETRY, np.asarray(trial.flanges),
                             np.asarray([[0, 0, f, 0, 0, 0] for f in trial.forces]), KEYPOINT,
                             contact_force_n=5.0)
    online = trace.features()
    assert np.allclose(online.tip, offline.tip) and np.allclose(online.force, offline.force)
    assert np.array_equal(online.contact_run, offline.contact_run)
    assert offline.height[-1] == pytest.approx(RIM)  # resting on the rim
    assert trace.stalled(20, 0.001)


# -- the failure predictor -------------------------------------------------------------


def test_auc_and_threshold_picking():
    scores = np.array([0.1, 0.2, 0.35, 0.4, 0.8, 0.9])
    labels = np.array([0, 0, 1, 0, 1, 1], bool)
    assert auc(scores, labels) == pytest.approx(8 / 9)
    threshold, precision, recall = pick_threshold(scores, labels, 0.99, min_flagged=1)
    assert threshold == pytest.approx(0.8) and precision == 1.0 and recall == pytest.approx(2 / 3)
    assert pick_threshold(scores, labels, 0.99, min_flagged=3) is None


def test_the_predictor_is_confident_only_where_the_data_is():
    rng = np.random.default_rng(0)
    n = 80
    lateral = np.r_[rng.uniform(0, 1.0, n), rng.uniform(1.5, 4.0, n)]  # mm
    x = np.zeros((2 * n, 9))
    x[:, 2] = lateral
    x[:, 4] = np.r_[rng.uniform(2, 4, n), rng.uniform(0, 0.3, n)]  # descent, mm
    failed = np.r_[np.zeros(n, bool), np.ones(n, bool)]
    groups = [f"run{i % 7}" for i in range(2 * n)]
    model, note = fit_predictor(x, failed, groups, contact_steps=5, target_precision=0.9)
    assert model is not None, note
    assert model.cv_precision >= 0.9 and model.cv_recall > 0.8 and model.cv_auc > 0.95
    fail_x, ok_x = np.zeros(9), np.zeros(9)
    fail_x[2], ok_x[2], ok_x[4] = 3.0, 0.2, 3.0
    assert model.probability(fail_x) > model.threshold > model.probability(ok_x)
    assert FailurePredictor.from_dict(model.as_dict()) == model
    too_few, note = fit_predictor(x[:12], failed[:12], groups[:12], contact_steps=5)
    assert too_few is None and "too few" in note


# -- building from recordings --------------------------------------------------------


def _runs(tmp_path, *, rng_seed=0):
    """Two recordings: centred successes, rim stalls, and two 'successes' beside the socket."""
    rng = np.random.default_rng(rng_seed)
    paths = []
    for run in range(2):
        trials = []
        for _ in range(12):
            x, y = rng.uniform(-0.0006, 0.0006, 2)
            trials.append((run_trial(None, Socket(), flange_for_tip(x, y, 0.055)), True))
        for _ in range(12):
            angle = rng.uniform(0, 2 * np.pi)
            r = rng.uniform(0.002, 0.004)
            trials.append((run_trial(None, Socket(), flange_for_tip(
                r * np.cos(angle), r * np.sin(angle), 0.055), max_ticks=60), False))
        # Logged successes that never went in: beside the socket.
        for _ in range(2):
            trials.append((run_trial(None, Socket(), flange_for_tip(0.006, 0.0, 0.055),
                                     max_ticks=40), True))
        paths.append(write_recording(tmp_path / f"run{run}.h5", trials,
                                     created=f"2026-10-0{run + 1}T00:00:00+00:00"))
    return paths


def test_building_a_library_from_training_runs(tmp_path):
    from sparr_phase2_residual.interventions.builder import BuildOptions, build_library

    paths = _runs(tmp_path)
    # Not a policy run: ignored.
    write_recording(tmp_path / "replay.h5", [(run_trial(None, Socket(),
                    flange_for_tip(0, 0, 0.055)), True)], replay=True)
    lines = []
    # Synthetic plugs seat within 8 contact ticks; predict at 5.
    library = build_library([tmp_path], BuildOptions(predictor_contact_steps=5),
                            log=lines.append)

    assert set(library.runs) == {"run0.h5", "run1.h5"}
    for run in library.runs.values():
        assert run.successes == 14 and run.validated == 12 and run.failures == 12
        cal = run.calibration
        assert np.linalg.norm(cal.hole_xy) < 0.0006
        assert cal.seated_height == pytest.approx(SEATED, abs=1e-4)
        assert cal.rim_height == pytest.approx(RIM, abs=1e-4)
        assert any("did not end seated" in note for note in run.notes)
    assert len(library.entries) == 24  # the two beside the socket are left out
    entry = library.entries[0]
    assert 0 < entry.contact_index < len(entry.poses) and len(entry.targets) == len(entry.poses) - 1
    # The good pre-contact state is above the rim, the contact at it.
    tips = library.runs[entry.run].calibration.relative(entry.tips(GEOMETRY))
    assert tips[entry.good_index(5), 2] > tips[entry.contact_index, 2]
    assert tips[entry.contact_index, 2] == pytest.approx(RIM - SEATED, abs=0.0011)

    stall = library.meta["detector_stats"]["stall"]
    assert stall["failures_caught"] == stall["failures"] == 24
    assert stall["successes_flagged"] == 0
    assert library.predictor is not None and library.predictor.cv_precision >= 0.9
    assert any("replay" in line for line in lines)

    template = library.template(5)
    assert np.linalg.norm(template.contact[:2]) < 0.0006
    assert np.allclose(quat_to_matrix(template.orientation), quat_to_matrix([1.0, 0, 0, 0]))


def test_trials_that_already_had_an_intervention_are_left_out(tmp_path):
    from sparr_phase2_residual.interventions.builder import build_library

    trials = [(run_trial(None, Socket(), flange_for_tip(0, 0, 0.055)), True) for _ in range(4)]
    write_recording(tmp_path / "p2.h5", trials, interventions={0})
    library = build_library([tmp_path / "p2.h5"], log=lambda _: None)
    assert len(library.entries) == 3
    assert any("had an intervention" in note for note in library.runs["p2.h5"].notes)


def test_the_library_round_trips_and_the_cli_shows_it(tmp_path, capsys):
    from sparr_phase2_residual.interventions.cli import main

    paths = _runs(tmp_path)
    out = tmp_path / "lib" / "library.npz"
    assert main(["build", *map(str, paths), "--out", str(out),
                 "--predictor-contact-steps", "5"]) == 0
    loaded = InterventionLibrary.load(out)
    assert len(loaded.entries) == 24 and loaded.predictor is not None
    assert np.allclose(loaded.entries[3].poses, loaded.entries[3].poses.astype(np.float32))
    assert main(["show", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "run0.h5" in shown and "stall (30 ticks" in shown and "failure predictor" in shown
    with pytest.raises(LibraryError):
        InterventionLibrary.load(tmp_path / "missing.npz")


def test_a_dry_run_shows_the_recovery_a_recorded_failure_would_get(tmp_path, capsys):
    from sparr_phase2_residual.interventions.cli import main

    paths = _runs(tmp_path)
    library = tmp_path / "library.npz"
    assert main(["build", *map(str, paths), "--out", str(library)]) == 0
    config = tmp_path / "phase2.yaml"
    config.write_text("interventions:\n  detector: [stall]\n  method: waypoints\n")
    capsys.readouterr()
    # trial_000012 is the first rim stall of run0.
    assert main(["dry-run", str(paths[0]), "trial_000012", "--library", str(library),
                 "--config", str(config)]) == 0
    shown = capsys.readouterr().out
    assert "stalled: in contact" in shown and "waypoints: hole centre" in shown
    lines = [line for line in shown.splitlines() if line.strip().startswith("tick")]
    assert [line.split()[2] for line in lines] == ["pause", "retract", "move", "insert",
                                                   "settle", "end"]
    assert "plan finished" in lines[-1]
    # A success: nothing fires.
    assert main(["dry-run", str(paths[0]), "trial_000000", "--library", str(library),
                 "--config", str(config)]) == 0
    assert "no detector fired" in capsys.readouterr().out


# -- choosing from it ---------------------------------------------------------------------


def _library(offsets_mm, calibration=Calibration((0.0, 0.0), SEATED, RIM, support=5)):
    from sparr_phase2_residual.interventions.library import relative_poses

    entries = []
    for number, (x, y) in enumerate(offsets_mm):
        trial = run_trial(None, Socket(hole=np.array([x, y]) * 1e-3),
                          flange_for_tip(x * 1e-3, y * 1e-3, 0.055))
        forces = np.asarray(trial.forces)
        entries.append(LibraryEntry(
            run="r", trial=f"t{number}", trial_uuid="",
            poses=relative_poses(KEYPOINT, np.asarray(trial.flanges)),
            contact_index=int(np.flatnonzero(forces > 5)[0]),
            targets=relative_poses(KEYPOINT, np.asarray(trial.targets))))
    return InterventionLibrary([RunInfo("r", GEOMETRY, calibration)], entries)


def test_the_closest_good_state_is_matched_only_within_the_thresholds():
    library = _library([(0.9, 0.0), (0.1, 0.0), (-0.5, 0.5)])
    down = np.array([1.0, 0.0, 0.0, 0.0])  # the recorded orientation (socket frame = world)

    def match(current_mm, q=down, lateral=0.001, angle=3.0, support=1):
        return library.match(np.r_[np.asarray(current_mm) * 1e-3, 0.01], q, lead_steps=5,
                             max_lateral_m=lateral, max_angle_rad=np.radians(angle),
                             min_support=support)

    result = match([-0.6, 0.5])
    assert result.entry.trial == "t2" and result.lateral_m == pytest.approx(0.0001, abs=1e-6)
    assert result.support == 2  # t1 is within 1 mm too
    assert match([0.95, 0.0]).entry.trial == "t0"  # not the most centred: the closest
    # Too far: no match, but the closest distance is reported.
    far = match([4.0, 0.0])
    assert far.entry is None and far.support == 0 and far.lateral_m == pytest.approx(0.0031)
    # Close, but too few trials agree.
    assert match([-0.6, 0.5], support=3).entry is None
    # Tilted 5 degrees: outside a 3 degree threshold.
    tilt = np.array([np.cos(np.radians(2.5)), 0.0, np.sin(np.radians(2.5)), 0.0])
    tilted = match([-0.6, 0.5], q=tilt)
    assert tilted.entry is None and np.degrees(tilted.angle_rad) == pytest.approx(5.0)
    assert library.restrict(["nothing"]).match(
        np.zeros(3), down, lead_steps=5, max_lateral_m=1, max_angle_rad=1,
        min_support=1).entry is None


def test_entries_keep_their_place_relative_to_the_hole_on_a_moved_socket():
    library = _library([(0.0, 0.0)])
    entry = library.entries[0]
    moved = KEYPOINT + np.r_[0.01, -0.02, 0.0, 0, 0, 0, 0]
    pose = library.entry_pose(entry, 0, socket_keypoint=moved, calibration=None)
    original = library.entry_pose(entry, 0, socket_keypoint=KEYPOINT, calibration=None)
    assert np.allclose(pose.position - original.position, [0.01, -0.02, 0.0])
    # Today's runs say the hole is 1 mm further along x than the entry's run did.
    today = Calibration((0.001, 0.0), SEATED + 0.0005, RIM, support=5)
    shifted = library.entry_pose(entry, 0, socket_keypoint=KEYPOINT, calibration=today)
    assert np.allclose(shifted.position - original.position, [0.001, 0.0, 0.0005])


def test_geometry_mismatch_is_left_out():
    library = _library([(0.0, 0.0)])
    other = TaskGeometry((0, 0, 0.2), (0, 0, 0.04))
    compatible, dropped = library.compatible(other)
    assert not compatible.entries and dropped == ["r"]


def test_learning_online_calibrates_after_three_and_rejects_misfits():
    library = InterventionLibrary()

    def trace_of(x):
        trial = run_trial(None, Socket(hole=np.array([x, 0.0])), flange_for_tip(x, 0.0, 0.055))
        trace = TrialTrace(GEOMETRY, contact_force_n=5.0)
        for flange, force, target in zip(trial.flanges, trial.forces, trial.targets + [None]):
            trace.observe({"robot": {"flange_pose_world_xyzw": flange,
                                     "ext_wrench_world": np.r_[0, 0, force, 0, 0, 0]},
                           "task": {"socket_keypoint_exact_world_xyzw": KEYPOINT}})
            if target is not None:
                trace.command(target)
        return trace

    for i in range(3):
        assert library.learn(trace_of(0.0), run="online", trial=f"t{i}").startswith("learned")
    cal = library.calibration("online")
    assert cal is not None and cal.seated_height == pytest.approx(SEATED, abs=1e-4)
    # A "success" 5 mm away from where this run's plugs seat is not learned.
    assert library.learn(trace_of(0.005), run="online", trial="odd").startswith("not learned")
    assert len(library.entries) == 3 and len(library.entries[0].targets) > 0
    assert library.runs["online"].phase == "phase2"  # online successes are the residual's


# -- good states from Phase 1 recordings only ---------------------------------------


def _two_phase_library():
    """Run "p1" (Phase 1) with a good state at x=+0.3 mm, run "p2" (Phase 2) at x=-0.3 mm."""
    library = _library([(0.3, 0.0)])
    p1 = RunInfo("p1", GEOMETRY, library.runs["r"].calibration, phase="phase1")
    p2 = RunInfo("p2", GEOMETRY, library.runs["r"].calibration, phase="phase2")
    other = _library([(-0.3, 0.0)])
    from dataclasses import replace

    entries = [replace(library.entries[0], run="p1", trial="a"),
               replace(other.entries[0], run="p2", trial="b")]
    return InterventionLibrary([p1, p2], entries)


def test_the_builder_tags_each_run_with_its_phase(tmp_path):
    import h5py

    from sparr_phase2_residual.interventions.builder import build_library

    trials = [(run_trial(None, Socket(), flange_for_tip(0, 0, 0.055)), True) for _ in range(4)]
    write_recording(tmp_path / "phase1.h5", trials)
    write_recording(tmp_path / "phase2.h5", trials)
    with h5py.File(tmp_path / "phase2.h5", "r+") as f:
        f.attrs["phase2_target"] = "residual"
    library = build_library([tmp_path], log=lambda _: None)
    assert library.runs["phase1.h5"].phase == "phase1"
    assert library.runs["phase2.h5"].phase == "phase2"
    # The tag survives saving and loading.
    loaded = InterventionLibrary.load(library.save(tmp_path / "lib.npz"))
    assert {n: r.phase for n, r in loaded.runs.items()} == {"phase1.h5": "phase1",
                                                            "phase2.h5": "phase2"}


def test_phase1_only_good_states_ignore_residual_runs_but_not_the_calibration():
    library = _two_phase_library()
    down = np.array([1.0, 0.0, 0.0, 0.0])

    def closest(lib):
        return lib.match(np.r_[-0.0003, 0.0, 0.01], down, lead_steps=5, max_lateral_m=0.002,
                         max_angle_rad=np.radians(3), min_support=1)

    assert closest(library).entry.run == "p2"  # any run: the residual's is closest
    library.good_state_phases = frozenset({"phase1"})
    match = closest(library)
    assert match.entry.run == "p1" and match.support == 1 and match.candidates == 1
    assert library.template(5).entries == 1
    assert library.restrict(["p"]).good_state_phases == frozenset({"phase1"})  # views keep it
    assert library.calibration("p2") is not None  # where the hole is: every run still counts
    # A library built before runs were tagged has nothing to offer under the filter.
    from dataclasses import replace

    untagged = InterventionLibrary([RunInfo("old", GEOMETRY, library.runs["p1"].calibration)],
                                   [replace(library.entries[0], run="old")])
    untagged.good_state_phases = frozenset({"phase1"})
    assert closest(untagged).entry is None and closest(untagged).candidates == 0


def test_the_supervisor_applies_the_phase1_only_filter_and_says_so():
    from sparr_phase2_residual.interventions import InterventionConfig, InterventionSupervisor

    lines = []
    config = InterventionConfig(enabled=True, detector="stall", method="retract_resume",
                                good_state="library", good_state_source="phase1")
    supervisor = InterventionSupervisor(
        config, geometry=GEOMETRY, position_scale=np.full(3, 0.002),
        orientation_scale=np.full(3, 0.01), action_clip=1.0, control_rate_hz=15.0,
        library=_two_phase_library(), log=lines.append)
    assert supervisor.library.good_state_phases == frozenset({"phase1"})
    assert any("Phase 1 recordings only -- 1 trajectories from 1 run(s)" in m for m in lines)
    assert "good states from phase1 only" in config.describe()
