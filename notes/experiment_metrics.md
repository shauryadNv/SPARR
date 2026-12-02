# experiment_metrics: per-condition success, cycle time, smoothness, timing

Analysis tool for the latency experiments (and any other SPARR session data).
It reads session HDF5 files from Phase 1 collection, Phase 2 collection and
eval, which all share one layout. It needs only numpy and h5py and never reads
image datasets, so a multi-GB session takes a few seconds.

## Usage

Run inside the container (the host Python has no numpy/h5py):

    python3 -m sparr_phase1_collection.experiment_metrics <session .h5 or folder> ...
        [--group-by folder|file] [--csv OUT.csv] [--trials-csv OUT.csv]
        [--json] [--retrospective]

- A folder is searched recursively for `*.h5` (including `*.partial.h5`).
  A file that cannot be opened is skipped and listed under `note:`.
- A **condition** is one session folder (`--group-by folder`, default: the
  folder that directly contains the file) or one session file
  (`--group-by file`). Labels are paths relative to the common parent.
- `--csv` writes the per-condition table (every column), `--trials-csv` one row
  per trial, `--json` prints conditions, trials, notes and the retrospective.
- `--retrospective` relates the timing features of every trial to success.

Examples:

    # one eval sweep, one condition per sub-folder
    python3 -m sparr_phase1_collection.experiment_metrics data/eval/<name>/<ckpt>
    # retrospective over existing data, with per-trial CSV
    python3 -m sparr_phase1_collection.experiment_metrics data/eval/nov_30 \
        --retrospective --trials-csv /tmp/trials.csv

## What is read

Per trial group `trials/trial_NNNNNN`:

- attributes: `accepted`, `operator_label`, `auto_outcome`,
  `termination_reason`, `export_eligible`, `complete`, `attempt_index`,
  `held_tick_count`, `held_guard_bitmask`, `<cam>_repeated_frame_count`,
  `latency_injection_{robot_state,wrist_1,wrist_2}_ms`,
  `latency_discarded_action_count`, `latency_delayed_tick_count`;
- `observations/timing/control_tick_monotonic_ns`, `<cam>_age_ns`,
  `camera_skew_ns`;
- `observations/robot/flange_pose_world_xyzw` (first three columns),
  `observations/robot/ext_wrench_tcp`;
- `actions/timing/{step_start_monotonic_ns,inference_ns,composition_ns,publish_ns}`;
- `actions/action/effective_software_flange_target_world_xyzw`,
  `actions/action/effective_software_action_normalized`.

Cameras come from the file attribute `enabled_cameras`. Anything missing gives
an empty cell (NaN), never an error.

## What "success" is

- `success` = the trial attribute `accepted` (the operator-confirmed verdict;
  in the recorded data it is true exactly when `operator_label == "success"`).
- `counted` = `accepted` or `operator_label` is `success` or `failure`. Trials
  labelled `discarded` (for example a reposition timeout before the policy
  ran) or `node_shutdown` are listed per trial but are **not** attempts:
  success rates, cycle times and all per-condition means use counted trials
  only. `n_trials` is everything in the files, `n_counted` the denominator.
- `auto_outcome` and `termination_reason` are reported as recorded, not used.

## Per-trial columns

| column | definition |
|---|---|
| `n_steps` | number of actions (rows of `actions/timing/step_start_monotonic_ns`) |
| `cycle_time_s` | last minus first control tick (`observations/timing/control_tick_monotonic_ns`, one per observation; falls back to the action step starts) |
| `path_length_m` | sum of distances between consecutive flange positions |
| `accel_rms_m_s2`, `accel_peak_m_s2` | RMS / maximum over the trial of the norm of the second difference of flange position, divided by dt² |
| `jerk_rms_m_s3` | RMS of the norm of the third difference of flange position, divided by dt³ |
| `cmd_accel_rms_m_s2` | the same second-difference RMS on the commanded flange target position (`effective_software_flange_target_world_xyzw`) |
| `action_second_diff_rms` | RMS of the norm of the second difference of the 6-D normalized action, per tick² (unitless) |
| `peak_force_n`, `rms_force_n` | maximum / RMS of the norm of the first three components of `ext_wrench_tcp` |
| `peak_torque_nm` | maximum norm of components 4–6 of `ext_wrench_tcp` |
| `<cam>_age_mean_ms`, `<cam>_age_max_ms` | camera frame age at the control tick |
| `camera_skew_mean_ms`, `camera_skew_max_ms` | absolute stamp difference between the two cameras (empty with one camera) |
| `held_tick_count`, `held_guard_bitmask` | ticks on which the collector held instead of acting, and which guards caused it |
| `<cam>_repeated_frame_count` | ticks that reused the previous frame of that camera |
| `inference_mean_ms`, `inference_p95_ms` (also `composition_*`, `publish_*`) | per-step stage times |
| `control_period_mean_ms`, `control_period_jitter_ms` | mean and standard deviation of the interval between control ticks |
| `latency_injection_*_ms` | configured injected delay per stream; 0 when the attribute is absent (injection off) |
| `latency_discarded_action_count`, `latency_delayed_tick_count` | as recorded; 0 when absent |

`dt` is the trial's own mean control period (1/15 s if it has no timestamps).
Smoothness needs at least 4 position samples; shorter trials get empty cells.

## Per-condition columns

`n_trials`, `n_counted`, `n_success`, `success_rate`,
`success_rate_wilson95_low/high` (Wilson score interval, z = 1.96),
`cycle_time_success_mean_s` / `_median_s` (successes only),
`cycle_time_all_mean_s` / `_median_s` (all counted trials), and `mean_<column>`
for every numeric per-trial column above (mean over counted trials, ignoring
empty cells). The text report shows a subset; `--csv` has all of them.

## Retrospective

Over all counted trials, for every timing feature: n, mean among successes,
mean among failures, the point-biserial correlation with success (Pearson r
with the 0/1 outcome), and a two-sided permutation p-value (outcomes shuffled
2000 times, seed 0, p = (hits + 1) / 2001). Then the success rate by quartile
of the three features with the largest |r|. A feature that is constant shows
`-`. A caution is printed when n < 30 or every trial has the same outcome.

## Caveats

- **Jerk at 15 Hz is coarse.** Third differences of 15 Hz positions amplify
  measurement noise by 1/dt³ (about 3400×) and miss anything faster than a few
  Hz. Use it to compare conditions recorded the same way, not as a physical
  jerk. The acceleration numbers have the same limitation to a lesser degree.
- **Trial length confounds maxima and counts.** `*_max_ms`, `*_p95_ms`,
  `held_tick_count` and repeated-frame counts grow with the number of ticks,
  and failed trials (timeouts) are usually longer. A correlation of such a
  feature with failure can be only that. Prefer the `*_mean_*` features, or
  compare within successes.
- p-values are per feature, not corrected for the number of features, and the
  retrospective is observational: an association is not a cause.
- With injected latency, `<cam>_age_ms` is whatever the collector recorded for
  the frame given to the policy; check against the Pilot trace
  (`latency_report`) for the delay actually applied.
- Force peaks include the insertion contact itself, so compare conditions on
  the same task and start-offset distribution.
- Cycle time of a failure is mostly the trial timeout; use the success-only
  columns to compare speed.
- Folder grouping uses the folder that directly holds each file. Training runs
  store sessions under `<run>/<timestamp>/sessions`, so each launch is one
  condition.
