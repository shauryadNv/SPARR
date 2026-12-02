# SPARR experiments: how to run them

All commands run from `~/SPARR` (branch `shauryad/dev`). Everything here is
documented in more detail in the README under "Optional features".

## Do I need new Phase 1 demos?

Probably not. `data/phase1/combined.h5` has **44 accepted, stochastic demos**
at 15 Hz with ±10 mm start and ±1 mm socket noise, the same randomization as
the current `phase1_live.yaml`, and it is what the current `demos.pkl` was
built from. Augmentation and base fine-tuning read everything they need from
those recordings when the demos are re-exported, so they need no new
collection. The base-mean bug fixed on this branch only affected Phase 2's
online data, not Phase 1 recordings.

Collect again only if:

* **experiment 1 (replay) shows the demos no longer reproduce**, e.g. most
  trials succeed in under half their replays. That means the rig, grasp or
  socket has changed since they were recorded;
* the socket has **physically moved**. `combined.h5` was recorded with the
  socket at y = 0.122; the config now says 0.121. If that was a correction of
  the estimate, the data is fine. If the socket was re-mounted, recollect;
* you change the randomization ranges, control rate or base checkpoint you
  want Phase 2 to train under.

### Collecting new demos

Aim for at least 30 accepted demos (~45–50 trials at ~70% base success), with
the same `phase1_live.yaml` Phase 2 will use and `policy.stochastic: true`.
Do the one-time setup below first (config, `physx/`, stopping the old
container).

```bash
./docker/phase1/session.sh start
./docker/phase1/session.sh robot                   # T1
./docker/phase1/session.sh camera wrist_1          # T2
./docker/phase1/session.sh camera wrist_2          # T3
```

1. **Check the socket pose** (~5 min). Use a copy of the config with
   `policy.stochastic: false` and both randomization `xy_half_range_m:
   [0.0, 0.0]`. Expect 9–10 of 10; otherwise fix
   `socket.opening_pose_world_xyzw` first (README, "Verify the Socket Pose").

   ```bash
   SPARR_CONFIG=$PWD/experiments/phase1_check.yaml SPARR_ALLOW_LIVE=<serial> ./docker/phase1/session.sh collect live   # T4
   ./docker/phase1/session.sh teach          # T5, plug jogged a few cm above the socket
   ./docker/phase1/session.sh run 10 --yes   # T5; then Ctrl-C in T4
   ```

2. **Collect** with the normal config:

   ```bash
   SPARR_ALLOW_LIVE=<serial> ./docker/phase1/session.sh collect live   # T4
   ./docker/phase1/session.sh teach                                    # T5
   ./docker/phase1/session.sh run 50 --yes                     # T5 (or `run` to confirm each)
   ```

   `x` stops a bad rollout as a failure. If the collector dies, restart with
   `collect live <next index>` and merge the files with
   `tools/sparr_combine_sessions.py`.

3. **Close and check**: `session.sh abort`, `session.sh check`,
   `session.sh stop`.

4. **Export**: start Phase 2, then
   `./docker/phase2/session.sh demos data/phase1/sparr_phase1_<timestamp>.h5 -o data/demos.pkl`,
   and paste the printed `promotion_seed_lengths` into `phase2_live.yaml`.

## One-time setup

The containers only see the checkout they are started from, so bring your
real config, checkpoint and recordings into `~/SPARR`. Hard links (`cp -al`)
take no extra disk space; both checkouts are on the same disk.

```bash
cd ~/SPARR
cp ~/workspaces/sparr/phase1_live.yaml .          # socket pose, ±10 mm / ±1 mm randomization, physx/ checkpoint
cp -r ~/workspaces/sparr/physx .                  # base policy (128 MB)
mkdir -p data && cp -al ~/workspaces/sparr/data/phase1 ~/workspaces/sparr/data/eval ~/workspaces/sparr/data/runs data/

~/workspaces/sparr/docker/phase2/session.sh stop  # same container name; that one is the old checkout
./docker/phase2/session.sh start
./docker/phase2/session.sh demos data/phase1/combined.h5 -o data/demos.pkl
mkdir -p experiments
```

Paste the `promotion_seed_lengths: [...]` line the demo export prints into
`~/SPARR/phase2_live.yaml`. Demos must be exported from this checkout;
augmentation needs fields older exports lack.

**One config per experiment.** Copy `phase2_live.yaml` to
`experiments/<name>.yaml`, change only what that experiment changes, and
export these in **every** Phase 2 terminal:

```bash
cd ~/SPARR
export SPARR_PHASE2_CONFIG=$PWD/experiments/<name>.yaml
export SPARR_PHASE2_RUNS=$PWD/data/runs/<name>
```

## Standard Phase 2 run

Every training experiment uses this, with its own config and run name
(~150 trials, ~45 min):

```bash
./docker/phase2/session.sh learner --checkpoint-period 2500          # T1 (+ any learner flags)
./docker/phase2/session.sh robot                                     # T2
./docker/phase2/session.sh camera wrist_1                            # T3
./docker/phase2/session.sh camera wrist_2                            # T4
SPARR_ALLOW_LIVE=<serial> ./docker/phase2/session.sh collect live    # T5
./docker/phase2/session.sh teach                                     # T6
./docker/phase2/session.sh run 150 --yes                             # T6
```

Watch training with TensorBoard on `$SPARR_PHASE2_RUNS/tb`
(`episode/success_rate_last_20`).

## Standard evaluation

The same for every run, so results compare fairly. No learner:

```bash
./docker/phase2/session.sh export $SPARR_PHASE2_RUNS 20000,25000,30000
SPARR_ALLOW_LIVE=<serial> ./docker/phase2/session.sh eval $SPARR_PHASE2_RUNS/actor_params_step25000.pkl   # T5
./docker/phase2/session.sh teach
./docker/phase2/session.sh run 45 --yes
```

* With the same `numpy_seed`, trial *k* gets the same offsets in every
  evaluation, so every experiment is scored on identical trials.
* Pick checkpoint steps from where the last-20 curve peaks **after 20k**, and
  evaluate the same number of checkpoints for every run.
* Results land in `data/eval/<run>/<params>/`. Read them with
  `./docker/phase2/session.sh check <file.h5>` or
  `tools/sparr_failure_analysis.py`.

## The experiments

Suggested order: **1 → 2 → 3/4 → 6 → 5 → 7**, then 8–10. Try each change alone before
combining any of them.

### 1. How good is the collected data? (replay, no learning, ~30 min)

Replays each successful demo *n* times, open loop, from its own recorded start
pose. No policy is loaded or run; everything is recorded as usual.

```bash
./docker/phase2/session.sh stop
./docker/phase1/session.sh start
./docker/phase1/session.sh robot                                     # T1
./docker/phase1/session.sh camera wrist_1                            # T2 (and wrist_2)
SPARR_ALLOW_LIVE=<serial> ./docker/phase1/session.sh replay data/phase1/combined.h5 --repeats 3   # T3
./docker/phase1/session.sh run --yes                                 # T4
```

* The session closes by itself and prints each trial's success rate, also
  saved as `data/replay/*.replay.json`.
* Trials that rarely reproduce probably succeeded by luck.
* How far each replay drifted from its source, step by step (position and
  orientation deviation, steps, final socket distance, peak contact force):

  ```bash
  ./docker/phase1/session.sh shell -c \
    'python3 "$SPARR_REPO"/tools/sparr_replay_divergence.py data/replay --json data/replay/divergence.json'
  ```
* It warns that the configured socket is ~1 mm from where `combined.h5` was
  recorded (see above). Absolute replays aim at the recorded targets, so this
  is exactly the check of whether the socket has really moved.
* Replaying `data/runs/my_first_run/sessions` or `data/eval/...` the same way
  shows how repeatable the residual's successes were.
* Settings (repeats, absolute vs relative, order, reset) are in `replay_live.yaml`.
  `--reset reverse` brings the arm back by retracing each replay's own path
  instead of the Phase 1 retraction (see README, "Replaying successful trials").
  Keep `absolute`: `relative` only reproduces the recording if the action
  scales are the same as when it was recorded.
* Afterwards: `./docker/phase1/session.sh stop` and
  `./docker/phase2/session.sh start`.

### 2. New baseline

`experiments/baseline.yaml` = an unedited copy of `phase2_live.yaml`.
Do this first: the base-mean fix changes the online data the learner sees, so
`my_first_run` is not a fair comparison any more.

### 3. Offset augmentation

`experiments/aug_offset.yaml`: set `residual.augmentation.offset.enabled: true`.

* `buffer/augmented_size` in TensorBoard should grow.
* Augmented episodes are saved in `<run>/augmented/`.

### 4. Socket-noise augmentation

`experiments/aug_socket.yaml`: set `residual.augmentation.socket_noise.enabled: true`;
optionally widen `xy_half_range_m` (e.g. `[0.004, 0.004]`).

* Watch the learner output for "not augmented" lines: they mean the base
  checkpoint did not reproduce an episode's recorded means.
* Its claim is robustness to harder settings, so also evaluate harder than
  training, for this run **and** the baseline:

  ```bash
  cp phase1_live.yaml experiments/phase1_hard.yaml
  # in experiments/phase1_hard.yaml: socket_policy_observation.xy_half_range_m: [0.003, 0.003]
  SPARR_CONFIG=$PWD/experiments/phase1_hard.yaml SPARR_ALLOW_LIVE=<serial> \
    ./docker/phase2/session.sh eval <params.pkl> --out data/eval/hard/<name>
  ```

### 5. Difficulty curriculum

`experiments/curriculum.yaml`: set `residual.curriculum.enabled: true`, with
`params` going from easy to your target over 3–5 levels, e.g.
`start_xy_half_range_m: [0.004, 0.01]` and
`socket_obs_xy_half_range_m: [0.0005, 0.001]`.

* The collector logs `curriculum: ...` at each level-up; every trial records
  `curriculum_level`.
* Evaluate at the final difficulty (the normal `phase1_live.yaml`) against the
  baseline.

### 6. Success/failure split and recency sampling

The baseline config; only the learner flags (T1) change:

```bash
./docker/phase2/session.sh learner --checkpoint-period 2500 --online-success-fraction 0.5
./docker/phase2/session.sh learner --checkpoint-period 2500 --online-recency-mode decay --online-recency-half-life 20
```

Cheap screening first: both work with `--replay-online` on an existing
session (README, "Offline training from a recorded session"), so you can rank
settings without robot time and only robot-test the best one.

### 7. Fine-tune the base policy instead of a residual

`experiments/base.yaml`: set `base_finetune.enabled: true`. It needs its own
demos:

```bash
SPARR_PHASE2_CONFIG=$PWD/experiments/base.yaml \
  ./docker/phase2/session.sh demos data/phase1/combined.h5 -o data/demos_base.pkl
export SPARR_DEMOS=$PWD/data/demos_base.pkl     # in every terminal, with the two usual exports
```

Then the standard run and evaluation; `eval` picks up base mode from the run's
saved config. The actor stays exactly the base policy for the first 5,000
learner steps (`critic_warmup_steps`), so early trials behave like Phase 1.

### 8. Vision augmentation

* **Online** (no robot change): `experiments/vision.yaml` with
  `vision_augmentation.enabled: true` (the defaults add brightness, contrast,
  saturation and hue changes on top of the 4 px shift). Compare against the
  baseline, ideally also evaluating under different room lighting.
* **Offline**: make augmented demo copies before Phase 2 and add them to the
  demonstrations:

  ```bash
  ./docker/phase2/session.sh augment data/demos.pkl --kinds vision --count 60 -o data/demos_vision.pkl
  # in the learner terminal: --demos data/demos.pkl data/demos_vision.pkl
  ```

### 9. Reward shaping

`experiments/shaped.yaml` with one weight at a time under `reward_shaping`.
Measured on the randomized session 211934 (60 episodes), per successful
episode:

| term | median per step | sum per successful episode | weight for ~0.1/episode |
|---|---|---|---|
| `force` (20 N free, 50 N scale) | 0.003 (p95 0.19) | 1.9 | 0.05 |
| `torque` (2 Nm free) | 0 | 0 | never above the threshold here |
| `action_magnitude` | 0.74 | 28 | 0.0036 |
| `action_rate` | 2.2 | 49 | 0.002 |
| `eef_velocity` | 2.4 mm² | 111 | 0.0009 |
| `eef_acceleration` | 9.2 mm² | 210 | 0.0005 |

An `action_rate` of 2.2 per step means the actions flip by nearly ±1 every
step: the rim chatter the replay analysis found. Start with `action_rate`
(targets the chatter) or `force` (targets jamming). Failed episodes run to the
timeout and collect 3–6× more penalty. TensorBoard shows each term under
`reward/`. Re-export the demos from this version first (`session.sh demos`);
older exports lack the wrench and previous-step fields.

### 10. Automated interventions

`experiments/interventions.yaml` with `interventions.enabled: true`. The README
describes the detectors and methods.

1. **Build the library** from the training runs (rebuild after new runs):
   `./docker/phase2/session.sh interventions build`. With no sources it reads
   `$SPARR_PHASE1_DATA` and the run's sessions; name directories to add more,
   e.g. `data/eval/*/actor_params_*`. Check the result with
   `interventions show`: the runs, their hole calibration, what the `stall`
   detector would have caught, and the predictor's out-of-fold
   precision/recall. Set `library_path: data/interventions/library.npz`.
2. **Dry-run on recorded failures** (no robot):
   `./docker/phase2/session.sh interventions dry-run <rec.h5> <trial> --method waypoints`
   prints what fires, when, and the commanded path relative to the hole.
3. **Start conservative:** `detector: [stall]`, `method: retract_resume`,
   `good_state: library`. Watch it in `collect shadow` first (detector and
   recording only, no motion), then `collect live`, staying near the stop.
4. **Compare methods one at a time:** `replay`, `waypoints`, `agent`.
   `replay`, `waypoints` and `agent` finish the insertion themselves, so their
   successes are *assisted*. Compare policies on
   `episode/succeeded_unassisted` (retry and the curriculum count only those),
   and the recoveries on `episode/intervention_assisted`.
5. **Earlier detection:** add `predictor` (`detector: [stall, predictor]`) once
   `show` reports a predictor. It fires a few ticks into a contact instead of
   ~30, and interrupts a few more would-be successes.
6. **Data:** compare `demo_buffer: success` (HIL-SERL) with `never`, and
   `send_to_learner: true` with `false`.
7. **Agent with Claude** (opt-in; sends numbers, no images, to the Anthropic
   API): `agent.backend: claude` after `pip install anthropic` in the container
   and `ANTHROPIC_API_KEY`. A planner that fails or times out falls back to the
   heuristic; `intervention_log` records which planner made each plan.

Trigger one by hand during a rollout:
`./docker/phase2/session.sh shell -c 'ros2 service call /sparr_phase1/request_intervention std_srvs/srv/Trigger'`.
Each trial records `interventions`, `intervention_log` (reason, method, plan,
outcome, failed attempts), `intervention_assisted` and `intervention_method`.

## Caveats

* One run per condition on a real robot is noisy. Treat differences under
  ~10 percentage points on 45 evaluation trials as inconclusive, and repeat a
  run before concluding.
* None of the new features has run on hardware yet. Watch the first trials of
  each new mode; for a no-motion first look use `collect shadow` or
  `eval --shadow`.
* `~/workspaces/sparr` does not have these features. Starting a container from
  it again needs `~/SPARR`'s containers stopped first (same names).

 /home/nvidia/SPARR/data/replay/sparr_phase1_20261020T202229_169389Z.replay.json