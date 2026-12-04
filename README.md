<!--
Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

Licensed under the NVIDIA License.
See the LICENSE file in the repository root for the full license text.
-->

# SPARR: Simulation-based Policies with Asymmetric Real-world Residuals for Assembly

Yijie Guo, Iretiayo Akinola, Lars Johannsmeier, Hugo Hadfield, Abhishek Gupta, Yashraj Narang

[[Paper]](https://arxiv.org/abs/2602.23253) [[Website]](https://research.nvidia.com/labs/srl/projects/sparr/)

SPARR combines a **base policy trained in simulation** (low-dimensional state,
dense rewards) with a **residual policy learned in the real world** from wrist
camera images and proprioception, using only a sparse success reward. The
residual's action is added to the base policy's action, so real-world learning
only has to correct the sim-to-real gap rather than learn the task from
scratch.

This repository is a real-robot implementation of SPARR for **DisplayPort plug
insertion on a Flexiv Rizon 4s** with wrist-mounted Intel RealSense cameras (the
reference rig uses two D405s; one or two cameras are supported).

## Contents

- [Overview](#overview)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Verify the Socket Pose](#verify-the-socket-pose)
- [Phase 1: Collect Demonstrations](#phase-1-collect-demonstrations)
- [Running Trials](#running-trials)
- [Phase 2: Train the Residual](#phase-2-train-the-residual)
- [Inference: Run a Trained Residual](#inference-run-a-trained-residual)
- [Offline Training from a Recorded Session](#offline-training-from-a-recorded-session)
- [Optional Features](#optional-features)
- [Latency Experiments](#latency-experiments)
- [Monitoring and Analysis](#monitoring-and-analysis)
- [Configuration Reference](#configuration-reference)
- [Code Structure](#code-structure)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Overview

```
 Phase 1                      Phase 2                          Inference
 collect demos       ──►      train the residual      ──►      evaluate a trained
 (base policy only)           on the robot (RLPD)              residual
 data/phase1/*.h5             data/runs/<run>/                 data/eval/<run>/
```

**Phase 1** runs the frozen base policy (an RSL-RL checkpoint trained in Isaac
Lab) on the robot with stochastic actions and records every trial — both
cameras, robot state, wrench and the commanded action — to HDF5. Successful
trials become the demonstrations Phase 2 starts from.

**Phase 2** trains the residual with RLPD (SAC with every batch drawn half
from demonstrations, half from online data). It is split into an **actor**,
which runs on the robot at 15 Hz and adds the residual to the base policy's
mean action, and a **learner**, which trains on a GPU and never touches the
robot. They talk over ZeroMQ: finished episodes go to the learner, updated
weights come back between episodes. Two additions on top of plain RLPD:

- **Promotion** — a successful online episode that is no longer than the
  median demonstration is copied into the demonstration buffer.
- **Retry** — once the policy is reliable, a failed attempt is replayed under
  identical conditions (same socket offset and start pose) until it succeeds,
  and that success is promoted.

| | Base policy | Residual policy |
|---|---|---|
| Trained | in simulation (Isaac Lab, PPO) | on the real robot (RLPD) |
| Observes | end-effector and socket keypoint poses (18-D) | 1–2 wrist RGB images (256×256) + flange pose, wrench, base action (19-D) |
| Reward | dense | sparse: 1 on success |
| Output | 6-D end-effector delta | 6-D correction, scaled by `action_scale` and added to the base mean |

Everything runs in two Docker images, one long-lived container per phase.
**Run only one phase at a time** — both claim the robot and the cameras.

## System Requirements

| | Requirement |
|---|---|
| Architecture | **x86_64 only.** SPARR runs on an x86 workstation (the robot and cameras are driven from it). The images are not built or tested for `aarch64`, so it does **not** run on Jetson (including Jetson AGX Thor), even though the Isaac for Manipulation reference deployment targets Thor. |
| Host OS | Linux, with Docker and the NVIDIA Container Toolkit. The Isaac for Manipulation x86 setup targets Ubuntu 24.04; the SPARR containers themselves are Ubuntu 26.04 (ROS 2 Lyrical) and bring their own userland. |
| GPU | An NVIDIA GPU with a driver new enough for CUDA 13 (the Phase 2 image installs JAX with the `cuda13` extra; `session.sh verify` checks GPU/JAX). Phase 1 inference and the Phase 2 learner both use it. |
| Robot | Flexiv Rizon 4s on the same network, firmware compatible with the pinned RDK v1.9.4 (see the note under [Installation](#installation)). |
| Cameras | One or two Intel RealSense cameras with a colour stream, each on its own USB 3 port. The D405 is the reference model, not a requirement: the driver opens any RealSense by serial through `pyrealsense2`. Other camera brands have no driver here. More than two cameras are not supported (the config and recording format name exactly `wrist_1` and optional `wrist_2`). |
| Display | A desktop session (`DISPLAY`) if you want the camera viewers. |

Workstation sizing (GPU memory, CPU RAM) follows the Isaac for Manipulation
release's "System Requirements" page (`manipulator_docs/getting_started/requirements.rst`
in the Isaac ROS docs); note that page's
Thor entry is for the Isaac ROS physical-robot workflow, not SPARR.

### Scene and Background

The residual policy learns from the wrist-camera images, so it is sensitive to
what those cameras see. For best results, make sure the **background visible in
both wrist-camera views is static and constant**: nothing moving behind the
workspace (people, other equipment, screens), no changes in lighting, and the
same layout and objects across every session — Phase 1 collection, Phase 2
training and inference. Changes between sessions look like a distribution shift
to the policy and degrade the success rate.

**Set up the cameras with the livestream before starting SPARR**, and check it
again before every session (see [Live camera view](#monitoring-and-analysis)):

```bash
./docker/phase1/session.sh watch    # camera topics; safe during a session
./docker/phase1/session.sh view     # straight from the devices; stop the camera drivers first
```

1. **Camera angles.** Adjust each wrist camera's mount until the plug and the
   socket are both clearly in view from the start pose all the way to full
   insertion. For best results, make sure the **tip of the plug and the top of
   the socket (its rim)** are clearly visible, so that any contact between them
   during insertion can be seen in the images — that contact is what the
   residual learns to correct.
2. **Crop.** The livestream shows the full frame, but the policy only sees the
   region set by `cameras.wrist_*.crop_xywh` (`[x, y, width, height]` in pixels,
   resized to 256×256). Set it so the plug and socket sit near the centre of
   that region throughout the motion.
3. **Background.** Clear and fix what is visible behind the workspace, as
   described above.

Once training has started, keep the camera mounts, crop and scene unchanged: the
policy is trained on these exact views.

### Grasp and Fingertips

SPARR needs a **stable, constant grasp** of the plug: the base policy and the
socket pose both assume the plug sits in the same place in the gripper on every
trial, and the residual cannot correct for a plug that slips or rotates between
or during trials. We provide **custom fingertips** that hold the plug in a
repeatable position: [`hardware/custom_fingers.step`](hardware/custom_fingers.step)
(STEP, millimetres; both fingertips) — use it to **3D print** the fingertips and
mount them on your gripper. They place the plug slightly differently from the grasp the
measured socket pose assumes, so after fitting them the ground-truth socket pose
needs a small correction — see [Verify the Socket Pose](#verify-the-socket-pose).
Re-check the pose whenever the fingertips or the plug are changed or re-seated.

## Installation

**Requirements:** an **x86_64** Linux machine with Docker and the NVIDIA
Container Toolkit, an NVIDIA GPU, a Flexiv Rizon 4s on the network, and one or
two RealSense cameras on USB 3. See [System Requirements](#system-requirements)
for details.

**1. Create a workspace and clone the repository.** The location is up to you;
every command in this README runs from the repository root, and the scripts
find the repository relative to themselves, so nothing depends on the path.

```bash
mkdir -p ~/workspaces && cd ~/workspaces
git clone https://github.com/NVlabs/SPARR.git sparr
cd sparr
git checkout release-r1-validation
```

**2. Build the images.** Phase 2 is built on top of Phase 1.

```bash
cd ~/workspaces/sparr                  # the clone from step 1, if you are in a new shell
./docker/phase1/build-phase1.sh        # sparr-phase1:latest — ROS 2 Lyrical, Flexiv driver, Torch
./docker/phase2/build-phase2.sh        # sparr-phase2:latest — adds JAX / serl_launcher
```

Rebuild Phase 2 whenever you rebuild Phase 1, and restart running containers
(`session.sh stop` / `start`) to pick up a new image. Python edits never need a
rebuild — the repository is mounted into the containers. The same goes for
the base policy and `phase1_live.yaml`: they are read from the repository at run
time, not baked into the image, so changing them never needs a rebuild.

> **NOTE:** The Flexiv RDK must match the robot's firmware (Flexiv's own
> compatibility rule). The image is built from NVIDIA's
> [flexiv_ros2](https://github.com/NVIDIA-ISAAC-ROS/flexiv_ros2) fork, pinned to a
> commit and patched for ROS 2 Lyrical (`FLEXIV_ROS2_COMMIT` in
> `docker/phase1/source-lock-phase1.env`), with the RDK pinned separately to
> **v1.9.4** (`FLEXIV_RDK_COMMIT`). **Only RDK v1.9.4 has been built and tested
> here.** If your firmware needs a different RDK, you can try pointing
> `FLEXIV_RDK_COMMIT` at that
> [flexiv_rdk](https://github.com/flexivrobotics/flexiv_rdk) tag's commit
> (`git ls-remote https://github.com/flexivrobotics/flexiv_rdk.git 'refs/tags/v1.*'`)
> and rebuilding both images, but it is not guaranteed to work: the fork and the
> Lyrical patches target a specific RDK API, so the build may fail or need
> changes to the fork pin or patches, and the result is untested.

**3. Add the base policy.** It is not in git. The base policy is an RSL-RL
policy trained in simulation with Isaac Lab, published on NGC in the
[Isaac ROS Manipulation assets](https://catalog.ngc.nvidia.com/orgs/nvidia/isaac/resources/isaac_ros_manipulation_assets/-/file-browser)
(version **5.0.6**, the default latest version). Inside the asset it is under:

```
isaac_ros_manipulation/displayport_insertion/flexiv_policy_torch/model_950.pt
```

How it was trained is described in the
[Isaac ROS](https://nvidia-isaac-ros.github.io/) manipulation documentation.

Download it, together with the `agent.yaml` and `env.yaml` of the same training
run, and place them so these paths exist (or point `policy:` in
`phase1_live.yaml` at wherever you put them, relative to the repository root or
absolute — no image rebuild needed):

```
taskspace_physx/uncalib_none_g4_m950/model_950.pt
taskspace_physx/uncalib_none_g4_m950/params/agent.yaml     # or next to model_950.pt
taskspace_physx/uncalib_none_g4_m950/params/env.yaml
```

The checkpoint's SHA-256 is recorded in every recording's metadata, so each
dataset stays traceable to the policy that produced it. The tool offset and
socket keypoint offset are read from the run's `env.yaml`.

Optionally check the Phase 1 image now. It needs the policy from this step
(the build itself does not), and skips the policy test if it is missing:

```bash
./docker/phase1/test-image-phase1.sh
```

**4. Set up `phase1_live.yaml` for your rig.** Everything else can stay as
shipped.

| Setting | What to set |
|---|---|
| `robot.serial` | your Rizon's serial, e.g. `Rizon4s-012345`. The state topic (`/Rizon4s_012345/flexiv_robot_states`) is derived from it, and the session scripts use it for the Flexiv driver and for `SPARR_ALLOW_LIVE`, which must equal it |
| `socket.opening_pose_world_xyzw` | the pose of the socket opening (where the plug enters) in the world frame, as you measured it. Re-measure whenever the socket moves — success is measured against it |
| `cameras.wrist_*.serial` | each RealSense's serial (`calibration_id` is derived from it) |
| `cameras.wrist_*.crop_xywh` | crop that centres plug and socket in the image |
| `recording.output_directory` | where Phase 1 sessions are written; one folder per experiment |

**Other values you may want to change for your setup.** The shipped
`phase1_live.yaml` matches the reference rig; check each of these against yours.

- **Camera topics, frame IDs and crop.** `cameras.wrist_*.image_topic`,
  `camera_info_topic`, `frame_id` and `crop_xywh` are specific to the reference
  rig (topic namespaces, mounting, field of view). Adjust them, and the crop,
  until the plug and socket are centred as in the reference images. `calibration_id`
  is derived as `realsense-camera-info-<serial>-<W>x<H>-<encoding>-v1`; set it
  explicitly only if you keep your own calibration versions.
- **Socket pose.** `socket.opening_pose_world_xyzw` is the ground-truth pose of
  the socket *opening*, where the plug enters, in the world frame (shipped file:
  z 0.071; the Isaac for Manipulation `manual_socket_pose` uses z ≈ 0.07). The
  policy observes it and success is checked against it. Start from the pose you
  measured, then tune it as described in
  [Verify the Socket Pose](#verify-the-socket-pose) — the fingertips shift where
  the plug sits, so the measured pose usually needs a small correction.
  Re-measure and re-verify whenever the socket moves.
- **Success tolerances.** `success.axis_tolerances_m` (default `[0.008, 0.008,
  0.041]`) assumes the tool keypoint sits about 4 cm behind the plug tip, so a
  seated plug reads |dz| ≈ 40 mm. Tune it for your plug, tool offset and how
  tight you want "inserted" to be.
- **Control rate and action scale.** `policy.control_rate_hz` must match the
  checkpoint's training rate unless you give `control_rate_mismatch_reason`.
  `policy.action_scale_multiplier` accepts any positive value.
- **ROS domain ID.** The session scripts set `ROS_DOMAIN_ID=221` in every
  container. If another machine on your network uses the same ID, or you run
  several SPARR setups side by side, pick a different one with
  `SPARR_ROS_DOMAIN_ID=<0-232>` (exported in each terminal you start
  `session.sh` from; restart the container with `session.sh stop` / `start`).
  All SPARR terminals on one robot must use the same ID.

## Verify the Socket Pose

Do this **before starting SPARR**, and again whenever the socket, plug or
fingertips change. SPARR learns a correction on top of the base policy; if the
ground-truth socket pose is off, the base policy misses consistently and that
error ends up baked into every demonstration.

Set up the cameras first (see [Scene and Background](#scene-and-background)).
The check is the base policy alone, with no randomness, inserting repeatedly
into the socket pose you configured:

1. In `phase1_live.yaml`, set `policy.stochastic: false` (the base policy uses
   its mean action) and set both randomization ranges to zero:

   ```yaml
   randomization:
     start:
       xy_half_range_m: [0.0, 0.0]
     socket_policy_observation:
       xy_half_range_m: [0.0, 0.0]
   ```

   Point `recording.output_directory` at a separate folder (e.g.
   `data/socket_check`) so these trials stay out of your demonstrations.

2. Start Phase 1 as usual (see [Phase 1](#phase-1-collect-demonstrations)) and
   run a batch of identical trials:

   ```bash
   ./docker/phase1/session.sh teach
   ./docker/phase1/session.sh run 20 --yes
   ```

3. **Aim for 90–100% success.** If it is lower, adjust
   `socket.opening_pose_world_xyzw` (usually x/y in 0.5–1 mm steps), restart
   `collect`, and repeat until it is. For trials that did insert, the per-trial
   CSV from `tools/sparr_failure_analysis.py` lists `final_dx_mm`/`final_dy_mm`:
   where the plug actually seated relative to the configured socket. If those are
   consistent across trials, add their average to the x/y of
   `opening_pose_world_xyzw` (converted to metres).

4. When the base policy reliably inserts, set `policy.stochastic: true` again,
   set the randomization you want for training (see below), and start SPARR.

## Phase 1: Collect Demonstrations

**Set the task variation first.** Two settings in `phase1_live.yaml` decide how
much each trial varies; set them for your application before collecting:

```yaml
randomization:
  start:
    xy_half_range_m: [0.01, 0.01]               # robot start pose: +/- 10 mm in x and y
  socket_policy_observation:
    xy_half_range_m: [0.0015, 0.0015]           # socket pose given to the policy: +/- 1.5 mm noise in x and y
```

We suggest **±1.5 mm socket observation noise** and **±10 mm start-pose
offset** in x and y, which is what our experiments used. Keep these values the
**same in Phase 1 and Phase 2** (and in evaluation): the residual learns to
correct the base policy under exactly these conditions, and demonstrations
collected under different ones teach it a different task.

**Aim for at least 30 successful trials** with the base policy. Successful
trials become the Phase 2 demonstrations; fewer gives the residual too little to
start from.

Start the container and the robot-side processes, one terminal each:

```bash
./docker/phase1/session.sh start              # once

./docker/phase1/session.sh robot              # terminal 1: Flexiv driver
./docker/phase1/session.sh camera wrist_1     # terminal 2
./docker/phase1/session.sh camera wrist_2     # terminal 3
SPARR_ALLOW_LIVE=<robot.serial> ./docker/phase1/session.sh collect live   # terminal 4
```

Jog the plug a few cm above the socket, then in a fifth terminal:

```bash
./docker/phase1/session.sh teach      # save this pose as the reset pose (once per session)
./docker/phase1/session.sh run        # run trials back to back
```

`run` drives the trials and asks you to confirm each one; `run 30 --yes` runs
30 trials unattended. See [Running Trials](#running-trials) for both modes.
Keep running until you have **at least 30 successes** (the running tally shows
the count); `check` reports the total for a recording.

- `collect shadow` instead of `collect live` computes and records but never
  moves the robot — use it to check a new setup.
- `collect live 31` continues an earlier session at trial index 31 instead of
  repeating its randomization; it writes a new file. See
  [Stopping, Aborting and Resuming](#stopping-aborting-and-resuming).
- `./docker/phase1/session.sh abort` ends the session and closes the recording.
- `./docker/phase1/session.sh check` validates and summarises the newest recording.
- `./docker/phase1/session.sh stop` when done.

> **NOTE:** Demonstrations must be collected with `policy.stochastic: true`
> (the shipped value). Phase 2 only learns from accepted, stochastic, live
> trials. To measure the base policy on its own, set `policy.stochastic: false`
> and collect as above — the base then outputs its mean action.

## Running Trials

`session.sh run` is the same in Phase 1, Phase 2 training and evaluation. It
starts each trial, waits for it to finish, records its outcome, and prints a
running tally:

```
--- trial 21 of 30 ---   successes 13/20 (65.0%)   |   last 20: 13/20 (65.0%)   |   completed 20/30
```

The first rate is cumulative for this `run`; `last 20` is over the 20 most
recent completed trials (`--window N` to change it, `0` to hide it).

**Interactive** (default) — you confirm every step:

```bash
./docker/phase1/session.sh run          # until recording.target_successes is reached
./docker/phase1/session.sh run 30       # until 30 trials are completed
```

1. **Enter** resets: retract, move to the randomized start pose, settle.
2. **Enter** runs the policy (or `s` to skip this trial).
3. Label the outcome: **Enter** accepts the suggestion, or `s` success /
   `f` failure / `d` discard.

**Automated** — `--yes` skips every prompt and accepts the automatic verdict:

```bash
./docker/phase1/session.sh run 30 --yes
```

| Option | Default | Meaning |
|---|---|---|
| `N` (number) | until `recording.target_successes` | number of **completed** trials to run |
| `--yes` | off | no prompts; label each trial with the automatic success check |
| `--max-consecutive-rejects K` | 10 | with `--yes`, stop after K rejected attempts in a row (`0` = never) |
| `--window N` | 20 | also show the success rate over the last N completed trials (`0` hides it) |
| `--trial-timeout-s S` | 180 | give up if one attempt has not finished after S seconds |

What counts:
- A trial is **completed** when it is labelled success or failure. `run N`
  stops after N completed trials, or earlier if `recording.target_successes`
  is reached.
- A **success** is the geometric check in `success:` of `phase1_live.yaml`
  firing; with `--yes` everything else is recorded as a failure.
- **Not counted:** discarded trials, and trials whose reset fails before the
  policy starts (e.g. the start pose is not reached within
  `trial_control.reposition_timeout_s`). The latter stay in the recording as
  discarded attempts and the **same trial** — same start pose and socket
  offset — runs again.
- A trial stopped by the lateral-drift guard (`max_lateral_offset_m`) or by
  pressing **`x`** during the rollout is always a failure.

### Stopping, Aborting and Resuming

**Stopping `run`.** Press **`x`** to end the current rollout as a failure. `q`
at any prompt (interactive), or **Ctrl-C** (with `--yes`), stops `run`. `run`
also stops on its own after `--max-consecutive-rejects` failed resets in a row,
or when an attempt exceeds `--trial-timeout-s` — fix the cause (robot in Manual
mode, start pose unreachable, a camera down) first. In every case the session
and its recording stay open: run `session.sh run` again to carry on in the same
file. If `run` stopped in the middle of a trial, label that trial first with
`session.sh failure` or `session.sh discard`.

**Ending the session.** When you are done — or to give up on a session that
went wrong — close the recording cleanly:

```bash
./docker/phase1/session.sh abort        # or ./docker/phase2/session.sh abort
```

This ends any trial in progress (recorded as aborted, never as a success),
closes the file and renames it from `.partial.h5` to `.h5`. Ctrl-C in the
`collect` terminal does the same. Always end the session this way before
`session.sh stop` or switching to Phase 2.

**After a crash.** If the collector or the machine died, the recording is left
as `.partial.h5`. Repair a copy (the original is not modified):

```bash
./docker/phase1/session.sh shell -c 'sparr_phase1_recover "$SPARR_REPO"/data/phase1/<file>.partial.h5'
```

**Continuing later.** A new `collect` session always writes a **new file**; it
never appends to an old one. To continue the same randomization sequence
instead of repeating it, pass the next trial index to `collect` — the previous
session's last `attempt_index` + 1, with `numpy_seed` and `randomization:`
unchanged:

```bash
SPARR_ALLOW_LIVE=<robot.serial> ./docker/phase1/session.sh collect live 31
```

The same works for Phase 2 `collect` and for `eval` (`--resume 31`).

**Combining Phase 1 files before Phase 2.** A Phase 1 data set collected over
several sessions ends up in several files. Combine them into one before moving
to Phase 2 (two at a time; chain them for more):

```bash
./docker/phase2/session.sh shell -c 'cd "$SPARR_REPO" && python3 tools/sparr_combine_sessions.py \
    data/phase1/<first>.h5 data/phase1/<continuation>.h5 data/phase1/combined.h5'
```

It checks that both sessions used the same seed, randomization, policy and
socket pose, and leaves the originals untouched. (`session.sh demos` can also
read a folder of files directly; combining gives one file to check, share and
analyse.)

## Phase 2: Train the Residual

```bash
./docker/phase1/session.sh stop       # if running
./docker/phase2/session.sh start
```

Keep `randomization:` in `phase1_live.yaml` exactly as it was for Phase 1 —
Phase 2 uses the same file.

**1. Turn Phase 1 recordings into demonstrations** (once per demo set):

```bash
./docker/phase2/session.sh demos data/phase1 -o data/demos.pkl
```

Sources can be any mix of `.h5` files and folders. The command prints a
`promotion_seed_lengths: [...]` line — paste it into `phase2_live.yaml`.

**2. Name the run.** Run these two lines in **every** terminal you use for
Phase 2, before any `session.sh` command — including the learner terminal:

```bash
export SPARR_DEMOS=data/demos.pkl
export SPARR_PHASE2_RUNS=data/runs/my_first_run      # checkpoints, TensorBoard and recordings
```

Each terminal is a separate shell, so an `export` in one does not reach the
others. A terminal without `SPARR_PHASE2_RUNS` **silently uses
`data/runs/latest`** — for example, a learner started without it writes its
checkpoints to `data/runs/latest` while the robot recordings go to
`data/runs/my_first_run/sessions`. Check before training starts: `learner`
prints `checkpoints: <folder>` and `collect` prints `recordings: <folder>/sessions`,
and both must name your run.

**3. Start the learner and the robot side**, one terminal each (each with the
two `export` lines above):

```bash
./docker/phase2/session.sh learner --checkpoint-period 2500   # terminal 1: training (no robot)
./docker/phase2/session.sh robot                              # terminal 2
./docker/phase2/session.sh camera wrist_1                     # terminal 3
./docker/phase2/session.sh camera wrist_2                     # terminal 4
SPARR_ALLOW_LIVE=<robot.serial> ./docker/phase2/session.sh collect live   # terminal 5
```

then teach and run trials as in Phase 1 (see [Running Trials](#running-trials)):

```bash
./docker/phase2/session.sh teach
./docker/phase2/session.sh run 150 --yes
```

**Watching training (TensorBoard).** In another terminal:

```bash
./docker/phase2/session.sh shell -c 'tensorboard --logdir "$SPARR_REPO"/data/runs --bind_all'
```

then open **http://localhost:6006** (or `http://<robot-pc-ip>:6006` from another
machine). Every run under `data/runs` appears by its folder name; each learner
writes its logs to `<run>/<launch>/tb`. Logged: losses, Q-values and temperature
(`train/`), buffer sizes and promotions (`buffer/`), per-episode success,
rolling success rate and residual statistics (`episode/`), and a mark at each
checkpoint (`checkpoint/`). If port 6006 is already in use, add `--port 6007`
and open that port instead.

**When to stop.** Watch the `last 20` success rate in the running tally. Once
it reaches **about 85%**, the residual has learned the task and you can stop.
In our experience **about 150 trials** are enough, which takes **about 45
minutes** on the robot. To stop:

1. Stop `run` (Ctrl-C, or let it finish its trials), then close the recording
   with `./docker/phase2/session.sh abort`.
2. Press **Ctrl-C once** in the learner terminal: it finishes the current step
   and writes a final checkpoint (a second Ctrl-C aborts without waiting).
3. Export and evaluate checkpoints (below). The last one is not always the
   best, so evaluate a few.

Every `learner` start creates a new launch folder inside the run folder,
named by its UTC start time, and points `current` at it:

```
data/runs/my_first_run/
├── 20261113T180502Z/     # first launch: checkpoint_*, tb/, actor_params*.pkl, sessions/
├── 20261114T091233Z/     # a later launch under the same run name
└── current -> 20261114T091233Z
```

Reusing a run name therefore never overwrites an earlier launch. Robot
recordings go to `data/runs/my_first_run/current/sessions/`, so start the
learner before `collect`. To resume a stopped launch, keep the same
`SPARR_PHASE2_RUNS` and add `--resume` to `learner`: it continues the
`current` launch instead of starting a new one. Run folders made before this
layout (checkpoints at the top level) are left as they are and still work
with `export`, `eval` and `--resume`.

**4. Pick checkpoints from the training logs.** Once Phase 2 is done, open
TensorBoard (see [Watching training](#phase-2-train-the-residual) above) and find
the peaks of `episode/success_rate_last_20`, the success rate over the last 20
trials, plotted against learner steps (iterations). You may see an early peak
around 10k iterations; **ignore it**. For best results use checkpoints at peaks
**after 20k iterations**. Checkpoints are written every `--checkpoint-period`
steps (2,500 above), so take the ones at or just after each peak.

**5. Export those checkpoints so the robot can load them:**

```bash
./docker/phase2/session.sh export data/runs/my_first_run 22500,25000  # the steps you picked (current launch)
./docker/phase2/session.sh export data/runs/my_first_run              # or every checkpoint
./docker/phase2/session.sh export data/runs/my_first_run/20261113T180502Z   # an earlier launch
```

This writes `actor_params_step<N>.pkl` into the launch folder, for example
`data/runs/my_first_run/20261113T180502Z/actor_params_step25000.pkl`.

> **NOTE:** The graph narrows down the candidates, but the robot decides.
> Evaluate a few (see [Inference](#inference-run-a-trained-residual)) and keep
> the best.

## Inference: Run a Trained Residual

Same container, robot and cameras as Phase 2, but **no learner**, and `eval`
instead of `collect`:

```bash
SPARR_ALLOW_LIVE=<robot.serial> ./docker/phase2/session.sh eval \
    data/runs/my_first_run/20261113T180502Z/actor_params_step25000.pkl

./docker/phase2/session.sh teach
./docker/phase2/session.sh run 45 --yes       # 45 completed trials, unattended
```

No yaml editing is needed. `eval` runs the residual deterministically, with no
learner, no weight updates, no promotion and no retry, and reads the camera
and state layout and `action_scale` the run was trained with from
`phase2_config.yaml` in the launch folder. Recordings go to
`data/eval/<run>/<launch>/actor_params_step25000/` (for a run from before
launch folders, `data/eval/<run>/actor_params_step25000/`). A params path given
through `current/` is recorded as the timestamped folder it pointed to.

| Option | Effect |
|---|---|
| `--out DIR` | write recordings somewhere else |
| `--stochastic` | sample the residual instead of taking its mean |
| `--shadow` | dry run: compute and record, never move the robot |
| `--resume N` | continue at trial index N |

The evaluation conditions come from `randomization:` in `phase1_live.yaml`
(start-pose range and socket observation noise). With the same `numpy_seed`,
trial *k* gets the same offsets in every evaluation, so checkpoints are
compared on identical conditions.

**Generalization.** In our experiments SPARR generalizes well to settings it was
not trained on. It holds up under **harder** conditions than it was trained for
(for example more socket observation noise), and does **even better** under
easier ones (for example less observation noise). To test this, change only the
`randomization:` ranges for the evaluation session.

Read the success rate with
`./docker/phase2/session.sh check <file.h5>` or `tools/sparr_failure_analysis.py`.

> **NOTE:** Runs trained before `phase2_config.yaml` was introduced have no such
> file; `eval` then uses `phase2_live.yaml` and warns. Its `image_keys`,
> `state_terms` and `action_scale` must match what the run trained with.

## Offline Training from a Recorded Session

Train the learner again on data a past Phase 2 run already collected, with no
robot — useful for trying learner settings without new robot time.

```bash
# the original run's robot recordings, failures included
./docker/phase2/session.sh demos data/runs/<original_run>/sessions -o data/online.pkl --include-unaccepted

SPARR_DEMOS=data/demos.pkl SPARR_PHASE2_RUNS=data/runs/replay_test \
./docker/phase2/session.sh learner --replay-online data/online.pkl \
    --replay-mode schedule --replay-schedule-tb data/runs/<original_run>/tb
```

| `--replay-mode` | Episodes become available… |
|---|---|
| `schedule` | at the learner steps they arrived in the original run (needs `--replay-schedule-tb`); the most faithful |
| `interval` | one every `--replay-every N` steps |
| `all` | all at step 0; fastest, least like a live run |

## Optional Features

All of these are off by default and switched on in config or with a learner
flag. They can be combined, except that `residual.augmentation` has no meaning
with `base_finetune`.

### Replaying successful trials on the robot

To see how reproducible the collected data is, replay recorded successful
trials open loop. Each one starts from its own recorded start pose and runs
`repeats` times, commanding its recorded actions. No policy is loaded or run:
the new recording's policy fields (mean, std, sample, LSTM state) are copied
from the source trial, and everything else is recorded as usual. Sources can be
Phase 1, Phase 2 or eval recordings; settings are in
[`replay_live.yaml`](replay_live.yaml) (`repeats` is *n*).

```bash
# terminal 3, instead of `collect` (Phase 1 container)
SPARR_ALLOW_LIVE=<serial> ./docker/phase1/session.sh replay data/phase1 --repeats 5
# terminal 4
./docker/phase1/session.sh run --yes
```

`--mode absolute` (default) commands the recorded flange targets verbatim;
`--mode relative` applies the recorded actions to the current pose. Replays go
to `data/replay/` and are never training data. When the plan is done, the
session closes and prints each trial's success rate. The rates are also
written beside the recording as `*.replay.json`.

Between replays the arm normally retracts as in Phase 1 (level onto the socket
axis, lift clear) and then moves to the next start pose. With `--reset reverse`
(or `reset: reverse` in `replay_live.yaml`) it instead retraces the flange
poses measured during the replay it just finished, last to first, at the
recorded pace (`reverse_time_scale` slows it down), and then moves to the next
start pose. Steps where the arm stood still are skipped. The plug leaves the
socket along the path it went in by, which also undoes a jam. The first replay
of a session uses the usual retraction, as does any replay where the arm is more
than `reverse_max_start_distance_m` from where the previous one ended or where
there is no path to retrace. A reverse that falls more than
`max_target_distance_m` behind its path is stopped, and that attempt runs again.
Each trial records which reset preceded it in `replay_reset_before`. The
reverse itself is recorded in the trial that follows it, under `reset/`, one row
per control tick, kept apart from the rollout's datasets so their step alignment
is unchanged:
`reset/observations/...` has the rollout's observation layout (robot state,
cropped and source camera frames, task distances), and `reset/command/` holds
`flange_target_world_xyzw` and `tcp_target_world_xyzw` (what was sent),
`published` (false on a tick the robot-state guard held), `path_step` (position
along the reversed path, in recorded steps) and `phase`. The trial attribute
`reset_step_count` gives the number of rows. The move to the start pose and
settling that follow are not recorded.

```bash
SPARR_ALLOW_LIVE=<serial> ./docker/phase1/session.sh replay data/phase1 --repeats 5 --reset reverse
```

### Recording free motion for dynamics models

Random Cartesian motion with the plug in the gripper, well clear of the
socket, through the same controller and at the same rate as the policy: every
tick commands `measured flange pose (+) action * action_scale`, with random
actions instead of a policy (`held` steps or `smooth` ramps, at action scales
0.002 and 0.004). No cameras; settings are in
[`free_motion_live.yaml`](free_motion_live.yaml).

```bash
./docker/phase1/session.sh robot                                     # terminal 1
# jog the plug ~4 cm above the usual trial start (the run checks the clearance)
SPARR_ALLOW_LIVE=<serial> ./docker/phase1/session.sh freemotion      # terminal 2
```

It prints the plan and asks before moving; `--yes` skips that, `--cycles N`
changes the length (one cycle is 4 min), `--shadow` records without moving.
The motion stays in a box around the start pose. Contact force, a target
outside the box, or stale robot states stop the arm. Ctrl-C stops it where it
is and closes the recording. Runs go to `data/free_motion/`, one `.h5` each
plus a `.summary.json`. Each segment is a trial group with the Phase 1 robot,
command and timing datasets, and `stream/` holds every RobotStates message
(~1 kHz).

### Augmenting successful demonstrations

`residual.augmentation` in `phase2_live.yaml` expands successful episodes,
from the demonstrations and from live successes, without changing the action
that was commanded. Each augmented step gives the base policy a new mean and the
residual whatever keeps `base + residual` equal to the old composed action (the
residual is not clipped):

| Augmentation | New base mean |
|---|---|
| `offset` | the old one plus a random offset (`max_offset`) |
| `socket_noise` | the base policy re-run on the episode with extra socket-pose noise (`xy_half_range_m`), reaching harder perception settings than the ones collected in |

During Phase 2 a background thread in the learner does this as data arrives;
augmented data fills a third buffer that supplies `batch_fraction` of every
batch (out of the demonstration half) and is saved to
`<run>/augmented/*.pkl`, marked `data_source: augmented`. The offline form
augments existing files:

```bash
./docker/phase2/session.sh augment data/demos.pkl --count 200 --kinds socket_noise -o data/augmented.pkl
```

`socket_noise` re-runs the base policy from `phase1_live.yaml` and refuses
episodes it does not reproduce, such as data collected with a different
checkpoint. Augmentation needs demonstrations exported by this version of
`session.sh demos`.

### Fine-tuning the base policy instead of a residual

With `base_finetune.enabled: true`, Phase 2 trains the base policy itself with
the same RL loop, and no residual is used anywhere. Phase 1 is unchanged. The
actor is a JAX copy of the checkpoint's recurrent actor and stays state only
(the policy's own input and its stored LSTM state). The critic is the
residual's, unchanged: the cameras in `residual.image_keys` plus
`residual.state_terms`. After each episode the robot loads the latest weights
into its base policy. Re-export the demonstrations after switching modes,
since the transitions differ:

```bash
./docker/phase2/session.sh demos           # base-policy transitions
./docker/phase2/session.sh learner         # trains the base policy
SPARR_ALLOW_LIVE=<serial> ./docker/phase2/session.sh collect live
./docker/phase2/session.sh eval data/runs/<run>/actor_params_step<N>.pkl
```

Only the critic trains for the first `critic_warmup_steps` learner steps, so
an untrained critic cannot pull the policy away from the checkpoint. Collection
must be stochastic (`policy.stochastic: true`).

### Vision augmentation

Two independent options, both in `phase2_live.yaml`:

- **Online** (`vision_augmentation`): every training batch in the learner,
  observations and next observations drawn independently, as DrQ and RAD do.
  When enabled it replaces serl's default 4-pixel random shift. Random shifts
  are the most effective augmentation for sample-efficient visual RL. The
  photometric operations (brightness, contrast, saturation, hue, noise,
  cutout) mainly add robustness to lighting changes.
- **Offline** (`residual.augmentation.vision`): augmented copies of whole demo
  episodes, by default with one parameter draw per episode (a consistent
  lighting or camera change). Copies are made in the background during
  Phase 2 like the other augmentations, or ahead of time from Phase 1 data:

  ```bash
  ./docker/phase2/session.sh augment data/demos.pkl --kinds vision --count 60 -o data/demos_vision.pkl
  ```

Vision copies keep actions and rewards unchanged, so unlike `offset` and
`socket_noise` they also work with `base_finetune` (the critic sees the
cameras).

### Reward shaping

`reward_shaping` adds per-step penalties to the 0/1 success reward. Each term
has its own weight (0 = off):

| Term | Penalty |
|---|---|
| `force_weight`, `torque_weight` | `((‖F‖ - threshold) / scale)^2` above a free threshold, on the wrench the step led to |
| `action_magnitude_weight` | `mean(a^2)` of the composed, clipped action (base + residual) |
| `action_rate_weight` | `mean((a_t - a_{t-1})^2)`: punishes step-to-step chatter |
| `eef_velocity_weight` | squared flange step, mm |
| `eef_acceleration_weight` | `‖p_{t+1} - 2 p_t + p_{t-1}‖^2`, mm: jerkiness without punishing steady motion |

Penalties are applied in the learner to every transition as it arrives
(demos, live episodes, replay, augmented data), so changing a weight needs no
re-export. Demos must be exported by this version of `session.sh demos`.
Choose weights so an episode's total penalty stays well below the success
reward of 1. The per-step total is capped at `max_penalty_per_step` (< 1).
TensorBoard shows each term under `reward/`.

### Automated interventions

HIL-SERL with the human replaced. With `interventions.enabled`, when a detector
says a Phase 2 rollout is failing, or confidently predicts that it will, the
policy is paused and a recovery method acts instead. The method pauses, levels
onto the socket axis and lifts clear (as the reset does), then either hands back
to the policy from a good state or finishes the insertion itself. Everything it
does is recorded as an intervention and, as in HIL-SERL, goes to the learner and
its demo buffer. Off by default.

**When** (`detector`, one name or a list; any one firing starts a recovery):

| Detector | Fires when |
|---|---|
| `service` | `ros2 service call /sparr_phase1/request_intervention std_srvs/srv/Trigger` (always available when on) |
| `contact_force` | \|F\| at the TCP stays above `contact_force_n` for `contact_force_steps` ticks (a jam) |
| `stall` | in contact for `stall_steps` ticks without going `stall_progress_m` deeper: resting on the rim or jammed, the cause of 87% of recorded failures. On the recordings so far, the default 30 ticks catches every failure ~99 ticks early and would interrupt 1.5% of successes |
| `predictor` | the library's early-failure model, `contact_steps` ticks into a contact (landing offset from the hole, depth, force). Its threshold is chosen out of fold for a target precision, so it only fires when confident |
| `python:module:function` | `function(context)` returns true or a reason. The context has the step, the record, the flange and TCP poses, the targets, and the trial's trace |

**How** (`method`):

| Method | Recovery | Hands back to the policy? |
|---|---|---|
| `retract_resume` | to `good_state`: `start_pose`, `topic`, `python:module:function`, or `library` (the closest known good pre-contact state, see below) | yes, LSTM reset |
| `replay` | to the closest known good pre-contact state, then replays the commanded trajectory of the successful trial it came from | only if the arm leaves the recorded path by more than `replay_max_deviation_m` |
| `waypoints` | above the calibrated hole centre, down to the approach height successes used, then a slow insertion (`insert_action_limit`) | only if the insertion stalls |
| `agent` | a planner proposes waypoints from the successful trajectories and the situation; a failed attempt is lifted clear and fed back for a new plan (up to `agent.max_plans`) | when out of plans, or the planner gives up |

**Closest known good state.** A known good pre-contact state is where a
successful trial's arm was `lead_steps` ticks before its first contact.
`retract_resume` (with `good_state: library`) and `replay` use the one closest
to the current state, measured laterally relative to the hole and in
orientation (height is not compared: the arm is lifted to it). It must be within
`match_max_lateral_m` and `match_max_angle_deg`, and at least
`match_min_support` successful trials must have a state that close. If not, the
match is not trusted and the arm goes to the trial's start pose instead; the
log records the closest distance found. On the recordings so far the defaults
(1 mm, 3°, 3 trials) give 87% of failures a confident match; orientation is the
usual reason one is refused. The arm must reach the matched state to within
`match_arrival_m` (0.5 mm), checked again after settling, before the policy or
the replay takes over.

Agent planners (`agent.backend`):

- `heuristic`: local and deterministic. It tries the hole centre first, then a
  widening search around it.
- `claude`: asks Claude (`agent.model`) for each plan as structured output. This
  is opt-in because the request leaves the machine. It contains numbers only:
  poses, forces, earlier attempts, and the library summary (no images). It needs
  `pip install anthropic` and `ANTHROPIC_API_KEY` (or `ant auth login`).
- `python:module:function`: your own `function(request) -> plan`.

Every plan is checked against hard limits before the arm moves (distance from
the hole, height, number of waypoints). A planner that fails, times out
(`plan_timeout_s`; the arm holds meanwhile) or returns an invalid plan is
replaced by the heuristic for that attempt. The reason is logged.

**The library** is what the methods draw on, mined from training runs:

```bash
docker/phase2/session.sh interventions build data/phase1 data/runs/latest/sessions \
    --out data/interventions/library.npz
docker/phase2/session.sh interventions show data/interventions/library.npz
```

The builder works one recording (training run) at a time and never modifies a
recording:

1. It calibrates where the hole is from the run's own successes (the median
   final tip position) and how high the rim is from its stalled failures.
2. It drops "successes" that did not end seated in the hole. The success
   check's lateral tolerance lets some through beside the socket.
3. For each remaining success it keeps the trajectory relative to the socket
   keypoint, the commanded targets, and the step of first contact.

It also fits the early-failure predictor and reports what the `stall` detector
would have caught. Replays, merged copies and trials that already had an
intervention are skipped. At run time the library is mapped onto today's socket
relative to the hole: today's calibration comes from this session's own
successes once there are three, otherwise from the most recent calibrated run.
Runs recorded with other keypoint offsets are left out. With `learn_online`
(default), the session's unassisted successes join the library as they happen,
so `good_state: library`, `replay` and `waypoints` work in a session that
started with an empty library once it has a few successes.

**What is recorded:**

| Where | Flag |
|---|---|
| HDF5, per action | `labels/extra/intervention`, `intervention_phase` (1 pause, 2 retract, 3 move, 4 settle, 5 replay, 6 insert, 7 plan), `intervention_index` |
| HDF5, per trial | `interventions`, `intervention_log` (reason, method, plan, outcome, failures, the agent's plans), `intervention_assisted`, `intervention_method` |
| Learner transitions | `infos["intervention"]`, plus the phase and index |
| Learner metrics | `episode/interventions`, `episode/intervention_assisted`, `episode/succeeded_unassisted` |

**Training data (HIL-SERL):**

- Recovery is commanded as normalized actions through the normal pipeline,
  within the action limits, so every step is a valid transition. Its label is
  the commanded action minus the base mean, like any other step.
- With `demo_buffer: success` (the default), a successful episode's intervention
  transitions also go to the demo buffer. The alternatives are `always` and
  `never`.
- Steps in `learner_exclude_phases` are never sent. By default that is `plan`,
  where the arm waits for a planner. The episode is split around them.
- With `send_to_learner: false`, the learner gets only the policy's own
  segments.
- The retry policy and the curriculum count only unassisted successes. A trial
  that needed a recovery is not a policy success, even when the recovery got the
  plug in.

During a recovery the lateral runaway guard is off, and recovery time does not
count toward the trial timeout. The success check stays on only while a method
inserts (phases `replay` and `insert`). A recovery that moves longer than
`max_steps` rejects the trial. The base policy is still evaluated each tick, so
the labels stay defined, but its action is not commanded.

### Difficulty curriculum

Start Phase 2 at an easy randomization and widen it as the policy succeeds.
A level is a point on every ramp at once, evenly spaced from start to end
(`[0.005, 0.015]` over 5 levels gives 5, 7.5, 10, 12.5 and 15 mm). The level
goes up when the success rate over the last `window` attempts reaches
`success_rate_threshold`; the window then restarts, so each level is judged on
its own trials. Difficulty never goes down, and replays from `retry` do not
count toward it. Set it under `residual.curriculum` in `phase2_live.yaml`:

```yaml
  curriculum:
    enabled: true
    levels: 5
    success_rate_threshold: 0.8
    window: 20
    # [start, end] half-ranges in metres; these replace the matching
    # randomization ranges in phase1_live.yaml while the curriculum runs
    params:
      start_xy_half_range_m: [0.006, 0.01]
      socket_obs_xy_half_range_m: [0.001, 0.002]
```

Every trial records its level and the ranges actually used
(`curriculum_level`, `active_start_xy_half_range_m`,
`active_socket_obs_xy_half_range_m`). The session-level
`metadata/collection_config` only shows the starting ranges.

### Failure-mode curriculum

The difficulty curriculum widens randomization when the policy succeeds. This
one looks at how it fails, and sends later trials to where it fails. Every
`replan_every` trials it analyses the last `window` trials:

1. **Classify** each trial from the tool tip and force in the socket frame:
   `rim_stall` (touched down beside the opening and never went below the rim),
   `jam` (entered, did not seat), `no_contact`, or `runaway` (the lateral
   guard). The hole centre, seat and rim come from the session's own
   successes. Until it has 3, contact failures are not split. A trial that
   needed an automated intervention counts as a failure, classified from the
   part before it.
2. **Attribute.** For each failure mode, compare its rate in each region of
   the randomization with its rate in the rest of the window. Regions are the
   start offset's or the socket-pose noise's direction (8 sectors, world
   frame) or size (inner, middle and outer third of the draws), plus z, roll,
   pitch and yaw where those are randomized. A region is blamed if it is at
   least `min_lift` worse, with `min_confidence` for all regions tested together.
   A region the running plan already focuses on is a single hypothesis being
   re-checked, so it stays blamed at the plain `min_confidence`. Without that,
   a window sliding by 5 trials drops and re-finds the same region from one
   plan to the next.
3. **Plan.** `baseline_fraction` of trials stay nominal. Phase 1's own draw is
   unchanged, so their success rate is the honest one. The difficulty
   curriculum and the retry gate count only them, though a failed focused trial
   can still be replayed. The rest are drawn inside the blamed regions
   (`focus:`, rejection sampling from the nominal distribution), weighted by
   how many failures each explains. A mode that occurs often but that no region
   explains gets its configured `probe:` instead: wider randomization for those
   trials. Once focused trials start succeeding, the region stops standing out
   and the next analysis drops it.

**What counts as evidence.** Only the policy's own rollouts. A trial that
needed an automated intervention counts as a failure, classified from the part
before the intervention; the recovery's steps are never read. Retry replays of
a failed attempt are classified but not counted, because their conditions were
picked for having failed. Trials without a verdict (discarded, shut down) are
dropped. The learner's augmented data (`residual.augmentation`,
`sparr_phase2_augment`) never reaches the curriculum: it stays in the learner's
buffer and `.pkl` files and never becomes a session trial. When analysing
recordings, `sparr_phase2_curriculum analyze` also skips demo replays
(`sparr_demo_replay`), whose commands are recorded or augmented rather than the
policy's, and whose offsets, for an augmented demo, are the augmentation's. It
skips shadow-mode trials too, and prints how many of each it skipped. Trials the
curriculum steered are real rollouts and do count: that is how a focused
region, or a part of the density below, drops back once the policy succeeds
there.

```yaml
failure_curriculum:
  enabled: true
  window: 40            # the last N trials (replays of a failed attempt excluded)
  replan_every: 5
  baseline_fraction: 0.4
  probes:               # optional; only what the base policy can plausibly handle
    jam:
      start: {roll_half_range_rad: 0.009, pitch_half_range_rad: 0.009}
```

Run the same analysis on recordings first, to see what it would have done:

```bash
docker/phase2/session.sh curriculum                     # the run's sessions
docker/phase2/session.sh curriculum data/phase1/<dir> --window 60 --quiet
```

What it would have done on two recorded sessions (default settings; those
trials were drawn nominally, so this shows the analysis, not the effect of
focusing):

- **Base policy, 30 Oct** (1.5 mm socket noise, 55 trials): from trial 20 it
  focuses on the outer third of the socket noise. After 40 trials, 10 of 17
  trials there had stalled on the rim, against 2 of 23 elsewhere. Near the end
  it moves to starts offset in +x.
- **Residual run, 27 Oct** (134 trials): nothing stands out for the first 50
  (20-32% success). Its rim stalls miss by about (−1, −2) mm whatever the
  randomization, a fixed socket-pose bias that no region explains. As the
  residual learns it (success 42% to 80%, miss down to under 1 mm), the
  remaining stalls concentrate at small start offsets (11 of 14 against 8 of
  26), then at large socket noise (5 of 10 against 2 of 30). After trial 110
  nothing stands out again.

Simulated windows show what a window of 30 or 60 trials can detect. When
failures are spread evenly, about 6% of windows blame some region anyway. A
sector failing 80% of the time (10% elsewhere) is found in 46% of 30-trial
windows and 92% of 60-trial ones. Each trial records `failure_curriculum_experiment`,
the half-ranges it was drawn from, `failure_mode` and its detail. A trial that
triggered a re-plan also records `failure_curriculum_replanned` (the analysis
and the new plan). The curriculum is off in `eval`. `planner:
python:module:function` replaces the heuristic planner: it gets the analysis
and returns `{"experiments": [{"name", "region": {"source", "kind", "bin"} or
"probe", "weight"}], "baseline_fraction"}`. A malformed plan, or an exception,
falls back to the heuristic for that replan.

#### Continuous failure density (`method: continuous`)

Instead of blaming regions, each source of randomization (start offset,
socket-pose noise) gets a smooth failure probability over its offsets. Every
trial in the window leaves a Gaussian bump around its offsets, measured in units
of the current half-ranges. At any offset, the failure probability is the
bumps' share of failures. It starts from the window's failure rate `p`,
weighted as `prior_trials` (`n0`) trials:

    f(x) = (n0·p + Σ kᵢ(x)·failedᵢ) / (n0 + Σ kᵢ(x)),   kᵢ(x) = exp(−|x − xᵢ|² / 2h²)

A failure raises `f` near it, a success lowers it, and both effects fade with
distance. With no trials, or far from all of them, `f = p` everywhere, so the
draw is the nominal one. `f` is a share of nearby outcomes, so drawing many
trials in one place does not raise it there; only failing there does.
`baseline_fraction` of trials stay nominal, as with regions. The rest draw
each source's offset with probability proportional to nominal × `f`^`sharpness`,
refit from the window after every trial. If both maps are flat, the trial
runs nominal.

`bandwidth: auto` picks the bump width `h` for each source every time. It
predicts each trial's outcome from the others (leave-one-out) with widths from
0.15 to 1 of the half-range, and with no bumps at all (flat). Bumps are used
only if they predict at least `min_gain` nats better than flat; otherwise that
source is drawn nominally. A number, e.g. `bandwidth: 0.3`, always uses bumps
that wide.

```yaml
failure_curriculum:
  enabled: true
  method: continuous
  continuous: {bandwidth: auto, prior_trials: 1, sharpness: 2, min_gain: 1}
```

Each density trial records `failure_curriculum_experiment: density` and
`failure_curriculum_density_ratio`, how many times more often than nominal its
start and socket offsets were drawn. Each re-plan logs, per source, the width,
the range of `f`, where it peaks, and which regions now get more draws than
nominal, e.g. `socket.distance=large 48% (nominal 32%)`. Probes and planner
plugins apply only to `regions`. `analyze --method continuous` runs it on
recordings.

Against regions on simulated 40-trial windows (scripts and outputs in
`data/analysis/curriculum/density_*`):

| | regions | continuous (defaults) |
|---|---|---|
| Failures spread evenly | blames a region in ~6% of windows | steers in ~1/3, weakly (draws 0.12 from uniform in total variation, against 0.04) |
| A sector failing 80% vs 10% | steered draws hit failing conditions 3.1× as often as nominal draws on average (in many windows not at all) | 1.8× (likewise) |
| A round failing blob / a smooth gradient | 1.5× / 1.03× | 1.6× / 1.11× |
| Outer third failing 60% vs 15% (a ring at the edge) | 1.5× | 1.1× |
| A 10% area that the policy fixes after 15 trials there: fixed by trial (uniform 150–166) | 58–66 | 76–80 |
| …then its share of trials over the next 60 (nominal 9–10%) | 22–34% | 16–17% |

On the recorded sessions:

- **30 Oct:** it steers starts toward +x−y from trial 20 (regions blamed the
  same sector then). From trial 30 it steers socket noise toward large offsets,
  where about half of the density draws land against 32% nominal.
- **27 Oct:** in the first 50 trials, when about 80% fail everywhere, it only
  tilts weakly (at most 1.5×). From trial 55 it steers socket noise toward the
  corners, and at trials 85–90 starts offset in −y (regions: from 90). It is
  flat from 95 to 115.

Neither method models an interaction between the start and socket offsets.
An area the policy can never learn keeps attracting steered draws under both
methods; the nominal share bounds how much.

### Success/failure split of the online buffer

By default, successes take whatever share of the online data the session
produces. `--online-success-fraction F` keeps successful and failed online
episodes in separate buffers and draws `F` of the online half of every batch
from successes. While one buffer cannot yet supply its share, the other makes
up the difference, so training never waits for a first success. This works
live and with `--replay-online`.

```bash
./docker/phase2/session.sh learner --online-success-fraction 0.5
```

### Recency sampling of the online buffer

Weight online draws toward recent episodes instead of drawing uniformly:

| Flag | Effect |
|---|---|
| `--online-recency-mode window` | the newest `--online-recent-window N` episodes (default 20) supply `--online-recent-fraction F` (default 0.5) of the online half |
| `--online-recency-mode decay` | no cutoff: an episode `--online-recency-half-life H` episodes older (default 20) is half as likely to be drawn |

It combines with the success/failure split (each share is kept), e.g.
`session.sh learner --online-success-fraction 0.5 --online-recency-mode decay`.
With augmentation on, the online part of each batch is still drawn this way;
the augmented share comes out of the demonstration half.

## Latency Experiments

Two switches, both off by default, for studying how camera and robot latency
and their synchronization affect the policy. They work the same in Phase 1
`collect`, Phase 2 `collect` (training) and `eval`.

### Injecting latency

`latency_injection` in `phase1_live.yaml`, or `SPARR_LATENCY` on the command
line, delays what the policies observe, per stream and in milliseconds:

```yaml
latency_injection:
  robot_state_ms: 0.0
  wrist_1_ms: 0.0
  wrist_2_ms: 0.0
```

```bash
SPARR_LATENCY="wrist_1=66"            ./docker/phase2/session.sh eval ...   # one camera: the two cameras disagree
SPARR_LATENCY="cameras=66"            ./docker/phase2/session.sh eval ...   # both cameras lag the robot
SPARR_LATENCY="all=66"                ./docker/phase2/session.sh eval ...   # the whole observation is late
SPARR_LATENCY="robot_state=20,wrist_2=100" ./docker/phase2/session.sh collect live
```

Names are `robot_state` (or `robot`), `wrist_1`, `wrist_2`, `cameras` (both)
and `all` (all three); later pairs win, so `all=66,wrist_2=100` works. The
command line overrides the config. The maximum is 1000 ms per stream.

With a delay of `d` ms on a stream, every control tick gives the policies the
sample of that stream the collector would have used `d` ms earlier: the robot
state stamped at or before `newest - d`, and for a camera the frame closest to
`newest - d`. Camera frames arrive every 33 ms at 30 fps, so a camera delay is
realized to the nearest frame. The base policy, the residual and the action
composed from the observed flange pose all use the delayed data, and it is
what gets recorded and trained on.

The freshness and camera-skew guards, the success check, the runaway guard and
the reset motions always use the newest data, so injected latency never holds
or ends a trial by itself. It cannot be combined with `interventions.enabled`.

Each trial records the delays as `latency_injection_*_ms` attributes, the
config in `metadata/collection_config`, and per step the undelayed state in
`observations/extra/latency_reference_ros_stamp_ns` and
`observations/extra/latency_true_flange_pose_world_xyzw`.

### Measuring latency and sync with Pilot

Pilot records
when each robot state and camera frame reached the collector and which ones
were newest at every policy tick. Build its library once, from a Pilot
checkout (nothing from Pilot is copied into this repository):

```bash
tools/build_pilot.sh ~/workspaces/pilot        # -> .pilot/libpilot.so
```

Then add `SPARR_PILOT=1` to `collect` or `eval` (or set `pilot.enabled: true`):

```bash
SPARR_PILOT=1 ./docker/phase2/session.sh eval data/runs/my_first_run/current/actor_params_step25000.pkl --out data/eval/baseline
./docker/phase2/session.sh latency-report data/eval/baseline
```

Every trial writes `<session folder>/pilot_trace/attempt_<N>_....npz`, one row
per policy tick. The report gives, per stream: the arrival latency (message
stamp to collector), the age of the newest sample and of the sample given to
the policy at each tick, the injected delay as actually measured, the stream
rate and how often a sample was repeated; and per pair of streams, the skew of
the newest samples and of the samples given to the policy. Add `--json` for
the numbers.

The collector makes three Pilot calls: `pl_ingest_sensor` as each robot state
and frame arrives, `pl_snapshot` at each policy tick, and `pl_get_trace` at
the end of a trial (see `pilot_bridge.py`). Arrival latency starts at the
message stamp, so it does not include what happens before the stamp is taken
(camera exposure and readout, the robot driver). For the cameras' full
latency, run Pilot's own `camera_latency` example, which films a timestamped
QR code on the monitor.

### Transport delay, slow inference, true-pose composition

Further `latency_injection` settings, all off by default, each with a
`SPARR_LATENCY` name. Full semantics are in `notes/latency_d_features.md`.

| YAML key | `SPARR_LATENCY` name | Meaning |
| --- | --- | --- |
| `mode` | `mode=observation\|transport` | `transport`: samples arrive late but keep their stamps; a stream only has samples stamped at or before now minus its delay |
| `sync` | `sync=latest\|aligned` | transport mode: the newest available sample per stream, or every stream matched to the slowest one's capture time |
| `inference_delay_ms` | `inference_delay=<ms>` | sleep before the command is published, as slow inference would |
| `inference_delay_probability` | `inference_delay_p=<0..1>` | fraction of ticks that get the sleep (seeded by `seed=<int>`) |
| `stale_action_discard_ms` | `sad=<ms>` | do not publish a command older than this since its tick started; the robot keeps its last target |
| `compose_on_true_pose` | `compose_true_pose=0\|1` | apply the action to the newest robot pose instead of the delayed one |

```bash
SPARR_LATENCY="cameras=66,mode=transport,sync=aligned" docker/phase2/session.sh eval <actor_params.pkl>
SPARR_LATENCY="inference_delay=80,inference_delay_p=0.2,sad=60,seed=1" docker/phase2/session.sh eval <actor_params.pkl>
SPARR_LATENCY="robot_state=40,compose_true_pose=1" docker/phase2/session.sh eval <actor_params.pkl>
```

An injected inference delay blocks the control tick, so a delay near the
control period makes the following ticks late too. Stale-action discard is for
evaluation: a discarded step is recorded without a valid label, so do not
train with it on. None of these can be combined with `interventions.enabled`.

### The latency campaign

`docker/phase2/latency_campaign.sh` runs the latency experiments back to back,
unattended, the way `campaign.sh` runs a training campaign. Every step records
the Pilot timing trace.

| Group | Steps | What changes against the baseline |
| --- | --- | --- |
| A | `a2_base_only`, `a0_phase1`, `a0_demos`, `a0_train_baseline`, `a1_baseline`, `a5_cpu_half`, `a5_cpu_full` | nothing (reference): the base policy alone; then fresh Phase 1 demonstrations, the baseline residual trained on them and evaluated; then with the host CPU kept busy |
| B | `b1_all_<ms>`, `b2_cameras_<ms>`, `b3_wrist1_<ms>`, `b4_robot_<ms>`, `b5_base_robot_<ms>` | a policy trained without delay, run with injected delay |
| C | `c2_{phase1,demos,train}_cameras066` + `c2_eval_cameras{000,066,133}` | fresh Phase 1 demonstrations and residual training both with delay; the residual then run without it, with it and with twice it. (`c1_*_all066`, the same with every stream delayed, was dropped: training at all=66 ms went into a wrist oscillation that grew until the joint-torque guard stopped trials.) |
| D | `d1_transport_{latest,aligned}_<ms>`, `d3_infer_<ms>`, `d3_stall_080`, `d3_stall_080_sad060`, `d4_truepose_robot_<ms>` | the delay stays, its handling changes: capture-time alignment, stale-action discard, composing on the newest pose |

```bash
# Once: the container must be started from this checkout, and Pilot built.
docker/phase2/session.sh start
tools/build_pilot.sh <pilot checkout>

# Once: the taught reset pose every collector starts with, from an earlier
# campaign (its _configs/reset_pose.json), and the configs.
docker/phase2/latency_campaign.sh prepare --from-campaign <data/runs/NAME>

docker/phase2/latency_campaign.sh plan                 # steps, settings, state
SPARR_ALLOW_LIVE=<robot serial> docker/phase2/latency_campaign.sh run           # everything
SPARR_ALLOW_LIVE=<robot serial> docker/phase2/latency_campaign.sh run --group A,B
docker/phase2/latency_campaign.sh report               # tables -> data/eval/<campaign>/_report
```

The baseline SPARR policy is made inside the campaign, from fresh data:
`a0_phase1` runs the base policy (sampled, training seed, the same start and
socket-observation randomization as everything else) until 30 trials are
accepted (`SPARR_LAT_DEMO_SUCCESSES`), into `data/runs/<campaign>/_phase1/a0_phase1/`;
`a0_demos` exports them as the demonstrations; `a0_train_baseline` trains the
residual on them. Every residual evaluation of groups A, B and D uses that
policy's best checkpoint. Each group C run does the same with its injected
latency switched on throughout: its own Phase 1 collection (`c*_phase1_*`, so
the demonstrations hold the delayed observations the residual will see), its
own export (`c*_demos_*`) and its training. A stopped Phase 1 collection
resumes with only the successes still missing.

The robot driver and both camera drivers must be running, as for `campaign.sh`.
A finished step is skipped, so after a stop run the same command again;
`--only STEP,STEP`, `--from STEP` and `--force` select steps. `p` in the
campaign terminal (or `latency_campaign.sh pause` / `resume`) holds after the
current trial. Recordings go to `data/eval/<campaign>/<step>/`, group C
training launches to `data/runs/<campaign>/<step>/`. The campaign name is
`SPARR_CAMPAIGN` (default `latency_dec02`); trial counts are
`SPARR_LAT_REF_TRIALS` (50), `SPARR_LAT_TRIALS` (30) and `SPARR_TRAIN_TRIALS`
(200). Steps are listed in `docker/phase2/container/latency_campaign_plan.py`.
A full campaign with uncropped camera frames needs roughly 300 GB (about 5 GB
per 30-trial evaluation). `SPARR_SOURCE_FRAMES=0 ... latency_campaign.sh run`
records only the crops the policy sees (about a fifth of the disk), keeps that
choice for later runs, and lowers the free-disk guard from 150 to 40 GB
(`SPARR_MIN_FREE_GB` overrides it).
After its steps, `run` tops up every finished evaluation to
`SPARR_LAT_TOPUP_TRIALS` (50) counted trials: a second session in the same
folder resumes the randomization at the next trial index (`session.sh eval
--resume N`), so the added trials get the start offsets and socket noise a
straight 50-trial run would have. The last step, `a1_recheck`, evaluates the
baseline policy again without injected delay, as a check for drift.

Evaluations use the evaluation seed (`SPARR_EVAL_SEED`, 1000) and the start and
socket randomization of `phase1_live.yaml`. The first evaluation of each
trained residual (`a1_baseline`, `c2_eval_cameras066`)
evaluates every checkpoint tied for the best last-20 training success, the
latest in `<step>/` and the others in `<step>_step<N>/`, and picks the one with
the highest evaluation success (a tie goes to the later checkpoint); every
later evaluation of that residual uses it. The choice and the candidates'
results are in `data/eval/<campaign>/<train step>/SELECTED.json`. `report` also relates timing to
success (`retrospective_no_injection.txt` over the steps without injected delay,
`retrospective_all_steps.txt` over every step), using this campaign's
recordings only. Trials that an input check
aborts are discarded and repeated, as in `campaign.sh`; under CPU load (`a5_*`)
the number of discarded attempts is itself a result, and is in the step's
trial log under `data/eval/<campaign>/_logs/`.

Single conditions outside the campaign:

```bash
SPARR_LATENCY="cameras=66" SPARR_PILOT=1 docker/phase2/session.sh eval <actor_params.pkl> --out data/eval/my_test
SPARR_LATENCY="robot_state=40" SPARR_PILOT=1 docker/phase2/session.sh base --out data/eval/my_base_test
```

`session.sh base` runs the base policy alone (the Phase 1 collector).

### Results: success, cycle time, smoothness, timing

```bash
docker/phase2/session.sh metrics data/eval/<campaign>            # one condition per folder
docker/phase2/session.sh metrics data/eval/<name> --retrospective  # timing vs success on any recordings
```

Per condition: trials, successes, success rate with a Wilson 95% interval,
cycle time, path length, motion and command smoothness, contact force, held
ticks and input timing. `--retrospective` relates each trial's timing (camera
age, camera skew, held ticks, control-period jitter) to its outcome. Maxima and
counts grow with trial length and failed trials run longer, so read those
correlations with care; the means are not affected. Definitions and units are
in `notes/experiment_metrics.md`.

## Monitoring and Analysis

**Live camera view**

```bash
./docker/phase2/session.sh watch           # camera topics; safe during a session
./docker/phase2/session.sh view            # straight from the devices; stop the camera drivers first
```

Both work from `docker/phase1/session.sh` too. They open a window, so they need
a desktop session (`DISPLAY`).

**Training curves** — see [Watching training](#phase-2-train-the-residual) in
Phase 2 (TensorBoard).

**Data tools**

| Command | What it does |
|---|---|
| `session.sh check [file.h5]` | validate and summarise a recording (trials, success, camera health) |
| `tools/sparr_visualize.py <file\|dir>` | per-trial video (both cameras + plots) and JSON |
| `tools/sparr_compare.py a.h5 b.h5 [c.h5]` | the same trial across 2–3 runs, side by side |
| `tools/sparr_failure_analysis.py <file\|dir>` | success rate, failure patterns, per-trial CSV (Phase 2 container) |
| `tools/sparr_combine_sessions.py base.h5 cont.h5 out.h5` | merge a resumed session into one file |
| `tools/sparr_crop.py <file.h5>` | preview or apply a different camera crop |
| `sparr_phase1_replay <file.h5> --list-trials` | step through a recording in text |
| `sparr_phase1_recover <file.partial.h5>` | repair a session that crashed (non-destructive) |
| `docker/phase2/session.sh verify` | Phase 2 environment checks: GPU/JAX, actor↔learner link, control-loop timing |
| `session.sh test` | unit tests |

Run Python tools inside a container, with `$SPARR_REPO` paths (not `~`).
`sparr_failure_analysis.py` reads the tool offset from the `env.yaml` of the
policy the session was recorded with; pass `--env-yaml <run>/params/env.yaml`
if that file has moved:

```bash
./docker/phase2/session.sh shell -c 'python3 "$SPARR_REPO"/tools/sparr_failure_analysis.py "$SPARR_REPO"/data/eval/<run>/<ckpt>'
```

## Configuration Reference

**`phase1_live.yaml`** — robot, base policy, cameras, success check, randomization, reset.

| Setting | Effect |
|---|---|
| `randomization.start.xy_half_range_m` | how far (±, m) the start pose is randomized per trial; suggested `[0.01, 0.01]` (±10 mm) |
| `randomization.socket_policy_observation.xy_half_range_m` | noise (±, m) on where the policy is *told* the socket is; suggested `[0.0015, 0.0015]` (±1.5 mm) |
| `randomization.numpy_seed` | which sequence of offsets is drawn |
| `policy.stochastic` | `true` to collect demos, `false` for a base-only baseline |
| `success.axis_tolerances_m`, `hold_steps`, `post_success_steps` | what counts as inserted, and how long to keep pushing after |
| `recording.trial_timeout_s` | rollout length before a trial counts as failed |
| `trial_control.max_lateral_offset_m` | abort a trial that drifts this far sideways |

**`phase2_live.yaml`** — residual settings, layered on top of `phase1_live.yaml`.

| Setting | Effect |
|---|---|
| `runtime.action_scale` | how strongly the residual can move the base action |
| `retry.enabled`, `success_rate_threshold`, `window`, `max_repeats` | replay failed attempts until they succeed, once the success rate is high enough |
| `runtime.promote_episodes` | copy short successful episodes into the demonstration buffer |
| `image_keys` | which cameras the residual sees |
| `state_terms` | which state terms the residual sees (e.g. `wrench`) |

Changing `image_keys` or `state_terms` requires re-running `demos` and a new run.
`residual.augmentation`, `residual.curriculum`, `base_finetune`,
`vision_augmentation`, `reward_shaping` and `interventions` are described
under [optional features](#optional-features).

**Using one camera.** Set `cameras.wrist_2.enabled: false` in `phase1_live.yaml`
(`wrist_1` must stay enabled), run only `session.sh camera wrist_1`, and set
`image_keys: [wrist_1]` in `phase2_live.yaml`.

**Learner flags** (`session.sh learner ...`)

| Flag | Default | Effect |
|---|---|---|
| `--checkpoint-period N` | 5000 | learner steps between checkpoints |
| `--steps N` | until stopped | stop after N steps |
| `--resume [--checkpoint-step N]` | | continue the run's `current` launch from its newest (or a given) checkpoint, instead of starting a new launch folder |
| `--batch-size N` | 256 | half from demonstrations, half from online data |
| `--cta-ratio N` | 2 | critic updates per actor update |
| `--training-starts N` | 100 | online transitions required before training starts |
| `--steps-per-update N` | 50 | learner steps between weight broadcasts to the robot |
| `--max-promotions N` | unlimited | cap on promoted episodes |
| `--seed N` | 42 | |
| `--offline` | | dry run on demonstrations only (checks the loop; not a usable policy) |
| `--replay-online ...` | | see [offline training](#offline-training-from-a-recorded-session) |
| `--no-augmentation` | | ignore `residual.augmentation` for this run |
| `--online-success-fraction F` | unset | see [success/failure split](#successfailure-split-of-the-online-buffer) |
| `--online-recency-mode {off,window,decay}` | `off` | see [recency sampling](#recency-sampling-of-the-online-buffer) |

**Environment variables** (`session.sh`)

| Variable | Default |
|---|---|
| `SPARR_CONFIG` | `phase1_live.yaml` |
| `SPARR_PHASE2_CONFIG` | `phase2_live.yaml` |
| `SPARR_DEMOS` | `data/demos.pkl` |
| `SPARR_PHASE2_RUNS` | `data/runs/latest` (run folder; each learner start adds a `<UTC timestamp>/` launch and `current` link) |
| `SPARR_PHASE1_DATA` | `data/phase1` (default source for `demos`) |
| `SPARR_ALLOW_LIVE` | unset — must equal the robot serial for anything that moves the robot |
| `SPARR_ROBOT_SN` | `robot.serial` from `phase1_live.yaml` |
| `SPARR_ROS_DOMAIN_ID` | `221` |

## Code Structure

| Path | Contents |
|---|---|
| [`phase1_live.yaml`](phase1_live.yaml), [`phase2_live.yaml`](phase2_live.yaml) | the two configs |
| [`replay_live.yaml`](replay_live.yaml) | settings for replaying recorded trials on the robot |
| [`docker/phase1/`](docker/phase1) | Phase 1 image and `session.sh` (robot, cameras, collection, viewers) |
| [`docker/phase2/`](docker/phase2) | Phase 2 image and `session.sh` (learner, demos, collect, eval, export, verify) |
| [`ros2_ws/src/sparr_phase1_collection/`](ros2_ws/src/sparr_phase1_collection) | collector node, base-policy runtime, trial state machine and reset, camera node, HDF5 recording, preflight |
| [`ros2_ws/src/sparr_phase2_residual/`](ros2_ws/src/sparr_phase2_residual) | residual policy and agent, actor-side collector, learner, RLPD buffers (incl. outcome split and recency), demo export, promotion, retry, curriculum (difficulty and failure-mode), augmentation (trajectory and vision), reward shaping, interventions, base fine-tuning, offline replay |
| [`serl_launcher/`](serl_launcher) | vendored SAC/RLPD agents and networks ([HIL-SERL](https://github.com/rail-berkeley/hil-serl)) |
| [`agentlace/`](agentlace) | vendored actor–learner transport |
| [`hardware/custom_fingers.step`](hardware/custom_fingers.step) | CAD of the custom fingertips, for 3D printing; they give a stable plug grasp (see [Grasp and Fingertips](#grasp-and-fingertips)) |
| [`tools/`](tools) | visualisation and analysis of recordings |
| `data/` | recordings, demonstrations, runs (not in git) |

The HDF5 recording format is documented in
[`phase1_hdf5_schema.md`](ros2_ws/src/sparr_phase1_collection/docs/phase1_hdf5_schema.md).

## Troubleshooting

- **Phase 2 checkpoints ended up in `data/runs/latest`** (or recordings and
  checkpoints are in different run folders). One terminal did not have
  `SPARR_PHASE2_RUNS` exported; see step 2 of [Phase 2](#phase-2-train-the-residual).
  Nothing is lost: the files are complete where they were written, and you can
  move them into the intended run folder or pass that folder to `export`.

- **A trial never starts or the reset hangs.** The robot may be in Manual mode,
  which blocks enabling by design. Switch it to Auto on the pendant.
- **The driver reports "Version of this client is incompatible with robot"**, or
  connects and drops within a second or two. The RDK does not match the robot
  firmware — see the RDK note under [Installation](#installation).
- **Success rate drops after a scene change.** Check the background seen by the
  wrist cameras with `session.sh watch`; it must match earlier sessions (see
  [Scene and Background](#scene-and-background)).
- **Camera "Input/output error".** A RealSense can only be opened once. Stop any
  viewer or duplicate driver (`docker rm -f sparr-camera-view`).
- **`demos` exports nothing.** Only accepted trials collected live with
  `policy.stochastic: true` are exported.
- **Learner shape error at the first insert.** The demonstrations were exported
  with different `image_keys`/`state_terms` than the run uses — re-run `demos`.
- **Python edits** take effect on the next process start. `session.sh rebuild`
  is only for `package.xml`/entry-point changes; `build-*.sh` only for
  Dockerfile, dependency or RDK changes.

## Citation

```bibtex
@article{guo2026sparr,
  title   = {{SPARR}: Simulation-based Policies with Asymmetric Real-world Residuals for Assembly},
  author  = {Guo, Yijie and Akinola, Iretiayo and Johannsmeier, Lars and Hadfield, Hugo and Gupta, Abhishek and Narang, Yashraj},
  journal = {arXiv preprint arXiv:2602.23253},
  year    = {2026}
}
```

## Acknowledgements

The residual learner builds on [HIL-SERL / SERL](https://github.com/rail-berkeley/hil-serl)
(`serl_launcher`, `agentlace`) and [RLPD](https://github.com/ikostrikov/rlpd).
The base policy runs with [RSL-RL](https://github.com/leggedrobotics/rsl_rl);
the robot interface uses [flexiv_ros2](https://github.com/flexivrobotics/flexiv_ros2)
and the [Flexiv RDK](https://github.com/flexivrobotics/flexiv_rdk).

## License

SPARR's NVIDIA-authored code, documentation, configuration, and hardware design
are licensed under the [NVIDIA License](LICENSE).
Vendored third-party components retain their own licenses; see
[Third-party notices](THIRD_PARTY_NOTICES.md).

For vulnerability reporting, see [Security Policy](SECURITY.md).
