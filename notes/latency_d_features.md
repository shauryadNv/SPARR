# Latency experiments, group D: transport mode, inference delay, true-pose composition

All settings live under `latency_injection` in `phase1_live.yaml` and can be
set per run with `SPARR_LATENCY="name=value,..."`. Everything is off by
default, and with the defaults the collector behaves exactly as before.

| YAML key | `SPARR_LATENCY` name | Default | Meaning |
|---|---|---|---|
| `robot_state_ms`, `wrist_1_ms`, `wrist_2_ms` | `robot_state` (`robot`), `wrist_1`, `wrist_2`, `cameras`, `all` | 0 | Delay per stream, ms (0 to 1000) |
| `mode` | `mode=observation\|transport` | `observation` | How the stream delays are applied (D1) |
| `sync` | `sync=latest\|aligned` | `latest` | Transport mode only (D1) |
| `inference_delay_ms` | `inference_delay=<ms>` | 0 | Sleep before the command is published (D3) |
| `inference_delay_probability` | `inference_delay_p=<0..1>` | 1 | Chance per tick that the sleep happens (D3) |
| `stale_action_discard_ms` | `sad=<ms>` | 0 | Drop a command that is this late (D3) |
| `compose_on_true_pose` | `compose_true_pose=0\|1` | false | Apply the action to the newest robot pose (D4) |
| `seed` | `seed=<int>` | 0 | Seed of the inference-delay draw |

Injection counts as on when any stream delay, `inference_delay_ms` or
`stale_action_discard_ms` is above 0. Phase 2 refuses to start when any of
these, or `compose_on_true_pose`, is combined with `interventions.enabled`.

In every mode the freshness guards, the success check, the runaway guard and
the resets use the newest data, never the delayed samples.

## D1: transport mode

"Now" is the stamp of the newest robot state, `R`.

- `mode: observation` (as before): each stream is what the collector would
  have selected `d` ms ago. The robot state is the newest one stamped at or
  before `R - d`; a camera frame is the one *closest* to `R - d`, which can be
  up to half a frame period newer than `R - d`.
- `mode: transport`: samples arrive `d` ms late and keep their stamps. A
  stream's available samples are those stamped at or before `R - d`. This
  holds for streams with no delay too (their limit is `R`).
  - `sync: latest`: the newest available sample of each stream. Streams with
    different delays end up at different times.
  - `sync: aligned`: the pivot is the oldest of those newest stamps; each
    stream uses its available sample nearest the pivot (a tie goes to the
    older sample). All streams end up within one sample period of the slowest
    stream. This needs the robot state history even when the robot itself has
    no delay, so the collector keeps one.

No stream is given a sample newer than its limit. The one exception is the
first moments after start-up, when a buffer holds nothing old enough yet: the
oldest sample it has is used.

`mode: transport` with all stream delays at 0 injects nothing.

The two per-step fields `observations/extra/latency_reference_ros_stamp_ns`
and `observations/extra/latency_true_flange_pose_world_xyzw` are recorded as
in observation mode, whenever a stream delay is set.

```bash
# Both cameras arrive 66 ms late; the policy gets the newest of each stream.
SPARR_LATENCY="cameras=66,mode=transport,sync=latest" ./docker/phase2/session.sh eval

# Same delay, with every stream matched to the slowest one.
SPARR_LATENCY="cameras=66,mode=transport,sync=aligned" ./docker/phase2/session.sh eval
```

## D3: inference delay and stale-action discard

Both act in the control tick, after the action is computed and composed and
before the command is published.

- `inference_delay_ms`: the collector sleeps this long. With
  `inference_delay_probability` below 1, each tick draws from a random
  generator seeded with `seed` and sleeps only when the draw is below the
  probability, so the same seed delays the same ticks. The sleep blocks the
  control callback, so a delay near or above the control period (66.7 ms at
  15 Hz) also makes the following ticks late. The recorded `inference_ns`
  is the real inference time and excludes the sleep.
- `stale_action_discard_ms`: if more than this has passed since the tick
  started (real inference and composition time plus any injected delay), the
  command is not published and the robot keeps its last target. Live mode
  only; shadow mode publishes nothing anyway.

A discarded step is still recorded, so observations and actions stay paired.
Its action row has `command_published` false, `command_valid` false and a
NaN label. It is not a publish failure: no guard bit is set and the trial
continues.

Recorded when either setting is on:

- per step: `labels/extra/latency_action_discarded` (bool) and
  `labels/extra/latency_inference_delay_ns` (the sleep applied, 0 if none);
- per trial: `latency_discarded_action_count`, `latency_delayed_tick_count`,
  and the settings as `latency_setting_*`.

The per-trial counts and settings are written whenever any latency setting is
on, next to the existing `latency_injection_*_ms` attributes.

Stale-action discard is meant for evaluation. In Phase 2 training a discarded
step has no valid label, so it does not match what the robot did during that
tick (it kept moving to the previous target); do not train with it on.

```bash
# Every tick 30 ms slower.
SPARR_LATENCY="inference_delay=30" ./docker/phase2/session.sh eval

# One tick in five 80 ms slower, and commands later than 60 ms are dropped.
SPARR_LATENCY="inference_delay=80,inference_delay_p=0.2,sad=60,seed=1" ./docker/phase2/session.sh eval
```

## D4: compose on the true pose

The policy outputs a motion relative to the robot pose. By default that
motion is applied to the pose in the observation, which a robot-state delay
makes old. With `compose_on_true_pose` the policy still sees the delayed
observation, but its action is applied to the newest robot pose. This
separates "the policy decided on old information" from "the command was
built on an old pose".

It applies to the base policy's command in Phase 1 and to the residual and
base-only commands in Phase 2. It has no effect without a robot-state delay.

```bash
# Robot state 40 ms late, command built on the old pose (default) ...
SPARR_LATENCY="robot_state=40" ./docker/phase2/session.sh eval
# ... and on the newest pose.
SPARR_LATENCY="robot_state=40,compose_true_pose=1" ./docker/phase2/session.sh eval
```
