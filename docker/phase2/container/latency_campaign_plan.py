#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""The steps of the latency campaign, and the configs they run with.

  latency_campaign_plan.py steps
      one line per step, in the order they run:
      name|group|kind|policy|latency|trials|stress      ('-' = none)
        kind     eval    a fixed residual policy on the robot
                 base    the base policy alone (Phase 1 collector), eval seed
                 phase1  fresh Phase 1 demonstrations (base policy, training seed,
                         the step's latency); 'trials' is the accepted successes to collect
                 demos   export those recordings as the campaign's demonstrations
                 train   a fresh residual training run on those demonstrations
        policy   what the step uses: for eval, the train step whose checkpoint is
                 evaluated (the first eval of a train step evaluates every checkpoint
                 tied for its best last-20 training success and picks one for the
                 rest); for demos, the phase1 step whose recordings it
                 exports; for train, the demos step it trains on
        latency  the SPARR_LATENCY string for the step
        stress   busy host CPU workers during the step: half | full | <count>
  latency_campaign_plan.py configs <phase2_live.yaml> <out_dir> [--demos-root DIR]
      <out_dir>/baseline.yaml (every optional feature off; used by all evals) and
      one <train step>.yaml per train step, the same except for the promotion seed
      lengths of its own demonstrations (DIR/<demos step>/promotion_seed_lengths.json,
      once that export has finished).
  latency_campaign_plan.py eval-p1 <phase1_live.yaml> <out.yaml> <seed> <reset.json>
      phase1_live.yaml with the evaluation seed and the preset reset pose.
  latency_campaign_plan.py collect-p1 <phase1_live.yaml> <out.yaml> <reset.json> <successes>
      phase1_live.yaml (training seed, sampled base policy) with the preset reset pose
      and recording.target_successes = <successes>, for the fresh Phase 1 collection.

Trial counts: SPARR_LAT_REF_TRIALS (reference conditions, default 50),
SPARR_LAT_TRIALS (every other condition, default 30), SPARR_TRAIN_TRIALS (200),
SPARR_LAT_DEMO_SUCCESSES (accepted Phase 1 successes to collect, default 30).
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_configs  # noqa: E402

REF = int(os.environ.get("SPARR_LAT_REF_TRIALS", "50"))
COND = int(os.environ.get("SPARR_LAT_TRIALS", "30"))
TRAIN = int(os.environ.get("SPARR_TRAIN_TRIALS", "200"))
DEMO_SUCCESSES = int(os.environ.get("SPARR_LAT_DEMO_SUCCESSES", "30"))

#: The baseline SPARR policy: trained in this campaign on fresh Phase 1 data.
BASELINE = "a0_train_baseline"


def _sweep(prefix: str, group: str, kind: str, target: str, delays: list[int]) -> list[tuple]:
    return [(f"{prefix}_{d:03d}", group, kind, BASELINE if kind == "eval" else "-",
             f"{target}={d}", COND, "-") for d in delays]


def _trained(prefix: str, target: str, train_ms: int, eval_ms: list[int]) -> list[tuple]:
    """Phase 1 demonstrations, the export and the training, all with the same
    injected latency; then the trained residual evaluated at each of eval_ms."""
    tag = f"{target}{train_ms:03d}"
    latency = f"{target}={train_ms}"
    phase1, demos, train = f"{prefix}_phase1_{tag}", f"{prefix}_demos_{tag}", f"{prefix}_train_{tag}"
    steps = [
        (phase1, "C", "phase1", "-", latency, DEMO_SUCCESSES, "-"),
        (demos, "C", "demos", phase1, "-", 0, "-"),
        (train, "C", "train", demos, latency, TRAIN, "-"),
    ]
    steps += [(f"{prefix}_eval_{target}{d:03d}", "C", "eval", train,
               f"{target}={d}" if d else "-", COND, "-") for d in eval_ms]
    return steps


#: (name, group, kind, policy, latency, trials, stress), in the order they run.
STEPS: list[tuple] = [
    # A: where the system stands without any injected delay. The base policy
    # alone first; then fresh Phase 1 demonstrations, the baseline residual
    # trained on them, and that residual evaluated.
    ("a2_base_only", "A", "base", "-", "-", REF, "-"),
    ("a0_phase1", "A", "phase1", "-", "-", DEMO_SUCCESSES, "-"),
    ("a0_demos", "A", "demos", "a0_phase1", "-", 0, "-"),
    (BASELINE, "A", "train", "a0_demos", "-", TRAIN, "-"),
    ("a1_baseline", "A", "eval", BASELINE, "-", REF, "-"),
    # B: the baseline policy under injected delay.
    # all=200 left out: 200 ms stale robot state made the arm oscillate and tripped
    # the Flexiv joint-torque limit (A4, 64 Nm) in every attempt on 2026-12-03.
    *_sweep("b1_all", "B", "eval", "all", [33, 66, 100, 133]),
    *_sweep("b2_cameras", "B", "eval", "cameras", [33, 66, 133, 200]),
    *_sweep("b3_wrist1", "B", "eval", "wrist_1", [33, 66, 133, 200]),
    *_sweep("b4_robot", "B", "eval", "robot_state", [10, 20, 40, 66, 100]),
    *_sweep("b5_base_robot", "B", "base", "robot_state", [20, 40, 66, 100]),
    # A5: the baseline policy while the host CPU is busy (no injected delay).
    ("a5_cpu_half", "A", "eval", BASELINE, "-", COND, "half"),
    ("a5_cpu_full", "A", "eval", BASELINE, "-", COND, "full"),
    # C: Phase 1 demonstrations and residual training both with delay; then the
    # residual evaluated with it (first: that eval picks the checkpoint), without
    # it, and with twice it.
    # c1 (all=66) left out: with the robot state ~one control tick old, training
    # rollouts went into a period-2 wrist oscillation (A5/A7 flipping +-1.5-3 deg every
    # 15 Hz tick, up to 2 rad/s, A3 torque +-30 Nm) that grew as training went on and
    # tripped the joint-torque guard (2026-12-04). Its Phase 1 demos (c1_phase1_all066,
    # c1_demos_all066) were collected and are kept; the training was stopped at trial 14.
    *_trained("c2", "cameras", 66, [66, 0, 133]),
    # D: the delay stays, its handling changes (baseline policy).
    # D1: cameras arrive late with their true stamps; newest-per-stream against
    # capture-time alignment.
    # Not aligned at 200 ms: aligned sync also takes the robot state ~200 ms back
    # (to the cameras' capture time) and the command is built on that pose, the
    # condition that tripped the joint-torque limit in b1_all_200.
    *[(f"d1_transport_{sync}_{d:03d}", "D", "eval", BASELINE,
       f"cameras={d},mode=transport,sync={sync}", COND, "-")
      for d in (66, 133, 200) for sync in ("latest", "aligned")
      if not (sync == "aligned" and d > 133)],
    # D3: slow inference. Every tick slower; then occasional 80 ms stalls, executed
    # late against dropped when older than 60 ms.
    ("d3_infer_030", "D", "eval", BASELINE, "inference_delay=30", COND, "-"),
    ("d3_infer_060", "D", "eval", BASELINE, "inference_delay=60", COND, "-"),
    ("d3_stall_080", "D", "eval", BASELINE, "inference_delay=80,inference_delay_p=0.2,seed=1", COND, "-"),
    ("d3_stall_080_sad060", "D", "eval", BASELINE,
     "inference_delay=80,inference_delay_p=0.2,seed=1,sad=60", COND, "-"),
    # D4: robot state late, command built on the newest pose (compare b4_robot_<ms>).
    *[(f"d4_truepose_robot_{d:03d}", "D", "eval", BASELINE,
       f"robot_state={d},compose_true_pose=1", COND, "-") for d in (40, 66, 100)],
    # Last: the baseline policy (its picked checkpoint) again, no injected delay, as a
    # check that nothing drifted over the campaign (compare a1_baseline_step<N>).
    ("a1_recheck", "A", "eval", BASELINE, "-", REF, "-"),
]


def steps() -> None:
    names = [s[0] for s in STEPS]
    assert len(names) == len(set(names)), "duplicate step names"
    for step in STEPS:
        print("|".join(str(field) for field in step))


def configs(source: str, out_dir: str, demos_root: str | None) -> None:
    base = yaml.safe_load(Path(source).read_text())
    for key, value in campaign_configs.COMMON.items():
        campaign_configs.set_path(base, key, value)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = [("baseline", None)] + [(st[0], st[3]) for st in STEPS if st[2] == "train"]
    for name, demos in targets:
        doc = copy.deepcopy(base)
        note = "promotion seed lengths from the source config"
        lengths = Path(demos_root) / demos / "promotion_seed_lengths.json" if demos_root and demos else None
        if lengths and lengths.is_file() and (lengths.parent / "CAMPAIGN_DONE").is_file():
            campaign_configs.set_path(doc, "residual.runtime.promotion_seed_lengths",
                                      json.loads(lengths.read_text()))
            note = f"promotion seed lengths of {demos}"
        path = out / f"{name}.yaml"
        path.write_text(f"# Generated by latency_campaign_plan.py from {source} for '{name}':\n"
                        f"# every optional feature off ({note}); latency is set per step on the command line.\n"
                        + yaml.safe_dump(doc, sort_keys=False))
        print(path)

def collect_p1(source: str, out: str, reset_json: str, successes: str) -> None:
    campaign_configs.phase1_config(source, out, reset_json=reset_json)
    doc = yaml.safe_load(Path(out).read_text())
    if not doc["policy"]["stochastic"]:
        raise SystemExit(f"{source} has policy.stochastic: false; demonstrations need a sampled base policy")
    doc["recording"]["target_successes"] = int(successes)
    Path(out).write_text(f"# Generated from {source}: fresh Phase 1 demonstrations, training seed, "
                         f"stop at {int(successes)} accepted successes, reset pose preset.\n"
                         + yaml.safe_dump(doc, sort_keys=False))
    print(out)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "steps":
        steps()
    elif cmd == "configs":
        demos_root = None
        if "--demos-root" in rest:
            i = rest.index("--demos-root")
            demos_root = rest[i + 1]
            del rest[i:i + 2]
        if len(rest) != 2:
            raise SystemExit("usage: latency_campaign_plan.py configs <phase2_live.yaml> <out_dir> [--demos-root DIR]")
        configs(rest[0], rest[1], demos_root)
    elif cmd == "collect-p1":
        if len(rest) != 4:
            raise SystemExit("usage: latency_campaign_plan.py collect-p1 <phase1_live.yaml> <out.yaml> <reset.json> <successes>")
        collect_p1(*rest)
    elif cmd == "eval-p1":
        if len(rest) != 4:
            raise SystemExit("usage: latency_campaign_plan.py eval-p1 <phase1_live.yaml> <out.yaml> <seed> <reset.json>")
        campaign_configs.phase1_config(rest[0], rest[1], seed=rest[2], reset_json=rest[3])
    else:
        raise SystemExit(f"unknown command {cmd!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
