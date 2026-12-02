#!/usr/bin/env python3
"""Pick a launch's best checkpoint by last-20 training success rate.

  campaign_best_ckpt.py <launch dir> [out.json]

For every saved checkpoint (checkpoint_<N>/), the success rate it is credited with is
episode/success_rate_last_20 at the last episode logged at or before learner step N --
the 20-episode window that had finished when N was saved -- counting only windows of
a full 20 episodes. The best is the highest rate; ties go to the later checkpoint.
The final checkpoint is reported too (it is what actor_params.pkl holds).
"""
import glob
import json
import re
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main(launch: str, out: str | None) -> int:
    root = Path(launch).resolve()
    steps = sorted(int(m.group(1)) for p in root.glob("checkpoint_*")
                   if (m := re.fullmatch(r"checkpoint_(\d+)", p.name)))
    if not steps:
        raise SystemExit(f"no checkpoint_<N> folders in {root}")
    events = sorted(glob.glob(str(root / "tb" / "events.*")))
    if not events:
        raise SystemExit(f"no TensorBoard events in {root}/tb")
    rate, count = [], []
    for ev in events:  # one learner launch normally has one; concatenate if more
        ea = EventAccumulator(ev, size_guidance={"scalars": 0})
        ea.Reload()
        rate += ea.Scalars("episode/success_rate_last_20")
        count += ea.Scalars("episode/count")
    episodes = sorted(zip([r.step for r in rate], [r.value for r in rate], [c.value for c in count]))
    table = []
    for n in steps:
        window = [(s, v, c) for s, v, c in episodes if s <= n and c >= 20]
        table.append({"step": n, "sr_last20": round(window[-1][1], 3) if window else None,
                      "episodes": int(window[-1][2]) if window else 0})
    scored = [t for t in table if t["sr_last20"] is not None]
    if not scored:
        raise SystemExit(f"{root}: no checkpoint after the first 20 episodes")
    best = max(scored, key=lambda t: (t["sr_last20"], t["step"]))
    result = {"launch": str(root), "best_step": best["step"], "best_sr_last20": best["sr_last20"],
              "best_episodes": best["episodes"], "final_step": steps[-1],
              "final_sr_last20": table[-1]["sr_last20"], "checkpoints": table}
    print(json.dumps({k: v for k, v in result.items() if k != "checkpoints"}))
    if out:
        Path(out).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None))
