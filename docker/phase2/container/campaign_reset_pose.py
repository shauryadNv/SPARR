#!/usr/bin/env python3
"""The taught reset pose of a recorded session, as JSON for campaign_configs.py.

  campaign_reset_pose.py <session.h5 | launch dir | recordings dir> <out.json>

Reads the first trial that ran: taught_reset_flange_pose_world_xyzw and
flange_to_controller_tcp_xyzw -- exactly what teach_reset_pose captured for
that session -- so later unattended sessions reset to the same pose.
"""
import json
import sys
from pathlib import Path

import h5py


def sessions(src: Path) -> list[Path]:
    if src.is_file():
        return [src]
    found = sorted(p for p in src.rglob("*.h5") if not p.name.endswith(".partial.h5"))
    if not found:
        raise SystemExit(f"no closed .h5 sessions under {src}")
    return found


def main(src: str, out: str) -> int:
    for path in sessions(Path(src)):
        with h5py.File(path, "r", locking=False) as f:
            for name in sorted(f["trials"]):
                attrs = f["trials"][name].attrs
                if int(attrs.get("action_count", 0)) < 1:
                    continue
                if "taught_reset_flange_pose_world_xyzw" not in attrs:
                    continue
                pose = {
                    "reset_flange_pose_world_xyzw": [float(v) for v in attrs["taught_reset_flange_pose_world_xyzw"]],
                    "flange_to_tcp_xyzw": [float(v) for v in attrs["flange_to_controller_tcp_xyzw"]],
                    "source": f"{path}::{name}",
                }
                Path(out).write_text(json.dumps(pose, indent=1))
                print(f"reset pose from {path.name}/{name}: "
                      f"{[round(v, 5) for v in pose['reset_flange_pose_world_xyzw']]}")
                return 0
    raise SystemExit(f"no trial with a taught reset pose in {src}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
