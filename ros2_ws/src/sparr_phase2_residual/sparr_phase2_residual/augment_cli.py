"""Augment collected successful episodes after the fact, into a demo-format pickle.

The offline form of ``residual.augmentation`` (the learner runs the same code
in the background during Phase 2). Sources are demonstration pickles from
``sparr_phase2_make_demos`` or Phase 1/2 HDF5 recordings, exported on the fly.
With ``--count`` each generated unit picks a source episode, and an
augmentation, at random; ``--per-source N`` makes exactly N from every
successful source episode instead.

The output loads like any demonstration file (``--demos`` or
``--replay-online``). ``--kinds vision`` makes copies with augmented camera
images (``residual.augmentation.vision``); every transition is marked
``infos["data_source"] = "augmented"``.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .augmentation import (
    KINDS,
    UNITS,
    AugmentationConfig,
    AugmentationError,
    Augmenter,
    BasePolicyOracle,
    split_success_episodes,
)
from .observation_spec import ResidualObservationSpec


def _load_sources(paths: Sequence[Path], spec: ResidualObservationSpec) -> list[dict[str, Any]]:
    from .buffers import load_demo_transitions
    from .demo_export import export_demos

    pickles = [p for p in paths if p.suffix == ".pkl"]
    recordings = [p for p in paths if p.suffix != ".pkl"]
    transitions = load_demo_transitions(pickles) if pickles else []
    if recordings:
        exported, stats = export_demos(recordings, spec, accepted_only=True)
        print(f"  exported {stats.trials_exported} accepted trial(s) from "
              f"{stats.sessions} recording(s)")
        transitions.extend(exported)
    return transitions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sparr_phase2_augment", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", type=Path,
                        help="demonstration .pkl files, .h5 recordings or directories")
    parser.add_argument("--output", required=True, type=Path, help="destination .pkl")
    parser.add_argument("--config", type=Path, default=None,
                        help="phase2_live.yaml: observation layout and the "
                             "residual.augmentation parameters")
    parser.add_argument("--phase1-config", type=Path, default=None,
                        help="phase1_live.yaml, for the base policy (socket_noise only)")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=None,
                        help="augmentations to use (default: those enabled in --config)")
    amount = parser.add_mutually_exclusive_group(required=True)
    amount.add_argument("--count", type=int,
                        help="augmented units to generate, each from a random source episode")
    amount.add_argument("--per-source", type=int,
                        help="augmented units to generate from EVERY successful source "
                             "episode (and each selected augmentation)")
    parser.add_argument("--unit", choices=UNITS, default=None,
                        help="episode or transition (default: per augmentation, from --config)")
    parser.add_argument("--max-offset", type=float, nargs="+", default=None,
                        help="offset bound, one value or six (overrides --config)")
    parser.add_argument("--socket-xy-m", type=float, nargs=2, default=None,
                        help="extra socket noise half ranges in x and y (overrides --config)")
    parser.add_argument("--socket-z-m", type=float, default=None,
                        help="extra socket noise half range in z (overrides --config)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-sources", action="store_true",
                        help="also write the source episodes (marked 'collected')")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.count if args.count is not None else args.per_source) < 1:
        print("error: --count / --per-source must be positive", file=sys.stderr)
        return 2
    if args.config is not None:
        from .config import Phase2Config

        phase2 = Phase2Config.load(args.config)
        spec, config = phase2.observation, phase2.augmentation
    else:
        spec, config = ResidualObservationSpec(), AugmentationConfig()

    kinds = args.kinds or [k for k in KINDS if getattr(config, k).enabled]
    if not kinds:
        print("error: no augmentation selected: pass --kinds, or enable one under "
              "residual.augmentation in --config", file=sys.stderr)
        return 2
    offset = replace(
        config.offset,
        enabled="offset" in kinds,
        **({"max_offset": args.max_offset} if args.max_offset else {}),
    )
    socket = replace(
        config.socket_noise,
        enabled="socket_noise" in kinds,
        **({"xy_half_range_m": tuple(args.socket_xy_m)} if args.socket_xy_m else {}),
        **({"z_half_range_m": args.socket_z_m} if args.socket_z_m is not None else {}),
    )
    vision = replace(config.vision, enabled="vision" in kinds)
    config = replace(config, offset=offset, socket_noise=socket, vision=vision, seed=args.seed)

    oracle = None
    if socket.enabled:
        if args.phase1_config is None:
            print("error: socket_noise re-runs the base policy; pass --phase1-config",
                  file=sys.stderr)
            return 2
        oracle = BasePolicyOracle.load(args.phase1_config, device=socket.device)
    try:
        augmenter = Augmenter(config, spec, oracle=oracle, seed=args.seed)
    except AugmentationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"  state layout ({spec.state_dim()}-D): {spec.describe()}")
    print(f"  {config.describe()}")
    transitions = _load_sources(args.sources, spec)
    episodes, skipped = split_success_episodes(transitions)
    if skipped:
        print(f"  {skipped} successful episode(s) lack source fields (exported by an "
              "older sparr_phase2_make_demos) and are skipped")
    usable = []
    for episode in episodes:
        try:
            augmenter.check_source(episode)
            usable.append(episode)
        except AugmentationError as exc:
            print(f"  source skipped: {exc}")
    if not usable:
        print("error: no usable successful episodes", file=sys.stderr)
        return 2
    print(f"  {len(usable)} successful source episode(s)")

    rng = np.random.default_rng(args.seed)
    out: list[dict[str, Any]] = []
    produced = {kind: 0 for kind in kinds}
    if args.per_source is not None:
        plan = [(episode, kind) for episode in usable for kind in kinds
                for _ in range(args.per_source)]
    else:
        plan = [(usable[int(rng.integers(len(usable)))], kinds[int(rng.integers(len(kinds)))])
                for _ in range(args.count)]
    for episode, kind in plan:
        out.extend(augmenter.generate(episode, kind, unit=args.unit))
        produced[kind] += 1
    if args.include_sources:
        out = [t for episode in usable for t in episode] + out

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(out, handle, protocol=4)
    print(f"  generated {', '.join(f'{n} {k}' for k, n in produced.items())} unit(s)")
    print(f"  wrote {len(out)} transitions -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
