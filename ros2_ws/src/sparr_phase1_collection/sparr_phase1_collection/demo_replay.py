"""Replaying recorded successful trials on the robot, open loop, to judge data quality.

A separate tool, not part of collection or training. Each selected trial from a
Phase 1, Phase 2 or evaluation recording is run ``repeats`` times from its own
recorded start pose, commanding the recorded actions instead of a policy:

``absolute``  the recorded flange targets, verbatim (default).
``relative``  the recorded normalized actions, applied to the current pose.

Sources may also be augmented demonstration files (``.pkl``, from
``sparr_phase2_augment``). Their commands are read from the augmented file
itself: each step's ``effective_action`` (relative mode), and the flange target
it makes from that step's recorded flange pose (absolute mode). What the file
does not hold -- the start and reset poses, the step timing, and the policy's
std, sample and LSTM state for the recording -- comes from the original trial,
matched by ``trial_uuid`` among the recordings in ``originals``. The recording
carries the augmented base-policy means and observed socket pose.

A trial that reliably succeeds on replay is well-reproduced data; one that
rarely does succeeded by luck or depended on conditions that are gone. Replays
are recorded like any session (cameras, robot state, commands) but are never
training-eligible.

No policy is loaded or run. The recording's policy fields (mean, std, sample,
LSTM state) are copied from the source trial step by step, via
:class:`RecordedPolicy`, so a replay lines up with its source row for row.

This module is ROS-free; :mod:`demo_replay_node` runs it on the robot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import h5py
import numpy as np

from .pose_math import Pose, apply_world_pose_delta, world_pose_delta

MODES = ("absolute", "relative")
ORDERS = ("grouped", "interleaved")
RESETS = ("retract", "reverse")


class ReplayConfigError(ValueError):
    """Raised when the replay configuration or its sources are unusable."""


@dataclass(frozen=True)
class DemoReplayConfig:
    """``replay`` in replay_live.yaml."""

    #: .h5 recordings or directories of them, or augmented demo .pkl files.
    sources: tuple[str, ...] = ()
    #: Where the original recordings of augmented demos are looked up.
    originals: tuple[str, ...] = ("data/phase1",)
    #: How many times each selected trial is replayed.
    repeats: int = 3
    mode: str = "absolute"
    #: grouped: all repeats of a trial back to back. interleaved: one pass over
    #: every trial, then the next pass.
    order: str = "grouped"
    #: Replay only accepted (successful) trials.
    successful_only: bool = True
    #: Use at most this many trials, in file order; 0 for all.
    max_trials: int = 0
    #: Reject the attempt if an absolute target is further than this from the
    #: measured flange (the arm has fallen behind the recording).
    max_target_distance_m: float = 0.01
    #: How the arm gets back before the next replay. retract: the Phase 1
    #: retraction (level, lift along the socket axis) then the move to the start
    #: pose. reverse: retrace the flange poses measured during the previous
    #: replay, last to first, then the move to the start pose.
    reset: str = "retract"
    #: reverse: seconds per recorded step = control period x this (1 replays at
    #: the recorded pace; 2 takes twice as long).
    reverse_time_scale: float = 1.0
    #: reverse: fall back to retract if the flange is further than this from
    #: where the previous replay ended (the arm was moved in between).
    reverse_max_start_distance_m: float = 0.005

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", tuple(str(s) for s in self.sources))
        object.__setattr__(self, "originals", tuple(str(s) for s in self.originals))
        if int(self.repeats) < 1:
            raise ReplayConfigError(f"replay.repeats must be >= 1, got {self.repeats}")
        if self.mode not in MODES:
            raise ReplayConfigError(f"replay.mode must be one of {MODES}, got {self.mode!r}")
        if self.order not in ORDERS:
            raise ReplayConfigError(f"replay.order must be one of {ORDERS}, got {self.order!r}")
        if int(self.max_trials) < 0:
            raise ReplayConfigError("replay.max_trials must be >= 0")
        if not float(self.max_target_distance_m) > 0:
            raise ReplayConfigError("replay.max_target_distance_m must be positive")
        if self.reset not in RESETS:
            raise ReplayConfigError(f"replay.reset must be one of {RESETS}, got {self.reset!r}")
        if not float(self.reverse_time_scale) >= 1.0:
            raise ReplayConfigError("replay.reverse_time_scale must be >= 1 (never faster "
                                    "than recorded)")
        if not float(self.reverse_max_start_distance_m) > 0:
            raise ReplayConfigError("replay.reverse_max_start_distance_m must be positive")

    @classmethod
    def from_mapping(cls, data: Any) -> "DemoReplayConfig":
        values = dict((data or {}).get("replay") or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ReplayConfigError(f"unknown key(s) under 'replay': {sorted(unknown)}")
        if values.get("sources") is None:
            values.pop("sources", None)
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> "DemoReplayConfig":
        import yaml

        source = Path(path).expanduser()
        if not source.is_file():
            raise ReplayConfigError(f"no replay configuration at {source}")
        with source.open() as handle:
            return cls.from_mapping(yaml.safe_load(handle) or {})


@dataclass(frozen=True)
class RecordedTrial:
    """One recorded trial, reduced to what a replay needs."""

    source_file: str
    trial_name: str
    trial_uuid: str
    taught_reset_flange: Pose
    randomized_start_flange: Pose
    socket_root_exact: Pose
    socket_root_policy: Pose
    start_offset_xyz_rpy: tuple[float, ...]
    socket_policy_offset_xyz_rpy: tuple[float, ...]
    #: Per step: the flange target the recording commanded (absolute mode) and
    #: the normalized action it came from (relative mode).
    flange_targets: np.ndarray
    normalized_actions: np.ndarray
    #: Median recorded control period, seconds.
    control_period_s: float
    #: Per step, the source's policy fields: mean, std and sample ``(M, 6)``,
    #: and the LSTM ``hidden``/``cell`` state into and out of each step
    #: ``(M, layers, hidden)``.
    policy_mean: np.ndarray
    policy_std: np.ndarray
    policy_sample: np.ndarray
    hidden_in: np.ndarray
    cell_in: np.ndarray
    hidden_out: np.ndarray
    cell_out: np.ndarray
    #: For an augmented demo: the augmentation applied, and the original trial.
    #: Its commands (flange_targets, normalized_actions) come from the
    #: augmented file, not the original.
    augmentation: str = ""
    original_file: str = ""
    original_trial: str = ""

    @property
    def steps(self) -> int:
        return len(self.flange_targets)

    @property
    def label(self) -> str:
        return f"{Path(self.source_file).name}/{self.trial_name}"


def _attr_vector(group: h5py.Group, name: str, size: int) -> np.ndarray:
    value = group.attrs.get(name)
    if value is None:
        raise ReplayConfigError(f"{group.name} has no {name!r} attribute")
    if isinstance(value, (bytes, str)):
        value = json.loads(value)
    array = np.asarray(value, np.float64).reshape(-1)
    if array.shape != (size,):
        raise ReplayConfigError(f"{group.name}.{name} has {array.size} values, expected {size}")
    return array


def _dataset(group: h5py.Group, path: str) -> np.ndarray:
    node = group.get(path)
    if not isinstance(node, h5py.Dataset):
        raise ReplayConfigError(f"{group.name} is missing {path!r}")
    return np.asarray(node[:])


def read_trial(path: Path, group: h5py.Group) -> RecordedTrial:
    """Extract a replayable trial; raises :class:`ReplayConfigError` if it is not."""
    valid = _dataset(group, "labels/command_valid").astype(bool)
    targets = _dataset(group, "actions/action/effective_software_flange_target_world_xyzw")
    actions = _dataset(group, "actions/action/effective_software_action_normalized")
    if not len(targets):
        raise ReplayConfigError(f"{group.name} recorded no actions")
    # Only the commanded prefix: a step that never reached the robot ends it.
    invalid = np.flatnonzero(~valid)
    count = int(invalid[0]) if invalid.size else len(valid)
    if count == 0:
        raise ReplayConfigError(f"{group.name} has no commanded step")
    stamps = _dataset(group, "actions/timing/step_start_monotonic_ns").astype(np.int64)
    periods = np.diff(stamps[:count]) * 1e-9
    period = float(np.median(periods)) if periods.size else float("nan")
    return RecordedTrial(
        source_file=str(path),
        trial_name=group.name.rsplit("/", 1)[-1],
        trial_uuid=str(group.attrs.get("trial_uuid", "")),
        taught_reset_flange=Pose.from_vector(
            _attr_vector(group, "taught_reset_flange_pose_world_xyzw", 7)
        ),
        randomized_start_flange=Pose.from_vector(
            _attr_vector(group, "randomized_start_flange_pose_world_xyzw", 7)
        ),
        socket_root_exact=Pose.from_vector(
            _dataset(group, "observations/task/socket_root_exact_world_xyzw")[0]
        ),
        socket_root_policy=Pose.from_vector(
            _dataset(group, "observations/task/socket_root_policy_world_xyzw")[0]
        ),
        start_offset_xyz_rpy=tuple(_attr_vector(group, "start_offset_xyz_rpy", 6)),
        socket_policy_offset_xyz_rpy=tuple(
            _attr_vector(group, "socket_policy_offset_xyz_rpy", 6)
        ),
        flange_targets=np.asarray(targets[:count], np.float64),
        normalized_actions=np.asarray(actions[:count], np.float64),
        control_period_s=period,
        **{
            name: np.asarray(_dataset(group, f"actions/policy/{path}")[:count], np.float32)
            for name, path in (
                ("policy_mean", "mu_raw_normalized"),
                ("policy_std", "std_raw_normalized"),
                ("policy_sample", "sample_raw_normalized"),
                ("hidden_in", "recurrent_hidden_in"),
                ("cell_in", "recurrent_cell_in"),
                ("hidden_out", "recurrent_hidden_out"),
                ("cell_out", "recurrent_cell_out"),
            )
        },
    )


def _index_originals(originals: Sequence[str | Path]) -> dict[str, tuple[Path, str]]:
    """``trial_uuid -> (recording, trial name)`` over the original recordings."""
    index: dict[str, tuple[Path, str]] = {}
    for path in _recordings([o for o in originals if Path(o).expanduser().exists()]):
        try:
            with h5py.File(path, "r") as handle:
                trials = handle.get("trials")
                if not isinstance(trials, h5py.Group):
                    continue
                for name, trial in trials.items():
                    uuid = str(trial.attrs.get("trial_uuid", ""))
                    # Replays get their own uuids, but never index them as originals.
                    if uuid and "replay_source_file" not in trial.attrs:
                        index.setdefault(uuid, (path, name))
        except OSError:
            continue
    return index


def _policy_scales(handle: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    """The recording's ``position_scale`` and ``orientation_scale`` (per unit action)."""
    spec = handle.get("metadata/policy_spec")
    if not isinstance(spec, h5py.Group):
        raise ReplayConfigError(f"{handle.filename} has no metadata/policy_spec")
    # The commanded scale is the checkpoint's times policy.action_scale_multiplier
    # (absent in older recordings, where it was never applied: 1.0).
    recorded = handle.get("metadata/collection_config/policy/action_scale_multiplier")
    multiplier = 1.0 if recorded is None else float(recorded[()])
    return (multiplier * np.asarray(spec["position_scale"][()], np.float64).reshape(3),
            multiplier * np.asarray(spec["orientation_scale"][()], np.float64).reshape(3))


def load_augmented_trials(
    path: Path, originals: Sequence[str | Path], *, max_trials: int = 0
) -> tuple[list[RecordedTrial], list[str]]:
    """Replayable trials for the augmented demos in a ``.pkl`` file."""
    import json
    import pickle
    from dataclasses import replace

    with Path(path).open("rb") as handle:
        transitions = pickle.load(handle)
    episodes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for transition in transitions:
        current.append(transition)
        if bool(transition.get("dones", False)):
            episodes.append(current)
            current = []
    index = _index_originals(originals)
    trials: list[RecordedTrial] = []
    notes: list[str] = []
    cache: dict[tuple[Path, str], RecordedTrial] = {}
    scales: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    copies: dict[tuple[Path, str], int] = {}
    for number, episode in enumerate(episodes):
        infos = episode[0].get("infos") or {}
        uuid = str(infos.get("trial_uuid", ""))
        if uuid not in index:
            notes.append(f"{Path(path).name} demo {number}: original trial {uuid or '?'} "
                         f"not found under {', '.join(map(str, originals))}")
            continue
        key = index[uuid]
        if key not in cache:
            with h5py.File(key[0], "r") as handle:
                cache[key] = read_trial(key[0], handle["trials"][key[1]])
                if key[0] not in scales:
                    scales[key[0]] = _policy_scales(handle)
        original = cache[key]
        steps = min(len(episode), original.steps)
        sources = [t["infos"].get("aug_source") or {} for t in episode[:steps]]
        if not all("effective_action" in s and "flange_pose" in s for s in sources):
            notes.append(f"{Path(path).name} demo {number}: no commanded actions in the "
                         "file (exported by an older version); not replayed")
            continue
        # The commands, from the augmented file: the action actually sent, and
        # the flange target it made from that step's recorded flange pose.
        actions = np.asarray([s["effective_action"] for s in sources], np.float64)
        position_scale, orientation_scale = scales[key[0]]
        targets = np.asarray([
            apply_world_pose_delta(Pose.from_vector(s["flange_pose"]),
                                   a[:3] * position_scale, a[3:] * orientation_scale).as_vector()
            for s, a in zip(sources, actions)
        ])
        mismatch = float(np.max(np.abs(targets[:, :3] - original.flange_targets[:steps, :3])))
        if mismatch > 1e-5:
            notes.append(f"{Path(path).name} demo {number}: its commands differ from the "
                         f"original trial's by up to {mismatch * 1e3:.3f} mm; replaying the "
                         "augmented file's")
        means = np.asarray([s.get("base_mean", original.policy_mean[i])
                            for i, s in enumerate(sources)], np.float32)
        socket = sources[0].get("socket_root_policy")
        copy = copies.get(key, 0)
        copies[key] = copy + 1
        trials.append(replace(
            original,
            source_file=str(path),
            trial_name=f"demo{number:04d}_{key[1]}_copy{copy}",
            flange_targets=targets,
            normalized_actions=actions,
            policy_mean=means,
            policy_std=original.policy_std[:steps],
            policy_sample=original.policy_sample[:steps],
            hidden_in=original.hidden_in[:steps],
            cell_in=original.cell_in[:steps],
            hidden_out=original.hidden_out[:steps],
            cell_out=original.cell_out[:steps],
            socket_root_policy=(Pose.from_vector(socket) if socket is not None
                                else original.socket_root_policy),
            augmentation=json.dumps(infos.get("augmentation", {})),
            original_file=str(key[0]),
            original_trial=key[1],
        ))
        if max_trials and len(trials) >= max_trials:
            break
    return trials, notes


def _recordings(sources: Sequence[str | Path]) -> list[Path]:
    out: list[Path] = []
    for source in sources:
        path = Path(source).expanduser()
        if path.is_dir():
            out.extend(
                sorted(p for p in path.rglob("*.h5") if not p.name.endswith(".partial.h5"))
            )
        elif path.is_file():
            out.append(path)
        else:
            raise ReplayConfigError(f"no such recording or directory: {path}")
    return out


def load_trials(
    sources: Sequence[str | Path], *, successful_only: bool = True, max_trials: int = 0,
    originals: Sequence[str | Path] = (),
) -> tuple[list[RecordedTrial], list[str]]:
    """Replayable trials from ``sources``, and notes on what was skipped.

    ``.pkl`` sources are augmented demo files, matched to their original
    trials among the recordings in ``originals``.
    """
    trials: list[RecordedTrial] = []
    notes: list[str] = []
    pickles = [Path(s).expanduser() for s in sources if str(s).endswith(".pkl")]
    for path in pickles:
        if not path.is_file():
            raise ReplayConfigError(f"no such augmented demo file: {path}")
        remaining = max_trials - len(trials) if max_trials else 0
        found, skipped = load_augmented_trials(path, originals, max_trials=remaining)
        trials.extend(found)
        notes.extend(skipped)
        if max_trials and len(trials) >= max_trials:
            return trials, notes
    for path in _recordings([s for s in sources if not str(s).endswith(".pkl")]):
        try:
            handle = h5py.File(path, "r")
        except OSError as exc:
            notes.append(f"{path.name}: unreadable ({exc})")
            continue
        with handle:
            group = handle.get("trials")
            if not isinstance(group, h5py.Group):
                notes.append(f"{path.name}: no trials group")
                continue
            for name in sorted(group.keys()):
                trial = group[name]
                if not bool(trial.attrs.get("complete", False)):
                    notes.append(f"{path.name}/{name}: incomplete")
                    continue
                if successful_only and not bool(trial.attrs.get("accepted", False)):
                    continue
                try:
                    trials.append(read_trial(path, trial))
                except ReplayConfigError as exc:
                    notes.append(f"{path.name}/{name}: {exc}")
                if max_trials and len(trials) >= max_trials:
                    return trials, notes
    return trials, notes


@dataclass(frozen=True)
class RecordedSample:
    """The fields the collector reads from a policy sample, as recorded."""

    raw_mean: np.ndarray
    raw_std: np.ndarray
    raw_sample: np.ndarray
    recurrent_state_in: np.ndarray
    recurrent_state_out: np.ndarray


def _lstm_vector(hidden: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """``[h, c]`` flattened layer-major, the runtime's recurrent-state layout."""
    return np.concatenate([np.ravel(hidden), np.ravel(cell)]).astype(np.float32)


class RecordedPolicy:
    """Stands in for the base policy during a replay; it runs nothing.

    ``sample_once`` returns the source trial's recorded policy fields for the
    current step (the last step's once the recording is exhausted).
    ``cursor`` gives ``(trial, step)``; ``trial`` is None between replays.
    """

    def __init__(self, cursor: Callable[[], tuple[Optional[RecordedTrial], int]]) -> None:
        self._cursor = cursor

    def reset(self) -> None:
        """Nothing to reset: there is no recurrent state of its own."""

    def sample_once(self, observation: Any) -> RecordedSample:
        trial, step = self._cursor()
        if trial is None:
            raise RuntimeError("no replay in progress")
        k = min(int(step), trial.steps - 1)
        return RecordedSample(
            raw_mean=trial.policy_mean[k],
            raw_std=trial.policy_std[k],
            raw_sample=trial.policy_sample[k],
            recurrent_state_in=_lstm_vector(trial.hidden_in[k], trial.cell_in[k]),
            recurrent_state_out=_lstm_vector(trial.hidden_out[k], trial.cell_out[k]),
        )


@dataclass(frozen=True)
class PlannedReplay:
    index: int
    trial: RecordedTrial
    repeat: int


def plan(trials: Sequence[RecordedTrial], repeats: int, order: str) -> list[PlannedReplay]:
    """Every (trial, repeat) pair, in the order they will run."""
    if order == "grouped":
        pairs = [(t, r) for t in trials for r in range(repeats)]
    else:
        pairs = [(t, r) for r in range(repeats) for t in trials]
    return [PlannedReplay(i, t, r) for i, (t, r) in enumerate(pairs)]


@dataclass(frozen=True)
class ReplayStep:
    """The command for one replayed step."""

    flange_target: Pose
    #: The normalized action that reaches ``flange_target`` from the measured
    #: pose (absolute mode), or the recorded one (relative mode). Unclipped.
    normalized_action: np.ndarray
    #: False once the recording is exhausted and its last target is held.
    recorded: bool


def replay_step(
    trial: RecordedTrial,
    step: int,
    observed_flange: Pose,
    *,
    mode: str,
    position_scale: np.ndarray,
    orientation_scale: np.ndarray,
) -> ReplayStep:
    """The command for ``step`` of a replay of ``trial``.

    Past the recording's end, absolute mode holds the last target and relative
    mode holds the current pose.
    """
    recorded = step < trial.steps
    if mode == "absolute":
        target = Pose.from_vector(trial.flange_targets[min(step, trial.steps - 1)])
        translation, rotation = world_pose_delta(observed_flange, target)
        action = np.concatenate(
            [np.asarray(translation) / position_scale, np.asarray(rotation) / orientation_scale]
        )
        return ReplayStep(target, action, recorded)
    action = trial.normalized_actions[step] if recorded else np.zeros(6)
    target = apply_world_pose_delta(
        observed_flange, action[:3] * position_scale, action[3:] * orientation_scale
    )
    return ReplayStep(target, np.asarray(action, np.float64), recorded)


@dataclass
class ReplayTally:
    """Per-trial outcome counts over a replay session."""

    outcomes: dict[str, list[bool]] = field(default_factory=dict)

    def record(self, trial: RecordedTrial, succeeded: bool) -> None:
        self.outcomes.setdefault(trial.label, []).append(bool(succeeded))

    def summary(self) -> dict[str, Any]:
        per_trial = {
            label: {"successes": sum(r), "replays": len(r), "success_rate": sum(r) / len(r)}
            for label, r in self.outcomes.items()
        }
        total = sum(len(r) for r in self.outcomes.values())
        hits = sum(sum(r) for r in self.outcomes.values())
        return {
            "trials": len(per_trial),
            "replays": total,
            "successes": hits,
            "success_rate": hits / total if total else None,
            "per_trial": per_trial,
        }

    def lines(self) -> list[str]:
        summary = self.summary()
        out = [
            f"{label}: {v['successes']}/{v['replays']}"
            for label, v in summary["per_trial"].items()
        ]
        if summary["replays"]:
            out.append(
                f"overall: {summary['successes']}/{summary['replays']} "
                f"({100.0 * summary['success_rate']:.1f}%) over {summary['trials']} trial(s)"
            )
        return out


def describe_mismatch(trial: RecordedTrial, configured_exact: Pose) -> Optional[str]:
    """A warning when the socket has moved since ``trial`` was recorded."""
    offset = float(np.linalg.norm(trial.socket_root_exact.position - configured_exact.position))
    if offset > 1e-3:
        return (
            f"{trial.label}: the configured socket pose is {offset * 1e3:.1f} mm from "
            "the one it was recorded with; absolute replays aim at the old socket"
        )
    return None


def summary_json(tally: ReplayTally, config: DemoReplayConfig) -> str:
    return json.dumps(
        {"mode": config.mode, "repeats": config.repeats, "reset": config.reset,
         **tally.summary()},
        indent=2,
    )


def _drop_still(path: Sequence[Pose], position_m: float = 5.0e-5,
                orientation_rad: float = 1.0e-3) -> list[Pose]:
    kept: list[Pose] = []
    for pose in path:
        if kept:
            last = kept[-1]
            moved = float(np.linalg.norm(pose.position - last.position))
            dot = abs(float(np.dot(pose.quaternion_xyzw, last.quaternion_xyzw)))
            turned = 2.0 * float(np.arccos(min(1.0, dot)))
            if moved < position_m and turned < orientation_rad:
                continue
        kept.append(pose)
    return kept


def reverse_reset_poses(
    path: Sequence[Pose], current: Pose, max_start_distance_m: float
) -> tuple[Optional[tuple[Pose, ...]], str]:
    """The poses that retrace ``path`` back to its start, or None and why not.

    ``path`` is the flange poses measured during the previous replay, in order.
    The result runs from ``current`` through ``path`` reversed, ending at the
    pose where that replay began. Steps where the arm did not move (e.g. holding
    the last target for the success check) are dropped, so the path is the same
    but no time is spent standing still.
    """
    path = _drop_still(path)
    if len(path) < 2:
        return None, "the previous replay recorded no path"
    distance = float(np.linalg.norm(current.position - path[-1].position))
    if distance > max_start_distance_m:
        return None, (
            f"the flange is {distance * 1e3:.1f} mm from where the previous replay "
            f"ended (limit {max_start_distance_m * 1e3:.1f} mm)"
        )
    return (current, *reversed(tuple(path))), ""


def trial_attrs(item: PlannedReplay, config: DemoReplayConfig) -> Mapping[str, Any]:
    """Trial attributes identifying what a replay attempt replayed."""
    return {
        "replay_source_file": item.trial.source_file,
        "replay_source_trial": item.trial.trial_name,
        "replay_source_trial_uuid": item.trial.trial_uuid,
        "replay_repeat": int(item.repeat),
        "replay_mode": config.mode,
        "replay_recorded_steps": int(item.trial.steps),
        **({"replay_actions_from": "augmented file",
            "replay_augmentation": item.trial.augmentation,
            "replay_original_file": item.trial.original_file,
            "replay_original_trial": item.trial.original_trial}
           if item.trial.original_file else {}),
    }
