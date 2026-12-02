# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

"""Turning a trajectory into RLPD transitions.

Shared by the offline converter and the live actor so both produce identical
transitions. Everything after the first step of the trailing run where the TCP
stays within a threshold of its final position is discarded, so the terminal
reward lands where the arm arrived.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .observation_spec import ResidualObservationSpec, assemble_state

#: TCP position tolerance (metres) for the terminal stationary run.
DEFAULT_STATIONARY_THRESHOLD_M = 0.001

#: ``infos`` key holding what the augmentations need to rebuild a transition:
#: the commanded (post-clip) action and the base policy's inputs and mean.
AUG_SOURCE_KEY = "aug_source"

#: Per-observation source fields, and the record paths they come from.
_SOURCE_RECORD_PATHS = {
    "policy_input": ("policy", "input"),
    "flange_pose": ("robot", "flange_pose_world_xyzw"),
    "socket_root_policy": ("task", "socket_root_policy_world_xyzw"),
    "socket_root_exact": ("task", "socket_root_exact_world_xyzw"),
    "wrench": ("robot", "ext_wrench_tcp"),
}


class EpisodeError(ValueError):
    """Raised when a trajectory cannot be turned into transitions."""


def terminal_run_start(poses: np.ndarray, threshold_m: float) -> int:
    """First index of the trailing run that never leaves ``threshold_m`` of the end.

    Returns 0 when the whole trajectory is stationary, so the caller can reject
    the episode instead of training on a degenerate one.
    """
    if len(poses) == 0:
        raise EpisodeError("cannot analyse an empty pose sequence")
    terminal = poses[-1]
    start = 0
    for index in range(len(poses) - 1, -1, -1):
        if np.any(np.abs(poses[index] - terminal) > threshold_m):
            start = index + 1
            break
    return start


def step_source(
    record: Mapping[str, Any], base_mean: np.ndarray
) -> Optional[dict[str, np.ndarray]]:
    """One observation's augmentation source fields, or None if the record lacks them."""
    out: dict[str, np.ndarray] = {}
    for name, (group, key) in _SOURCE_RECORD_PATHS.items():
        try:
            value = record[group][key]
        except (KeyError, TypeError):
            return None
        dtype = np.float32 if name == "policy_input" else np.float64
        out[name] = np.asarray(value, dtype).reshape(-1)
    out["base_mean"] = np.asarray(base_mean, np.float32).reshape(-1)
    return out


def transition_source(
    observation: Mapping[str, np.ndarray],
    next_observation: Mapping[str, np.ndarray],
    effective_action: np.ndarray,
    *,
    next_mean_carried: bool,
    previous_observation: Optional[Mapping[str, np.ndarray]] = None,
    previous_effective_action: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """The ``infos[AUG_SOURCE_KEY]`` entry of one transition.

    ``effective_action`` is the normalized action actually commanded, after
    composition and clipping. ``next_mean_carried`` marks a terminal
    next_observation whose base mean was copied from the step before. The
    previous step's flange pose and commanded action (the reward terms' action
    rate and acceleration) default to this step's own, i.e. no change.
    """
    effective = np.asarray(effective_action, np.float32).reshape(-1)
    source: dict[str, Any] = {"effective_action": effective}
    for name, value in observation.items():
        source[name] = value
    for name, value in next_observation.items():
        source[f"next_{name}"] = value
    source["next_mean_carried"] = bool(next_mean_carried)
    source["prev_effective_action"] = (
        effective
        if previous_effective_action is None
        else np.asarray(previous_effective_action, np.float32).reshape(-1)
    )
    previous = previous_observation if previous_observation is not None else observation
    if "flange_pose" in previous:
        source["prev_flange_pose"] = previous["flange_pose"]
    return source


def build_transitions(
    *,
    states: Sequence[np.ndarray],
    images: Sequence[Mapping[str, np.ndarray]],
    actions: Sequence[np.ndarray],
    tcp_positions: Sequence[np.ndarray],
    accepted: bool,
    spec: ResidualObservationSpec,
    stationary_threshold_m: float = DEFAULT_STATIONARY_THRESHOLD_M,
    info: Optional[Mapping[str, Any]] = None,
    truncated: Optional[bool] = None,
    sources: Optional[Sequence[Optional[Mapping[str, np.ndarray]]]] = None,
    effective_actions: Optional[Sequence[Optional[np.ndarray]]] = None,
    extra_observations: Optional[Sequence[Mapping[str, np.ndarray]]] = None,
    step_infos: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
) -> list[dict[str, Any]]:
    """Assemble one episode's transitions, with backfill and truncation applied.

    ``states`` and ``images`` hold N observations; ``actions`` holds N-1. Every
    array is already in serl's frame-stack layout: state ``(1, D)``, image
    ``(1, H, W, 3)``.

    ``sources`` (N, from :func:`step_source`) and ``effective_actions`` (N-1)
    are optional; when every entry is present, each transition carries them in
    ``infos[AUG_SOURCE_KEY]``. The last observation's mean is taken as carried
    forward, as the live accumulator records it.

    ``extra_observations`` (N) holds further observation keys, already in
    frame-stack layout (base fine-tuning's actor input). ``step_infos`` (N-1)
    are merged into each transition's ``infos`` (e.g. intervention flags).
    """
    n_actions = len(actions)
    if n_actions == 0:
        raise EpisodeError("episode contains no actions")
    if len(states) != n_actions + 1:
        raise EpisodeError(
            f"expected {n_actions + 1} observations for {n_actions} actions, "
            f"got {len(states)}"
        )
    if len(images) != len(states):
        raise EpisodeError("images and states disagree in length")
    if extra_observations is not None and len(extra_observations) != len(states):
        raise EpisodeError("extra observations and states disagree in length")
    if len(tcp_positions) < n_actions + 1:
        raise EpisodeError(
            f"expected at least {n_actions + 1} TCP poses, got {len(tcp_positions)}"
        )

    poses = np.asarray(tcp_positions[: n_actions + 1], dtype=np.float64)
    run_start = terminal_run_start(poses, stationary_threshold_m)
    if run_start == 0:
        raise EpisodeError(
            f"the whole episode is stationary within {stationary_threshold_m} m; "
            "there is nothing to learn from it"
        )
    keep = min(run_start + 1, n_actions)

    # A timed-out trial is not a terminal state; masking it would bias bootstrapping.
    if truncated is None:
        truncated = not accepted
    if truncated and keep == n_actions:
        # The final next_observation carries a copied base mean; do not bootstrap from it.
        keep -= 1
        if keep == 0:
            raise EpisodeError(
                "truncated episode has no transition with a real terminal "
                "next_observation"
            )

    reward = 1.0 if accepted else 0.0
    extra = dict(info or {})
    with_sources = (
        sources is not None
        and effective_actions is not None
        and len(sources) >= n_actions + 1
        and len(effective_actions) >= n_actions
        and all(s is not None for s in sources[: keep + 1])
        and all(e is not None for e in effective_actions[:keep])
    )
    transitions: list[dict[str, Any]] = []
    for index in range(keep):
        terminal = index == keep - 1
        observation: dict[str, np.ndarray] = {"state": states[index]}
        next_observation: dict[str, np.ndarray] = {"state": states[index + 1]}
        for key in spec.image_keys:
            observation[key] = images[index][key]
            next_observation[key] = images[index + 1][key]
        if extra_observations is not None:
            observation.update(extra_observations[index])
            next_observation.update(extra_observations[index + 1])
        transitions.append(
            {
                "observations": observation,
                "actions": np.asarray(actions[index], np.float32),
                "next_observations": next_observation,
                "rewards": reward if terminal else 0.0,
                # dones marks the episode boundary for the buffer; masks gates
                # bootstrapping.
                "masks": 0.0 if (terminal and not truncated) else 1.0,
                "dones": bool(terminal),
                "infos": {**extra, "data_source": "collected",
                          "succeed": bool(accepted and terminal),
                          "truncated": bool(terminal and truncated),
                          "source_step": int(index),
                          **dict((step_infos[index] if step_infos is not None
                                  and index < len(step_infos) else None) or {})},
            }
        )
        if with_sources:
            transitions[-1]["infos"][AUG_SOURCE_KEY] = transition_source(
                sources[index],
                sources[index + 1],
                effective_actions[index],
                next_mean_carried=index + 1 == n_actions,
                previous_observation=sources[index - 1] if index else None,
                previous_effective_action=effective_actions[index - 1] if index else None,
            )

    # The copied base mean in the terminal next_observation is safe only if masked.
    if not truncated and transitions[-1]["masks"] != 0.0:
        raise EpisodeError("the terminal transition must be masked")
    return transitions


@dataclass
class EpisodeAccumulator:
    """Collects one live episode, step by step, into RLPD transitions.

    Fed the same records the HDF5 writer receives, so the result matches what
    ``demo_export`` reads back from the file.
    """

    spec: ResidualObservationSpec
    stationary_threshold_m: float = DEFAULT_STATIONARY_THRESHOLD_M
    states: list[np.ndarray] = field(default_factory=list)
    images: list[dict[str, np.ndarray]] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    tcp_positions: list[np.ndarray] = field(default_factory=list)
    #: Per observation / per action; see :func:`build_transitions`.
    sources: list[Optional[dict[str, np.ndarray]]] = field(default_factory=list)
    effective_actions: list[Optional[np.ndarray]] = field(default_factory=list)
    #: Per observation, when the spec has keys besides state and images.
    extras: list[dict[str, np.ndarray]] = field(default_factory=list)
    #: Per action: merged into that transition's infos (intervention flags).
    step_infos: list[Optional[dict[str, Any]]] = field(default_factory=list)

    #: Record paths of each state term; must match the HDF5 paths demo_export reads.
    TERM_SOURCES = {
        "flange_pose": ("robot", "flange_pose_world_xyzw"),
        "wrench": ("robot", "ext_wrench_tcp"),
        "socket_pose": ("task", "socket_root_exact_world_xyzw"),
    }

    def reset(self) -> None:
        self.states.clear()
        self.images.clear()
        self.actions.clear()
        self.tcp_positions.clear()
        self.sources.clear()
        self.effective_actions.clear()
        self.extras.clear()
        self.step_infos.clear()

    @property
    def steps(self) -> int:
        return len(self.actions)

    def observe(
        self,
        record: Mapping[str, Any],
        base_mean: np.ndarray,
        *,
        extra: Optional[Mapping[str, np.ndarray]] = None,
    ) -> None:
        """Record one observation.

        ``base_mean`` is the base policy's mean for this step; for the terminal
        observation the caller passes the previous step's mean. ``extra``
        supplies the spec's further observation keys (base fine-tuning's actor
        input), one row each.
        """
        terms: dict[str, np.ndarray] = {}
        for name, _ in self.spec.terms():
            if name == "base_mean":
                terms[name] = np.asarray(base_mean, np.float64).reshape(-1)
                continue
            group, key = self.TERM_SOURCES[name]
            terms[name] = np.asarray(record[group][key], np.float64)
        self.states.append(assemble_state(self.spec, terms))

        frames: dict[str, np.ndarray] = {}
        for key in self.spec.image_keys:
            frames[key] = np.asarray(record["camera"][key]["rgb"])[None, ...]
        self.images.append(frames)

        self.tcp_positions.append(
            np.asarray(record["robot"]["tcp_pose_world_xyzw"], np.float64)[:3]
        )
        self.sources.append(step_source(record, base_mean))
        wanted = getattr(self.spec, "extra_observations", None)
        if wanted is not None:
            rows = dict(extra or {})
            missing = set(wanted()) - set(rows)
            if missing:
                raise EpisodeError(f"missing observation(s) {sorted(missing)}")
            self.extras.append(
                {key: np.asarray(rows[key], np.float32).reshape(1, -1) for key in wanted()}
            )

    def drop_last_observation(self) -> None:
        """Forget the most recent observation, e.g. one whose action was unusable."""
        for sequence in (self.states, self.images, self.tcp_positions, self.sources, self.extras):
            if sequence:
                sequence.pop()

    def act(
        self,
        action: np.ndarray,
        effective: Optional[np.ndarray] = None,
        info: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Record the realized residual for the step just taken.

        ``effective`` is the composed, clipped action that was commanded.
        """
        self.actions.append(np.asarray(action, np.float32).reshape(-1))
        self.effective_actions.append(
            None if effective is None else np.asarray(effective, np.float32).reshape(-1)
        )
        self.step_infos.append(dict(info) if info else None)

    def _close(self) -> None:
        if len(self.states) == len(self.actions):
            # No terminal observation: drop the unpaired last action.
            self.actions = self.actions[:-1]
            self.effective_actions = self.effective_actions[:-1]
            self.step_infos = self.step_infos[:-1]

    def finish(
        self, *, accepted: bool, info: Optional[Mapping[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Close the episode and return its transitions.

        Raises :class:`EpisodeError` if the episode is too short or entirely
        stationary.
        """
        self._close()
        return self._build(0, len(self.actions), accepted=accepted, info=info)

    def _build(
        self, first: int, last: int, *, accepted: bool, info: Optional[Mapping[str, Any]],
        truncated: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        """Transitions for actions ``[first, last)`` and observations ``[first, last]``."""
        return build_transitions(
            states=self.states[first:last + 1],
            images=self.images[first:last + 1],
            actions=self.actions[first:last],
            tcp_positions=self.tcp_positions[first:last + 1],
            accepted=accepted,
            spec=self.spec,
            stationary_threshold_m=self.stationary_threshold_m,
            info=info,
            truncated=truncated,
            sources=self.sources[first:last + 1],
            effective_actions=self.effective_actions[first:last],
            extra_observations=self.extras[first:last + 1] or None,
            step_infos=self.step_infos[first:last],
        )

    def finish_segments(
        self,
        *,
        accepted: bool,
        flag: Optional[str] = None,
        exclude: Optional[Callable[[Optional[Mapping[str, Any]]], bool]] = None,
        info: Optional[Mapping[str, Any]] = None,
    ) -> list[list[dict[str, Any]]]:
        """Close the episode, leaving out every action whose step info sets
        ``flag`` (or for which ``exclude(step_info)`` is true).

        Returns the runs of kept actions as separate episodes: all but the
        last are truncated (no terminal reward, bootstrapped), the last ends
        with ``accepted``. Runs too short or too static to use are skipped.
        """
        if (flag is None) == (exclude is None):
            raise ValueError("give exactly one of flag and exclude")
        if exclude is None:
            exclude = lambda step: bool((step or {}).get(flag, False))  # noqa: E731
        self._close()
        runs: list[tuple[int, int]] = []
        start: Optional[int] = None
        for index, step in enumerate(self.step_infos):
            flagged = bool(exclude(step))
            if flagged and start is not None:
                runs.append((start, index))
                start = None
            elif not flagged and start is None:
                start = index
        if start is not None:
            runs.append((start, len(self.actions)))
        episodes: list[list[dict[str, Any]]] = []
        for number, (first, last) in enumerate(runs):
            final = number == len(runs) - 1 and last == len(self.actions)
            try:
                episodes.append(self._build(
                    first, last,
                    accepted=accepted if final else False,
                    info={**dict(info or {}), "segment": number},
                    truncated=None if final else True,
                ))
            except EpisodeError:
                continue
        return episodes
