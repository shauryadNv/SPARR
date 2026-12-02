"""The agent method: plan from successful trajectories, act, observe, replan.

After the usual pause and lift, a **planner** is asked for waypoints. It is
given the situation (why the intervention started, where the tip is, the
contact force, its earlier attempts and how they ended) and a summary of the
library's successful trajectories (where they touched down, from what height
they approached, example paths). Its plan is validated against hard limits
and executed with the insertion stall guard; when an attempt fails, the plug
is lifted clear and the planner is asked again with the outcome, up to
``agent.max_plans`` plans.

Coordinates in plans are millimetres in the socket frame relative to the hole:
``x_mm, y_mm`` from the hole centre, ``height_mm`` above a seated tip.

Planners (``interventions.agent.backend``):

``heuristic``           local and deterministic: the hole centre first, then a
                        widening search around it (a sunflower spiral).
``claude``              Claude, via the Anthropic API. Opt-in: the request
                        (numbers only -- poses, forces, the library summary;
                        no images) leaves this machine. Needs the ``anthropic``
                        package and credentials (ANTHROPIC_API_KEY, or
                        ``ant auth login``).
``python:module:func``  ``func(request: PlanRequest) -> dict`` in the plan schema.

A planner runs in a worker thread; the arm holds still meanwhile (phase
``plan``). A planner that fails, times out or returns an invalid plan is
replaced by the heuristic for that attempt, and the reason is logged.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .config import AgentConfig, InterventionConfig, InterventionError
from .control import Feedback, Scales, Segment, SegmentFailed
from .detectors import load_callable
from .methods import HoleFrame, Method, Plan, RecoveryRequest, hole_frame

#: The plan a planner returns (also the structured-output schema sent to Claude).
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "give_up": {"type": "boolean"},
        "waypoints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "x_mm": {"type": "number"},
                    "y_mm": {"type": "number"},
                    "height_mm": {"type": "number"},
                    "kind": {"type": "string", "enum": ["move", "insert"]},
                    "speed": {"type": "number"},
                },
                "required": ["x_mm", "y_mm", "height_mm", "kind", "speed"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["rationale", "give_up", "waypoints"],
    "additionalProperties": False,
}

_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
#: A lateral move longer than this is made at the higher of its two heights.
_LATERAL_FIRST_M = 0.001


class PlanError(ValueError):
    """A plan that cannot be used, or a planner that could not produce one."""


@dataclass(frozen=True)
class PlanRequest:
    """What a planner is told (all lengths in mm, socket frame, relative to the hole)."""

    attempt: int
    max_attempts: int
    reason: str
    tip_mm: tuple[float, float, float]
    force_n: tuple[float, float, float]
    previous: tuple[dict, ...]
    library: dict
    limits: dict

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlannedWaypoint:
    relative_m: np.ndarray
    kind: str
    speed: float


def validate_plan(plan: Mapping[str, Any], limits: Mapping[str, float]
                  ) -> tuple[list[PlannedWaypoint], bool]:
    """Check a plan against the hard limits. Returns (waypoints, give_up)."""
    if not isinstance(plan, Mapping):
        raise PlanError(f"a plan must be an object, got {type(plan).__name__}")
    give_up = bool(plan.get("give_up", False))
    raw = plan.get("waypoints")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise PlanError("a plan needs a list of waypoints")
    if not raw and not give_up:
        raise PlanError("the plan has no waypoints")
    if len(raw) > int(limits["max_waypoints"]):
        raise PlanError(f"{len(raw)} waypoints; at most {int(limits['max_waypoints'])}")
    out = []
    for number, item in enumerate(raw, 1):
        try:
            x, y, h = (float(item[k]) for k in ("x_mm", "y_mm", "height_mm"))
            kind, speed = str(item["kind"]), float(item["speed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PlanError(f"waypoint {number} is malformed: {exc}") from exc
        if not all(math.isfinite(v) for v in (x, y, h, speed)):
            raise PlanError(f"waypoint {number} is not finite")
        if kind not in {"move", "insert"}:
            raise PlanError(f"waypoint {number}: kind must be move or insert")
        if not 0.0 < speed <= 1.0:
            raise PlanError(f"waypoint {number}: speed must be in (0, 1]")
        if math.hypot(x, y) > float(limits["max_offset_mm"]) + 1e-9:
            raise PlanError(f"waypoint {number} is {math.hypot(x, y):.1f} mm from the hole "
                            f"centre; at most {limits['max_offset_mm']} mm")
        if not float(limits["min_height_mm"]) - 1e-9 <= h <= float(limits["max_height_mm"]) + 1e-9:
            raise PlanError(f"waypoint {number}: height {h:.1f} mm outside "
                            f"[{limits['min_height_mm']}, {limits['max_height_mm']}] mm")
        out.append(PlannedWaypoint(np.array([x, y, h]) * 1e-3, kind, speed))
    return out, give_up


class HeuristicPlanner:
    """Hole centre first, then a widening sunflower-spiral search around it."""

    name = "heuristic"

    def __init__(self, config: InterventionConfig) -> None:
        self._step_mm = config.agent.search_step_m * 1e3
        self._max_mm = config.agent.max_offset_m * 1e3
        self._clearance_mm = config.approach_clearance_m * 1e3
        self._depth_mm = config.insert_depth_margin_m * 1e3

    def __call__(self, request: PlanRequest) -> dict[str, Any]:
        k = request.attempt - 1
        radius = min(self._step_mm * math.sqrt(k), self._max_mm)
        x, y = radius * math.cos(k * _GOLDEN_ANGLE), radius * math.sin(k * _GOLDEN_ANGLE)
        library = request.library
        approach = float(library.get("approach_mm", [0.0, 0.0, 8.0])[2])
        contact = float(library.get("first_contact_mm", [0.0, 0.0, approach])[2])
        approach = min(max(approach, contact + self._clearance_mm),
                       float(request.limits["max_height_mm"]) - self._clearance_mm)
        where = f"offset ({x:.1f}, {y:.1f}) mm from" if k else "at"
        return {
            "rationale": f"attempt {k + 1}: {where} the hole centre, approach "
                         f"{approach:.1f} mm above the seat, then insert",
            "give_up": False,
            "waypoints": [
                {"x_mm": x, "y_mm": y, "height_mm": approach + self._clearance_mm,
                 "kind": "move", "speed": 1.0},
                {"x_mm": x, "y_mm": y, "height_mm": approach, "kind": "move", "speed": 1.0},
                {"x_mm": x, "y_mm": y, "height_mm": -self._depth_mm, "kind": "insert",
                 "speed": 1.0},
            ],
        }


CLAUDE_SYSTEM = """\
You plan recovery motions for a robot arm inserting a DisplayPort plug into a socket. \
The arm's learned insertion policy has failed or is about to fail; your plan takes over \
and should finish the insertion.

Coordinates are millimetres in the socket frame, relative to the hole: x_mm and y_mm are \
lateral offsets from the estimated hole centre, height_mm is the tool tip's height above \
where a fully seated plug's tip sits (0 = seated, positive = above). A plug resting at \
about the rim height (given in the library summary) is on the rim, not in the hole.

You are given: why the intervention started; the tip position and contact force now; \
your earlier attempts in this intervention and how each ended; and statistics and \
example paths of successful insertions from training runs (where they touched down, \
from what height they approached, how long insertion took).

The robot visits your waypoints in order, in straight lines. kind "move" travels in free \
space; kind "insert" moves with a stall guard: if the plug stops going deeper while in \
contact, the attempt ends and you are asked again with the outcome. speed is a fraction \
of the maximum. The arm is already lifted clear when your plan starts, and lateral moves \
are made at the higher of their two heights automatically. Stay within the limits; a \
plan outside them is rejected.

A typical plan: move above the target point, descend to the approach height, then \
insert to slightly below 0. If earlier attempts stalled on the rim, the hole-centre \
estimate is likely off: choose a different lateral offset, informed by where those \
attempts stalled and by how widely successful touchdowns spread. Set give_up when more \
attempts are unlikely to help."""


class ClaudePlanner:
    """Plans with Claude (structured output in :data:`PLAN_SCHEMA`)."""

    name = "claude"

    def __init__(self, agent: AgentConfig, client: Any = None) -> None:
        self._agent = agent
        self._client = client
        if client is None:
            try:
                import anthropic  # noqa: F401
            except ImportError as exc:
                raise InterventionError(
                    "interventions.agent.backend 'claude' needs the anthropic package "
                    "(pip install anthropic) and credentials (ANTHROPIC_API_KEY, or "
                    "'ant auth login')"
                ) from exc

    def _connect(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(timeout=self._agent.plan_timeout_s, max_retries=1)
        return self._client

    def __call__(self, request: PlanRequest) -> dict[str, Any]:
        import importlib

        try:
            anthropic = importlib.import_module("anthropic")
        except ImportError:
            anthropic = None
        try:
            response = self._connect().beta.messages.create(
                model=self._agent.model,
                max_tokens=self._agent.max_tokens,
                # A declined request is retried on Anthropic's recommended fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=CLAUDE_SYSTEM,
                output_config={"effort": self._agent.effort,
                               "format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
                messages=[{"role": "user",
                           "content": json.dumps(request.as_dict(), sort_keys=True)}],
            )
        except Exception as exc:  # noqa: BLE001 - classified below, never raised raw
            raise PlanError(_api_error(anthropic, exc)) from exc
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise PlanError(f"the request was declined ({getattr(details, 'category', None)})")
        if response.stop_reason == "max_tokens":
            raise PlanError("the plan was cut off at max_tokens")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise PlanError("the response had no plan")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise PlanError(f"the plan is not valid JSON: {exc}") from exc


def _api_error(anthropic: Any, exc: Exception) -> str:
    """A short, actionable description of an Anthropic API failure."""
    if anthropic is not None:
        if isinstance(exc, anthropic.AuthenticationError):
            return "Anthropic API authentication failed (set ANTHROPIC_API_KEY or 'ant auth login')"
        if isinstance(exc, anthropic.PermissionDeniedError):
            return "the API key may not use this model"
        if isinstance(exc, anthropic.NotFoundError):
            return "unknown model (check interventions.agent.model)"
        if isinstance(exc, anthropic.RateLimitError):
            return "rate limited by the Anthropic API"
        if isinstance(exc, anthropic.APITimeoutError):
            return "the Anthropic API timed out"
        if isinstance(exc, anthropic.APIStatusError):
            return f"Anthropic API error {exc.status_code}"
        if isinstance(exc, anthropic.APIConnectionError):
            return "cannot reach the Anthropic API"
    return f"{type(exc).__name__}: {exc}"


def make_planner(config: InterventionConfig) -> Callable[[PlanRequest], Mapping[str, Any]]:
    backend = config.agent.backend
    if backend == "heuristic":
        return HeuristicPlanner(config)
    if backend == "claude":
        return ClaudePlanner(config.agent)
    return load_callable(backend)


class AwaitPlan(Segment):
    """Hold while a plan is computed, then run the segments it expands into."""

    def __init__(self, future: Future, *, fallback: Callable[[str], Mapping[str, Any]],
                 expand: Callable[[Mapping[str, Any], Any, str], list[Segment]],
                 timeout_ticks: int) -> None:
        self._future = future
        self._fallback = fallback
        self._expand = expand
        self._timeout = int(timeout_ticks)
        self._waited = 0
        self.children: Optional[list[Segment]] = None
        self._child = 0

    @property
    def phase(self) -> str:  # type: ignore[override]
        if self.children is None:
            return "plan"
        if self._child < len(self.children):
            return self.children[self._child].phase
        return "move"

    def _resolve(self, observed: Any) -> None:
        try:
            if not self._future.done():
                raise PlanError(f"no plan within {self._timeout} ticks")
            self.children = self._expand(self._future.result(), observed, "planner")
            return
        except SegmentFailed:
            raise
        except Exception as exc:  # noqa: BLE001 - any planner failure falls back
            self._future.cancel()
            source = f"heuristic (planner failed: {exc})"
        try:
            self.children = self._expand(self._fallback(source), observed, source)
        except PlanError as exc:
            raise SegmentFailed(f"no usable plan: {exc}") from exc

    def step(self, observed: Any, feedback: Feedback, scales: Scales) -> Optional[np.ndarray]:
        if self.children is None:
            if not self._future.done() and self._waited < self._timeout:
                self._waited += 1
                self.finished = False
                return np.zeros(6)
            self._resolve(observed)
        while self._child < len(self.children):
            child = self.children[self._child]
            action = child.step(observed, feedback, scales)
            if action is None:
                self._child += 1
                continue
            if child.finished:
                self._child += 1
            self.finished = self._child >= len(self.children)
            return action
        return None

    def describe(self) -> str:
        return "waiting for a plan" if self.children is None else f"plan ({len(self.children)})"


@dataclass
class _Attempts:
    """One intervention's planning history (also its log detail)."""

    request: RecoveryRequest
    hole: HoleFrame
    limits: dict
    library: dict
    history: list[dict] = field(default_factory=list)
    #: Plans asked for (each counts toward max_plans, usable or not).
    requests: int = 0
    gave_up: bool = False

    def situation(self, observed: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
        tip = tuple(round(float(v) * 1e3, 2) for v in self.hole.relative(observed))
        trace = self.request.trace
        force = tuple(round(float(v), 1) for v in (trace.force[-1] if trace is not None
                                                   and trace.force else np.zeros(3)))
        return tip, force


class AgentMethod(Method):
    name = "agent"
    completes = True

    def __init__(self, config: InterventionConfig, tools: Any, library: Any,
                 planner: Optional[Callable[[PlanRequest], Mapping[str, Any]]] = None) -> None:
        super().__init__(config, tools, library)
        self.planner = planner or make_planner(config)
        self.heuristic = HeuristicPlanner(config)
        local = isinstance(self.planner, HeuristicPlanner)
        self._pool = None if local else ThreadPoolExecutor(1, thread_name_prefix="sparr-agent")

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def plan(self, request: RecoveryRequest) -> Plan:
        hole, template = hole_frame(self.library, self.config, request)
        agent = self.config.agent
        approach_mm = max(float(template.approach[2]), float(template.contact[2])) * 1e3
        limits = {
            "max_offset_mm": round(agent.max_offset_m * 1e3, 3),
            "min_height_mm": round(-self.config.insert_depth_margin_m * 1e3, 3),
            "max_height_mm": round(approach_mm + self.config.retract_m * 1e3, 3),
            "max_waypoints": agent.max_waypoints,
        }
        library = self.library.summary_for_planner(
            request.calibration, lead_steps=self.config.lead_steps,
            trajectories=agent.trajectories)
        attempts = _Attempts(request=request, hole=hole, limits=limits, library=library)
        # Asked now, so the planner works while the arm pauses and lifts.
        segments = (self.tools.pause() + self.tools.lift(request, request.flange)
                    + [self._await(attempts, request.flange, request.reason)]
                    + self.tools.settle())
        return Plan(segments, f"agent ({getattr(self.planner, 'name', agent.backend)})",
                    on_failure=self._on_failure(attempts),
                    max_steps=self.config.max_steps * agent.max_plans,
                    detail={"plans": attempts.history})

    def _await(self, attempts: _Attempts, observed: Any, reason: str) -> AwaitPlan:
        tip, force = attempts.situation(observed)
        attempts.requests += 1
        request = PlanRequest(
            attempt=attempts.requests, max_attempts=self.config.agent.max_plans, reason=reason,
            tip_mm=tip, force_n=force, previous=tuple(dict(h) for h in attempts.history),
            library=attempts.library, limits=attempts.limits)
        if self._pool is None:
            future: Future = Future()
            try:
                future.set_result(self.planner(request))
            except Exception as exc:  # noqa: BLE001 - falls back like a remote planner
                future.set_exception(exc)
        else:
            future = self._pool.submit(self.planner, request)
        timeout = int(math.ceil(self.config.agent.plan_timeout_s
                                * attempts.request.control_rate_hz))
        return AwaitPlan(
            future,
            fallback=lambda source: self.heuristic(request),
            expand=lambda plan, at, source: self._segments(attempts, request, plan, at, source),
            timeout_ticks=timeout)

    def _segments(self, attempts: _Attempts, request: PlanRequest, plan: Mapping[str, Any],
                  observed: Any, source: str) -> list[Segment]:
        waypoints, give_up = validate_plan(plan, attempts.limits)
        attempts.history.append({
            "attempt": request.attempt, "source": source,
            "rationale": str(plan.get("rationale", ""))[:500],
            "waypoints": [{"mm": [round(float(v) * 1e3, 2) for v in w.relative_m],
                           "kind": w.kind, "speed": w.speed} for w in waypoints],
            "outcome": None,
        })
        if give_up:
            attempts.gave_up = True
            raise SegmentFailed("the planner gave up")
        cursor = attempts.hole.relative(observed)
        out: list[Segment] = []
        for waypoint in waypoints:
            target = waypoint.relative_m
            if (np.linalg.norm(target[:2] - cursor[:2]) > _LATERAL_FIRST_M
                    and target[2] < cursor[2]):
                out.append(self.tools.move(attempts.hole.flange([*target[:2], cursor[2]]),
                                           limit=self.tools.limit))
            pose = attempts.hole.flange(target)
            if waypoint.kind == "insert":
                out.append(self.tools.insert(pose, limit=waypoint.speed * self.tools.insert_limit))
            else:
                out.append(self.tools.move(pose, limit=waypoint.speed * self.tools.limit))
            cursor = target
        return out

    def _on_failure(self, attempts: _Attempts) -> Callable[[str, Any], list[Segment]]:
        def handle(reason: str, observed: Any) -> list[Segment]:
            tip, force = attempts.situation(observed)
            if attempts.history and attempts.history[-1]["outcome"] is None:
                attempts.history[-1].update(outcome=reason, tip_mm=tip, force_n=force)
            if attempts.gave_up or attempts.requests >= self.config.agent.max_plans:
                return self.tools.lift(attempts.request, observed) + self.tools.settle()
            lifted = self.tools.lift(attempts.request, observed,
                                     height=self.config.approach_clearance_m)
            return lifted + [self._await(attempts, observed, reason)] + self.tools.settle()
        return handle
