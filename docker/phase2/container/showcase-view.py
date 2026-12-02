#!/usr/bin/env python3
"""Live window for eval and showcase: wrist cameras, actions, force/torque and trial outcomes.

Subscribes only (cameras, robot state, the collector's diagnostics and the
per-step action trace that `session.sh eval` and `session.sh showcase`
publish), so it can be started and stopped at any time without touching the
session. The trace carries each trial's start offset and socket noise, so the
readout works for randomized eval draws as well as a showcase's fixed list.

Usage:

    docker/phase2/session.sh showcase-view [--first-attempt N]

Each finished trial's outcome comes from the session's accepted-success count.
Press q or Esc to quit; f toggles fullscreen.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    sys.exit("OpenCV is not available; run this inside the Phase 2 image")

try:
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from flexiv_msgs.msg import RobotStates
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float64MultiArray
except ImportError:  # pragma: no cover
    sys.exit("ROS messages unavailable; run this inside the Phase 2 image")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "sparr_phase1_collection"))
from sparr_phase1_collection.configuration import CollectionConfig  # noqa: E402

ACTION_TRACE_TOPIC = "/sparr/phase2/action_trace"
WINDOW = "SPARR live"
W, H = 1600, 900
CAM_W, CAM_H = 640, 362
PLOT_H = (H - CAM_H) // 2
# Tall layout (--tall, or t), for a window about as tall as it is wide, e.g.
# half of a 16:9 screen: cameras side by side, an info strip, then the plots
# full width. Text, lines and margins grow with the picture's width (designed
# at TALL_BASE_W pixels wide); the window scales the picture to its own size.
TALL_SIZE = (1536, 1592)
TALL_BASE_W = 640
TALL_CAM_FRAC = 0.30   # of the height: cameras
TALL_INFO_FRAC = 0.17  # of the height: the info strip
#: UI scale for text, lines and margins: 1 in the wide layout.
U = 1.0
AXES = ("dx", "dy", "dz", "rx", "ry", "rz")
# BGR
BASE_C = (180, 119, 31)
RESID_C = (14, 127, 255)
EXEC_C = (44, 160, 44)
XYZ_C = ((40, 39, 214), (44, 160, 44), (180, 119, 31))
INK = (30, 30, 30)
MUTED = (110, 110, 110)
GRID = (225, 225, 225)
BG = (250, 250, 250)
OK_C = (60, 160, 40)
FAIL_C = (40, 50, 210)
ACTIVE = {"running", "holding"}
TERMINAL = {"succeeded", "timed_out", "rejected", "aborted"}
STEP_S = 1.0 / 15.0  # nominal control period, for the time axis of the action plots


def _to_bgr(msg: Image) -> np.ndarray:
    encoding = (msg.encoding or "").lower()
    buffer = np.frombuffer(msg.data, dtype=np.uint8)
    if encoding in ("rgb8", "bgr8"):
        frame = buffer.reshape(msg.height, msg.width, 3)
        return frame[..., ::-1] if encoding == "rgb8" else frame
    if encoding in ("rgba8", "bgra8"):
        frame = buffer.reshape(msg.height, msg.width, 4)[..., :3]
        return frame[..., ::-1] if encoding == "rgba8" else frame
    if encoding == "mono8":
        return cv2.cvtColor(buffer.reshape(msg.height, msg.width), cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported encoding {msg.encoding!r}")


def _u(v: float) -> int:
    """A size in layout pixels, at the current UI scale."""
    return int(round(v * U))


def _thick(t: int) -> int:
    return max(1, int(round(t * U)))


def _text(img, text, org, scale=0.5, color=INK, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale * U, color, _thick(thick), cv2.LINE_AA)


def _text_w(text, scale, thick=1) -> tuple[int, int]:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale * U, _thick(thick))
    return w, h


def _ints(parser, flag: str, value: str | None, count: int):
    if not value:
        return None
    try:
        out = tuple(int(v) for v in value.split(","))
        if len(out) != count:
            raise ValueError
    except ValueError:
        parser.error(f"{flag} needs {count} comma-separated pixel values, got {value!r}")
    return out


class Showcase(Node):
    def __init__(self, cameras, state_topic: str, diagnostics_topic: str,
                 conditions: list[dict], first_attempt: int):
        super().__init__("sparr_showcase_view")
        self._lock = threading.Lock()
        self._conditions = conditions
        self._first = first_attempt
        self._frames: dict[str, np.ndarray] = {}
        self._names = [name for name, _ in cameras]
        fast = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                          reliability=ReliabilityPolicy.BEST_EFFORT)
        for name, camera in cameras:
            self.create_subscription(Image, camera.image_topic,
                                     lambda m, n=name: self._on_image(n, m), fast)
        self.create_subscription(RobotStates, state_topic, self._on_state, fast)
        self.create_subscription(DiagnosticArray, diagnostics_topic, self._on_diag, 10)
        self.create_subscription(Float64MultiArray, ACTION_TRACE_TOPIC, self._on_trace, 50)
        self._wrench = np.zeros(6)
        self._diag: dict[str, str] = {}
        #: Actions of the trial on screen: attempt index and rows of [base, residual, executed].
        self._trace_attempt: int | None = None
        self._trace: list[np.ndarray] = []
        #: The latest trial's (attempt, start offset, socket noise), from the trace.
        self._offsets: tuple[int, np.ndarray, np.ndarray] | None = None
        #: Force/torque since that trial's rollout began: (t, wrench).
        self._ft: collections.deque = collections.deque(maxlen=4000)
        self._rollout_t0: float | None = None
        self._ended_t: float | None = None
        self._last_state = ""
        self._last_counts: tuple[int, int] | None = None
        self._last_result: str | None = None
        self._last_result_attempt: int | None = None

    # -- callbacks -------------------------------------------------------
    def _on_image(self, name: str, msg: Image) -> None:
        try:
            frame = _to_bgr(msg)
        except Exception:  # noqa: BLE001 - a bad frame must not kill the view
            return
        with self._lock:
            self._frames[name] = frame

    def _on_state(self, msg) -> None:
        wrench = getattr(msg, "ext_wrench_in_world", None)
        if wrench is None:
            return
        wrench = getattr(wrench, "wrench", wrench)
        f, t = wrench.force, wrench.torque
        with self._lock:
            self._wrench = np.array([f.x, f.y, f.z, t.x, t.y, t.z], float)

    def _on_diag(self, msg: DiagnosticArray) -> None:
        for status in msg.status:
            if status.name == "sparr_phase1_collection":
                with self._lock:
                    self._diag = {kv.key: kv.value for kv in status.values}

    def _on_trace(self, msg: Float64MultiArray) -> None:
        data = np.asarray(msg.data, float)
        if data.size not in (19, 31):  # 19: before the offsets were added
            return
        attempt = int(data[0])
        with self._lock:
            if attempt != self._trace_attempt:
                self._trace_attempt = attempt
                self._trace = []
            self._trace.append(data[1:19].reshape(3, 6))
            if data.size == 31 and data[19:].any():
                self._offsets = (attempt, data[19:25].copy(), data[25:31].copy())

    # -- state -----------------------------------------------------------
    def tick(self) -> dict:
        """Sample force/torque and track trial boundaries; returns a snapshot."""
        now = time.monotonic()
        with self._lock:
            diag = dict(self._diag)
            wrench = self._wrench.copy()
            frames = dict(self._frames)
            trace = np.array(self._trace) if self._trace else np.zeros((0, 3, 6))
            trace_attempt = self._trace_attempt
            offsets = self._offsets
        state = diag.get("trial_state", "")
        if state in ACTIVE and self._last_state not in ACTIVE:
            self._rollout_t0 = now
            self._ended_t = None
            self._ft.clear()
        if state not in ACTIVE and self._last_state in ACTIVE:
            self._ended_t = now
        if state in ACTIVE and self._rollout_t0 is not None:
            self._ft.append((now - self._rollout_t0, wrench))
        self._last_state = state

        attempt = int(diag.get("attempt_index", self._first) or self._first)
        successes = int(diag.get("accepted_successes", 0) or 0)
        finished = max(0, attempt - self._first)
        if self._last_counts is not None and finished > self._last_counts[1]:
            self._last_result = "SUCCESS" if successes > self._last_counts[0] else "FAIL"
            self._last_result_attempt = attempt - 1
        if diag:
            self._last_counts = (successes, finished)
        return dict(diag=diag, state=state, attempt=attempt, successes=successes,
                    finished=finished, frames=frames, trace=trace,
                    trace_attempt=trace_attempt, offsets=offsets, now=now)

    # -- drawing ---------------------------------------------------------
    def compose(self, snap: dict, size: tuple[int, int] | None = None) -> np.ndarray:
        """The window's picture; ``size`` (w, h) draws the tall layout at that size."""
        global U
        if size is not None:
            U = size[0] / TALL_BASE_W
            return self._compose_tall(snap, *size)
        U = 1.0
        canvas = np.full((H, W, 3), 255, np.uint8)
        for k, name in enumerate(self._names[:2]):
            self._camera(canvas, snap["frames"].get(name), name, k * CAM_W, 0, CAM_W, CAM_H)
        self._info(canvas, snap, 2 * CAM_W)
        self._actions(canvas, snap, 0, CAM_H, 320, PLOT_H)
        ft = list(self._ft)
        self._ft_plot(canvas, ft, 0, "force world (N)", ("Fx", "Fy", "Fz"), 960, CAM_H, W - 960, PLOT_H)
        self._ft_plot(canvas, ft, 3, "torque world (Nm)", ("Tx", "Ty", "Tz"), 960, CAM_H + PLOT_H,
                      W - 960, PLOT_H)
        return canvas

    def _compose_tall(self, snap: dict, w: int, h: int) -> np.ndarray:
        canvas = np.full((h, w, 3), 255, np.uint8)
        cam_w = w // 2
        cam_h = min(int(h * TALL_CAM_FRAC), cam_w * 9 // 16 + _u(40))
        info_h = int(h * TALL_INFO_FRAC)
        plot_h = (h - cam_h - info_h) // 3  # actions (2 rows), force; no torque
        for k, name in enumerate(self._names[:2]):
            self._camera(canvas, snap["frames"].get(name), name, k * cam_w, 0, cam_w, cam_h)
        self._info_strip(canvas, snap, cam_h, w, info_h)
        y = cam_h + info_h
        self._actions(canvas, snap, 0, y, w // 3, plot_h)
        ft = list(self._ft)
        y += 2 * plot_h
        self._ft_plot(canvas, ft, 0, "force world (N)", ("Fx", "Fy", "Fz"), 0, y, w, h - y)
        return canvas

    def _camera(self, canvas, frame, name, x0, y0, w, h):
        if frame is None:
            panel = np.full((h, w, 3), 40, np.uint8)
            _text(panel, f"{name}: waiting for frames...", (_u(20), h // 2), 0.6, (220, 220, 220))
        else:
            # keep the camera's aspect: fit inside the panel, on black
            fh, fw = frame.shape[:2]
            scale = min(w / fw, h / fh)
            iw, ih = max(1, int(fw * scale)), max(1, int(fh * scale))
            panel = np.zeros((h, w, 3), np.uint8)
            x, y = (w - iw) // 2, (h - ih) // 2
            panel[y:y + ih, x:x + iw] = cv2.resize(
                frame, (iw, ih), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        cv2.rectangle(panel, (0, 0), (_u(110), _u(26)), (20, 20, 20), -1)
        _text(panel, name, (_u(8), _u(18)), 0.55, (255, 255, 255))
        canvas[y0:y0 + h, x0:x0 + w] = panel

    def _readout(self, snap):
        """(trial label, start offset mm, socket noise mm or None, state line)."""
        attempt = snap["attempt"]
        # This trial's offsets: from the trace once its rollout publishes, else
        # from the conditions file (known before the rollout starts).
        start = noise = None
        offsets = snap["offsets"]
        if offsets is not None and offsets[0] == attempt:
            start, noise = offsets[1][:2] * 1e3, offsets[2][:2] * 1e3
        elif self._conditions:
            c = self._conditions[attempt % len(self._conditions)]
            start = np.asarray(c["start_offset_xyz_rpy"], float)[:2] * 1e3
            noise = np.asarray(c["socket_policy_offset_xyz_rpy"], float)[:2] * 1e3
        state = (snap["state"] or "waiting for collector").upper()
        if snap["state"] in ACTIVE and self._rollout_t0 is not None:
            state = f"{state}   t = {snap['now'] - self._rollout_t0:4.1f} s"
        return f"TRIAL {attempt - self._first + 1}", start, noise, state

    def _badge(self, panel, x, y):
        """The last trial's outcome, top-left at (x, y)."""
        if self._last_result is None:
            return
        ok = self._last_result == "SUCCESS"
        label = f"last: {self._last_result}"
        tw, th = _text_w(label, 0.75, 2)
        cv2.rectangle(panel, (x, y), (x + tw + _u(20), y + th + _u(18)), OK_C if ok else FAIL_C, -1)
        _text(panel, label, (x + _u(10), y + _u(8) + th), 0.75, (255, 255, 255), 2)

    @staticmethod
    def _legend(panel, lx, ly, header=True):
        """The action plots' legend, baseline at ly."""
        if header:
            _text(panel, "actions (normalized, -1..1)", (lx, ly - _u(22)), 0.42, MUTED)
        for label, color in (("base mean", BASE_C), ("residual", RESID_C), ("executed", EXEC_C)):
            cv2.line(panel, (lx, ly - _u(4)), (lx + _u(18), ly - _u(4)), color, _thick(3), cv2.LINE_AA)
            _text(panel, label, (lx + _u(22), ly), 0.42, INK)
            lx += _u(40) + _text_w(label, 0.42)[0]

    def _info(self, canvas, snap, x0):
        w = W - x0
        panel = np.full((CAM_H, w, 3), 245, np.uint8)
        trial, start, noise, state = self._readout(snap)
        y = 56
        _text(panel, trial, (16, y), 1.1, INK, 2)
        if start is not None:
            _text(panel, f"start offset  dx {start[0]:+5.1f}  dy {start[1]:+5.1f} mm", (16, y + 26), 0.44, MUTED)
            _text(panel, f"socket noise  dx {noise[0]:+5.2f}  dy {noise[1]:+5.2f} mm", (16, y + 48), 0.44, MUTED)
        _text(panel, state, (16, y + 84), 0.55, INK, 1)
        self._badge(panel, 16, y + 104)
        self._legend(panel, 16, CAM_H - 16)
        canvas[0:CAM_H, x0:W] = panel

    def _info_strip(self, canvas, snap, y0, w, h):
        panel = np.full((h, w, 3), 245, np.uint8)
        trial, start, noise, state = self._readout(snap)
        _text(panel, trial, (_u(12), _u(36)), 1.1, INK, 2)
        _text(panel, state, (_u(12), _u(64)), 0.5, INK, 1)
        if start is not None:
            _text(panel, f"start   dx {start[0]:+5.1f}  dy {start[1]:+5.1f} mm", (_u(260), _u(64)), 0.42, MUTED)
            _text(panel, f"socket  dx {noise[0]:+5.2f}  dy {noise[1]:+5.2f} mm", (_u(260), _u(86)), 0.42, MUTED)
        if self._last_result is not None:
            self._badge(panel, w - _text_w(f"last: {self._last_result}", 0.75, 2)[0] - _u(32), _u(10))
        self._legend(panel, _u(12), h - _u(10), header=False)
        canvas[y0:y0 + h, 0:w] = panel

    def _frame(self, canvas, x0, y0, w, h, title, lo, hi, xmax):
        cv2.rectangle(canvas, (x0, y0), (x0 + w - 1, y0 + h - 1), BG, -1)
        px0, py0, px1, py1 = x0 + _u(42), y0 + _u(24), x0 + w - _u(10), y0 + h - _u(22)
        for v in np.linspace(lo, hi, 5):
            yy = int(py1 - (v - lo) / (hi - lo) * (py1 - py0))
            cv2.line(canvas, (px0, yy), (px1, yy), GRID, _thick(1))
            _text(canvas, f"{v:g}", (x0 + _u(4), yy + _u(4)), 0.35, MUTED)
        for t in range(0, int(xmax) + 1, 2):
            xx = int(px0 + t / xmax * (px1 - px0))
            _text(canvas, f"{t}s", (xx - _u(6), y0 + h - _u(6)), 0.33, MUTED)
        _text(canvas, title, (x0 + _u(8), y0 + _u(16)), 0.45, INK)
        return px0, py0, px1, py1

    @staticmethod
    def _line(canvas, box, ts, vs, lo, hi, xmax, color, thick=2):
        if len(ts) < 2:
            return
        px0, py0, px1, py1 = box
        xs = px0 + np.clip(np.asarray(ts) / xmax, 0, 1) * (px1 - px0)
        ys = py1 - (np.clip(vs, lo, hi) - lo) / (hi - lo) * (py1 - py0)
        pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, color, _thick(thick), cv2.LINE_AA)

    def _actions(self, canvas, snap, x0, y0, pw, ph):
        trace = snap["trace"]
        ts = np.arange(len(trace)) * STEP_S
        xmax = max(10.0, float(ts[-1]) if len(ts) else 0.0)
        for k, axis in enumerate(AXES):
            bx, by = x0 + (k % 3) * pw, y0 + (k // 3) * ph
            box = self._frame(canvas, bx, by, pw, ph, f"action {axis}", -1.0, 1.0, xmax)
            if len(trace):
                self._line(canvas, box, ts, np.clip(trace[:, 0, k], -1, 1), -1, 1, xmax, BASE_C)
                self._line(canvas, box, ts, trace[:, 1, k], -1, 1, xmax, RESID_C)
                self._line(canvas, box, ts, trace[:, 2, k], -1, 1, xmax, EXEC_C, 1)

    def _ft_plot(self, canvas, ft, offset, title, labels, x0, y0, w, h):
        if ft:
            ts = np.array([t for t, _ in ft])
            vals = np.array([v[offset:offset + 3] for _, v in ft])
            span = max(1.0, float(np.abs(vals).max()) * 1.15)
        else:
            ts, vals, span = np.zeros(0), np.zeros((0, 3)), 1.0
        nice = [1, 2, 5, 10, 20, 50, 100, 200]
        span = next((v for v in nice if v >= span), span)
        xmax = max(10.0, float(ts[-1]) if len(ts) else 0.0)
        box = self._frame(canvas, x0, y0, w, h, title, -span, span, xmax)
        for i in range(3):
            if len(ts):
                self._line(canvas, box, ts, vals[:, i], -span, span, xmax, XYZ_C[i])
        lx = x0 + w - _u(300)
        for i, label in enumerate(labels):
            cv2.line(canvas, (lx, y0 + _u(10)), (lx + _u(18), y0 + _u(10)), XYZ_C[i], _thick(3), cv2.LINE_AA)
            now = f" {vals[-1, i]:+.1f}" if len(ts) else ""
            _text(canvas, label + now, (lx + _u(22), y0 + _u(14)), 0.4, INK)
            lx += _u(98)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", help="the showcase's conditions JSON (for the condition readout)")
    parser.add_argument("--first-attempt", type=int, default=0,
                        help="the session's first attempt index (session.sh eval/showcase --resume N)")
    parser.add_argument("--config", default=os.environ.get("SPARR_CONFIG", str(REPO / "phase1_live.yaml")))
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--position", metavar="X,Y",
                        help="open the window here on the desktop: a monitor's offset from "
                             "'xrandr | grep connected', e.g. 2560,0")
    parser.add_argument("--fullscreen", action="store_true",
                        help="start fullscreen (on the monitor --position is on)")
    parser.add_argument("--tall", action="store_true",
                        help="start in the tall layout, for a half-screen window (t toggles it)")
    args = parser.parse_args()
    position = _ints(parser, "--position", args.position, 2)

    config = CollectionConfig.load(args.config)
    cameras = [(c.name, c) for c in config.enabled_cameras]
    conditions = []
    if args.conditions:
        path = Path(args.conditions)
        if not path.is_absolute():
            path = REPO / path
        conditions = json.loads(path.read_text())["conditions"]

    rclpy.init()
    node = Showcase(cameras, config.robot.state_topic, config.runtime.diagnostics_topic,
                    conditions, args.first_attempt)
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    # Resizable, no Qt toolbar; the picture scales to the window, keeping its shape.
    tall = args.tall
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(WINDOW, *((TALL_SIZE[0] * 2 // 3, TALL_SIZE[1] * 2 // 3) if tall else (W, H)))
    if position is not None:
        cv2.moveWindow(WINDOW, *position)
    fullscreen = args.fullscreen
    if fullscreen:
        cv2.imshow(WINDOW, np.zeros((H, W, 3), np.uint8))
        cv2.waitKey(1)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    print("q or Esc to quit, f for fullscreen, t for the tall (half-screen) layout", flush=True)
    period = 1.0 / args.fps
    try:
        while rclpy.ok():
            t0 = time.monotonic()
            cv2.imshow(WINDOW, node.compose(node.tick(), TALL_SIZE if tall else None))
            key = cv2.waitKey(max(1, int((period - (time.monotonic() - t0)) * 1000))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("t"):
                tall = not tall
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
