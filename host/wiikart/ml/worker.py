"""Separate process for camera, recording and inference. Talks JSON lines over stdin/stdout.

Requests:  ai{on}, record{dir}, record_stop, calibrate{points in 0..1}, quit (or stdin closing)
Messages:  command{t_ns,steer,actions}, status{...}, preview{jpeg,raw}
"""
from __future__ import annotations

import base64
import collections
import json
import pathlib
import queue
import sys
import threading
import time
from typing import Callable

import cv2
import numpy as np

from .camera import Camera, open_capture
from .policy import ControlFilter, PolicyConfig
from .recorder import FrameRecorder
from .screen import RECT_H, RECT_W, ScreenCalibration
from .view import FULL, hide_map

INPUT_W, INPUT_H, STACK = 160, 90, 4
PREVIEW_PERIOD_S = 0.1
STATUS_PERIOD_S = 0.25
MOVED_CHECK_S = 2.0


class Inference:
    """The only part of the worker that needs torch."""

    def __init__(self, model_path: pathlib.Path, track_id: int, hud_path: pathlib.Path | None = None,
                 view: str = FULL, slow_path: pathlib.Path | None = None) -> None:
        import torch

        from .model import load_model

        self.view = view
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.info = load_model(model_path, self.device)
        self.track = torch.tensor([track_id], device=self.device)
        self.frames: collections.deque[np.ndarray] = collections.deque(maxlen=STACK)
        self.read_hud = None
        if hud_path is not None:
            from .hud_model import HudReader

            self.read_hud = HudReader(hud_path, self.device)
        self.slow_model = None
        self.slow_prob: float | None = None     # the slow detector's reading for the latest frame
        if slow_path is not None:
            from .slow import load_slow

            self.slow_model = load_slow(slow_path, self.device)[0]

    def reset(self) -> None:
        self.frames.clear()
        self.slow_prob = None

    def __call__(self, rectified: np.ndarray) -> tuple[np.ndarray, np.ndarray, float | None]:
        torch = self.torch
        small = cv2.resize(rectified, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
        small = hide_map(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), self.view)     # same order as training
        if not self.frames:
            self.frames.extend([small] * STACK)
        else:
            self.frames.append(small)
        stack = np.concatenate(list(self.frames), axis=2).transpose(2, 0, 1)[None]
        with torch.inference_mode():
            x = torch.from_numpy(stack).to(self.device, non_blocking=True).float() / 255.0
            steer, buttons, clear = self.model(x, self.track)
            if self.slow_model is not None:
                self.slow_prob = float(torch.sigmoid(self.slow_model(x))[0])
            clear_prob = float(torch.sigmoid(clear)[0, 0]) if self.info.get("has_clear") else None
            return torch.softmax(steer, 1)[0].cpu().numpy(), torch.sigmoid(buttons)[0].cpu().numpy(), clear_prob


class PictureMotion:
    """How much the road area changed over the last third of a second (a still picture is near 1)."""

    LAG_FRAMES = 10

    def __init__(self) -> None:
        self.frames: collections.deque[np.ndarray] = collections.deque(maxlen=self.LAG_FRAMES + 1)

    def reset(self) -> None:
        self.frames.clear()

    def update(self, image: np.ndarray) -> float | None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        road = gray[int(h * 0.42):int(h * 0.86), int(w * 0.06):int(w * 0.60)]     # leaves out the minimap
        small = cv2.resize(road, (64, 32), interpolation=cv2.INTER_AREA)
        self.frames.append(cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32))
        if len(self.frames) <= self.LAG_FRAMES:
            return None
        return float(np.abs(self.frames[-1] - self.frames[0]).mean())


class Worker:
    def __init__(self, camera, emit: Callable[[dict], None], calibration_path: pathlib.Path,
                 fps: float, make_inference: Callable[[], Inference] | None,
                 policy: PolicyConfig | None = None, item_log: pathlib.Path | None = None,
                 view: str = FULL) -> None:
        self.view = view
        self.item_log = item_log
        self.camera = camera
        self.emit = emit
        self.calibration_path = calibration_path
        self.fps = fps
        self.make_inference = make_inference
        self.filter = ControlFilter(policy)
        self.motion = PictureMotion()
        self.calibration = ScreenCalibration.load(calibration_path) if calibration_path.exists() else None
        self.inference: Inference | None = None
        self.recorder: FrameRecorder | None = None
        self.ai_on = False
        self.show_raw = False       # the unrectified picture, for clicking TV corners
        self.error: str | None = None
        self.moved = False
        self.infer_ms: float | None = None
        self._last_seq = 0
        self._last_preview = self._last_status = self._last_moved = 0.0
        self._times: collections.deque[int] = collections.deque(maxlen=60)

    # ----------------------------------------------------------------- requests

    def handle(self, request: dict) -> bool:
        """Apply one request. False means quit."""
        op = request.get("op")
        try:
            if op == "quit":
                return False
            if op == "ai":
                self._set_ai(bool(request.get("on")))
            elif op == "record":
                self._start_recording(pathlib.Path(request["dir"]))
            elif op == "record_stop":
                self._stop_recording()
            elif op == "show_raw":
                self.show_raw = bool(request.get("on"))
            elif op == "calibrate":
                self._calibrate(request["points"])
        except Exception as e:
            self.error = f"{op}: {e}"
            if op == "ai":
                self.ai_on = False
                self.emit({"type": "command", "t_ns": time.monotonic_ns(), "steer": 0.0, "actions": [],
                           "error": self.error})
        return True

    def _set_ai(self, on: bool) -> None:
        self.error = None
        if on:
            if self.calibration is None:
                raise ValueError("calibrate the TV first (F4)")
            if self.inference is None:
                if self.make_inference is None:
                    raise ValueError("no trained model found")
                self.inference = self.make_inference()
            self.inference.reset()
            self.filter.reset()
            self.motion.reset()
            configured = self.filter.cfg.wheelie_threshold
            info = getattr(self.inference, "info", {})
            self.filter.clear_threshold = info.get("clear_threshold") if configured is None else configured
        self.ai_on = on

    def _start_recording(self, session: pathlib.Path) -> None:
        if self.calibration is None:
            raise ValueError("calibrate the TV first (F4)")
        self._stop_recording()
        self.recorder = FrameRecorder(session, (RECT_W, RECT_H), self.fps)

    def _stop_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None

    def _calibrate(self, points: list[list[float]]) -> None:
        frame = self.camera.latest()
        if frame is None:
            raise ValueError("no camera picture yet")
        h, w = frame.image.shape[:2]
        pixels = [[float(x) * (w - 1), float(y) * (h - 1)] for x, y in points]
        calibration = ScreenCalibration.from_clicks(pixels, frame.image, self.view)
        calibration.save(self.calibration_path)
        self.calibration = calibration
        self.moved = False
        self.error = None

    # --------------------------------------------------------------------- loop

    def step(self) -> bool:
        """Process the newest frame if there is one. True when a frame was handled."""
        now = time.monotonic()
        frame = self.camera.latest()
        handled = False
        if frame is not None and frame.seq != self._last_seq:
            self._last_seq = frame.seq
            self._times.append(frame.t_ns)
            self._process(frame, now)
            handled = True
        if now - self._last_status >= STATUS_PERIOD_S:
            self._last_status = now
            self._send_status()
        return handled

    def _process(self, frame, now: float) -> None:
        rectified = None
        if self.calibration is not None:
            try:
                rectified = self.calibration.rectify(frame.image)
                if now - self._last_moved >= MOVED_CHECK_S:
                    self._last_moved = now
                    self.moved = self.calibration.appears_moved(frame.image)
            except ValueError as e:
                self.error = str(e)
                self._fail_ai(frame.t_ns)
        if rectified is not None and self.recorder is not None:
            self.recorder.write(rectified, frame.t_ns)
        if rectified is not None and self.ai_on and self.inference is not None:
            try:
                started = time.perf_counter()
                steer_probs, button_probs, clear_prob = self.inference(rectified)
                read_hud = getattr(self.inference, "read_hud", None)
                hud = read_hud(rectified) if read_hud is not None else None
                steer, actions = self.filter.update(steer_probs, button_probs, frame.t_ns / 1e9, clear_prob,
                                                    self.motion.update(rectified), hud,
                                                    getattr(self.inference, "slow_prob", None))
                self._log_item_decisions()
                self.infer_ms = (time.perf_counter() - started) * 1000
                self.emit({"type": "command", "t_ns": frame.t_ns, "steer": steer, "actions": sorted(actions)})
            except Exception as e:
                self.error = f"model: {e}"
                self._fail_ai(frame.t_ns)
        if now - self._last_preview >= PREVIEW_PERIOD_S:
            self._last_preview = now
            raw = rectified is None or self.show_raw
            self._send_preview(frame.image if raw else hide_map(rectified, self.view), raw)

    def _log_item_decisions(self) -> None:
        """Into the race's folder while recording, otherwise into the shared log."""
        brain = self.filter.items
        if brain is None:
            return
        events = brain.pop_events()
        path = self.recorder.session / "items.jsonl" if self.recorder is not None else self.item_log
        if not events or path is None:
            return
        try:
            with path.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(event, separators=(",", ":")) + "\n" for event in events)
        except OSError as e:
            self.error = f"item log: {e}"

    def _fail_ai(self, t_ns: int) -> None:
        if self.ai_on:
            self.ai_on = False
            self.emit({"type": "command", "t_ns": t_ns, "steer": 0.0, "actions": [], "error": self.error})

    def _send_preview(self, image: np.ndarray, raw: bool) -> None:
        h, w = image.shape[:2]
        small = cv2.resize(image, (320, max(1, round(320 * h / w))), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            self.emit({"type": "preview", "raw": raw, "jpeg": base64.b64encode(jpeg.tobytes()).decode("ascii")})

    def _send_status(self) -> None:
        fps = None
        if len(self._times) >= 2 and self._times[-1] > self._times[0]:
            fps = (len(self._times) - 1) * 1e9 / (self._times[-1] - self._times[0])
        brain = self.filter.items
        items = None if brain is None else {"item": brain.item, "place": brain.place, "lap": brain.lap,
                                            "phase": brain.phase, "decision": brain.decision}
        self.emit({"type": "status", "fps": fps, "age_ms": self.camera.age_ms(),
                   "error": self.error or self.camera.error, "calibrated": self.calibration is not None,
                   "moved": self.moved, "recording": self.recorder is not None, "ai": self.ai_on,
                   "infer_ms": self.infer_ms, "stuck_paused": self.ai_on and self.filter.recovery.paused,
                   "recoveries": self.filter.recovery.count, "items": items})

    def close(self) -> None:
        self._stop_recording()
        self.camera.stop()


def main() -> int:
    cfg = json.loads(sys.argv[1])
    out = sys.stdout
    sys.stdout = sys.stderr     # stray prints must never corrupt the protocol

    def emit(message: dict) -> None:
        out.write(json.dumps(message, separators=(",", ":")) + "\n")
        out.flush()

    requests: queue.Queue[dict | None] = queue.Queue()

    def read_requests() -> None:
        for line in sys.stdin:
            try:
                requests.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        requests.put(None)      # the app has gone

    source, width, height, fps = cfg["source"], cfg["width"], cfg["height"], cfg["fps"]
    camera = Camera(lambda: open_capture(source, width, height, fps)).start()
    model_path = pathlib.Path(cfg["model"])
    track_id = int(cfg["track_id"])
    hud_path = pathlib.Path(cfg["hud_model"]) if cfg.get("hud_model") else None
    view = cfg.get("view", FULL)
    slow_path = pathlib.Path(cfg["slow_model"]) if cfg.get("slow_model") else None
    make = (lambda: Inference(model_path, track_id, hud_path, view, slow_path)) if model_path.exists() else None
    item_log = pathlib.Path(cfg["item_log"]) if cfg.get("item_log") else None
    worker = Worker(camera, emit, pathlib.Path(cfg["calibration"]), fps, make,
                    PolicyConfig(**cfg.get("policy", {})), item_log, view)
    threading.Thread(target=read_requests, name="requests", daemon=True).start()
    try:
        if make is not None:        # load now, so pressing F7 at the race start is instant
            try:
                worker.inference = make()
            except Exception as e:
                worker.error = f"model: {e}"
        running = True
        while running:
            while True:
                try:
                    request = requests.get_nowait()
                except queue.Empty:
                    break
                if request is None or not worker.handle(request):
                    running = False
                    break
            if running and not worker.step():
                time.sleep(0.002)
    except (BrokenPipeError, OSError):
        pass
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
