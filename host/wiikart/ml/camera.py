"""Capture thread that keeps only the newest camera frame."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    seq: int
    t_ns: int           # time.monotonic_ns() when the frame arrived
    image: np.ndarray


def open_capture(source: int | str, width: int, height: int, fps: int) -> Any:
    """Open a webcam with a one-frame buffer, so reads are as fresh as the driver allows."""
    backend = cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_ANY
    cap = cv2.VideoCapture(source, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class Camera:
    """Reads continuously on its own thread. `latest()` never waits for the camera."""

    def __init__(self, opener: Callable[[], Any], retry_s: float = 1.0) -> None:
        self._opener = opener
        self._retry_s = retry_s
        self._lock = threading.Lock()
        self._frame: CameraFrame | None = None
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    def start(self) -> "Camera":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def latest(self) -> CameraFrame | None:
        with self._lock:
            return self._frame

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def age_ms(self, now_ns: int | None = None) -> float | None:
        frame = self.latest()
        if frame is None:
            return None
        return ((time.monotonic_ns() if now_ns is None else now_ns) - frame.t_ns) / 1e6

    def _set_error(self, message: str | None) -> None:
        with self._lock:
            self._error = message

    def _run(self) -> None:
        seq = 0
        while not self._stop.is_set():
            cap = None
            try:
                cap = self._opener()
                if not cap.isOpened():
                    self._set_error("Camera not available")
                    self._stop.wait(self._retry_s)
                    continue
                while not self._stop.is_set():
                    ok, image = cap.read()
                    t_ns = time.monotonic_ns()
                    if not ok or image is None:
                        self._set_error("Camera stopped sending frames")
                        break
                    seq += 1
                    with self._lock:
                        self._frame = CameraFrame(seq, t_ns, image)
                        self._error = None
            except Exception as e:  # a driver failure must not kill the worker silently
                self._set_error(f"Camera error: {e}")
            finally:
                if cap is not None:
                    cap.release()
            self._stop.wait(self._retry_s)
