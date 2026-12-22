"""Session files. The worker writes frames and the app writes controls, on one shared clock.

host/data/<track>/<session>/
    meta.json       track, cup, mode, combo and notes
    video.avi       rectified 640x360 frames
    frames.csv      frame,t_ns
    controls.csv    t_ns,steer,buttons,trick,driver,takeover
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import time

FRAMES_HEADER = "frame,t_ns\n"
CONTROLS_HEADER = "t_ns,steer,buttons,trick,driver,takeover\n"  # a trick is a shake, not a button
HUMAN, AI = "human", "ai"
COMPLETE = "complete"       # marker: the video and frame list were closed cleanly


def new_session_dir(root: pathlib.Path, track: str, meta: dict) -> pathlib.Path:
    """Create a unique session folder and save what was being driven."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    parent = root / track
    parent.mkdir(parents=True, exist_ok=True)
    for n in range(100):
        path = parent / (stamp if n == 0 else f"{stamp}_{n}")
        try:
            path.mkdir()
        except FileExistsError:
            continue
        (path / "meta.json").write_text(json.dumps({"track": track, **meta}, indent=2), encoding="utf-8")
        return path
    raise OSError(f"Could not create a session folder in {parent}")


class ControlRecorder:
    """App side: one row per control tick."""

    def __init__(self, session: pathlib.Path) -> None:
        self.session = session
        self._f = (session / "controls.csv").open("w", encoding="utf-8", newline="\n",
                                                  buffering=64 * 1024)
        self._f.write(CONTROLS_HEADER)

    def write(self, steer: float, buttons: int, trick: bool, driver: str, takeover: bool,
              t_ns: int | None = None) -> None:
        t = time.monotonic_ns() if t_ns is None else t_ns
        self._f.write(f"{t},{steer:.4f},{buttons},{int(trick)},{driver},{int(takeover)}\n")

    def close(self) -> None:
        self._f.close()


class FrameRecorder:
    """Worker side: lossless-enough video plus the arrival time of every frame."""

    def __init__(self, session: pathlib.Path, size: tuple[int, int], fps: float) -> None:
        import cv2  # only the worker records video

        self.session = session
        self.count = 0
        self._writer = cv2.VideoWriter(str(session / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                       fps, size)
        if not self._writer.isOpened():
            raise OSError(f"Could not open a video file in {session}")
        self._f = (session / "frames.csv").open("w", encoding="utf-8", newline="\n",
                                                buffering=16 * 1024)
        self._f.write(FRAMES_HEADER)

    def write(self, image, t_ns: int) -> None:
        self._writer.write(image)
        self._f.write(f"{self.count},{t_ns}\n")
        self.count += 1

    def close(self) -> None:
        self._writer.release()
        self._f.close()
        (self.session / COMPLETE).write_text("", encoding="utf-8")     # a crash never gets this file
