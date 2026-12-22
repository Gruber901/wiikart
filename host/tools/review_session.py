"""Check one recorded race: a contact sheet with controls drawn on it, and the measured delay.

    .venv-ml\\Scripts\\python tools\\review_session.py data\\luigi_circuit\\20261121_120000
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import cv2
import numpy as np

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.dataset import (align, estimate_lag_ms, find_sessions, read_controls,  # noqa: E402
                                read_frame_times)
from wiikart.ml.recorder import COMPLETE  # noqa: E402


def picture_motion(video: pathlib.Path, limit: int) -> np.ndarray:
    """Sideways shift between frames, from the road area of the picture."""
    cap = cv2.VideoCapture(str(video))
    shifts, last = [], None
    try:
        while len(shifts) < limit:
            ok, image = cap.read()
            if not ok:
                break
            gray = np.float32(cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2GRAY))[35:85]
            shifts.append(0.0 if last is None else cv2.phaseCorrelate(last, gray)[0][0])
            last = gray
    finally:
        cap.release()
    return np.array(shifts, dtype=np.float32)


def contact_sheet(video: pathlib.Path, times: np.ndarray, controls, rows: np.ndarray, count: int = 24) -> np.ndarray:
    picks = np.linspace(0, len(times) - 1, count).astype(int)
    cap = cv2.VideoCapture(str(video))
    tiles = []
    try:
        for i in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, image = cap.read()
            if not ok:
                continue
            tile = cv2.resize(image, (240, 135))
            steer = float(controls.steer[rows[i]])
            cv2.rectangle(tile, (0, 120), (239, 134), (30, 30, 30), -1)
            cv2.line(tile, (120, 127), (120 + int(steer * 118), 127), (80, 220, 80), 5)
            cv2.putText(tile, f"{(times[i] - times[0]) / 1e9:.1f}s {controls.steer[rows[i]]:+.2f}", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
    finally:
        cap.release()
    if not tiles:
        raise ValueError(f"Could not read frames from {video}")
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session", type=pathlib.Path, nargs="?", help="race folder (default: the newest race)")
    ap.add_argument("--max-frames", type=int, default=3000, help="frames used for the delay estimate")
    args = ap.parse_args()
    if args.session is None:
        sessions = find_sessions(HOST_DIR / "data")
        if not sessions:
            print("No complete recorded races yet.", file=sys.stderr)
            return 1
        args.session = max(sessions, key=lambda p: (p / COMPLETE).stat().st_mtime)
        print(f"Reviewing newest race: {args.session.parent.name}/{args.session.name}")
    elif not (args.session / "frames.csv").exists():
        print(f"No recorded race in {args.session}", file=sys.stderr)
        return 1
    times = read_frame_times(args.session / "frames.csv")
    controls = read_controls(args.session / "controls.csv")
    video = args.session / "video.avi"
    rows, valid = align(times, controls)
    duration = (times[-1] - times[0]) / 1e9
    gaps = np.diff(times) / 1e6
    print(f"{len(times)} frames, {duration:.1f} s, {(len(times) - 1) / max(duration, 1e-9):.1f} fps")
    print(f"Frame gap: median {np.median(gaps):.1f} ms, worst {gaps.max():.0f} ms")
    print(f"Usable human-driven frames: {valid.mean() * 100:.1f}%   takeovers: {int(controls.takeover.sum())}")
    n = min(len(times), args.max_frames)
    lag = estimate_lag_ms(times[:n], picture_motion(video, n), controls)
    print("Steering-to-picture delay: " + ("no clear measurement" if lag is None else f"about {lag:.0f} ms"))
    out = args.session / "review.jpg"
    if not cv2.imwrite(str(out), contact_sheet(video, times, controls, rows)):
        raise OSError(f"Could not write {out}")
    print(f"Contact sheet: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
