"""Teacher-student on the TV: Dolphin is shown on the TV and filmed by the phone.

The teacher (an RL driver) reads Dolphin's clean frames; its choices are saved per decision with the time
the frame was shown. The phone films the TV. Afterwards the camera frames are matched to Dolphin frames
(the delay through the TV and camera is measured from the pictures themselves), so a student can learn to
make the teacher's choices from camera pictures.

A session folder (data/tv_distill/<stamp>/) holds:
  video.avi, frames.csv   camera frames, rectified like live recordings (the same files as data/<track>/...)
  labels.npz              per decision: t_ns, steer_p, button_p, thumb, episode, student_drove, delay,
                          speed (kart speed from RAM; sessions before 2026-12-07 have none),
                          completion (laps from RAM, 1.0 at the start line; sessions before 2026-12-12 have none)
  meta.json
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import cv2
import numpy as np

THUMB_W, THUMB_H = 16, 9


def thumb(rgb_or_bgr: np.ndarray) -> np.ndarray:
    """A tiny gray picture for matching camera frames to Dolphin frames (colour order does not matter)."""
    gray = cv2.cvtColor(rgb_or_bgr, cv2.COLOR_RGB2GRAY) if rgb_or_bgr.ndim == 3 else rgb_or_bgr
    return cv2.resize(gray, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)


def _normalize(thumbs: np.ndarray) -> np.ndarray:
    x = thumbs.reshape(len(thumbs), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-6)


class LabelWriter:
    """Collects the teacher's choices per decision; saved whole after every episode (small)."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.rows: dict[str, list] = {k: [] for k in
                                      ("t_ns", "steer_p", "button_p", "thumb", "episode", "student_drove", "delay",
                                       "speed", "completion")}

    def add(self, t_ns: int, steer_p, button_p, sim_rgb: np.ndarray, episode: int, student_drove: bool,
            delay: int, speed: float = float("nan"), completion: float = float("nan")) -> None:
        r = self.rows
        r["t_ns"].append(int(t_ns))
        r["steer_p"].append(np.asarray(steer_p, np.float16))
        r["button_p"].append(np.asarray(button_p, np.float16))
        r["thumb"].append(thumb(sim_rgb))
        r["episode"].append(episode)
        r["student_drove"].append(bool(student_drove))
        r["delay"].append(delay)
        r["speed"].append(np.float32(speed))
        r["completion"].append(np.float32(completion))

    def __len__(self) -> int:
        return len(self.rows["t_ns"])

    def save(self) -> None:
        if not len(self):
            return
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, **{k: np.array(v) for k, v in self.rows.items()})
        tmp.replace(self.path)


REVERSE_SPEED = 20.0    # the sim's EnvConfig.reverse_speed in tv_record.py: brake only counts below it


def brake_targets(button_p: np.ndarray, speed: np.ndarray | None) -> np.ndarray:
    """The teacher's brake only acts below REVERSE_SPEED (steady gas masks it above), so its brake output
    at speed was never trained and means nothing. Teach the student no brake there. Without speed (older
    sessions) the target is NaN: leave brake out of the loss."""
    brake = button_p[:, 1].astype(np.float32)
    if speed is None:
        return np.full_like(brake, np.nan)
    return np.where(np.nan_to_num(speed, nan=0.0) < REVERSE_SPEED, brake, 0.0).astype(np.float32)


def load_labels(session: pathlib.Path) -> dict[str, np.ndarray]:
    with np.load(session / "labels.npz") as z:
        return {k: z[k] for k in z.files}


@dataclass
class Match:
    lag_ms: float           # camera time minus the time Dolphin showed the frame
    score: float            # mean correlation of matched thumbnails at that lag
    runner_up: float        # best score at least 100 ms away (a clear peak is well above it)


def measure_lag(cam_t_ns: np.ndarray, cam_thumbs: np.ndarray, sim_t_ns: np.ndarray, sim_thumbs: np.ndarray,
                max_lag_ms: int = 600, step_ms: int = 5, max_gap_ms: float = 50.0) -> Match:
    """The delay at which camera pictures change the way the Dolphin frames shown earlier changed.

    Matching the changes (frame to frame), not the pictures, ignores what stays put (HUD, road colour):
    on the first real TV session that gave 0.53 vs 0.02 for the next best delay, against 0.24 vs 0.18."""
    def changes(t: np.ndarray) -> np.ndarray:
        t = t.astype(np.float32)
        return np.diff(t, axis=0, prepend=t[:1])
    cam, sim = _normalize(changes(cam_thumbs)), _normalize(changes(sim_thumbs))
    lags = np.arange(0, max_lag_ms + 1, step_ms)
    scores = np.full(len(lags), -1.0)
    for i, lag in enumerate(lags):
        j, ok = nearest_shown(cam_t_ns - int(lag * 1e6), sim_t_ns, max_gap_ms)
        if ok.sum() >= 30:
            scores[i] = float((cam[ok] * sim[j[ok]]).sum(1).mean())
    best = int(np.argmax(scores))
    far = np.abs(lags - lags[best]) >= 100
    return Match(float(lags[best]), float(scores[best]), float(scores[far].max()) if far.any() else -1.0)


def nearest_shown(shown_at_ns: np.ndarray, sim_t_ns: np.ndarray, max_gap_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """For each time, the last decision whose frame was on screen then; ok=False outside the labeled runs."""
    j = np.searchsorted(sim_t_ns, shown_at_ns, side="right") - 1
    jc = np.clip(j, 0, len(sim_t_ns) - 1)
    gap_ms = (shown_at_ns - sim_t_ns[jc]) / 1e6
    ok = (j >= 0) & (gap_ms >= 0) & (gap_ms <= max_gap_ms)
    return jc, ok


def pair_frames(cam_t_ns: np.ndarray, sim_t_ns: np.ndarray, lag_ms: float, max_gap_ms: float = 50.0,
                stack: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Camera frame indices (with `stack` - 1 frames before them) and the decision each one shows."""
    j, ok = nearest_shown(cam_t_ns - int(lag_ms * 1e6), sim_t_ns, max_gap_ms)
    ok[:stack - 1] = False
    cam_idx = np.nonzero(ok)[0]
    return cam_idx, j[cam_idx]
