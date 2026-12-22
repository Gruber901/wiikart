"""Sessions -> aligned, balanced training samples.

A frame's label is the human control at the moment the frame ARRIVED (plus label_offset_ms). The picture
is already old by then, so the model learns to anticipate the camera delay.
"""
from __future__ import annotations

import csv
import json
import pathlib
from dataclasses import dataclass

import cv2
import numpy as np

from ..wiimote import B, ONE, TWO
from .policy import BUTTON_OUTPUTS, STEER_BINS, ControlFilter, PolicyConfig
from .recorder import COMPLETE
from .view import FULL, hide_map

INPUT_W, INPUT_H = 160, 90
STACK = 4
MAX_CONTROL_GAP_NS = 50_000_000
TAKEOVER_WINDOW_NS = 2_000_000_000
TAKEOVER_WEIGHT = 3.0
BUTTON_BITS = {"accelerate": TWO, "brake": ONE, "drift": B}
CLEAR_HORIZON_NS = 2_000_000_000
CLEAR_TURN = 0.3            # steering at or beyond this counts as a turn...
CLEAR_MIN_TURN_NS = 250_000_000     # ...if held this long, so brief correction taps do not count
WHEELIE_THRESHOLD = 0.90
WHEELIE_MIN_DECISIONS = 10  # too few held-out wheelies proves nothing
WHEELIE_MAX_BAD = 0.05


@dataclass
class Controls:
    t_ns: np.ndarray
    steer: np.ndarray
    buttons: np.ndarray     # N x len(BUTTON_OUTPUTS), 0 or 1
    human: np.ndarray
    takeover: np.ndarray


@dataclass
class Session:
    path: pathlib.Path
    track: str
    frame_t_ns: np.ndarray
    indices: np.ndarray     # usable frame numbers (each has 3 earlier frames)
    steer: np.ndarray
    buttons: np.ndarray
    weight: np.ndarray
    clear: np.ndarray           # no human turn or drift in the next 2 seconds
    clear_valid: np.ndarray     # False when that window is cut off or includes AI driving
    view: str = FULL            # whole TV, or player 3's quadrant


def read_controls(path: pathlib.Path) -> Controls:
    t, steer, buttons, human, takeover = [], [], [], [], []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            bits = int(row["buttons"])
            t.append(int(row["t_ns"]))
            steer.append(float(row["steer"]))
            buttons.append([float(bool(bits & BUTTON_BITS[n])) if n != "trick" else float(row["trick"])
                            for n in BUTTON_OUTPUTS])
            human.append(row["driver"] == "human")
            takeover.append(row["takeover"] == "1")
    if not t:
        raise ValueError(f"No controls in {path}")
    return Controls(np.array(t, dtype=np.int64), np.array(steer, dtype=np.float32),
                    np.array(buttons, dtype=np.float32), np.array(human, dtype=bool),
                    np.array(takeover, dtype=bool))


def read_frame_times(path: pathlib.Path) -> np.ndarray:
    with path.open(encoding="utf-8", newline="") as f:
        return np.array([int(r["t_ns"]) for r in csv.DictReader(f)], dtype=np.int64)


def align(frame_t_ns: np.ndarray, c: Controls, offset_ms: float = 20.0):
    """Control row for each frame, and which frames are usable human-driven samples."""
    target = frame_t_ns + int(offset_ms * 1e6)
    rows = np.searchsorted(c.t_ns, target, side="right") - 1
    valid = rows >= 0
    clipped = np.clip(rows, 0, len(c.t_ns) - 1)
    valid &= target - c.t_ns[clipped] <= MAX_CONTROL_GAP_NS
    valid &= c.human[clipped]
    return clipped, valid


def takeover_weights(frame_t_ns: np.ndarray, c: Controls) -> np.ndarray:
    """Recoveries right after a takeover are the most valuable samples."""
    weight = np.ones(len(frame_t_ns), dtype=np.float32)
    for t in c.t_ns[c.takeover]:
        weight[(frame_t_ns >= t) & (frame_t_ns < t + TAKEOVER_WINDOW_NS)] = TAKEOVER_WEIGHT
    return weight


def sustained_turns(c: Controls, min_ns: int = CLEAR_MIN_TURN_NS) -> np.ndarray:
    """Control rows inside a real turn: steering held past the limit, or any drift."""
    steering = np.abs(c.steer) >= CLEAR_TURN
    edges = np.flatnonzero(np.diff(np.r_[False, steering, False]))
    turning = np.zeros(len(steering), dtype=bool)
    for start, stop in zip(edges[::2], edges[1::2]):
        if c.t_ns[stop - 1] - c.t_ns[start] >= min_ns:
            turning[start:stop] = True
    return turning | (c.buttons[:, BUTTON_OUTPUTS.index("drift")] > 0.5)


def clear_ahead_labels(frame_t_ns: np.ndarray, c: Controls,
                       horizon_ns: int = CLEAR_HORIZON_NS) -> tuple[np.ndarray, np.ndarray]:
    """For each frame: did the driver avoid turning and drifting for the whole next window?"""
    turning = sustained_turns(c)
    turn_count = np.r_[0, np.cumsum(turning)]
    ai_count = np.r_[0, np.cumsum(~c.human)]
    start = np.searchsorted(c.t_ns, frame_t_ns, side="left")
    end = np.searchsorted(c.t_ns, frame_t_ns + horizon_ns, side="right")
    clear = turn_count[end] == turn_count[start]
    valid = (frame_t_ns >= c.t_ns[0]) & (frame_t_ns + horizon_ns <= c.t_ns[-1]) & (end > start)
    valid &= ai_count[end] == ai_count[start]
    return clear & valid, valid


def simulate_wheelies(steer_probs: np.ndarray, button_probs: np.ndarray, clear_probs: np.ndarray,
                      times_s: np.ndarray, clear: np.ndarray, valid: np.ndarray,
                      threshold: float = WHEELIE_THRESHOLD) -> tuple[int, int]:
    """Replay a race through the real wheelie rule. Returns (wheelies, followed by a turn)."""
    control = ControlFilter(PolicyConfig(item_period_s=0, wheelie_threshold=threshold))
    buttons = button_probs.copy()
    buttons[:, BUTTON_OUTPUTS.index("trick")] = 0       # judge only the clear-road decision
    total = bad = 0
    for k in range(len(times_s)):
        _, actions = control.update(steer_probs[k], buttons[k], float(times_s[k]), float(clear_probs[k]))
        if "trick" in actions and valid[k]:
            total += 1
            bad += not clear[k]
    return total, bad


def wheelies_pass(total: int, bad: int) -> bool:
    return total >= WHEELIE_MIN_DECISIONS and bad <= WHEELIE_MAX_BAD * total


def load_session(path: pathlib.Path, offset_ms: float = 20.0) -> Session:
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    times = read_frame_times(path / "frames.csv")
    controls = read_controls(path / "controls.csv")
    rows, valid = align(times, controls, offset_ms)
    valid[:STACK] = False
    idx = np.flatnonzero(valid)
    clear, clear_valid = clear_ahead_labels(times, controls)
    return Session(path, meta["track"], times, idx, controls.steer[rows[idx]], controls.buttons[rows[idx]],
                   takeover_weights(times, controls)[idx], clear[idx], clear_valid[idx], meta.get("view", FULL))


def session_view(path: pathlib.Path) -> str:
    """Races from before split-screen support have no view and show the whole TV."""
    return json.loads((path / "meta.json").read_text(encoding="utf-8")).get("view", FULL)


def stack_frames(frames: np.ndarray, frame: int, view: str = FULL) -> np.ndarray:
    """The network's C x H x W input for one frame, with the same map hiding used while driving."""
    stack = np.concatenate(frames[frame - STACK + 1:frame + 1], axis=2)
    return hide_map(stack, view).transpose(2, 0, 1).copy()


def find_sessions(root: pathlib.Path) -> list[pathlib.Path]:
    """Cleanly closed recordings. A race cut off by a crash is skipped."""
    return sorted(p.parent for p in root.glob("*/*/controls.csv")
                  if all((p.parent / name).exists() for name in ("frames.csv", "video.avi", COMPLETE)))


def has_ai_driving(session: pathlib.Path) -> bool:
    """True for a race the AI drove any part of, which makes its human parts corrections."""
    path = session / "controls.csv"
    if not path.exists():
        return False
    with path.open(encoding="utf-8", newline="") as f:
        return any(row["driver"] == "ai" for row in csv.DictReader(f))


def split_sessions(sessions: list[pathlib.Path], every: int = 5) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """Hold out whole human-driven races per track. Correction races always train.

    Counting from the oldest race keeps the held-out races the same as new races are added.
    A track with one human-driven race keeps it in training.
    """
    train, val = [], []
    by_track: dict[str, list[pathlib.Path]] = {}
    for s in sessions:
        if has_ai_driving(s):
            train.append(s)
        else:
            by_track.setdefault(s.parent.name, []).append(s)
    for items in by_track.values():
        items = sorted(items)
        held = set(items[::every]) if len(items) >= 2 else set()
        for s in items:
            (val if s in held else train).append(s)
    return train, val


def balance_weights(track_ids: np.ndarray, steer_bins: np.ndarray) -> np.ndarray:
    """Equal total weight per track, and softened inverse frequency for steering classes."""
    weights = np.zeros(len(track_ids), dtype=np.float64)
    for track in np.unique(track_ids):
        mask = track_ids == track
        counts = np.bincount(steer_bins[mask], minlength=STEER_BINS).astype(np.float64)
        w = 1.0 / np.sqrt(np.maximum(counts[steer_bins[mask]], 1.0))
        weights[mask] = w / w.sum()
    return weights


def apply_correction_share(weights: np.ndarray, is_correction: np.ndarray, share: float) -> np.ndarray:
    """Rescale sampling so correction frames get this share, keeping relative weights in each group."""
    if not 0 < share < 1:
        raise ValueError("The correction share must be between 0 and 1")
    out = np.asarray(weights, dtype=np.float64).copy()
    mask = np.asarray(is_correction, dtype=bool)
    correction_total, other_total = out[mask].sum(), out[~mask].sum()
    if correction_total <= 0 or other_total <= 0:       # nothing to rebalance
        return out
    out[mask] *= share / correction_total
    out[~mask] *= (1 - share) / other_total
    return out


def parse_boosts(items: list[str] | None) -> dict[str, float]:
    """'RACE=FACTOR' pairs from the command line."""
    boosts: dict[str, float] = {}
    for item in items or []:
        name, sep, factor = item.partition("=")
        try:
            value = float(factor)
        except ValueError:
            value = float("nan")
        if not sep or not name or not np.isfinite(value) or value <= 0:
            raise ValueError(f"A boost needs RACE=FACTOR with a positive number, not '{item}'")
        boosts[name] = value
    return boosts


def move_to_training(train: list[pathlib.Path], val: list[pathlib.Path],
                     names: list[str]) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """Train on these races even if the split would hold them out. An unknown name is an error."""
    wanted = set(names)
    missing = wanted - ({p.name for p in train} | {p.name for p in val})
    if missing:
        raise ValueError(f"No such race: {', '.join(sorted(missing))}")
    return train + [p for p in val if p.name in wanted], [p for p in val if p.name not in wanted]


def exclude_races(paths: list[pathlib.Path], names: list[str]) -> list[pathlib.Path]:
    """Leave these races out of training and validation entirely. An unknown name is an error."""
    missing = set(names) - {p.name for p in paths}
    if missing:
        raise ValueError(f"No such race: {', '.join(sorted(missing))}")
    return [p for p in paths if p.name not in set(names)]


def boost_races(weights: np.ndarray, session_of: np.ndarray, session_names: list[str],
                boosts: dict[str, float]) -> np.ndarray:
    """Multiply the sampling weight of every frame in the named races."""
    out = np.asarray(weights, dtype=np.float64).copy()
    for name, factor in boosts.items():
        if name not in session_names:
            raise ValueError(f"Cannot boost {name}: it is not one of the training races")
        out[np.asarray(session_of) == session_names.index(name)] *= factor
    return out


def ready_to_drive(error: float, straight_error: float, turn_error: float, straight_turn_error: float) -> bool:
    """Validation check: clearly better than driving straight overall, and especially in turns."""
    return error <= 0.8 * straight_error and turn_error <= 0.5 * straight_turn_error


def frame_cache(session: pathlib.Path) -> np.ndarray:
    """Small RGB frames in a memory-mapped file, so training does not decode video repeatedly."""
    video, cache = session / "video.avi", session / "frames_160x90.npy"
    if cache.exists() and cache.stat().st_mtime >= video.stat().st_mtime:
        return np.load(cache, mmap_mode="r")
    count = len(read_frame_times(session / "frames.csv"))
    tmp = session / "frames_160x90.tmp.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(count, INPUT_H, INPUT_W, 3))
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(count):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"{video} has fewer frames than frames.csv ({i} of {count})")
            small = cv2.resize(image, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
            out[i] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    out.flush()
    del out
    tmp.replace(cache)
    return np.load(cache, mmap_mode="r")


def estimate_lag_ms(frame_t_ns: np.ndarray, motion: np.ndarray, c: Controls, max_lag_ms: int = 500) -> float | None:
    """Delay from steering to sideways picture motion, by best correlation."""
    if len(frame_t_ns) < 30 or motion.std() < 1e-6:
        return None
    t = (frame_t_ns - frame_t_ns[0]) / 1e6
    grid = np.arange(t[0], t[-1], 5.0)
    picture = np.interp(grid, t, motion)
    steer = np.interp(grid, (c.t_ns - frame_t_ns[0]) / 1e6, c.steer)
    if steer.std() < 1e-6:
        return None
    picture, steer = picture - picture.mean(), steer - steer.mean()
    best, best_lag, last_lag = -np.inf, 0, 0
    for lag in range(0, max_lag_ms // 5 + 1):
        n = len(grid) - lag
        if n < 20:
            break
        last_lag = lag
        score = abs(float(np.dot(steer[:n], picture[lag:])) / n)
        if score > best:
            best, best_lag = score, lag
    if best_lag in (0, last_lag):       # no peak inside the search range: not a real measurement
        return None
    return best_lag * 5.0
