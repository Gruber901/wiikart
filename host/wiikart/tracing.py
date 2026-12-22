"""Trace a racer's path from a gameplay video's minimap and turn it into a timeline.

Two stages, kept apart so each can be tested without a video file:

1. `track_icon` follows the racer's minimap icon by template matching. It only
   searches near the last known position (the icon moves a few pixels per
   second), and searches the whole minimap again only after it has lost the icon.
2. `build_timeline` turns the path into a steering curve: smooth the path, take
   its yaw rate, scale it to steering, and shift it earlier because the kart
   turns after the input. It also finds lap-line crossings and long hard turns.

Steering sign matches the controller: positive is a right turn. Image y points
down, so a clockwise path on screen is a right turn and gives positive steering.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

import cv2
import numpy as np

from .timeline import Event, Timeline


@dataclass
class TraceConfig:
    roi: tuple[int, int, int, int]        # minimap x, y, width, height in frame pixels
    stride: int = 3                       # frames between samples (3 frames = 0.1 s at 30 fps)
    global_min_score: float = 0.75        # to accept a match found by searching the whole minimap
    local_min_score: float = 0.60         # to accept a match near the last position
    search_radius_px: int = 6             # how far the icon may move between samples (it moves ~1 px)
    max_search_px: int = 24               # the search window widens while lost, up to this radius
    reacquire_after: int = 15             # samples without a match before searching everywhere


@dataclass
class TracePoint:
    t: float
    x: float
    y: float
    score: float


@dataclass
class BuildConfig:
    track: str = ""
    step_s: float = 0.05
    pos_sigma_s: float = 0.7              # smoothing of the path
    yaw_sigma_s: float = 0.5              # smoothing of the turn rate
    max_gap_s: float = 1.5                # longest run of missing samples that is filled in
    min_speed: float = 1.0                # minimap pixels per second; slower than this has no heading
    peak_steer: float = 0.8               # the 95th-percentile turn rate maps to this steering value
    min_turn_rate: float = 0.02           # rad/s: below this the path is treated as straight
    gain: float | None = None             # steering per radian/second; None = from peak_steer
    lead_s: float = 0.25                  # the kart turns after the input, so steer earlier
    drift: bool = True
    drift_threshold: float = 0.6
    drift_min_s: float = 1.0
    laps: int = 3
    min_lap_s: float = 20.0
    lap_radius_px: float = 6.0
    lap_times: list[float] | None = None  # set to skip automatic lap detection
    merge_laps: bool = True               # fill unknown stretches from the same spot on other laps


@dataclass
class TraceReport:
    samples: int
    tracked_pct: float
    filled_pct: float
    gaps: list[tuple[float, float]]
    gain: float
    p95_turn_rate: float
    laps: list[float]
    duration: float
    merged_pct: float = 0.0               # share of samples filled in from other laps


@dataclass
class TraceResult:
    timeline: Timeline
    report: TraceReport
    times: np.ndarray                     # seconds since the start of the trace
    x: np.ndarray                         # smoothed path, frame pixels (NaN where unknown)
    y: np.ndarray
    steer_grid: np.ndarray                # the timeline's steering samples
    extras: dict = field(default_factory=dict)


# ----------------------------------------------------------------- video input

def iter_video_frames(path, start_s: float = 0.0, end_s: float | None = None,
                      stride: int = 1) -> Iterator[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        first = int(round(start_s * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first
        while True:
            t = index / fps
            if end_s is not None and t > end_s:
                return
            if not cap.grab():
                return
            if (index - first) % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    return
                yield t, frame
            index += 1
    finally:
        cap.release()


def video_info(path) -> tuple[float, float, int, int]:
    """(fps, duration in seconds, width, height)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        return (fps, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps,
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def cut_template(path, time_s: float, box: tuple[int, int, int, int]) -> np.ndarray:
    """Color (BGR) crop of the racer's icon from one video frame (x, y, w, h).

    Matching in color tells the racer's icon from the other racers' similar faces."""
    x, y, w, h = box
    for _, frame in iter_video_frames(path, time_s):
        if x < 0 or y < 0 or w < 4 or h < 4 or y + h > frame.shape[0] or x + w > frame.shape[1]:
            raise ValueError(f"Template box {box} does not fit the {frame.shape[1]}x{frame.shape[0]} frame")
        return frame[y:y + h, x:x + w].copy()
    raise ValueError(f"Cannot read a frame at {time_s} s")


# -------------------------------------------------------------------- tracking

def _best_match(window: np.ndarray, template: np.ndarray) -> tuple[float, float, float]:
    """(score, x, y) of the best template position in the window, with sub-pixel refinement."""
    result = np.nan_to_num(cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED),
                           nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, (px, py) = cv2.minMaxLoc(result)

    def refine(a: float, b: float, c: float) -> float:
        denom = a - 2 * b + c
        return 0.0 if abs(denom) < 1e-9 else 0.5 * (a - c) / denom

    dx = refine(result[py, px - 1], score, result[py, px + 1]) if 0 < px < result.shape[1] - 1 else 0.0
    dy = refine(result[py - 1, px], score, result[py + 1, px]) if 0 < py < result.shape[0] - 1 else 0.0
    return float(score), px + dx, py + dy


def track_icon(frames: Iterable[tuple[float, np.ndarray]], template: np.ndarray,
               cfg: TraceConfig) -> tuple[list[float], list[TracePoint | None]]:
    """Follow the icon through the frames. Returns every sample time and its point (None if lost)."""
    rx, ry, rw, rh = cfg.roi
    th, tw = template.shape[:2]
    if rw < tw or rh < th:
        raise ValueError("The minimap region is smaller than the template")
    color = template.ndim == 3                 # match in color when the template has color
    last: tuple[float, float] | None = None   # icon center, in minimap coordinates
    lost = 0
    times: list[float] = []
    points: list[TracePoint | None] = []
    for t, frame in frames:
        if color and frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif not color and frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi = frame[ry:ry + rh, rx:rx + rw]
        found: tuple[float, float, float] | None = None
        if last is not None:
            r = min(cfg.max_search_px, cfg.search_radius_px * (1 + lost))   # widens while lost
            x0 = max(0, int(last[0] - tw / 2) - r)
            y0 = max(0, int(last[1] - th / 2) - r)
            x1 = min(rw, int(last[0] + tw / 2) + r + 1)
            y1 = min(rh, int(last[1] + th / 2) + r + 1)
            if x1 - x0 >= tw and y1 - y0 >= th:
                score, mx, my = _best_match(roi[y0:y1, x0:x1], template)
                if score >= cfg.local_min_score:
                    found = (score, x0 + mx, y0 + my)
        else:
            score, mx, my = _best_match(roi, template)
            if score >= cfg.global_min_score:
                found = (score, mx, my)
        times.append(t)
        if found is None:
            points.append(None)
            lost += 1
            if lost >= cfg.reacquire_after:
                last = None
        else:
            score, mx, my = found
            cx, cy = mx + tw / 2, my + th / 2
            last, lost = (cx, cy), 0
            points.append(TracePoint(t, rx + cx, ry + cy, score))
    return times, points


# ------------------------------------------------------------ path -> timeline

def _smooth(values: np.ndarray, sigma_samples: float, min_weight: float = 0.5) -> np.ndarray:
    """Gaussian smoothing that ignores NaNs; positions with too little nearby data stay NaN."""
    if sigma_samples <= 0:
        return values.copy()
    radius = max(1, int(3 * sigma_samples))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma_samples) ** 2)
    kernel /= kernel.sum()
    valid = ~np.isnan(values)
    num = np.convolve(np.where(valid, values, 0.0), kernel, mode="same")
    den = np.convolve(valid.astype(float), kernel, mode="same")
    out = np.full_like(values, np.nan)
    ok = den >= min_weight
    out[ok] = num[ok] / den[ok]
    return out


def _fill_gaps(t: np.ndarray, v: np.ndarray, max_gap_s: float) -> np.ndarray:
    out = v.copy()
    valid = ~np.isnan(v)
    if valid.sum() < 2:
        return out
    idx = np.flatnonzero(valid)
    interp = np.interp(t, t[idx], v[idx])
    first, last = idx[0], idx[-1]
    i = first
    while i <= last:
        if valid[i]:
            i += 1
            continue
        j = i
        while not valid[j]:
            j += 1
        if t[j] - t[i - 1] <= max_gap_s:
            out[i:j] = interp[i:j]
        i = j
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b) where mask is True."""
    edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _find_laps(t: np.ndarray, x: np.ndarray, y: np.ndarray, cfg: BuildConfig) -> list[float]:
    valid = ~(np.isnan(x) | np.isnan(y))
    if valid.sum() < 10:
        return []
    dt = float(np.median(np.diff(t)))
    # The grid sits at the lap line, so each return to the start position is a lap crossing.
    first = np.flatnonzero(valid)[: max(3, int(1.0 / dt))]
    p0 = np.array([np.median(x[first]), np.median(y[first])])
    dist = np.hypot(x - p0[0], y - p0[1])
    near = valid & (dist < cfg.lap_radius_px)
    laps: list[float] = []
    for a, b in _runs(near):
        crossing = float(t[a + int(np.argmin(dist[a:b]))])
        if crossing - t[first[0]] < cfg.min_lap_s or (laps and crossing - laps[-1] < cfg.min_lap_s):
            continue
        laps.append(round(crossing, 3))
        if len(laps) == cfg.laps:
            break
    return laps


def fill_from_other_laps(t: np.ndarray, steer: np.ndarray, laps: list[float]) -> tuple[np.ndarray, int]:
    """Replace unknown (NaN) steering with the median of the same spot on the other laps.

    Laps are the segments between the start and each lap-line crossing, compared by how far
    through the lap each sample is. Known values are never changed."""
    bounds = [float(t[0])] + [float(x) for x in laps]
    segments = [(a, b) for a, b in zip(bounds, bounds[1:]) if b - a > 1.0]
    if len(segments) < 2:
        return steer, 0
    out = steer.copy()
    dt = float(np.median(np.diff(t)))
    filled = 0
    for i, (a, b) in enumerate(segments):
        lo, hi = np.searchsorted(t, a), np.searchsorted(t, b)
        for j in range(lo, hi):
            if not np.isnan(steer[j]):
                continue
            phase = (t[j] - a) / (b - a)
            others = []
            for k, (c, d) in enumerate(segments):
                if k == i:
                    continue
                idx = int(round((c + phase * (d - c) - t[0]) / dt))
                if 0 <= idx < len(steer) and not np.isnan(steer[idx]):
                    others.append(steer[idx])
            if others:
                out[j] = float(np.median(others))
                filled += 1
    return out, filled


def build_timeline(times: list[float], points: list[TracePoint | None],
                   cfg: BuildConfig) -> TraceResult:
    if len(times) < 10:
        raise ValueError("Too few frames to build a timeline")
    t = np.asarray(times, dtype=float) - times[0]
    dt = float(np.median(np.diff(t)))
    x = np.array([p.x if p else np.nan for p in points])
    y = np.array([p.y if p else np.nan for p in points])
    tracked = ~np.isnan(x)
    if tracked.sum() < 10:
        raise ValueError("The icon was found in too few frames: check the minimap region and template")

    x, y = _fill_gaps(t, x, cfg.max_gap_s), _fill_gaps(t, y, cfg.max_gap_s)
    filled = ~np.isnan(x)
    sigma = cfg.pos_sigma_s / dt
    xs, ys = _smooth(x, sigma), _smooth(y, sigma)

    vx, vy = np.gradient(xs, dt), np.gradient(ys, dt)
    ax, ay = np.gradient(vx, dt), np.gradient(vy, dt)
    speed2 = vx ** 2 + vy ** 2
    with np.errstate(all="ignore"):
        omega = (vx * ay - vy * ax) / speed2            # heading change in radians per second
    omega[np.sqrt(speed2) < cfg.min_speed] = np.nan
    omega = _smooth(omega, cfg.yaw_sigma_s / dt)

    usable = np.abs(omega[~np.isnan(omega)])
    p95 = float(np.percentile(usable, 95)) if len(usable) else 0.0
    if cfg.gain is not None:
        gain = cfg.gain
    else:
        gain = cfg.peak_steer / p95 if p95 >= cfg.min_turn_rate else 0.0   # no real turning: no steering
    raw_steer = gain * omega
    laps = list(cfg.lap_times) if cfg.lap_times is not None else _find_laps(t, xs, ys, cfg)
    merged = 0
    if cfg.merge_laps and len(laps) >= 2:
        raw_steer, merged = fill_from_other_laps(t, raw_steer, laps)
    steer = np.clip(np.nan_to_num(raw_steer, nan=0.0), -1.0, 1.0)

    grid = np.arange(0.0, t[-1] + 1e-9, cfg.step_s)
    steer_grid = np.interp(grid + cfg.lead_s, t, steer)

    events = []
    if cfg.drift:
        hard = np.abs(steer_grid) >= cfg.drift_threshold
        for a, b in _runs(hard):
            if (b - a) * cfg.step_s >= cfg.drift_min_s and np.sign(steer_grid[a:b]).min() == np.sign(steer_grid[a:b]).max():
                events.append(Event(round(a * cfg.step_s, 3), "drift", round((b - a) * cfg.step_s, 3)))

    gaps = [(float(t[a]), float(t[min(b, len(t) - 1)])) for a, b in _runs(~filled)]
    timeline = Timeline(cfg.track, cfg.step_s, [round(float(s), 4) for s in steer_grid],
                        events=events, laps=laps)
    report = TraceReport(len(t), 100.0 * tracked.mean(), 100.0 * filled.mean(), gaps, float(gain),
                         p95, laps, float(t[-1]), 100.0 * merged / len(t))
    return TraceResult(timeline, report, t, xs, ys, steer_grid)


def trace_video(path, template: np.ndarray, trace: TraceConfig, build: BuildConfig,
                start_s: float, end_s: float | None = None) -> TraceResult:
    frames = iter_video_frames(path, start_s, end_s, trace.stride)
    times, points = track_icon(frames, template, trace)
    return build_timeline(times, points, build)


# --------------------------------------------------------------------- preview

def render_preview(result: TraceResult, roi: tuple[int, int, int, int], scale: int = 4) -> np.ndarray:
    """Left: the path over the minimap area, red where it steers right and blue where left.
    Right: steering over time, with lap lines. Lets a person check the trace by eye."""
    rx, ry, rw, rh = roi
    h, w = rh * scale, rw * scale
    path = np.full((h, w, 3), 35, np.uint8)
    steer = np.interp(result.times, np.arange(len(result.steer_grid)) * result.timeline.step_s,
                      result.steer_grid)
    prev = None
    for xv, yv, s in zip(result.x, result.y, steer):
        if np.isnan(xv):
            prev = None
            continue
        p = (int((xv - rx) * scale), int((yv - ry) * scale))
        color = (255, 120, 60) if s < -0.05 else (60, 90, 255) if s > 0.05 else (150, 150, 150)  # BGR
        if prev is not None:
            cv2.line(path, prev, p, color, 2)
        prev = p
    if len(result.times):
        first = next((i for i in range(len(result.x)) if not np.isnan(result.x[i])), None)
        if first is not None:
            cv2.circle(path, (int((result.x[first] - rx) * scale), int((result.y[first] - ry) * scale)),
                       6, (0, 255, 255), 2)

    pw, ph = 900, h
    plot = np.full((ph, pw, 3), 25, np.uint8)
    n = len(result.steer_grid)
    mid = ph // 2
    cv2.line(plot, (0, mid), (pw, mid), (90, 90, 90), 1)
    for i in range(1, n):
        x0, x1 = int((i - 1) / n * pw), int(i / n * pw)
        cv2.line(plot, (x0, mid - int(result.steer_grid[i - 1] * (mid - 10))),
                 (x1, mid - int(result.steer_grid[i] * (mid - 10))), (230, 230, 230), 1)
    for lap in result.timeline.laps:
        x = int(lap / max(result.timeline.duration, 1e-9) * pw)
        cv2.line(plot, (x, 0), (x, ph), (0, 200, 255), 1)
    for e in result.timeline.events:
        x0 = int(e.t / max(result.timeline.duration, 1e-9) * pw)
        x1 = int((e.t + e.duration) / max(result.timeline.duration, 1e-9) * pw)
        cv2.rectangle(plot, (x0, ph - 8), (x1, ph - 2), (80, 200, 80), -1)
    cv2.putText(plot, "steering (up = right), lap lines in orange, drift in green", (8, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return np.hstack([path, plot])


def describe(report: TraceReport) -> str:
    gaps = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in report.gaps[:8]) or "none"
    laps = ", ".join(f"{t:.1f}" for t in report.laps) or "none found"
    return (f"samples {report.samples}, icon found in {report.tracked_pct:.0f}% "
            f"({report.filled_pct:.0f}% after filling short gaps)\n"
            f"unfilled gaps: {gaps}\n"
            f"filled in from other laps: {report.merged_pct:.0f}% of samples\n"
            f"steering gain {report.gain:.3f} (95th-percentile turn rate {report.p95_turn_rate:.3f} rad/s)\n"
            f"lap lines at (s): {laps}\n"
            f"duration {report.duration:.1f} s")
