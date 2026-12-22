import math

import cv2
import numpy as np
import pytest

from wiikart import tracing as tr
from wiikart.timeline import Timeline

ROI = (100, 60, 200, 160)
ICON_W, ICON_H = 16, 20
CENTER = (200.0, 140.0)


def pattern(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (ICON_H, ICON_W)).astype(np.uint8), (3, 3), 0)


ICON = pattern(1)


def paste(frame: np.ndarray, pat: np.ndarray, cx: float, cy: float) -> None:
    x, y = int(round(cx - ICON_W / 2)), int(round(cy - ICON_H / 2))
    frame[y:y + ICON_H, x:x + ICON_W] = pat


def make_frame(icon_xy=None, others=(), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.tile(np.linspace(40, 120, 320, dtype=np.float32), (240, 1)) + rng.normal(0, 6, (240, 320))
    frame = np.clip(base, 0, 255).astype(np.uint8)
    for (px, py), pat in others:
        paste(frame, pat, px, py)
    if icon_xy is not None:
        paste(frame, ICON, *icon_xy)
    return frame


def circle_xy(t: float, period: float = 6.0, cw: bool = True, radius: float = 40.0) -> tuple[float, float]:
    phi = 2 * math.pi * t / period * (1 if cw else -1)   # image y points down: this is clockwise
    return CENTER[0] + radius * math.cos(phi), CENTER[1] + radius * math.sin(phi)


def circle_points(seconds=20.0, dt=0.1, period=6.0, cw=True, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    times = [i * dt for i in range(int(round(seconds / dt)) + 1)]
    points = []
    for t in times:
        x, y = circle_xy(t, period, cw)
        points.append(tr.TracePoint(t, x + rng.normal(0, noise), y + rng.normal(0, noise), 0.9))
    return times, points


def middle(values, margin=100):
    # The first and last ~2 s are distorted by smoothing at the ends, so judge the middle only.
    return np.asarray(values[margin:-margin])


# ----------------------------------------------------------------- tracking

def test_tracks_a_moving_icon_among_lookalikes():
    decoys = [((150, 100), pattern(2)), ((250, 180), pattern(3))]
    frames = [(i * 0.1, make_frame(circle_xy(i * 0.1), decoys, seed=i)) for i in range(60)]
    times, points = tr.track_icon(frames, ICON, tr.TraceConfig(ROI))
    assert all(p is not None for p in points)
    for t, p in zip(times, points):
        tx, ty = circle_xy(t)
        assert math.hypot(p.x - tx, p.y - ty) < 1.0


def test_does_not_jump_to_an_identical_icon_far_away():
    frames = []
    for i in range(40):
        t = i * 0.1
        others = [((130, 190), ICON)] if i >= 3 else []
        frames.append((t, make_frame(circle_xy(t), others, seed=i)))
    _, points = tr.track_icon(frames, ICON, tr.TraceConfig(ROI))
    for i, p in enumerate(points):
        tx, ty = circle_xy(i * 0.1)
        assert p is not None and math.hypot(p.x - tx, p.y - ty) < 1.0


def test_loses_the_icon_and_finds_it_again():
    def pos(i):
        x, y = circle_xy(i * 0.1, period=60.0)         # slow, like the real minimap icon
        return (x, y) if i < 45 else (x - 60, y + 20)  # reappears far away after a long absence

    hidden = set(range(10, 15)) | set(range(25, 45))
    frames = [(i * 0.1, make_frame(None if i in hidden else pos(i), seed=i)) for i in range(55)]
    _, points = tr.track_icon(frames, ICON, tr.TraceConfig(ROI))
    assert all(points[i] is None for i in hidden)
    for i in list(range(10)) + list(range(15, 25)) + list(range(45, 55)):
        p = points[i]
        assert p is not None and math.hypot(p.x - pos(i)[0], p.y - pos(i)[1]) < 1.0


def test_template_larger_than_region_is_rejected():
    with pytest.raises(ValueError, match="smaller"):
        tr.track_icon([], ICON, tr.TraceConfig((0, 0, 10, 10)))


# ------------------------------------------------------------ path -> timeline

def test_clockwise_steers_right_and_counterclockwise_steers_left():
    times, points = circle_points(cw=True, noise=0.3)
    cw = tr.build_timeline(times, points, tr.BuildConfig(track="x"))
    assert np.all(np.abs(middle(cw.timeline.steer, 80) - 0.8) < 0.05)
    times, points = circle_points(cw=False, noise=0.3)
    ccw = tr.build_timeline(times, points, tr.BuildConfig())
    assert np.all(np.abs(middle(ccw.timeline.steer, 80) + 0.8) < 0.05)


def test_straight_line_does_not_steer():
    times = [i * 0.1 for i in range(100)]
    points = [tr.TracePoint(t, 100 + 5 * t, 100.0, 0.9) for t in times]
    result = tr.build_timeline(times, points, tr.BuildConfig())
    assert max(abs(s) for s in result.timeline.steer) < 1e-6
    assert result.timeline.events == []


def test_gain_override():
    times, points = circle_points()
    result = tr.build_timeline(times, points, tr.BuildConfig(gain=0.5))
    expected = 0.5 * 2 * math.pi / 6.0
    assert np.all(np.abs(middle(result.timeline.steer, 80) - expected) < 0.02)
    assert result.report.gain == 0.5


def test_steering_is_shifted_earlier_by_the_lead():
    omega, speed = 1.0, 40.0
    radius = speed / omega
    times = [i * 0.1 for i in range(200)]
    points = []
    for t in times:
        if t < 10:
            points.append(tr.TracePoint(t, 100 + speed * t, 100.0, 0.9))
        else:
            phi = -math.pi / 2 + omega * (t - 10)        # clockwise turn starting at (100+400, 100)
            points.append(tr.TracePoint(t, 500 + radius * math.cos(phi), 100 + radius + radius * math.sin(phi), 0.9))

    def onset(lead):
        r = tr.build_timeline(times, points, tr.BuildConfig(lead_s=lead, drift=False))
        return next(i for i, s in enumerate(r.timeline.steer) if s > 0.4) * r.timeline.step_s

    assert onset(1.0) == pytest.approx(onset(0.0) - 1.0, abs=0.15)


def test_short_gaps_are_filled_and_long_ones_reported():
    times, points = circle_points(seconds=20.0, noise=0.2)
    for i in list(range(50, 55)) + list(range(80, 111)):
        points[i] = None
    result = tr.build_timeline(times, points, tr.BuildConfig())
    assert result.report.tracked_pct == pytest.approx(100 * (len(times) - 36) / len(times))
    assert result.report.filled_pct > result.report.tracked_pct
    assert len(result.report.gaps) == 1
    start, end = result.report.gaps[0]
    assert 7.5 < start < 8.5 and 10.5 < end < 11.5
    in_gap = result.timeline.steer[int(9.0 / 0.05)]
    assert in_gap == 0.0                                  # no steering where the path is unknown
    assert "unfilled gaps" in tr.describe(result.report)


def test_laps_are_found_on_a_loop():
    times, points = circle_points(seconds=20.0, noise=0.2)
    laps = tr.build_timeline(times, points, tr.BuildConfig(laps=3, min_lap_s=3.0)).timeline.laps
    assert len(laps) == 3
    assert np.allclose(np.diff(laps), 6.0, atol=0.3)


def test_unknown_stretches_are_filled_from_other_laps():
    times, points = circle_points(seconds=20.0)
    for i in range(20, 45):                                # lap 1 loses 2.5 s of the path (2.0-4.5 s)
        points[i] = None
    cfg = dict(lap_times=[6.0, 12.0, 18.0], laps=3)
    plain = tr.build_timeline(times, points, tr.BuildConfig(merge_laps=False, **cfg))
    merged = tr.build_timeline(times, points, tr.BuildConfig(merge_laps=True, **cfg))
    at = int(3.2 / 0.05)                                   # inside the lost stretch, away from its edges
    assert plain.timeline.steer[at] == 0.0                 # no data: straight
    assert merged.timeline.steer[at] == pytest.approx(0.8, abs=0.1)
    assert merged.report.merged_pct > 5 and plain.report.merged_pct == 0
    assert "other laps" in tr.describe(merged.report)


def test_filling_never_changes_known_values():
    t = np.arange(0.0, 20.0, 0.1)
    steer = np.sin(t)
    steer[30:40] = np.nan
    out, count = tr.fill_from_other_laps(t, steer, [6.0, 12.0, 18.0])
    known = ~np.isnan(steer)
    assert np.array_equal(out[known], steer[known])
    assert count == 10 and not np.isnan(out[30:40]).any()


def test_filling_needs_at_least_two_laps():
    t = np.arange(0.0, 10.0, 0.1)
    steer = np.where(t < 5, np.nan, 1.0)
    out, count = tr.fill_from_other_laps(t, steer, [8.0])
    assert count == 0 and np.isnan(out[:50]).all()


def test_manual_lap_times_win():
    times, points = circle_points()
    tl = tr.build_timeline(times, points, tr.BuildConfig(lap_times=[5.0, 11.0])).timeline
    assert tl.laps == [5.0, 11.0]


def test_hard_turns_become_drift_events():
    times, points = circle_points(seconds=20.0)
    on = tr.build_timeline(times, points, tr.BuildConfig(drift=True)).timeline
    assert on.events and all(e.action == "drift" and e.duration >= 1.0 for e in on.events)
    off = tr.build_timeline(times, points, tr.BuildConfig(drift=False)).timeline
    assert off.events == []


def test_result_is_a_valid_timeline():
    times, points = circle_points()
    tl = tr.build_timeline(times, points, tr.BuildConfig(track="rr")).timeline
    back = Timeline.from_dict(tl.to_dict())
    assert back.track == "rr" and back.steer == tl.steer and back.hold == ["accelerate"]
    assert tl.duration == pytest.approx(20.0, abs=0.1)


def test_unusable_input_is_an_error():
    with pytest.raises(ValueError, match="Too few"):
        tr.build_timeline([0.0, 0.1], [None, None], tr.BuildConfig())
    times = [i * 0.1 for i in range(50)]
    with pytest.raises(ValueError, match="too few frames"):
        tr.build_timeline(times, [None] * 50, tr.BuildConfig())


def test_preview_image_shows_the_path_and_steering():
    times, points = circle_points()
    result = tr.build_timeline(times, points, tr.BuildConfig())
    image = tr.render_preview(result, ROI)
    assert image.shape[0] == ROI[3] * 4 and image.shape[2] == 3
    assert image.any()


# ------------------------------------------------------------------- video IO

def write_video(path, frames, fps=20):
    h, w = frames[0].shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write MJPG video")
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    writer.release()


@pytest.fixture()
def circle_video(tmp_path):
    frames = [make_frame(circle_xy(i / 20), seed=i) for i in range(320)]   # 16 s at 20 fps
    path = tmp_path / "circle.avi"
    write_video(path, frames)
    return path


def test_video_info_and_frame_iteration(circle_video):
    fps, duration, w, h = tr.video_info(circle_video)
    assert (fps, w, h) == (20.0, 320, 240) and duration == pytest.approx(16.0)
    frames = list(tr.iter_video_frames(circle_video, start_s=2.0, end_s=4.0, stride=2))
    assert len(frames) == 21 and frames[0][0] == 2.0 and frames[-1][0] == pytest.approx(4.0)


def test_end_to_end_from_a_video_file(circle_video):
    x, y = circle_xy(0.0)
    box = (int(round(x - ICON_W / 2)), int(round(y - ICON_H / 2)), ICON_W, ICON_H)
    template = tr.cut_template(circle_video, 0.0, box)
    result = tr.trace_video(circle_video, template, tr.TraceConfig(ROI, stride=2),
                            tr.BuildConfig(track="video"), start_s=0.0)
    assert result.report.tracked_pct > 95
    assert np.all(np.abs(middle(result.timeline.steer, 100) - 0.8) < 0.1)   # steady steering, right turn


def test_bad_video_and_bad_template_box_are_clear_errors(circle_video, tmp_path):
    with pytest.raises(ValueError, match="Cannot open video"):
        tr.video_info(tmp_path / "missing.avi")
    with pytest.raises(ValueError, match="Cannot open video"):
        list(tr.iter_video_frames(tmp_path / "missing.avi"))
    with pytest.raises(ValueError, match="does not fit"):
        tr.cut_template(circle_video, 0.0, (310, 230, 16, 20))
    with pytest.raises(ValueError, match="Cannot read a frame"):
        tr.cut_template(circle_video, 60.0, (10, 10, 16, 20))
