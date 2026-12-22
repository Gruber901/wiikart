import numpy as np

from wiikart.sim.distill import LabelWriter, brake_targets, load_labels, measure_lag, nearest_shown, pair_frames, thumb


def _scene(n, seed=0):
    """A smoothly changing random picture sequence, like driving."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n // 10 + 2, 9, 16))
    t = np.arange(n) / 10
    i = t.astype(int)
    w = (t - i)[:, None, None]
    return ((1 - w) * base[i] + w * base[i + 1])


def test_measure_lag_finds_the_tv_and_camera_delay():
    n = 1800                                                   # one minute of decisions at 30 Hz
    sim_t = (np.arange(n) * 33.333e6).astype(np.int64) + 10**12
    sim = _scene(n)
    sim_thumbs = np.clip(sim * 40 + 128, 0, 255).astype(np.uint8)
    # The camera runs at its own rate, sees each frame 180 ms later, darker, low contrast and noisy.
    cam_t = (np.arange(int(n * 29.5 / 30)) * (1e9 / 29.5)).astype(np.int64) + 10**12 + 50_000_000
    j, ok = nearest_shown(cam_t - 180_000_000, sim_t, 50)
    rng = np.random.default_rng(1)
    cam = sim[j] * 0.6 + rng.normal(scale=0.3, size=sim[j].shape)
    cam_thumbs = np.clip(cam * 30 + 90, 0, 255).astype(np.uint8)
    m = measure_lag(cam_t[ok], cam_thumbs[ok], sim_t, sim_thumbs)
    assert abs(m.lag_ms - 180) <= 35
    assert m.score - m.runner_up > 0.05


def test_pairs_skip_frames_outside_labeled_runs():
    sim_t = np.array([0, 33, 66, 100, 1000, 1033], dtype=np.int64) * 1_000_000
    cam_t = np.array([10, 40, 80, 120, 500, 900, 1050, 1080, 1110, 1140], dtype=np.int64) * 1_000_000
    cam_idx, dec = pair_frames(cam_t, sim_t, lag_ms=0, max_gap_ms=50, stack=1)
    # 500 and 900 ms show nothing labeled (a reset); 1110 and 1140 are too long after the last decision.
    assert list(cam_idx) == [0, 1, 2, 3, 6, 7]
    assert list(dec) == [0, 1, 2, 3, 5, 5]
    cam_idx, _ = pair_frames(cam_t, sim_t, lag_ms=0, max_gap_ms=50, stack=4)
    assert 0 not in cam_idx and 3 in cam_idx                # the first frames have no full stack


def test_label_writer_round_trip(tmp_path):
    w = LabelWriter(tmp_path / "labels.npz")
    img = np.zeros((90, 160, 3), np.uint8)
    for k in range(3):
        w.add(k * 1000, np.full(15, 1 / 15), [0.9, 0.0, 0.2, 0.0], img + k, 0, k == 2, 5)
    w.save()
    z = load_labels(tmp_path)
    assert z["t_ns"].tolist() == [0, 1000, 2000]
    assert z["steer_p"].shape == (3, 15) and z["button_p"].shape == (3, 4)
    assert z["thumb"].shape == (3, 9, 16) and z["student_drove"].tolist() == [False, False, True]
    assert thumb(img).shape == (9, 16)


def test_label_writer_keeps_speed(tmp_path):
    w = LabelWriter(tmp_path / "labels.npz")
    img = np.zeros((90, 160, 3), np.uint8)
    w.add(0, np.full(15, 1 / 15), [0.9, 0.7, 0.2, 0.0], img, 0, False, 5, speed=3.5, completion=1.25)
    w.add(1, np.full(15, 1 / 15), [0.9, 0.7, 0.2, 0.0], img, 0, False, 5)
    w.save()
    z = load_labels(tmp_path)
    assert z["speed"][0] == 3.5 and np.isnan(z["speed"][1])
    assert z["completion"][0] == 1.25 and np.isnan(z["completion"][1])


def test_brake_targets_only_when_slow():
    button_p = np.array([[1, 0.8, 0, 0], [1, 0.8, 0, 0], [1, 0.6, 0, 0], [1, 0.9, 0, 0]], np.float32)
    out = brake_targets(button_p, np.array([5.0, 70.0, -15.0, np.nan], np.float32))
    assert out.tolist() == [np.float32(0.8), 0.0, np.float32(0.6), np.float32(0.9)]
    assert np.isnan(brake_targets(button_p, None)).all()
