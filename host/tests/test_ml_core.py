"""ML tests that need no torch: calibration, alignment, splits, balancing and safety."""
import json
import pathlib

import cv2
import numpy as np
import pytest

from wiikart.ml.camera import Camera
from wiikart.ml.dataset import (Controls, align, apply_correction_share, balance_weights, boost_races,
                                exclude_races, move_to_training, parse_boosts, clear_ahead_labels, estimate_lag_ms,
                                find_sessions, load_session, ready_to_drive, session_view, simulate_wheelies,
                                split_sessions, stack_frames, sustained_turns, takeover_weights, wheelies_pass)
from wiikart.ml.policy import AIDriver, ControlFilter, PolicyConfig, STEER_BINS, peak_steer
from wiikart.ml.recorder import COMPLETE, ControlRecorder, new_session_dir
from wiikart.ml.screen import RECT_H, RECT_W, ScreenCalibration, tv_outline
from wiikart.ml.view import FULL, NEUTRAL, P3, P3_MAP_BOX, hide_map
from wiikart.ml.tracks import load_tracks
from wiikart.ml.worker import PictureMotion, Worker


def controls(times, steer=None, human=None, takeover=None) -> Controls:
    n = len(times)
    return Controls(np.array(times, dtype=np.int64),
                    np.array(steer if steer is not None else [0.0] * n, dtype=np.float32),
                    np.zeros((n, 4), dtype=np.float32),
                    np.array(human if human is not None else [True] * n, dtype=bool),
                    np.array(takeover if takeover is not None else [False] * n, dtype=bool))


def test_mushroom_cup_tracks_load():
    tracks = load_tracks()
    assert [t.id for t in tracks.values()] == [0, 1, 2, 3]
    assert all(t.cup == "mushroom" for t in tracks.values())


def test_calibration_flattens_the_tv_and_survives_saving(tmp_path: pathlib.Path):
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    corners = [[100, 80], [540, 100], [520, 400], [120, 380]]
    cv2.fillConvexPoly(image, np.array(corners, dtype=np.int32), (255, 255, 255))
    cal = ScreenCalibration.from_clicks([corners[2], corners[0], corners[3], corners[1]], image)
    flat = cal.rectify(image)
    assert flat.shape == (RECT_H, RECT_W, 3)
    assert flat[20:-20, 20:-20].mean() > 250
    path = tmp_path / "calibration.json"
    cal.save(path)
    assert np.allclose(ScreenCalibration.load(path).matrix, cal.matrix)


def test_moved_camera_is_noticed_but_a_changing_tv_is_not():
    rng = np.random.default_rng(1)
    room = cv2.resize(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8), (640, 480), interpolation=cv2.INTER_LINEAR)
    corners = [[200, 150], [440, 150], [440, 330], [200, 330]]
    cal = ScreenCalibration.from_clicks(corners, room)
    tv_changed = room.copy()
    tv_changed[150:330, 200:440] = 255 - tv_changed[150:330, 200:440]
    assert not cal.appears_moved(tv_changed)
    assert cal.appears_moved(np.roll(room, 120, axis=1))


def test_alignment_uses_the_control_at_arrival_and_rejects_gaps_and_ai():
    ms = 1_000_000
    c = controls([0, 10 * ms, 20 * ms, 500 * ms], human=[True, True, False, True])
    rows, valid = align(np.array([5 * ms, 25 * ms, 300 * ms], dtype=np.int64), c, offset_ms=0)
    assert rows.tolist()[:2] == [0, 2]
    assert valid.tolist() == [True, False, False]     # AI-driven, then too far from any control


def test_takeover_frames_are_weighted():
    c = controls([1_000_000_000, 2_000_000_000], takeover=[True, False])
    w = takeover_weights(np.array([0, 1_500_000_000, 3_500_000_000], dtype=np.int64), c)
    assert w[0] == 1 and w[1] > 1 and w[2] == 1


def test_split_holds_out_whole_races_per_track():
    paths = [pathlib.Path("data/a") / str(i) for i in range(6)] + [pathlib.Path("data/b/0")]
    train, val = split_sessions(paths)
    assert set(train).isdisjoint(val) and set(train) | set(val) == set(paths)
    assert sum(p.parent.name == "a" for p in val) == 2
    assert pathlib.Path("data/b/0") in train          # one race cannot be held out


def make_race(root: pathlib.Path, name: str, driver: str = "human") -> pathlib.Path:
    session = root / "luigi_circuit" / name
    session.mkdir(parents=True)
    (session / "controls.csv").write_text("t_ns,steer,buttons,trick,driver,takeover\n"
                                          f"0,0,0,0,human,0\n1,0,0,0,{driver},0\n")
    return session


def test_correction_races_always_train(tmp_path: pathlib.Path):
    human = [make_race(tmp_path, f"{i:02d}") for i in range(6)]
    correction = make_race(tmp_path, "99", "ai")
    train, val = split_sessions(human + [correction])
    assert correction in train and correction not in val
    assert val == [human[0], human[5]]


def test_new_races_do_not_change_the_held_out_races(tmp_path: pathlib.Path):
    human = [make_race(tmp_path, f"{i:02d}") for i in range(7)]
    _, before = split_sessions(human[:6])
    _, after = split_sessions(human)
    assert before == after


def test_balance_gives_tracks_equal_weight_and_lifts_rare_turns():
    tracks = np.array([0] * 90 + [1] * 10)
    bins = np.array([7] * 80 + [0] * 10 + [7] * 10)
    w = balance_weights(tracks, bins)
    assert w[tracks == 0].sum() == pytest.approx(w[tracks == 1].sum())
    assert w[85] > w[0]


def test_correction_share_is_exact_and_keeps_relative_weights():
    weights = np.array([1.0, 3.0, 2.0, 6.0, 8.0])
    mask = np.array([True, True, False, False, False])
    out = apply_correction_share(weights, mask, 0.25)
    assert out[mask].sum() / out.sum() == pytest.approx(0.25)
    assert out[1] / out[0] == pytest.approx(3.0)
    assert out[4] / out[2] == pytest.approx(4.0)
    assert weights.tolist() == [1.0, 3.0, 2.0, 6.0, 8.0]      # the input is not changed


def test_correction_share_is_safe_without_corrections_and_rejects_bad_values():
    weights = np.array([1.0, 2.0])
    assert apply_correction_share(weights, np.array([False, False]), 0.25).tolist() == [1.0, 2.0]
    assert apply_correction_share(weights, np.array([True, True]), 0.25).tolist() == [1.0, 2.0]
    for bad in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            apply_correction_share(weights, np.array([True, False]), bad)


def test_a_race_boost_scales_only_that_race_and_rejects_bad_input():
    weights = np.array([1.0, 1.0, 2.0, 2.0])
    out = boost_races(weights, np.array([0, 0, 1, 1]), ["a", "b"], parse_boosts(["b=2"]))
    assert out.tolist() == [1.0, 1.0, 4.0, 4.0] and weights.tolist() == [1.0, 1.0, 2.0, 2.0]
    with pytest.raises(ValueError):
        boost_races(weights, np.array([0, 0, 1, 1]), ["a", "b"], {"c": 2.0})
    for bad in ("b", "b=", "b=0", "b=-1", "b=x", "=2", "b=inf"):
        with pytest.raises(ValueError):
            parse_boosts([bad])


def test_a_held_out_race_can_be_moved_into_training():
    root = pathlib.Path("data/moo_moo_meadows")
    train, val = [root / "a", root / "b"], [root / "c", root / "d"]
    new_train, new_val = move_to_training(train, val, ["c"])
    assert new_train == [root / "a", root / "b", root / "c"] and new_val == [root / "d"]
    assert move_to_training(train, val, ["a"]) == (train, val)          # already training: nothing changes
    with pytest.raises(ValueError, match="No such race"):
        move_to_training(train, val, ["zzz"])


def test_excluded_races_are_left_out_and_unknown_names_fail():
    root = pathlib.Path("data/moo_moo_meadows")
    paths = [root / "a", root / "b", root / "c"]
    assert exclude_races(paths, ["b"]) == [root / "a", root / "c"]
    assert exclude_races(paths, []) == paths
    with pytest.raises(ValueError, match="No such race"):
        exclude_races(paths, ["zzz"])


def test_ready_check_requires_clear_gains_overall_and_in_turns():
    assert ready_to_drive(0.20, 0.26, 0.40, 0.89)
    assert not ready_to_drive(0.225, 0.263, 0.40, 0.89)       # not clearly better overall
    assert not ready_to_drive(0.20, 0.26, 0.50, 0.89)         # still weak in turns


def test_clear_labels_look_ahead_and_skip_unknown_windows():
    s = 1_000_000_000
    times = [i * s // 10 for i in range(61)]
    steer = [0.5 if 30 <= i < 35 else 0.0 for i in range(61)]
    human = [i < 50 for i in range(61)]
    clear, valid = clear_ahead_labels(np.array([0, s, 2 * s, 3 * s + s // 2, 4 * s], dtype=np.int64),
                                      controls(times, steer=steer, human=human))
    assert clear.tolist() == [True, False, False, False, False]     # the turn starts at 3.0 s
    assert valid.tolist() == [True, True, True, False, False]       # the last windows reach AI driving


def test_a_brief_steering_tap_is_not_a_turn_but_a_held_one_or_a_drift_is():
    ms = 1_000_000
    times = [i * 10 * ms for i in range(100)]
    steer = [0.5 if 10 <= i < 15 or 50 <= i < 80 else 0.0 for i in range(100)]   # 40 ms tap, 290 ms turn
    c = controls(times, steer=steer)
    c.buttons[90, 2] = 1                                                         # one drift row
    turning = sustained_turns(c)
    assert not turning[10:15].any() and turning[50:80].all() and turning[90]


def test_wheelie_replay_counts_decisions_followed_by_a_turn():
    n = 600
    steer, buttons = np.tile(np.eye(STEER_BINS)[7], (n, 1)), np.tile([0.9, 0, 0, 0.99], (n, 1))
    times, valid = np.arange(n) / 30, np.ones(n, dtype=bool)
    good, wrong = simulate_wheelies(steer, buttons, np.full(n, 0.95), times, np.ones(n, dtype=bool), valid)
    assert good >= 3 and wrong == 0
    total, bad = simulate_wheelies(steer, buttons, np.full(n, 0.95), times, np.zeros(n, dtype=bool), valid)
    assert total == bad == good
    assert simulate_wheelies(steer, buttons, np.full(n, 0.5), times, np.ones(n, dtype=bool), valid) == (0, 0)


def test_wheelie_check_needs_enough_decisions_and_few_mistakes():
    assert wheelies_pass(20, 1) and wheelies_pass(10, 0)
    assert not wheelies_pass(9, 0) and not wheelies_pass(20, 2)


def wheelie_filter(**kw) -> ControlFilter:
    f = ControlFilter(PolicyConfig(steer_smoothing=0, item_period_s=0, wheelie_threshold=0.8,
                                   wheelie_min_clear_s=0.4, wheelie_cooldown_s=5, **kw))
    return f


def test_wheelie_waits_for_clear_road_then_cools_down():
    f = wheelie_filter()
    straight, gas = np.eye(STEER_BINS)[7], np.array([0.9, 0, 0, 0])
    f.update(straight, gas, 0.0, 0.1)
    assert "trick" not in f.update(straight, gas, 5.0, 0.9)[1]      # clear only just started
    assert "trick" in f.update(straight, gas, 5.5, 0.9)[1]
    assert "trick" not in f.update(straight, gas, 6.0, 0.9)[1]      # cooling down
    assert "trick" in f.update(straight, gas, 10.6, 0.9)[1]


def test_wheelie_needs_gas_no_drift_straight_steering_and_a_model_that_supports_it():
    straight, turn = np.eye(STEER_BINS)[7], np.eye(STEER_BINS)[12]
    for probs, buttons, clear, kw in ((straight, [0, 0, 0, 0], 0.9, {}), (straight, [0.9, 0, 0.9, 0], 0.9, {}),
                                      (turn, [0.9, 0, 0, 0], 0.9, {}), (straight, [0.9, 0, 0, 0], None, {}),
                                      (straight, [0.9, 0, 0, 0], 0.9, {"wheelie_enabled": False})):
        f = wheelie_filter(**kw)
        f.update(probs, np.array(buttons), 0.0, clear)
        f.update(probs, np.array(buttons), 5.0, clear)
        assert "trick" not in f.update(probs, np.array(buttons), 5.5, clear)[1]


STRAIGHT = np.eye(STEER_BINS)[7]


def drive(f: ControlFilter, start: float, stop: float, motion: float, gas: float = 0.9, probs=STRAIGHT):
    """Run the filter at 30 fps. Returns (time, steer, actions) for every frame."""
    out, t = [], start
    while t < stop:
        steer, actions = f.update(probs, np.array([gas, 0, 0, 0]), t, None, motion)
        out.append((t, steer, actions))
        t += 1 / 30
    return out


def recovery_filter(**kw) -> ControlFilter:
    return ControlFilter(PolicyConfig(steer_smoothing=0, item_period_s=0, **kw))


def test_gas_waits_for_the_first_press_then_stays_on_until_reset():
    f = recovery_filter()
    assert "accelerate" not in f.update(STRAIGHT, np.array([0.1, 0, 0, 0]), 0.0)[1]
    assert "accelerate" in f.update(STRAIGHT, np.array([0.9, 0, 0, 0]), 0.1)[1]
    _, actions = f.update(STRAIGHT, np.array([0.0, 0.9, 0, 0]), 0.2)
    assert "accelerate" in actions and "brake" not in actions
    f.reset()
    assert "accelerate" not in f.update(STRAIGHT, np.array([0.1, 0, 0, 0]), 0.3)[1]


def test_a_moving_picture_never_triggers_recovery():
    f = recovery_filter()
    assert all("brake" not in a for _, _, a in drive(f, 0, 60, motion=4.5))
    assert f.recovery.count == 0


def test_a_still_countdown_never_triggers_recovery():
    f = recovery_filter()
    assert all("brake" not in a for _, _, a in drive(f, 0, 12, motion=1.0))


def test_a_still_picture_after_driving_backs_up_then_drives_again():
    f = recovery_filter()
    drive(f, 0, 8, motion=10)
    frames = drive(f, 8, 12, motion=1.0, probs=np.eye(STEER_BINS)[12])
    reversing = [(t, s) for t, s, a in frames if a == {"brake"}]
    assert reversing and reversing[0][0] == pytest.approx(9.5, abs=0.1)
    assert reversing[-1][0] - reversing[0][0] == pytest.approx(1.0, abs=0.1)
    assert all(s == pytest.approx(-0.8) for _, s in reversing)      # model wants right: wheels go left
    after = [a for t, _, a in frames if t > reversing[-1][0]]
    assert after and "accelerate" in after[0] and f.recovery.count >= 1


def test_repeated_failed_recoveries_release_everything_without_cooldown():
    f = recovery_filter(recovery_cooldown_s=0)
    drive(f, 0, 8, motion=10)
    frames = drive(f, 8, 20, motion=1.0)
    assert f.recovery.paused and f.recovery.count == 2
    assert frames[-1][1:] == (0.0, set())
    f.reset()
    assert not f.recovery.paused


def backups(frames):
    """(start time, length, steer) of each back-up in the frames."""
    out, start = [], None
    for t, s, a in frames + [(1e9, 0.0, set())]:
        if a == {"brake"} and start is None:
            start, steer = t, s
        elif a != {"brake"} and start is not None:
            out.append((start, t - start, steer))
            start = None
    return out


def test_repeat_backups_swing_the_other_way_and_last_longer():
    f = recovery_filter(recovery_max=4)
    drive(f, 0, 8, motion=10)
    found = backups(drive(f, 8, 20, motion=1.0, probs=np.eye(STEER_BINS)[12]))   # the model always wants right
    assert len(found) >= 3
    assert [s for _, _, s in found[:3]] == pytest.approx([-0.8, 0.8, -0.8])
    assert [d for _, d, _ in found[:3]] == pytest.approx([1.0, 1.5, 2.0], abs=0.1)


def test_after_giving_up_the_model_drives_then_recovery_returns():
    f = recovery_filter(recovery_max=2, recovery_cooldown_s=8.0)
    drive(f, 0, 8, motion=10)
    frames = drive(f, 8, 30, motion=1.0)
    assert not f.recovery.paused
    gave_up = backups(frames)[1][0] + 1.5           # end of the 2nd back-up
    cooling = [a for t, _, a in frames if gave_up + 1.5 < t < gave_up + 8]
    assert cooling and all(a == {"accelerate"} for a in cooling)      # driving on, not frozen
    assert any(t > gave_up + 9 for t, _, _ in backups(frames))         # watching again afterwards


def test_recovery_can_be_turned_off():
    f = recovery_filter(recovery_enabled=False)
    drive(f, 0, 8, motion=10)
    assert all("brake" not in a for _, _, a in drive(f, 8, 20, motion=1.0))


def test_picture_motion_sees_change_but_not_a_still_picture():
    rng = np.random.default_rng(0)
    still = cv2.resize(rng.integers(0, 255, (18, 32, 3), dtype=np.uint8), (640, 360))
    motion = PictureMotion()
    assert motion.update(still) is None
    for _ in range(PictureMotion.LAG_FRAMES):
        value = motion.update(still)
    assert value == pytest.approx(0, abs=0.01)
    assert motion.update(np.roll(still, 60, axis=1)) > 5


def test_steering_never_averages_left_and_right_into_straight():
    probs = np.zeros(STEER_BINS)
    probs[0], probs[-1] = 0.55, 0.45
    assert peak_steer(probs) == pytest.approx(-1.0)


def test_filter_holds_buttons_with_hysteresis_and_taps_items():
    f = ControlFilter(PolicyConfig(steer_smoothing=0, item_period_s=5, item_tap_s=0.1, steady_gas=False))
    probs = np.eye(STEER_BINS)[7]
    assert "accelerate" in f.update(probs, np.array([0.7, 0, 0, 0]), 0.0)[1]
    assert "accelerate" in f.update(probs, np.array([0.5, 0, 0, 0]), 1.0)[1]
    assert "accelerate" not in f.update(probs, np.array([0.3, 0, 0, 0]), 2.0)[1]
    assert "item" in f.update(probs, np.zeros(4), 5.05)[1]
    assert "item" not in f.update(probs, np.zeros(4), 6.0)[1]


def test_stale_missing_or_failed_commands_release_the_controls():
    d = AIDriver(200)
    assert d.output({"t_ns": 0, "steer": 1, "actions": ["accelerate"]}, 0) is None     # human drives
    d.enable()
    assert d.output({"t_ns": 0, "steer": 1, "actions": ["accelerate"]}, 100_000_000) == (1.0, {"accelerate"})
    assert d.output({"t_ns": 0, "steer": 1, "actions": ["accelerate"]}, 201_000_000) == (0.0, set())
    assert d.output(None, 0) == (0.0, set())
    assert d.output({"t_ns": 0, "steer": 1, "actions": ["accelerate"], "error": "x"}, 0) == (0.0, set())


def test_takeover_is_instant_and_marked_once():
    d = AIDriver()
    d.enable()
    d.takeover()
    assert d.output({"t_ns": 0, "steer": 1, "actions": []}, 0) is None
    assert d.pop_takeover() is True and d.pop_takeover() is False


def test_camera_reports_lost_video():
    class Dead:
        def isOpened(self): return True
        def read(self): return False, None
        def release(self): pass
    cam = Camera(Dead, retry_s=0.01).start()
    for _ in range(200):
        if cam.error:
            break
        cv2.waitKey(1)
    cam.stop()
    assert cam.error == "Camera stopped sending frames"


def test_worker_model_error_stops_ai_and_sends_a_release(tmp_path: pathlib.Path):
    from wiikart.ml.camera import CameraFrame

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    ScreenCalibration.from_clicks([[10, 10], [600, 10], [600, 400], [10, 400]], image).save(tmp_path / "c.json")

    class Cam:
        error = None
        def latest(self): return CameraFrame(1, 123, image)
        def age_ms(self): return 1.0
        def stop(self): pass

    class Broken:
        def reset(self): pass
        def __call__(self, frame): raise RuntimeError("boom")

    sent = []
    worker = Worker(Cam(), sent.append, tmp_path / "c.json", 30, Broken)
    worker.handle({"op": "ai", "on": True})
    worker.step()
    command = [m for m in sent if m["type"] == "command"][-1]
    assert not worker.ai_on and command["actions"] == [] and "boom" in command["error"]


def test_a_crashed_recording_is_not_used_for_training(tmp_path: pathlib.Path):
    for name, done in (("good", True), ("crashed", False)):
        session = tmp_path / "luigi_circuit" / name
        session.mkdir(parents=True)
        for file in ("controls.csv", "frames.csv", "video.avi"):
            (session / file).write_text("")
        if done:
            (session / COMPLETE).write_text("")
    assert [p.name for p in find_sessions(tmp_path)] == ["good"]


def test_delay_estimate_finds_a_known_delay_and_refuses_to_guess():
    t = np.arange(0, 20_000_000_000, 33_333_333, dtype=np.int64)
    rng = np.random.default_rng(3)
    knots = rng.normal(size=60)
    wave = lambda s: np.interp(s, np.linspace(0, 21, 60), knots)
    c = controls(t.tolist(), steer=wave(t / 1e9).tolist())
    delayed = wave(np.maximum(t / 1e9 - 0.12, 0))
    assert estimate_lag_ms(t, delayed, c) == pytest.approx(120, abs=15)
    assert estimate_lag_ms(t, wave(t / 1e9), c) is None       # the best match is at the search edge


def test_player_3_view_hides_only_the_map_piece():
    image = np.full((90, 160, 12), 7, dtype=np.uint8)
    assert hide_map(image, FULL) is image
    out = hide_map(image, P3)
    x0, y0, x1, y1 = P3_MAP_BOX
    assert (out[round(y0 * 90):round(y1 * 90), round(x0 * 160):] == NEUTRAL).all()
    assert (out[round(y1 * 90):] == 7).all() and (out[:, :round(x0 * 160)] == 7).all()
    assert (image == 7).all()       # the recording itself is never changed
    with pytest.raises(ValueError):
        hide_map(image, "p5")


def test_player_3_calibration_ignores_the_other_quadrants_but_notices_a_move(tmp_path: pathlib.Path):
    rng = np.random.default_rng(2)
    room = cv2.resize(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8), (640, 480), interpolation=cv2.INTER_LINEAR)
    tv = (160, 120, 480, 300)       # x0, y0, x1, y1 of the whole TV
    quadrant = [[160, 210], [320, 210], [320, 300], [160, 300]]     # bottom-left quarter
    cal = ScreenCalibration.from_clicks(quadrant, room, P3)
    assert np.allclose(tv_outline(cal.corners, P3), [[160, 120], [480, 120], [480, 300], [160, 300]], atol=0.5)
    all_quadrants_changed = room.copy()
    all_quadrants_changed[tv[1]:tv[3], tv[0]:tv[2]] = 255 - all_quadrants_changed[tv[1]:tv[3], tv[0]:tv[2]]
    assert not cal.appears_moved(all_quadrants_changed)
    assert cal.appears_moved(np.roll(room, 120, axis=1))
    cal.save(tmp_path / "p3.json")
    assert ScreenCalibration.load(tmp_path / "p3.json").view == P3


def test_older_calibrations_and_races_count_as_full_tv(tmp_path: pathlib.Path):
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    path = tmp_path / "old.json"
    ScreenCalibration.from_clicks([[10, 10], [600, 10], [600, 400], [10, 400]], image).save(path)
    data = json.loads(path.read_text())
    del data["view"]
    path.write_text(json.dumps(data))
    assert ScreenCalibration.load(path).view == FULL
    old = new_session_dir(tmp_path / "data", "luigi_circuit", {"mode": "vs_150cc"})
    split = new_session_dir(tmp_path / "data", "luigi_circuit", {"mode": "vs_150cc", "view": P3, "players": 4})
    assert session_view(old) == FULL and session_view(split) == P3


def test_training_stack_hides_the_map_like_driving_does():
    frames = np.full((6, 90, 160, 3), 50, dtype=np.uint8)
    full, split = stack_frames(frames, 5, FULL), stack_frames(frames, 5, P3)
    assert full.shape == split.shape == (12, 90, 160)
    assert (full == 50).all()
    assert (split[:, 0, -1] == NEUTRAL).all() and (split[:, -1, 0] == 50).all()


def test_recorded_session_round_trip(tmp_path: pathlib.Path):
    session = new_session_dir(tmp_path, "luigi_circuit", {"mode": "vs_150cc"})
    rec = ControlRecorder(session)
    for i in range(10):
        rec.write(i / 10, 0x0001, i == 7, "human", False, t_ns=i * 33_000_000)
    rec.close()
    (session / "frames.csv").write_text("frame,t_ns\n" + "".join(f"{i},{i * 33_000_000}\n" for i in range(10)))
    loaded = load_session(session, offset_ms=0)
    assert json.loads((session / "meta.json").read_text())["track"] == "luigi_circuit"
    assert loaded.indices.tolist() == [4, 5, 6, 7, 8, 9]       # the first frames lack history
    assert loaded.steer[0] == pytest.approx(0.4)
    assert loaded.buttons[0, 0] == 1 and loaded.buttons[3, 3] == 1   # gas, and the trick at frame 7
