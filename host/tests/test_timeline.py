import json

import pytest

from wiikart.timeline import MAX_ADJUST, Event, Timeline


def ramp_timeline(**kw):
    # steer = 0, 0.2, 0.4, ... at a 0.5 s step
    return Timeline("t", 0.5, [0.0, 0.2, 0.4, 0.6, 0.8], **kw)


def three_laps():
    # 30 s of flat steering, lap lines at 10, 20 and 30 s
    return Timeline("laps", 0.1, [0.0] * 301, laps=[10.0, 20.0, 30.0])


def nudge_samples(start, seconds, value, dt=0.01):
    return [(start + i * dt, value, dt) for i in range(round(seconds / dt))]


def test_duration_and_interpolation():
    tl = ramp_timeline()
    assert tl.duration == 2.0
    assert tl.steer_at(0.0) == 0.0
    assert tl.steer_at(0.25) == pytest.approx(0.1)
    assert tl.steer_at(1.0) == pytest.approx(0.4)
    assert tl.steer_at(-5) == 0.0          # before the start
    assert tl.steer_at(99) == 0.8          # after the end holds the last sample


def test_actions_hold_and_events():
    tl = ramp_timeline(events=[Event(1.0, "trick", 0.2), Event(1.5, "drift", 0.3)])
    assert tl.actions_at(0.5) == {"accelerate"}
    assert tl.actions_at(1.1) == {"accelerate", "trick"}
    assert tl.actions_at(1.2) == {"accelerate"}            # event end is exclusive
    assert tl.actions_at(1.6) == {"accelerate", "drift"}


# ------------------------------------------------------------ learned nudges

def test_lap_segments():
    assert three_laps().lap_segments() == [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
    assert Timeline("t", 0.1, [0.0] * 51).lap_segments() == [(0.0, 5.0)]           # no lap lines: one lap
    assert Timeline("t", 0.1, [0.0] * 51, laps=[0.5, 5.0]).lap_segments() == [(0.5, 5.0)]  # too short to count


def test_a_nudge_is_replayed_at_the_same_spot_on_every_lap():
    tl = three_laps()
    assert tl.add_nudges(nudge_samples(4.0, 1.0, 0.3), lead_s=0.0) > 0       # lap 1, seconds 4-5
    for lap_start in (0.0, 10.0, 20.0):
        assert tl.steer_at(lap_start + 4.5) == pytest.approx(0.3, abs=0.01)
        assert tl.steer_at(lap_start + 2.0) == 0.0
        assert tl.steer_at(lap_start + 7.0) == 0.0


def test_the_lead_saves_a_nudge_earlier_than_it_was_made():
    tl = three_laps()
    tl.add_nudges(nudge_samples(4.0, 1.0, 0.3), lead_s=0.5)                  # made 4.0-5.0
    assert tl.adjust_at(3.7) == pytest.approx(0.3, abs=0.02)                 # saved 3.5-4.5
    assert tl.adjust_at(4.8) == pytest.approx(0.0, abs=0.02)


def test_nudges_add_up_and_never_exceed_the_limit():
    tl = three_laps()
    tl.add_nudges(nudge_samples(4.0, 1.0, 0.3), lead_s=0.0)
    tl.add_nudges(nudge_samples(14.0, 1.0, 0.3), lead_s=0.0)                 # same spot on lap 2
    assert tl.adjust_at(4.5) == pytest.approx(0.6, abs=0.01)
    for _ in range(5):
        tl.add_nudges(nudge_samples(4.0, 1.0, 0.3), lead_s=0.0)
    assert tl.adjust_at(4.5) == pytest.approx(MAX_ADJUST, abs=0.01)
    tl.add_nudges(nudge_samples(4.0, 1.0, -0.3), lead_s=0.0)
    assert tl.adjust_at(4.5) < MAX_ADJUST                                    # opposite nudges undo it


def test_the_output_is_still_clamped_to_full_steering():
    tl = Timeline("t", 0.1, [0.9] * 101, laps=[5.0, 10.0])
    tl.add_nudges(nudge_samples(2.0, 1.0, 0.5), lead_s=0.0)
    assert tl.steer_at(2.5) == 1.0 and tl.steer_at(2.5, with_adjust=False) == 0.9


def test_nudges_after_the_last_lap_line_are_ignored():
    tl = three_laps()
    assert tl.add_nudges(nudge_samples(30.5, 1.0, 0.3), lead_s=0.0) == 0
    assert tl.adjust == []                                                   # no empty curve is kept


def test_without_lap_lines_the_whole_run_is_one_lap():
    tl = Timeline("t", 0.1, [0.0] * 101)                                     # 10 s
    tl.add_nudges(nudge_samples(2.0, 1.0, 0.4), lead_s=0.0)
    assert tl.adjust_at(2.5) == pytest.approx(0.4, abs=0.01)
    assert tl.adjust_at(5.0) == 0.0


def test_learned_spots_and_clearing():
    tl = three_laps()
    assert tl.learned_spots() == 0
    tl.add_nudges(nudge_samples(4.0, 1.0, 0.3), lead_s=0.0)
    assert 8 <= tl.learned_spots() <= 12                                     # about one second of a lap
    tl.clear_adjust()
    assert tl.adjust == [] and tl.steer_at(4.5) == 0.0


def test_a_correction_curve_between_slices_is_smooth():
    tl = three_laps()
    tl.add_nudges(nudge_samples(4.0, 1.0, 0.3), lead_s=0.0)
    values = [tl.adjust_at(3.5 + i * 0.01) for i in range(200)]
    assert max(abs(b - a) for a, b in zip(values, values[1:])) < 0.1         # no jumps


# ------------------------------------------------------------------ storage

def test_json_round_trip_keeps_the_learned_nudges(tmp_path):
    tl = three_laps()
    tl.events = [Event(1.0, "trick", 0.1)]
    tl.add_nudges(nudge_samples(4.0, 1.0, 0.3), lead_s=0.0)
    path = tmp_path / "sub" / "t.json"
    tl.save(path)
    back = Timeline.load(path)
    assert back.steer == tl.steer and back.laps == tl.laps and back.events == tl.events
    assert back.adjust == pytest.approx(tl.adjust, abs=1e-4)
    assert not list(path.parent.glob("*.tmp"))


def test_a_timeline_without_nudges_has_no_adjust_key():
    assert "adjust" not in ramp_timeline().to_dict()


def test_old_files_with_marks_still_load():
    data = ramp_timeline().to_dict() | {"marks": [{"t": 1.0, "kind": "left"}], "mark_step": 0.15}
    tl = Timeline.from_dict(data)
    assert tl.steer_at(1.0) == pytest.approx(0.4)                            # the marks have no effect


@pytest.mark.parametrize("change", [
    {"version": 2},
    {"steer": []},
    {"steer": [0.0, "x"]},
    {"step_s": 0},
    {"hold": ["fly"]},
    {"events": [{"t": 0, "action": "fly", "duration": 1}]},
    {"events": [{"t": 0, "action": "trick", "duration": 0}]},
    {"laps": [2.0, 1.0]},
    {"adjust": "lots"},
    {"adjust": [0.1, "x"]},
])
def test_invalid_files_are_rejected(change, tmp_path):
    data = ramp_timeline().to_dict() | change
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        Timeline.load(path)


def test_not_json_is_rejected(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        Timeline.load(path)


def test_out_of_range_samples_are_clamped_on_load():
    tl = Timeline.from_dict(ramp_timeline().to_dict() | {"steer": [5, -5], "adjust": [5, -5]})
    assert tl.steer == [1.0, -1.0] and tl.adjust == [MAX_ADJUST, -MAX_ADJUST]


def test_test_weave_is_gentle_and_valid():
    tl = Timeline.test_weave()
    assert tl.duration == pytest.approx(20.0)
    assert max(abs(s) for s in tl.steer) <= 0.5
    assert tl.steer[0] == 0.0 and abs(tl.steer[-1]) < 1e-9
    assert Timeline.from_dict(tl.to_dict()).events == tl.events
