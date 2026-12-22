import pytest

from wiikart.autopilot import FINISHED, IDLE, Autopilot, NudgeConfig
from wiikart.timeline import Event, Timeline


def make(**kw):
    return Autopilot(Timeline("t", 0.5, [0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0], **kw))  # 3 s long


def flat(seconds=12.0, laps=(4.0, 8.0, 12.0), step=0.1):
    return Autopilot(Timeline("flat", step, [0.0] * (int(seconds / step) + 1), laps=list(laps)))


def drive(a, start, stop, direction=0.0, half=False, tick=0.01):
    """Call output() every tick from start to stop, returning the last result."""
    out = None
    now = start
    while now < stop - 1e-9:
        out = a.output(now, direction, half)
        now += tick
    return out


def test_idle_gives_no_output_and_ignores_input():
    a = make()
    assert a.state == IDLE
    assert a.output(0.0) is None
    assert a.lap_line(1.0) is None
    assert a.cancel() is False


def test_play_follows_the_clock_and_finishes():
    a = make(events=[Event(1.0, "trick", 0.2)])
    assert a.start(100.0)
    assert a.start(100.5) is False          # already playing
    steer, actions = a.output(101.0)
    assert steer == pytest.approx(1.0) and actions == {"accelerate", "trick"}
    assert a.output(103.0) is not None      # end of the data: still inside the end pad
    assert a.output(103.6) is None
    assert a.state == FINISHED
    assert a.status(103.6).t == 0.0


def test_cancel_stops_output():
    a = make()
    a.start(0.0)
    assert a.cancel()
    assert a.state == IDLE and a.output(1.0) is None


def test_holding_a_key_nudges_the_steering_and_releasing_returns():
    a = flat()
    a.start(0.0)
    steer, _ = drive(a, 0.0, 1.0, direction=+1.0)                 # held for a second
    assert steer == pytest.approx(0.35)                           # NudgeConfig().max
    assert a.nudge == pytest.approx(0.35)
    steer, _ = drive(a, 1.0, 1.2, direction=0.0)                  # released for 0.2 s
    assert steer == pytest.approx(0.0) and a.nudge == 0.0
    steer, _ = drive(a, 1.2, 2.4, direction=-1.0)
    assert steer == pytest.approx(-0.35)


def test_nudge_ramps_in_instead_of_jumping():
    a = flat()
    a.start(0.0)
    a.output(0.0, +1.0)
    steer, _ = a.output(0.03, +1.0)
    assert 0 < steer < 0.1                                        # 30 ms into a 150 ms ramp


def test_half_steer_key_gives_a_gentler_nudge():
    a = flat()
    a.start(0.0)
    steer, _ = drive(a, 0.0, 1.0, direction=+1.0, half=True)
    assert steer == pytest.approx(0.35 * 0.5)


def test_nudge_is_added_to_the_timeline_and_clamped():
    a = Autopilot(Timeline("t", 0.1, [0.9] * 50, laps=[]), NudgeConfig(max=0.35))
    a.start(0.0)
    steer, _ = drive(a, 0.0, 1.0, direction=+1.0)
    assert steer == 1.0


def test_nudges_are_saved_at_the_lap_line_and_replayed_on_the_next_lap():
    a = flat()                                                    # laps end at 4, 8, 12 s
    a.start(0.0)
    drive(a, 0.0, 1.0)                                            # nothing
    drive(a, 1.0, 2.0, direction=+1.0)                            # nudge right during seconds 1-2
    steer, _ = drive(a, 2.0, 3.9)
    assert a.timeline.adjust == []                                # not saved until the lap line
    assert a.take_dirty() is False
    drive(a, 3.9, 4.05)                                           # the clock crosses the lap line
    assert a.take_dirty() is True and a.take_dirty() is False
    assert any("Lap 1" in m and "saved your nudges" in m for m in a.pop_messages())
    assert a.timeline.adjust and a.timeline.learned_spots() > 0

    # Same spot on lap 2 (4 s later): the learned nudge is applied without any key held.
    steer, _ = drive(a, 4.05, 5.5)                                # lap 2 time 1.45: inside the nudged stretch
    assert steer == pytest.approx(0.35, abs=0.06)
    steer, _ = drive(a, 5.5, 6.5)                                 # lap 2 time 2.5: after it
    assert steer == pytest.approx(0.0, abs=0.01)


def test_a_nudge_is_saved_a_little_earlier_than_it_was_made():
    a = Autopilot(Timeline("flat", 0.1, [0.0] * 121, laps=[6.0, 12.0]), NudgeConfig(lead_s=0.5))
    a.start(0.0)
    drive(a, 0.0, 2.0)
    drive(a, 2.0, 3.0, direction=+1.0)                            # nudged during seconds 2-3
    drive(a, 3.0, 6.1)                                            # lap line: saved
    adjust = a.timeline.adjust_at
    assert adjust(1.4) == pytest.approx(0.0, abs=0.03)            # made at 2.0: saved from 1.5 on
    assert adjust(1.9) > 0.3 and adjust(2.3) > 0.3                # inside the shifted stretch
    assert adjust(2.8) == pytest.approx(0.0, abs=0.03)            # it ended at 3.0, so saved to 2.5


def test_nudges_from_every_lap_add_up():
    a = flat()
    a.start(0.0)
    drive(a, 1.0, 2.0, direction=+1.0)
    drive(a, 2.0, 5.9)                                            # lap 1 ends, nudge saved
    first = a.timeline.adjust_at(1.5)
    drive(a, 5.9, 6.0)
    drive(a, 5.0, 5.0)
    # Lap 2: nudge the same spot again (lap time 1.0-2.0 = clock 5.0-6.0; play it live).
    b = flat()
    b.timeline.adjust = list(a.timeline.adjust)
    b.start(100.0)
    drive(b, 100.0, 104.0 + 1.0)                                  # into lap 2
    drive(b, 105.0, 106.0, direction=+1.0)
    drive(b, 106.0, 108.1)                                        # lap 2 ends, second nudge saved
    assert b.timeline.adjust_at(1.5) > first * 1.5


def test_remaining_nudges_are_saved_when_the_run_is_cancelled():
    a = flat()
    a.start(0.0)
    drive(a, 0.0, 1.0, direction=+1.0)
    assert a.take_dirty() is False
    a.cancel()
    a.commit()
    assert a.take_dirty() is True and a.timeline.adjust


def test_a_new_run_discards_nudges_that_were_never_committed():
    a = flat()
    a.start(0.0)
    drive(a, 0.0, 1.0, direction=+1.0)
    a.cancel()
    a.start(10.0)
    a.commit()
    assert a.timeline.adjust == [] and a.take_dirty() is False


def test_finishing_saves_nudges_even_without_lap_lines():
    a = Autopilot(Timeline("t", 0.1, [0.0] * 31))                 # 3 s, no lap lines: one lap
    a.start(0.0)
    drive(a, 0.0, 1.0, direction=+1.0)
    drive(a, 1.0, 3.7)                                            # past the end
    assert a.state == FINISHED
    assert a.take_dirty() is True and a.timeline.adjust


def test_nudges_after_the_final_lap_line_are_not_saved():
    a = flat(seconds=14.0, laps=(4.0, 8.0, 12.0))
    a.start(0.0)
    drive(a, 12.2, 13.0, direction=+1.0)                          # after the last lap line
    a.cancel()
    a.commit()
    assert a.timeline.adjust == [] and a.take_dirty() is False


def test_lap_line_key_resyncs_the_clock():
    a = make(laps=[1.0, 2.0])
    a.start(0.0)
    assert "Lap 1" in a.lap_line(1.3)                             # we are 0.3 s late: clock moves back
    assert a.time(1.3) == pytest.approx(1.0)
    assert a.time(2.3) == pytest.approx(2.0)
    assert "Lap 2" in a.lap_line(2.1)
    assert a.time(2.1) == pytest.approx(2.0)
    assert "ignored" in a.lap_line(3.0)
    assert a.status(3.0).laps_total == 2


def test_lap_line_key_syncs_to_the_right_line_even_after_the_clock_passed_it():
    a = make(laps=[1.0, 2.0])
    a.start(0.0)
    a.output(1.2)                                                 # the clock is already past lap line 1
    assert "Lap 1" in a.lap_line(1.3)                             # the press is still for lap line 1
    assert a.time(1.3) == pytest.approx(1.0)
    assert a.status(1.3).laps_done == 1


def test_lap_line_key_saves_nudges_when_it_moves_the_clock_past_the_line():
    a = flat()
    a.start(0.0)
    drive(a, 1.0, 2.0, direction=+1.0)
    a.output(2.5)
    assert a.lap_line(2.5)                                        # pressed early: clock jumps to 4.0
    assert a.take_dirty() is True and a.timeline.adjust
