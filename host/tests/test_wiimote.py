import math
import random

import pytest

from wiikart import link, wiimote as w
from wiikart.keyboard import Bindings

REAL_CAL = bytes((0x79, 0x79, 0x7A, 0x10, 0x91, 0x91, 0x92, 0x23, 0x40, 0xE8))


def calibration():
    image = bytearray(0x1700)
    image[0x16:0x20] = REAL_CAL
    return w.Calibration.from_eeprom(bytes(image))


def controller(**kw):
    return w.Controller(calibration(), w.Tuning(noise_lsb=0, **kw), random.Random(1))


def settle(c, actions, seconds=0.5):
    state = None
    for _ in range(int(seconds * 200)):
        state = c.update(actions, 0.005)
    return state


def test_calibration_from_real_block():
    cal = calibration()
    assert cal.zero == (0x1E5, 0x1E4, 0x1E8)
    assert cal.one == (0x246, 0x244, 0x24B)


def test_bad_calibration_rejected():
    with pytest.raises(ValueError):
        w.Calibration.from_eeprom(bytes(0x1700))


def test_neutral_is_one_g_on_x():
    s = controller().update(set(), 0.005)
    assert (s.ax, s.ay, s.az) == (0x246, 0x1E4, 0x1E8)


def test_full_lock_angle_and_direction():
    cal = calibration()
    s = settle(controller(), {"steer_right"})
    assert s.steer == 1.0
    assert s.ax == cal.raw(0, math.cos(math.radians(45)))
    assert s.ay == cal.raw(1, math.sin(math.radians(45)))
    left = settle(controller(), {"steer_left"})
    assert left.ay < cal.zero[1] < s.ay


def test_flips_change_signs():
    cal = calibration()
    assert controller(gravity_sign=-1).update(set(), 0.005).ax < cal.zero[0]
    assert settle(controller(steer_sign=-1), {"steer_right"}).ay < cal.zero[1]


def test_ramp_times():
    c = controller()
    for _ in range(12):  # 60 ms of a 120 ms ramp
        s = c.update({"steer_right"}, 0.005)
    assert s.steer == pytest.approx(0.5)
    settle(c, {"steer_right"})
    for _ in range(6):  # 30 ms of a 60 ms return
        s = c.update(set(), 0.005)
    assert s.steer == pytest.approx(0.5)


def test_both_keys_at_once_from_straight_stay_centered():
    assert settle(controller(), {"steer_left", "steer_right"}).steer == 0


def test_the_other_key_during_a_turn_makes_it_a_half_turn_the_same_way():
    c = controller()
    assert settle(c, {"steer_right"}).steer == pytest.approx(1.0)
    assert settle(c, {"steer_right", "steer_left"}).steer == pytest.approx(0.5)     # D, then A: half right
    assert settle(c, {"steer_right"}).steer == pytest.approx(1.0)                   # let go of A: full again
    assert settle(c, {"steer_left"}).steer == pytest.approx(-1.0)                   # let go of D: A alone
    assert settle(c, {"steer_left", "steer_right"}).steer == pytest.approx(-0.5)    # A, then D: half left
    assert settle(c, set()).steer == 0


def test_the_other_key_in_a_drift_is_a_soft_drift_against_it():
    c = controller()
    settle(c, {"steer_right", "drift"})
    state = settle(c, {"steer_right", "steer_left", "drift"})      # right drift, then A: half left
    assert state.steer == pytest.approx(-0.5) and state.buttons & w.B
    c = controller()
    settle(c, {"steer_left", "drift"})
    assert settle(c, {"steer_left", "steer_right", "drift"}).steer == pytest.approx(0.5)   # left drift, then D


def test_letting_go_of_drift_returns_to_a_half_turn_the_same_way():
    c = controller()
    settle(c, {"steer_right", "drift"})
    settle(c, {"steer_right", "steer_left", "drift"})
    assert settle(c, {"steer_right", "steer_left"}).steer == pytest.approx(0.5)


def test_soft_drift_strength_is_a_setting():
    for share, expected in ((0.5, 0.5), (0.0, 0.0), (-0.3, -0.3)):
        c = controller(drift_other_key=share)
        settle(c, {"steer_right", "drift"})
        assert settle(c, {"steer_right", "steer_left", "drift"}).steer == pytest.approx(expected)


def test_the_shipped_config_sets_a_soft_drift():
    import pathlib
    import tomllib

    config = pathlib.Path(__file__).resolve().parents[1] / "config.toml"
    assert tomllib.loads(config.read_text(encoding="utf-8"))["steering"]["drift_other_key"] == -0.35


def test_computer_driving_clears_the_remembered_turn():
    c = controller()
    settle(c, {"steer_right"})
    c.update(set(), 0.005, steer_override=0.0)
    assert settle(c, {"steer_left", "steer_right"}).steer == 0


def test_turn_keys_report_direction_and_half():
    keys = w.TurnKeys()
    assert keys.update(False, True) == (1.0, False)
    assert keys.update(True, True) == (1.0, True)
    assert keys.update(True, False) == (-1.0, False)
    assert keys.update(True, True) == (-1.0, True)
    assert keys.update(False, False) == (0.0, False)
    assert keys.update(True, True) == (0.0, False)


def test_trick_is_an_alternating_shake():
    cal = calibration()
    c = controller(gravity_sign=-1)
    neutral = c.update(set(), 0.005).ax
    samples = [c.update({"trick"}, 0.005).ax for _ in range(40)]  # 200 ms, 4 x 40 ms half-cycles
    first, second = samples[2], samples[10]
    assert first < neutral < second              # thrust adds to the sensor's gravity reading first
    assert first == cal.raw(0, -1 - 3.0)
    assert second == cal.raw(0, -1 + 3.0)
    assert len({s > neutral for s in samples}) == 2


def test_trick_ends_and_fires_once_per_press():
    c = controller()
    neutral = c.update(set(), 0.005).ax
    c.update({"trick"}, 0.005)
    held = settle(c, {"trick"}, 0.4)             # key still down after the shake is over
    assert held.ax == neutral
    c.update(set(), 0.005)
    assert c.update({"trick"}, 0.005).ax != neutral


def test_trick_axis_cycles_and_moves_that_axis():
    c = controller()
    assert c.cycle_trick_axis() == "y"
    neutral = c.update(set(), 0.005)
    shaken = c.update({"trick"}, 0.005)
    assert shaken.ay != neutral.ay and shaken.ax == neutral.ax
    assert c.cycle_trick_axis() == "z"
    assert c.cycle_trick_axis() == "x"


def test_steer_override_is_exact_and_the_ramp_resumes():
    c = controller()
    assert c.update({"steer_left"}, 0.005, steer_override=0.7).steer == 0.7   # keys ignored
    assert c.update({"steer_left"}, 0.005).steer < 0.7                        # ramp takes over again
    assert c.update(set(), 0.005, steer_override=5.0).steer == 1.0            # clamped


def test_buttons():
    s = controller().update({"accelerate", "drift", "menu_up"}, 0.005)
    assert s.buttons == w.TWO | w.B | w.RIGHT


def test_output_stays_in_range():
    c = w.Controller(calibration(), w.Tuning(trick_g=100.0, noise_lsb=2), random.Random(2))
    for _ in range(50):
        s = c.update({"trick"}, 0.005)
        assert 0 <= s.ax <= 1023


def test_bindings():
    codes = {"w": 1, "up": 2}
    b = Bindings({"accelerate": ["w", "up"]}, codes.__getitem__)
    assert b.actions(lambda c: c == 2) == {"accelerate"}
    assert b.actions(lambda c: False) == set()


def test_telemetry_parse():
    payload = bytes((0x21, 1, 0x31, 9, 0x64, 0x01, 200, 0, 2, 0, 0, 0x11, 0x22, 0x33, 0x44, 0x55))
    t = link.Telemetry.parse(payload)
    assert t.hid and t.link and not t.rumble
    assert (t.leds, t.mode, t.last_seq, t.reports_per_s, t.states_per_s, t.bad_frames) == (1, 0x31, 9, 356, 200, 2)
    assert t.wii_addr == "00:11:22:33:44:55"
    assert link.Telemetry.parse(b"short") is None


def test_decoder_surfaces_text_between_frames():
    d = link.Decoder()
    frames = d.feed(b"HID connected\nWii set" + link.encode(link.T_TELEMETRY, bytes(16)) + b" LEDs\n")
    assert len(frames) == 1
    assert d.take_lines() == ["HID connected", "Wii set LEDs"]
