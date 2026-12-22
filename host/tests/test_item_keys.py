import pathlib
import tomllib

from wiikart.wiimote import A, LEFT, UP, Calibration, Controller, Tuning

CONFIG = pathlib.Path(__file__).resolve().parents[1] / "config.toml"


def controller() -> Controller:
    return Controller(Calibration((512, 512, 512), (612, 612, 612)), Tuning(noise_lsb=0))


def press(c: Controller, *actions: str) -> int:
    return c.update(set(actions), 0.005).buttons


def test_keys_are_bound_as_requested():
    keys = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["keys"]
    assert (keys["item"], keys["hold_item"], keys["item_back"], keys["a"]) == (["e"], ["r"], ["x"], ["g"])
    assert "half_left" not in keys and "half_right" not in keys     # half turns come from A/D now
    assert all(name not in ("left shift", "f") for codes in keys.values() for name in codes)
    names = [name for codes in keys.values() for name in codes]
    assert len(names) == len(set(names))


def test_tapping_r_holds_until_tapped_again():
    c = controller()
    assert press(c, "hold_item") & UP
    assert press(c) & UP
    assert not press(c, "hold_item") & UP     # the second tap lets go right away
    assert not press(c) & UP


def test_e_releases_a_held_item_when_let_go():
    c = controller()
    press(c, "hold_item")
    press(c)
    assert press(c, "item") & UP
    assert not press(c) & UP


def test_f_throws_backward_and_releases_a_held_item_together():
    c = controller()
    press(c, "hold_item")
    press(c)
    assert press(c, "item_back") & (UP | LEFT) == UP | LEFT
    assert press(c) & (UP | LEFT) == 0


def test_f_alone_sends_only_the_backward_direction():
    c = controller()
    assert press(c, "item_back") & (UP | LEFT) == LEFT
    assert press(c) & (UP | LEFT) == 0


def test_lost_focus_and_computer_driving_release_a_held_item():
    c = controller()
    press(c, "hold_item")
    c.release_item()
    assert not press(c) & UP
    press(c, "hold_item")
    press(c)
    assert not c.update(set(), 0.005, steer_override=0.0).buttons & UP


def test_a_button_constant_is_unchanged():
    assert press(controller(), "a") & A
