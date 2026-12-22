import numpy as np
import pytest

from wiikart.ml.items import (BEFORE_TURN, HOP, MID_TURN, QUICK_USE, STRAIGHT, TURN_ENTRY, HudRead, ItemBrain,
                              ItemRules, Vote)
from wiikart.ml.policy import STEER_BINS, ControlFilter, PolicyConfig

DT = 1 / 30


class Race:
    def __init__(self, **rules) -> None:
        self.brain = ItemBrain(ItemRules(**rules))
        self.t = 0.0

    def run(self, seconds=0.2, item="empty", place=5, lap=1, steer=0.0, drift=False, clear=0.95, conf=0.99,
            drift_prob=None, pow=False, pow_conf=0.99):
        """Feed frames and return every set of actions sent."""
        out = []
        for _ in range(max(1, round(seconds / DT))):
            read = HudRead(item, conf, place, conf if place else 0.0, lap, conf if lap else 0.0, pow, pow_conf)
            out.append(self.brain.update(read, steer, drift, clear, self.t, drift_prob))
            self.t += DT
        return out


def pressed(frames) -> bool:
    return any("item" in a for a in frames)


def test_vote_needs_agreement_and_confidence():
    v = Vote(5, 4, 0.8)
    assert [v.update("star", 0.9) for _ in range(3)][-1] is None
    assert v.update("star", 0.9) == "star"
    v.reset()
    assert [v.update("star", 0.5) for _ in range(5)][-1] is None


@pytest.mark.parametrize("item", ["roulette", "unknown", "empty"])
def test_no_press_without_a_real_item(item):
    assert not pressed(Race().run(1.0, item=item))


def test_flickering_read_never_acts():
    race = Race()
    for k in range(40):
        assert not pressed(race.run(DT, item="star" if k % 2 else "pow"))


@pytest.mark.parametrize("item", sorted(QUICK_USE) + ["star", "mega_mushroom"])
@pytest.mark.parametrize("place", [1, 12])
def test_immediate_items_ignore_place_and_road(item, place):
    assert pressed(Race().run(0.3, item=item, place=place, steer=0.9, clear=0.0))


def test_fake_item_box_is_tapped_and_never_dragged():
    race = Race()
    frames = race.run(0.5, item="fake_item_box", clear=0.0)
    assert pressed(frames)
    assert not frames[-1]
    assert race.brain._drag is None


@pytest.mark.parametrize("item", ["banana", "green_shell"])
def test_shield_drags_then_throws_back_after_max_hold(item):
    race = Race(max_hold_s=1.0)
    assert race.run(0.5, item=item)[-1] == {"item"}
    frames = race.run(0.8, item=item)
    assert any(a == {"item", "item_back"} for a in frames)
    assert any(a == {"item_back"} for a in frames)
    assert race.brain._drag is None


def test_drag_waits_for_calm_road_after_max_hold():
    race = Race(max_hold_s=0.5)
    race.run(0.3, item="banana")
    assert race.run(1.0, item="banana", clear=0.1)[-1] == {"item"}


def test_uncertain_read_keeps_the_drag():
    race = Race(max_hold_s=100)
    race.run(0.3, item="banana")
    assert all(a == {"item"} for a in race.run(1.0, item="unknown", conf=0.2))


def test_red_fires_forward_unless_first():
    assert pressed(Race().run(0.3, item="red_shell", place=2))
    assert not pressed(Race().run(0.3, item="red_shell", place=2, clear=0.1))
    leader = Race()
    assert leader.run(0.5, item="red_shell", place=1)[-1] == {"item"}
    assert leader.brain._drag == "red_shell"


def test_dragged_red_fires_after_losing_first():
    race = Race()
    race.run(0.4, item="red_shell", place=1)
    assert not race.run(0.4, item="red_shell", place=2)[-1]
    assert race.brain._drag is None


def test_red_waits_when_place_is_unreadable():
    assert not pressed(Race().run(0.5, item="red_shell", place=None))


def test_triple_green_orbits_then_throws_one_at_a_time():
    race = Race(max_hold_s=1.0, use_cooldown_s=0.1)
    assert pressed(race.run(0.3, item="triple_green"))
    assert race.brain._stock == "green" and race.brain._stock_active
    assert not pressed(race.run(0.3, item="triple_green"))
    frames = race.run(1.0, item="triple_green")
    assert any("item_back" in a for a in frames)
    assert race.brain._stock_count == 2


def test_triple_red_orbits_in_first_and_fires_after():
    race = Race(use_cooldown_s=0.1)
    race.run(0.4, item="triple_red", place=1)
    assert race.brain._stock_count == 3
    assert not pressed(race.run(0.4, item="triple_red", place=1))
    assert pressed(race.run(0.4, item="triple_red", place=3))
    assert race.brain._stock_count < 3


@pytest.mark.parametrize("item", ["mushroom", "golden_mushroom", "triple_mushroom"])
def test_boosts_blocked_before_a_turn(item):
    race = Race()
    assert not pressed(race.run(2.0, item=item, clear=0.2))
    assert race.brain.phase == BEFORE_TURN


@pytest.mark.parametrize("item", ["mushroom", "golden_mushroom", "triple_mushroom"])
def test_boosts_blocked_on_turn_entry_then_allowed_mid_turn(item):
    race = Race(mid_turn_s=0.4)
    assert not pressed(race.run(0.3, item=item, steer=0.8, clear=0.1))
    assert race.brain.phase == TURN_ENTRY
    assert pressed(race.run(0.3, item=item, steer=0.8, clear=0.1))
    assert race.brain.phase == MID_TURN


@pytest.mark.parametrize("item", ["mushroom", "golden_mushroom", "triple_mushroom"])
def test_boosts_allowed_after_turn_or_on_straight(item):
    race = Race()
    assert pressed(race.run(0.3, item=item, clear=0.95))
    assert race.brain.phase == STRAIGHT


def test_no_timer_overrides_the_before_turn_block():
    assert not pressed(Race(max_hold_s=0.1).run(30.0, item="mushroom", clear=0.1))


def presses(frames) -> int:
    return sum("item" in b and "item" not in a for a, b in zip([set()] + frames, frames))


def test_red_mushrooms_wait_three_seconds_between_uses():
    race = Race()
    assert pressed(race.run(0.3, item="mushroom"))
    race.run(0.3, item="empty")
    assert not pressed(race.run(2.0, item="mushroom"))      # about 2.6 s after the first
    assert pressed(race.run(1.0, item="mushroom"))


def test_triple_mushroom_spaces_its_boosts_three_seconds_apart():
    race = Race()
    frames = race.run(7.0, item="triple_mushroom")
    assert presses(frames) == 3


def test_golden_mushroom_ignores_the_red_mushroom_gap():
    race = Race(golden_repeat_s=0.3)
    assert pressed(race.run(0.3, item="mushroom"))
    race.run(1.3, item="empty")         # past the short pause after any press, inside the 3 s red gap
    assert pressed(race.run(0.5, item="golden_mushroom"))
    assert presses(race.run(2.0, item="golden_mushroom")) >= 3


def test_gap_waits_for_the_boost_window_too():
    race = Race()
    race.run(0.3, item="mushroom")
    race.run(0.3, item="empty")
    assert not pressed(race.run(4.0, item="mushroom", clear=0.1))     # gap over, but before a turn
    assert pressed(race.run(0.3, item="mushroom", clear=0.95))


MUSHROOMS = ["mushroom", "golden_mushroom", "triple_mushroom", "mega_mushroom"]


@pytest.mark.parametrize("item", MUSHROOMS)
def test_no_mushroom_during_or_right_after_a_hop(item):
    race = Race()
    assert not pressed(race.run(0.4, item=item, drift=True, steer=0.8, clear=0.1))     # the hop itself
    assert race.brain.phase == HOP
    assert not pressed(race.run(0.5, item=item, clear=0.95))                           # right after it
    assert pressed(race.run(1.0, item=item, clear=0.95))                               # the window is over


@pytest.mark.parametrize("item", MUSHROOMS)
def test_no_mushroom_when_a_hop_is_about_to_start(item):
    race = Race()
    assert not pressed(race.run(1.0, item=item, drift_prob=0.5))
    assert race.brain.phase == HOP
    assert pressed(race.run(0.3, item=item, drift_prob=0.05))


def test_a_long_drift_allows_a_mushroom_once_the_hop_is_over():
    race = Race()
    assert not pressed(race.run(0.9, item="mushroom", drift=True, steer=0.8, clear=0.1))
    assert pressed(race.run(0.6, item="mushroom", drift=True, steer=0.8, clear=0.1))
    assert race.brain.phase == MID_TURN


def test_a_new_hop_restarts_the_window():
    race = Race()
    race.run(0.2, drift=True)
    race.run(1.5, drift=False)
    assert race.brain.phase != HOP
    race.run(0.2, drift=True)
    assert race.brain.phase == HOP
    assert not pressed(race.run(0.5, item="mushroom"))


def shakes(frames) -> int:
    return sum("trick" in b and "trick" not in a for a, b in zip([set()] + frames, frames))


def test_pow_waits_one_second_then_presses_five_times_a_second():
    race = Race()
    assert shakes(race.run(0.9, pow=True)) == 0
    assert 4 <= shakes(race.run(1.0, pow=True)) <= 6


def test_pow_keeps_pressing_a_little_after_the_sign_is_gone():
    race = Race()
    first = race.run(1.05, pow=True)
    after = race.run(1.5, pow=False)
    assert 2 <= shakes(first + after) <= 4
    assert shakes(after[-12:]) == 0


def test_pow_stops_after_two_seconds_and_dodges_once():
    race = Race()
    frames = race.run(6.0, pow=True)
    assert 9 <= shakes(frames) <= 11
    assert shakes(frames[-60:]) == 0        # the same POW never starts a second dodge


def test_a_new_pow_gets_a_new_dodge():
    race = Race()
    race.run(4.0, pow=True)
    race.run(2.5, pow=False)
    assert shakes(race.run(2.0, pow=True)) >= 4


def test_a_fading_sign_that_flickers_back_is_not_a_second_pow():
    race = Race()
    first = race.run(2.5, pow=True)
    race.run(1.0, pow=False)
    assert shakes(first) >= 3
    assert shakes(race.run(3.0, pow=True)) == 0


def test_our_own_pow_is_never_dodged():
    race = Race()
    assert pressed(race.run(0.3, item="pow"))
    assert shakes(race.run(3.0, pow=True)) == 0


def test_uncertain_pow_reads_never_shake():
    assert shakes(Race().run(3.0, pow=True, pow_conf=0.5)) == 0


def test_pow_flicker_does_not_start_a_dodge():
    race = Race()
    for k in range(60):
        assert "trick" not in race.run(DT, pow=k % 3 == 0)[0]


def test_stuck_recovery_keeps_the_pow_dodge():
    f = smart_filter()
    probs = np.zeros(STEER_BINS)
    probs[STEER_BINS // 2] = 1
    gas = np.array([0.9, 0, 0, 0])
    t = 0.0
    for _ in range(60):
        f.update(probs, gas, t, 0.95, 10.0, HudRead("empty", 0.99, pow=False, pow_conf=0.99))
        t += DT
    both = False
    for _ in range(90):
        _, actions = f.update(probs, gas, t, 0.95, 0.5, HudRead("empty", 0.99, pow=True, pow_conf=0.99))
        t += DT
        both |= {"brake", "trick"} <= actions
    assert both


def test_golden_repeats_while_window_is_open():
    race = Race(golden_repeat_s=0.3)
    frames = race.run(2.0, item="golden_mushroom")
    presses = sum("item" in b and "item" not in a for a, b in zip([set()] + frames, frames))
    assert presses >= 3


@pytest.mark.parametrize("place,fires", [(1, True), (6, True), (7, False), (12, False)])
def test_bullet_on_lap_one_needs_sixth_or_better(place, fires):
    assert pressed(Race().run(0.4, item="bullet_bill", place=place, lap=1)) is fires


def test_bullet_fires_on_reaching_sixth():
    race = Race()
    assert not pressed(race.run(0.4, item="bullet_bill", place=7, lap=1))
    assert pressed(race.run(0.4, item="bullet_bill", place=6, lap=1))


def test_bullet_fires_when_lap_two_begins():
    race = Race()
    assert not pressed(race.run(0.4, item="bullet_bill", place=9, lap=1))
    assert pressed(race.run(0.4, item="bullet_bill", place=9, lap=2))


@pytest.mark.parametrize("lap", [2, 3])
def test_bullet_fires_at_once_on_later_laps(lap):
    assert pressed(Race().run(0.4, item="bullet_bill", place=12, lap=lap))


@pytest.mark.parametrize("place,lap", [(None, 1), (3, None)])
def test_bullet_waits_on_unreadable_lap_or_place(place, lap):
    assert not pressed(Race().run(0.5, item="bullet_bill", place=place, lap=lap))


@pytest.mark.parametrize("place,back", [(1, True), (3, True), (4, False), (12, False)])
def test_bob_omb_direction(place, back):
    frames = Race().run(0.5, item="bob_omb", place=place)
    assert pressed(frames)
    assert any("item_back" in a for a in frames) is back


def smart_filter(**rules) -> ControlFilter:
    return ControlFilter(PolicyConfig(steer_smoothing=0, item_mode="smart", item_rules=rules,
                                      stuck_after_s=0.5, recovery_arm_s=1.0))


def test_smart_mode_replaces_the_timer():
    f = smart_filter()
    probs = np.zeros(STEER_BINS)
    probs[STEER_BINS // 2] = 1
    for k in range(400):
        _, actions = f.update(probs, np.array([0.9, 0, 0, 0]), k / 30, 0.95, 10.0, HudRead("empty", 0.99))
        assert "item" not in actions


def test_stuck_recovery_keeps_a_dragged_item():
    f = smart_filter(max_hold_s=100)
    probs = np.zeros(STEER_BINS)
    probs[STEER_BINS // 2] = 1
    read = HudRead("banana", 0.99, 5, 0.99, 1, 0.99)
    gas = np.array([0.9, 0, 0, 0])
    t = 0.0
    for _ in range(60):
        f.update(probs, gas, t, 0.95, 10.0, read)
        t += DT
    reversed_with_item = False
    for _ in range(40):
        _, actions = f.update(probs, gas, t, 0.95, 0.5, read)
        t += DT
        if "brake" in actions:
            reversed_with_item = True
            assert "item" in actions
    assert reversed_with_item


def test_timer_mode_is_unchanged():
    f = ControlFilter(PolicyConfig(steer_smoothing=0, item_period_s=5, item_tap_s=0.1))
    probs = np.zeros(STEER_BINS)
    probs[STEER_BINS // 2] = 1
    f.update(probs, np.zeros(4), 0.0)
    assert "item" in f.update(probs, np.zeros(4), 5.05)[1]
