import numpy as np

from wiikart.ml.policy import BUTTON_OUTPUTS, STEER_BINS
from wiikart.sim.env import (MT_READY, EnvConfig, MkwEnv, RewardConfig, action_to_controls,
                             mini_turbo_fired, step_reward)


def race(**kw):
    base = {"race_state": "race", "race_frame": 0, "completion": 1.0, "speed": 60.0, "offroad": False,
            "wall": False, "respawn_timer": 0, "drift_state": 0, "mt_charge": 0, "mt_boost": 0}
    return {**base, **kw}


class FakeSim:
    """Scripted race states; each step moves forward by `speed` / 10000 laps."""

    def __init__(self, countdown_steps=3, speeds=None):
        self.countdown = countdown_steps
        self.speeds = list(speeds or [])
        self.state = None
        self.calls = []

    def load_state(self, path):
        self.state = race(race_state="countdown", speed=0.0)
        self.left = self.countdown

    def step(self, frames, steer, acts, shake=False, want_frame=False):
        self.calls.append((steer, tuple(acts), shake))
        if self.left > 0:
            self.left -= 1
            if self.left == 0:
                self.state = race()
        else:
            speed = self.speeds.pop(0) if self.speeds else 60.0
            self.state = race(speed=speed, completion=self.state["completion"] + speed / 10000)
        return {"race": dict(self.state)}, np.zeros((456, 834, 3), np.uint8)


def neutral():
    return STEER_BINS // 2, (1, 0, 0, 0)


def test_observation_matches_the_camera_driver_input():
    env = MkwEnv(FakeSim(), EnvConfig(start_states=["x.sav"]))
    obs, info = env.reset()
    assert obs.shape == (12, 90, 160) and obs.dtype == np.uint8
    assert info["race"]["race_state"] == "race"     # countdown skipped


def test_progress_reward_and_penalties():
    cfg = RewardConfig()
    r, parts = step_reward(race(completion=1.0), race(completion=1.01, offroad=True, wall=True), cfg)
    assert abs(parts["progress"] - 1.0) < 1e-9
    assert parts["offroad"] == -cfg.offroad and parts["wall"] == -cfg.wall
    assert abs(r - (1.0 - cfg.time - cfg.offroad - cfg.wall)) < 1e-9


def test_respawn_jump_is_not_progress():
    r, parts = step_reward(race(completion=1.0), race(completion=1.2, respawn_timer=30), RewardConfig())
    assert parts["progress"] == 0.0 and parts["respawn"] < 0


def test_mini_turbo_from_either_signal():
    assert mini_turbo_fired(race(), race(mt_boost=20))
    assert mini_turbo_fired(race(drift_state=1, mt_charge=MT_READY), race())
    assert not mini_turbo_fired(race(drift_state=1, mt_charge=MT_READY - 1), race())


def test_stuck_ends_the_episode_with_a_penalty():
    env = MkwEnv(FakeSim(speeds=[0.0] * 10), EnvConfig(start_states=["x.sav"], stuck_steps=5))
    env.reset()
    for i in range(5):
        _, reward, term, trunc, info = env.step(neutral())
    assert trunc and not term and info["stuck"]
    assert reward < -RewardConfig().stuck + 0.1
    assert info["episode"]["finished"] is False


def test_delay_holds_actions_back():
    sim = FakeSim()
    env = MkwEnv(sim, EnvConfig(start_states=["x.sav"], delay_steps=2))
    env.reset()
    sim.calls.clear()
    env.step((0, (1, 0, 1, 0)))
    env.step((0, (1, 0, 1, 0)))
    env.step((STEER_BINS - 1, (1, 0, 0, 0)))
    assert sim.calls[0][1] == () and sim.calls[1][1] == ()      # nothing yet: still in the delay
    assert sim.calls[2][0] == -1.0 and set(sim.calls[2][1]) == {"accelerate", "drift"}


def test_random_delay_per_episode():
    sim = FakeSim()
    env = MkwEnv(sim, EnvConfig(start_states=["x.sav"], delay_steps=4, delay_max=8), seed=1)
    seen = set()
    for _ in range(40):
        env.reset()
        assert 4 <= env.delay <= 8 and env.stats["delay"] == env.delay
        seen.add(env.delay)
    assert seen == {4, 5, 6, 7, 8}
    env.reset()
    sim.calls.clear()
    for _ in range(env.delay):
        env.step((0, (1, 0, 1, 0)))
    assert all(c[1] != ["accelerate", "drift"] for c in sim.calls)   # held back for the whole lag
    env.step((0, (1, 0, 1, 0)))
    assert set(sim.calls[-1][1]) == {"accelerate", "drift"}
    fixed = MkwEnv(FakeSim(), EnvConfig(start_states=["x.sav"], delay_steps=3))
    fixed.reset()
    assert fixed.delay == 3


def test_scrambled_start_spins_then_hands_over():
    sim = FakeSim()
    cfg = EnvConfig(start_states=["x.sav"], scramble_prob=1.0, scramble_spin_s=(1.0, 1.0),
                    scramble_reverse_prob=1.0, scramble_reverse_s=(0.5, 0.5))
    env = MkwEnv(sim, cfg, seed=3)
    env.reset()
    scripted = [c for c in sim.calls if c[1] in (("accelerate",), ("brake",))]
    spins = [c for c in scripted if c[1] == ("accelerate",)]
    backs = [c for c in scripted if c[1] == ("brake",)]
    assert len(spins) == 30 and len(backs) == 15
    assert all(abs(c[0]) == 1.0 for c in scripted)                  # full lock
    assert env.stats["scrambled"] and env.stats["start"].endswith("(scrambled)")
    assert env.stats["start_completion"] == env.race["completion"]
    assert env.steps == 0                                           # the spin-out is not part of the episode
    plain = MkwEnv(FakeSim(), EnvConfig(start_states=["x.sav"]), seed=3)
    plain.reset()
    assert not plain.stats["scrambled"] and plain.stats["start"] == "x.sav"


def test_actions_map_to_controls():
    steer, acts = action_to_controls(0, (1, 0, 1, 1))
    assert steer == -1.0 and acts == ["accelerate", "drift"]   # the trick is a shake, not a button
    assert action_to_controls(0.3, (0,) * len(BUTTON_OUTPUTS)) == (0.3, [])


def test_steady_gas_holds_gas_and_drops_brake():
    sim = FakeSim()
    env = MkwEnv(sim, EnvConfig(start_states=["x.sav"], steady_gas=True))
    env.reset()
    sim.calls.clear()
    env.step((STEER_BINS // 2, (0, 1, 1, 0)))
    assert set(sim.calls[0][1]) == {"accelerate", "drift"}


def test_drift_hold_keeps_drift_pressed_and_reports_the_lock():
    sim = FakeSim()
    env = MkwEnv(sim, EnvConfig(start_states=["x.sav"], drift_min_hold=3))
    env.reset()
    sim.calls.clear()
    mid, off, on = STEER_BINS // 2, (1, 0, 0, 0), (1, 0, 1, 0)
    assert not env.drift_locked
    _, _, _, _, info = env.step((mid, on))
    assert not info["drift_forced"] and env.drift_locked
    _, _, _, _, info = env.step((mid, off))                 # let go too early: still held
    assert info["drift_forced"] and "drift" in sim.calls[-1][1]
    env.step((mid, off))
    assert "drift" in sim.calls[-1][1] and not env.drift_locked
    _, _, _, _, info = env.step((mid, off))                 # hold done: the policy decides again
    assert not info["drift_forced"] and "drift" not in sim.calls[-1][1]


def test_drift_rewards():
    from wiikart.sim.env import drift_wasted
    cfg = RewardConfig(wasted_drift=2.0, tight_drift=0.05)
    drifting = race(drift_state=1, mt_charge=100)
    _, parts = step_reward(drifting, race(drift_state=1, mt_charge=110), cfg)       # steering in
    assert parts["tight_drift"] == 0.05
    _, parts = step_reward(drifting, race(drift_state=1, mt_charge=104), cfg)       # steering out
    assert parts["tight_drift"] == 0.0
    assert drift_wasted(drifting, race())
    _, parts = step_reward(drifting, race(), cfg)
    assert parts["wasted_drift"] == -2.0
    full = race(drift_state=1, mt_charge=MT_READY)
    assert not drift_wasted(full, race(mt_boost=36))
    _, parts = step_reward(full, race(drift_state=1, mt_charge=MT_READY), cfg)     # charged: no more bonus
    assert parts["tight_drift"] == 0.0


def test_wheelie_detection_and_reward():
    from wiikart.sim.env import in_wheelie, wheelie_started
    assert wheelie_started(race(wheelie_frames=0), race(wheelie_frames=2))
    assert wheelie_started(race(wheelie_frames=181), race(wheelie_frames=3))      # a new one after the last ended
    assert not wheelie_started(race(wheelie_frames=40), race(wheelie_frames=42))
    assert in_wheelie(race(wheelie_frames=40), race(wheelie_frames=42))
    assert not in_wheelie(race(wheelie_frames=181), race(wheelie_frames=181))     # ended: the counter stops
    _, parts = step_reward(race(wheelie_frames=40), race(wheelie_frames=42), RewardConfig(wheelie=0.02), steer=0.0)
    assert parts["wheelie"] == 0.02


def test_trick_cooldown_is_decided_per_decision():
    sim = FakeSim()
    env = MkwEnv(sim, EnvConfig(start_states=["x.sav"]))
    env.reset()
    sim.calls.clear()
    trick = (STEER_BINS // 2, (1, 0, 0, 1))
    assert not env.trick_locked
    env.step(trick)
    assert sim.calls[-1][2] is True and env.trick_locked
    env.step(trick)
    assert sim.calls[-1][2] is False                    # cooldown: no second shake


def test_brake_reverses_only_when_slow():
    sim = FakeSim(speeds=[60.0, 2.0, 2.0])
    env = MkwEnv(sim, EnvConfig(start_states=["x.sav"], steady_gas=True, reverse_speed=20))
    env.reset()
    sim.calls.clear()
    brake = (STEER_BINS // 2, (0, 1, 0, 0))
    assert not env.brake_allowed                        # racing speed (60)
    env.step(brake)
    assert set(sim.calls[-1][1]) == {"accelerate"}      # brake ignored, gas held
    env.step(brake)                                     # speed is now 2: slow
    assert env.brake_allowed
    env.step(brake)
    assert set(sim.calls[-1][1]) == {"brake"}           # reverse: brake without gas


def test_reversing_is_not_stuck():
    env = MkwEnv(FakeSim(speeds=[-12.0] * 10), EnvConfig(start_states=["x.sav"], stuck_steps=5))
    env.reset()
    for _ in range(5):
        _, _, term, trunc, info = env.step(neutral())
    assert not info["stuck"] and not trunc


def test_wheelie_pays_on_straights_and_costs_in_hard_turns():
    cfg = RewardConfig(wheelie=0.03, wheelie_turn=0.1)
    prev, cur = race(wheelie_frames=40), race(wheelie_frames=42)
    _, straight = step_reward(prev, cur, cfg, steer=0.1)
    _, middle = step_reward(prev, cur, cfg, steer=0.3)
    _, hard = step_reward(prev, cur, cfg, steer=-0.6)
    assert straight["wheelie"] == 0.03 and straight["wheelie_turn"] == 0.0
    assert middle["wheelie"] == 0.0 and middle["wheelie_turn"] == 0.0
    assert hard["wheelie"] == 0.0 and hard["wheelie_turn"] == -0.1
    _, no_wheelie = step_reward(race(), race(), cfg, steer=-0.6)
    assert no_wheelie["wheelie_turn"] == 0.0
