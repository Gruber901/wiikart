"""Mario Kart Wii in Dolphin as an RL environment, shaped like the camera driver.

Observation: the last 4 frames at 160x90 RGB stacked to 12 x 90 x 160 uint8, exactly what DriverNet
reads from the phone camera (whole TV picture, INTER_AREA resize). One decision = 2 game frames,
the real camera's 30 per second.

Action: (steer_bin, buttons). steer_bin indexes policy.STEER_CENTERS (15 bins over -1..1) and is
sent as Wiimote tilt with the real-Wii settings; buttons is a 0/1 vector over policy.BUTTON_OUTPUTS
(accelerate, brake, drift, trick).

Reward, per decision (see RewardConfig):
  + progress along the track (race completion, in laps)
  - time, - off-road, - wall contact, - respawn after falling off
  + a bonus each time a mini-turbo fires
Episodes start from save states and end at the finish, when stuck, or after max_steps.
"""
from __future__ import annotations

import collections
import pathlib
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..ml.policy import BUTTON_OUTPUTS, STEER_CENTERS
from .client import DolphinSim

INPUT_W, INPUT_H = 160, 90
STACK = 4
MT_READY = 270      # drift charge at which a mini-turbo is ready (confirmed on the Mach Bike: 36-frame boost)


@dataclass
class RewardConfig:
    progress: float = 100.0         # per lap of race completion (a lap is 1.0)
    time: float = 0.01              # per decision
    offroad: float = 0.05           # per decision with any wheel on off-road
    wall: float = 0.1               # per decision touching a wall
    respawn: float = 5.0            # once, when the game respawns the kart (fell off)
    mini_turbo: float = 1.0         # once per mini-turbo
    stuck: float = 5.0              # once, when the episode ends because the kart is stuck
    finish: float = 10.0            # once, when the race is finished
    wasted_drift: float = 0.0       # once, when a drift ends before the mini-turbo charged
    wheelie: float = 0.0            # per decision in a wheelie on a straight (bike only; +12% speed)
    wheelie_turn: float = 0.0       # per decision in a wheelie while steering hard (the bike turns badly)
    straight_steer: float = 0.2     # |steer| at or below this counts as a straight (0.5 = full lock)
    hard_steer: float = 0.4         # |steer| at or above this counts as a hard turn
    tight_drift: float = 0.0        # per decision charging at the top rate (steering into the drift).
                                    # A tight drift without going off-road needs a wide entry, so this
                                    # plus the off-road penalty pushes the AI to start turns wide.


@dataclass
class EnvConfig:
    start_states: list[str] = field(default_factory=lambda: ["sim/states/luigi_tt_countdown.sav"])
    track_id: int = 0                   # tracks.toml id, for the network's track embedding
    frames_per_step: int = 2            # 60 fps game, 30 decisions per second like the camera
    delay_steps: int = 0                # hold each action back this many decisions (camera lag)
    delay_max: int | None = None        # if above delay_steps: each episode draws its lag from
                                        # delay_steps..delay_max (the real camera's lag is not known exactly)
    max_steps: int = 30 * 60 * 3        # three minutes
    skip_countdown: bool = True         # start when the race starts (no burnout risk), gas released
    stuck_speed: float = 5.0
    stuck_steps: int = 90               # three seconds below stuck_speed (either direction) ends the episode
    laps: int = 3
    steer_smoothing: float = 0.0        # share of the previous steer kept each decision (live AI: 0.35)
    steady_gas: bool = False            # gas always held and brake ignored, like the live AI's steady_gas
    # With steady gas: below this speed (either direction) the brake button works again and replaces
    # gas, so the AI can back away from a wall (brake from a stop reverses). 0 = never.
    reverse_speed: float = 0.0
    # Once the policy presses drift, keep it held for at least this many decisions (0 = off), so a
    # drift lasts long enough to charge a mini-turbo (hop ~9 decisions + 27 of charging at 30 Hz).
    # Counted on the policy's decisions, before the camera-lag queue, so the live AI can do the same.
    drift_min_hold: int = 0
    # Mid-race starts: save states taken during play, so the AI practices hard spots and recovery.
    pool_dir: str = ""                  # empty: no pool
    pool_size: int = 40                 # files kept per environment (oldest replaced)
    pool_start_prob: float = 0.0        # chance a reset starts from the pool instead of start_states
    pool_save_prob: float = 0.003       # chance per decision of saving a random snapshot
    pool_offroad_delay: int = 10        # also save this many decisions after going off-road
    pool_wall_delay: int = 0            # also save this many decisions into touching a wall (0 = off)
    # Scrambled starts: before the policy takes over, a scripted spin-out leaves the kart sideways,
    # backwards, off-road or against a wall, so it learns to get back on course the right way.
    scramble_prob: float = 0.0          # share of resets that are scrambled
    scramble_spin_s: tuple[float, float] = (0.5, 3.0)       # gas at full lock (a spin / circle)
    scramble_reverse_prob: float = 0.5  # then also reverse at full lock (swings the nose round)
    scramble_reverse_s: tuple[float, float] = (1.0, 3.0)
    reward: RewardConfig = field(default_factory=RewardConfig)


def to_obs_frame(rgb: np.ndarray) -> np.ndarray:
    """One emulator frame (H x W x 3 RGB) to the network's 90 x 160 x 3."""
    return cv2.resize(rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)


def action_to_controls(steer_bin, buttons) -> tuple[float, list[str]]:
    """steer_bin: a bin index, or a float steer in -1..1 (for filtered policies like ControlFilter)."""
    steer = float(steer_bin) if isinstance(steer_bin, float) else float(STEER_CENTERS[int(steer_bin)])
    acts = [name for name, on in zip(BUTTON_OUTPUTS, buttons) if on and name != "trick"]
    return steer, acts


def mini_turbo_fired(prev: dict, cur: dict) -> bool:
    """The boost timer started, or a drift ended with a full charge (either signal counts)."""
    released_full = prev["drift_state"] and not cur["drift_state"] and prev["mt_charge"] >= MT_READY
    return bool(cur["mt_boost"] > prev["mt_boost"] or released_full)


TIGHT_CHARGE = 9     # charge gained per decision (2 frames): 10 steering in, 7 centred, 4 steering out


def drift_wasted(prev: dict, cur: dict) -> bool:
    """A drift ended without a full charge (and so without a mini-turbo)."""
    return bool(prev["drift_state"] and not cur["drift_state"] and prev["mt_charge"] < MT_READY
                and not mini_turbo_fired(prev, cur))


def wheelie_started(prev: dict, cur: dict) -> bool:
    """The wheelie frame counter restarted (it counts up during a wheelie and stops at about 181)."""
    p, c = prev.get("wheelie_frames", 0), cur.get("wheelie_frames", 0)
    return bool(c > 0 and (p == 0 or c < p))


def in_wheelie(prev: dict, cur: dict) -> bool:
    return cur.get("wheelie_frames", 0) > prev.get("wheelie_frames", 0) or wheelie_started(prev, cur)


def step_reward(prev: dict, cur: dict, cfg: RewardConfig, steer: float = 0.0) -> tuple[float, dict]:
    """Reward for one decision from two race-state readings. Also returns its parts."""
    parts = {
        "progress": cfg.progress * (cur["completion"] - prev["completion"]),
        "time": -cfg.time,
        "offroad": -cfg.offroad if cur["offroad"] else 0.0,
        "wall": -cfg.wall if cur["wall"] else 0.0,
        "respawn": -cfg.respawn if cur["respawn_timer"] > 0 and prev["respawn_timer"] == 0 else 0.0,
        "mini_turbo": cfg.mini_turbo if mini_turbo_fired(prev, cur) else 0.0,
        "wheelie": cfg.wheelie if in_wheelie(prev, cur) and abs(steer) <= cfg.straight_steer else 0.0,
        "wheelie_turn": -cfg.wheelie_turn if in_wheelie(prev, cur) and abs(steer) >= cfg.hard_steer else 0.0,
        "wasted_drift": -cfg.wasted_drift if drift_wasted(prev, cur) else 0.0,
        "tight_drift": cfg.tight_drift if (prev["drift_state"] and cur["drift_state"]
                                           and cur["mt_charge"] - prev["mt_charge"] >= TIGHT_CHARGE) else 0.0,
    }
    # A respawn teleports the kart: the completion jump it causes is not driving.
    if parts["respawn"] or cur["respawn_timer"] > 0:
        parts["progress"] = min(parts["progress"], 0.0)
    return sum(parts.values()), parts


class MkwEnv:
    def __init__(self, sim: DolphinSim, cfg: EnvConfig | None = None, seed: int | None = None) -> None:
        self.sim = sim
        self.cfg = cfg or EnvConfig()
        self.rng = random.Random(seed)
        self.frames: collections.deque[np.ndarray] = collections.deque(maxlen=STACK)
        self.pending: collections.deque = collections.deque()
        self.delay = self.cfg.delay_steps
        self.race: dict | None = None
        self.steps = 0
        self.slow = 0
        self.trick_cooldown = 0
        self.steer = 0.0
        self.offroad_run = 0
        self.wall_run = 0
        self.drift_run = 0
        self.stats: dict = {}
        self.pool: list[pathlib.Path] = []
        self.pool_next = 0
        if self.cfg.pool_dir:
            pathlib.Path(self.cfg.pool_dir).mkdir(parents=True, exist_ok=True)
            self.pool = sorted(pathlib.Path(self.cfg.pool_dir).glob(f"{self._pool_prefix()}_*.sav"))
            self.pool_next = len(self.pool) % max(1, self.cfg.pool_size)

    # --- helpers -------------------------------------------------------------------------------
    def _pool_prefix(self) -> str:
        return f"env{self.sim.port}"

    def _save_to_pool(self) -> None:
        path = pathlib.Path(self.cfg.pool_dir) / f"{self._pool_prefix()}_{self.pool_next:03d}.sav"
        self.sim.save_state(path)
        if path not in self.pool:
            self.pool.append(path)
        self.pool_next = (self.pool_next + 1) % self.cfg.pool_size

    def _obs(self) -> np.ndarray:
        return np.concatenate(list(self.frames), axis=2).transpose(2, 0, 1).copy()

    def _advance(self, steer: float, acts: list[str], shake: bool = False) -> dict:
        reply, image = self.sim.step(self.cfg.frames_per_step, steer, acts, shake=shake, want_frame=True)
        for _ in range(60):     # a freshly started Dolphin may not have drawn a frame yet
            if image is not None:
                break
            reply, image = self.sim.step(1, steer, acts, want_frame=True)
        if image is None:
            raise RuntimeError("Dolphin sent no frame")
        self.frames.append(to_obs_frame(image))
        if reply.get("race") is None:
            raise RuntimeError("no race state: is the save state inside a race?")
        return reply["race"]

    def _scramble(self) -> dict:
        """Scripted spin-out: gas at full lock, then maybe reverse at full lock. Returns the race state."""
        c, r = self.cfg, self.rng
        side = r.choice((-1.0, 1.0))
        race = None
        for _ in range(max(1, round(r.uniform(*c.scramble_spin_s) * 30))):
            race = self._advance(side, ["accelerate"])
        if r.random() < c.scramble_reverse_prob:
            side = r.choice((-1.0, 1.0))
            for _ in range(max(1, round(r.uniform(*c.scramble_reverse_s) * 30))):
                race = self._advance(side, ["brake"])
        return race

    @property
    def brake_allowed(self) -> bool:
        """True when the next decision's brake button counts (steady gas, slow enough to reverse)."""
        if not self.cfg.steady_gas:
            return True
        # Any backwards speed counts too: reversing tops out around -20, so abs() would flicker.
        return self.race is not None and self.race["speed"] < self.cfg.reverse_speed

    def _gate_gas(self, action):
        """Steady gas, decided per decision: gas on, unless slow and braking (then reverse)."""
        if not self.cfg.steady_gas:
            return action
        steer_bin, buttons = action
        ia, ib = BUTTON_OUTPUTS.index("accelerate"), BUTTON_OUTPUTS.index("brake")
        reverse = bool(buttons[ib]) and self.brake_allowed
        out = list(buttons)
        out[ia], out[ib] = (0, 1) if reverse else (1, 0)
        return steer_bin, tuple(out)

    @property
    def trick_locked(self) -> bool:
        """True when the next decision's trick button will be ignored (shake cooldown)."""
        return self.trick_cooldown > 0

    def _gate_trick(self, action):
        steer_bin, buttons = action
        i = BUTTON_OUTPUTS.index("trick")
        if buttons[i] and self.trick_cooldown <= 0:
            self.trick_cooldown = 30
        elif buttons[i]:
            buttons = tuple(0 if j == i else b for j, b in enumerate(buttons))
        self.trick_cooldown -= 1
        return steer_bin, buttons

    @property
    def drift_locked(self) -> bool:
        """True when the next decision's drift button will be ignored (the drift hold is on)."""
        return 0 < self.drift_run < self.cfg.drift_min_hold

    def _hold_drift(self, action):
        steer_bin, buttons = action
        i = BUTTON_OUTPUTS.index("drift")
        forced = self.drift_locked
        if forced and not buttons[i]:
            buttons = tuple(1 if j == i else b for j, b in enumerate(buttons))
        self.drift_run = self.drift_run + 1 if buttons[i] else 0
        return (steer_bin, buttons), forced

    # --- API -----------------------------------------------------------------------------------
    def reset(self, start_state: str | None = None) -> tuple[np.ndarray, dict]:
        path = start_state
        if path is None and self.pool and self.rng.random() < self.cfg.pool_start_prob:
            path = str(self.rng.choice(self.pool))
        path = path or self.rng.choice(self.cfg.start_states)
        self.sim.load_state(pathlib.Path(path))
        self.frames.clear()
        self.pending.clear()
        lo, hi = self.cfg.delay_steps, self.cfg.delay_max
        self.delay = self.rng.randint(lo, hi) if hi is not None and hi > lo else lo
        race = self._advance(0.0, [])
        if self.cfg.skip_countdown:
            while race["race_state"] in ("intro", "countdown"):
                race = self._advance(0.0, [])
        while len(self.frames) < STACK:
            self.frames.appendleft(self.frames[0])
        scrambled = self.cfg.scramble_prob > 0 and self.rng.random() < self.cfg.scramble_prob
        if scrambled:
            race = self._scramble()
        self.race = race
        self.steps = self.slow = self.trick_cooldown = self.offroad_run = self.wall_run = 0
        self.steer = 0.0
        self.drift_run = 0
        self.stats = {"start": path + " (scrambled)" if scrambled else path, "scrambled": scrambled,
                      "start_completion": race["completion"],
                      "delay": self.delay, "return": 0.0, "mini_turbos": 0, "drifts": 0, "wasted_drifts": 0,
                      "wheelies": 0, "wheelie_steps": 0, "wheelie_turn_steps": 0,
                      "offroad_steps": 0, "wall_steps": 0,
                      "respawns": 0, "parts": collections.defaultdict(float)}
        return self._obs(), {"race": race}

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        """action = (steer_bin, buttons). Returns obs, reward, terminated, truncated, info.
        info["drift_forced"] is True when the drift hold overrode this decision's drift button."""
        action, drift_forced = self._hold_drift(action)
        action = self._gate_trick(action)
        action = self._gate_gas(action)
        self.pending.append(action)
        if len(self.pending) <= self.delay:
            steer_bin, buttons = len(STEER_CENTERS) // 2, (0,) * len(BUTTON_OUTPUTS)
        else:
            steer_bin, buttons = self.pending.popleft()
        steer, acts = action_to_controls(steer_bin, buttons)
        if self.cfg.steady_gas and "brake" not in acts and "accelerate" not in acts:
            acts = ["accelerate"] + acts        # the start-up filler while the camera-lag queue fills
        k = self.cfg.steer_smoothing
        self.steer = steer = k * self.steer + (1 - k) * steer
        shake = bool(buttons[BUTTON_OUTPUTS.index("trick")])     # already gated by the cooldown

        prev = self.race
        cur = self._advance(steer, acts, shake)
        self.race = cur
        self.steps += 1
        reward, parts = step_reward(prev, cur, self.cfg.reward, steer)

        terminated = cur["race_state"] == "finished" or cur["completion"] >= self.cfg.laps + 1
        if terminated:
            reward += self.cfg.reward.finish
        self.slow = self.slow + 1 if abs(cur["speed"]) < self.cfg.stuck_speed else 0
        stuck = self.slow >= self.cfg.stuck_steps
        if stuck and not terminated:
            reward -= self.cfg.reward.stuck
        truncated = not terminated and (stuck or self.steps >= self.cfg.max_steps)

        if self.cfg.pool_dir and cur["race_state"] == "race" and not (terminated or truncated):
            self.offroad_run = self.offroad_run + 1 if cur["offroad"] else 0
            self.wall_run = self.wall_run + 1 if cur["wall"] else 0
            if (self.offroad_run == self.cfg.pool_offroad_delay
                    or (self.cfg.pool_wall_delay and self.wall_run == self.cfg.pool_wall_delay)
                    or self.rng.random() < self.cfg.pool_save_prob):
                self._save_to_pool()

        s = self.stats
        s["return"] += reward
        s["mini_turbos"] += mini_turbo_fired(prev, cur)
        s["drifts"] += bool(cur["drift_state"] and not prev["drift_state"])
        s["wasted_drifts"] += drift_wasted(prev, cur)
        s["wheelies"] += wheelie_started(prev, cur)
        s["wheelie_steps"] += in_wheelie(prev, cur)
        s["wheelie_turn_steps"] += in_wheelie(prev, cur) and abs(steer) >= self.cfg.reward.hard_steer
        s["offroad_steps"] += cur["offroad"]
        s["wall_steps"] += cur["wall"]
        s["respawns"] += parts["respawn"] < 0
        for k, v in parts.items():
            s["parts"][k] += v
        info = {"race": cur, "parts": parts, "stuck": stuck, "drift_forced": drift_forced}
        if terminated or truncated:
            info["episode"] = {**s, "parts": dict(s["parts"]), "steps": self.steps,
                               "completion": cur["completion"], "finished": terminated,
                               "race_frame": cur["race_frame"]}
        return self._obs(), reward, terminated, truncated, info
