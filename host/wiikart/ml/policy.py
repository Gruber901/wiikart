"""Turns model outputs into steady controls, and decides who is driving. No torch here."""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

import numpy as np

from .items import HudRead, ItemBrain, ItemRules

STEER_BINS = 15
STEER_CENTERS = np.linspace(-1.0, 1.0, STEER_BINS)
BUTTON_OUTPUTS = ("accelerate", "brake", "drift", "trick")


@dataclass
class PolicyConfig:
    steer_smoothing: float = 0.35       # share of the previous steering kept each frame
    on_threshold: float = 0.6
    off_threshold: float = 0.4
    trick_cooldown_s: float = 1.0
    trick_threshold: float | None = None    # None: on_threshold. RL drivers sample the trick every decision,
                                            # so a much lower value matches how they acted in training
    item_period_s: float = 6.0          # simple first-run rule: tap the item button on a timer
    item_tap_s: float = 0.12
    item_mode: str = "timer"            # "smart" follows the rulebook in items.py, using models/hud.pt
    item_rules: dict = field(default_factory=dict)      # ItemRules overrides from config.toml [items]
    max_frame_age_ms: float = 200.0
    wheelie_enabled: bool = True
    wheelie_threshold: float | None = None  # None: use the value measured when the model was trained
    wheelie_min_clear_s: float = 0.4        # the road must look clear for this long first
    wheelie_cooldown_s: float = 5.0
    wheelie_steer_limit: float = 0.15
    steady_gas: bool = True                 # after the first gas press, keep gas held for the whole run
    # RL drivers learned to reverse off walls themselves (the sim lets brake through when slow). With
    # steady gas, let the model's brake through while the picture is nearly still, like the sim's speed
    # gate; once reversing, keep it up to model_reverse_max_s while the model still wants it.
    model_reverse: bool = False
    model_reverse_max_s: float = 3.0
    drift_min_hold_s: float = 0.0           # once drift starts, hold it at least this long (mini-turbo
                                            # needs ~1.2 s incl. the hop); match the sim's drift_min_hold / 30
    recovery_enabled: bool = True
    stuck_motion: float = 3.0               # measured: normal racing stays above 4.3, a still picture is near 1
    # With a slow-kart detector (models/slow.pt, [ml] stuck_model) "still" means its mean over the last
    # stuck_slow_window_s is at least stuck_slow_threshold, in place of picture motion under stuck_motion.
    stuck_slow_threshold: float = 0.9
    stuck_slow_window_s: float = 1.0
    stuck_after_s: float = 1.5
    recovery_arm_s: float = 6.0             # never during the countdown: needs real driving first
    recovery_reverse_s: float = 1.0
    recovery_steer: float = 0.8
    recovery_steer_sign: int = -1           # reversing swings the nose opposite to the wheels
    recovery_max: int = 2                   # more stuck moments than this within the window: give up
    recovery_window_s: float = 20.0
    # Repeat back-ups within the window swing the other way each time (the same side failed) and last
    # recovery_repeat_extra_s longer each, up to recovery_reverse_max_s.
    recovery_repeat_extra_s: float = 0.5
    recovery_reverse_max_s: float = 2.5
    # After giving up, let the model drive on its own this long, then watch for stuck again.
    # 0 = the old behaviour: release every button until the AI is restarted.
    recovery_cooldown_s: float = 8.0


class SlowAverage:
    """Mean of the slow probability over the last window_s seconds (None until the window is full)."""

    def __init__(self, window_s: float) -> None:
        self.window_s = window_s
        self.items: collections.deque[tuple[float, float]] = collections.deque()

    def reset(self) -> None:
        self.items.clear()

    def update(self, p: float, now_s: float) -> float | None:
        self.items.append((now_s, p))
        while self.items and now_s - self.items[0][0] > self.window_s:
            self.items.popleft()
        if now_s - self.items[0][0] < 0.8 * self.window_s:
            return None
        return sum(v for _, v in self.items) / len(self.items)


def looks_still(c: PolicyConfig, motion: float | None, slow: float | None) -> bool | None:
    """Is the kart stopped? The slow detector's average when there is one, else picture motion."""
    if slow is not None:
        return slow >= c.stuck_slow_threshold
    if motion is None:
        return None
    return motion < c.stuck_motion


class StuckRecovery:
    """Backs away when gas is held but the picture has stopped changing."""

    def __init__(self, cfg: PolicyConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.paused = False
        self.count = 0
        self._first_gas: float | None = None
        self._armed = False
        self._still_since: float | None = None
        self._reverse_until: float | None = None
        self._reverse_steer = 0.0
        self._attempts: list[float] = []
        self._next_side = 1.0
        self._last_side = 0.0
        self._cool_until: float | None = None

    def _start_reverse(self, steer: float, now_s: float) -> tuple[float, set[str]]:
        c = self.cfg
        repeats = len(self._attempts)       # earlier back-ups still in the window: they did not free us
        if repeats and self._last_side:
            wanted = -self._last_side       # the same side failed: swing the other way
        elif abs(steer) >= 0.1:
            wanted = 1.0 if steer > 0 else -1.0
        else:                               # no preference from the model: try each side in turn
            wanted, self._next_side = self._next_side, -self._next_side
        self._last_side = wanted
        self._reverse_steer = c.recovery_steer_sign * wanted * c.recovery_steer
        length = min(c.recovery_reverse_s + repeats * c.recovery_repeat_extra_s,
                     max(c.recovery_reverse_s, c.recovery_reverse_max_s))
        self._reverse_until = now_s + length
        self._attempts.append(now_s)
        self._still_since = None
        self.count += 1
        return self._reverse_steer, {"brake"}

    def apply(self, steer: float, actions: set[str], motion: float | None,
              now_s: float, slow: float | None = None) -> tuple[float, set[str]]:
        c = self.cfg
        if not c.recovery_enabled:
            return steer, actions
        if self.paused:
            return 0.0, set()
        if self._cool_until is not None:
            if now_s < self._cool_until:
                return steer, actions       # gave up for now: the model drives on its own
            self._cool_until = None
            self._attempts = []
            self._still_since = None
        if self._reverse_until is not None:
            if now_s < self._reverse_until:
                return self._reverse_steer, {"brake"}
            self._reverse_until = None
        still = looks_still(c, motion, slow)
        if still is None or "accelerate" not in actions:
            self._still_since = None
            return steer, actions
        if self._first_gas is None:
            self._first_gas = now_s
        if not still:
            self._still_since = None
            self._armed = self._armed or now_s - self._first_gas >= c.recovery_arm_s
            return steer, actions
        if not self._armed:
            return steer, actions
        if self._still_since is None:
            self._still_since = now_s
        if now_s - self._still_since < c.stuck_after_s:
            return steer, actions
        self._attempts = [t for t in self._attempts if now_s - t <= c.recovery_window_s]
        if len(self._attempts) >= c.recovery_max:
            if c.recovery_cooldown_s > 0:
                self._cool_until = now_s + c.recovery_cooldown_s
                self._attempts = []
                return steer, actions
            self.paused = True
            return 0.0, set()
        return self._start_reverse(steer, now_s)


def peak_steer(probs: np.ndarray) -> float:
    """Average only around the likeliest class, so 'left or right' never becomes 'straight'."""
    peak = int(np.argmax(probs))
    low, high = max(0, peak - 1), min(STEER_BINS, peak + 2)
    weights = probs[low:high]
    total = float(weights.sum())
    return float(STEER_CENTERS[peak]) if total <= 0 else float((weights * STEER_CENTERS[low:high]).sum() / total)


class ControlFilter:
    def __init__(self, cfg: PolicyConfig | None = None) -> None:
        self.cfg = cfg or PolicyConfig()
        self.clear_threshold = self.cfg.wheelie_threshold
        self.recovery = StuckRecovery(self.cfg)
        self.slow_avg = SlowAverage(self.cfg.stuck_slow_window_s)
        self.items = ItemBrain(ItemRules(**self.cfg.item_rules)) if self.cfg.item_mode == "smart" else None
        self.reset()

    def reset(self) -> None:
        self.recovery.reset()
        self.slow_avg.reset()
        if self.items is not None:
            self.items.reset()
        self._gas_latched = False
        self.steer = 0.0
        self.held: dict[str, bool] = {name: False for name in BUTTON_OUTPUTS}
        self._last_trick = -1e9
        self._race_start: float | None = None
        self._clear_since: float | None = None
        self._drift_since: float | None = None
        self._reverse_since: float | None = None

    def _wants_wheelie(self, actions: set[str], clear_prob: float | None, now_s: float) -> bool:
        """Only on a road the model expects to stay straight, with gas on and nothing else going on."""
        c = self.cfg
        good = (c.wheelie_enabled and self.clear_threshold is not None and clear_prob is not None
                and clear_prob >= self.clear_threshold and abs(self.steer) <= c.wheelie_steer_limit
                and "accelerate" in actions and not actions & {"drift", "brake"})
        if not good:
            self._clear_since = None
            return False
        if self._clear_since is None:
            self._clear_since = now_s
        return (now_s - self._clear_since >= c.wheelie_min_clear_s
                and now_s - max(self._last_trick, self._race_start) >= c.wheelie_cooldown_s)

    def _model_reverses(self, motion: float | None, now_s: float, slow: float | None = None) -> bool:
        """Steady gas, but the model asks to reverse and the kart looks stopped (or is already backing up)."""
        c = self.cfg
        if not (c.model_reverse and self.held["brake"]):
            self._reverse_since = None
            return False
        if self._reverse_since is not None:
            if now_s - self._reverse_since < c.model_reverse_max_s:
                return True
            self._reverse_since = None
            return False
        armed = self._race_start is not None and now_s - self._race_start >= c.recovery_arm_s
        if armed and looks_still(c, motion, slow):
            self._reverse_since = now_s
            return True
        return False

    def update(self, steer_probs: np.ndarray, button_probs: np.ndarray, now_s: float,
               clear_prob: float | None = None, motion: float | None = None,
               hud: HudRead | None = None, slow_prob: float | None = None) -> tuple[float, set[str]]:
        c = self.cfg
        slow = None if slow_prob is None else self.slow_avg.update(slow_prob, now_s)
        if self._race_start is None:
            self._race_start = now_s
        self.steer = c.steer_smoothing * self.steer + (1 - c.steer_smoothing) * peak_steer(steer_probs)

        actions: set[str] = set()
        for name, p in zip(BUTTON_OUTPUTS, button_probs):
            p = float(p)
            if name == "trick":
                thr = c.on_threshold if c.trick_threshold is None else c.trick_threshold
                if p >= thr and now_s - self._last_trick >= c.trick_cooldown_s:
                    self._last_trick = now_s
                    actions.add(name)
                continue
            self.held[name] = p >= (c.off_threshold if self.held[name] else c.on_threshold)
            if name == "drift":
                if (not self.held[name] and self._drift_since is not None
                        and now_s - self._drift_since < c.drift_min_hold_s):
                    self.held[name] = True      # too early to let go: the mini-turbo is not charged
                if not self.held[name]:
                    self._drift_since = None
                elif self._drift_since is None:
                    self._drift_since = now_s
            if self.held[name]:
                actions.add(name)
        if c.steady_gas:
            self._gas_latched = self._gas_latched or "accelerate" in actions
            if self._gas_latched:
                if self._model_reverses(motion, now_s, slow):
                    actions.discard("accelerate")
                    actions.add("brake")
                else:
                    actions.add("accelerate")
                    actions.discard("brake")
        if self._wants_wheelie(actions, clear_prob, now_s):
            self._last_trick = now_s
            actions.add("trick")
        if self.items is not None:
            item_actions = self.items.update(hud, self.steer, "drift" in actions, clear_prob, now_s,
                                             float(button_probs[BUTTON_OUTPUTS.index("drift")]))
            steer, out = self.recovery.apply(self.steer, actions | item_actions, motion, now_s, slow)
            if not self.recovery.paused:    # backing away must not drop a dragged item
                out = out | item_actions
            return steer, out
        if c.item_period_s > 0:
            elapsed = now_s - self._race_start
            if elapsed >= c.item_period_s and elapsed % c.item_period_s < c.item_tap_s:
                actions.add("item")
        return self.recovery.apply(self.steer, actions, motion, now_s, slow)


class AIDriver:
    """App-side safety gate. Anything uncertain returns released controls."""

    def __init__(self, max_frame_age_ms: float = 200.0) -> None:
        self.max_age_ns = int(max_frame_age_ms * 1e6)
        self.enabled = False
        self.takeover_pending = False

    def enable(self) -> None:
        self.enabled = True
        self.takeover_pending = False

    def stop(self) -> None:
        self.enabled = False

    def takeover(self) -> None:
        """A human driving key: control returns now, and the moment is marked for training."""
        if self.enabled:
            self.enabled = False
            self.takeover_pending = True

    def pop_takeover(self) -> bool:
        pending, self.takeover_pending = self.takeover_pending, False
        return pending

    def output(self, command: dict | None, now_ns: int) -> tuple[float, set[str]] | None:
        """None = human drives. Otherwise (steer, actions), released if the command is not fresh."""
        if not self.enabled:
            return None
        if command is None or command.get("error") or now_ns - int(command["t_ns"]) > self.max_age_ns:
            return 0.0, set()
        return float(command["steer"]), set(command["actions"])
