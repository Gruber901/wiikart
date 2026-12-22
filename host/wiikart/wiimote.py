"""Controller model: actions -> Wiimote buttons and raw accelerometer values."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

LEFT, RIGHT, DOWN, UP, PLUS = 0x0100, 0x0200, 0x0400, 0x0800, 0x1000
TWO, ONE, B, A, MINUS, HOME = 0x0001, 0x0002, 0x0004, 0x0008, 0x0010, 0x0080

# The menu directions are screen directions for a remote held sideways.
ACTION_BUTTONS = {
    "accelerate": TWO, "brake": ONE, "drift": B, "item": UP,
    "item_back": LEFT,      # D-pad screen-down on a sideways remote: aims the item backward
    "pause": PLUS, "minus": MINUS, "home": HOME, "a": A,
    "confirm": TWO, "back": ONE,
    "menu_up": RIGHT, "menu_down": LEFT, "menu_left": UP, "menu_right": DOWN,
}

BUTTON_NAMES = {
    TWO: "2", ONE: "1", B: "B", A: "A", PLUS: "+", MINUS: "-", HOME: "Home",
    UP: "D-Up", DOWN: "D-Down", LEFT: "D-Left", RIGHT: "D-Right",
}


@dataclass(frozen=True)
class Calibration:
    zero: tuple[int, int, int]
    one: tuple[int, int, int]

    @classmethod
    def from_eeprom(cls, image: bytes) -> "Calibration":
        for addr in (0x16, 0x20):
            b = image[addr:addr + 10]
            if len(b) == 10 and (sum(b[:9]) + 0x55) & 0xFF == b[9]:
                return cls(
                    ((b[0] << 2) | ((b[3] >> 4) & 3), (b[1] << 2) | ((b[3] >> 2) & 3),
                     (b[2] << 2) | (b[3] & 3)),
                    ((b[4] << 2) | ((b[7] >> 4) & 3), (b[5] << 2) | ((b[7] >> 2) & 3),
                     (b[6] << 2) | (b[7] & 3)),
                )
        raise ValueError("EEPROM has no valid accelerometer calibration")

    def raw(self, axis: int, g: float) -> int:
        value = self.zero[axis] + g * (self.one[axis] - self.zero[axis])
        return max(0, min(1023, round(value)))


@dataclass
class Tuning:
    max_angle_deg: float = 45.0
    ramp_ms: float = 120.0
    return_ms: float = 60.0
    half_factor: float = 0.5
    drift_other_key: float = -0.5   # in a drift, the other key steers this share the drift's way (minus: soft drift)
    gravity_sign: int = 1
    steer_sign: int = 1
    trick_axis: str = "x"
    trick_g: float = 3.0
    trick_half_cycle_ms: float = 40.0
    trick_half_cycles: int = 4
    noise_lsb: int = 1


@dataclass
class WiimoteState:
    buttons: int
    ax: int
    ay: int
    az: int
    steer: float


def ramp(value: float, target: float, dt: float, ramp_ms: float, return_ms: float) -> float:
    """Move value toward target: slower turning in, faster returning to center."""
    turning_in = abs(target) > abs(value) and target * value >= 0
    span_ms = ramp_ms if turning_in else return_ms
    step = dt * 1000.0 / span_ms if span_ms > 0 else 2.0
    if value < target:
        return min(target, value + step)
    return max(target, value - step)


class TurnKeys:
    """A or D turns. Pressing the other one during that turn makes it a half turn the same way."""

    def __init__(self) -> None:
        self.direction = 0          # the way the current turn started: -1 left, 1 right, 0 none

    def update(self, left: bool, right: bool) -> tuple[float, bool]:
        """Returns (direction, half)."""
        if left and right:          # both held: the first one decides, at half strength
            return float(self.direction), self.direction != 0
        self.direction = 1 if right else -1 if left else 0
        return float(self.direction), False


class Controller:
    def __init__(self, cal: Calibration, tuning: Tuning, rng: random.Random | None = None) -> None:
        self.cal = cal
        self.tuning = tuning
        self.rng = rng or random.Random()
        self.steer = 0.0
        self._trick_elapsed_ms: float | None = None
        self._trick_was_down = False
        self.turn = TurnKeys()
        self._item_held = False         # tap hold_item: the item stays dragged behind the kart
        self._hold_was_down = False
        self._use_was_down = False
        self._back_was_down = False

    def release_item(self) -> None:
        """Let go of a dragged item, for example when the window loses focus."""
        self._item_held = False

    def _update_item_hold(self, actions: set[str]) -> int:
        """Tap to drag. Tap again or use the item to release; a backward throw releases on key-up."""
        hold, use, back = "hold_item" in actions, "item" in actions, "item_back" in actions
        if hold and not self._hold_was_down:
            self._item_held = not self._item_held
        if (use and not self._use_was_down) or (self._back_was_down and not back):
            self._item_held = False
        self._hold_was_down, self._use_was_down, self._back_was_down = hold, use, back
        return ACTION_BUTTONS["item"] if self._item_held else 0

    def _noise(self) -> int:
        n = self.tuning.noise_lsb
        return self.rng.randint(-n, n) if n else 0

    def cycle_trick_axis(self) -> str:
        axes = "xyz"
        self.tuning.trick_axis = axes[(axes.index(self.tuning.trick_axis) + 1) % 3]
        return self.tuning.trick_axis

    def _shake(self, dt: float) -> float:
        """Extra acceleration (g) on the trick axis: alternating thrusts, like a real shake."""
        if self._trick_elapsed_ms is None:
            return 0.0
        t = self.tuning
        step = int(self._trick_elapsed_ms // t.trick_half_cycle_ms)
        if step >= t.trick_half_cycles:
            self._trick_elapsed_ms = None
            return 0.0
        self._trick_elapsed_ms += dt * 1000.0
        # The first thrust adds to what the sensor already reads on a gravity axis.
        first = t.gravity_sign if t.trick_axis == "x" else 1
        return first * t.trick_g * (1 if step % 2 == 0 else -1)

    def update(self, actions: set[str], dt: float, steer_override: float | None = None) -> WiimoteState:
        t = self.tuning
        buttons = 0
        for action in actions:
            buttons |= ACTION_BUTTONS.get(action, 0)
        buttons |= self._update_item_hold(actions)

        if steer_override is not None:
            # Autopilot: an analog value, applied as is (keys are ignored this tick).
            if self._item_held:             # a human drag never carries into computer driving
                self._item_held = False
                buttons = 0
                for action in actions:
                    buttons |= ACTION_BUTTONS.get(action, 0)
            self.steer = max(-1.0, min(1.0, steer_override))
            self.turn.update(False, False)  # keys are ignored this tick, so no turn carries over
        else:
            direction, half = self.turn.update("steer_left" in actions, "steer_right" in actions)
            if half and "drift" in actions:     # soft drift: by default a half turn against the drift
                target = direction * t.drift_other_key
            else:
                target = direction * (t.half_factor if half else 1.0)
            self.steer = ramp(self.steer, target, dt, t.ramp_ms, t.return_ms)

        trick_down = "trick" in actions
        if trick_down and not self._trick_was_down:
            self._trick_elapsed_ms = 0.0
        self._trick_was_down = trick_down

        # Sideways remote: gravity lies along X, and steering rotates it toward Y.
        theta = math.radians(self.steer * t.max_angle_deg)
        g = [t.gravity_sign * math.cos(theta), t.steer_sign * math.sin(theta), 0.0]
        g["xyz".index(t.trick_axis)] += self._shake(dt)

        raw = [max(0, min(1023, self.cal.raw(i, g[i]) + self._noise())) for i in range(3)]
        return WiimoteState(buttons, raw[0], raw[1], raw[2], self.steer)
