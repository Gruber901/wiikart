"""Autopilot playback: runs a timeline against a clock and learns from the user's nudges.

While the autopilot drives, the user holds a steering key to nudge the kart the
right way. Each nudge is recorded, and at every lap line it is folded into the
timeline's learned correction (shifted a little earlier, since the user reacts
after the kart has drifted), so the next lap replays it at the same spot.

The clock is injected (seconds), so playback is testable without real time.
"""
from __future__ import annotations

from dataclasses import dataclass

from .timeline import Timeline
from .wiimote import ramp

IDLE, PLAYING, FINISHED = "idle", "playing", "finished"
END_PAD_S = 0.5


@dataclass
class NudgeConfig:
    max: float = 0.35           # steering added at full nudge
    ramp_ms: float = 150.0      # holding a key: 0 to full
    return_ms: float = 80.0     # releasing it: back to 0
    half: float = 0.5           # fraction used while the half-steer key is held
    lead_s: float = 0.3         # saved this much earlier than it was made


@dataclass(frozen=True)
class AutoStatus:
    state: str
    t: float
    duration: float
    laps_done: int
    laps_total: int
    nudge: float
    learned_spots: int
    track: str


class Autopilot:
    def __init__(self, timeline: Timeline, nudge: NudgeConfig | None = None) -> None:
        self.timeline = timeline
        self.cfg = nudge or NudgeConfig()
        self.state = IDLE
        self.nudge = 0.0                 # the nudge being applied right now
        self._t0 = 0.0
        self._offset = 0.0
        self._norm = 0.0                 # nudge as a fraction of full, -1..1
        self._last_now: float | None = None
        self._boundary = 0               # lap lines the clock has passed (nudges saved at each)
        self._synced = 0                 # times the user has pressed the lap-line key
        self._pending: list[tuple[float, float, float]] = []   # (time, nudge, duration)
        self._dirty = False
        self._messages: list[str] = []

    @property
    def playing(self) -> bool:
        return self.state == PLAYING

    def time(self, now: float) -> float:
        return now - self._t0 + self._offset

    def start(self, now: float) -> bool:
        if self.playing:
            return False
        self.state = PLAYING
        self._t0, self._offset = now, 0.0
        self._norm, self.nudge = 0.0, 0.0
        self._last_now = None
        self._boundary = 0
        self._synced = 0
        self._pending = []
        return True

    def cancel(self) -> bool:
        if not self.playing:
            return False
        self.state = IDLE
        self.nudge = 0.0
        return True

    def output(self, now: float, direction: float = 0.0,
               half: bool = False) -> tuple[float, set[str]] | None:
        """Steering and held actions for this moment, or None when not playing.

        `direction` is the steering key state: -1 left, 0 none, +1 right."""
        if not self.playing:
            return None
        t = self.time(now)
        if t > self.timeline.duration + END_PAD_S:
            self._commit("Run")
            self.state = FINISHED
            self.nudge = 0.0
            return None

        dt = 0.0 if self._last_now is None else min(0.05, max(0.0, now - self._last_now))
        self._last_now = now
        target = max(-1.0, min(1.0, direction)) * (self.cfg.half if half else 1.0)
        self._norm = ramp(self._norm, target, dt, self.cfg.ramp_ms, self.cfg.return_ms)
        self.nudge = self._norm * self.cfg.max
        if self.nudge != 0.0 and dt > 0.0:
            self._pending.append((t, self.nudge, dt))

        self._pass_lap_lines(t)
        steer = max(-1.0, min(1.0, self.timeline.steer_at(t) + self.nudge))
        return steer, self.timeline.actions_at(t)

    def lap_line(self, now: float) -> str | None:
        """The user says "crossing the lap line now": move the clock to the next lap line."""
        if not self.playing:
            return None
        laps = self.timeline.laps
        index = self._synced
        if index >= len(laps):
            return "Lap mark ignored: no more lap lines in this timeline"
        shift = laps[index] - self.time(now)
        self._offset += shift
        self._synced += 1
        self._pass_lap_lines(self.time(now))
        return f"Lap {index + 1}: clock moved {shift:+.2f} s"

    def commit(self) -> None:
        """End of a run: fold any remaining nudges into the timeline."""
        self._commit("Run")

    def take_dirty(self) -> bool:
        """True once after the timeline has changed and needs saving."""
        dirty, self._dirty = self._dirty, False
        return dirty

    def pop_messages(self) -> list[str]:
        messages, self._messages = self._messages, []
        return messages

    def status(self, now: float) -> AutoStatus:
        return AutoStatus(self.state, self.time(now) if self.playing else 0.0, self.timeline.duration,
                          self._boundary, len(self.timeline.laps), self.nudge,
                          self.timeline.learned_spots(), self.timeline.track)

    # ---------------------------------------------------------------- internals

    def _pass_lap_lines(self, t: float) -> None:
        laps = self.timeline.laps
        while self._boundary < len(laps) and t >= laps[self._boundary]:
            self._boundary += 1
            self._commit(f"Lap {self._boundary}")

    def _commit(self, label: str) -> None:
        if not self._pending:
            return
        spots = self.timeline.add_nudges(self._pending, self.cfg.lead_s)
        self._pending = []
        if spots:
            self._dirty = True
            self._messages.append(f"{label}: saved your nudges ({spots} spots) for the next lap")
