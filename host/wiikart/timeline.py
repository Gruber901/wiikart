"""Timeline: what the autopilot plays back, plus what it has learned from nudges.

A timeline is a steering curve sampled at a fixed step, a set of buttons that
are held throughout, timed button events, and the times the reference run
crossed the lap line. On top of that sits a learned correction curve: while the
autopilot drives, the user nudges the steering with the normal steering keys,
and each nudge is saved here and replayed at the same spot on the next lap.

The correction curve covers one lap and is indexed by how far through the lap a
moment is, so a nudge made on lap 1 also applies to laps 2 and 3, and to every
later run.

Steering convention matches the controller: -1 is full left, +1 is full right.
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field

from .wiimote import ACTION_BUTTONS

VERSION = 1
VALID_ACTIONS = set(ACTION_BUTTONS) | {"trick"}
MAX_ADJUST = 0.8        # learned correction never exceeds this, whatever is nudged
MIN_BINS = 20
LEARNED_THRESHOLD = 0.02


@dataclass
class Event:
    t: float
    action: str
    duration: float


@dataclass
class Timeline:
    track: str
    step_s: float
    steer: list[float]
    hold: list[str] = field(default_factory=lambda: ["accelerate"])
    events: list[Event] = field(default_factory=list)
    laps: list[float] = field(default_factory=list)
    adjust: list[float] = field(default_factory=list)   # learned correction across one lap

    @property
    def duration(self) -> float:
        return max(0, len(self.steer) - 1) * self.step_s

    def base_steer(self, t: float) -> float:
        if not self.steer:
            return 0.0
        pos = max(0.0, t) / self.step_s
        i = int(pos)
        if i >= len(self.steer) - 1:
            return self.steer[-1]
        frac = pos - i
        return self.steer[i] * (1 - frac) + self.steer[i + 1] * frac

    # ----------------------------------------------------------- learned part

    def lap_segments(self) -> list[tuple[float, float]]:
        """(start, end) of each lap. Without lap lines the whole timeline is one lap."""
        bounds = [0.0] + list(self.laps)
        segments = [(a, b) for a, b in zip(bounds, bounds[1:]) if b - a > 1.0]
        if not self.laps and self.duration > 1.0:
            segments = [(0.0, self.duration)]
        return segments

    def adjust_at(self, t: float) -> float:
        if not self.adjust:
            return 0.0
        n = len(self.adjust)
        for a, b in self.lap_segments():
            if a <= t < b:
                pos = (t - a) / (b - a) * n - 0.5           # bins are centered in their slice
                lo = math.floor(pos)
                frac = pos - lo
                at = lambda i: self.adjust[min(n - 1, max(0, i))]
                return at(lo) * (1 - frac) + at(lo + 1) * frac
        return 0.0

    def add_nudges(self, samples: list[tuple[float, float, float]], lead_s: float) -> int:
        """Fold the user's nudges into the learned correction.

        Each sample is (timeline time, nudge value, duration in seconds). The user reacts after
        the kart has already drifted off, so the correction is saved `lead_s` earlier than it was
        made. Returns how many spots of the lap were changed."""
        segments = self.lap_segments()
        if not segments or not samples:
            return 0
        created = not self.adjust
        if created:
            mean_len = sum(b - a for a, b in segments) / len(segments)
            self.adjust = [0.0] * max(MIN_BINS, round(mean_len / self.step_s))
        n = len(self.adjust)
        touched: set[int] = set()
        for t, value, dt in samples:
            segment = next(((a, b) for a, b in segments if a <= t < b), None)
            if segment is None:
                continue                                      # after the final lap line: not saved
            a, b = segment
            when = max(a, t - lead_s)
            i = min(n - 1, int((when - a) / (b - a) * n))
            self.adjust[i] += value * dt / ((b - a) / n)      # average nudge over the slice
            touched.add(i)
        if not touched and created:
            self.adjust = []                                  # nothing usable: don't keep an empty curve
        self.adjust = [max(-MAX_ADJUST, min(MAX_ADJUST, v)) for v in self.adjust]
        return len(touched)

    def learned_spots(self) -> int:
        return sum(1 for v in self.adjust if abs(v) >= LEARNED_THRESHOLD)

    def clear_adjust(self) -> None:
        self.adjust = []

    # ---------------------------------------------------------------- playback

    def steer_at(self, t: float, with_adjust: bool = True) -> float:
        value = self.base_steer(t) + (self.adjust_at(t) if with_adjust else 0.0)
        return max(-1.0, min(1.0, value))

    def actions_at(self, t: float) -> set[str]:
        actions = set(self.hold)
        for e in self.events:
            if e.t <= t < e.t + e.duration:
                actions.add(e.action)
        return actions

    # ------------------------------------------------------------------ storage

    def to_dict(self) -> dict:
        data = {
            "version": VERSION, "track": self.track, "step_s": self.step_s,
            "steer": [round(s, 4) for s in self.steer], "hold": self.hold,
            "events": [{"t": e.t, "action": e.action, "duration": e.duration} for e in self.events],
            "laps": self.laps,
        }
        if self.adjust:
            data["adjust"] = [round(v, 4) for v in self.adjust]
        return data

    @classmethod
    def from_dict(cls, d: dict) -> "Timeline":
        def number(value, name, low=None):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"'{name}' must be a number")
            if low is not None and value < low:
                raise ValueError(f"'{name}' must be at least {low}")
            return float(value)

        def actions(names, name):
            if not isinstance(names, list) or any(n not in VALID_ACTIONS for n in names):
                raise ValueError(f"'{name}' must be a list of known actions {sorted(VALID_ACTIONS)}")
            return list(names)

        if not isinstance(d, dict) or d.get("version") != VERSION:
            raise ValueError(f"unsupported timeline (need version {VERSION})")
        steer = d.get("steer")
        if not isinstance(steer, list) or not steer:
            raise ValueError("'steer' must be a non-empty list")
        step = number(d.get("step_s"), "step_s")
        if step <= 0:
            raise ValueError("'step_s' must be positive")
        events = []
        for e in d.get("events", []):
            if not isinstance(e, dict) or e.get("action") not in VALID_ACTIONS:
                raise ValueError("each event needs a known 'action'")
            events.append(Event(number(e.get("t"), "event t", 0), e["action"],
                                number(e.get("duration"), "event duration", 0.001)))
        laps = [number(x, "lap time", 0) for x in d.get("laps", [])]
        if laps != sorted(laps):
            raise ValueError("'laps' must be in increasing order")
        adjust = d.get("adjust", [])
        if not isinstance(adjust, list):
            raise ValueError("'adjust' must be a list")
        # Older files may still carry "marks"; they are ignored.
        return cls(
            track=str(d.get("track", "")), step_s=step,
            steer=[max(-1.0, min(1.0, number(s, "steer sample"))) for s in steer],
            hold=actions(d.get("hold", ["accelerate"]), "hold"), events=events, laps=laps,
            adjust=[max(-MAX_ADJUST, min(MAX_ADJUST, number(v, "adjust sample"))) for v in adjust],
        )

    @classmethod
    def load(cls, path: pathlib.Path) -> "Timeline":
        try:
            return cls.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not valid JSON ({e})") from e
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e

    def save(self, path: pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), separators=(",", ":")) + "\n", encoding="utf-8")
        tmp.replace(path)  # never leave a half-written timeline behind

    @classmethod
    def test_weave(cls, seconds: float = 20.0, step_s: float = 0.05) -> "Timeline":
        """A gentle left/right weave with one trick, to try playback on the Wii."""
        n = int(seconds / step_s) + 1
        steer = []
        for i in range(n):
            t = i * step_s
            fade = min(1.0, t / 2.0, (seconds - t) / 2.0)
            steer.append(0.5 * math.sin(2 * math.pi * t / 6.0) * max(0.0, fade))
        return cls("test_weave", step_s, steer, events=[Event(10.0, "trick", 0.1)])
