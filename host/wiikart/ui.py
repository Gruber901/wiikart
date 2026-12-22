"""pygame HUD: connection, steering, held buttons, LEDs and link health."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import pygame

from .autopilot import PLAYING, AutoStatus
from .link import Telemetry
from .wiimote import BUTTON_NAMES, Tuning, WiimoteState

WIDTH, HEIGHT = 760, 620
ML_PANEL_W = 344
BG = (24, 26, 32)
PANEL = (38, 41, 50)
TEXT = (228, 230, 236)
DIM = (140, 146, 160)
GOOD = (70, 190, 120)
WARN = (235, 170, 60)
BAD = (230, 85, 85)
ACCENT = (80, 150, 240)

HELP = [
    "W gas   S brake   A/D or J/L steer   other key mid-turn: half turn (drifting: soft drift)",
    "Space hop/drift   E item   R hold behind   X throw back   Q trick   P pause   Esc Home",
    "Arrows menu   Enter confirm   Backspace back   G = A button",
    "F5 sync   F8 disconnect   F1 flip gravity   F2 flip steering   F3 trick axis",
    "Autopilot: F9 start   F10 cancel   A/D or J/L nudge the steering   / lap line",
]


@dataclass
class MlView:
    track: str
    driver: str
    alive: bool
    recording: bool
    steer: float
    status: dict = field(default_factory=dict)
    preview: tuple[int, bytes, bool] | None = None
    corners: list[tuple[float, float]] | None = None     # set while calibrating
    target: str = "TV"                                   # what the corners outline


class Hud:
    def __init__(self, screen: pygame.Surface) -> None:
        self.screen = screen
        self.font = pygame.font.Font(None, 24)
        self.small = pygame.font.Font(None, 20)
        self.big = pygame.font.Font(None, 34)
        self.preview_rect = pygame.Rect(WIDTH + 8, 12, 320, 180)
        self.preview_raw = False
        self._preview_id = -1
        self._preview: pygame.Surface | None = None

    def preview_point(self, pos: tuple[int, int]) -> tuple[float, float] | None:
        """A click on the raw camera preview, as 0..1 image coordinates."""
        r = self.preview_rect
        if not self.preview_raw or not r.collidepoint(pos):
            return None
        return (pos[0] - r.x) / max(r.w - 1, 1), (pos[1] - r.y) / max(r.h - 1, 1)

    def _draw_ml(self, ml: MlView) -> None:
        s, r = self.screen, self.preview_rect
        x = r.x
        pygame.draw.rect(s, PANEL, r)
        if ml.preview is not None and ml.preview[0] != self._preview_id:
            try:
                image = pygame.image.load(io.BytesIO(ml.preview[1]), "preview.jpg").convert()
                self._preview = pygame.transform.smoothscale(image, r.size)
                self._preview_id, self.preview_raw = ml.preview[0], ml.preview[2]
            except pygame.error:
                pass
        if self._preview is not None:
            s.blit(self._preview, r)
        if ml.corners is not None:
            for i, (px, py) in enumerate(ml.corners):
                point = (r.x + round(px * (r.w - 1)), r.y + round(py * (r.h - 1)))
                pygame.draw.circle(s, WARN, point, 5, 2)
                self._text(str(i + 1), point[0] + 6, point[1] - 6, WARN, self.small)

        st = ml.status
        driving = ml.driver == "ai"
        self._text("AI DRIVING" if driving else "HUMAN DRIVING", x, 202, GOOD if driving else ACCENT)
        self._text("REC" if ml.recording else "not recording", x + 200, 202, BAD if ml.recording else DIM)
        fps, age, infer = st.get("fps"), st.get("age_ms"), st.get("infer_ms")
        rows = [
            (f"Track: {ml.track}", TEXT),
            (f"Camera {fps:.1f} fps" if fps else "Camera: no frames yet", DIM if fps else WARN),
            (f"Frame age {age:.0f} ms" if age is not None else "Frame age -",
             BAD if age is not None and age > 200 else DIM),
            (f"Model {infer:.1f} ms   steering {ml.steer:+.2f}" if infer is not None else "Model: idle", DIM),
            ("TV calibrated" if st.get("calibrated") else "TV NOT calibrated: press F4",
             DIM if st.get("calibrated") else WARN),
        ]
        items = st.get("items")
        if items:
            shown = lambda value: "?" if value is None else value
            rows.append((f"Item {shown(items['item'])}  place {shown(items['place'])}  lap {shown(items['lap'])}", TEXT))
            rows.append((f"{items['phase']}: {items['decision']}"[:44], DIM))
        if st.get("stuck_paused"):
            rows.append(("AI paused: stuck. Drive out, then F7 twice", BAD))
        elif st.get("recoveries"):
            rows.append((f"Wall recoveries this run: {st['recoveries']}", WARN))
        if st.get("moved"):
            rows.append(("CAMERA MAY HAVE MOVED: press F4", BAD))
        if not ml.alive:
            rows.append(("ML worker stopped (see logs/ml_worker.log)", BAD))
        if st.get("error"):
            rows.append((str(st["error"])[:44], BAD))
        if ml.corners is not None:
            rows.append((f"Click {ml.target} corner {len(ml.corners) + 1} of 4 (F4 cancels)"[:44], WARN))
        for i, (text, color) in enumerate(rows):
            self._text(text, x, 230 + i * 21, color, self.small)
        for i, text in enumerate(("F4 calibrate TV", "F6 record on/off", "F7 AI on/off",
                                  "F10 stop AI   any driving key: take over")):
            self._text(text, x, 500 + i * 21, TEXT, self.small)

    def _text(self, text: str, x: int, y: int, color=TEXT, font=None) -> None:
        self.screen.blit((font or self.font).render(text, True, color), (x, y))

    def _status(self, t: Telemetry, focused: bool) -> tuple[str, tuple[int, int, int]]:
        if not focused:
            return "CLICK THIS WINDOW - controls released", WARN
        if not t.link:
            return "Waiting for ESP32...", WARN
        if t.hid:
            return f"Connected to Wii {t.wii_addr}", GOOD
        if t.discoverable:
            return "Sync window open: press the Wii's red SYNC", ACCENT
        return "Not connected: press F5, then the Wii's SYNC", WARN

    def _auto_line(self, auto: AutoStatus | None) -> tuple[str, tuple[int, int, int]]:
        if auto is None:
            return "Autopilot: no timeline loaded", DIM
        if auto.state == PLAYING:
            laps = f"  lap {min(auto.laps_done + 1, auto.laps_total)}/{auto.laps_total}" if auto.laps_total else ""
            return (f"AUTOPILOT  {auto.t:5.1f} / {auto.duration:.1f} s{laps}  nudge {auto.nudge:+.2f}"
                    f"  learned {auto.learned_spots}  (A/D nudge, other keys or F10 stop)", GOOD)
        return (f"Autopilot ready (F9): {auto.track}, {auto.duration:.0f} s, "
                f"{auto.learned_spots} learned spots", ACCENT)

    def draw(self, state: WiimoteState, t: Telemetry, tuning: Tuning, focused: bool,
             rtt_ms: float | None, log_lines: list[str], auto: AutoStatus | None = None,
             ml: MlView | None = None) -> None:
        s = self.screen
        s.fill(BG)
        status, color = self._status(t, focused)
        pygame.draw.rect(s, PANEL, (12, 12, WIDTH - 24, 46), border_radius=6)
        pygame.draw.circle(s, color, (34, 35), 8)
        self._text(status, 52, 23, color, self.big if len(status) < 38 else self.font)

        # Steering bar
        self._text("Steering", 16, 70, DIM)
        bar = pygame.Rect(16, 92, WIDTH - 32, 30)
        pygame.draw.rect(s, PANEL, bar, border_radius=5)
        mid = bar.centerx
        span = int(state.steer * (bar.width / 2 - 2))
        fill = pygame.Rect(min(mid, mid + span), bar.y + 3, abs(span), bar.height - 6)
        pygame.draw.rect(s, ACCENT, fill, border_radius=3)
        pygame.draw.line(s, TEXT, (mid, bar.y), (mid, bar.bottom - 1), 2)
        self._text(f"{state.steer * tuning.max_angle_deg:+.0f} deg", WIDTH - 100, 70, DIM)

        # Buttons
        self._text("Buttons", 16, 134, DIM)
        x = 16
        for bit, name in BUTTON_NAMES.items():
            label = self.small.render(name, True, BG if state.buttons & bit else DIM)
            w = label.get_width() + 14
            pygame.draw.rect(s, GOOD if state.buttons & bit else PANEL, (x, 156, w, 26),
                             border_radius=5)
            s.blit(label, (x + 7, 162))
            x += w + 5

        # LEDs and status
        self._text("Player", 16, 196, DIM)
        for i in range(4):
            on = bool(t.leds & (1 << i))
            pygame.draw.circle(s, GOOD if on else PANEL, (92 + i * 24, 204), 8)
        self._text("Rumble", 210, 196, WARN if t.rumble else DIM)
        self._text(f"Mode 0x{t.mode:02X}", 300, 196, DIM)
        self._text(f"Accel {state.ax} {state.ay} {state.az}", 420, 196, DIM)

        rtt = f"{rtt_ms:.0f} ms" if rtt_ms is not None else "-"
        self._text(f"PC->ESP {t.states_per_s}/s    ESP->Wii {t.reports_per_s}/s    "
                   f"round trip {rtt}    bad frames {t.bad_frames}", 16, 226, DIM, self.small)
        self._text(f"gravity {tuning.gravity_sign:+d} (F1)    steering {tuning.steer_sign:+d} (F2)"
                   f"    trick axis {tuning.trick_axis.upper()} (F3)", 16, 248, DIM, self.small)

        # Autopilot
        text, color = self._auto_line(auto)
        pygame.draw.rect(s, PANEL, (12, 272, WIDTH - 24, 30), border_radius=6)
        self._text(text, 24, 279, color, self.small)

        # Help
        pygame.draw.rect(s, PANEL, (12, 312, WIDTH - 24, 120), border_radius=6)
        for i, line in enumerate(HELP):
            self._text(line, 24, 320 + i * 21, TEXT, self.small)

        # ESP32 log and app messages
        self._text("Log", 16, 442, DIM)
        for i, line in enumerate(log_lines[-8:]):
            self._text(line[:96], 16, 464 + i * 19, DIM, self.small)
        if ml is not None:
            self._draw_ml(ml)
        pygame.display.flip()
