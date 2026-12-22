"""WiiKart: play on a real Wii from the keyboard.  python -m wiikart [--port COM11]"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time
import tomllib

import pygame
import serial

from . import link as wlink
from .autopilot import FINISHED, IDLE, Autopilot, NudgeConfig
from .keyboard import Bindings
from .logger import SessionLog
from .ml.client import WorkerClient
from .ml.policy import AIDriver
from .ml.recorder import AI, HUMAN, ControlRecorder, new_session_dir
from .ml.tracks import load_tracks
from .ml.view import FULL, P3
from .timeline import Timeline
from .ui import HEIGHT, ML_PANEL_W, WIDTH, Hud, MlView
from .wiimote import Calibration, Controller, Tuning, TurnKeys, WiimoteState

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
UI_PERIOD = 1 / 30
HOTKEYS = ("start", "cancel", "mark_lap")


def get_pressed():
    """Held keys. A separate function so tests can stand in for the keyboard."""
    return pygame.key.get_pressed()


def load_autopilot(args: argparse.Namespace, cfg: dict) -> tuple[Autopilot | None, pathlib.Path | None]:
    """The timeline from --timeline, else the one named in config.toml (if the file exists)."""
    section = cfg.get("autopilot")
    if args.timeline is None and section is None:
        return None, None
    path = args.timeline or (args.config.parent / section["timeline"])
    if not path.exists():
        if args.timeline is not None:
            raise ValueError(f"Timeline not found: {path}")
        return None, None
    defaults = NudgeConfig()
    section = section or {}
    nudge = NudgeConfig(
        max=float(section.get("nudge_max", defaults.max)),
        ramp_ms=float(section.get("nudge_ramp_ms", defaults.ramp_ms)),
        return_ms=float(section.get("nudge_return_ms", defaults.return_ms)),
        half=float(section.get("nudge_half", defaults.half)),
        lead_s=float(section.get("nudge_lead_s", defaults.lead_s)),
    )
    return Autopilot(Timeline.load(path), nudge), path


def load_tuning(cfg: dict) -> Tuning:
    s, t = cfg["steering"], cfg["trick"]
    return Tuning(
        max_angle_deg=s["max_angle_deg"], ramp_ms=s["ramp_ms"], return_ms=s["return_ms"],
        half_factor=s["half_factor"], drift_other_key=s.get("drift_other_key", -0.5),
        gravity_sign=s["gravity_sign"], steer_sign=s["steer_sign"],
        noise_lsb=s["noise_lsb"], trick_axis=t["axis"], trick_g=t["magnitude_g"],
        trick_half_cycle_ms=t["half_cycle_ms"], trick_half_cycles=t["half_cycles"],
    )


def start_worker(args: argparse.Namespace, cfg: dict) -> tuple[WorkerClient, str]:
    """Start the camera and model process. Returns it and the validated track slug."""
    ml, camera, base = cfg["ml"], cfg["camera"], args.config.parent
    slug = args.track or ml["track"]
    tracks = load_tracks()
    if slug not in tracks:
        raise ValueError(f"Unknown track '{slug}'. Choose from: {', '.join(tracks)}")
    model = getattr(args, "model", None) or base / ml["model"]
    if not pathlib.Path(model).exists():
        raise ValueError(f"Model not found: {model}")
    policy = {"item_period_s": ml["item_period_s"], "max_frame_age_ms": ml["max_frame_age_ms"]}
    policy.update({k: ml[k] for k in ("wheelie_enabled", "wheelie_threshold", "wheelie_min_clear_s",
                                      "wheelie_cooldown_s", "wheelie_steer_limit", "steady_gas",
                                      "recovery_enabled", "stuck_motion", "stuck_slow_threshold",
                                      "stuck_slow_window_s", "stuck_after_s", "recovery_arm_s",
                                      "recovery_reverse_s", "recovery_steer", "recovery_steer_sign",
                                      "recovery_max", "recovery_window_s",
                                      "recovery_repeat_extra_s", "recovery_reverse_max_s", "recovery_cooldown_s", "drift_min_hold_s", "model_reverse",
                                      "model_reverse_max_s",
                                      "trick_threshold", "steer_smoothing") if k in ml})
    items = dict(cfg.get("items", {}))
    item_mode = items.pop("mode", "timer")
    hud_model = base / items.pop("hud_model", "models/hud.pt")
    if item_mode not in ("timer", "smart"):
        raise ValueError(f"[items] mode must be timer or smart, not '{item_mode}'")
    if item_mode == "smart" and not hud_model.exists():
        raise ValueError(f"Smart items need {hud_model.name}: run tools/label_hud.py, then tools/train_hud.py")
    view = P3 if getattr(args, "p3", False) else FULL
    if view == P3 and item_mode == "smart":
        raise ValueError('Smart items read full-screen HUD positions: set [items] mode = "timer" for --p3')
    policy.update({"item_mode": item_mode, "item_rules": items})
    calibration = ml.get("p3_calibration", "calibration_p3.json") if view == P3 else ml["calibration"]
    slow_model = base / ml["stuck_model"] if ml.get("stuck_model") else None
    if slow_model is not None and not slow_model.exists():
        raise ValueError(f"[ml] stuck_model {slow_model.name} not found: run tools/train_slow.py")
    config = {"source": camera["source"], "width": camera["width"], "height": camera["height"],
              "fps": camera["fps"], "model": str(model), "view": view,
              "calibration": str(base / calibration), "track_id": tracks[slug].id, "policy": policy,
              "hud_model": str(hud_model) if item_mode == "smart" else None,
              "slow_model": str(slow_model) if slow_model is not None else None,
              "item_log": str(base / cfg["log"]["dir"] / "item_decisions.jsonl")}
    return WorkerClient(base / ml["python"], HOST_DIR, config, base / cfg["log"]["dir"] / "ml_worker.log"), slug


def run(args: argparse.Namespace) -> int:
    with args.config.open("rb") as f:
        cfg = tomllib.load(f)
    use_ai = getattr(args, "ai", False)
    use_p3 = getattr(args, "p3", False)
    if use_p3 and not use_ai:
        raise ValueError("--p3 needs --ai")

    calibration = Calibration.from_eeprom((args.config.parent / cfg["calibration"]["eeprom"]).read_bytes())
    tuning = load_tuning(cfg)
    controller = Controller(calibration, tuning)
    autopilot, timeline_path = load_autopilot(args, cfg)
    port = args.port or cfg["link"]["port"]
    if port == "auto":
        port = wlink.find_port()
    rate_hz = cfg["link"]["rate_hz"]

    worker: WorkerClient | None = None
    track_slug = ""
    pygame.init()
    try:
        screen = pygame.display.set_mode((WIDTH + (ML_PANEL_W if use_ai else 0), HEIGHT))
        pygame.display.set_caption(f"WiiKart - {port}")
        bindings = Bindings(cfg["keys"], pygame.key.key_code)
        auto_cfg = cfg.get("autopilot", {})
        hotkeys = {pygame.key.key_code(auto_cfg[name]): name for name in HOTKEYS if name in auto_cfg}
        driving_codes = {code for codes in bindings.codes.values() for code in codes}
        left_codes = bindings.codes.get("steer_left", [])
        right_codes = bindings.codes.get("steer_right", [])
        steer_codes = set(left_codes) | set(right_codes)           # these nudge, not cancel
        nudge_keys = TurnKeys()     # the other steering key during a nudge makes it gentle
        hud = Hud(screen)
        ml_keys: dict[int, str] = {}
        if use_ai:
            ml_keys = {pygame.key.key_code(cfg["ml"][f"{name}_key"]): name
                       for name in ("calibrate", "record", "ai")}
            worker, track_slug = start_worker(args, cfg)
        serial_link = wlink.SerialLink(port, cfg["link"]["baud"])
    except Exception:
        if worker is not None:
            worker.close()
        pygame.quit()
        raise

    ai = AIDriver(cfg["ml"]["max_frame_age_ms"]) if use_ai else None
    recorder: ControlRecorder | None = None
    corners: list[tuple[float, float]] | None = None
    ai_steer = 0.0

    log = None
    if cfg["log"]["enabled"] and not args.no_log:
        log = SessionLog(args.config.parent / cfg["log"]["dir"],
                         {"port": port, "track": args.track, "character": args.character,
                          "notes": args.notes})

    telemetry = wlink.Telemetry()
    log_lines: list[str] = []
    sent_at = [0.0] * 256
    rtt_ms: float | None = None
    period = 1 / rate_hz
    start = last = time.perf_counter()
    next_tick = start
    next_ui = start
    state = WiimoteState(0, 0, 0, 0, 0.0)
    if autopilot is None:
        log_lines.append("No autopilot timeline loaded (see [autopilot] in config.toml)")

    def flush_auto() -> None:
        """Show the autopilot's messages, and save the timeline when it has learned something."""
        log_lines.extend(autopilot.pop_messages())
        if autopilot.take_dirty():
            try:
                autopilot.timeline.save(timeline_path)
            except OSError as e:
                log_lines.append(f"Could not save the timeline: {e}")

    def end_run(reason: str) -> None:
        autopilot.commit()
        log_lines.append(f"Autopilot {reason}")
        flush_auto()

    def handle_auto_key(key: int) -> bool:
        """Autopilot hotkeys, and any non-steering driving key taking control back."""
        if autopilot is None:
            return False
        name = hotkeys.get(key)
        if name == "start":
            if autopilot.start(time.perf_counter()):
                log_lines.append("Autopilot started: hold A/D to nudge the steering, it learns")
        elif name == "cancel":
            if autopilot.cancel():
                end_run("cancelled")
        elif name == "mark_lap":
            message = autopilot.lap_line(time.perf_counter())
            if message:
                log_lines.append(message)
                flush_auto()
        elif autopilot.playing and key in driving_codes and key not in steer_codes:
            autopilot.cancel()
            end_run("stopped: you took over")
        else:
            return False
        return True

    def stop_ai(reason: str) -> None:
        if ai is not None and ai.enabled:
            ai.stop()
            worker.send("ai", on=False)
            log_lines.append(f"AI stopped: {reason}")

    def stop_recording() -> None:
        nonlocal recorder
        if recorder is not None:
            worker.send("record_stop")
            log_lines.append(f"Recording saved: {recorder.session.name}")
            recorder.close()
            recorder = None

    def toggle_recording() -> None:
        nonlocal recorder
        if recorder is not None:
            stop_recording()
        elif not worker.status().get("calibrated"):
            log_lines.append("Calibrate the TV before recording (F4)")
        else:
            ml_cfg = cfg["ml"]
            session = new_session_dir(args.config.parent / ml_cfg["data"], track_slug,
                                      {"mode": ml_cfg["mode"], "character": args.character or ml_cfg["character"],
                                       "kart": ml_cfg["kart"], "notes": args.notes,
                                       "view": P3 if use_p3 else FULL, "players": 4 if use_p3 else 1})
            recorder = ControlRecorder(session)
            worker.send("record", dir=str(session))
            log_lines.append(f"Recording {track_slug}: {session.name}")

    def toggle_ai() -> None:
        if ai.enabled:
            stop_ai("F7")
        elif autopilot is not None and autopilot.playing:
            log_lines.append("Stop the autopilot before starting the AI")
        elif not worker.alive or not worker.status().get("calibrated"):
            log_lines.append("AI needs a running camera worker and a calibrated TV")
        else:
            worker.clear_command()
            ai.enable()
            worker.send("ai", on=True)
            log_lines.append("AI driving: any driving key takes over")

    def handle_ml_key(key: int) -> bool:
        nonlocal corners
        if ai is None:
            return False
        name = ml_keys.get(key)
        if name == "calibrate":
            corners = [] if corners is None else None
            worker.send("show_raw", on=corners is not None)
        elif name == "record":
            toggle_recording()
        elif name == "ai":
            toggle_ai()
        elif ai.enabled and hotkeys.get(key) == "cancel":
            stop_ai("F10")
        elif ai.enabled and hotkeys.get(key) == "start":
            log_lines.append("Stop the AI before starting the autopilot")
        else:
            if ai.enabled and key in driving_codes:
                ai.takeover()
                worker.send("ai", on=False)
                log_lines.append("You took over from the AI")
            return False
        return True

    def handle_click(pos: tuple[int, int]) -> None:
        nonlocal corners
        point = hud.preview_point(pos) if corners is not None else None
        if point is None:
            return
        corners.append(point)
        if len(corners) == 4:
            worker.send("calibrate", points=[list(p) for p in corners])
            worker.send("show_raw", on=False)
            corners = None
            log_lines.append("TV calibration sent")

    if args.autostart and autopilot is not None:
        autopilot.start(time.perf_counter())

    try:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if ai is not None:
                        handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    if handle_ml_key(event.key):
                        continue
                    if handle_auto_key(event.key):
                        continue
                    if event.key == pygame.K_F1:
                        tuning.gravity_sign *= -1
                    elif event.key == pygame.K_F2:
                        tuning.steer_sign *= -1
                    elif event.key == pygame.K_F3:
                        controller.cycle_trick_axis()
                    elif event.key == pygame.K_F5:
                        serial_link.send_command(wlink.T_SYNC)
                    elif event.key == pygame.K_F8:
                        serial_link.send_command(wlink.T_DISCONNECT)

            now = time.perf_counter()
            dt = min(now - last, 0.05)
            last = now

            # Losing focus releases everything, so keys can never stick.
            focused = pygame.key.get_focused() or args.seconds is not None
            if autopilot is not None and autopilot.playing and not focused:
                autopilot.cancel()
                end_run("stopped: window lost focus")

            if not focused:
                controller.release_item()

            ai_out = None
            if ai is not None:
                if not focused:
                    stop_ai("window lost focus")
                if not worker.alive:
                    stop_ai("worker stopped")
                    stop_recording()
                command = worker.command()
                if ai.enabled and command is not None and command.get("error"):
                    stop_ai(str(command["error"]))
                ai_out = ai.output(command, time.monotonic_ns())

            pressed = get_pressed()
            auto_out = None
            if autopilot is not None:
                direction, half = 0.0, False
                if autopilot.playing and focused:
                    direction, half = nudge_keys.update(any(pressed[c] for c in left_codes),
                                                        any(pressed[c] for c in right_codes))
                else:
                    nudge_keys.update(False, False)
                auto_out = autopilot.output(now, direction, half)
                if autopilot.state == FINISHED:
                    end_run("finished")
                    autopilot.state = IDLE
                else:
                    flush_auto()
            if ai_out is not None:
                ai_steer, actions = ai_out
                state = controller.update(actions, dt, steer_override=ai_steer)
            elif auto_out is not None:
                auto_steer, actions = auto_out
                state = controller.update(actions, dt, steer_override=auto_steer)
            else:
                actions = bindings.actions(lambda code: pressed[code]) if focused else set()
                state = controller.update(actions, dt)

            seq = serial_link.send_state(state.buttons, state.ax, state.ay, state.az)
            sent_at[seq] = now
            if ai is not None:
                took_over = ai.pop_takeover()
                if recorder is not None:
                    recorder.write(state.steer, state.buttons, "trick" in actions,
                                   AI if ai_out is not None else HUMAN, took_over)
            if log:
                log.write(seq, state.buttons, state.ax, state.ay, state.az, state.steer, actions,
                          autopilot.time(now) if auto_out is not None else None,
                          autopilot.nudge if auto_out is not None else 0.0)

            for frame in serial_link.poll():
                if frame.type == wlink.T_TELEMETRY:
                    parsed = wlink.Telemetry.parse(frame.payload)
                    if parsed:
                        telemetry = parsed
                        if parsed.link and sent_at[parsed.last_seq]:
                            rtt_ms = (time.perf_counter() - sent_at[parsed.last_seq]) * 1000
            log_lines.extend(serial_link.decoder.take_lines())
            del log_lines[:-50]

            if now >= next_ui:
                next_ui = now + UI_PERIOD
                ml_view = None
                if ai is not None:
                    ml_view = MlView(f"{track_slug} (player 3)" if use_p3 else track_slug,
                                     AI if ai.enabled else HUMAN, worker.alive, recorder is not None,
                                     state.steer, worker.status(), worker.preview(), corners,
                                     "player 3 quadrant" if use_p3 else "TV")
                hud.draw(state, telemetry, tuning, focused, rtt_ms, log_lines,
                         autopilot.status(now) if autopilot is not None else None, ml_view)

            if args.seconds is not None and now - start >= args.seconds:
                running = False

            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
    except serial.SerialException as e:
        print(f"Serial connection lost: {e}", file=sys.stderr)
        return 1
    finally:
        if autopilot is not None and autopilot.playing:
            autopilot.cancel()
            end_run("stopped: app closed")
        if worker is not None:
            stop_ai("app closed")
            stop_recording()
            worker.close()
        serial_link.close()
        if log:
            log.close()
        pygame.quit()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="wiikart", description=__doc__)
    ap.add_argument("--port", help="serial port, e.g. COM11 (default: from config.toml)")
    ap.add_argument("--config", type=pathlib.Path, default=HOST_DIR / "config.toml")
    ap.add_argument("--timeline", type=pathlib.Path, help="autopilot timeline (default: config.toml)")
    ap.add_argument("--ai", action="store_true", help="enable the camera, recording and AI driver")
    ap.add_argument("--model", type=pathlib.Path, help="AI model file (default: from config.toml)")
    ap.add_argument("--p3", action="store_true", help="4-player split-screen: the AI is player 3 (bottom-left)")
    ap.add_argument("--autostart", action="store_true", help=argparse.SUPPRESS)  # smoke test
    ap.add_argument("--no-log", action="store_true", help="don't write a session log")
    ap.add_argument("--track", default="", help="log metadata")
    ap.add_argument("--character", default="", help="log metadata")
    ap.add_argument("--notes", default="", help="log metadata")
    ap.add_argument("--seconds", type=float, help=argparse.SUPPRESS)  # automated smoke test
    args = ap.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:       # Ctrl+C: run() has already released controls and saved files
        print("Stopped.")
        return 0
    except (RuntimeError, ValueError, OSError, serial.SerialException) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
