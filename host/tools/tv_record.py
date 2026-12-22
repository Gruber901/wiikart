"""Teacher-student recording: Dolphin on the TV, filmed by the phone, with an RL teacher labeling.

Set up: the PC shows Dolphin on the TV (Win+P "Second screen only" is simplest), the phone films the TV
exactly as for Wii races, and calibration.json still fits (recalibrate with F4 in the main app if the phone
moved). Then, from host/:

  .venv-ml\\Scripts\\python.exe tools\\tv_record.py --minutes 30

Add --calibrate to click the TV's 4 corners in the camera picture first (do it whenever the phone moved;
it replaces calibration.json, which the Wii races use too, and keeps the old one as a backup). Recording
stops by itself if the room around the TV stops matching the calibration (the phone moved or zoomed).

Round 1 lets the teacher drive (from Dolphin's clean frames, with random lag and scrambled starts).
Round 2 (--student <model> --student-share 0.5) lets the student drive from the camera, like on the Wii,
while the teacher still labels what it would do (DAgger). Train with tools/train_distill.py.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import threading
import time
import tomllib

import cv2
import numpy as np

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.camera import open_capture  # noqa: E402
from wiikart.ml.dataset import INPUT_H, INPUT_W, STACK  # noqa: E402
from wiikart.ml.policy import BUTTON_OUTPUTS, ControlFilter, PolicyConfig  # noqa: E402
from wiikart.ml.recorder import FrameRecorder  # noqa: E402
from wiikart.ml.screen import MOVED_BELOW, RECT_H, RECT_W, ScreenCalibration  # noqa: E402
from wiikart.sim.client import DolphinSim  # noqa: E402
from wiikart.sim.distill import REVERSE_SPEED, LabelWriter, thumb  # noqa: E402
from wiikart.sim.env import EnvConfig, MkwEnv  # noqa: E402


MOVED_CHECK_S = 5.0     # how often the room around the TV is compared with calibration time
MOVED_CHECKS = 4        # this many failed checks in a row (20 s) stop the recording
MIN_FPS = 20.0          # slower camera (phone screen locked, app in the background) stops the recording
FPS_WINDOW_S = 5.0


def calibrate(cam_cfg: dict, path: pathlib.Path) -> ScreenCalibration | None:
    """Click the TV picture's 4 corners in the live camera view. Enter saves, Backspace undoes, Esc cancels.

    Uses Tk (part of Python): the ML environment's OpenCV is the build without windows."""
    import base64
    import tkinter as tk

    cap = open_capture(cam_cfg["source"], cam_cfg["width"], cam_cfg["height"], cam_cfg["fps"])
    if not cap.isOpened():
        print("camera not available (is the phone's webcam app running?)", file=sys.stderr)
        return None
    state = {"image": None, "points": [], "calib": None, "result": None, "scale": 1.0, "photo": None}
    root = tk.Tk()
    root.title("Calibrate: click the 4 corners of the TV picture. Enter = save, Backspace = undo, Esc = cancel")
    canvas = tk.Canvas(root, highlightthickness=0, cursor="crosshair")
    canvas.pack()
    status = tk.Label(root, text="Click the 4 corners of the TV picture", font=("Segoe UI", 12))
    status.pack(fill="x")

    def on_click(event):
        if len(state["points"]) < 4 and state["image"] is not None:
            state["points"].append((event.x / state["scale"], event.y / state["scale"]))

    def on_undo(_event):
        if state["points"]:
            state["points"].pop()

    def on_save(_event):
        calib = state["calib"]
        if calib is None:
            return
        if path.exists():
            backup = path.with_name(f"{path.stem}_before_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
            backup.write_bytes(path.read_bytes())
            print(f"previous calibration kept as {backup.name}")
        calib.save(path)
        state["result"] = calib
        root.destroy()

    def tick():
        ok, frame = cap.read()
        if ok and frame is not None:
            state["image"] = frame
        image = state["image"]
        if image is not None:
            scale = min(1.0, 1100 / image.shape[1], (root.winfo_screenheight() - 160) / image.shape[0])
            state["scale"] = scale
            view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            pts = state["points"]
            for i, (px, py) in enumerate(pts):
                p = (round(px * scale), round(py * scale))
                cv2.circle(view, p, 7, (0, 255, 255), 2)
                if i:
                    q = pts[i - 1]
                    cv2.line(view, (round(q[0] * scale), round(q[1] * scale)), p, (0, 255, 255), 1)
            state["calib"] = None
            if len(pts) == 4:
                try:
                    state["calib"] = ScreenCalibration.from_clicks(pts, image)
                    small = cv2.resize(state["calib"].rectify(image), (320, 180))
                    view[:180, -320:] = small           # the straightened TV picture
                    status.config(text="Check the preview (top right): Enter = save, Backspace = undo a corner")
                except ValueError as e:
                    status.config(text=f"{e}: Backspace and click again")
            else:
                status.config(text=f"Click the corners of the TV picture ({len(pts)} of 4)")
            ok, png = cv2.imencode(".png", view)
            photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
            canvas.config(width=view.shape[1], height=view.shape[0])
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=photo)
            state["photo"] = photo                      # Tk keeps no reference of its own
        root.after(60, tick)

    canvas.bind("<Button-1>", on_click)
    root.bind("<BackSpace>", on_undo)
    root.bind("<Return>", on_save)
    root.bind("<Escape>", lambda _e: root.destroy())
    root.after(0, tick)
    root.lift()
    root.attributes("-topmost", True)
    try:
        root.mainloop()
    finally:
        cap.release()
    return state["result"]


class CameraRecorder:
    """Records every camera frame, rectified, and keeps the last few small ones for a student."""

    def __init__(self, cfg: dict, calib: ScreenCalibration | None, session: pathlib.Path,
                 fake_lag_ms: float | None = None) -> None:
        self.cfg, self.calib, self.session = cfg, calib, session
        self.fake_lag_ms = fake_lag_ms          # test only: film Dolphin's own frames this late
        self.shown: collections.deque[tuple[int, np.ndarray]] = collections.deque(maxlen=120)
        self.small: collections.deque[np.ndarray] = collections.deque(maxlen=STACK)
        self.lock = threading.Lock()
        self.count = 0
        self.error: str | None = None
        self.first_image: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "CameraRecorder":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def stack(self) -> np.ndarray | None:
        """12 x 90 x 160 RGB stack of the newest camera frames (like the live AI's input)."""
        with self.lock:
            if not self.small:
                return None
            frames = list(self.small)
        frames = [frames[0]] * (STACK - len(frames)) + frames
        return np.concatenate(frames, axis=2).transpose(2, 0, 1)

    def show(self, rgb: np.ndarray) -> None:
        """Fake camera only: a Dolphin frame that is on screen from now."""
        self.shown.append((time.monotonic_ns(), rgb))

    def _fake_read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(1 / 29.5)
        want = time.monotonic_ns() - int(self.fake_lag_ms * 1e6)
        seen = [img for t, img in list(self.shown) if t <= want]
        if not seen:
            return True, np.zeros((RECT_H, RECT_W, 3), np.uint8)
        return True, cv2.cvtColor(cv2.resize(seen[-1], (RECT_W, RECT_H)), cv2.COLOR_RGB2BGR)

    def _run(self) -> None:
        c = self.cfg
        if self.fake_lag_ms is not None:
            cap = type("Fake", (), {"isOpened": lambda s: True, "read": lambda s: self._fake_read(),
                                    "release": lambda s: None})()
        else:
            cap = open_capture(c["source"], c["width"], c["height"], c["fps"])
        rec = FrameRecorder(self.session, (RECT_W, RECT_H), c["fps"])
        try:
            if not cap.isOpened():
                self.error = "camera not available (is the phone's webcam app running?)"
                return
            next_check, misses = 0, 0
            recent: collections.deque[int] = collections.deque()
            started_ns = 0
            while not self._stop.is_set():
                ok, image = cap.read()
                t_ns = time.monotonic_ns()
                if not ok or image is None:
                    self.error = "camera stopped sending frames"
                    return
                if self.first_image is None:
                    self.first_image = image
                recent.append(t_ns)
                while recent and t_ns - recent[0] > FPS_WINDOW_S * 1e9:
                    recent.popleft()
                started_ns = started_ns or t_ns
                if t_ns - started_ns > FPS_WINDOW_S * 1e9 and len(recent) < MIN_FPS * FPS_WINDOW_S:
                    self.error = (f"the camera is sending only {len(recent) / FPS_WINDOW_S:.1f} frames a second "
                                  "(phone screen locked or the webcam app in the background?): keep the app open "
                                  "with the screen on, and turn off battery saving")
                    return
                if self.calib is not None and t_ns >= next_check:
                    next_check = t_ns + int(MOVED_CHECK_S * 1e9)
                    match = self.calib.background_match(image)
                    misses = misses + 1 if match is not None and match < MOVED_BELOW else 0
                    if misses >= MOVED_CHECKS:
                        self.error = (f"the phone seems to have moved (room match {match:.2f}): "
                                      "fix it in place, turn off stabilization/auto-framing, run with --calibrate")
                        return
                rectified = image if self.calib is None else self.calib.rectify(image)
                rec.write(rectified, t_ns)
                small = cv2.cvtColor(cv2.resize(rectified, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA),
                                     cv2.COLOR_BGR2RGB)
                with self.lock:
                    self.small.append(small)
                    self.count += 1
        except Exception as e:  # noqa: BLE001 - reported to the main loop
            self.error = f"camera error: {e}"
        finally:
            cap.release()
            rec.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default="models/rl/luigi_scramble_1/best_0900.pt")
    ap.add_argument("--student", default="", help="a student model that drives from the camera (round 2+)")
    ap.add_argument("--student-share", type=float, default=0.0, help="share of episodes the student drives")
    ap.add_argument("--minutes", type=float, default=30.0, help="recording length")
    ap.add_argument("--state", action="append", default=None,
                    help="start state(s) or a folder of them (default: Luigi TT start + the lag_1 pool)")
    ap.add_argument("--track-id", type=int, default=0)
    ap.add_argument("--delay", type=int, default=4, help="teacher-driven episodes: least simulated lag")
    ap.add_argument("--delay-max", type=int, default=9)
    ap.add_argument("--scramble-prob", type=float, default=0.3)
    ap.add_argument("--episode-s", type=float, default=60.0, help="longest episode")
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--no-launch", action="store_true", help="use a scripting Dolphin that is already running")
    ap.add_argument("--no-fullscreen", action="store_true")
    ap.add_argument("--config", type=pathlib.Path, default=HOST_DIR / "config.toml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--calibrate", action="store_true",
                    help="click the TV corners first (before Dolphin starts) and save calibration.json")
    ap.add_argument("--fake-camera-lag-ms", type=float, default=None, help=argparse.SUPPRESS)  # test only
    args = ap.parse_args()

    import torch

    from wiikart.ml.model import load_model

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    fake = args.fake_camera_lag_ms is not None
    calib_path = HOST_DIR / cfg["ml"]["calibration"]
    if args.calibrate and not fake:
        if calibrate(cfg["camera"], calib_path) is None:
            print("calibration cancelled")
            return 1
    calib = None if fake else ScreenCalibration.load(calib_path)
    starts: list[str] = []
    for s in args.state or ["sim/states/luigi_tt_countdown.sav", "sim/pool/luigi_lag_1"]:
        p = pathlib.Path(s) if pathlib.Path(s).is_absolute() else HOST_DIR / s
        starts += sorted(str(q) for q in p.glob("*.sav")) if p.is_dir() else [str(p)]
    if not starts:
        print("no start states found", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher, t_info = load_model(HOST_DIR / args.teacher, device)
    student = load_model(HOST_DIR / args.student, device)[0] if args.student else None
    track = torch.tensor([args.track_id], device=device)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    session = HOST_DIR / "data" / ("tv_distill_test" if fake else "tv_distill") / stamp
    session.mkdir(parents=True, exist_ok=True)
    (session / "meta.json").write_text(json.dumps({
        "teacher": args.teacher, "student": args.student, "student_share": args.student_share,
        "delay": [args.delay, args.delay_max], "scramble_prob": args.scramble_prob, "track_id": args.track_id,
        "starts": len(starts)}, indent=2), encoding="utf-8")
    labels = LabelWriter(session / "labels.npz")

    sim = DolphinSim(port=args.port)
    if not args.no_launch:
        conf = ["Dolphin.Core.EmulationSpeed=0", "GFX.Settings.AspectRatio=3"]     # 3 = stretch to the TV
        if not args.no_fullscreen:
            conf.append("Dolphin.Display.Fullscreen=True")
        sim.launch(config=conf, log_path=session / "bridge.log")
    sim.connect(timeout_s=120)

    camera = CameraRecorder(cfg["camera"], calib, session, args.fake_camera_lag_ms).start()
    t_wait = time.monotonic()
    while camera.count == 0 and camera.error is None and time.monotonic() - t_wait < 15:
        time.sleep(0.1)
    if camera.error or camera.count == 0:
        print(camera.error or "no camera frames in 15 s", file=sys.stderr)
        camera.stop()
        if not args.no_launch:
            sim.kill()
        return 1
    if calib is not None and camera.first_image is not None and calib.appears_moved(camera.first_image):
        print("WARNING: the room around the TV looks different from calibration time. "
              "If the phone moved, stop and recalibrate (F4 in the main app).")

    rng = random.Random(args.seed)
    end = time.monotonic() + args.minutes * 60
    episode = 0
    totals = collections.Counter()
    try:
        while time.monotonic() < end:
            student_drives = student is not None and rng.random() < args.student_share
            # The student's lag is real (camera + TV), so its episodes add none; the teacher's get random lag.
            delay = 0 if student_drives else rng.randint(args.delay, args.delay_max)
            env = MkwEnv(sim, EnvConfig(start_states=starts, track_id=args.track_id, delay_steps=delay,
                                        max_steps=int(args.episode_s * 30), steady_gas=True,
                                        reverse_speed=REVERSE_SPEED,
                                        drift_min_hold=50, scramble_prob=args.scramble_prob),
                         seed=rng.randrange(1 << 30))
            filters = {k: ControlFilter(PolicyConfig(item_period_s=0.0, recovery_enabled=False, steady_gas=False,
                                                     wheelie_threshold=t_info.get("clear_threshold")))
                       for k in ("teacher", "student")}
            obs, _ = env.reset()
            t_next = time.perf_counter()
            t = 0.0
            while True:
                with torch.inference_mode():
                    x = torch.from_numpy(obs[None]).to(device).float() / 255.0
                    s_logits, b_logits, _ = teacher(x, track)
                    steer_p = torch.softmax(s_logits, 1)[0].cpu().numpy()
                    button_p = torch.sigmoid(b_logits)[0].cpu().numpy()
                    # The frame now on the TV is obs's newest one: label it with the teacher's choice.
                    newest = obs[-3:].transpose(1, 2, 0)
                    race = env.race or {}
                    labels.add(time.monotonic_ns(), steer_p, button_p, newest, episode, student_drives, delay,
                               race.get("speed", float("nan")), race.get("completion", float("nan")))
                    if fake:
                        camera.show(np.ascontiguousarray(newest))
                    if student_drives:
                        cam = camera.stack()
                        xs = torch.from_numpy(cam[None]).to(device).float() / 255.0
                        ss, sb, _ = student(xs, track)
                        steer, acts = filters["student"].update(torch.softmax(ss, 1)[0].cpu().numpy(),
                                                                torch.sigmoid(sb)[0].cpu().numpy(), t)
                    else:
                        steer, acts = filters["teacher"].update(steer_p, button_p, t)
                t += 1 / 30
                buttons = tuple(int(n in acts) for n in BUTTON_OUTPUTS)
                t_next += 1 / 30
                ahead = t_next - time.perf_counter()
                if ahead > 0:
                    time.sleep(ahead)
                else:
                    t_next = time.perf_counter()    # fell behind: don't rush to catch up
                obs, _, term, trunc, info = env.step((float(steer), buttons))
                if camera.error:
                    raise RuntimeError(camera.error)
                if term or trunc:
                    e = info["episode"]
                    who = "student" if student_drives else f"teacher (lag {delay})"
                    print(f"episode {episode}: {who}, {e['steps'] / 30:.0f} s, "
                          f"gain {e['completion'] - e['start_completion']:+.2f} laps, off-road {e['offroad_steps']}, "
                          f"scrambled {e['scrambled']}", flush=True)
                    totals["student" if student_drives else "teacher"] += e["steps"]
                    break
            labels.save()
            episode += 1
    except KeyboardInterrupt:
        print("stopped")
    except RuntimeError as e:
        print(f"STOPPED: {e}")
    finally:
        labels.save()
        camera.stop()
        if not args.no_launch:
            sim.kill()
    print(f"saved {session}: {len(labels)} labeled decisions ({totals['teacher'] / 1800:.1f} min teacher, "
          f"{totals['student'] / 1800:.1f} min student), {camera.count} camera frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
