"""Host side of the Dolphin bridge: launch the scripting Dolphin and drive it in lockstep."""
from __future__ import annotations

import json
import math
import os
import pathlib
import socket
import subprocess
import time
from dataclasses import dataclass

import numpy as np

SERVER_SCRIPT = pathlib.Path(__file__).with_name("dolphin_server.py")
# Set these environment variables if your files are somewhere else.
DEFAULT_DOLPHIN = pathlib.Path(os.environ.get("WIIKART_DOLPHIN", r"C:\Dolphin\scripting\Dolphin.exe"))
DEFAULT_GAME = pathlib.Path(os.environ.get("WIIKART_GAME", r"C:\Games\WiiGames\RMCE01.iso"))
DEFAULT_USERS_DIR = pathlib.Path(os.environ.get("WIIKART_DOLPHIN_USERS", r"C:\Dolphin\users"))
DEFAULT_PORT = 47800
G = 9.8

# Same meaning as wiikart.wiimote.ACTION_BUTTONS, as Dolphin scripting button names.
# Menu directions are screen directions for a remote held sideways.
ACTION_BUTTONS = {
    "accelerate": "Two", "brake": "One", "drift": "B", "item": "Up", "item_back": "Left",
    "pause": "Plus", "minus": "Minus", "home": "Home", "a": "A",
    "confirm": "Two", "back": "One",
    "menu_up": "Right", "menu_down": "Left", "menu_left": "Up", "menu_right": "Down",
}


@dataclass
class Tilt:
    """Steering as accelerometer gravity, like the ESP32 path (config.toml [steering])."""
    max_angle_deg: float = 45.0
    gravity_sign: int = -1
    steer_sign: int = -1

    def accel(self, steer: float) -> list[float]:
        theta = math.radians(max(-1.0, min(1.0, steer)) * self.max_angle_deg)
        return [self.gravity_sign * G * math.cos(theta), self.steer_sign * G * math.sin(theta), 0.0]


def buttons_for(actions) -> list[str]:
    out = []
    for a in actions:
        name = ACTION_BUTTONS.get(a, a)     # raw Dolphin names (e.g. "A", "Two") pass through
        if name not in out:
            out.append(name)
    return out


def prepare_user_dir(user_dir: pathlib.Path, dolphin: pathlib.Path = DEFAULT_DOLPHIN) -> None:
    """Copy the main portable user folder's settings and Wii save once, for an extra copy of Dolphin."""
    import shutil

    source = pathlib.Path(dolphin).parent / "User"
    for sub in ("Config", "Wii"):
        if not (user_dir / sub).exists() and (source / sub).exists():
            shutil.copytree(source / sub, user_dir / sub)


class DolphinSim:
    def __init__(self, port: int = DEFAULT_PORT, tilt: Tilt | None = None) -> None:
        self.port = port
        self.tilt = tilt or Tilt()
        self.proc: subprocess.Popen | None = None
        self.sock: socket.socket | None = None
        self.reader = None

    # --- process -------------------------------------------------------------------------------
    def launch(self, dolphin: pathlib.Path = DEFAULT_DOLPHIN, game: pathlib.Path = DEFAULT_GAME,
               batch: bool = False, config: list[str] | None = None,
               log_path: pathlib.Path | None = None, user_dir: pathlib.Path | None = None) -> None:
        """user_dir: a separate Dolphin user folder, so several copies can run side by side."""
        env = dict(os.environ, WIIKART_SIM_PORT=str(self.port), WIIKART_SIM_DIR=str(SERVER_SCRIPT.parent))
        if log_path is not None:
            env["WIIKART_SIM_LOG"] = str(log_path)
        args = [str(dolphin), "--exec", str(game), "--script", str(SERVER_SCRIPT)]
        if user_dir is not None:
            prepare_user_dir(pathlib.Path(user_dir), dolphin)
            args += ["--user", str(user_dir)]
        if batch:
            args.append("--batch")
        for c in config or []:
            args += ["-C", c]
        self.proc = subprocess.Popen(args, env=env)

    def connect(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no Dolphin bridge on port {self.port}")
                time.sleep(0.5)
        self.sock.settimeout(120.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.reader = self.sock.makefile("rb")

    def close(self) -> None:
        for c in (self.reader, self.sock):
            if c is not None:
                c.close()
        self.sock = self.reader = None

    def kill(self) -> None:
        self.close()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    # --- requests ------------------------------------------------------------------------------
    def _request(self, obj: dict) -> tuple[dict, bytes]:
        self.sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))
        line = self.reader.readline()
        if not line:
            raise ConnectionError("Dolphin closed the bridge")
        reply = json.loads(line)
        payload = b""
        n = reply.get("frame_bytes", 0)
        if n:
            payload = self.reader.read(n)
            if len(payload) != n:
                raise ConnectionError("frame cut short")
        if "error" in reply and reply.get("race") is None and "frame" not in reply:
            raise RuntimeError(reply["error"])
        return reply, payload

    def step(self, frames: int = 1, steer: float | None = 0.0, actions=(), shake: bool = False,
             want_frame: bool = False, pointer: tuple[float, float] | None = None
             ) -> tuple[dict, np.ndarray | None]:
        """Hold these inputs for `frames` frames. steer=None leaves the tilt to Dolphin's own input."""
        req = {"cmd": "step", "frames": frames, "buttons": buttons_for(actions), "shake": shake,
               "want_frame": want_frame, "accel": None if steer is None else self.tilt.accel(steer),
               "pointer": None if pointer is None else list(pointer)}
        reply, payload = self._request(req)
        image = None
        if payload:
            w, h = reply["width"], reply["height"]
            image = np.frombuffer(payload, dtype=np.uint8)[: w * h * 3].reshape(h, w, 3)
        return reply, image

    def press(self, actions, hold: int = 2, release: int = 30, steer: float | None = 0.0) -> dict:
        """Menu tap: hold for a few frames, then let go and let the menu react."""
        self.step(hold, steer, actions)
        reply, _ = self.step(release, steer, ())
        return reply

    def click(self, x: float, y: float, frames: int = 20) -> dict:
        """Point at screen position (x, y) in 0..1 image coordinates and press A."""
        p = (x * 2 - 1, 1 - y * 2)
        self.step(frames, None, (), pointer=p)
        self.step(2, None, ["A"], pointer=p)
        reply, _ = self.step(30, None, (), pointer=p)
        return reply

    def state(self) -> dict:
        return self._request({"cmd": "state"})[0]

    def read_u32(self, addrs: list[int]) -> list[int]:
        return self._request({"cmd": "read", "addrs": list(addrs)})[0]["values"]

    def save_state(self, path: pathlib.Path) -> None:
        self._request({"cmd": "save", "path": str(pathlib.Path(path).resolve())})

    def load_state(self, path: pathlib.Path) -> None:
        self._request({"cmd": "load", "path": str(pathlib.Path(path).resolve())})
