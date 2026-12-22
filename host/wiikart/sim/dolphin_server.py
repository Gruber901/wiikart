"""Runs INSIDE the scripting Dolphin (Felk's fork): Dolphin.exe --exec <game> --script <this file>.

Lockstep bridge. While a client is connected, the emulator only advances when the client asks it to,
so the AI's decisions never fall behind the game. With no client the game runs freely.

Protocol (TCP on 127.0.0.1, port from WIIKART_SIM_PORT, default 47800): newline-terminated JSON
requests. Every reply is one JSON line; a reply with "frame_bytes": n is followed by n raw RGB bytes.

  {"cmd": "step", "frames": 4, "buttons": ["Two", "B"], "accel": [x, y, z], "shake": false,
   "want_frame": true}
  {"cmd": "state"}           race state and course info without advancing
  {"cmd": "save", "path": "...sav"}   {"cmd": "load", "path": "...sav"}
  {"cmd": "ping"}
"""
import json
import os
import socket
import sys
import time

import traceback

from dolphin import controller, event, gui, memory, savestate

PORT = int(os.environ.get("WIIKART_SIM_PORT", "47800"))
LOG_PATH = os.environ.get("WIIKART_SIM_LOG", "")
SIM_DIR = os.environ.get("WIIKART_SIM_DIR", "")     # Dolphin's embedded Python has no __file__
sys.path.insert(0, SIM_DIR)
import mkw_memory  # noqa: E402
G = 9.8
# g on x, first thrust WITH gravity (neutral x is -1 g), the same as the real-Wii shake in
# wiimote.py (first = gravity_sign). Measured 2026-12-03: this starts a wheelie (speed 76.9 -> 86.4);
# the old pattern started against gravity and did nothing on the ground.
SHAKE_PATTERN = (-3.0, 3.0, -3.0, 3.0)
SHAKE_AXIS = 0
SHAKE_HALF_FRAMES = 2
WII_BUTTONS = ("A", "B", "One", "Two", "Plus", "Minus", "Home", "Up", "Down", "Left", "Right")


def log(msg):
    if LOG_PATH:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


class Bridge:
    def __init__(self):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", PORT))
        self.server.listen(1)
        self.server.setblocking(False)
        self.client = None
        self.reader = None
        self.frames_left = 0
        self.buttons = {}
        self.accel = None
        self.pointer = None
        self.shake_frames = []
        self.want_frame = False
        self.frame = None       # (width, height, rgb bytes) of the latest drawn frame
        self.count = 0
        log(f"listening on {PORT}")

    # --- Dolphin callbacks -------------------------------------------------------------------
    def on_framedrawn(self, width, height, data):
        self.frame = (width, height, data)

    def on_frameadvance(self):
        self.count += 1
        if self.client is None and not self._accept():
            return
        try:
            if self.frames_left <= 0:
                self._serve_until_step()
            self._apply_inputs()
            self.frames_left -= 1
            if self.frames_left <= 0:
                self.frames_left = 0
                self._reply_step()
        except (OSError, ValueError) as e:
            log(f"client dropped: {e!r}")
            self._drop()

    # --- connection ----------------------------------------------------------------------------
    def _accept(self):
        try:
            conn, _ = self.server.accept()
        except (BlockingIOError, OSError):
            return False
        conn.setblocking(True)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.client = conn
        self.reader = conn.makefile("rb")
        self.frames_left = 0
        log("client connected")
        gui.add_osd_message("wiikart: client connected", 2000)
        return True

    def _drop(self):
        for c in (self.reader, self.client):
            try:
                if c is not None:
                    c.close()
            except OSError:
                pass
        self.client = self.reader = None
        self.frames_left = 0
        self.buttons = {}
        self.accel = None
        self.shake_frames = []

    def _send(self, obj, payload=b""):
        if payload:
            obj["frame_bytes"] = len(payload)
        self.client.sendall((json.dumps(obj) + "\n").encode("utf-8") + payload)

    # --- requests ------------------------------------------------------------------------------
    def _serve_until_step(self):
        """Answer instant requests until a step request arrives (the emulator waits meanwhile)."""
        while True:
            line = self.reader.readline()
            if not line:
                raise OSError("client closed")
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "step":
                self.frames_left = max(1, int(req.get("frames", 1)))
                names = req.get("buttons", [])
                self.buttons = {b: (b in names) for b in WII_BUTTONS}
                self.accel = req.get("accel")
                self.pointer = req.get("pointer")
                self.want_frame = bool(req.get("want_frame", False))
                if req.get("shake") and not self.shake_frames:
                    self.shake_frames = [g for g in SHAKE_PATTERN for _ in range(SHAKE_HALF_FRAMES)]
                return
            if cmd == "state":
                self._send(self._state())
            elif cmd == "save":
                savestate.save_to_file(req["path"])
                self._send({"ok": True})
            elif cmd == "load":
                savestate.load_from_file(req["path"])
                self._send({"ok": True})
            elif cmd == "read":
                self._send({"values": [memory.read_u32(a) for a in req["addrs"]]})
            elif cmd == "ping":
                self._send({"ok": True, "frame": self.count})
            else:
                self._send({"error": f"unknown cmd {cmd!r}"})

    def _apply_inputs(self):
        controller.set_wiimote_buttons(0, self.buttons)
        x, y = self.pointer if self.pointer is not None else (9.0, 9.0)    # off-screen when not pointing
        controller.set_wiimote_pointer(0, x, y)
        if self.accel is not None:
            x, y, z = self.accel
            if self.shake_frames:
                v = [x, y, z]
                v[SHAKE_AXIS] += self.shake_frames.pop(0) * G
                x, y, z = v
            controller.set_wiimote_acceleration(0, x, y, z)

    def _state(self):
        out = {"frame": self.count}
        try:
            out["race"] = mkw_memory.race_state(memory)
            out["course"] = mkw_memory.course_info(memory)
        except Exception as e:      # memory layout outside a race can be anything
            out["race"] = None
            out["error"] = repr(e)
        return out

    def _reply_step(self):
        out = self._state()
        payload = b""
        if self.want_frame and self.frame is not None:
            w, h, data = self.frame
            out["width"], out["height"] = w, h
            payload = bytes(data)
        self._send(out, payload)


try:
    bridge = Bridge()
    event.on_frameadvance(bridge.on_frameadvance)
    event.on_framedrawn(bridge.on_framedrawn)
    gui.add_osd_message(f"wiikart bridge on port {PORT}", 4000)
except Exception:
    log(traceback.format_exc())
    gui.add_osd_message("wiikart bridge failed, see the bridge log", 10000)
    raise
