"""App side of the ML worker. Never blocks the 200 Hz send loop on the camera or the model."""
from __future__ import annotations

import base64
import json
import pathlib
import subprocess
import threading


class WorkerClient:
    def __init__(self, python: pathlib.Path, host_dir: pathlib.Path, config: dict,
                 log_path: pathlib.Path) -> None:
        if not python.exists():
            raise ValueError(f"ML environment not found: {python}")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log_path.open("w", encoding="utf-8")
        self._lock = threading.Lock()
        self._command: dict | None = None
        self._status: dict = {}
        self._preview: tuple[bytes, bool] | None = None
        self._preview_id = 0
        self.process = subprocess.Popen(
            [str(python), "-m", "wiikart.ml.worker", json.dumps(config)], cwd=host_dir,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, encoding="utf-8",
            bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._thread = threading.Thread(target=self._read, name="ml-client", daemon=True)
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def _read(self) -> None:
        for line in self.process.stdout:
            try:
                message = json.loads(line)
                kind = message.get("type")
                with self._lock:
                    if kind == "command":
                        self._command = message
                    elif kind == "status":
                        self._status = message
                    elif kind == "preview":
                        self._preview = (base64.b64decode(message["jpeg"]), bool(message["raw"]))
                        self._preview_id += 1
            except (ValueError, KeyError):
                continue
        with self._lock:
            self._command = None

    def send(self, op: str, **fields) -> bool:
        if not self.alive:
            return False
        try:
            self.process.stdin.write(json.dumps({"op": op, **fields}) + "\n")
            self.process.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def command(self) -> dict | None:
        if not self.alive:
            return None
        with self._lock:
            return self._command

    def clear_command(self) -> None:
        with self._lock:
            self._command = None

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def preview(self) -> tuple[int, bytes, bool] | None:
        with self._lock:
            if self._preview is None:
                return None
            return self._preview_id, self._preview[0], self._preview[1]

    def close(self) -> None:
        self.send("quit")
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2.0)
        self._thread.join(timeout=1.0)
        self._log.close()
