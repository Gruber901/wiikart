"""Per-session CSV log of every STATE sent (docs/design.md 4.6, input for Phase 3)."""
from __future__ import annotations

import datetime as dt
import pathlib
import time


class SessionLog:
    def __init__(self, directory: pathlib.Path, metadata: dict[str, str]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = directory / f"session_{stamp}.csv"
        self._f = self.path.open("w", encoding="utf-8", newline="\n", buffering=64 * 1024)
        for key, value in metadata.items():
            self._f.write(f"# {key}: {value}\n")
        self._f.write("t_monotonic_ns,seq,buttons,ax,ay,az,steer,keys,auto_t,nudge\n")

    def write(self, seq: int, buttons: int, ax: int, ay: int, az: int, steer: float,
              actions: set[str], auto_t: float | None = None, nudge: float = 0.0) -> None:
        keys = "+".join(sorted(actions))
        auto = "" if auto_t is None else f"{auto_t:.3f}"
        self._f.write(f"{time.monotonic_ns()},{seq},{buttons},{ax},{ay},{az},{steer:.3f},{keys},"
                      f"{auto},{nudge:.3f}\n")

    def close(self) -> None:
        self._f.close()
