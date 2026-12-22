"""Measure simulator throughput: decisions per second with a frame per decision.

  python tools/sim_bench.py --port 47800 --state sim/states/luigi_tt_countdown.sav
"""
from __future__ import annotations

import argparse
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from wiikart.sim.client import DolphinSim  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--state", default="sim/states/luigi_tt_countdown.sav")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--repeat", type=int, default=4, help="frames per decision")
    ap.add_argument("--no-frames", action="store_true")
    args = ap.parse_args()

    sim = DolphinSim(port=args.port)
    sim.connect()
    sim.load_state(args.state)
    while sim.step(1, 0.0, [])[0]["race"]["race_state"] != "race":
        pass
    rng = random.Random(0)
    steer = 0.0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        steer = max(-1.0, min(1.0, steer + rng.uniform(-0.2, 0.2)))
        sim.step(args.repeat, steer, ["accelerate"], want_frame=not args.no_frames)
    dt = time.perf_counter() - t0
    frames = args.steps * args.repeat
    print(f"port {args.port}: {args.steps / dt:.1f} decisions/s, {frames / dt:.0f} game fps "
          f"({frames / dt / 60:.2f}x real time)")
    sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
