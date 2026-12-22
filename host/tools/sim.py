"""Drive the scripting Dolphin by hand: launch it, tap menu buttons, take screenshots, save states.

  python tools/sim.py launch
  python tools/sim.py do press:A wait:120 shot:shots/title.png state
  python tools/sim.py do hold:accelerate:300 steer:0.5:60:accelerate save:states/luigi_start.sav

Ops (run in order, the emulator waits between them):
  press:NAME[+NAME]       tap buttons (action names like confirm/menu_down, or Dolphin names like A, Two)
  hold:NAME[+NAME]:N      hold buttons for N frames
  wait:N                  N frames with nothing pressed
  steer:S:N[:NAME+NAME]   steer S (-1..1) for N frames, optionally holding buttons
  click:X:Y               point at X,Y (0..1 of the image) and press A
  shake                   one trick shake
  shot:PATH               save the next frame as a PNG
  state                   print race state
  save:PATH / load:PATH   save or load a savestate file
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from wiikart.sim.client import DEFAULT_PORT, DolphinSim  # noqa: E402

SIM_DIR = pathlib.Path(__file__).resolve().parents[1] / "sim"


def summary(reply: dict) -> str:
    race = reply.get("race")
    if not race:
        return f"frame {reply.get('frame')} (no race)"
    keys = ("race_state", "completion", "lap", "place", "speed", "surface_speed", "stick_x",
            "drift_state", "mt_charge", "mt_boost", "offroad", "wall")
    return f"frame {reply.get('frame')} " + " ".join(f"{k}={race[k]:.3f}" if isinstance(race[k], float)
                                                    else f"{k}={race[k]}" for k in keys)


def names(text: str) -> list[str]:
    return [n for n in text.split("+") if n]


def run_ops(sim: DolphinSim, ops: list[str]) -> None:
    for op in ops:
        parts = op.split(":")
        kind = parts[0]
        if kind == "press":
            reply = sim.press(names(parts[1]))
        elif kind == "hold":
            reply, _ = sim.step(int(parts[2]), 0.0, names(parts[1]))
        elif kind == "wait":
            reply, _ = sim.step(int(parts[1]), 0.0, ())
        elif kind == "steer":
            acts = names(parts[3]) if len(parts) > 3 else []
            reply, _ = sim.step(int(parts[2]), float(parts[1]), acts)
        elif kind == "click":
            reply = sim.click(float(parts[1]), float(parts[2]))
        elif kind == "shake":
            reply, _ = sim.step(12, 0.0, ["accelerate"], shake=True)
        elif kind == "shot":
            import cv2
            reply, image = sim.step(1, 0.0, (), want_frame=True)
            path = pathlib.Path(":".join(parts[1:]))
            path.parent.mkdir(parents=True, exist_ok=True)
            if image is None:
                print("no frame captured")
            else:
                cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                print(f"saved {path} ({image.shape[1]}x{image.shape[0]})")
        elif kind == "state":
            reply = sim.state()
            print(json.dumps(reply, indent=1))
            continue
        elif kind == "save":
            path = pathlib.Path(":".join(parts[1:]))
            path.parent.mkdir(parents=True, exist_ok=True)
            sim.save_state(path)
            print(f"saved state {path}")
            continue
        elif kind == "load":
            sim.load_state(pathlib.Path(":".join(parts[1:])))
            print("loaded state")
            continue
        else:
            raise SystemExit(f"unknown op {op!r}")
        print(f"{op}: {summary(reply)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    launch = sub.add_parser("launch", help="start the scripting Dolphin with the bridge")
    launch.add_argument("-C", "--config", action="append", default=[], help="Dolphin config override")
    do = sub.add_parser("do", help="run ops against a running Dolphin")
    do.add_argument("ops", nargs="+")
    args = ap.parse_args()

    sim = DolphinSim(port=args.port)
    if args.cmd == "launch":
        SIM_DIR.mkdir(exist_ok=True)
        sim.launch(config=args.config, log_path=SIM_DIR / f"bridge_{args.port}.log")
        print(f"Dolphin started (pid {sim.proc.pid}), bridge on port {args.port}")
        return 0
    sim.connect(timeout_s=30)
    try:
        run_ops(sim, args.ops)
    finally:
        sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
