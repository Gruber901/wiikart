"""Let a trained camera driver race in Dolphin through the RL environment, and report how it went.

  python tools/sim_drive.py --model models/driver.pt --episodes 1 --video sim/runs/driver.mp4

Uses the same ControlFilter as the live AI (smoothing, thresholds, steady gas), items off.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from wiikart.ml.policy import BUTTON_OUTPUTS, ControlFilter, PolicyConfig  # noqa: E402
from wiikart.sim.client import DolphinSim  # noqa: E402
from wiikart.sim.env import EnvConfig, MkwEnv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/driver.pt")
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--state", default="sim/states/luigi_tt_countdown.sav",
                    help="a save state, or a folder of them (one is picked per episode)")
    ap.add_argument("--track-id", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=30 * 60 * 3)
    ap.add_argument("--delay", type=int, default=0, help="decisions of simulated camera lag")
    ap.add_argument("--drift-hold", type=int, default=0, help="hold drift at least this many decisions")
    ap.add_argument("--reverse-speed", type=float, default=20.0,
                    help="below this speed the brake reverses, as in training (0 = gas always held)")
    ap.add_argument("--trick-threshold", type=float, default=None, help="trick probability that shakes")
    ap.add_argument("--scramble-prob", type=float, default=0.0,
                    help="share of episodes that start with a scripted spin-out (as in training)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--shots", default="", help="folder: save each episode's first picture after reset")
    ap.add_argument("--video", default="", help="save the episode's frames as a video")
    ap.add_argument("--log", default="", help="save per-decision race state as JSON lines")
    ap.add_argument("--launch", action="store_true",
                    help="start the scripting Dolphin first (at normal game speed) and close it at the end")
    ap.add_argument("--realtime", action="store_true",
                    help="pace decisions at 30 per second so the race plays at normal speed for watching")
    args = ap.parse_args()

    import torch

    from wiikart.ml.model import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = load_model(pathlib.Path(args.model), device)
    track = torch.tensor([args.track_id], device=device)

    sim = DolphinSim(port=args.port)
    if args.launch:
        sim.launch(config=["Dolphin.Core.EmulationSpeed=1"],
                   log_path=pathlib.Path("sim") / f"bridge_{args.port}.log")
    sim.connect(timeout_s=120 if args.launch else 60)
    state = pathlib.Path(args.state)
    starts = sorted(str(p) for p in state.glob("*.sav")) if state.is_dir() else [args.state]
    env = MkwEnv(sim, EnvConfig(start_states=starts, track_id=args.track_id,
                                max_steps=args.max_steps, delay_steps=args.delay,
                                drift_min_hold=args.drift_hold, steady_gas=True,
                                reverse_speed=args.reverse_speed, scramble_prob=args.scramble_prob),
                 seed=args.seed)
    for ep in range(args.episodes):
        # Gas is held by the environment (steady_gas), so the filter must pass brake through.
        filt = ControlFilter(PolicyConfig(item_period_s=0.0, recovery_enabled=False, steady_gas=False,
                                          trick_threshold=args.trick_threshold,
                                          wheelie_threshold=info.get("clear_threshold")))
        obs, _ = env.reset()
        if args.shots:
            pathlib.Path(args.shots).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(pathlib.Path(args.shots) / f"ep{ep:02d}.png"),
                        cv2.cvtColor(obs[-3:].transpose(1, 2, 0), cv2.COLOR_RGB2BGR))
        writer = None
        if args.video:
            path = pathlib.Path(args.video)
            path = path.with_stem(f"{path.stem}_{ep}") if args.episodes > 1 else path
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
        log = open(args.log, "w", encoding="utf-8") if args.log else None
        t = 0.0
        wall_start = time.perf_counter()
        while True:
            if args.realtime:
                ahead = t - (time.perf_counter() - wall_start)
                if ahead > 0:
                    time.sleep(ahead)
            with torch.inference_mode():
                x = torch.from_numpy(obs[None]).to(device).float() / 255.0
                steer_logits, button_logits, clear = model(x, track)
                steer_p = torch.softmax(steer_logits, 1)[0].cpu().numpy()
                button_p = torch.sigmoid(button_logits)[0].cpu().numpy()
                clear_p = float(torch.sigmoid(clear)[0, 0]) if info.get("has_clear") else None
            steer, acts = filt.update(steer_p, button_p, t, clear_prob=clear_p)
            t += 1 / 30
            buttons = tuple(int(name in acts) for name in BUTTON_OUTPUTS)
            obs, reward, term, trunc, step_info = env.step((float(steer), buttons))
            if writer is not None:
                frame = cv2.resize(obs[-3:].transpose(1, 2, 0), (320, 180), interpolation=cv2.INTER_NEAREST)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if log is not None:
                r = step_info["race"]
                log.write(json.dumps({"t": round(t, 3), "steer": round(float(steer), 3), "acts": sorted(acts),
                                      "reward": round(reward, 4), **{k: r[k] for k in (
                                          "completion", "speed", "offroad", "wall", "drift_state",
                                          "mt_charge", "mt_boost", "lap", "respawn_timer")}}) + "\n")
            if term or trunc:
                e = step_info["episode"]
                print(f"episode {ep}: finished={e['finished']} completion={e['completion']:.3f} "
                      f"steps={e['steps']} ({e['steps'] / 30:.1f}s) return={e['return']:.1f} "
                      f"drifts={e['drifts']} wasted={e['wasted_drifts']} mini_turbos={e['mini_turbos']} wheelies={e['wheelies']} "
                      f"wheelie_time={e['wheelie_steps'] / 30:.1f}s (hard turns {e['wheelie_turn_steps'] / 30:.1f}s) offroad={e['offroad_steps']} wall={e['wall_steps']} "
                      f"respawns={e['respawns']} scrambled={e['scrambled']} "
                      f"gain={e['completion'] - e['start_completion']:.3f}")
                print("  reward parts:", {k: round(v, 1) for k, v in e["parts"].items()})
                break
        if writer is not None:
            writer.release()
        if log is not None:
            log.close()
    if args.launch:
        if args.realtime:
            time.sleep(3)       # let the watcher see the finish before the window closes
        sim.kill()
    else:
        sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
