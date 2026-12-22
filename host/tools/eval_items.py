"""Check item decisions on held-out recorded races.

    .venv-ml\\Scripts\\python tools\\eval_items.py --tune
    .venv-ml\\Scripts\\python tools\\eval_items.py --replay

--tune picks the clear-road threshold: how often would an "open" boost window really be a turn approach?
--replay runs the HUD recognizer and the full rulebook, and needs models/hud.pt.
"""
from __future__ import annotations

import argparse
import collections
import pathlib
import sys

import cv2
import numpy as np
import torch

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.dataset import (STACK, find_sessions, frame_cache, load_session, session_view,  # noqa: E402
                                split_sessions)
from wiikart.ml.hud_model import HudReader  # noqa: E402
from wiikart.ml.items import BOOST_OPEN, STRAIGHT, ItemBrain, ItemRules  # noqa: E402
from wiikart.ml.model import load_model  # noqa: E402
from wiikart.ml.policy import BUTTON_OUTPUTS  # noqa: E402
from wiikart.ml.tracks import load_tracks  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
MAX_BAD = 0.05
DRIFT = BUTTON_OUTPUTS.index("drift")


@torch.inference_mode()
def clear_probs(model, session, track_id: int, device: str, batch: int = 128) -> np.ndarray:
    frames, out = frame_cache(session.path), []
    for start in range(0, len(session.indices), batch):
        idx = session.indices[start:start + batch]
        x = np.stack([np.concatenate(frames[i - STACK + 1:i + 1], axis=2).transpose(2, 0, 1) for i in idx])
        x = torch.from_numpy(x).to(device).float() / 255
        out.append(torch.sigmoid(model(x, torch.full((len(idx),), track_id, device=device))[2])[:, 0].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def tune(sessions, probs, rules: ItemRules) -> float | None:
    """Lowest threshold whose open straight-road frames are rarely followed by a turn within 2 s."""
    print(f"{'threshold':>9s} {'open frames':>12s} {'share of straight':>18s} {'before a turn':>14s}")
    choice = None
    for threshold in THRESHOLDS:
        opened = bad = straight = 0
        for s, p in zip(sessions, probs):
            low = (np.abs(s.steer) < rules.turn_steer) & (s.buttons[:, DRIFT] < 0.5) & s.clear_valid
            mask = low & (p >= threshold)
            straight += int(low.sum())
            opened += int(mask.sum())
            bad += int((mask & ~s.clear).sum())
        rate = bad / opened if opened else 1.0
        print(f"{threshold:9.2f} {opened:12d} {opened / max(straight, 1):18.1%} {rate:14.1%}")
        if choice is None and opened >= 100 and rate <= MAX_BAD:
            choice = threshold
    return choice


def replay(sessions, probs, rules: ItemRules, hud_path: pathlib.Path, device: str) -> int:
    reader = HudReader(hud_path, device)
    decisions: collections.Counter = collections.Counter()
    phases: collections.Counter = collections.Counter()
    before_turn = 0
    for s, p in zip(sessions, probs):
        brain = ItemBrain(rules)
        wanted = {int(frame): k for k, frame in enumerate(s.indices)}
        cap = cv2.VideoCapture(str(s.path / "video.avi"))
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            k = wanted.get(index)
            index += 1
            if k is None:
                continue
            brain.update(reader(image), float(s.steer[k]), bool(s.buttons[k, DRIFT] > 0.5), float(p[k]),
                         float(s.frame_t_ns[s.indices[k]]) / 1e9)
            for event in brain.pop_events():
                decisions[event["decision"]] += 1
                if "boost" in event["decision"]:
                    phases[event["phase"]] += 1
                    if event["phase"] not in BOOST_OPEN:
                        raise RuntimeError(f"Boost fired during {event['phase']} in {s.path.name}")
                    before_turn += event["phase"] == STRAIGHT and bool(s.clear_valid[k]) and not bool(s.clear[k])
        cap.release()
        print(f"replayed {s.path.name}", flush=True)
    print("\nDecisions:")
    for name, count in decisions.most_common():
        print(f"  {count:4d}  {name}")
    print(f"\nBoosts by phase: {dict(phases)}")
    print(f"Boosts on a straight with a turn within 2 s: {before_turn}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--replay", action="store_true")
    ap.add_argument("--data", type=pathlib.Path, default=HOST_DIR / "data")
    ap.add_argument("--model", type=pathlib.Path, default=HOST_DIR / "models" / "driver.pt")
    ap.add_argument("--hud", type=pathlib.Path, default=HOST_DIR / "models" / "hud.pt")
    ap.add_argument("--threshold", type=float, default=ItemRules.clear_threshold)
    args = ap.parse_args()
    if args.replay and not args.hud.exists():
        print(f"{args.hud.name} not found: label and train the recognizer first.", file=sys.stderr)
        return 1
    tracks = load_tracks()
    paths = [p for p in find_sessions(args.data) if p.parent.name in tracks and session_view(p) == "full"]
    _, held = split_sessions(paths)
    if not held:
        print("No held-out races", file=sys.stderr)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = load_model(args.model, device)
    if not info.get("has_clear"):
        print(f"{args.model.name} has no clear-road output", file=sys.stderr)
        return 1
    sessions = [load_session(p, info.get("offset_ms", 20.0)) for p in held]
    probs = [clear_probs(model, s, tracks[s.track].id, device) for s in sessions]
    print(f"{len(sessions)} held-out races, driver {args.model.name}\n")
    rules = ItemRules(clear_threshold=args.threshold)
    if args.replay:
        return replay(sessions, probs, rules, args.hud, device)
    choice = tune(sessions, probs, rules)
    if choice is None:
        print(f"\nNo threshold kept turn approaches at or below {MAX_BAD:.0%}.")
    else:
        print(f"\nRecommended clear_threshold = {choice}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
