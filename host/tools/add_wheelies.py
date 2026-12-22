"""Add the wheelie decision to a driver without changing its steering. Saves only if it passes.

    .venv-ml\\Scripts\\python tools\\add_wheelies.py --base models\\driver.pt --out models\\driver_best_wheelies.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOST_DIR), str(HOST_DIR / "tools")]

from train_bc import RaceData, check_wheelies, fit_clear_head  # noqa: E402
from wiikart.ml.dataset import (WHEELIE_THRESHOLD, find_sessions, session_view, split_sessions,  # noqa: E402
                                wheelies_pass)
from wiikart.ml.model import load_model, save_model  # noqa: E402
from wiikart.ml.tracks import load_tracks  # noqa: E402


def same_driving(a, b) -> bool:
    """True when everything except the wheelie decision is identical."""
    left, right = a.state_dict(), b.state_dict()
    return all(torch.equal(left[k], right[k]) for k in left if not k.startswith("clear."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--data", type=pathlib.Path, default=HOST_DIR / "data")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    if args.out.exists():
        print(f"{args.out} already exists. Choose a new file name.", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    track_ids = {slug: t.id for slug, t in load_tracks().items()}
    base, base_info = load_model(args.base, device)
    view = base_info.get("view", "full")        # check wheelies on the races this driver was made for
    paths = [p for p in find_sessions(args.data) if p.parent.name in track_ids and session_view(p) == view]
    train_paths, val_paths = split_sessions(paths)
    if not val_paths:
        print("No held-out races to check wheelies on.", file=sys.stderr)
        return 1
    train, val = RaceData(train_paths, track_ids, 20.0), RaceData(val_paths, track_ids, 20.0)

    keep = None
    passed = True
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        model, info = load_model(args.base, device)
        fit_clear_head(model, train, track_ids, device)
        total, bad = check_wheelies(model, val, track_ids, device)
        ok = wheelies_pass(total, bad)
        passed = passed and ok
        print(f"Try {seed + 1}: {bad} of {total} simulated wheelies were followed by a turn within 2 s"
              f"  {'pass' if ok else 'FAIL'}", flush=True)
        if keep is None:
            keep = (model, info, total, bad)
    if not passed:
        print(f"Not saved: every try must pass. {args.base.name} keeps driving without wheelies.")
        return 2

    model, info, total, bad = keep
    if not same_driving(base, model):
        print("Not saved: the steering changed, which should never happen.", file=sys.stderr)
        return 1
    info = {k: v for k, v in info.items() if k != "has_clear"}
    info.update(clear_threshold=WHEELIE_THRESHOLD, wheelie_check={"wheelies": total, "followed_by_turn": bad},
                wheelies_added_to=args.base.name)
    save_model(model, args.out, info)
    print(f"Saved {args.out} with the same steering as {args.base.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
