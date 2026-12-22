"""Fine-tune a driver for a new TV from its recorded races, into a new model file.

Races from --since onward count as new-TV races. The last third of the --holdout race is never trained on.

    .venv-ml\\Scripts\\python tools\\tune_tv.py --init models\\driver_new_tv_1.pt --out models\\driver_new_tv_2.pt
        --since 20261122_231010 --holdout 20261122_231010
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))
sys.path.insert(0, str(HOST_DIR / "tools"))

import train_bc as tb  # noqa: E402
from wiikart.ml.dataset import (WHEELIE_THRESHOLD, apply_correction_share, balance_weights,  # noqa: E402
                                find_sessions, load_session, read_controls, session_view, split_sessions,
                                wheelies_pass)
from wiikart.ml.model import load_model, save_model, steer_to_bin  # noqa: E402
from wiikart.ml.policy import STEER_BINS  # noqa: E402
from wiikart.ml.tracks import load_tracks  # noqa: E402

NEW_TV_SHARE = 0.5      # share of training samples taken from new-TV races
HOLDOUT_GAP = 60        # frames left unused before the held-out part, so the two never overlap


def keep_samples(data: tb.RaceData, s_id: int, mask: np.ndarray) -> None:
    s = data.sessions[s_id]
    data.sessions[s_id] = dataclasses.replace(s, indices=s.indices[mask], steer=s.steer[mask], buttons=s.buttons[mask],
                                              weight=s.weight[mask], clear=s.clear[mask],
                                              clear_valid=s.clear_valid[mask])


def rebuild(data: tb.RaceData, track_ids: dict[str, int]) -> None:
    """Refresh the sample tables after keep_samples."""
    lengths = [len(s.indices) for s in data.sessions]
    data.session_of = np.repeat(np.arange(len(lengths)), lengths)
    data.local = np.concatenate([np.arange(n) for n in lengths])
    data.track = np.repeat([track_ids[s.track] for s in data.sessions], lengths).astype(np.int64)
    data.steer = np.concatenate([s.steer for s in data.sessions])
    data.bins = steer_to_bin(data.steer)
    data.sample_weight = np.concatenate([s.weight for s in data.sessions])


def tv_augment(x: torch.Tensor) -> torch.Tensor:
    """The normal augmentation, plus the color and sharpness differences between TVs."""
    x = tb.augment(x)
    n = x.size(0)
    gain = (0.75 + torch.rand(n, 3, device=x.device) * 0.6).repeat(1, 4)[:, :, None, None]
    shift = ((torch.rand(n, 3, device=x.device) - 0.5) * 0.24).repeat(1, 4)[:, :, None, None]
    x = (x * gain + shift).clamp(0, 1)
    soft = (torch.rand(n, device=x.device) < 0.5)[:, None, None, None]
    return torch.where(soft, F.avg_pool2d(x, 3, 1, 1), x)


def report(name: str, model, loader, device) -> None:
    r = tb.overall(tb.validate(model, loader, device))
    print(f"{name:22} error {r['error']:.3f} (straight {r['straight']:.3f})  "
          f"turns {r['turn_error']:.3f} (straight {r['straight_turn']:.3f})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=HOST_DIR / "data")
    ap.add_argument("--init", type=pathlib.Path, required=True, help="driver to start from")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="new model file (never overwritten)")
    ap.add_argument("--since", required=True, help="first new-TV session name")
    ap.add_argument("--holdout", required=True, help="new-TV session whose last third is kept for testing")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not args.init.exists():
        print(f"Model not found: {args.init}", file=sys.stderr)
        return 1
    if args.out.exists():
        print(f"{args.out} already exists. Choose a new --out file.", file=sys.stderr)
        return 1

    tracks = load_tracks()
    ids = {slug: t.id for slug, t in tracks.items()}
    sessions = [p for p in find_sessions(args.data) if p.parent.name in ids and session_view(p) == "full"]
    new = [p for p in sessions if p.name >= args.since]
    old = [p for p in sessions if p.name < args.since]
    matches = [p for p in new if p.name == args.holdout]
    if len(matches) != 1:
        print(f"Hold-out race {args.holdout} is not among the new-TV races", file=sys.stderr)
        return 1
    holdout = matches[0]
    for p in new:
        takeovers = int(read_controls(p / "controls.csv").takeover.sum())
        print(f"New-TV race {p.parent.name}/{p.name}: {len(load_session(p).indices)} human frames, "
              f"{takeovers} takeovers")
    new = [p for p in new if len(load_session(p).indices) > 0]

    old_train, old_val = split_sessions(old)
    train = tb.RaceData(old_train + new, ids, 20.0)
    held_id = len(old_train) + new.index(holdout)
    frames = train.sessions[held_id].indices
    cut = int(frames.max() * 2 / 3)
    keep_samples(train, held_id, frames < cut - HOLDOUT_GAP)
    rebuild(train, ids)
    held_new = tb.RaceData([holdout], ids, 20.0)
    keep_samples(held_new, 0, held_new.sessions[0].indices >= cut)
    rebuild(held_new, ids)
    held_old = tb.RaceData(old_val, ids, 20.0)
    print(f"Training on {len(old_train)} old-TV and {len(new)} new-TV races. "
          f"Holding out {len(held_new)} new-TV frames and {len(old_val)} old-TV races", flush=True)

    is_new = train.session_of >= len(old_train)
    weights = balance_weights(train.track, train.bins) * train.sample_weight
    weights = apply_correction_share(weights, is_new, NEW_TV_SHARE)     # keeps takeover weight inside each group
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(train))
    loader = DataLoader(train, batch_size=args.batch, sampler=sampler, num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0, drop_last=len(train) > args.batch)
    new_loader = DataLoader(held_new, batch_size=args.batch)
    old_loader = DataLoader(held_old, batch_size=args.batch)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.init, device)[0]
    print("BEFORE")
    report("  new TV, held-out", model, new_loader, device)
    report("  old TV, held-out", model, old_loader, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, track, bins, buttons, _, clear, clear_valid in loader:
            x = tv_augment(x.to(device, non_blocking=True).float() / 255)
            track, bins, buttons = track.to(device), bins.to(device), buttons.to(device)
            clear, clear_valid = clear.to(device).float(), clear_valid.to(device).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device, enabled=device == "cuda"):
                loss = tb.loss_fn(*model(x, track), bins, buttons, clear, clear_valid)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
            count += len(x)
        sched.step()
        print(f"epoch {epoch}/{args.epochs} loss {total / max(count, 1):.4f}", flush=True)

    tb.fit_clear_head(model, train, ids, device)
    old_total, old_bad = tb.check_wheelies(model, held_old, ids, device)
    new_total, new_bad = tb.check_wheelies(model, held_new, ids, device)
    wheelies, bad = old_total + new_total, old_bad + new_bad
    info = {"steer_bins": STEER_BINS, "offset_ms": 20.0, "inputs": "frames+track", "fine_tuned_from": args.init.name,
            "train_races": len(old_train) + len(new), "val_races": len(old_val), "epoch": args.epochs,
            "tv_since": args.since, "wheelie_check": {"wheelies": wheelies, "followed_by_turn": bad}}
    if wheelies_pass(wheelies, bad):
        info["clear_threshold"] = WHEELIE_THRESHOLD
    save_model(model, args.out, info)
    print("\nAFTER")
    report("  new TV, held-out", model, new_loader, device)
    report("  old TV, held-out", model, old_loader, device)
    print(f"Wheelies {'ON' if 'clear_threshold' in info else 'OFF'}: {bad} of {wheelies} followed by a turn")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
