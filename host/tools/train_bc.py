"""Train the driving model on recorded races and report validation per track.

    .venv-ml\\Scripts\\python tools\\train_bc.py --epochs 20
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.dataset import (WHEELIE_THRESHOLD, apply_correction_share, boost_races,  # noqa: E402
                                balance_weights, exclude_races, find_sessions, frame_cache, load_session,
                                move_to_training,
                                parse_boosts, ready_to_drive, session_view, simulate_wheelies, split_sessions,
                                stack_frames, wheelies_pass)
from wiikart.ml.model import DriverNet, load_model, save_model, steer_to_bin  # noqa: E402
from wiikart.ml.policy import STEER_BINS, STEER_CENTERS  # noqa: E402
from wiikart.ml.tracks import load_tracks  # noqa: E402
from wiikart.ml.view import FULL, VIEWS  # noqa: E402

TURN_THRESHOLD = 0.3


class RaceData(Dataset):
    def __init__(self, paths: list[pathlib.Path], track_ids: dict[str, int], offset_ms: float) -> None:
        self.sessions = [load_session(p, offset_ms) for p in paths]
        self.paths = list(paths)
        self._frames = [frame_cache(p) for p in self.paths]
        lengths = [len(s.indices) for s in self.sessions]
        self.session_of = np.repeat(np.arange(len(paths)), lengths)
        self.local = np.concatenate([np.arange(n) for n in lengths]) if lengths else np.zeros(0, dtype=np.int64)
        self.track = np.repeat([track_ids[s.track] for s in self.sessions], lengths).astype(np.int64)
        self.steer = np.concatenate([s.steer for s in self.sessions]) if lengths else np.zeros(0)
        self.bins = steer_to_bin(self.steer)
        self.sample_weight = np.concatenate([s.weight for s in self.sessions]) if lengths else np.zeros(0)

    @property
    def frames(self) -> list[np.ndarray]:
        if self._frames is None:
            self._frames = [frame_cache(p) for p in self.paths]
        return self._frames

    def __getstate__(self) -> dict:
        """Loader processes reopen the frame files. Pickling a memmap would copy all the video."""
        return {**self.__dict__, "_frames": None}

    def __len__(self) -> int:
        return len(self.session_of)

    def __getitem__(self, i: int):
        s_id, local = int(self.session_of[i]), int(self.local[i])
        session = self.sessions[s_id]
        frame = int(session.indices[local])
        stack = stack_frames(self.frames[s_id], frame, session.view)
        return (torch.from_numpy(stack), int(self.track[i]), int(self.bins[i]),
                torch.from_numpy(session.buttons[local].copy()), float(self.steer[i]),
                float(session.clear[local]), float(session.clear_valid[local]))


def augment(x: torch.Tensor) -> torch.Tensor:
    """The same small shift, warp and lighting change across a sample's 4 frames."""
    n = x.size(0)
    theta = torch.eye(2, 3, device=x.device).repeat(n, 1, 1)
    theta[:, :2, :2] += (torch.rand(n, 2, 2, device=x.device) - 0.5) * 0.06
    theta[:, :2, 2] = (torch.rand(n, 2, device=x.device) - 0.5) * 0.08
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    gain = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.5
    bias = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.2
    return (x * gain + bias).clamp(0, 1)


def loss_fn(steer_logits, button_logits, clear_logits, bins, buttons, clear, clear_valid):
    clear_loss = F.binary_cross_entropy_with_logits(clear_logits[:, 0], clear, weight=clear_valid, reduction="sum")
    return (F.cross_entropy(steer_logits, bins) + F.binary_cross_entropy_with_logits(button_logits, buttons)
            + clear_loss / clear_valid.sum().clamp(min=1))


@torch.inference_mode()
def race_features(model, data: RaceData, s_id: int, track_id: int, device, batch: int = 128) -> torch.Tensor:
    """The model's internal view of every usable frame in one race."""
    model.eval()
    session, frames, out = data.sessions[s_id], data.frames[s_id], []
    for start in range(0, len(session.indices), batch):
        idx = session.indices[start:start + batch]
        x = np.stack([stack_frames(frames, i, session.view) for i in idx])
        x = torch.from_numpy(x).to(device).float() / 255
        out.append(model.features(x, torch.full((len(idx),), track_id, device=device)).cpu())
    return torch.cat(out)


def fit_clear_head(model, data: RaceData, track_ids: dict[str, int], device, epochs: int = 30) -> None:
    """Train only the clear-road output, so the chosen steering is not changed."""
    features, labels = [], []
    for s_id, session in enumerate(data.sessions):
        keep = torch.from_numpy(session.clear_valid.copy())
        features.append(race_features(model, data, s_id, track_ids[session.track], device)[keep])
        labels.append(torch.from_numpy(session.clear[session.clear_valid].astype(np.float32)))
    x, y = torch.cat(features).to(device), torch.cat(labels).to(device)
    opt = torch.optim.AdamW(model.clear.parameters(), lr=1e-3, weight_decay=1e-3)
    model.clear.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(x), device=device).split(256):
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model.clear(x[batch])[:, 0], y[batch]).backward()
            opt.step()
    model.eval()


@torch.inference_mode()
def check_wheelies(model, data: RaceData, track_ids: dict[str, int], device) -> tuple[int, int]:
    """Replay held-out races through the real wheelie rule."""
    total = bad = 0
    for s_id, session in enumerate(data.sessions):
        h = race_features(model, data, s_id, track_ids[session.track], device).to(device)
        steer = torch.softmax(model.steer(h), 1).cpu().numpy()
        buttons = torch.sigmoid(model.buttons(h)).cpu().numpy()
        clear = torch.sigmoid(model.clear(h))[:, 0].cpu().numpy()
        times = session.frame_t_ns[session.indices] / 1e9
        n, wrong = simulate_wheelies(steer, buttons, clear, times, session.clear, session.clear_valid)
        total += n
        bad += wrong
    return total, bad


@torch.inference_mode()
def validate(model, loader, device) -> dict[int, dict[str, float]]:
    model.eval()
    centers = torch.as_tensor(STEER_CENTERS, device=device, dtype=torch.float32)
    totals: dict[int, np.ndarray] = {}
    for x, track, bins, buttons, steer, _, _ in loader:
        x = x.to(device).float() / 255
        track, steer = track.to(device), steer.to(device).float()
        steer_logits = model(x, track)[0]
        err = (centers[steer_logits.argmax(1)] - steer).abs()
        base = steer.abs()              # "always drive straight"
        turning = base > TURN_THRESHOLD
        for t in track.unique().tolist():
            m = track == t
            totals.setdefault(t, np.zeros(6))
            totals[t] += [float(err[m].sum()), float(base[m].sum()), float(m.sum()),
                          float(err[m & turning].sum()), float(base[m & turning].sum()),
                          float((m & turning).sum())]
    return {t: summarize(row) for t, row in totals.items()}


def summarize(row: np.ndarray) -> dict[str, float]:
    err, base, n, turn_err, turn_base, turns = row.tolist()     # plain floats: saved in the model file
    return {"error": err / n, "straight": base / n, "samples": n, "turn_error": turn_err / max(turns, 1),
            "straight_turn": turn_base / max(turns, 1), "turns": turns}


def overall(report: dict[int, dict[str, float]]) -> dict[str, float]:
    row = np.zeros(6)
    for r in report.values():
        row += [r["error"] * r["samples"], r["straight"] * r["samples"], r["samples"],
                r["turn_error"] * r["turns"], r["straight_turn"] * r["turns"], r["turns"]]
    return summarize(row)


def verdict(r: dict[str, float]) -> str:
    ready = ready_to_drive(r["error"], r["straight"], r["turn_error"], r["straight_turn"])
    return "READY to try" if ready else "NOT READY: needs more races"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=HOST_DIR / "data")
    ap.add_argument("--out", type=pathlib.Path, help="default: models/driver.pt, or models/driver_4p.pt for --view p3")
    ap.add_argument("--view", choices=VIEWS, default=FULL, help="train on full-TV races or player 3 split-screen races")
    ap.add_argument("--init", type=pathlib.Path, help="fine-tune this driver instead of starting from scratch")
    ap.add_argument("--epochs", type=int, help="default: 20, or 4 when fine-tuning")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, help="default: 0.001, or 0.0001 when fine-tuning")
    ap.add_argument("--correction-share", type=float,
                    help="share of training spent on takeover recoveries (default: 0.25 when fine-tuning)")
    ap.add_argument("--include", action="append", default=[], metavar="RACE",
                    help="train on this race even if the split would hold it out (repeatable)")
    ap.add_argument("--exclude", action="append", default=[], metavar="RACE",
                    help="leave this race out of training and validation (repeatable)")
    ap.add_argument("--boost", action="append", default=[], metavar="RACE=FACTOR",
                    help="extra sampling weight for one race, for example 20261123_234053=2 (repeatable)")
    ap.add_argument("--offset-ms", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    args.out = args.out or HOST_DIR / "models" / ("driver.pt" if args.view == FULL else "driver_4p.pt")
    args.epochs = args.epochs or (4 if args.init else 20)
    args.lr = args.lr or (1e-4 if args.init else 1e-3)
    if args.correction_share is None and args.init is not None:
        args.correction_share = 0.25
    if args.correction_share is not None and not 0 < args.correction_share < 1:
        print("--correction-share must be between 0 and 1", file=sys.stderr)
        return 1
    if args.init is not None:
        if not args.init.exists():
            print(f"Model not found: {args.init}", file=sys.stderr)
            return 1
        if args.out.exists():
            print(f"{args.out} already exists. Fine-tuning needs a new --out file.", file=sys.stderr)
            return 1
    if args.view != FULL and args.out.exists():
        print(f"{args.out} already exists. Choose a new --out file.", file=sys.stderr)
        return 1

    tracks = load_tracks()
    track_ids = {slug: t.id for slug, t in tracks.items()}
    paths = [p for p in find_sessions(args.data) if p.parent.name in track_ids and session_view(p) == args.view]
    if not paths:
        print(f"No recorded {args.view}-view races in {args.data}", file=sys.stderr)
        return 1
    try:
        paths = exclude_races(paths, args.exclude)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    if args.exclude:
        print(f"Left out {len(args.exclude)} race(s): {', '.join(args.exclude)}")
    train_paths, val_paths = split_sessions(paths)
    try:
        boosts = parse_boosts(args.boost)
        train_paths, val_paths = move_to_training(train_paths, val_paths, [*args.include, *boosts])
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"{len(train_paths)} training races, {len(val_paths)} validation races")
    train = RaceData(train_paths, track_ids, args.offset_ms)
    if len(train) == 0:
        print("No usable human-driven frames", file=sys.stderr)
        return 1
    weights = balance_weights(train.track, train.bins) * train.sample_weight
    race_names = [p.name for p in train.paths]
    if boosts:
        weights = boost_races(weights, train.session_of, race_names, boosts)
    if args.correction_share is not None:
        is_correction = train.sample_weight > 1
        weights = apply_correction_share(weights, is_correction, args.correction_share)
        print(f"Correction frames: {int(is_correction.sum())} of {len(train)}, "
              f"{100 * weights[is_correction].sum() / weights.sum():.1f}% of training samples")
    for name, factor in boosts.items():
        in_race = train.session_of == race_names.index(name)
        print(f"Boosted {name} x{factor:g}: {int(in_race.sum())} frames, "
              f"{100 * weights[in_race].sum() / weights.sum():.1f}% of training samples")
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(train))
    loader = DataLoader(train, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0, drop_last=len(train) > args.batch)
    val_loader = None
    if val_paths:
        val = RaceData(val_paths, track_ids, args.offset_ms)
        if len(val):
            val_loader = DataLoader(val, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                                    persistent_workers=args.workers > 0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.init, device)[0] if args.init is not None else DriverNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    best = float("inf")
    info = {"steer_bins": STEER_BINS, "offset_ms": args.offset_ms, "inputs": "frames+track", "view": args.view,
            "train_races": len(train_paths), "val_races": len(val_paths)}
    if args.init is not None:
        info["fine_tuned_from"] = args.init.name
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, track, bins, buttons, _, clear, clear_valid in loader:
            x = augment(x.to(device, non_blocking=True).float() / 255)
            track, bins, buttons = track.to(device), bins.to(device), buttons.to(device)
            clear, clear_valid = clear.to(device).float(), clear_valid.to(device).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(*model(x, track), bins, buttons, clear, clear_valid)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
            count += len(x)
        sched.step()
        line = f"epoch {epoch:3d}  loss {total / max(count, 1):.4f}"
        score = total / max(count, 1)
        if val_loader is not None:
            r = overall(validate(model, val_loader, device))
            score = r["error"] + r["turn_error"]        # turns are what keep the kart on the road
            line += (f"  val error {r['error']:.3f} (straight {r['straight']:.3f})"
                     f"  turns {r['turn_error']:.3f} (straight {r['straight_turn']:.3f})")
        print(line, flush=True)
        # Offline scores did not predict Wii results, so a fine-tune keeps its finished weights.
        if (epoch == args.epochs) if args.init is not None else score < best:
            best = score
            save_model(model, args.out, {**info, "epoch": epoch, "score": best})
    if val_loader is not None:
        saved = torch.load(args.out, map_location=device, weights_only=True)
        model.load_state_dict(saved["state"])
        fit_clear_head(model, train, track_ids, device)
        total, bad = check_wheelies(model, val, track_ids, device)
        info_out = {**saved["info"], "wheelie_check": {"wheelies": total, "followed_by_turn": bad}}
        if wheelies_pass(total, bad):
            info_out["clear_threshold"] = WHEELIE_THRESHOLD
            print(f"\nWheelies: ON at confidence {WHEELIE_THRESHOLD:.2f}. In {len(val_paths)} held-out races, "
                  f"{bad} of {total} simulated wheelies were followed by a turn within 2 s")
        else:
            print(f"\nWheelies: OFF for this model. In {len(val_paths)} held-out races, "
                  f"{bad} of {total} simulated wheelies were followed by a turn within 2 s")
        save_model(model, args.out, info_out)
        names = {t.id: t.name for t in tracks.values()}
        print("\nBest model, validation by track:")
        for t, r in sorted(validate(model, val_loader, device).items()):
            print(f"  {names[t]:18s} error {r['error']:.3f} (straight {r['straight']:.3f})  "
                  f"turns {r['turn_error']:.3f} (straight {r['straight_turn']:.3f})  {verdict(r)}")
    else:
        print("\nNo validation race yet: record at least 2 races on a track.")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
