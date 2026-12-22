"""Train the "kart is slow" detector for the live stuck recovery (wiikart/ml/slow.py).

  .venv-ml\\Scripts\\python.exe tools\\train_slow.py

Uses every TV-distill session recorded with the kart's speed (tv_record.py from 2026-12-07 on): each camera
frame stack is labelled slow when |speed| < 20 at the Dolphin frame it shows. The last 10% of each session
(by time) is held out. Brightness and contrast are jittered, since the room light changes between sessions.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.dataset import frame_cache, read_frame_times, stack_frames  # noqa: E402
from wiikart.sim.distill import load_labels, measure_lag, pair_frames, thumb  # noqa: E402

MIN_MATCH = 0.3


def load(paths: list[pathlib.Path], val_share: float):
    frames, items, slow, is_val = [], [], [], []
    for path in paths:
        labels = load_labels(path)
        if "speed" not in labels:
            continue
        cam_t = read_frame_times(path / "frames.csv")
        f = frame_cache(path)
        n = min(len(cam_t), len(f))
        cam_t, f = cam_t[:n], f[:n]
        if n < 100 or np.median(np.diff(cam_t)) / 1e6 > 50:
            print(f"{path.name}: skipped (too short or under 20 fps)")
            continue
        m = measure_lag(cam_t, np.stack([thumb(x) for x in f]), labels["t_ns"], labels["thumb"])
        if m.score < MIN_MATCH:
            print(f"{path.name}: skipped, picture match {m.score:.2f}")
            continue
        cam_idx, dec_idx = pair_frames(cam_t, labels["t_ns"], m.lag_ms)
        keep = (cam_idx >= 3) & ~np.isnan(labels["speed"][dec_idx])
        cam_idx, dec_idx = cam_idx[keep], dec_idx[keep]
        s_id = len(frames)
        frames.append(f)
        items += [(s_id, int(i)) for i in cam_idx]
        slow.append(np.abs(labels["speed"][dec_idx]) < 20.0)
        cut = cam_t[0] + (1 - val_share) * (cam_t[-1] - cam_t[0])
        is_val.append(cam_t[cam_idx] >= cut)
        print(f"{path.name}: lag {m.lag_ms:.0f} ms, {len(cam_idx)} frames, {slow[-1].mean():.0%} slow")
    if not frames:
        return None
    return frames, items, np.concatenate(slow).astype(np.float32), np.concatenate(is_val)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="*", default=None, help="default: every folder in data/tv_distill")
    ap.add_argument("--out", type=pathlib.Path, default=HOST_DIR / "models" / "slow.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--val-share", type=float, default=0.1)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    from wiikart.ml.slow import SLOW_SPEED, SlowNet, save_slow

    root = HOST_DIR / "data" / "tv_distill"
    paths = [pathlib.Path(p) for p in args.sessions] if args.sessions else sorted(
        p for p in root.iterdir() if (p / "labels.npz").exists() and (p / "video.avi").exists())
    data = load(paths, args.val_share)
    if data is None:
        print("no sessions with speed: record with tools/tv_record.py first", file=sys.stderr)
        return 1
    frames, items, y, is_val = data
    train, val = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"{len(train)} train / {len(val)} held-out frames, {y[train].mean():.0%} slow")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)

    def batch(idx: np.ndarray, augment: bool) -> torch.Tensor:
        x = np.stack([stack_frames(frames[items[i][0]], items[i][1]) for i in idx]).astype(np.float32) / 255.0
        if augment:
            gain = rng.uniform(0.6, 1.25, (len(idx), 1, 1, 1)).astype(np.float32)
            offset = rng.uniform(-0.08, 0.08, (len(idx), 1, 1, 1)).astype(np.float32)
            x = np.clip(x * gain + offset, 0.0, 1.0)
        return torch.from_numpy(x).to(device)

    model = SlowNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=max(steps, 1))
    pos_weight = torch.tensor((1 - y[train].mean()) / max(y[train].mean(), 1e-3), device=device)
    yt = torch.from_numpy(y).to(device)

    def evaluate() -> dict[str, float]:
        model.eval()
        p = []
        with torch.inference_mode():
            for i in range(0, len(val), 256):
                p.append(torch.sigmoid(model(batch(val[i:i + 256], False))).cpu().numpy())
        p, t = np.concatenate(p), y[val] > 0.5
        caught, false = float((p[t] >= 0.5).mean()), float((p[~t] >= 0.5).mean())
        return {"caught": caught, "false_slow": false, "balanced_acc": (caught + 1 - false) / 2}

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train)
        total = 0.0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            b = order[i:i + args.batch]
            loss = F.binary_cross_entropy_with_logits(model(batch(b, True)), yt[b], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        r = evaluate()
        mark = ""
        if r["balanced_acc"] > best:
            best, mark = r["balanced_acc"], "  saved"
            save_slow(model, args.out, {"epoch": epoch, "slow_speed": SLOW_SPEED,
                                        "sessions": [p.name for p in paths], **r})
        print(f"epoch {epoch}: loss {total / max(len(order) // args.batch, 1):.4f}  slow caught {r['caught']:.1%}, "
              f"false slow {r['false_slow']:.1%}{mark}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
