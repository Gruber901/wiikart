"""Train a student to make the RL teacher's choices from camera pictures (sessions from tools/tv_record.py).

  .venv-ml\\Scripts\\python.exe tools\\train_distill.py --out models\\rl\\distill\\student_1.pt

Each session's delay between Dolphin showing a frame and the phone filming it is measured from the
pictures, then every camera frame stack is paired with the teacher's choice for the frame it shows.
The last 10% of every session (by time) is held out to check the student against the teacher.
Training pictures get a little random brightness and contrast (--brightness), since the Wii's picture on
the TV is darker than Dolphin's and the room light changes; held-out pictures are left as recorded.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.dataset import frame_cache, read_frame_times, stack_frames  # noqa: E402
from wiikart.ml.policy import STEER_CENTERS  # noqa: E402
from wiikart.sim.distill import brake_targets, load_labels, measure_lag, pair_frames, thumb  # noqa: E402

MIN_MATCH = 0.3


class Pairs:
    """Camera frame stacks and the teacher's choices for them, over several sessions."""

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.items: list[tuple[int, int]] = []      # (session, camera frame index)
        self.steer: list[np.ndarray] = []
        self.buttons: list[np.ndarray] = []

    def add(self, s_id: int, frames: np.ndarray, cam_idx: np.ndarray, steer_p: np.ndarray, button_p: np.ndarray):
        self.items += [(s_id, int(i)) for i in cam_idx]
        self.steer.append(steer_p.astype(np.float32))
        self.buttons.append(button_p.astype(np.float32))

    def finish(self) -> None:
        self.steer_all = np.concatenate(self.steer) if self.steer else np.zeros((0, len(STEER_CENTERS)), np.float32)
        self.buttons_all = np.concatenate(self.buttons) if self.buttons else np.zeros((0, 4), np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def batch(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.stack([stack_frames(self.frames[self.items[i][0]], self.items[i][1]) for i in idx])
        return x, self.steer_all[idx], self.buttons_all[idx]


def load_sessions(paths: list[pathlib.Path], lag_override: float | None, val_share: float):
    train, val = Pairs(), Pairs()
    for s_id, path in enumerate(paths):
        labels = load_labels(path)
        cam_t = read_frame_times(path / "frames.csv")
        frames = frame_cache(path)
        n = min(len(cam_t), len(frames))
        cam_t, frames = cam_t[:n], frames[:n]
        gap_ms = float(np.median(np.diff(cam_t)) / 1e6) if n > 1 else 1e9
        if gap_ms > 50:
            # The model reads 4 frames a 30th of a second apart; slower footage cannot teach it.
            print(f"{path.name}: skipped, camera ran at {1000 / gap_ms:.1f} fps")
            for pairs in (train, val):
                pairs.frames.append(frames[:0])
            continue
        if lag_override is None:
            cam_thumbs = np.stack([thumb(f) for f in frames])
            m = measure_lag(cam_t, cam_thumbs, labels["t_ns"], labels["thumb"])
            lag = m.lag_ms
            print(f"{path.name}: lag {lag:.0f} ms, match {m.score:.2f} (next best {m.runner_up:.2f})")
            if m.score < MIN_MATCH:
                # Good sessions match at about 0.5. A weak match means the camera picture is not the TV
                # screen as Dolphin drew it (stale calibration, phone moved, something covering the TV).
                print(f"  skipped: match below {MIN_MATCH} (calibration off? run tv_record.py --calibrate)")
                for pairs in (train, val):
                    pairs.frames.append(frames[:0])
                continue
        else:
            lag = lag_override
        cam_idx, dec_idx = pair_frames(cam_t, labels["t_ns"], lag)
        cut = cam_t[0] + (1 - val_share) * (cam_t[-1] - cam_t[0])
        is_val = cam_t[cam_idx] >= cut
        for pairs in (train, val):
            pairs.frames.append(frames)
        button_p = labels["button_p"].astype(np.float32)
        button_p[:, 1] = brake_targets(button_p, labels.get("speed"))
        for pairs, mask in ((train, ~is_val), (val, is_val)):
            pairs.add(s_id, frames, cam_idx[mask], labels["steer_p"][dec_idx[mask]], button_p[dec_idx[mask]])
        drove = labels["student_drove"][dec_idx]
        slow = "" if "speed" not in labels else f", {(labels['speed'][dec_idx] < 20).mean():.0%} slow enough to reverse"
        print(f"  {len(cam_idx)} paired frames ({drove.mean():.0%} student-driven{slow}), {is_val.sum()} held out")
    train.finish()
    val.finish()
    return train, val


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="*", default=None, help="default: every folder in data/tv_distill")
    ap.add_argument("--init", default="models/rl/luigi_scramble_1/best_0900.pt",
                    help="starting student (the teacher itself is a good start)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--lag-ms", type=float, default=None, help="skip measuring: use this delay for every session")
    ap.add_argument("--track-id", type=int, default=0)
    ap.add_argument("--brightness", type=float, default=0.2,
                    help="random brightness/contrast change per training picture, up to this share (0 = off)")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    from wiikart.ml.model import load_model, save_model

    root = HOST_DIR / "data" / "tv_distill"
    paths = [pathlib.Path(p) for p in args.sessions] if args.sessions else sorted(
        p for p in root.iterdir() if (p / "labels.npz").exists() and (p / "video.avi").exists())
    if not paths:
        print("no sessions: record with tools/tv_record.py first", file=sys.stderr)
        return 1
    out = args.out if args.out.is_absolute() else HOST_DIR / args.out
    if out.exists():
        print(f"{out} already exists. Choose a new --out file.", file=sys.stderr)
        return 1
    train, val = load_sessions(paths, args.lag_ms, args.val_share)
    if len(train) < 1000:
        print(f"only {len(train)} training pairs: record longer", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = load_model(HOST_DIR / args.init, device)
    centers = torch.tensor(STEER_CENTERS, device=device, dtype=torch.float32)

    rng = np.random.default_rng(0)

    def run(x, model_, augment: bool = False):
        xt = torch.from_numpy(x).to(device).float() / 255.0
        if augment and args.brightness > 0:
            # One change per picture stack, the same for its 4 frames: gain around 1, a small offset.
            b = args.brightness
            gain = torch.from_numpy(rng.uniform(1 - b, 1 + b, (len(x), 1, 1, 1)).astype(np.float32)).to(device)
            offset = torch.from_numpy(rng.uniform(-b / 3, b / 3, (len(x), 1, 1, 1)).astype(np.float32)).to(device)
            xt = (xt * gain + offset).clamp(0.0, 1.0)
        track = torch.full((len(x),), args.track_id, device=device, dtype=torch.long)
        return model_(xt, track)

    def evaluate() -> dict[str, float]:
        model.eval()
        errs, turn_errs, drift_agree, brake_agree = [], [], [], []
        with torch.inference_mode():
            for i in range(0, len(val), 256):
                idx = np.arange(i, min(i + 256, len(val)))
                x, sp, bp = val.batch(idx)
                s, b, _ = run(x, model)
                mine = (torch.softmax(s, 1) * centers).sum(1).cpu().numpy()
                theirs = sp @ STEER_CENTERS
                e = np.abs(mine - theirs)
                errs.append(e)
                turn_errs.append(e[np.abs(theirs) >= 0.3])
                drift_agree.append(((torch.sigmoid(b)[:, 2].cpu().numpy() >= 0.5) == (bp[:, 2] >= 0.5)))
                ok = ~np.isnan(bp[:, 1])
                brake_agree.append(((torch.sigmoid(b)[:, 1].cpu().numpy() >= 0.5) == (bp[:, 1] >= 0.5))[ok])
        cat = lambda v: np.concatenate(v) if v else np.zeros(0)    # noqa: E731
        return {"steer_err": float(cat(errs).mean()), "turn_err": float(cat(turn_errs).mean()),
                "drift_agree": float(cat(drift_agree).mean()),
                "brake_agree": float(cat(brake_agree).mean()) if len(cat(brake_agree)) else float("nan")}

    before = evaluate()
    print(f"before: steer error vs teacher {before['steer_err']:.3f}, in turns {before['turn_err']:.3f}, "
          f"drift agreement {before['drift_agree']:.1%}, brake {before['brake_agree']:.1%}  ({len(train)} train / {len(val)} held-out pairs)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(train) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    best = before["turn_err"] + before["steer_err"]
    out_info = {**info, "distilled_from": pathlib.Path(args.init).name, "distill_sessions": [p.name for p in paths]}
    for epoch in range(1, args.epochs + 1):
        model.train()
        # BatchNorm statistics follow the camera pictures here, which is the point.
        order = rng.permutation(len(train))
        total = 0.0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            x, sp, bp = train.batch(order[i:i + args.batch])
            s, b, _ = run(x, model, augment=True)
            sp_t, bp_t = torch.from_numpy(sp).to(device), torch.from_numpy(bp).to(device)
            known = ~torch.isnan(bp_t)     # brake is NaN in sessions recorded without speed
            bce = F.binary_cross_entropy_with_logits(b, torch.nan_to_num(bp_t), reduction="none")
            loss = -(sp_t * F.log_softmax(s, 1)).sum(1).mean() + (bce * known).sum() / known.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        r = evaluate()
        score = r["turn_err"] + r["steer_err"]
        mark = ""
        if score < best:
            best, mark = score, "  saved"
            save_model(model, out, {**out_info, "epoch": epoch, **r})
        print(f"epoch {epoch}: loss {total / max(len(order) // args.batch, 1):.4f}  steer error {r['steer_err']:.3f}, "
              f"in turns {r['turn_err']:.3f}, drift agreement {r['drift_agree']:.1%}, brake {r['brake_agree']:.1%}{mark}", flush=True)
    if not out.exists():
        print("no epoch beat the starting model on held-out frames; nothing saved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
