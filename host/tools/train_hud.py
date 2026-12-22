"""Train the HUD recognizer from the groups confirmed in tools/label_hud.py.

    .venv-ml\\Scripts\\python tools\\train_hud.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from wiikart.ml.hud import CLASSES, CROP_SIZES  # noqa: E402
from wiikart.ml.hud_model import HudNet, load_hud, save_hud  # noqa: E402

ROOT = HOST_DIR / "hud_labels"
PASS_ACCURACY = 0.98
MIN_HELD_OUT = 10       # fewer held-out pictures than this proves nothing about a class


def session_of(name: str) -> str:
    return name.rsplit("__", 1)[0]


def load_field(field: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    hand_path, clean_path = ROOT / "hand_labels.json", ROOT / "labels_clean.json"
    hand = json.loads(hand_path.read_text(encoding="utf-8")).get(field) if hand_path.exists() else None
    if hand:                        # read directly from race timelines: the most trusted labels
        pairs = list(hand.items())
    elif clean_path.exists():       # made by tools/clean_hud_labels.py
        pairs = list(json.loads(clean_path.read_text(encoding="utf-8")).get(field, {}).items())
    else:
        groups = json.loads((ROOT / "groups.json").read_text(encoding="utf-8")).get(field, {})
        labels = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))
        chosen, excluded = labels["groups"].get(field, {}), set(labels["excluded"].get(field, []))
        pairs = [(name, cls) for g, cls in chosen.items() for name in groups.get(g, []) if name not in excluded]
    images, targets, names = [], [], []
    for name, cls in pairs:
        image = cv2.imread(str(ROOT / field / name))
        if image is None:
            continue
        small = cv2.resize(image, CROP_SIZES[field], interpolation=cv2.INTER_AREA)
        images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        targets.append(CLASSES[field].index(cls))
        names.append(name)
    if not images:
        return np.zeros((0, 1, 1, 3), np.uint8), np.zeros(0, np.int64), []
    return np.stack(images), np.array(targets, dtype=np.int64), names


def split(names: list[str], every: int = 5) -> np.ndarray:
    """True for pictures from held-out races. Whole races, spread across old and new TV recordings."""
    sessions = sorted({session_of(n) for n in names})
    held = set(sessions[::every])
    return np.array([session_of(n) in held for n in names], dtype=bool)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Small camera shifts, TV color and brightness changes, and softness."""
    n = x.size(0)
    theta = torch.eye(2, 3, device=x.device).repeat(n, 1, 1)
    theta[:, :2, :2] += (torch.rand(n, 2, 2, device=x.device) - 0.5) * 0.10
    theta[:, :2, 2] = (torch.rand(n, 2, device=x.device) - 0.5) * 0.14
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    gain = 1 + (torch.rand(n, 3, 1, 1, device=x.device) - 0.5) * 0.5
    bias = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.25
    x = x * gain + bias
    gray = x.mean(1, keepdim=True)
    saturation = 0.5 + torch.rand(n, 1, 1, 1, device=x.device)
    x = gray + (x - gray) * saturation
    soft = F.avg_pool2d(x, 3, stride=1, padding=1)
    blend = torch.rand(n, 1, 1, 1, device=x.device)
    return (x * (1 - blend) + soft * blend).clamp(0, 1)


def predict(model: HudNet, x: np.ndarray, field: str, device: str) -> np.ndarray:
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), 256):
            batch = torch.from_numpy(x[start:start + 256].transpose(0, 3, 1, 2).copy()).to(device).float() / 255
            out.append(model(batch, field).argmax(1).cpu().numpy())
    return np.concatenate(out)


def train_field(model: HudNet, field: str, x: np.ndarray, y: np.ndarray, epochs: int, device: str) -> None:
    params = model.fields[field].parameters()
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-3)
    counts = np.bincount(y, minlength=len(CLASSES[field])).astype(np.float64)
    weights = torch.as_tensor(1 / np.sqrt(np.maximum(counts[y], 1)), dtype=torch.double)
    images = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
    targets = torch.from_numpy(y)
    for _ in range(epochs):
        model.fields[field].train()
        order = torch.multinomial(weights, len(y), replacement=True)
        for batch in order.split(64):
            if len(batch) < 2:
                continue
            xb = augment(images[batch].to(device).float() / 255)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb, field), targets[batch].to(device)).backward()
            opt.step()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, default=HOST_DIR / "models" / "hud.pt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--fields", nargs="+", choices=list(CLASSES), default=list(CLASSES),
                    help="train only these readings")
    ap.add_argument("--init", type=pathlib.Path,
                    help="start from this recognizer and keep its other readings unchanged")
    args = ap.parse_args()
    if not (ROOT / "labels.json").exists() and not (ROOT / "hand_labels.json").exists():
        print("No labels yet: run tools/label_hud.py extract, then review.", file=sys.stderr)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info, kept = HudNet().to(device), {}, set()
    if args.init is not None:
        model, old_info = load_hud(args.init, device)
        kept = model.trained - set(args.fields)
        info = {k: v for k, v in old_info.items() if k in kept}
        print(f"Keeping {', '.join(sorted(kept)) or 'nothing'} from {args.init.name}")
    passed = True
    for field in args.fields:
        x, y, names = load_field(field)
        if not len(y):
            print(f"{field}: no labels", file=sys.stderr)
            return 1
        held = split(names)
        if held.all() or not held.any():
            print(f"{field}: needs labels from more than one race", file=sys.stderr)
            return 1
        train_field(model, field, x[~held], y[~held], args.epochs, device)
        guess = predict(model, x[held], field, device)
        accuracy = float((guess == y[held]).mean())
        passed &= accuracy >= PASS_ACCURACY
        print(f"\n{field}: {accuracy:.1%} on {int(held.sum())} held-out pictures ({int((~held).sum())} trained)")
        per_class = {}
        for c, cls in enumerate(CLASSES[field]):
            mask = y[held] == c
            count = int(mask.sum())
            trained = int((y[~held] == c).sum())
            if not count and not trained:
                continue
            score = float((guess[mask] == c).mean()) if count else None
            per_class[cls] = {"held_out": count, "trained": trained, "accuracy": score}
            note = "UNVERIFIED (too few examples)" if count < MIN_HELD_OUT else ""
            shown = "-" if score is None else f"{score:.1%}"
            print(f"  {cls:18s} {shown:>7s}  held out {count:4d}  trained {trained:4d}  {note}")
        info[field] = {"accuracy": accuracy, "classes": per_class}
    if args.init is not None and args.out.resolve() == args.init.resolve():
        backup = args.init.with_name(args.init.stem + "_before_" + "_".join(args.fields) + ".pt")
        backup.write_bytes(args.init.read_bytes())
        print(f"Previous recognizer kept as {backup.name}")
    save_hud(model, args.out, info, kept | set(args.fields))
    print(f"\nSaved {args.out}")
    print("PASSED the 98% check on the trained readings" if passed else "NOT READY: below the 98% check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
