"""Fix wrong labels left by group labeling. Your labels.json is never changed.

    .venv-ml\\Scripts\\python tools\\clean_hud_labels.py

Each race is judged by models trained only on other races. A label changes only on a confident
disagreement. Pictures that stay doubtful are left out of training. Result: hud_labels/labels_clean.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
import torch

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))
sys.path.insert(0, str(HOST_DIR / "tools"))

from train_hud import ROOT, session_of, train_field  # noqa: E402
from wiikart.ml.hud import CLASSES, CROP_SIZES  # noqa: E402
from wiikart.ml.hud_model import HudNet  # noqa: E402

UNLABELED = -1


def load_all(field: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    groups = json.loads((ROOT / "groups.json").read_text(encoding="utf-8"))[field]
    labels = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))
    chosen, excluded = labels["groups"].get(field, {}), set(labels["excluded"].get(field, []))
    images, targets, names = [], [], []
    for g, members in groups.items():
        cls = chosen.get(g)
        for name in members:
            image = cv2.imread(str(ROOT / field / name))
            if image is None:
                continue
            small = cv2.resize(image, CROP_SIZES[field], interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            targets.append(UNLABELED if cls is None or name in excluded else CLASSES[field].index(cls))
            names.append(name)
    return np.stack(images), np.array(targets, dtype=np.int64), names


@torch.inference_mode()
def probabilities(model: HudNet, x: np.ndarray, field: str, device: str) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(x), 256):
        batch = torch.from_numpy(x[start:start + 256].transpose(0, 3, 1, 2).copy()).to(device).float() / 255
        out.append(torch.softmax(model(batch, field), 1).cpu().numpy())
    return np.concatenate(out)


def out_of_fold(x: np.ndarray, y: np.ndarray, folds: np.ndarray, count: int, field: str, epochs: int,
                device: str) -> np.ndarray:
    probs = np.zeros((len(y), len(CLASSES[field])), dtype=np.float32)
    for fold in range(count):
        test = folds == fold
        train = ~test & (y != UNLABELED)
        model = HudNet().to(device)
        train_field(model, field, x[train], y[train], epochs, device)
        probs[test] = probabilities(model, x[test], field, device)
    return probs


def clean_field(field: str, rounds: int, count: int, epochs: int, confident: float, device: str) -> dict[str, str]:
    x, original, names = load_all(field)
    sessions = sorted({session_of(n) for n in names})
    fold_of = {s: i % count for i, s in enumerate(sessions)}
    folds = np.array([fold_of[session_of(n)] for n in names])
    y = original.copy()
    for r in range(1, rounds + 1):
        probs = out_of_fold(x, y, folds, count, field, epochs, device)
        guess, score = probs.argmax(1), probs.max(1)
        sure = score >= confident
        updated = np.where(sure, guess, np.where(guess == original, original, UNLABELED))
        changed = int((updated != y).sum())
        y = updated
        print(f"{field} round {r}: {changed} changed, {int((y != original).sum())} differ from your labels, "
              f"{int((y == UNLABELED).sum())} left out", flush=True)
    return {n: CLASSES[field][c] for n, c in zip(names, y) if c != UNLABELED}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--confident", type=float, default=0.9)
    args = ap.parse_args()
    if not (ROOT / "labels.json").exists():
        print("No labels yet: run tools/label_hud.py first.", file=sys.stderr)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cleaned = {field: clean_field(field, args.rounds, args.folds, args.epochs, args.confident, device)
               for field in CLASSES}
    tmp = ROOT / "labels_clean.tmp"
    tmp.write_text(json.dumps(cleaned), encoding="utf-8")
    tmp.replace(ROOT / "labels_clean.json")
    print(f"Saved {ROOT / 'labels_clean.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
