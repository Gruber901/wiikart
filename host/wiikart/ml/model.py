"""Compact driving network: last 4 frames + track id -> controls.

Previous controls are deliberately not an input. A copied driver learns to repeat them instead of
reading the road, which looks accurate in training and fails when it drives on its own.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

from .policy import BUTTON_OUTPUTS, STEER_BINS

INPUT_W, INPUT_H = 160, 90
STACK = 4
TRACK_CAPACITY = 32         # room for every Grand Prix track without changing the network


def steer_to_bin(steer):
    """Nearest steering class for values in -1..1."""
    scaled = (np.asarray(steer, dtype=np.float32) + 1.0) * 0.5 * (STEER_BINS - 1)
    return np.clip(np.rint(scaled), 0, STEER_BINS - 1).astype(np.int64)


def _block(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class DriverNet(nn.Module):
    def __init__(self, tracks: int = TRACK_CAPACITY) -> None:
        super().__init__()
        self.vision = nn.Sequential(
            _block(3 * STACK, 32, 2), _block(32, 48, 2), _block(48, 64, 2), _block(64, 96, 2),
            nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(),
        )
        self.track = nn.Embedding(tracks, 16)
        self.body = nn.Sequential(
            nn.Linear(96 * 15 + 16, 256), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.SiLU(inplace=True),
        )
        self.steer = nn.Linear(128, STEER_BINS)
        self.buttons = nn.Linear(128, len(BUTTON_OUTPUTS))
        self.clear = nn.Sequential(         # "no real turn or drift in the next 2 seconds"
            nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def features(self, frames: torch.Tensor, track: torch.Tensor) -> torch.Tensor:
        x = self.vision(frames - 0.5)
        return self.body(torch.cat([x, self.track(track)], dim=1))

    def forward(self, frames: torch.Tensor,
                track: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """frames: B x 12 x 90 x 160 in 0..1. Returns steering, button and clear-road logits."""
        x = self.features(frames, track)
        return self.steer(x), self.buttons(x), self.clear(x)


def save_model(model: DriverNet, path: pathlib.Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": model.state_dict(), "info": info}, tmp)
    tmp.replace(path)


def load_model(path: pathlib.Path, device: str | torch.device) -> tuple[DriverNet, dict]:
    data = torch.load(path, map_location=device, weights_only=True)
    model = DriverNet().to(device)
    # A driver from before this clear-road head still drives. It just never gets the wheelie rule.
    state = {k: v for k, v in data["state"].items() if k not in ("clear.weight", "clear.bias")}
    try:
        result = model.load_state_dict(state, strict=False)
    except RuntimeError as e:
        raise ValueError(f"{path.name} is from an older network: retrain with tools/train_bc.py") from e
    if result.unexpected_keys or any(not k.startswith("clear.") for k in result.missing_keys):
        raise ValueError(f"{path.name} is from an older network: retrain with tools/train_bc.py")
    model.eval()
    info = {**data["info"], "has_clear": not result.missing_keys}
    if result.missing_keys:
        info.pop("clear_threshold", None)
    return model, info
