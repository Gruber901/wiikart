"""Is the kart (nearly) stopped? Read from the camera picture alone.

Picture motion cannot tell: pinned against a fence while drifting, sparks and camera shake make the picture
change MORE than normal driving does. This small network learns "slow" from TV-distill sessions, where every
camera frame has the kart's real speed from Dolphin's RAM (tools/train_slow.py). The live stuck recovery uses
its average over the last second in place of picture motion ([ml] stuck_model in config.toml).

Input: the same 12 x 90 x 160 stack of 4 frames as the driver (RGB, map hidden). The network sees the newest
frame plus the three frame-to-frame differences, which carry the motion.
"""
from __future__ import annotations

import pathlib

import torch
import torch.nn as nn

SLOW_SPEED = 20.0       # |speed| below this counts as slow: the sim's reverse speed; off-road driving is ~30+


class SlowNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(12, 32, 5, 2, 2), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: N x 12 x H x W in 0..1 (4 RGB frames, oldest first). Returns logits, N."""
        f = x.view(len(x), 4, 3, *x.shape[2:])
        diffs = (f[:, 1:] - f[:, :-1]).flatten(1, 2)
        return self.body(torch.cat([f[:, -1], diffs], 1)).squeeze(1)


def save_slow(model: SlowNet, path: pathlib.Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": model.state_dict(), "info": info}, tmp)
    tmp.replace(path)


def load_slow(path: pathlib.Path, device: str | torch.device) -> tuple[SlowNet, dict]:
    data = torch.load(path, map_location=device, weights_only=True)
    model = SlowNet().to(device)
    model.load_state_dict(data["state"])
    model.eval()
    return model, data["info"]

