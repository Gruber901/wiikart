"""Camera look-alike changes for Dolphin frames, fixed for a whole episode.

A real phone on a tripod gives the same small offset, tilt, color cast and softness on every frame of a
race. Re-drawing those changes on every decision (as training_bc's per-sample augmentation does) makes
the picture jump between decisions and wrecks the steering, so here each environment draws one look
at reset and keeps it. Magnitudes match tools/train_bc.augment plus tools/tune_tv.tv_augment.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class EpisodeLooks:
    def __init__(self, n_envs: int, device, enabled: bool = True, generator: torch.Generator | None = None,
                 strength: float = 1.0):
        """strength scales every change: 1 = the BC training ranges, 0.5 = half as far from the clean picture."""
        self.n, self.device, self.enabled, self.gen = n_envs, device, enabled, generator
        self.k = strength
        self.theta = torch.eye(2, 3, device=device).repeat(n_envs, 1, 1)
        self.gain = torch.ones(n_envs, 1, 1, 1, device=device)
        self.bias = torch.zeros(n_envs, 1, 1, 1, device=device)
        self.color_gain = torch.ones(n_envs, 12, 1, 1, device=device)
        self.color_shift = torch.zeros(n_envs, 12, 1, 1, device=device)
        self.soft = torch.zeros(n_envs, 1, 1, 1, dtype=torch.bool, device=device)
        for i in range(n_envs):
            self.redraw(i)

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen).to(self.device)

    def redraw(self, i: int) -> None:
        """New look for environment i (call at its reset)."""
        if not self.enabled:
            return
        theta = torch.eye(2, 3)
        k = self.k
        theta[:, :2] += (self._rand(2, 2).cpu() - 0.5) * 0.06 * k
        theta[:, 2] = (self._rand(2).cpu() - 0.5) * 0.08 * k
        self.theta[i] = theta.to(self.device)
        self.gain[i] = 1 + (self._rand(1) - 0.5) * 0.5 * k
        self.bias[i] = (self._rand(1) - 0.5) * 0.2 * k
        self.color_gain[i] = (1 + (self._rand(3) * 0.6 - 0.25) * k).repeat(4)[:, None, None]
        self.color_shift[i] = ((self._rand(3) - 0.5) * 0.24 * k).repeat(4)[:, None, None]
        self.soft[i] = bool(self._rand(1) < 0.5 * k)

    def __call__(self, x: torch.Tensor, envs: torch.Tensor | None = None) -> torch.Tensor:
        """x: B x 12 x H x W in 0..1; envs: which environment's look each row gets (default 0..B-1)."""
        if not self.enabled:
            return x
        idx = torch.arange(x.size(0), device=x.device) if envs is None else envs
        grid = F.affine_grid(self.theta[idx], x.size(), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        x = (x * self.gain[idx] + self.bias[idx]).clamp(0, 1)
        x = (x * self.color_gain[idx] + self.color_shift[idx]).clamp(0, 1)
        return torch.where(self.soft[idx], F.avg_pool2d(x, 3, 1, 1), x)
