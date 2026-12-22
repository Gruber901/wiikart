"""PPO pieces for fine-tuning the camera driver in Dolphin.

The actor is an unchanged DriverNet (so a checkpoint drives the real Wii through the normal worker).
Its two heads define the action distribution: a categorical over the 15 steering bins and one
Bernoulli per button (accelerate, brake, drift, trick). The critic is a separate DriverNet trunk with a
value head, so value learning never disturbs the driving features. A frozen copy of the starting
driver anchors the policy with a KL penalty, so early RL cannot forget how to drive.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..ml.model import DriverNet


class Critic(nn.Module):
    def __init__(self, init: DriverNet) -> None:
        super().__init__()
        self.net = copy.deepcopy(init)
        self.value = nn.Linear(128, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, x: torch.Tensor, track: torch.Tensor) -> torch.Tensor:
        return self.value(self.net.features(x, track))[:, 0]


def policy_logits(actor: DriverNet, x: torch.Tensor, track: torch.Tensor):
    steer, buttons, _ = actor(x, track)
    return steer, buttons


def sample(steer_logits, button_logits, generator: torch.Generator | None = None, mask=None):
    """Draw actions. Returns steer bins (B,), buttons (B, 4) as floats 0/1, and log-probs (B,)."""
    steer = torch.multinomial(F.softmax(steer_logits, 1), 1, generator=generator)[:, 0]
    p = torch.sigmoid(button_logits)
    buttons = (torch.rand(p.shape, device=p.device, generator=generator) < p).float()
    return steer, buttons, log_prob(steer_logits, button_logits, steer, buttons, mask)


def _masked(per_button: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Sum over buttons, leaving out buttons the environment ignores (mask 0)."""
    return (per_button if mask is None else per_button * mask).sum(1)


def log_prob(steer_logits, button_logits, steer, buttons, mask=None) -> torch.Tensor:
    lp_steer = F.log_softmax(steer_logits, 1).gather(1, steer[:, None])[:, 0]
    lp_buttons = -F.binary_cross_entropy_with_logits(button_logits, buttons, reduction="none")
    return lp_steer + _masked(lp_buttons, mask)


def entropy(steer_logits, button_logits, mask=None) -> torch.Tensor:
    logp = F.log_softmax(steer_logits, 1)
    h_steer = -(logp.exp() * logp).sum(1)
    p = torch.sigmoid(button_logits)
    h_buttons = F.binary_cross_entropy_with_logits(button_logits, p, reduction="none")
    return h_steer + _masked(h_buttons, mask)


def kl_to(steer_logits, button_logits, ref_steer_logits, ref_button_logits, mask=None) -> torch.Tensor:
    """KL(policy || reference), per sample."""
    logp, logq = F.log_softmax(steer_logits, 1), F.log_softmax(ref_steer_logits, 1)
    kl_steer = (logp.exp() * (logp - logq)).sum(1)
    lp1, lp0 = F.logsigmoid(button_logits), F.logsigmoid(-button_logits)
    lq1, lq0 = F.logsigmoid(ref_button_logits), F.logsigmoid(-ref_button_logits)
    kl_buttons = lp1.exp() * (lp1 - lq1) + lp0.exp() * (lp0 - lq0)
    return kl_steer + _masked(kl_buttons, mask)


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, last_values: np.ndarray,
        gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """rewards/values/dones: T x E. dones[t] = episode ended after step t with no bootstrap.
    Time-limit ends should be handled by the caller by adding gamma * V(final obs) to the reward."""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards, dtype=np.float32)
    last = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(T)):
        next_v = last_values if t == T - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values


@dataclass
class PPOConfig:
    clip: float = 0.2
    value_clip: float = 10.0
    entropy: float = 0.003
    kl_start: float = 0.3           # pull toward the starting driver...
    kl_end: float = 0.02            # ...relaxed to this...
    kl_decay_updates: int = 300     # ...over this many updates
    max_grad_norm: float = 0.5

    def kl_coef(self, update: int) -> float:
        f = min(1.0, update / max(1, self.kl_decay_updates))
        return self.kl_start + (self.kl_end - self.kl_start) * f


def ppo_losses(actor: DriverNet, critic: Critic, ref: DriverNet, x, track, steer, buttons, old_logp,
               adv, returns, old_values, cfg: PPOConfig, kl_coef: float,
               mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    steer_logits, button_logits = policy_logits(actor, x, track)
    logp = log_prob(steer_logits, button_logits, steer, buttons, mask)
    ratio = torch.exp(logp - old_logp)
    pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
    with torch.no_grad():
        ref_steer, ref_buttons = policy_logits(ref, x, track)
    kl_ref = kl_to(steer_logits, button_logits, ref_steer, ref_buttons, mask).mean()
    ent = entropy(steer_logits, button_logits, mask).mean()
    values = critic(x, track)
    v_clipped = old_values + (values - old_values).clamp(-cfg.value_clip, cfg.value_clip)
    v_loss = 0.5 * torch.max((values - returns) ** 2, (v_clipped - returns) ** 2).mean()
    return {
        "policy": pg + kl_coef * kl_ref - cfg.entropy * ent,
        "value": v_loss,
        "pg": pg.detach(), "kl_ref": kl_ref.detach(), "entropy": ent.detach(),
        "approx_kl": ((ratio - 1) - torch.log(ratio)).mean().detach(),
        "clip_frac": ((ratio - 1).abs() > cfg.clip).float().mean().detach(),
    }
