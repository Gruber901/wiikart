import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wiikart.ml.model import DriverNet  # noqa: E402
from wiikart.ml.policy import STEER_BINS  # noqa: E402
from wiikart.sim.ppo import (Critic, PPOConfig, entropy, gae, kl_to, log_prob, policy_logits,  # noqa: E402
                             ppo_losses, sample)


def test_gae_matches_hand_computation():
    r = np.array([[1.0], [1.0]], dtype=np.float32)
    v = np.array([[0.5], [0.5]], dtype=np.float32)
    d = np.array([[0.0], [1.0]], dtype=np.float32)
    adv, ret = gae(r, v, d, np.array([9.0], np.float32), gamma=0.9, lam=1.0)
    # step 1 ends the episode, so the last value (9) is never used
    assert np.isclose(adv[1, 0], 1.0 - 0.5)
    assert np.isclose(adv[0, 0], 1.0 + 0.9 * 0.5 - 0.5 + 0.9 * 0.5)
    assert np.allclose(ret, adv + v)


def test_log_prob_of_sampled_actions_and_kl():
    torch.manual_seed(0)
    s, b = torch.randn(5, STEER_BINS), torch.randn(5, 4)
    steer, buttons, lp = sample(s, b)
    assert steer.shape == (5,) and buttons.shape == (5, 4)
    assert torch.allclose(lp, log_prob(s, b, steer, buttons))
    assert torch.all(entropy(s, b) > 0)
    assert torch.allclose(kl_to(s, b, s, b), torch.zeros(5), atol=1e-6)
    assert torch.all(kl_to(s, b, s + torch.randn_like(s), b) > 0)


def test_losses_backprop_into_actor_and_critic_only():
    torch.manual_seed(0)
    actor = DriverNet().eval()
    ref = DriverNet().eval()
    ref.load_state_dict(actor.state_dict())
    critic = Critic(actor).eval()
    x = torch.rand(4, 12, 90, 160)
    track = torch.zeros(4, dtype=torch.long)
    with torch.no_grad():
        s, b = policy_logits(actor, x, track)
        steer, buttons, lp = sample(s, b)
    out = ppo_losses(actor, critic, ref, x, track, steer, buttons, lp, torch.randn(4), torch.randn(4),
                     torch.zeros(4), PPOConfig(), kl_coef=0.1)
    assert abs(float(out["kl_ref"])) < 1e-5            # same weights as the reference
    assert abs(float(out["approx_kl"])) < 1e-5         # nothing changed since acting
    (out["policy"] + out["value"]).backward()
    assert actor.steer.weight.grad is not None and critic.value.weight.grad is not None
    assert all(p.grad is None for p in ref.parameters())


def test_masked_buttons_do_not_count():
    from wiikart.sim.ppo import log_prob
    s, b = torch.randn(3, STEER_BINS), torch.randn(3, 4)
    steer = torch.zeros(3, dtype=torch.long)
    mask = torch.tensor([0.0, 0.0, 1.0, 1.0])
    pressed = torch.tensor([[1.0, 0, 1, 0]] * 3)
    other_gas = torch.tensor([[0.0, 1, 1, 0]] * 3)     # gas and brake differ, drift and trick the same
    assert torch.allclose(log_prob(s, b, steer, pressed, mask), log_prob(s, b, steer, other_gas, mask))
    assert not torch.allclose(log_prob(s, b, steer, pressed), log_prob(s, b, steer, other_gas))


def test_episode_look_is_fixed_until_redrawn():
    from wiikart.sim.augment import EpisodeLooks
    looks = EpisodeLooks(2, "cpu", generator=torch.Generator().manual_seed(0))
    x = torch.rand(2, 12, 90, 160)
    a, b = looks(x), looks(x)
    assert torch.equal(a, b)                        # same look on every decision
    looks.redraw(0)
    c = looks(x)
    assert not torch.equal(a[0], c[0]) and torch.equal(a[1], c[1])
    off = EpisodeLooks(1, "cpu", enabled=False)
    assert torch.equal(off(x[:1]), x[:1])


def test_per_row_mask():
    s, b = torch.randn(2, STEER_BINS), torch.randn(2, 4)
    steer = torch.zeros(2, dtype=torch.long)
    mask = torch.tensor([[0.0, 0, 1, 1], [0.0, 0, 0, 1]])      # row 1: drift locked
    a = log_prob(s, b, steer, torch.tensor([[0.0, 0, 1, 0]] * 2), mask)
    c = log_prob(s, b, steer, torch.tensor([[0.0, 0, 0, 0]] * 2), mask)
    assert not torch.isclose(a[0], c[0]) and torch.isclose(a[1], c[1])
