"""Fine-tune a camera driver with PPO in Dolphin.

    .venv-ml\\Scripts\\python tools\\train_ppo.py --init models\\driver_mushroom_5.pt --run luigi_tt_1

Launches --envs copies of the scripting Dolphin (ports 47810+), each starting races from the Luigi Circuit
save state and, later, from snapshots taken during play (hard spots, just after going off-road).
Writes to models/rl/<run>/:
    actor_latest.pt / actor_XXXX.pt   plain DriverNet files: drive them with tools/sim_drive.py or on the Wii
    checkpoint.pt                     everything needed for --resume
    log.csv                           one row per update
Stop with Ctrl+C at any time; the latest actor is saved every --save-every updates.
"""
from __future__ import annotations

import argparse
import copy
import csv
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HOST_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))
sys.path.insert(0, str(HOST_DIR / "tools"))

from wiikart.sim.augment import EpisodeLooks  # noqa: E402
from wiikart.ml.model import load_model, save_model  # noqa: E402
from wiikart.sim.client import DEFAULT_USERS_DIR, DolphinSim  # noqa: E402
from wiikart.sim.env import EnvConfig, MkwEnv, RewardConfig  # noqa: E402
from wiikart.sim.ppo import PPOConfig, Critic, gae, policy_logits, ppo_losses, sample  # noqa: E402

BASE_PORT = 47810


def launch_sims(n: int, launch: bool, log_dir: pathlib.Path) -> list[DolphinSim]:
    sims = [DolphinSim(port=BASE_PORT + i) for i in range(n)]
    if launch:
        for i, s in enumerate(sims):
            s.launch(user_dir=DEFAULT_USERS_DIR / f"sim{i + 1}",
                     log_path=log_dir / f"bridge_{s.port}.log")
            time.sleep(2)       # staggered starts load faster
    for s in sims:
        s.connect(timeout_s=120)
    return sims


def to_input(obs: np.ndarray, device, looks: EpisodeLooks, envs: torch.Tensor | None = None) -> torch.Tensor:
    """Each environment's fixed camera look, rounded to 8 bits so training sees exactly what acting saw."""
    x = torch.from_numpy(obs).to(device, non_blocking=True).float() / 255.0
    return (looks(x, envs) * 255).round() / 255


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="models/driver_mushroom_5.pt", help="starting driver (BC model)")
    ap.add_argument("--run", default="luigi_tt_1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--envs", type=int, default=3)
    ap.add_argument("--no-launch", action="store_true", help="connect to already running Dolphins")
    ap.add_argument("--state", action="append", default=None, help="start state(s)")
    ap.add_argument("--track-id", type=int, default=0)
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--rollout", type=int, default=256, help="decisions per env per update")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--actor-lr", type=float, default=2e-5)
    ap.add_argument("--critic-lr", type=float, default=2e-4)
    ap.add_argument("--critic-warmup", type=int, default=10, help="updates that train only the critic")
    ap.add_argument("--delay", type=int, default=2, help="decisions of camera lag to simulate")
    ap.add_argument("--delay-max", type=int, default=None,
                    help="if set, each episode draws its lag from --delay..--delay-max")
    ap.add_argument("--pool-start-prob", type=float, default=0.3)
    ap.add_argument("--scramble-prob", type=float, default=0.0,
                    help="share of resets that start with a scripted spin-out (sideways, backwards, walls)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--look-strength", type=float, default=0.5,
                    help="camera look-alike changes per episode: 1 = full BC augmentation range")
    ap.add_argument("--drift-hold", type=int, default=50,
                    help="once drift is pressed, hold it at least this many decisions (0 = off)")
    ap.add_argument("--mt-reward", type=float, default=6.0, help="reward per mini-turbo")
    ap.add_argument("--wasted-drift", type=float, default=2.0, help="penalty for a drift let go uncharged")
    ap.add_argument("--tight-drift", type=float, default=0.05,
                    help="reward per decision of fast charging (steering into the drift; needs a wide entry)")
    ap.add_argument("--wheelie-reward", type=float, default=0.03,
                    help="reward per decision in a wheelie while steering gently (a straight)")
    ap.add_argument("--wheelie-turn-penalty", type=float, default=0.1,
                    help="penalty per decision in a wheelie while steering hard")
    ap.add_argument("--reverse-speed", type=float, default=20.0,
                    help="below this speed the brake works (reverse away from walls); 0 = never")
    ap.add_argument("--stuck-seconds", type=float, default=5.0, help="time stopped before an episode ends")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = HOST_DIR / "models" / "rl" / args.run
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.pt"

    actor, info = load_model(HOST_DIR / args.init, device)
    ref = copy.deepcopy(actor).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    critic = Critic(actor).to(device)
    # BatchNorm and dropout stay in eval mode: the policy must be the same network that acted.
    actor.eval()
    critic.eval()
    opt_actor = torch.optim.Adam(actor.parameters(), lr=args.actor_lr, eps=1e-5)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, eps=1e-5)
    cfg = PPOConfig()
    update0, total_steps = 0, 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        ref.load_state_dict(ck["ref"])
        opt_actor.load_state_dict(ck["opt_actor"])
        opt_critic.load_state_dict(ck["opt_critic"])
        update0, total_steps = ck["update"], ck["total_steps"]
        print(f"resumed at update {update0}")

    states = args.state or [str(HOST_DIR / "sim/states/luigi_tt_countdown.sav")]
    sims = launch_sims(args.envs, not args.no_launch, out)
    envs = [MkwEnv(s, EnvConfig(start_states=states, track_id=args.track_id, delay_steps=args.delay,
                                delay_max=args.delay_max, scramble_prob=args.scramble_prob,
                                steer_smoothing=0.35, pool_dir=str(HOST_DIR / "sim/pool" / args.run),
                                pool_start_prob=args.pool_start_prob, steady_gas=True,
                                reverse_speed=args.reverse_speed, stuck_steps=int(args.stuck_seconds * 30),
                                pool_wall_delay=5,
                                drift_min_hold=args.drift_hold,
                                reward=RewardConfig(mini_turbo=args.mt_reward,
                                                    wasted_drift=args.wasted_drift,
                                                    tight_drift=args.tight_drift,
                                                    wheelie=args.wheelie_reward,
                                                    wheelie_turn=args.wheelie_turn_penalty)), seed=args.seed + i)
            for i, s in enumerate(sims)]
    pool = ThreadPoolExecutor(max_workers=len(envs))
    obs = np.stack([o for o, _ in pool.map(lambda e: e.reset(), envs)])
    track = torch.full((len(envs),), args.track_id, device=device, dtype=torch.long)
    looks = EpisodeLooks(len(envs), device, enabled=not args.no_augment, strength=args.look_strength,
                         generator=torch.Generator().manual_seed(args.seed))
    # Steady gas: the environment holds gas and ignores brake, so only drift and trick are real choices.
    # While the drift hold is on, drift is ignored too (mask per decision, see buf_mask); brake counts
    # only when slow enough to reverse.
    base_mask = torch.tensor([0.0, 0.0, 1.0, 1.0], device=device)
    BRAKE, DRIFT, TRICK = 1, 2, 3

    E, T = len(envs), args.rollout
    log_file = (out / "log.csv").open("a", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    if log_file.tell() == 0:
        log.writerow(["update", "steps", "fps", "episodes", "finished", "completion", "race_time_s",
                      "mini_turbos", "offroad_share", "wall_share", "return", "pg", "value", "kl_ref",
                      "entropy", "approx_kl", "clip_frac", "kl_coef", "drifts", "wasted_drifts", "wheelies",
                      "wheelie_share", "wheelie_turn_share", "delay", "scrambled",
                      "scramble_gain"])

    try:
        for update in range(update0, args.updates):
            t0 = time.perf_counter()
            buf_obs = np.zeros((T, E) + obs.shape[1:], dtype=np.uint8)
            buf_steer = np.zeros((T, E), dtype=np.int64)
            buf_buttons = np.zeros((T, E, 4), dtype=np.float32)
            buf_logp = np.zeros((T, E), dtype=np.float32)
            buf_val = np.zeros((T, E), dtype=np.float32)
            buf_rew = np.zeros((T, E), dtype=np.float32)
            buf_done = np.zeros((T, E), dtype=np.float32)
            buf_mask = np.zeros((T, E, 4), dtype=np.float32)
            episodes = []
            for t in range(T):
                with torch.no_grad():
                    x = to_input(obs, device, looks)
                    steer_logits, button_logits = policy_logits(actor, x, track)
                    mask = base_mask.repeat(E, 1)
                    mask[[i for i, e in enumerate(envs) if e.drift_locked], DRIFT] = 0.0
                    mask[[i for i, e in enumerate(envs) if e.trick_locked], TRICK] = 0.0
                    mask[[i for i, e in enumerate(envs) if e.brake_allowed], BRAKE] = 1.0
                    steer, buttons, logp = sample(steer_logits, button_logits, mask=mask)
                    value = critic(x, track)
                buf_mask[t] = mask.cpu().numpy()
                buf_obs[t] = (x * 255).round().byte().cpu().numpy()    # exactly what the policy saw
                buf_steer[t], buf_buttons[t] = steer.cpu().numpy(), buttons.cpu().numpy()
                buf_logp[t], buf_val[t] = logp.cpu().numpy(), value.cpu().numpy()
                acts = [(int(buf_steer[t, i]), tuple(int(b) for b in buf_buttons[t, i])) for i in range(E)]
                results = list(pool.map(lambda ea: ea[0].step(ea[1]), zip(envs, acts)))
                for i, (o, r, term, trunc, step_info) in enumerate(results):
                    buf_rew[t, i] = r
                    if term or step_info.get("stuck"):
                        buf_done[t, i] = 1.0
                    elif trunc:     # time limit: bootstrap from the value of where it stopped
                        with torch.no_grad():
                            env_i = torch.tensor([i], device=device)
                            v = critic(to_input(o[None], device, looks, env_i), track[:1])[0].item()
                        buf_rew[t, i] += args.gamma * v
                        buf_done[t, i] = 1.0
                    if term or trunc:
                        episodes.append(step_info["episode"])
                        o, _ = envs[i].reset()
                        looks.redraw(i)
                    obs[i] = o
            with torch.no_grad():
                last_v = critic(to_input(obs, device, looks), track).cpu().numpy()
            adv, ret = gae(buf_rew, buf_val, buf_done, last_v, args.gamma, args.lam)
            total_steps += T * E
            rollout_s = time.perf_counter() - t0

            # --- learn ----------------------------------------------------------------------------
            N = T * E
            flat = lambda a: a.reshape((N,) + a.shape[2:])  # noqa: E731
            f_obs, f_steer, f_buttons = flat(buf_obs), flat(buf_steer), flat(buf_buttons)
            f_logp, f_adv, f_ret, f_val = flat(buf_logp), flat(adv), flat(ret), flat(buf_val)
            f_mask = flat(buf_mask)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            train_actor = update >= args.critic_warmup
            kl_coef = cfg.kl_coef(max(0, update - args.critic_warmup))
            stats: dict[str, list[float]] = {}
            for _ in range(args.epochs):
                for idx in np.array_split(np.random.permutation(N), max(1, N // args.minibatch)):
                    g = lambda a, dt=torch.float32: torch.as_tensor(a[idx], device=device, dtype=dt)  # noqa: E731
                    xb = torch.from_numpy(f_obs[idx]).to(device).float() / 255.0
                    tb = torch.full((len(idx),), args.track_id, device=device, dtype=torch.long)
                    losses = ppo_losses(actor, critic, ref, xb, tb, g(f_steer, torch.long), g(f_buttons),
                                        g(f_logp), g(f_adv), g(f_ret), g(f_val), cfg, kl_coef, g(f_mask))
                    opt_critic.zero_grad(set_to_none=True)
                    losses["value"].backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                    opt_critic.step()
                    if train_actor:
                        opt_actor.zero_grad(set_to_none=True)
                        losses["policy"].backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                        opt_actor.step()
                    for k in ("pg", "value", "kl_ref", "entropy", "approx_kl", "clip_frac"):
                        stats.setdefault(k, []).append(float(losses[k].detach()))
                if train_actor and np.mean(stats["approx_kl"][-4:]) > 0.03:
                    break       # the policy moved enough this update

            # --- report ---------------------------------------------------------------------------
            m = {k: float(np.mean(v)) for k, v in stats.items()}
            fin = [e for e in episodes if e["finished"]]
            full = [e for e in fin if e["start"] in states]     # whole races from the start line
            row = [update + 1, total_steps, round(N / (time.perf_counter() - t0), 1), len(episodes), len(fin),
                   round(np.mean([e["completion"] for e in episodes]), 3) if episodes else "",
                   round(np.mean([e["race_frame"] / 60 for e in full]), 2) if full else "",
                   round(np.mean([e["mini_turbos"] for e in episodes]), 2) if episodes else "",
                   round(np.mean([e["offroad_steps"] / e["steps"] for e in episodes]), 3) if episodes else "",
                   round(np.mean([e["wall_steps"] / e["steps"] for e in episodes]), 3) if episodes else "",
                   round(np.mean([e["return"] for e in episodes]), 1) if episodes else "",
                   *(round(m[k], 4) for k in ("pg", "value", "kl_ref", "entropy", "approx_kl", "clip_frac")),
                   round(kl_coef, 3),
                   round(np.mean([e["drifts"] for e in episodes]), 2) if episodes else "",
                   round(np.mean([e["wasted_drifts"] for e in episodes]), 2) if episodes else "",
                   round(np.mean([e["wheelies"] for e in episodes]), 2) if episodes else "",
                   round(np.mean([e["wheelie_steps"] / e["steps"] for e in episodes]), 3) if episodes else "",
                   round(np.mean([e["wheelie_turn_steps"] / e["steps"] for e in episodes]), 3) if episodes else "",
                   round(np.mean([e["delay"] for e in episodes]), 2) if episodes else "",
                   sum(e["scrambled"] for e in episodes),
                   round(np.mean(scr), 3) if (scr := [e["completion"] - e["start_completion"]
                                                       for e in episodes if e["scrambled"]]) else ""]
            log.writerow(row)
            log_file.flush()
            print(f"update {update + 1}: {N / rollout_s:.0f} steps/s rollout, "
                  f"{len(episodes)} episodes ({len(fin)} finished)"
                  + (f", race time {row[6]}s, drifts {row[-5]} (wasted {row[-4]}), mini-turbos {row[7]}, "
                     f"wheelies {row[-3]} (in hard turns {row[-1]}), "
                     f"off-road {row[8]}" if episodes else "")
                  + f", kl_ref {m['kl_ref']:.3f}" + ("" if train_actor else " [critic warm-up]"), flush=True)

            if (update + 1) % args.save_every == 0 or update + 1 == args.updates:
                meta = {**info, "rl_from": args.init, "rl_run": args.run, "rl_update": update + 1,
                        "rl_steps": total_steps}
                save_model(actor, out / "actor_latest.pt", meta)
                if (update + 1) % (args.save_every * 10) == 0:
                    save_model(actor, out / f"actor_{update + 1:04d}.pt", meta)
                tmp = ckpt_path.with_suffix(".tmp")
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "ref": ref.state_dict(),
                            "opt_actor": opt_actor.state_dict(), "opt_critic": opt_critic.state_dict(),
                            "update": update + 1, "total_steps": total_steps, "args": vars(args)}, tmp)
                tmp.replace(ckpt_path)
    except KeyboardInterrupt:
        print("stopped; the last saved actor is actor_latest.pt")
    finally:
        log_file.close()
        pool.shutdown(wait=False)
        if not args.no_launch:
            for s in sims:
                s.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
