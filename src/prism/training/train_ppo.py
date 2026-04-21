"""
PPO training loop for PRISM.

Usage (from the repo root, with ``src`` on PYTHONPATH or via
``scripts/run_training.py``)::

    python -m prism.training.train_ppo --total_timesteps 200000 --n_concepts 30

Supports curriculum-weighted cognitive penalty (Stage 1 / ramp / Stage 3),
action-masking-aware policy evaluation, and GAE-based advantage estimation.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LinearLR

from prism.envs.prism_env import OBS_DIM, PRISMEnv, build_env_from_artefacts
from prism.models.policy_network import PRISMActorCritic
from prism.training.curriculum import CurriculumManager


# ----------------------------------------------------------------------
# config
# ----------------------------------------------------------------------


@dataclass
class PPOConfig:
    total_timesteps: int = 1_000_000
    n_steps: int = 512
    batch_size: int = 256
    n_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    n_concepts: int = 50
    max_steps: int = 20
    ablation: str = "none"
    device: str = "cpu"
    seed: int = 0
    log_interval: int = 10_000
    checkpoint_interval: int = 100_000
    checkpoints_dir: str = "checkpoints"
    logs_dir: str = "logs"
    use_artefacts: bool = False


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _make_env(cfg: PPOConfig) -> PRISMEnv:
    reward_weights = _reward_weights_for_ablation(cfg.ablation)
    if cfg.use_artefacts:
        try:
            return build_env_from_artefacts(
                n_concepts=cfg.n_concepts,
                max_steps=cfg.max_steps,
                reward_weights=reward_weights,
            )
        except FileNotFoundError:
            pass
    return PRISMEnv(
        n_concepts=cfg.n_concepts,
        max_steps=cfg.max_steps,
        reward_weights=reward_weights,
    )


def _reward_weights_for_ablation(ablation: str) -> Dict[str, float]:
    base = {"recall": 0.4, "mastery": 0.2, "goal": 0.2, "cognitive": 0.0, "redundant": 0.1}
    if ablation == "no_cognitive":
        base["cognitive"] = 0.0
    elif ablation == "no_graph":
        pass  # env-side handling happens separately (don't load prereq edges)
    return base


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = len(rewards)
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = next_value if t == T - 1 else float(values[t + 1])
        next_done = float(dones[t])
        delta = float(rewards[t]) + gamma * next_val * (1.0 - next_done) - float(values[t])
        last_gae = delta + gamma * gae_lambda * (1.0 - next_done) * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


# ----------------------------------------------------------------------
# main loop
# ----------------------------------------------------------------------


def train(cfg: PPOConfig) -> dict:
    device = torch.device(cfg.device)
    Path(cfg.checkpoints_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.logs_dir).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    env = _make_env(cfg)
    n_actions = env.action_space.n
    policy = PRISMActorCritic(obs_dim=OBS_DIM, n_actions=n_actions).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    scheduler = LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=max(1e-8, 1e-5 / max(cfg.lr, 1e-8)),
        total_iters=max(1, cfg.total_timesteps // max(1, cfg.n_steps)),
    )
    curriculum = CurriculumManager(total_timesteps=cfg.total_timesteps)

    obs, _ = env.reset(seed=cfg.seed)
    ep_reward = 0.0
    ep_rewards: List[float] = []
    log_lines: List[str] = []
    total_steps = 0
    t0 = time.time()

    while total_steps < cfg.total_timesteps:
        obs_buf = torch.zeros(cfg.n_steps, OBS_DIM)
        act_buf = torch.zeros(cfg.n_steps, dtype=torch.long)
        rew_buf = torch.zeros(cfg.n_steps)
        val_buf = torch.zeros(cfg.n_steps)
        done_buf = torch.zeros(cfg.n_steps)
        logp_buf = torch.zeros(cfg.n_steps)
        mask_buf = torch.ones(cfg.n_steps, n_actions, dtype=torch.bool)

        for t in range(cfg.n_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
            mask_t = torch.as_tensor(env.get_action_mask(), dtype=torch.bool).unsqueeze(0).to(device)

            with torch.no_grad():
                dist, value = policy(obs_t, mask_t)
                action = dist.sample()
                logp = dist.log_prob(action)

            obs_buf[t] = obs_t.squeeze(0).cpu()
            act_buf[t] = action.cpu().squeeze(0)
            val_buf[t] = value.squeeze(0).cpu()
            logp_buf[t] = logp.squeeze(0).cpu()
            mask_buf[t] = mask_t.squeeze(0).cpu()

            env.w_cognitive = curriculum.get_cognitive_weight(total_steps + t)
            obs, reward, terminated, truncated, _info = env.step(int(action.item()))
            rew_buf[t] = float(reward)
            done = bool(terminated or truncated)
            done_buf[t] = 1.0 if done else 0.0
            ep_reward += float(reward)
            if done:
                ep_rewards.append(ep_reward)
                ep_reward = 0.0
                obs, _ = env.reset(seed=cfg.seed + total_steps + t)

        total_steps += cfg.n_steps

        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
            next_value = float(policy.get_value(obs_t).cpu().item())

        advantages, returns = compute_gae(
            rew_buf, val_buf, done_buf, next_value, cfg.gamma, cfg.gae_lambda
        )
        adv_std = advantages.std()
        if adv_std.item() > 1e-8:
            advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)

        idx = np.arange(cfg.n_steps)
        for _ in range(cfg.n_epochs):
            np.random.shuffle(idx)
            for start in range(0, cfg.n_steps, cfg.batch_size):
                batch = idx[start : start + cfg.batch_size]
                b_obs = obs_buf[batch].to(device)
                b_act = act_buf[batch].to(device)
                b_ret = returns[batch].to(device)
                b_adv = advantages[batch].to(device)
                b_logp = logp_buf[batch].to(device)
                b_mask = mask_buf[batch].to(device)

                dist, value = policy(b_obs, b_mask)
                new_logp = dist.log_prob(b_act)
                entropy = dist.entropy().mean()

                ratio = (new_logp - b_logp).exp()
                pg1 = -b_adv * ratio
                pg2 = -b_adv * ratio.clamp(1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon)
                pg_loss = torch.max(pg1, pg2).mean()

                value_loss = nn.functional.mse_loss(value, b_ret)
                loss = pg_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                optimizer.step()
        scheduler.step()

        if total_steps % cfg.log_interval < cfg.n_steps:
            mean_r = float(np.mean(ep_rewards[-50:])) if ep_rewards else 0.0
            line = (
                f"Steps {total_steps:>8d} | "
                f"Mean ep reward (last 50): {mean_r:+.4f} | "
                f"Cog_w {curriculum.get_cognitive_weight(total_steps):.3f} | "
                f"Elapsed {time.time() - t0:.1f}s"
            )
            print(line)
            log_lines.append(line)

        if total_steps % cfg.checkpoint_interval < cfg.n_steps:
            ck = Path(cfg.checkpoints_dir) / f"prism_ppo_{cfg.ablation}_{total_steps}.pt"
            torch.save(policy.state_dict(), ck)

    best_path = Path(cfg.checkpoints_dir) / f"prism_ppo_{cfg.ablation}_best.pt"
    torch.save(policy.state_dict(), best_path)

    log_path = Path(cfg.logs_dir) / f"training_{cfg.ablation}.log"
    log_path.write_text("\n".join(log_lines) + "\n")

    summary = {
        "total_steps": int(total_steps),
        "n_episodes": int(len(ep_rewards)),
        "mean_ep_reward_last_50": float(np.mean(ep_rewards[-50:])) if ep_rewards else 0.0,
        "best_checkpoint": str(best_path),
    }
    return summary


# ----------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------


def _parse_to_cfg(argv: Optional[List[str]] = None) -> PPOConfig:
    p = argparse.ArgumentParser(description="PPO training for PRISM.")
    defaults = PPOConfig()
    for name, field in PPOConfig.__dataclass_fields__.items():
        default = getattr(defaults, name)
        if isinstance(default, bool):
            p.add_argument(f"--{name}", action="store_true")
            continue
        typ = type(default)
        if name == "ablation":
            p.add_argument(
                "--ablation",
                type=str,
                default=default,
                choices=["none", "no_graph", "no_cognitive", "shared_decay", "no_profile"],
            )
            continue
        p.add_argument(f"--{name}", type=typ, default=default)
    args = p.parse_args(argv)
    return PPOConfig(**vars(args))


def main(argv: Optional[List[str]] = None) -> dict:
    cfg = _parse_to_cfg(argv)
    return train(cfg)


if __name__ == "__main__":
    summary = main()
    print(json.dumps(summary, indent=2))
