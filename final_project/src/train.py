"""
Multi-agent training loop (turn-based: buyer bids, seller responds).

Each agent has its own Q-network and replay buffer. Transitions are stored
from each agent's own decision points:
    buyer : (obs_before_bid, action, reward, obs_next_round, done)
    seller: (obs_with_bid,   action, reward, obs_with_NEXT_bid, done)
The seller's next state only exists after the buyer's next bid, so its
transition is completed one turn late.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from src.environment.market_env import MedicalMarketEnv
from src.agents.rl_agents import DQNAgent
from src.utils.config import CONFIG


def make_agents(config, obs_dim):
    buyer = DQNAgent(
        obs_dim=obs_dim, action_dim=config.buyer_action_dim,
        hidden=config.buyer_hidden, lr=config.buyer_lr, gamma=config.buyer_gamma,
        buffer_size=config.replay_buffer_size, eps_start=config.epsilon_start,
        eps_end=config.epsilon_end, eps_decay=config.epsilon_decay,
        target_update=config.target_update_freq, seed=config.seed)
    seller = DQNAgent(
        obs_dim=obs_dim, action_dim=config.seller_action_dim,
        hidden=config.seller_hidden, lr=config.seller_lr, gamma=config.seller_gamma,
        buffer_size=config.replay_buffer_size, eps_start=config.epsilon_start,
        eps_end=config.epsilon_end, eps_decay=config.epsilon_decay,
        target_update=config.target_update_freq, seed=config.seed + 1)
    return buyer, seller


def play_episode(env, buyer, seller, seed, train=True, config=CONFIG):
    """Play one negotiation. Returns per-episode stats (and trains if train=True)."""
    obs_b, _ = env.reset(seed=seed)
    done, pending = False, None
    ep_rb = ep_rs = 0.0
    losses_b, losses_s = [], []
    rounds = 0
    info = {}

    while not done:
        a_b = buyer.act(obs_b, greedy=not train)
        obs_s = env.step_buyer(a_b)

        if train and pending is not None:                  # complete seller's last transition
            seller.store(*pending, obs_s, False)

        a_s = seller.act(obs_s, greedy=not train)
        next_obs_b, (rb, rs), terminated, truncated, info = env.step_seller(a_s)
        done = terminated or truncated
        rounds += 1

        if train:
            buyer.store(obs_b, a_b, rb, next_obs_b, done)
            if done:
                seller.store(obs_s, a_s, rs, env.seller_obs(), True)
            else:
                pending = (obs_s, a_s, rs)
            if rounds % config.learn_every == 0:
                lb = buyer.learn(config.batch_size, config.warmup_steps)
                ls = seller.learn(config.batch_size, config.warmup_steps)
                if lb is not None:
                    losses_b.append(lb)
                if ls is not None:
                    losses_s.append(ls)

        obs_b = next_obs_b
        ep_rb += rb
        ep_rs += rs

    if train:
        buyer.decay_epsilon()
        seller.decay_epsilon()

    return {
        "buyer_reward": ep_rb, "seller_reward": ep_rs,
        "deal": float(info["deal"]), "price": info["price"] if info["deal"] else np.nan,
        "price_ratio": info.get("price_ratio", np.nan),
        "rounds": rounds, "withdrew": float(info["withdrew"]),
        "expired": float(info["expired"]),
        "buyer_loss": float(np.mean(losses_b)) if losses_b else None,
        "seller_loss": float(np.mean(losses_s)) if losses_s else None,
    }


def train(config=None, n_episodes=None, seed=None, save=True):
    config = config or CONFIG
    if seed is not None:
        config = type(config)(**{**config.__dict__, "seed": seed})
    n_episodes = n_episodes or config.n_episodes

    env = MedicalMarketEnv(config)
    buyer, seller = make_agents(config, env.obs_dim)

    keys = ["episode", "buyer_reward", "seller_reward", "deal", "price",
            "price_ratio", "rounds", "withdrew", "expired",
            "buyer_loss", "seller_loss", "eps"]
    log = {k: [] for k in keys}

    for ep in range(1, n_episodes + 1):
        stats = play_episode(env, buyer, seller, seed=config.seed + ep, train=True, config=config)
        stats["episode"], stats["eps"] = ep, buyer.eps
        for k in keys:
            log[k].append(stats[k] if not isinstance(stats[k], float) or not np.isnan(stats[k]) else None)

        if ep % 100 == 0:
            w = slice(-100, None)
            deal = np.mean(log["deal"][w])
            ratios = [x for x in log["price_ratio"][w] if x is not None]
            print(f"Ep {ep:4d} | deal_rate(last100)={deal:.2f} | "
                  f"buyer_R={np.mean(log['buyer_reward'][w]):+.3f} | "
                  f"seller_R={np.mean(log['seller_reward'][w]):+.3f} | "
                  f"price/value={np.mean(ratios) if ratios else float('nan'):.2f} | "
                  f"rounds={np.mean(log['rounds'][w]):.1f} | eps={buyer.eps:.2f}")

    if save:
        ckpt_dir = Path(config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        Path(config.results_dir).mkdir(parents=True, exist_ok=True)
        torch.save(buyer.state_dict(), ckpt_dir / f"buyer_dqn_seed{config.seed}.pt")
        torch.save(seller.state_dict(), ckpt_dir / f"seller_dqn_seed{config.seed}.pt")
        with open(Path(config.results_dir) / f"train_log_seed{config.seed}.json", "w") as f:
            json.dump(log, f)
        print("\nSaved checkpoints and log.")
    return buyer, seller, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=CONFIG.n_episodes)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()
    train(n_episodes=args.episodes, seed=args.seed)