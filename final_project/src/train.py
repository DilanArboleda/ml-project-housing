"""
Multi-agent training loop.
Buyer and seller play against each other repeatedly; both learn from experience.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import json

from src.environment.market_env import MedicalMarketEnv
from src.agents.rl_agents import DQNAgent
from src.agents.heuristic import HeuristicBuyer, HeuristicSeller
from src.utils.config import CONFIG


def train(config=None, n_episodes=None, use_heuristic_buyer=False):
    config = config or CONFIG
    n_episodes = n_episodes or config.n_episodes

    env = MedicalMarketEnv(config)
    obs_dim = env.observation_space.shape[0]

    buyer = DQNAgent(
        obs_dim=obs_dim, action_dim=config.buyer_action_dim,
        hidden=config.buyer_hidden, lr=config.buyer_lr,
        gamma=config.buyer_gamma, buffer_size=config.replay_buffer_size,
        eps_start=config.epsilon_start, eps_end=config.epsilon_end,
        eps_decay=config.epsilon_decay, target_update=config.target_update_freq,
        seed=config.seed,
    )
    if use_heuristic_buyer:
        buyer = HeuristicBuyer()
    seller = DQNAgent(
        obs_dim=obs_dim, action_dim=config.seller_action_dim,
        hidden=config.seller_hidden, lr=config.seller_lr,
        gamma=config.seller_gamma, buffer_size=config.replay_buffer_size,
        eps_start=config.epsilon_start, eps_end=config.epsilon_end,
        eps_decay=config.epsilon_decay, target_update=config.target_update_freq,
        seed=config.seed + 1,
    )

    log = {"episode": [], "buyer_reward": [], "seller_reward": [],
           "deal_rate": [], "avg_price": [], "buyer_loss": [], "seller_loss": []}

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset(seed=config.seed + ep)
        done = False
        ep_buyer, ep_seller = 0.0, 0.0
        n_deals = 0
        prices = []

        while not done:
            b_action = buyer.act(obs)
            s_action = seller.act(obs)
            next_obs, (rb, rs), terminated, truncated, info = env.step((b_action, s_action))
            done = terminated or truncated

            # Store transitions (use independent rewards)
            if not use_heuristic_buyer:
                buyer.store(obs, b_action, rb, next_obs, done)
            seller.store(obs, s_action, rs, next_obs, done)
            obs = next_obs
            ep_buyer += rb
            ep_seller += rs
            if info["deal"]:
                n_deals += 1
                prices.append(info["price"])

        # Learning
        b_loss = buyer.learn(config.batch_size) if not use_heuristic_buyer else None
        s_loss = seller.learn(config.batch_size)
        if not use_heuristic_buyer:
            buyer.decay_epsilon()
        seller.decay_epsilon()

        log["episode"].append(ep)
        log["buyer_reward"].append(ep_buyer)
        log["seller_reward"].append(ep_seller)
        log["deal_rate"].append(n_deals / config.max_steps_per_episode)
        log["avg_price"].append(float(np.mean(prices)) if prices else 0.0)
        log["buyer_loss"].append(b_loss)
        log["seller_loss"].append(s_loss)

        if ep % 100 == 0:
            print(f"Ep {ep:4d} | buyer_R={ep_buyer:+.3f} | seller_R={ep_seller:+.3f} | "
                  f"deal_rate={log['deal_rate'][-1]:.2f} | "
                  f"avg_price=${log['avg_price'][-1]:,.0f} | "
                  f"eps={buyer.eps:.3f}")

    # Save
    ckpt_dir = Path(config.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not use_heuristic_buyer:
        torch.save(buyer.state_dict(), ckpt_dir / "buyer_dqn.pt")
    torch.save(seller.state_dict(), ckpt_dir / "seller_dqn.pt")
    with open(Path(config.results_dir) / "train_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"\n Saved checkpoints and log.")
    return buyer, seller, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=CONFIG.n_episodes)
    parser.add_argument("--heuristic_buyer", action="store_true")
    args = parser.parse_args()
    train(n_episodes=args.episodes, use_heuristic_buyer=args.heuristic_buyer)