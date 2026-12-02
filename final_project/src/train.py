"""
Multi-agent training loop (turn-based: buyer bids, [broker forwards], seller responds).

Each agent has its own Q-network and replay buffer. Transitions are stored
from each agent's own decision points:
    buyer : (obs_before_bid, action, reward, obs_next_round, done)
    broker: (obs_with_offer, action, reward, obs_with_NEXT_offer, done)
    seller: (obs_with_bid,   action, reward, obs_with_NEXT_bid,   done)
The broker's and seller's next states only exist after the buyer's next bid, so
their transitions are completed one turn late.

Usage:
    python -m src.train --episodes 2000 --seed 42             # buyer + seller
    python -m src.train --episodes 2000 --seed 42 --broker    # buyer + broker + seller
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


def variant_suffix(config) -> str:
    if not config.pool_path:
        return ""
    return ("_ames" + ("" if config.use_mlp_estimate else "_nomlp")
            + ("_ae" if config.use_latent else "") + ("_synth" if config.use_synth else ""))


def run_name(config) -> str:
    """base / broker, plus '_ames' when real Ames properties are used."""
    return ("broker" if config.use_broker else "base") + variant_suffix(config)


def with_overrides(config, **kw):
    return type(config)(**{**config.__dict__, **kw})


def make_agents(config, obs_dim):
    def mk(role, action_dim, hidden, lr, gamma, seed_offset):
        return DQNAgent(
            obs_dim=obs_dim, action_dim=action_dim, hidden=hidden, lr=lr, gamma=gamma,
            buffer_size=config.replay_buffer_size, eps_start=config.epsilon_start,
            eps_end=config.epsilon_end, eps_decay=config.epsilon_decay,
            target_update=config.target_update_freq, seed=config.seed + seed_offset)
    agents = {
        "buyer": mk("buyer", config.buyer_action_dim, config.buyer_hidden,
                    config.buyer_lr, config.buyer_gamma, 0),
        "seller": mk("seller", config.seller_action_dim, config.seller_hidden,
                     config.seller_lr, config.seller_gamma, 1),
    }
    if config.use_broker:
        agents["broker"] = mk("broker", config.broker_action_dim, config.broker_hidden,
                              config.broker_lr, config.broker_gamma, 2)
    return agents


def play_episode(env, agents, seed, train=True, config=CONFIG):
    """Play one negotiation. Returns per-episode stats (and trains if train=True)."""
    buyer, seller, broker = agents["buyer"], agents["seller"], agents.get("broker")
    obs_b, _ = env.reset(seed=seed)
    done = False
    pend_s = pend_k = None
    ep_r = {"buyer": 0.0, "seller": 0.0, "broker": 0.0}
    losses = {"buyer": [], "seller": [], "broker": []}
    rounds = blocked = 0
    info = {}

    while not done:
        a_b = buyer.act(obs_b, greedy=not train)
        nxt = env.step_buyer(a_b)

        if broker is not None:
            obs_k = nxt
            if train and pend_k is not None:               # complete broker's last transition
                broker.store(*pend_k, obs_k, False)
            a_k = broker.act(obs_k, greedy=not train)
            obs_s = env.step_broker(a_k)
        else:
            obs_s = nxt
            a_k = None

        if train and pend_s is not None:                   # complete seller's last transition
            seller.store(*pend_s, obs_s, False)
        a_s = seller.act(obs_s, greedy=not train)

        next_obs_b, (rb, rs, rk), terminated, truncated, info = env.step_seller(a_s)
        done = terminated or truncated
        rounds += 1
        blocked += int(info["blocked"])

        if train:
            buyer.store(obs_b, a_b, rb, next_obs_b, done)
            if done:
                seller.store(obs_s, a_s, rs, env.seller_obs(), True)
                if broker is not None:
                    broker.store(obs_k, a_k, rk, env.broker_obs(), True)
            else:
                pend_s = (obs_s, a_s, rs)
                if broker is not None:
                    pend_k = (obs_k, a_k, rk)
            if rounds % config.learn_every == 0:
                for name, ag in agents.items():
                    loss = ag.learn(config.batch_size, config.warmup_steps)
                    if loss is not None:
                        losses[name].append(loss)

        obs_b = next_obs_b
        ep_r["buyer"] += rb
        ep_r["seller"] += rs
        ep_r["broker"] += rk

    if train:
        for ag in agents.values():
            ag.decay_epsilon()

    deal = bool(info["deal"])
    mean_loss = lambda k: float(np.mean(losses[k])) if losses[k] else None
    return {
        "buyer_reward": ep_r["buyer"], "seller_reward": ep_r["seller"],
        "broker_reward": ep_r["broker"],
        "deal": float(deal), "price": info["price"] if deal else np.nan,
        "price_ratio": info.get("price_ratio", np.nan),
        "commission_rate": info["commission_rate"] if deal else np.nan,
        "rounds": rounds, "blocked_frac": blocked / rounds,
        "withdrew": float(info["withdrew"]), "expired": float(info["expired"]),
        "buyer_loss": mean_loss("buyer"), "seller_loss": mean_loss("seller"),
        "broker_loss": mean_loss("broker"),
    }


LOG_KEYS = ["episode", "buyer_reward", "seller_reward", "broker_reward", "deal", "price",
            "price_ratio", "commission_rate", "rounds", "blocked_frac", "withdrew",
            "expired", "buyer_loss", "seller_loss", "broker_loss", "eps"]


def train(config=None, n_episodes=None, seed=None, use_broker=None, pool_path=None, save=True,
          use_mlp_estimate=None, use_latent=None, use_synth=None):
    config = config or CONFIG
    overrides = {}
    if seed is not None:
        overrides["seed"] = seed
    if use_broker is not None:
        overrides["use_broker"] = use_broker
    if pool_path is not None:
        overrides["pool_path"] = pool_path
    if use_mlp_estimate is not None:
        overrides["use_mlp_estimate"] = use_mlp_estimate
    if use_latent is not None:
        overrides["use_latent"] = use_latent
    if use_synth is not None:
        overrides["use_synth"] = use_synth
    config = with_overrides(config, **overrides)
    n_episodes = n_episodes or config.n_episodes
    run = run_name(config)

    env = MedicalMarketEnv(config)
    agents = make_agents(config, env.obs_dim)
    log = {k: [] for k in LOG_KEYS}
    clean = lambda v: None if isinstance(v, float) and np.isnan(v) else v

    for ep in range(1, n_episodes + 1):
        stats = play_episode(env, agents, seed=config.seed + ep, train=True, config=config)
        stats["episode"], stats["eps"] = ep, agents["buyer"].eps
        for k in LOG_KEYS:
            log[k].append(clean(stats[k]))

        if ep % 100 == 0:
            w = slice(-100, None)
            ratios = [x for x in log["price_ratio"][w] if x is not None]
            line = (f"[{run}] Ep {ep:4d} | deal_rate(last100)={np.mean(log['deal'][w]):.2f} | "
                    f"buyer_R={np.mean(log['buyer_reward'][w]):+.3f} | "
                    f"seller_R={np.mean(log['seller_reward'][w]):+.3f} | ")
            if config.use_broker:
                line += (f"broker_R={np.mean(log['broker_reward'][w]):+.3f} | "
                         f"blocked={np.mean(log['blocked_frac'][w]):.2f} | ")
            line += (f"price/value={np.mean(ratios) if ratios else float('nan'):.2f} | "
                     f"rounds={np.mean(log['rounds'][w]):.1f} | eps={agents['buyer'].eps:.2f}")
            print(line)

    if save:
        ckpt_dir = Path(config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        Path(config.results_dir).mkdir(parents=True, exist_ok=True)
        for role, ag in agents.items():
            torch.save(ag.state_dict(), ckpt_dir / f"{role}_dqn_{run}_seed{config.seed}.pt")
        with open(Path(config.results_dir) / f"train_log_{run}_seed{config.seed}.json", "w") as f:
            json.dump(log, f)
        print(f"\nSaved checkpoints and log (run='{run}', seed={config.seed}).")
    return agents, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=CONFIG.n_episodes)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    parser.add_argument("--broker", action="store_true", help="add the broker agent")
    parser.add_argument("--pool", default=None,
                        help="property pool (.npz) to use real Ames properties, e.g. data/property_pool.npz")
    parser.add_argument("--no-mlp", action="store_true",
                        help="ablation: buyer uses the synthetic noisy estimate instead of the W2 MLP")
    parser.add_argument("--ae", action="store_true", help="W4: append the autoencoder latent code to the state")
    parser.add_argument("--synth", action="store_true", help="W5: also train on WGAN-GP synthetic properties")
    args = parser.parse_args()
    train(n_episodes=args.episodes, seed=args.seed, use_broker=args.broker, pool_path=args.pool,
          use_mlp_estimate=not args.no_mlp, use_latent=args.ae, use_synth=args.synth)