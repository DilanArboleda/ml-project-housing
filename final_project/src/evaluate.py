"""
Greedy evaluation on held-out scenarios (seeds disjoint from training seeds).

Matchups: heuristic vs heuristic, RL vs RL, RL buyer vs heuristic seller,
heuristic buyer vs RL seller. Training seeds are config.seed + episode (small
integers); evaluation seeds start at EVAL_SEED0, so there is no overlap.

Usage:
    python -m src.evaluate --seeds 42 43 44
    python -m src.evaluate --seeds 42 43 44 --diagnose   # + learned-policy behaviour
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from src.environment.market_env import MedicalMarketEnv
from src.train import play_episode, make_agents
from src.agents.heuristic import HeuristicBuyer, HeuristicSeller
from src.utils.config import CONFIG

EVAL_SEED0 = 1_000_000
BID, LISTING, PRIVATE = 8, 9, 11            # observation indices
SELLER_ACTIONS = ("hold", "accept", "concede", "withdraw")
BUYER_ACTIONS = ("pass", "65%L", "75%L", "85%L")


def evaluate_pair(env, buyer, seller, n_episodes=500, seed0=EVAL_SEED0, config=CONFIG):
    rows = [play_episode(env, buyer, seller, seed=seed0 + i, train=False, config=config)
            for i in range(n_episodes)]
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    return {
        "deal_rate": float(col("deal").mean()),
        "buyer_reward": float(col("buyer_reward").mean()),
        "seller_reward": float(col("seller_reward").mean()),
        "price_ratio": float(np.nanmean(col("price_ratio"))) if col("deal").any() else float("nan"),
        "rounds": float(col("rounds").mean()),
        "withdraw_rate": float(col("withdrew").mean()),
        "expired_rate": float(col("expired").mean()),
    }


def diagnose(env, buyer, seller, n_episodes=500, seed0=EVAL_SEED0):
    """
    What do the learned policies actually do?
    Seller decisions are split by whether the standing bid covers its reservation
    price ("acceptable"). A correct seller accepts when acceptable and does not
    concede/withdraw otherwise.
    """
    seller_counts = {k: np.zeros(4) for k in ("no_bid", "acceptable", "unacceptable")}
    buyer_counts = np.zeros(4)
    for i in range(n_episodes):
        obs_b, _ = env.reset(seed=seed0 + i)
        done = False
        while not done:
            a_b = buyer.act(obs_b, greedy=True)
            obs_s = env.step_buyer(a_b)
            a_s = seller.act(obs_s, greedy=True)
            bucket = ("no_bid" if obs_s[BID] <= 0 else
                      "acceptable" if obs_s[BID] >= obs_s[PRIVATE] else "unacceptable")
            buyer_counts[a_b] += 1
            seller_counts[bucket][a_s] += 1
            obs_b, _, term, trunc, _ = env.step_seller(a_s)
            done = term or trunc
    norm = lambda c: (c / max(c.sum(), 1)).round(3).tolist()
    return {"buyer_bid_freq": norm(buyer_counts),
            "seller_action_freq": {k: norm(v) for k, v in seller_counts.items()},
            "seller_decisions": {k: int(v.sum()) for k, v in seller_counts.items()}}


def print_diagnosis(seed, d):
    print(f"\n--- seed {seed}: learned-policy behaviour ---")
    print("buyer bid freq   : " + "  ".join(f"{n}={f:.2f}" for n, f in zip(BUYER_ACTIONS, d["buyer_bid_freq"])))
    for k, freq in d["seller_action_freq"].items():
        print(f"seller | {k:12s}(n={d['seller_decisions'][k]:5d}): "
              + "  ".join(f"{n}={f:.2f}" for n, f in zip(SELLER_ACTIONS, freq)))


def load_rl_agents(config, obs_dim, seed):
    import torch
    cfg = type(config)(**{**config.__dict__, "seed": seed})
    buyer, seller = make_agents(cfg, obs_dim)
    ck = Path(cfg.checkpoint_dir)
    buyer.load_state_dict(torch.load(ck / f"buyer_dqn_seed{seed}.pt"))
    seller.load_state_dict(torch.load(ck / f"seller_dqn_seed{seed}.pt"))
    return buyer, seller


def main(seeds, n_episodes, run_diagnose=False):
    config = CONFIG
    env = MedicalMarketEnv(config)
    hb, hs = HeuristicBuyer(), HeuristicSeller()
    results = {"heuristic_vs_heuristic": [evaluate_pair(env, hb, hs, n_episodes)]}
    for name in ("rl_vs_rl", "rl_buyer_vs_heuristic_seller", "heuristic_buyer_vs_rl_seller"):
        results[name] = []
    diagnoses = {}
    for s in seeds:
        rb, rs = load_rl_agents(config, env.obs_dim, s)
        results["rl_vs_rl"].append(evaluate_pair(env, rb, rs, n_episodes))
        results["rl_buyer_vs_heuristic_seller"].append(evaluate_pair(env, rb, hs, n_episodes))
        results["heuristic_buyer_vs_rl_seller"].append(evaluate_pair(env, hb, rs, n_episodes))
        if run_diagnose:
            diagnoses[s] = diagnose(env, rb, rs, n_episodes)

    print(f"{'matchup':32s}{'deal%':>7s}{'buyer R':>9s}{'seller R':>9s}{'price/val':>10s}{'rounds':>8s}")
    for name, runs in results.items():
        m = lambda k: np.nanmean([r[k] for r in runs])
        print(f"{name:32s}{100*m('deal_rate'):7.1f}{m('buyer_reward'):+9.3f}"
              f"{m('seller_reward'):+9.3f}{m('price_ratio'):10.2f}{m('rounds'):8.1f}")
    print(f"\n(mean over {len(seeds)} training seeds, {n_episodes} held-out episodes each)")

    print("\nrl_vs_rl per training seed (spread between seeds):")
    for s, r in zip(seeds, results["rl_vs_rl"]):
        print(f"  seed {s}: deal%={100*r['deal_rate']:5.1f}  buyer R={r['buyer_reward']:+.3f}  "
              f"seller R={r['seller_reward']:+.3f}  rounds={r['rounds']:.1f}  "
              f"withdraw%={100*r['withdraw_rate']:.1f}  expired%={100*r['expired_rate']:.1f}")

    for s, d in diagnoses.items():
        print_diagnosis(s, d)

    out = Path(config.results_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / "eval_summary.json", "w") as f:
        json.dump({"results": results, "diagnoses": {str(k): v for k, v in diagnoses.items()}}, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[CONFIG.seed])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--diagnose", action="store_true")
    a = p.parse_args()
    main(a.seeds, a.episodes, a.diagnose)