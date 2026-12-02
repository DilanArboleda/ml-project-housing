"""
Greedy evaluation on held-out scenarios (seeds disjoint from training seeds).

Training seeds are config.seed + episode (small integers); evaluation seeds start
at EVAL_SEED0, so there is no overlap.

Matchups without a broker (run 'base'):
    heuristic vs heuristic, RL vs RL, RL buyer vs heuristic seller,
    heuristic buyer vs RL seller.
Matchups with a broker (run 'broker', needs --broker):
    all heuristic, all RL, RL buyer+seller with heuristic broker (isolates the
    learned broker), heuristic buyer+seller with RL broker.

Usage:
    python -m src.evaluate --seeds 42 43 44 --diagnose
    python -m src.evaluate --seeds 42 43 44 --diagnose --broker
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from src.environment.market_env import MedicalMarketEnv
from src.train import play_episode, make_agents, with_overrides, run_name, variant_suffix
from src.agents.heuristic import HeuristicBuyer, HeuristicSeller, HeuristicBroker
from src.utils.config import CONFIG

EVAL_SEED0 = 1_000_000
BID, LISTING, PRIVATE, REL_BID = 8, 9, 11, 12   # observation indices
SELLER_ACTIONS = ("hold", "accept", "concede", "withdraw")
BUYER_ACTIONS = ("pass", "65%L", "75%L", "85%L")
BROKER_ACTIONS = ("withhold", "fee2%", "fee4%", "fee6%")


def evaluate_pair(env, agents, n_episodes=500, seed0=EVAL_SEED0, config=CONFIG):
    rows = [play_episode(env, agents, seed=seed0 + i, train=False, config=config)
            for i in range(n_episodes)]
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    deal = col("deal")
    return {
        "deal_rate": float(deal.mean()),
        "buyer_reward": float(col("buyer_reward").mean()),
        "seller_reward": float(col("seller_reward").mean()),
        "broker_reward": float(col("broker_reward").mean()),
        "price_ratio": float(np.nanmean(col("price_ratio"))) if deal.any() else float("nan"),
        "fee_rate": float(np.nanmean(col("commission_rate"))) if deal.any() else float("nan"),
        "blocked_frac": float(col("blocked_frac").mean()),
        "rounds": float(col("rounds").mean()),
        "withdraw_rate": float(col("withdrew").mean()),
        "expired_rate": float(col("expired").mean()),
    }


def diagnose(env, agents, n_episodes=500, seed0=EVAL_SEED0):
    """
    What do the learned policies actually do?
    Seller decisions are split by whether the standing bid covers its reservation
    price ("acceptable"). A correct seller accepts when acceptable and does not
    concede/withdraw otherwise. With a broker, its action is tabulated per buyer
    bid level (does it withhold low bids?).
    """
    buyer, seller, broker = agents["buyer"], agents["seller"], agents.get("broker")
    seller_counts = {k: np.zeros(4) for k in ("no_bid", "acceptable", "unacceptable")}
    buyer_counts = np.zeros(4)
    broker_by_level = np.zeros((4, 4))
    for i in range(n_episodes):
        obs_b, _ = env.reset(seed=seed0 + i)
        done = False
        while not done:
            a_b = buyer.act(obs_b, greedy=True)
            nxt = env.step_buyer(a_b)
            if broker is not None:
                a_k = broker.act(nxt, greedy=True)
                broker_by_level[a_b, a_k] += 1
                obs_s = env.step_broker(a_k)
            else:
                obs_s = nxt
            a_s = seller.act(obs_s, greedy=True)
            bucket = ("no_bid" if obs_s[BID] <= 0 else
                      "acceptable" if obs_s[REL_BID] >= 0 else "unacceptable")  # net of fee
            buyer_counts[a_b] += 1
            seller_counts[bucket][a_s] += 1
            obs_b, _, term, trunc, _ = env.step_seller(a_s)
            done = term or trunc
    norm = lambda c: (c / max(c.sum(), 1)).round(3).tolist()
    out = {"buyer_bid_freq": norm(buyer_counts),
           "seller_action_freq": {k: norm(v) for k, v in seller_counts.items()},
           "seller_decisions": {k: int(v.sum()) for k, v in seller_counts.items()}}
    if broker is not None:
        out["broker_action_freq_by_bid_level"] = {
            BUYER_ACTIONS[lvl]: norm(broker_by_level[lvl]) for lvl in (1, 2, 3)}
        out["broker_decisions_by_bid_level"] = {
            BUYER_ACTIONS[lvl]: int(broker_by_level[lvl].sum()) for lvl in (1, 2, 3)}
    return out


def print_diagnosis(tag, d):
    print(f"\n--- {tag}: learned-policy behaviour ---")
    print("buyer bid freq   : " + "  ".join(f"{n}={f:.2f}" for n, f in zip(BUYER_ACTIONS, d["buyer_bid_freq"])))
    for k, freq in d["seller_action_freq"].items():
        print(f"seller | {k:12s}(n={d['seller_decisions'][k]:5d}): "
              + "  ".join(f"{n}={f:.2f}" for n, f in zip(SELLER_ACTIONS, freq)))
    for lvl, freq in d.get("broker_action_freq_by_bid_level", {}).items():
        print(f"broker | buyer bid {lvl:5s}(n={d['broker_decisions_by_bid_level'][lvl]:5d}): "
              + "  ".join(f"{n}={f:.2f}" for n, f in zip(BROKER_ACTIONS, freq)))


def load_rl_agents(config, obs_dim, seed):
    import torch
    cfg = with_overrides(config, seed=seed)
    agents = make_agents(cfg, obs_dim)
    ck, run = Path(cfg.checkpoint_dir), run_name(cfg)
    for role, ag in agents.items():
        ag.load_state_dict(torch.load(ck / f"{role}_dqn_{run}_seed{seed}.pt"))
    return agents


def print_table(results, with_broker_cols):
    head = f"{'matchup':40s}{'deal%':>7s}{'buyer R':>9s}{'seller R':>9s}"
    if with_broker_cols:
        head += f"{'broker R':>9s}{'blocked%':>9s}{'fee%':>6s}"
    head += f"{'price/val':>10s}{'rounds':>8s}"
    print(head)
    for name, runs in results.items():
        m = lambda k: np.nanmean([r[k] for r in runs])
        line = (f"{name:40s}{100*m('deal_rate'):7.1f}{m('buyer_reward'):+9.3f}"
                f"{m('seller_reward'):+9.3f}")
        if with_broker_cols:
            line += f"{m('broker_reward'):+9.3f}{100*m('blocked_frac'):9.1f}{100*m('fee_rate'):6.1f}"
        line += f"{m('price_ratio'):10.2f}{m('rounds'):8.1f}"
        print(line)


def main(seeds, n_episodes, run_diagnose=False, with_broker=False, pool_path="", use_mlp=True,
         use_latent=False, use_synth=False):
    # with a pool, evaluate on the held-out 'test' properties (agents trained on 'val')
    base = with_overrides(CONFIG, pool_path=pool_path, pool_split="test", use_mlp_estimate=use_mlp,
                          use_latent=use_latent, use_synth=use_synth)
    suffix = variant_suffix(base)
    cfg0 = with_overrides(base, use_broker=False)
    env0 = MedicalMarketEnv(cfg0)
    hb, hs, hk = HeuristicBuyer(), HeuristicSeller(), HeuristicBroker()

    results = {"heuristic_vs_heuristic": [evaluate_pair(env0, {"buyer": hb, "seller": hs}, n_episodes, config=cfg0)],
               "rl_vs_rl": [], "rl_buyer_vs_heuristic_seller": [], "heuristic_buyer_vs_rl_seller": []}
    diagnoses = {}
    for s in seeds:
        a = load_rl_agents(cfg0, env0.obs_dim, s)
        results["rl_vs_rl"].append(evaluate_pair(env0, a, n_episodes, config=cfg0))
        results["rl_buyer_vs_heuristic_seller"].append(
            evaluate_pair(env0, {"buyer": a["buyer"], "seller": hs}, n_episodes, config=cfg0))
        results["heuristic_buyer_vs_rl_seller"].append(
            evaluate_pair(env0, {"buyer": hb, "seller": a["seller"]}, n_episodes, config=cfg0))
        if run_diagnose:
            diagnoses[f"base_seed{s}"] = diagnose(env0, a, n_episodes)
    print("=== No broker ===")
    print_table(results, with_broker_cols=False)
    print(f"\n(mean over {len(seeds)} training seeds, {n_episodes} held-out episodes each)")
    print("\nrl_vs_rl per training seed (spread between seeds):")
    for s, r in zip(seeds, results["rl_vs_rl"]):
        print(f"  seed {s}: deal%={100*r['deal_rate']:5.1f}  buyer R={r['buyer_reward']:+.3f}  "
              f"seller R={r['seller_reward']:+.3f}  rounds={r['rounds']:.1f}  "
              f"withdraw%={100*r['withdraw_rate']:.1f}  expired%={100*r['expired_rate']:.1f}")

    results_b = {}
    if with_broker:
        cfg1 = with_overrides(base, use_broker=True)
        env1 = MedicalMarketEnv(cfg1)
        results_b = {"heuristic_all": [evaluate_pair(env1, {"buyer": hb, "seller": hs, "broker": hk}, n_episodes, config=cfg1)],
                     "rl_all": [], "rl_buyer_seller+heuristic_broker": [],
                     "heuristic_buyer_seller+rl_broker": []}
        for s in seeds:
            a = load_rl_agents(cfg1, env1.obs_dim, s)
            results_b["rl_all"].append(evaluate_pair(env1, a, n_episodes, config=cfg1))
            results_b["rl_buyer_seller+heuristic_broker"].append(
                evaluate_pair(env1, {"buyer": a["buyer"], "seller": a["seller"], "broker": hk}, n_episodes, config=cfg1))
            results_b["heuristic_buyer_seller+rl_broker"].append(
                evaluate_pair(env1, {"buyer": hb, "seller": hs, "broker": a["broker"]}, n_episodes, config=cfg1))
            if run_diagnose:
                diagnoses[f"broker_seed{s}"] = diagnose(env1, a, n_episodes)
        print("\n=== With broker ===")
        print_table(results_b, with_broker_cols=True)
        print("\nrl_all per training seed:")
        for s, r in zip(seeds, results_b["rl_all"]):
            print(f"  seed {s}: deal%={100*r['deal_rate']:5.1f}  buyer R={r['buyer_reward']:+.3f}  "
                  f"seller R={r['seller_reward']:+.3f}  broker R={r['broker_reward']:+.3f}  "
                  f"blocked%={100*r['blocked_frac']:.1f}  fee%={100*r['fee_rate']:.2f}  rounds={r['rounds']:.1f}")

    for tag, d in diagnoses.items():
        print_diagnosis(tag, d)

    out = Path(CONFIG.results_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"eval_summary{suffix}.json", "w") as f:
        json.dump({"no_broker": results, "broker": results_b, "diagnoses": diagnoses}, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[CONFIG.seed])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--broker", action="store_true", help="also evaluate the broker run")
    p.add_argument("--pool", default="", help="property pool (.npz): evaluate on its held-out test rows")
    p.add_argument("--no-mlp", action="store_true", help="evaluate the no-W2 ablation run")
    p.add_argument("--ae", action="store_true", help="evaluate the run trained with the W4 latent")
    p.add_argument("--synth", action="store_true", help="evaluate the run trained with W5 synthetic data")
    a = p.parse_args()
    main(a.seeds, a.episodes, a.diagnose, a.broker, a.pool, not a.no_mlp, a.ae, a.synth)