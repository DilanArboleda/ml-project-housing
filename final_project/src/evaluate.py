"""
Greedy evaluation on held-out scenarios (seeds disjoint from training seeds),
plus comparative W1/W5 ablations and 6-regime failure analysis.

Training seeds are config.seed + episode (small integers); evaluation seeds start
at EVAL_SEED0, so there is no overlap.

Matchups without a broker (run 'base'):
    heuristic vs heuristic, RL vs RL, RL buyer vs heuristic seller,
    heuristic buyer vs RL seller (plus W1 Markup 1.20x and CMA baselines).
Matchups with a broker (run 'broker', needs --broker):
    all heuristic, all RL, RL buyer+seller with heuristic broker (isolates the
    learned broker), heuristic buyer+seller with RL broker.

Usage:
    python -m src.evaluate --seeds 42 43 44 --diagnose
    python -m src.evaluate --seeds 42 43 44 --diagnose --broker
    python -m src.evaluate --seeds 42 43 44 --diagnose --broker --pool data/property_pool.npz
    python -m src.evaluate --seeds 42 43 44 --diagnose --broker --full
    python -m src.evaluate --seeds 42 43 44 --broker --pool data/property_pool.npz --ae
    python -m src.evaluate --seeds 42 43 44 --broker --pool data/property_pool.npz --synth

The --ablations and --failure-analysis suites use the separate synthetic medical
GAN environment, not the Ames feature-space GAN. They may train missing policies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from src.agents.heuristic import (
    CMABuyer,
    FixedBroker,
    FixedBuyer,
    HeuristicBroker,
    HeuristicBuyer,
    HeuristicSeller,
    Markup120Seller,
    get_heuristic_suite,
)
from src.agents.property_gan import GANMarketEnv, load_or_train_property_gan
from src.environment.market_env import MedicalMarketEnv
from src.train import make_agents, play_episode, run_name, variant_suffix, with_overrides
from src.utils.config import CONFIG

EVAL_SEED0 = 1_000_000
BID, LISTING, PRIVATE, REL_BID = 8, 9, 11, 12   # observation indices
SELLER_ACTIONS = ("hold", "accept", "concede", "withdraw")
BUYER_ACTIONS = ("pass", "65%L", "75%L", "85%L")
BROKER_ACTIONS = ("withhold", "fee2%", "fee4%", "fee6%")


class TightSurplusMarketEnv(GANMarketEnv):
    """Stress environment where seller reservation approaches true value (zero/negative surplus)."""

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.reservation_price = self.true_value * float(self.rng.uniform(0.90, 1.06))
        self.listing_price = self.true_value * float(self.rng.uniform(1.10, 1.35))
        return self.buyer_obs(), info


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


def evaluate_pair_detailed(env, agents, n_episodes=300, seed0=EVAL_SEED0, config=CONFIG) -> Dict[str, float]:
    """Track cumulative episode welfare and negative rewards among completed deals.

    Legacy keys winners_curse_rate and seller_loss_rate include negotiation
    costs; they are not isolated transaction-surplus measures.
    """
    rows = [play_episode(env, agents, seed=seed0 + i, train=False, config=config)
            for i in range(n_episodes)]
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    deal = col("deal")
    deal_mask = deal > 0.5
    rb = col("buyer_reward")
    rs = col("seller_reward")
    rk = col("broker_reward")
    welfare = rb + rs + rk

    winners_curse = float(np.mean(rb[deal_mask] < 0.0)) if deal_mask.any() else 0.0
    seller_loss = float(np.mean(rs[deal_mask] < 0.0)) if deal_mask.any() else 0.0

    return {
        "deal_rate": float(deal.mean()),
        "buyer_reward": float(rb.mean()),
        "seller_reward": float(rs.mean()),
        "broker_reward": float(rk.mean()),
        "social_welfare": float(welfare.mean()),
        "price_ratio": float(np.nanmean(col("price_ratio"))) if deal.any() else float("nan"),
        "fee_rate": float(np.nanmean(col("commission_rate"))) if deal.any() else float("nan"),
        "blocked_frac": float(col("blocked_frac").mean()),
        "rounds": float(col("rounds").mean()),
        "withdraw_rate": float(col("withdrew").mean()),
        "expired_rate": float(col("expired").mean()),
        "winners_curse_rate": winners_curse,
        "seller_loss_rate": seller_loss,
    }


def diagnose(env, agents, n_episodes=500, seed0=EVAL_SEED0):
    """
    What do the learned policies actually do?
    Seller decisions are split by whether the standing bid covers its reservation
    price ("acceptable"). The diagnostic records actions in each category;
    it does not assume that holding or conceding is always optimal. With a broker, its action is tabulated per buyer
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


def load_rl_agents(config, obs_dim, seed, run_override: Optional[str] = None):
    cfg = with_overrides(config, seed=seed)
    agents = make_agents(cfg, obs_dim)
    ck = Path(cfg.checkpoint_dir)
    run = run_override or run_name(cfg)
    for role, ag in agents.items():
        ag.load_state_dict(torch.load(ck / f"{role}_dqn_{run}_seed{seed}.pt", map_location="cpu", weights_only=False))
    return agents


def ensure_gan_rl_agents(
    config,
    property_pool: np.ndarray,
    seed: int,
    n_episodes: int = 1500,
    force_retrain: bool = False,
):
    """
    Load or train DQN agents directly inside GANMarketEnv (synthetic medical properties)
    to benchmark With-GAN vs Without-GAN (Uniform) in controlled ablations.
    """
    cfg = with_overrides(config, seed=seed, use_broker=True, n_episodes=n_episodes)
    env = GANMarketEnv(cfg, property_pool=property_pool)
    ck = Path(cfg.checkpoint_dir)
    ck.mkdir(parents=True, exist_ok=True)
    run = "gan_broker"

    expected = [ck / f"{role}_dqn_{run}_seed{seed}.pt" for role in ("buyer", "seller", "broker")]
    if all(p.exists() for p in expected) and not force_retrain:
        return load_rl_agents(cfg, env.obs_dim, seed, run_override=run)

    print(f"[GAN-Train] Training DQN agents on WGAN-GP synthetic properties (seed={seed}, episodes={n_episodes})...")
    agents = make_agents(cfg, env.obs_dim)
    for ep in range(1, n_episodes + 1):
        play_episode(env, agents, seed=seed + 5000 + ep, train=True, config=cfg)
    for role, ag in agents.items():
        torch.save(ag.state_dict(), ck / f"{role}_dqn_{run}_seed{seed}.pt")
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


def _aggregate_runs(runs: List[Dict[str, float]]) -> Dict[str, float]:
    keys = list(runs[0].keys())
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if not np.isnan(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
        out[f"{k}_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
    return out


def run_dl_ablation(seeds: List[int], pool_path: str = "", n_episodes: int = 300) -> Optional[Dict[str, float]]:
    """Keep Ames W2/W4 comparisons separate from the medical GAN ablation matrix.

    The implemented W4 encoder is src.models.autoencoder. Its policies are
    evaluated using --pool and --ae; W2 is compared using --no-mlp.
    The medical GAN suite uses a different property representation.
    """
    print("[Ablation W2/W4] Evaluate Ames checkpoints separately with --pool, --ae, and --no-mlp.")
    return None


def run_ablations(seeds: List[int], n_episodes: int = 300, pool_path: str = "") -> Dict[str, Dict[str, float]]:
    """
    Controlled ablation matrix on held-out medical properties (WGAN-GP pool).
    Compares: RL+GAN+Broker vs No-GAN (uniform-trained), No-Broker, and No-RL (W1 rules).
    """
    wgan, _, _ = load_or_train_property_gan(seed=42)
    heldout_pool = wgan.sample(3000, mode="balanced", seed=999_001)
    train_gan_pool = wgan.sample(4000, mode="balanced", seed=777_001)

    cfg_broker = with_overrides(CONFIG, use_broker=True)
    cfg_nobroker = with_overrides(CONFIG, use_broker=False)

    env_broker = GANMarketEnv(cfg_broker, property_pool=heldout_pool)
    env_nobroker = GANMarketEnv(cfg_nobroker, property_pool=heldout_pool)

    buckets: Dict[str, List[Dict[str, float]]] = {
        "rl_gan_broker": [],
        "ablation_no_gan_uniform": [],
        "ablation_no_broker": [],
        "ablation_no_rl_w1_standard": [],
        "ablation_no_rl_w1_markup120": [],
        "ablation_no_rl_w1_cma": [],
    }

    for s in seeds:
        gan_agents = ensure_gan_rl_agents(CONFIG, train_gan_pool, seed=s, n_episodes=1500)
        unif_broker_agents = load_rl_agents(cfg_broker, env_broker.obs_dim, s)
        unif_base_agents = load_rl_agents(cfg_nobroker, env_nobroker.obs_dim, s)

        buckets["rl_gan_broker"].append(
            evaluate_pair_detailed(env_broker, gan_agents, n_episodes, seed0=EVAL_SEED0 + 10_000, config=cfg_broker)
        )
        buckets["ablation_no_gan_uniform"].append(
            evaluate_pair_detailed(env_broker, unif_broker_agents, n_episodes, seed0=EVAL_SEED0 + 10_000, config=cfg_broker)
        )
        buckets["ablation_no_broker"].append(
            evaluate_pair_detailed(env_nobroker, unif_base_agents, n_episodes, seed0=EVAL_SEED0 + 10_000, config=cfg_nobroker)
        )

    buckets["ablation_no_rl_w1_standard"].append(
        evaluate_pair_detailed(env_broker, get_heuristic_suite("standard", use_broker=True), n_episodes, seed0=EVAL_SEED0 + 10_000, config=cfg_broker)
    )
    buckets["ablation_no_rl_w1_markup120"].append(
        evaluate_pair_detailed(env_broker, get_heuristic_suite("markup_120", use_broker=True), n_episodes, seed0=EVAL_SEED0 + 10_000, config=cfg_broker)
    )
    buckets["ablation_no_rl_w1_cma"].append(
        evaluate_pair_detailed(env_broker, get_heuristic_suite("cma_adaptive", use_broker=True), n_episodes, seed0=EVAL_SEED0 + 10_000, config=cfg_broker)
    )

    summary = {name: _aggregate_runs(runs) for name, runs in buckets.items()}
    dl_res = run_dl_ablation(seeds, pool_path=pool_path, n_episodes=n_episodes)
    if dl_res is not None:
        summary["ablation_with_dl_real"] = dl_res
    return summary


def run_failure_analysis(seeds: List[int], n_episodes: int = 300) -> Dict[str, object]:
    """
    Evaluate where RL and heuristic agents break down across 6 failure regimes:
      1. realistic_baseline       : balanced WGAN-GP medical manifold
      2. low_compliance_trap      : compliance c < 0.70 (remediation cost trap)
      3. zero_negative_surplus    : tight reservation U(0.90, 1.06)*true_value
      4. high_noise_adverse_sel   : buyer valuation noise sigma = 0.25
      5. adversarial_tail_wgan    : extreme out-of-distribution tail properties
      6. broker_6pct_squeeze      : high 6% commission + Markup 1.2x seller squeeze
    """
    wgan, _, _ = load_or_train_property_gan(seed=42)
    pool_bal = wgan.sample(2000, mode="balanced", seed=8801)
    pool_lowc = wgan.sample(1000, mode="low_compliance", seed=8802)
    pool_tail = wgan.sample(1000, mode="adversarial_tail", seed=8803)
    pool_train = wgan.sample(4000, mode="balanced", seed=777_001)

    cfg_b = with_overrides(CONFIG, use_broker=True)
    cfg_0 = with_overrides(CONFIG, use_broker=False)
    cfg_noise = with_overrides(CONFIG, use_broker=True, buyer_value_noise=0.25)

    scenarios = {
        "1_realistic_baseline": (GANMarketEnv(cfg_b, pool_bal), cfg_b),
        "2_low_compliance_trap": (GANMarketEnv(cfg_b, pool_lowc), cfg_b),
        "3_zero_negative_surplus": (TightSurplusMarketEnv(cfg_b, pool_bal), cfg_b),
        "4_high_noise_adverse_selection": (GANMarketEnv(cfg_noise, pool_bal), cfg_noise),
        "5_adversarial_tail_wgan": (GANMarketEnv(cfg_b, pool_tail), cfg_b),
        "6_broker_6pct_squeeze": (GANMarketEnv(cfg_b, pool_bal), cfg_b),
    }

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sc_name, (env, sc_cfg) in scenarios.items():
        rl_unif_runs, rl_gan_runs, rl_base_runs = [], [], []
        env_base = (
            TightSurplusMarketEnv(cfg_0, env.property_pool)
            if isinstance(env, TightSurplusMarketEnv)
            else GANMarketEnv(cfg_0, env.property_pool)
        )

        for s in seeds:
            a_unif = load_rl_agents(cfg_b, env.obs_dim, s)
            a_gan = ensure_gan_rl_agents(CONFIG, pool_train, seed=s, n_episodes=1500)
            a_base = load_rl_agents(cfg_0, env_base.obs_dim, s)

            if sc_name == "6_broker_6pct_squeeze":
                squeeze_unif = {"buyer": a_unif["buyer"], "broker": FixedBroker(3), "seller": Markup120Seller(1.20, False)}
                squeeze_gan = {"buyer": a_gan["buyer"], "broker": FixedBroker(3), "seller": Markup120Seller(1.20, False)}
                rl_unif_runs.append(evaluate_pair_detailed(env, squeeze_unif, n_episodes, seed0=EVAL_SEED0 + 50_000, config=sc_cfg))
                rl_gan_runs.append(evaluate_pair_detailed(env, squeeze_gan, n_episodes, seed0=EVAL_SEED0 + 50_000, config=sc_cfg))
            else:
                rl_unif_runs.append(evaluate_pair_detailed(env, a_unif, n_episodes, seed0=EVAL_SEED0 + 50_000, config=sc_cfg))
                rl_gan_runs.append(evaluate_pair_detailed(env, a_gan, n_episodes, seed0=EVAL_SEED0 + 50_000, config=sc_cfg))

            rl_base_runs.append(evaluate_pair_detailed(env_base, a_base, n_episodes, seed0=EVAL_SEED0 + 50_000, config=cfg_0))

        heur_std = evaluate_pair_detailed(
            env, get_heuristic_suite("standard", use_broker=True), n_episodes, seed0=EVAL_SEED0 + 50_000, config=sc_cfg
        )
        heur_cma = evaluate_pair_detailed(
            env, get_heuristic_suite("cma_adaptive", use_broker=True), n_episodes, seed0=EVAL_SEED0 + 50_000, config=sc_cfg
        )

        results[sc_name] = {
            "rl_uniform_broker": _aggregate_runs(rl_unif_runs),
            "rl_gan_broker": _aggregate_runs(rl_gan_runs),
            "rl_base_nobroker": _aggregate_runs(rl_base_runs),
            "heuristic_standard": heur_std,
            "heuristic_cma": heur_cma,
        }

    return results


def main(
    seeds,
    n_episodes,
    run_diagnose=False,
    with_broker=False,
    pool_path="",
    use_mlp=True,
    use_latent=False,
    use_synth=False,
    *,
    run_abl=False,
    run_fail=False,
    output_dir=None,
):
    # with a pool, evaluate on the held-out 'test' properties (agents trained on 'val')
    if (use_latent or use_synth) and not pool_path:
        raise ValueError("--ae and --synth require --pool.")
    if n_episodes <= 0 or not seeds:
        raise ValueError("Evaluation requires positive episodes and at least one seed.")
    base = with_overrides(
        CONFIG, pool_path=pool_path, pool_split="test",
        use_mlp_estimate=use_mlp, use_latent=use_latent, use_synth=use_synth,
    )
    suffix = variant_suffix(base)
    cfg0 = with_overrides(base, use_broker=False)
    env0 = MedicalMarketEnv(cfg0)
    hb, hs, hk = HeuristicBuyer(), HeuristicSeller(), HeuristicBroker()
    m120_s = Markup120Seller(1.20, concede_late=False)
    cma_b = CMABuyer()

    results = {
        "heuristic_vs_heuristic": [evaluate_pair(env0, {"buyer": hb, "seller": hs}, n_episodes, config=cfg0)],
        "heuristic_markup120": [evaluate_pair(env0, {"buyer": FixedBuyer(2), "seller": m120_s}, n_episodes, config=cfg0)],
        "heuristic_cma": [evaluate_pair(env0, {"buyer": cma_b, "seller": hs}, n_episodes, config=cfg0)],
        "rl_vs_rl": [],
        "rl_buyer_vs_heuristic_seller": [],
        "heuristic_buyer_vs_rl_seller": [],
    }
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
        results_b = {
            "heuristic_all": [evaluate_pair(env1, {"buyer": hb, "seller": hs, "broker": hk}, n_episodes, config=cfg1)],
            "heuristic_markup120_all": [evaluate_pair(env1, {"buyer": FixedBuyer(2), "seller": m120_s, "broker": hk}, n_episodes, config=cfg1)],
            "rl_all": [],
            "rl_buyer_seller+heuristic_broker": [],
            "heuristic_buyer_seller+rl_broker": [],
        }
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

    out = Path(output_dir) if output_dir is not None else Path(CONFIG.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"eval_summary{suffix}.json", "w") as f:
        json.dump({"no_broker": results, "broker": results_b, "diagnoses": diagnoses}, f, indent=2)

    miguel_report = {}
    if run_abl:
        print("\n=== Controlled Ablation Study (Realistic Medical Manifold) ===")
        abl = run_ablations(seeds, n_episodes=min(n_episodes, 300), pool_path=pool_path)
        miguel_report["ablations"] = abl
        print(f"{'Configuration':34s} {'Deal%':>7s} {'Welfare':>9s} {'BuyerR':>8s} {'SellerR':>8s} {'BrokerR':>8s} {'WinCurse%':>10s}")
        for k, v in abl.items():
            print(
                f"{k:34s} {100*v['deal_rate']:7.1f} {v['social_welfare']:+9.3f} "
                f"{v['buyer_reward']:+8.3f} {v['seller_reward']:+8.3f} {v['broker_reward']:+8.3f} "
                f"{100*v['winners_curse_rate']:10.1f}"
            )

    if run_fail:
        print("\n=== Failure Analysis Across 6 Adversarial / Stress Scenarios ===")
        fail = run_failure_analysis(seeds, n_episodes=min(n_episodes, 300))
        miguel_report["failure_analysis"] = fail
        for sc, models in fail.items():
            print(f"\n[{sc}]")
            print(f"  {'Policy':24s} {'Deal%':>7s} {'BuyerR':>8s} {'SellerR':>8s} {'Welfare':>8s} {'WinCurse%':>10s} {'Expired%':>9s}")
            for mname, mv in models.items():
                print(
                    f"  {mname:24s} {100*mv['deal_rate']:7.1f} {mv['buyer_reward']:+8.3f} "
                    f"{mv['seller_reward']:+8.3f} {mv['social_welfare']:+8.3f} "
                    f"{100*mv['winners_curse_rate']:10.1f} {100*mv['expired_rate']:9.1f}"
                )

    if miguel_report:
        with open(out / "miguel_evaluation_report.json", "w") as f:
            json.dump(miguel_report, f, indent=2)
        print(f"\nSaved detailed ablation & failure analysis to {out / 'miguel_evaluation_report.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[CONFIG.seed])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--broker", action="store_true", help="also evaluate the broker run")
    p.add_argument("--pool", default="", help="property pool (.npz): evaluate on its held-out test rows")
    p.add_argument("--no-mlp", action="store_true", help="evaluate the no-W2 ablation run")
    p.add_argument("--ablations", action="store_true", help="run controlled ablation suite")
    p.add_argument("--failure-analysis", action="store_true", help="run 6-regime failure analysis")
    p.add_argument("--full", action="store_true", help="run all benchmarks, ablations & failure analysis")
    p.add_argument("--ae", action="store_true", help="evaluate the run trained with W4 latent codes")
    p.add_argument("--synth", action="store_true", help="evaluate the run trained with W5 synthetic Ames data")
    p.add_argument("--output-dir", default=None, help="write evaluation reports to a separate directory")
    a = p.parse_args()
    main(
        a.seeds,
        a.episodes,
        a.diagnose,
        a.broker,
        a.pool,
        not a.no_mlp,
        use_latent=a.ae,
        use_synth=a.synth,
        output_dir=a.output_dir,
        run_abl=a.ablations or a.full,
        run_fail=a.failure_analysis or a.full,
    )
