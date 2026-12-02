"""
Multi-Agent Analysis Suite: Game Theory (Nash & Pareto), Emergent Behavior, & Robustness.

Author / Owner (Group 1 Split): Miguel Alejandro Chavez Porras (20212020033)
Team Group 1:
- Chavez Porras Miguel Alejandro (20212020033)
- Guerrero Ordonez Luisa Fernanda (20212020099)
- Arboleda Zambrano Dilan Stive (20212020105)

Usage:
    python -m src.multi_agent_analysis --seeds 42 43 44 --episodes 250
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.agents.heuristic import (
    CMABuyer,
    FixedBroker,
    FixedBuyer,
    HeuristicSeller,
    Markup120Seller,
)
from src.agents.property_gan import GANMarketEnv, load_or_train_property_gan
from src.evaluate import (
    EVAL_SEED0,
    ensure_gan_rl_agents,
    evaluate_pair_detailed,
    load_rl_agents,
)
from src.train import with_overrides
from src.utils.config import CONFIG


def _solve_mixed_nash_fictitious_play(
    u_row: np.ndarray,
    u_col: np.ndarray,
    iters: int = 10_000,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Approximate mixed-strategy Nash Equilibrium via empirical Fictitious Play
    on bimatrix (u_row, u_col). Returns (p_row, p_col, val_row, val_col, max_regret).
    """
    m, n = u_row.shape
    c_row = np.ones(m, dtype=float)
    c_col = np.ones(n, dtype=float)

    for _ in range(iters):
        q = c_col / c_col.sum()
        p = c_row / c_row.sum()
        br_row = int(np.argmax(u_row @ q))
        br_col = int(np.argmax(p @ u_col))
        c_row[br_row] += 1.0
        c_col[br_col] += 1.0

    p = c_row / c_row.sum()
    q = c_col / c_col.sum()
    val_r = float(p @ u_row @ q)
    val_c = float(p @ u_col @ q)
    regret_r = float(np.max(u_row @ q) - val_r)
    regret_c = float(np.max(p @ u_col) - val_c)
    return p, q, val_r, val_c, max(regret_r, regret_c)


def compute_game_theory_analysis(
    seeds: List[int],
    n_episodes: int = 250,
) -> Dict[str, object]:
    """
    Construct empirical normal-form payoff matrices and solve:
      - Pure & Mixed Nash Equilibria + epsilon-Nash regret
      - Pareto Frontier & Social Welfare Optimum
      - Price of Anarchy (PoA) under strategic/selfish behavior
      - Triadic Broker Commission & Collusion Game
    """
    wgan, _, _ = load_or_train_property_gan(seed=42)
    eval_pool = wgan.sample(3000, mode="balanced", seed=999_001)

    cfg0 = with_overrides(CONFIG, use_broker=False)
    env0 = GANMarketEnv(cfg0, property_pool=eval_pool)

    # Use representative RL agents (averaged over seeds for empirical payoff)
    rl_base_list = [load_rl_agents(cfg0, env0.obs_dim, s) for s in seeds]

    buyer_names = ["Fixed_65L", "Fixed_75L", "Fixed_85L", "CMA_W6", "DQN_RL"]
    seller_names = ["Reserve_Rule", "Markup120_Strict", "Markup120_Concede", "DQN_RL"]

    def get_buyer(name: str, seed_idx: int):
        if name == "Fixed_65L":
            return FixedBuyer(1)
        if name == "Fixed_75L":
            return FixedBuyer(2)
        if name == "Fixed_85L":
            return FixedBuyer(3)
        if name == "CMA_W6":
            return CMABuyer()
        return rl_base_list[seed_idx]["buyer"]

    def get_seller(name: str, seed_idx: int):
        if name == "Reserve_Rule":
            return HeuristicSeller()
        if name == "Markup120_Strict":
            return Markup120Seller(1.20, concede_late=False)
        if name == "Markup120_Concede":
            return Markup120Seller(1.20, concede_late=True)
        return rl_base_list[seed_idx]["seller"]

    m, n = len(buyer_names), len(seller_names)
    u_buyer = np.zeros((m, n), dtype=float)
    u_seller = np.zeros((m, n), dtype=float)
    deal_mat = np.zeros((m, n), dtype=float)

    for i, bname in enumerate(buyer_names):
        for j, sname in enumerate(seller_names):
            uses_rl = (bname == "DQN_RL") or (sname == "DQN_RL")
            idx_list = range(len(seeds)) if uses_rl else [0]
            runs = [
                evaluate_pair_detailed(
                    env0,
                    {"buyer": get_buyer(bname, k), "seller": get_seller(sname, k)},
                    n_episodes=n_episodes,
                    seed0=EVAL_SEED0 + 20_000,
                    config=cfg0,
                )
                for k in idx_list
            ]
            u_buyer[i, j] = float(np.mean([r["buyer_reward"] for r in runs]))
            u_seller[i, j] = float(np.mean([r["seller_reward"] for r in runs]))
            deal_mat[i, j] = float(np.mean([r["deal_rate"] for r in runs]))

    welfare = u_buyer + u_seller

    # Pure Nash Equilibria & epsilon-Nash regret per cell
    pure_nash = []
    regret_matrix = np.zeros((m, n), dtype=float)
    for i in range(m):
        for j in range(n):
            reg_b = float(np.max(u_buyer[:, j]) - u_buyer[i, j])
            reg_s = float(np.max(u_seller[i, :]) - u_seller[i, j])
            reg = max(reg_b, reg_s)
            regret_matrix[i, j] = reg
            if reg <= 1e-9:
                pure_nash.append({
                    "buyer": buyer_names[i],
                    "seller": seller_names[j],
                    "buyer_payoff": float(u_buyer[i, j]),
                    "seller_payoff": float(u_seller[i, j]),
                    "social_welfare": float(welfare[i, j]),
                })

    # Pareto Frontier (non-dominated outcomes in (u_buyer, u_seller))
    pareto_frontier = []
    for i in range(m):
        for j in range(n):
            dominated = False
            for i2 in range(m):
                for j2 in range(n):
                    if (
                        u_buyer[i2, j2] >= u_buyer[i, j]
                        and u_seller[i2, j2] >= u_seller[i, j]
                        and (u_buyer[i2, j2] > u_buyer[i, j] or u_seller[i2, j2] > u_seller[i, j])
                    ):
                        dominated = True
                        break
                if dominated:
                    break
            if not dominated:
                pareto_frontier.append({
                    "buyer": buyer_names[i],
                    "seller": seller_names[j],
                    "buyer_payoff": float(u_buyer[i, j]),
                    "seller_payoff": float(u_seller[i, j]),
                    "social_welfare": float(welfare[i, j]),
                    "deal_rate": float(deal_mat[i, j]),
                })

    # Mixed Nash Equilibrium
    p_mix, q_mix, mix_ub, mix_us, mix_regret = _solve_mixed_nash_fictitious_play(u_buyer, u_seller)

    # Price of Anarchy (using shifted positive utilities: surplus over worst-case expiry baseline)
    # Shift by minimum payoff + 0.01 so ratio is well-defined on positive surplus scale
    opt_idx = np.unravel_index(np.argmax(welfare), welfare.shape)
    opt_welfare = float(welfare[opt_idx])
    rl_welfare = float(welfare[-1, -1])

    # Positive surplus shift relative to no-trade floor (-0.45)
    shift = 0.45
    poa_pure_worst = None
    if pure_nash:
        worst_nash_w = min(x["social_welfare"] for x in pure_nash)
        poa_pure_worst = float((opt_welfare + shift) / max(worst_nash_w + shift, 1e-6))
    poa_rl = float((opt_welfare + shift) / max(rl_welfare + shift, 1e-6))

    # Triadic Broker Commission Game (evaluating Broker impact on joint surplus)
    cfg1 = with_overrides(CONFIG, use_broker=True)
    env1 = GANMarketEnv(cfg1, property_pool=eval_pool)
    train_pool = wgan.sample(4000, mode="balanced", seed=777_001)
    rl_gan_list = [ensure_gan_rl_agents(CONFIG, train_pool, seed=s, n_episodes=1500) for s in seeds]

    broker_game = {}
    for b_label, broker_fn in [
        ("Fixed_Fee_2pct", lambda k: FixedBroker(1)),
        ("Fixed_Fee_4pct", lambda k: FixedBroker(2)),
        ("Fixed_Fee_6pct", lambda k: FixedBroker(3)),
        ("DQN_RL_Broker", lambda k: rl_gan_list[k]["broker"]),
    ]:
        runs = [
            evaluate_pair_detailed(
                env1,
                {
                    "buyer": rl_gan_list[k]["buyer"],
                    "seller": rl_gan_list[k]["seller"],
                    "broker": broker_fn(k),
                },
                n_episodes=n_episodes,
                seed0=EVAL_SEED0 + 25_000,
                config=cfg1,
            )
            for k in range(len(seeds))
        ]
        broker_game[b_label] = {
            k_metric: float(np.nanmean([r[k_metric] for r in runs]))
            for k_metric in runs[0].keys()
        }

    return {
        "buyer_strategies": buyer_names,
        "seller_strategies": seller_names,
        "u_buyer": u_buyer.round(5).tolist(),
        "u_seller": u_seller.round(5).tolist(),
        "social_welfare": welfare.round(5).tolist(),
        "deal_rate_matrix": deal_mat.round(4).tolist(),
        "regret_matrix": regret_matrix.round(5).tolist(),
        "rl_vs_rl_epsilon_nash_regret": float(regret_matrix[-1, -1]),
        "pure_nash_equilibria": pure_nash,
        "mixed_nash_equilibrium": {
            "buyer_probs": {name: float(round(p, 4)) for name, p in zip(buyer_names, p_mix)},
            "seller_probs": {name: float(round(q, 4)) for name, q in zip(seller_names, q_mix)},
            "expected_buyer_payoff": mix_ub,
            "expected_seller_payoff": mix_us,
            "expected_welfare": float(mix_ub + mix_us),
            "approximation_regret": mix_regret,
        },
        "pareto_frontier": pareto_frontier,
        "social_optimum": {
            "buyer": buyer_names[int(opt_idx[0])],
            "seller": seller_names[int(opt_idx[1])],
            "welfare": opt_welfare,
        },
        "price_of_anarchy_shifted": {
            "shift_baseline": -shift,
            "poa_worst_pure_nash": poa_pure_worst,
            "poa_rl_self_play": poa_rl,
        },
        "triadic_broker_game": broker_game,
    }


def compute_emergent_behavior_analysis(seeds: List[int]) -> Dict[str, object]:
    """
    Analyze longitudinal training trajectories (train_log_*.json) to quantify:
      - Price bubbles & crashes (rolling price/value volatility & extremes)
      - Deal-rate & negotiation speed phase transitions
      - Broker-seller implicit collusion / selective bid withholding
    """
    res_dir = Path(CONFIG.results_dir)
    phases = [(0, 500), (500, 1000), (1000, 1500), (1500, 2000)]
    phase_names = ["1_exploration_1_500", "2_adjustment_501_1000", "3_convergence_1001_1500", "4_equilibrium_1501_2000"]

    summary: Dict[str, object] = {}
    for run in ("base", "broker"):
        logs = []
        for s in seeds:
            p = res_dir / f"train_log_{run}_seed{s}.json"
            if p.exists():
                with open(p, "r") as f:
                    logs.append(json.load(f))
        if not logs:
            continue

        phase_stats = {}
        for pname, (lo, hi) in zip(phase_names, phases):
            vals_deal, vals_br, vals_sr, vals_kr, vals_rnd, vals_blk, vals_fee = [], [], [], [], [], [], []
            bubble_peaks, crash_troughs, price_stds = [], [], []
            for lg in logs:
                vals_deal.append(np.mean(lg["deal"][lo:hi]))
                vals_br.append(np.mean(lg["buyer_reward"][lo:hi]))
                vals_sr.append(np.mean(lg["seller_reward"][lo:hi]))
                vals_kr.append(np.mean(lg["broker_reward"][lo:hi]))
                vals_rnd.append(np.mean(lg["rounds"][lo:hi]))
                vals_blk.append(np.mean(lg["blocked_frac"][lo:hi]))
                fees = [x for x in lg["commission_rate"][lo:hi] if x is not None]
                if fees:
                    vals_fee.append(np.mean(fees))
                pratios = [x for x in lg["price_ratio"][lo:hi] if x is not None]
                if len(pratios) >= 20:
                    # 25-deal moving average to identify rational bubbles & crashes
                    kernel = np.ones(25) / 25.0
                    ma = np.convolve(pratios, kernel, mode="valid")
                    bubble_peaks.append(float(np.max(ma)))
                    crash_troughs.append(float(np.min(ma)))
                    price_stds.append(float(np.std(pratios)))

            phase_stats[pname] = {
                "deal_rate_mean": float(np.mean(vals_deal)),
                "deal_rate_std": float(np.std(vals_deal)),
                "buyer_reward_mean": float(np.mean(vals_br)),
                "seller_reward_mean": float(np.mean(vals_sr)),
                "broker_reward_mean": float(np.mean(vals_kr)),
                "rounds_mean": float(np.mean(vals_rnd)),
                "blocked_frac_mean": float(np.mean(vals_blk)),
                "commission_rate_mean": float(np.mean(vals_fee)) if vals_fee else 0.0,
                "price_ratio_bubble_peak": float(np.mean(bubble_peaks)) if bubble_peaks else float("nan"),
                "price_ratio_crash_trough": float(np.mean(crash_troughs)) if crash_troughs else float("nan"),
                "price_ratio_volatility": float(np.mean(price_stds)) if price_stds else float("nan"),
            }
        summary[run] = phase_stats

    # Pull broker withholding asymmetry from eval_summary diagnoses if present
    eval_path = res_dir / "eval_summary.json"
    if eval_path.exists():
        with open(eval_path, "r") as f:
            ev = json.load(f)
        diag = ev.get("diagnoses", {})
        withhold_by_level = {"65%L": [], "75%L": [], "85%L": []}
        fee6_by_level = {"65%L": [], "75%L": [], "85%L": []}
        for s in seeds:
            d = diag.get(f"broker_seed{s}", {}).get("broker_action_freq_by_bid_level", {})
            for lvl in withhold_by_level:
                if lvl in d:
                    withhold_by_level[lvl].append(d[lvl][0])
                    fee6_by_level[lvl].append(d[lvl][3])
        summary["broker_collusion_diagnostics"] = {
            lvl: {
                "withhold_prob_mean": float(np.mean(withhold_by_level[lvl])) if withhold_by_level[lvl] else 0.0,
                "fee6pct_prob_mean": float(np.mean(fee6_by_level[lvl])) if fee6_by_level[lvl] else 0.0,
            }
            for lvl in withhold_by_level
        }

    return summary


def compute_robustness_analysis(
    seeds: List[int],
    n_episodes: int = 200,
) -> Dict[str, object]:
    """
    Sweep robustness across:
      1. Buyer Valuation Noise sigma in {0.02, 0.05, 0.10, 0.15, 0.25}
      2. Regulatory Compliance Threshold in {0.50, 0.60, 0.70, 0.80, 0.90}
      3. Cross-Distribution Transfer: Uniform-trained vs WGAN-GP-trained RL
    """
    wgan, _, _ = load_or_train_property_gan(seed=42)
    eval_pool = wgan.sample(3000, mode="balanced", seed=999_001)
    train_pool = wgan.sample(4000, mode="balanced", seed=777_001)

    cfg_b = with_overrides(CONFIG, use_broker=True)
    obs_dim = GANMarketEnv(cfg_b, eval_pool).obs_dim
    unif_agents = [load_rl_agents(cfg_b, obs_dim, s) for s in seeds]
    gan_agents = [ensure_gan_rl_agents(CONFIG, train_pool, seed=s, n_episodes=1500) for s in seeds]

    # 1. Noise sweep
    noise_sweep = {}
    for sigma in (0.02, 0.05, 0.10, 0.15, 0.25):
        cfg_n = with_overrides(CONFIG, use_broker=True, buyer_value_noise=sigma)
        env_n = GANMarketEnv(cfg_n, eval_pool)
        r_gan = [evaluate_pair_detailed(env_n, ag, n_episodes, EVAL_SEED0 + 30_000, cfg_n) for ag in gan_agents]
        r_unif = [evaluate_pair_detailed(env_n, ag, n_episodes, EVAL_SEED0 + 30_000, cfg_n) for ag in unif_agents]
        r_cma = evaluate_pair_detailed(
            env_n, {"buyer": CMABuyer(), "seller": HeuristicSeller(), "broker": FixedBroker(1)},
            n_episodes, EVAL_SEED0 + 30_000, cfg_n
        )
        noise_sweep[str(sigma)] = {
            "rl_gan_deal_rate": float(np.mean([r["deal_rate"] for r in r_gan])),
            "rl_gan_welfare": float(np.mean([r["social_welfare"] for r in r_gan])),
            "rl_gan_winners_curse": float(np.mean([r["winners_curse_rate"] for r in r_gan])),
            "rl_unif_deal_rate": float(np.mean([r["deal_rate"] for r in r_unif])),
            "rl_unif_welfare": float(np.mean([r["social_welfare"] for r in r_unif])),
            "cma_deal_rate": r_cma["deal_rate"],
            "cma_welfare": r_cma["social_welfare"],
        }

    # 2. Compliance strictness sweep
    compliance_sweep = {}
    for thr in (0.50, 0.60, 0.70, 0.80, 0.90):
        cfg_c = with_overrides(CONFIG, use_broker=True, compliance_threshold=thr)
        env_c = GANMarketEnv(cfg_c, eval_pool)
        r_gan = [evaluate_pair_detailed(env_c, ag, n_episodes, EVAL_SEED0 + 40_000, cfg_c) for ag in gan_agents]
        r_unif = [evaluate_pair_detailed(env_c, ag, n_episodes, EVAL_SEED0 + 40_000, cfg_c) for ag in unif_agents]
        compliance_sweep[str(thr)] = {
            "rl_gan_deal_rate": float(np.mean([r["deal_rate"] for r in r_gan])),
            "rl_gan_buyer_reward": float(np.mean([r["buyer_reward"] for r in r_gan])),
            "rl_gan_welfare": float(np.mean([r["social_welfare"] for r in r_gan])),
            "rl_gan_winners_curse": float(np.mean([r["winners_curse_rate"] for r in r_gan])),
            "rl_unif_welfare": float(np.mean([r["social_welfare"] for r in r_unif])),
            "rl_unif_winners_curse": float(np.mean([r["winners_curse_rate"] for r in r_unif])),
        }

    return {
        "noise_sensitivity_sweep": noise_sweep,
        "compliance_threshold_sweep": compliance_sweep,
    }


def main(seeds: List[int], n_episodes: int):
    print("1/3 Running Game Theory Analysis (Nash Equilibria, Pareto Frontier, Price of Anarchy)...")
    gt = compute_game_theory_analysis(seeds, n_episodes=n_episodes)
    print(f"   Pure Nash count: {len(gt['pure_nash_equilibria'])} | RL vs RL eps-Nash regret: {gt['rl_vs_rl_epsilon_nash_regret']:.4f}")
    print(f"   Social Optimum: {gt['social_optimum']['buyer']} vs {gt['social_optimum']['seller']} (W={gt['social_optimum']['welfare']:+.4f})")
    print(f"   Pareto Frontier size: {len(gt['pareto_frontier'])} | PoA (RL): {gt['price_of_anarchy_shifted']['poa_rl_self_play']:.3f}")

    print("2/3 Running Emergent Behavior Analysis (Bubbles/Crashes & Broker Collusion)...")
    eb = compute_emergent_behavior_analysis(seeds)

    print("3/3 Running Robustness Sweeps (Valuation Noise & Compliance Thresholds)...")
    rb = compute_robustness_analysis(seeds, n_episodes=min(n_episodes, 200))

    out_path = Path(CONFIG.results_dir) / "multi_agent_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "game_theory": gt,
                "emergent_behavior": eb,
                "robustness": rb,
            },
            f,
            indent=2,
        )
    print(f"\nSaved complete multi-agent analysis to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--episodes", type=int, default=250)
    args = parser.parse_args()
    main(args.seeds, args.episodes)
