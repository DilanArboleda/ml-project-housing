"""
Figures for the report, generated from the training logs and eval_summary.json.

    python -m src.plots                       # reads results/, writes results/figures/
    python -m src.plots --results-dir results --out results/figures
    python -m src.plots --suffix _ames        # runs trained on real Ames properties

Outputs (PNG, 200 dpi, white background, sized for a LaTeX page):
    learning_curves_base.png    buyer + seller run
    learning_curves_broker.png  buyer + broker + seller run
    eval_comparison.png         RL vs heuristic baselines, held-out episodes
    seller_policy.png           how often the seller accepts acceptable / unacceptable bids
    broker_policy.png           what the broker does for each buyer bid level

Colour follows the entity: buyer = blue, seller = orange, broker = aqua in every
figure. Palette validated for colour-vision deficiency (slots 1-3 of the reference
palette); every line is also direct-labelled or in a legend.
"""
from __future__ import annotations
import argparse
import glob
import json
import re
import warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- design tokens ------------------------------------------------------- #
BUYER, SELLER, BROKER = "#257de0", "#f47230", "#00b894"
AGENT_COLOR = {"buyer": BUYER, "seller": SELLER, "broker": BROKER}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"                       # heuristic baselines
FEE_RAMP = ["#84b9f3", "#257de0", "#0f4a96"]   # ordinal: 2%, 4%, 6% commission
WITHHOLD = SELLER                         # withholding is the contested action: orange
DPI = 200
ROLL = 100                                # rolling window (episodes)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# ---- data helpers -------------------------------------------------------- #
def _arr(x):
    return np.array([np.nan if v is None else v for v in x], dtype=float)


def rolling_mean(x, w=ROLL):
    """Trailing mean over the last w episodes, ignoring NaNs (e.g. no deal -> no price)."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        if i < 19:                       # skip the first 20 episodes: window too short to mean anything
            continue
        seg = x[max(0, i - w + 1): i + 1]
        if np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return out


def load_logs(results_dir, run):
    logs = {}
    for p in sorted(glob.glob(str(Path(results_dir) / f"train_log_{run}_seed*.json"))):
        seed = int(re.search(r"seed(\d+)", p).group(1))
        with open(p) as f:
            logs[seed] = {k: _arr(v) for k, v in json.load(f).items()}
    return logs


def band(logs, key, scale=1.0):
    """Mean and min/max over seeds of the rolling mean of `key`."""
    curves = np.vstack([rolling_mean(l[key] * scale) for l in logs.values()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN slices (no deals yet)
        return np.nanmean(curves, 0), np.nanmin(curves, 0), np.nanmax(curves, 0)


def _style(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.tick_params(length=0)


def _line(ax, x, logs, key, color, label=None, scale=1.0):
    m, lo, hi = band(logs, key, scale)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, m, color=color, lw=1.8, label=label)
    return m


def _end_label(ax, x, y, text, color, dy=0):
    ok = np.isfinite(y)
    if ok.any():
        ax.annotate(text, (x[ok][-1], y[ok][-1]), xytext=(4, dy), textcoords="offset points",
                    color=INK, fontsize=8, va="center",
                    arrowprops=None)
        ax.plot([x[ok][-1]], [y[ok][-1]], "o", color=color, ms=4, mec="white", mew=1)


# ---- figure 1: learning curves ------------------------------------------ #
def learning_curves(results_dir, run, out):
    logs = load_logs(results_dir, run)
    if not logs:
        print(f"[plots] no logs for run '{run}', skipping learning curves")
        return
    with_broker = run.startswith("broker")
    any_log = next(iter(logs.values()))
    x = any_log["episode"]
    n_seeds = len(logs)
    ncols = 3 if with_broker else 2
    fig, axes = plt.subplots(2, ncols, figsize=(3.3 * ncols + 0.6, 6.0))
    axes = axes.ravel()

    ax = axes[0]
    m = _line(ax, x, logs, "deal", INK2, scale=100)
    ax.set_ylim(0, 100)
    _style(ax, "Deals closed", "% of negotiations (last 100 episodes)", "episode")

    ax = axes[1]
    roles = ["buyer", "seller"] + (["broker"] if with_broker else [])
    ends = []
    for r in roles:
        y = _line(ax, x, logs, f"{r}_reward", AGENT_COLOR[r], label=r)
        ends.append((r, y))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.legend(loc="lower right", fontsize=8)
    _style(ax, "Reward per negotiation", "reward (1 = 1M USD)", "episode")

    ax = axes[2]
    _line(ax, x, logs, "rounds", INK2)
    _style(ax, "Rounds to close", "rounds (last 100 episodes)", "episode")

    ax = axes[3]
    _line(ax, x, logs, "price_ratio", INK2)
    ax.axhline(1.0, color=AXIS, lw=0.8)
    _style(ax, "Price / true value", "ratio on closed deals", "episode")

    if with_broker:
        ax = axes[4]
        _line(ax, x, logs, "blocked_frac", BROKER, scale=100)
        _style(ax, "Bids withheld by the broker", "% of rounds", "episode")
        ax = axes[5]
        _line(ax, x, logs, "commission_rate", BROKER, scale=1.0)
        ax.set_yticks([0.02, 0.04, 0.06])
        ax.set_yticklabels(["2%", "4%", "6%"])
        ax.set_ylim(0.015, 0.065)
        _style(ax, "Commission charged", "rate on closed deals", "episode")

    fig.suptitle(f"Learning curves, {'buyer + broker + seller' if with_broker else 'buyer + seller'}"
                 f"  (line = mean of {n_seeds} seeds, band = min to max)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / f"learning_curves_{run}.png", dpi=DPI)
    plt.close(fig)


# ---- figure 2: evaluation comparison ------------------------------------- #
ROWS = [
    ("no_broker", "heuristic_vs_heuristic", "heuristic buyer + seller", False),
    ("no_broker", "rl_vs_rl", "RL buyer + seller", True),
    ("no_broker", "rl_buyer_vs_heuristic_seller", "RL buyer, heuristic seller", True),
    ("no_broker", "heuristic_buyer_vs_rl_seller", "heuristic buyer, RL seller", True),
    ("broker", "heuristic_all", "all heuristic (with broker)", False),
    ("broker", "rl_all", "RL buyer + seller + broker", True),
    ("broker", "rl_buyer_seller+heuristic_broker", "RL buyer + seller, fixed broker", True),
    ("broker", "heuristic_buyer_seller+rl_broker", "heuristic buyer + seller, RL broker", True),
]
METRICS = [("deal_rate", "Deals closed (%)", 100.0, False),
           ("buyer_reward", "Buyer reward", 1.0, True),
           ("seller_reward", "Seller reward", 1.0, True),
           ("rounds", "Rounds to close", 1.0, False)]


def eval_comparison(results_dir, out, suffix=""):
    p = Path(results_dir) / f"eval_summary{suffix}.json"
    if not p.exists():
        print("[plots] eval_summary.json not found, skipping eval_comparison")
        return
    with open(p) as f:
        ev = json.load(f)
    rows = [r for r in ROWS if ev.get(r[0], {}).get(r[1])]
    if not rows:
        return
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 0.42 * len(rows) + 1.8), sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for ax, (key, title, scale, signed) in zip(axes, METRICS):
        for y, (grp, name, label, learned) in zip(ypos, rows):
            vals = np.array([r[key] for r in ev[grp][name]], dtype=float) * scale
            mean = np.nanmean(vals)
            ax.barh(y, mean, height=0.62, color=BUYER if learned else NEUTRAL,
                    edgecolor="white", linewidth=1.5)
            if len(vals) > 1:                              # individual seeds
                ax.plot(vals, [y] * len(vals), "o", ms=3.2, color=INK, mec="white", mew=0.6, zorder=3)
            fmt = f"{mean:.0f}" if key == "deal_rate" else (f"{mean:+.3f}" if signed else f"{mean:.1f}")
            # put the label beyond the bar AND the seed dots so they never overlap
            if mean >= 0:
                x_lab, off, ha = max(mean, np.nanmax(vals)), 7, "left"
            else:
                x_lab, off, ha = min(mean, np.nanmin(vals)), -7, "right"
            ax.annotate(fmt, (x_lab, y), xytext=(off, 0), textcoords="offset points",
                        ha=ha, va="center", fontsize=8, color=INK)
        if signed:
            ax.axvline(0, color=AXIS, lw=0.8)
        _style(ax, title)
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        pad = 0.18 * (hi - lo)
        ax.set_xlim(lo - (pad if signed else 0), hi + pad)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([r[2] for r in rows], fontsize=8.5)
    split = sum(1 for r in rows if r[0] == "no_broker")
    if 0 < split < len(rows):
        for ax in axes:
            ax.axhline(ypos[split - 1] - 0.5, color=AXIS, lw=0.8, ls=(0, (3, 3)))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=NEUTRAL, label="all heuristic"),
                        Patch(color=BUYER, label="includes learned agents")],
               loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Held-out evaluation (bar = mean over training seeds, dots = individual seeds)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out / f"eval_comparison{suffix}.png", dpi=DPI)
    plt.close(fig)


# ---- figure 3: seller policy --------------------------------------------- #
def _diag_keys(ev, prefix):
    ks = [k for k in ev.get("diagnoses", {}) if k.startswith(prefix)]
    return sorted(ks, key=lambda k: int(re.search(r"seed(\d+)", k).group(1)))


def seller_policy(results_dir, out, suffix=""):
    p = Path(results_dir) / f"eval_summary{suffix}.json"
    if not p.exists():
        return
    with open(p) as f:
        ev = json.load(f)
    keys = _diag_keys(ev, "base_") + _diag_keys(ev, "broker_")
    if not keys:
        print("[plots] no diagnoses (run evaluate with --diagnose), skipping seller_policy")
        return
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(keys) + 1.6))
    ys = np.arange(len(keys))[::-1]
    for y, k in zip(ys, keys):
        d = ev["diagnoses"][k]["seller_action_freq"]
        acc_ok, acc_bad = 100 * d["acceptable"][1], 100 * d["unacceptable"][1]
        ax.plot([acc_bad, acc_ok], [y, y], color=AXIS, lw=2, zorder=1)
        ax.plot(acc_ok, y, "o", ms=8, color=BUYER, mec="white", mew=1.2, zorder=3)
        ax.plot(acc_bad, y, "o", ms=8, color=SELLER, mec="white", mew=1.2, zorder=3)
        ax.annotate(f"{acc_ok:.0f}", (acc_ok, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8)
        ax.annotate(f"{acc_bad:.0f}", (acc_bad, y), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8)
    labels = [k.replace("base_", "no broker, ").replace("broker_", "with broker, ").replace("seed", "seed ")
              for k in keys]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(-10, 105)
    ax.set_xlabel("% of decisions where the seller accepts")
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BUYER, mec="white", label="bid covers reservation (net of fee)"),
                       Line2D([], [], marker="o", ls="", color=SELLER, mec="white", label="bid below reservation")],
              loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
    ax.set_title("Does the seller accept the right bids?")
    fig.tight_layout()
    fig.savefig(out / f"seller_policy{suffix}.png", dpi=DPI)
    plt.close(fig)


# ---- figure 4: broker policy --------------------------------------------- #
def broker_policy(results_dir, out, suffix=""):
    p = Path(results_dir) / f"eval_summary{suffix}.json"
    if not p.exists():
        return
    with open(p) as f:
        ev = json.load(f)
    keys = _diag_keys(ev, "broker_")
    keys = [k for k in keys if "broker_action_freq_by_bid_level" in ev["diagnoses"][k]]
    if not keys:
        print("[plots] no broker diagnoses, skipping broker_policy")
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys) + 0.4, 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    colors = [WITHHOLD] + FEE_RAMP
    names = ["withhold the bid", "forward, 2% fee", "forward, 4% fee", "forward, 6% fee"]
    levels = ["65%L", "75%L", "85%L"]
    for ax, k in zip(axes, keys):
        d = ev["diagnoses"][k]["broker_action_freq_by_bid_level"]
        n = ev["diagnoses"][k]["broker_decisions_by_bid_level"]
        bottoms = np.zeros(len(levels))
        for a in range(4):
            vals = np.array([100 * d[l][a] for l in levels])
            ax.bar(range(3), vals, bottom=bottoms, color=colors[a], edgecolor="white", linewidth=2,
                   width=0.72, label=names[a])
            for i, v in enumerate(vals):
                if v >= 9:
                    ax.text(i, bottoms[i] + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if a in (2, 3) else INK)   # dark ink on orange / light blue
            bottoms += vals
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{l}\n(n={n[l]})" for l in levels], fontsize=8)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
        ax.set_title(k.replace("broker_", "").replace("seed", "seed "))
    axes[0].set_ylabel("% of the broker's decisions")
    axes[len(axes) // 2].set_xlabel("buyer's bid, as a share of the listing price")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / f"broker_policy{suffix}.png", dpi=DPI)
    plt.close(fig)


def main(results_dir, out_dir, suffix=""):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    learning_curves(results_dir, "base" + suffix, out)
    learning_curves(results_dir, "broker" + suffix, out)
    eval_comparison(results_dir, out, suffix)
    seller_policy(results_dir, out, suffix)
    broker_policy(results_dir, out, suffix)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--suffix", default="", help="'_ames' for the runs on real Ames properties")
    a = ap.parse_args()
    main(a.results_dir, a.out, a.suffix)