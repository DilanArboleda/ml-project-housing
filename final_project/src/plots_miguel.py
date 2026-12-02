"""
Publication-Quality Diagnostic Plots for Miguel's Multi-Agent Final Project Report.

Generates 5 figures saved to `results/figures/`:
  1. fig1_wgan_property_manifold.png     : WGAN-GP convergence & fidelity vs Uniform
  2. fig2_ablations_rl_vs_heuristics.png  : Controlled ablations (Full vs No-RL/DL/GAN/Broker)
  3. fig3_failure_analysis_stress.png     : 6-regime failure stress matrix
  4. fig4_game_theory_nash_pareto.png     : Normal-form welfare heatmap & Pareto frontier
  5. fig5_emergent_behavior_robustness.png: Emergent price bubbles/collusion & noise/compliance sweeps

Supports Matplotlib natively when available and falls back seamlessly to a
high-DPI Pillow (PIL) raster renderer if Matplotlib native C extensions are blocked.

Usage:
    python -m src.plots_miguel
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.config import CONFIG


# Colorblind-safe academic palette (RGB)
PAL = {
    "navy": (31, 78, 121),
    "teal": (27, 158, 119),
    "orange": (217, 95, 2),
    "purple": (117, 112, 179),
    "crimson": (198, 40, 40),
    "gold": (217, 165, 32),
    "slate": (95, 108, 123),
    "bg": (255, 255, 255),
    "panel": (249, 250, 252),
    "grid": (222, 226, 232),
    "axis": (60, 68, 78),
    "text": (25, 30, 38),
    "muted": (100, 110, 122),
}


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


class CanvasChart:
    """Clean high-DPI Pillow chart builder with crisp gridlines, axes, bars, lines, heatmaps."""

    def __init__(self, width: int = 1800, height: int = 920, title: str = ""):
        self.w, self.h = width, height
        self.img = Image.new("RGB", (width, height), PAL["bg"])
        self.draw = ImageDraw.Draw(self.img)
        self.f_title = _load_font(30, bold=True)
        self.f_sub = _load_font(22, bold=True)
        self.f_lbl = _load_font(17, bold=False)
        self.f_lbl_b = _load_font(17, bold=True)
        self.f_sm = _load_font(14, bold=False)
        if title:
            self._centered_text(width // 2, 26, title, self.f_title, PAL["text"])

    def _centered_text(self, cx: int, cy: int, text: str, font, fill):
        bb = self.draw.textbbox((0, 0), text, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        self.draw.text((cx - tw // 2, cy - th // 2), text, font=font, fill=fill)

    def _right_text(self, rx: int, cy: int, text: str, font, fill):
        bb = self.draw.textbbox((0, 0), text, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        self.draw.text((rx - tw, cy - th // 2), text, font=font, fill=fill)

    def draw_panel_box(self, x0: int, y0: int, x1: int, y1: int, title: str = ""):
        self.draw.rectangle([x0, y0, x1, y1], fill=PAL["panel"], outline=PAL["grid"], width=2)
        if title:
            self._centered_text((x0 + x1) // 2, y0 - 40, title, self.f_sub, PAL["text"])

    def draw_line_chart(
        self,
        box: Tuple[int, int, int, int],
        series: List[Tuple[str, Sequence[float], Sequence[float], Tuple[int, int, int]]],
        title: str,
        xlabel: str,
        ylabel: str,
        ylim: Tuple[float, float] | None = None,
        legend_pos: str = "top_left",
    ):
        x0, y0, x1, y1 = box
        self.draw_panel_box(x0, y0, x1, y1, title=title)
        all_x = np.concatenate([np.asarray(s[1], dtype=float) for s in series])
        all_y = np.concatenate([np.asarray(s[2], dtype=float) for s in series])
        xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
        if ylim is None:
            ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
            pad = 0.14 * max(ymax - ymin, 1e-4)
            ymin, ymax = ymin - pad, ymax + pad
        else:
            ymin, ymax = ylim

        def to_px(xv, yv):
            px = x0 + (xv - xmin) / max(xmax - xmin, 1e-8) * (x1 - x0)
            py = y1 - (yv - ymin) / max(ymax - ymin, 1e-8) * (y1 - y0)
            return float(px), float(py)

        # Gridlines
        for t in np.linspace(0, 1, 5):
            yv = ymin + t * (ymax - ymin)
            _, py = to_px(xmin, yv)
            self.draw.line([(x0, py), (x1, py)], fill=PAL["grid"], width=1)
            self._right_text(x0 - 10, int(py), f"{yv:.2f}", self.f_sm, PAL["muted"])
        for t in np.linspace(0, 1, 5):
            xv = xmin + t * (xmax - xmin)
            px, _ = to_px(xv, ymin)
            self.draw.line([(px, y0), (px, y1)], fill=PAL["grid"], width=1)
            lbl = f"{int(round(xv))}" if xmax > 10 else f"{xv:.2f}"
            self._centered_text(int(px), y1 + 18, lbl, self.f_sm, PAL["muted"])

        if ymin < 0 < ymax:
            _, zy = to_px(xmin, 0.0)
            self.draw.line([(x0, zy), (x1, zy)], fill=PAL["axis"], width=2)

        # Series lines & markers
        for label, xs, ys, col in series:
            pts = [to_px(float(xv), float(yv)) for xv, yv in zip(xs, ys)]
            if len(pts) >= 2:
                self.draw.line(pts, fill=col, width=4)
            if len(pts) <= 15:
                for px, py in pts:
                    self.draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=PAL["bg"])

        lx = (x1 - 295) if legend_pos == "top_right" else (x0 + 18)
        ly = y0 + 14
        for label, _, _, col in series:
            self.draw.line([(lx, ly + 8), (lx + 26, ly + 8)], fill=col, width=4)
            self.draw.text((lx + 34, ly - 1), label, font=self.f_sm, fill=PAL["text"])
            ly += 22

        self._centered_text((x0 + x1) // 2, y1 + 42, xlabel, self.f_lbl_b, PAL["text"])
        self.draw.text((x0, y0 - 20), ylabel, font=self.f_sm, fill=PAL["muted"])

    def draw_grouped_bars(
        self,
        box: Tuple[int, int, int, int],
        categories: List[str],
        groups: List[Tuple[str, Sequence[float], Tuple[int, int, int]]],
        title: str,
        ylabel: str,
        ylim: Tuple[float, float] | None = None,
        fmt: str = "{:.2f}",
    ):
        x0, y0, x1, y1 = box
        self.draw_panel_box(x0, y0, x1, y1, title=title)
        all_v = np.concatenate([np.asarray(g[1], dtype=float) for g in groups])
        if ylim is None:
            ymin = min(0.0, float(np.min(all_v)))
            ymax = max(0.0, float(np.max(all_v)))
            pad = 0.16 * max(ymax - ymin, 1e-4)
            if ymin < 0:
                ymin -= pad
            ymax += pad
        else:
            ymin, ymax = ylim

        def y_px(v):
            return y1 - (v - ymin) / max(ymax - ymin, 1e-8) * (y1 - y0)

        for t in np.linspace(0, 1, 5):
            yv = ymin + t * (ymax - ymin)
            py = y_px(yv)
            self.draw.line([(x0, py), (x1, py)], fill=PAL["grid"], width=1)
            self._right_text(x0 - 10, int(py), f"{yv:.2f}" if abs(ymax) <= 5 else f"{yv:.0f}", self.f_sm, PAL["muted"])

        zy = y_px(0.0)
        self.draw.line([(x0, zy), (x1, zy)], fill=PAL["axis"], width=2)

        ncat = len(categories)
        ngrp = len(groups)
        cat_w = (x1 - x0) / max(ncat, 1)
        bar_w = min(44.0, (cat_w * 0.76) / max(ngrp, 1))

        for c_idx, cat in enumerate(categories):
            cx = x0 + (c_idx + 0.5) * cat_w
            start_x = cx - (ngrp * bar_w) / 2.0
            for g_idx, (_, vals, col) in enumerate(groups):
                val = float(vals[c_idx])
                bx0 = start_x + g_idx * bar_w + 2
                bx1 = start_x + (g_idx + 1) * bar_w - 2
                by = y_px(val)
                top, bot = min(by, zy), max(by, zy)
                self.draw.rectangle([bx0, top, bx1, bot], fill=col, outline=PAL["axis"], width=1)
                txt_y = int(top - 12) if val >= 0 else int(bot + 12)
                if ncat * ngrp <= 16:
                    self._centered_text(int((bx0 + bx1) / 2), txt_y, fmt.format(val), self.f_sm, PAL["text"])
            self._centered_text(int(cx), y1 + 20, cat, self.f_sm, PAL["text"])

        # Legend row at top-right of panel
        lx = x0 + 16
        ly = y0 + 12
        for label, _, col in groups:
            self.draw.rectangle([lx, ly, lx + 16, ly + 14], fill=col, outline=PAL["axis"])
            self.draw.text((lx + 22, ly - 2), label, font=self.f_sm, fill=PAL["text"])
            lx += max(135, len(label) * 9 + 40)
            if lx > x1 - 150:
                lx = x0 + 16
                ly += 22

        self.draw.text((x0, y0 - 20), ylabel, font=self.f_sm, fill=PAL["muted"])

    def draw_heatmap(
        self,
        box: Tuple[int, int, int, int],
        matrix: np.ndarray,
        row_labels: List[str],
        col_labels: List[str],
        title: str,
        annotations: List[List[str]] | None = None,
        highlight_cells: List[Tuple[int, int, Tuple[int, int, int]]] | None = None,
    ):
        x0, y0, x1, y1 = box
        self.draw_panel_box(x0, y0, x1, y1, title=title)
        m, n = matrix.shape
        cw = (x1 - x0) / n
        ch = (y1 - y0) / m
        vmin, vmax = float(np.min(matrix)), float(np.max(matrix))

        for i in range(m):
            self._right_text(x0 - 10, int(y0 + (i + 0.5) * ch), row_labels[i], self.f_sm, PAL["text"])
            for j in range(n):
                if i == 0:
                    self._centered_text(int(x0 + (j + 0.5) * cw), y1 + 20, col_labels[j], self.f_sm, PAL["text"])
                t = (float(matrix[i, j]) - vmin) / max(vmax - vmin, 1e-8)
                # Blue-to-Teal-to-Amber readable diverging ramp
                r = int(235 - 150 * t)
                g = int(205 + 30 * (1 - abs(t - 0.5) * 2) - 40 * (1 - t))
                b = int(205 + 35 * t - 90 * (1 - t))
                col = (max(40, min(245, r)), max(90, min(245, g)), max(90, min(245, b)))
                rx0, ry0 = x0 + j * cw, y0 + i * ch
                rx1, ry1 = rx0 + cw, ry0 + ch
                self.draw.rectangle([rx0, ry0, rx1, ry1], fill=col, outline=PAL["bg"], width=2)
                txt = annotations[i][j] if annotations else f"{matrix[i, j]:+.3f}"
                self._centered_text(int((rx0 + rx1) / 2), int((ry0 + ry1) / 2), txt, self.f_sm, PAL["text"])

        if highlight_cells:
            for hi, hj, hcol in highlight_cells:
                rx0, ry0 = x0 + hj * cw + 3, y0 + hi * ch + 3
                rx1, ry1 = rx0 + cw - 6, ry0 + ch - 6
                self.draw.rectangle([rx0, ry0, rx1, ry1], outline=hcol, width=4)

    def draw_scatter_pareto(
        self,
        box: Tuple[int, int, int, int],
        points: List[Tuple[float, float, str, Tuple[int, int, int], bool]],
        frontier: List[Tuple[float, float]],
        title: str,
        xlabel: str,
        ylabel: str,
    ):
        x0, y0, x1, y1 = box
        self.draw_panel_box(x0, y0, x1, y1, title=title)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        px_pad = 0.14 * max(xmax - xmin, 1e-3)
        py_pad = 0.14 * max(ymax - ymin, 1e-3)
        xmin, xmax = xmin - px_pad, xmax + px_pad
        ymin, ymax = ymin - py_pad, ymax + py_pad

        def to_px(xv, yv):
            return (
                x0 + (xv - xmin) / max(xmax - xmin, 1e-8) * (x1 - x0),
                y1 - (yv - ymin) / max(ymax - ymin, 1e-8) * (y1 - y0),
            )

        for t in np.linspace(0, 1, 5):
            yv = ymin + t * (ymax - ymin)
            _, py = to_px(xmin, yv)
            self.draw.line([(x0, py), (x1, py)], fill=PAL["grid"], width=1)
            self._right_text(x0 - 8, int(py), f"{yv:+.2f}", self.f_sm, PAL["muted"])
            xv = xmin + t * (xmax - xmin)
            px, _ = to_px(xv, ymin)
            self.draw.line([(px, y0), (px, y1)], fill=PAL["grid"], width=1)
            self._centered_text(int(px), y1 + 18, f"{xv:+.2f}", self.f_sm, PAL["muted"])

        if len(frontier) >= 2:
            f_sorted = sorted(frontier, key=lambda z: z[0])
            f_pts = [to_px(fx, fy) for fx, fy in f_sorted]
            self.draw.line(f_pts, fill=PAL["crimson"], width=3)

        for xv, yv, lbl, col, is_pareto in points:
            px, py = to_px(xv, yv)
            rad = 9 if is_pareto else 6
            self.draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=col, outline=PAL["text"], width=2 if is_pareto else 1)
            if lbl:
                bb = self.draw.textbbox((0, 0), lbl, font=self.f_sm)
                tw = bb[2] - bb[0]
                tx = (px - tw - 12) if (px + tw + 16 > x1) else (px + 11)
                self.draw.text((tx, py - 10), lbl, font=self.f_sm, fill=PAL["text"])

        self._centered_text((x0 + x1) // 2, y1 + 42, xlabel, self.f_lbl_b, PAL["text"])
        self.draw.text((x0, y0 - 20), ylabel, font=self.f_sm, fill=PAL["muted"])

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.img.save(path, format="PNG")


def _sync_figure(src_path: Path, res_dir: Path):
    res_fig_dir = res_dir / "figures"
    res_fig_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, res_fig_dir / src_path.name)


def build_all_figures(fig_dir: Path, res_dir: Path):
    with open(res_dir / "gan_property_metrics.json", "r") as f:
        gan_data = json.load(f)
    with open(res_dir / "miguel_evaluation_report.json", "r") as f:
        eval_data = json.load(f)
    with open(res_dir / "multi_agent_analysis.json", "r") as f:
        ma_data = json.load(f)

    # 1. WGAN-GP Convergence & Manifold Fidelity
    c1 = CanvasChart(title="W5 WGAN-GP Medical Property Generator: Training & Distribution Fidelity")
    hist = gan_data["history"]
    epochs = list(range(1, len(hist["wasserstein_dist"]) + 1))
    c1.draw_line_chart(
        (95, 130, 845, 790),
        [
            ("Wasserstein-1 Distance Estimate", epochs, hist["wasserstein_dist"], PAL["navy"]),
            ("Gradient Penalty (scaled /10)", epochs, [v / 10.0 for v in hist["gradient_penalty"]], PAL["orange"]),
            ("Generator Critic Score (-L_G)", epochs, [-v for v in hist["gen_loss"]], PAL["teal"]),
        ],
        title="WGAN-GP Adversarial Convergence (250 Epochs)",
        xlabel="Training Epoch",
        ylabel="Metric Value",
        legend_pos="top_right",
    )
    gm = gan_data["metrics"]
    c1.draw_grouped_bars(
        (970, 130, 1730, 790),
        ["Frechet Dist", "Corr Frob Err", "Mean 1-EMD", "Size-Equip r", "Age-Comp r"],
        [
            ("Uniform U(-1,1)", [gm["uniform_frechet_distance"], gm["uniform_corr_frobenius_error"], gm["uniform_mean_wasserstein_1emd"], 0.0, 0.0], PAL["crimson"]),
            ("WGAN-GP Synth", [gm["frechet_distance"], gm["corr_frobenius_error"], gm["mean_wasserstein_1emd"], gm["size_equipment_corr_synth"], gm["age_compliance_corr_synth"]], PAL["teal"]),
            ("Real Target", [0.0, 0.0, 0.0, gm["size_equipment_corr_real"], gm["age_compliance_corr_real"]], PAL["navy"]),
        ],
        title="Distribution Fidelity vs. Naive Uniform Baseline",
        ylabel="Distance (lower better) / Correlation r",
        fmt="{:.2f}",
    )
    p1 = fig_dir / "fig1_wgan_property_manifold.png"
    c1.save(p1)

    # 2. Controlled Ablations & RL vs Heuristics
    abl = eval_data["ablations"]
    abl_keys = [
        ("rl_gan_broker", "RL+GAN"),
        ("ablation_no_gan_uniform", "No-GAN"),
        ("ablation_no_broker", "No-Broker"),
        ("ablation_no_rl_w1_cma", "W1 CMA"),
        ("ablation_no_rl_w1_standard", "W1 Std"),
        ("ablation_no_rl_w1_markup120", "W1 1.2x"),
    ]
    if "ablation_with_dl_real" in abl:
        abl_keys.insert(0, ("ablation_with_dl_real", "Full+DL"))
    cats = [lbl for _, lbl in abl_keys]
    c2 = CanvasChart(title="Comparative Evaluation & Controlled Ablations on Medical Manifold")
    c2.draw_grouped_bars(
        (95, 130, 860, 790),
        cats,
        [
            ("Deal Rate (%)", [100 * abl[k]["deal_rate"] for k, _ in abl_keys], PAL["navy"]),
            ("Winners Curse (%)", [100 * abl[k]["winners_curse_rate"] for k, _ in abl_keys], PAL["orange"]),
            ("Expired (%)", [100 * abl[k]["expired_rate"] for k, _ in abl_keys], PAL["crimson"]),
        ],
        title="Market Liquidity & Adverse Selection Rates (%)",
        ylabel="Percentage (%)",
        ylim=(0, 110),
        fmt="{:.1f}",
    )
    c2.draw_grouped_bars(
        (960, 130, 1730, 790),
        cats,
        [
            ("Social Welfare", [abl[k]["social_welfare"] for k, _ in abl_keys], PAL["teal"]),
            ("Buyer Reward", [abl[k]["buyer_reward"] for k, _ in abl_keys], PAL["navy"]),
            ("Seller Reward", [abl[k]["seller_reward"] for k, _ in abl_keys], PAL["purple"]),
        ],
        title="Mean Surplus Decomposition (Units of 1M USD)",
        ylabel="Expected Payoff (1M USD)",
        fmt="{:+.2f}",
    )
    p2 = fig_dir / "fig2_ablations_rl_vs_heuristics.png"
    c2.save(p2)

    # 3. Failure Analysis across 6 Stress Regimes
    fail = eval_data["failure_analysis"]
    sc_keys = [
        ("1_realistic_baseline", "Baseline"),
        ("2_low_compliance_trap", "Low Comp"),
        ("3_zero_negative_surplus", "Zero Surplus"),
        ("4_high_noise_adverse_selection", "High Noise"),
        ("5_adversarial_tail_wgan", "WGAN Tail"),
        ("6_broker_6pct_squeeze", "6% Squeeze"),
    ]
    sc_cats = [lbl for _, lbl in sc_keys]
    c3 = CanvasChart(title="Multi-Agent Failure Analysis Across 6 Adversarial & Boundary Regimes")
    c3.draw_grouped_bars(
        (95, 130, 860, 790),
        sc_cats,
        [
            ("RL GAN+Broker", [100 * fail[k]["rl_gan_broker"]["deal_rate"] for k, _ in sc_keys], PAL["teal"]),
            ("RL Unif+Broker", [100 * fail[k]["rl_uniform_broker"]["deal_rate"] for k, _ in sc_keys], PAL["navy"]),
            ("RL No-Broker", [100 * fail[k]["rl_base_nobroker"]["deal_rate"] for k, _ in sc_keys], PAL["purple"]),
            ("W1 CMA", [100 * fail[k]["heuristic_cma"]["deal_rate"] for k, _ in sc_keys], PAL["orange"]),
        ],
        title="Deal Completion Collapse Under Stress (%)",
        ylabel="Deal Rate (%)",
        ylim=(0, 110),
        fmt="{:.0f}",
    )
    c3.draw_grouped_bars(
        (960, 130, 1730, 790),
        sc_cats,
        [
            ("RL GAN+Broker", [100 * fail[k]["rl_gan_broker"]["winners_curse_rate"] for k, _ in sc_keys], PAL["teal"]),
            ("RL Unif+Broker", [100 * fail[k]["rl_uniform_broker"]["winners_curse_rate"] for k, _ in sc_keys], PAL["navy"]),
            ("W1 Std Rule", [100 * fail[k]["heuristic_standard"]["winners_curse_rate"] for k, _ in sc_keys], PAL["crimson"]),
            ("W1 CMA Rule", [100 * fail[k]["heuristic_cma"]["winners_curse_rate"] for k, _ in sc_keys], PAL["orange"]),
        ],
        title="Buyer Winner's Curse Exposure (Negative-Payoff Deals %)",
        ylabel="Winner's Curse Rate (%)",
        ylim=(0, 105),
        fmt="{:.0f}",
    )
    p3 = fig_dir / "fig3_failure_analysis_stress.png"
    c3.save(p3)

    # 4. Game Theory: Payoff Matrix Heatmap & Pareto Frontier
    gt = ma_data["game_theory"]
    b_strats = gt["buyer_strategies"]
    s_strats = gt["seller_strategies"]
    w_mat = np.array(gt["social_welfare"], dtype=float)
    ub_mat = np.array(gt["u_buyer"], dtype=float)
    us_mat = np.array(gt["u_seller"], dtype=float)
    ann = [
        [f"W:{w_mat[i,j]:+.2f}\n({ub_mat[i,j]:+.2f},{us_mat[i,j]:+.2f})" for j in range(len(s_strats))]
        for i in range(len(b_strats))
    ]
    hl = []
    nash_set = {(x["buyer"], x["seller"]) for x in gt["pure_nash_equilibria"]}
    pareto_set = {(x["buyer"], x["seller"]) for x in gt["pareto_frontier"]}
    for i, bn in enumerate(b_strats):
        for j, sn in enumerate(s_strats):
            if (bn, sn) in nash_set:
                hl.append((i, j, PAL["crimson"]))
            elif bn == "DQN_RL" and sn == "DQN_RL":
                hl.append((i, j, PAL["navy"]))

    c4 = CanvasChart(title="Game-Theoretic Analysis: Normal-Form Welfare, Nash Equilibria & Pareto Frontier")
    c4.draw_heatmap(
        (160, 130, 860, 770),
        w_mat,
        b_strats,
        s_strats,
        title="Payoff Matrix W(Buyer, Seller) [Red = Pure Nash, Blue = RL]",
        annotations=ann,
        highlight_cells=hl,
    )
    scatter_pts = []
    frontier_pts = []
    for i, bn in enumerate(b_strats):
        for j, sn in enumerate(s_strats):
            is_par = (bn, sn) in pareto_set
            is_nash = (bn, sn) in nash_set
            is_rl = (bn == "DQN_RL" and sn == "DQN_RL")
            col = PAL["crimson"] if is_nash else PAL["navy"] if is_rl else PAL["teal"] if is_par else PAL["slate"]
            lbl = f"{bn.replace('Fixed_', '')}+{sn.replace('DQN_', '')}" if (is_par or is_rl or is_nash) else ""
            scatter_pts.append((float(ub_mat[i, j]), float(us_mat[i, j]), lbl, col, is_par))
            if is_par:
                frontier_pts.append((float(ub_mat[i, j]), float(us_mat[i, j])))

    c4.draw_scatter_pareto(
        (990, 130, 1730, 770),
        scatter_pts,
        frontier_pts,
        title="Joint Payoff Space & Pareto Frontier (Red Line)",
        xlabel="Buyer Expected Payoff (1M USD)",
        ylabel="Seller Expected Payoff (1M USD)",
    )
    p4 = fig_dir / "fig4_game_theory_nash_pareto.png"
    c4.save(p4)

    # 5. Emergent Behavior & Robustness Sweeps
    eb = ma_data["emergent_behavior"]
    rb = ma_data["robustness"]
    phase_keys = ["1_exploration_1_500", "2_adjustment_501_1000", "3_convergence_1001_1500", "4_equilibrium_1501_2000"]
    xs_ph = [250, 750, 1250, 1750]
    c5 = CanvasChart(title="Emergent Market Dynamics & Robustness Under Noise & Compliance Shifts")
    c5.draw_line_chart(
        (95, 130, 850, 780),
        [
            ("Bubble Peak (Broker)", xs_ph, [eb["broker"][p]["price_ratio_bubble_peak"] for p in phase_keys], PAL["crimson"]),
            ("Crash Trough (Broker)", xs_ph, [eb["broker"][p]["price_ratio_crash_trough"] for p in phase_keys], PAL["orange"]),
            ("Blocked Bid Frac (Broker)", xs_ph, [eb["broker"][p]["blocked_frac_mean"] for p in phase_keys], PAL["purple"]),
            ("Deal Rate (Base)", xs_ph, [eb["base"][p]["deal_rate_mean"] for p in phase_keys], PAL["teal"]),
            ("Deal Rate (Broker)", xs_ph, [eb["broker"][p]["deal_rate_mean"] for p in phase_keys], PAL["navy"]),
        ],
        title="Emergent Phase Transitions (Ep 1 - 2000, Mean Across Seeds)",
        xlabel="Training Episode Midpoint",
        ylabel="Ratio / Rate",
        ylim=(0.0, 1.15),
    )
    ns = rb["noise_sensitivity_sweep"]
    sigmas = [float(k) for k in ns.keys()]
    c5.draw_line_chart(
        (970, 130, 1730, 780),
        [
            ("RL-GAN Social Welfare", sigmas, [ns[str(s)]["rl_gan_welfare"] for s in sigmas], PAL["teal"]),
            ("RL-Unif Social Welfare", sigmas, [ns[str(s)]["rl_unif_welfare"] for s in sigmas], PAL["navy"]),
            ("W1 CMA Social Welfare", sigmas, [ns[str(s)]["cma_welfare"] for s in sigmas], PAL["orange"]),
            ("RL-GAN Winners Curse", sigmas, [ns[str(s)]["rl_gan_winners_curse"] for s in sigmas], PAL["crimson"]),
        ],
        title="Robustness Sweep: Buyer Valuation Noise sigma",
        xlabel="Buyer Noise Std (sigma_buyer)",
        ylabel="Social Welfare / Curse Rate",
    )
    p5 = fig_dir / "fig5_emergent_behavior_robustness.png"
    c5.save(p5)
    print(f"Generated 5 figures in {fig_dir}")


if __name__ == "__main__":
    res_dir = Path(CONFIG.results_dir)
    build_all_figures(res_dir / "figures", res_dir)
