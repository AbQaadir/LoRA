"""Render retina dark-native figures for the Obsidian Studio Hugging Face Space.

Writes high-DPI dark-mode PNGs directly into `space/figures/` so Evidence Lab
has zero glaring white matplotlib boxes while keeping `reports/figures/` intact
for light-background Markdown / GitHub readers.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from lora_demo.paper_analysis import _load_adapter_matrices, compute_subspace_similarity_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = PROJECT_ROOT / "space" / "data" / "repro_bundle.json"
OUT_DIR = PROJECT_ROOT / "space" / "figures"

BG = "#0B111D"
PANEL = "#0F1726"
GRID = "#1E293B"
SPINE = "#273549"
INK = "#F1F5F9"
MUTED = "#8B98AE"
MINT = "#00E5B8"
CORAL = "#FF6B6B"
AMBER = "#FBBF24"
SLATE = "#64748B"


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": SPINE,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)


def render_before_after(bundle: dict) -> None:
    q = bundle["verify"]["quality_comparison"]
    base = q["baseline_summary"]
    lora = q["lora_summary"]

    labels = ["Plain SQL\nFormat", "Raw SQLite\nCompiles", "Normalized\nExact Match"]
    base_vals = [base["raw_format_pct"], base["sqlite_valid_pct"], base["exact_match_pct"]]
    lora_vals = [lora["raw_format_pct"], lora["sqlite_valid_pct"], lora["exact_match_pct"]]

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
    b1 = ax.bar(x - w / 2, base_vals, w, label="Base Llama 3.2 1B", color=SLATE, edgecolor="none", alpha=0.88)
    b2 = ax.bar(x + w / 2, lora_vals, w, label="LoRA (r=8 · 0.0689% params)", color=MINT, edgecolor="none")

    for bars, col in ((b1, MUTED), (b2, MINT)):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.2,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=col,
            )

    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax.set_ylabel(f"Held-Out Score (%, n = {lora['count']})", fontsize=9.5)
    ax.set_title("Held-Out SQL Quality: Before vs. After LoRA", fontsize=11.5, fontweight="bold", pad=12)
    ax.yaxis.grid(True, alpha=0.55)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    leg = ax.legend(frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=8.8, loc="upper right")
    for text in leg.get_texts():
        text.set_color(INK)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "before_after_metrics.png", bbox_inches="tight")
    plt.close(fig)


def render_training_loss(bundle: dict) -> None:
    pts = bundle["train_r8"]["loss_curve"]
    steps = [p["step"] for p in pts]
    losses = [p["loss"] for p in pts]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
    ax.fill_between(steps, losses, 0, color=MINT, alpha=0.12)
    ax.plot(steps, losses, color=MINT, linewidth=2.4, marker="o", markersize=4.5, markerfacecolor=BG, markeredgewidth=1.8)

    ax.annotate(
        f"Start: {losses[0]:.4f}",
        xy=(steps[0], losses[0]),
        xytext=(steps[0] + 12, losses[0] - 0.015),
        fontsize=8.8,
        color=MUTED,
        arrowprops=dict(arrowstyle="->", color=SPINE, lw=1.0),
    )
    ax.annotate(
        f"Final: {losses[-1]:.4f}",
        xy=(steps[-1], losses[-1]),
        xytext=(steps[-1] - 38, losses[-1] + 0.055),
        fontsize=9.0,
        fontweight="bold",
        color=MINT,
        arrowprops=dict(arrowstyle="->", color=MINT, lw=1.1),
    )

    ax.set_xlim(0, max(steps) + 4)
    ax.set_ylim(0, max(losses) * 1.12)
    ax.set_xlabel("Optimizer Step (2 Epochs · Effective Batch 16)", fontsize=9.5)
    ax.set_ylabel("Completion-Only SFT Loss", fontsize=9.5)
    ax.set_title("Training Loss Convergence (M5 Pro MPS · bfloat16)", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(True, alpha=0.55)
    ax.set_axisbelow(True)
    _clean_axes(ax)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_loss.png", bbox_inches="tight")
    plt.close(fig)


def render_latency(bundle: dict) -> None:
    lm = bundle["verify"]["latency_and_merge"]
    labels = ["Untouched Base\nW₀", "Unmerged LoRA\nW₀ + (α/r)BA", "Merged LoRA\nW' = W₀ + (α/r)BA"]
    means = [lm["base"]["mean_ms"], lm["unmerged_lora"]["mean_ms"], lm["merged_lora"]["mean_ms"]]
    stds = [lm["base"]["std_ms"], lm["unmerged_lora"]["std_ms"], lm["merged_lora"]["std_ms"]]
    colors = [SLATE, CORAL, MINT]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
    bars = ax.bar(
        x,
        means,
        width=0.46,
        yerr=stds,
        capsize=4,
        color=colors,
        edgecolor="none",
        error_kw=dict(ecolor=MUTED, elinewidth=1.2, capthick=1.2),
    )
    ax.axhline(means[0], color=MUTED, linestyle=":", linewidth=1.1, alpha=0.8)

    for bar, mean, col in zip(bars, means, colors):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + 1.35,
            f"{mean:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=INK if col == SLATE else col,
        )

    ax.set_ylim(0, max(means) + 5.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0, color=INK)
    ax.set_ylabel("Forward Latency (ms · 50 MPS trials)", fontsize=9.5)
    ax.set_title("Zero-Latency Weight Merging (B=1, L=128)", fontsize=11.5, fontweight="bold", pad=12)
    ax.yaxis.grid(True, alpha=0.55)
    ax.set_axisbelow(True)
    _clean_axes(ax)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "latency_comparison.png", bbox_inches="tight")
    plt.close(fig)


def render_amplification(bundle: dict) -> None:
    rows = bundle["paper_analysis"]["layer_rows"]
    q_rows = sorted([r for r in rows if r["proj"] == "q_proj"], key=lambda r: r["layer"])
    v_rows = sorted([r for r in rows if r["proj"] == "v_proj"], key=lambda r: r["layer"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1), dpi=220)

    ax1.plot([r["layer"] for r in q_rows], [r["amplification_factor"] for r in q_rows], marker="o", lw=2.1, color=MINT, label="ΔW_q (q_proj)")
    ax1.plot([r["layer"] for r in v_rows], [r["amplification_factor"] for r in v_rows], marker="s", lw=2.1, color=AMBER, label="ΔW_v (v_proj)")
    ax1.axhline(1.0, color=MUTED, linestyle=":", lw=1.1, alpha=0.7)
    ax1.set_title("Feature Amplification ||ΔW||_F / ||Uᵀ W₀ V||_F", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Transformer Layer", fontsize=9.2)
    ax1.set_ylabel("Amplification Factor (×)", fontsize=9.2)
    ax1.grid(True, alpha=0.5)
    _clean_axes(ax1)
    leg1 = ax1.legend(frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=8.5)
    for t in leg1.get_texts():
        t.set_color(INK)

    ax2.plot([r["layer"] for r in q_rows], [r["correlation_vs_random_x"] for r in q_rows], marker="o", lw=2.1, color=MINT, label="ΔW_q vs Random")
    ax2.plot([r["layer"] for r in v_rows], [r["correlation_vs_random_x"] for r in v_rows], marker="s", lw=2.1, color=AMBER, label="ΔW_v vs Random")
    ax2.axhline(1.0, color=MUTED, linestyle=":", lw=1.1, label="Random Baseline (1×)")
    ax2.set_title("Subspace Alignment vs. Random Subspace", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Transformer Layer", fontsize=9.2)
    ax2.set_ylabel("Proj(ΔW) / Proj(Rand)", fontsize=9.2)
    ax2.grid(True, alpha=0.5)
    _clean_axes(ax2)
    leg2 = ax2.legend(frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=8.5)
    for t in leg2.get_texts():
        t.set_color(INK)

    fig.suptitle("Section 7.3 / Table 7: ΔW Amplifies Dormant Task Features in W₀", fontsize=12.0, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "amplification_factor.png", bbox_inches="tight")
    plt.close(fig)


def render_subspace_similarity(bundle: dict) -> None:
    sub = bundle["paper_analysis"]["subspace_similarity"]
    hl = int(sub["highlight_layer"])
    r_small = int(sub["r_small"])
    r_large = int(sub["r_large"])

    p_mats, _, _ = _load_adapter_matrices(PROJECT_ROOT / "outputs" / "adapters" / f"r{r_small}")
    s_mats, _, _ = _load_adapter_matrices(PROJECT_ROOT / "outputs" / "adapters" / f"r{r_large}")

    b_q_s = p_mats[(hl, "q_proj")]["B"].T
    b_q_l = s_mats[(hl, "q_proj")]["B"].T
    b_v_s = p_mats[(hl, "v_proj")]["B"].T
    b_v_l = s_mats[(hl, "v_proj")]["B"].T

    phi_q = compute_subspace_similarity_matrix(b_q_s, b_q_l)
    phi_v = compute_subspace_similarity_matrix(b_v_s, b_v_l)

    gen = torch.Generator().manual_seed(42)
    phi_rand = compute_subspace_similarity_matrix(
        torch.randn(b_q_s.shape, generator=gen),
        torch.randn(b_q_l.shape, generator=gen),
    )

    cmap = sns.color_palette("mako", as_cmap=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), dpi=220)
    panels = [
        (phi_q, f"ΔW_q (Layer {hl}) · φ(1,32)={phi_q[0, -1]:.3f}"),
        (phi_v, f"ΔW_v (Layer {hl}) · φ(1,32)={phi_v[0, -1]:.3f}"),
        (phi_rand, f"Random Control · φ(1,32)={phi_rand[0, -1]:.3f}"),
    ]

    for ax, (mat, title) in zip(axes, panels):
        hm = sns.heatmap(
            mat,
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
            cbar=(ax is axes[-1]),
            xticklabels=max(1, r_large // 8),
            yticklabels=1,
            cbar_kws={"label": "Grassmann φ"} if ax is axes[-1] else None,
        )
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=INK, pad=8)
        ax.set_xlabel(f"Top-j dirs (r={r_large})", fontsize=8.8)
        ax.set_ylabel(f"Top-i dirs (r={r_small})", fontsize=8.8)
        ax.set_yticklabels([str(i) for i in range(1, r_small + 1)], rotation=0, fontsize=8.2)
        if ax is axes[-1] and hm.collections:
            cbar = hm.collections[0].colorbar
            if cbar:
                cbar.ax.yaxis.label.set_color(MUTED)
                cbar.ax.tick_params(colors=MUTED)

    fig.suptitle("Section 7.2 / Figure 3: Grassmann Subspace Similarity (r=8 vs. r=32)", fontsize=11.8, fontweight="bold", color=INK, y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "subspace_similarity.png", bbox_inches="tight")
    plt.close(fig)


def _ci_error_bars(rows: list[dict]) -> tuple[list[float], list[float]]:
    lows, highs = [], []
    for row in rows:
        value = row["exact_match_pct"]
        ci = row.get("exact_match_ci95") or [value, value]
        lows.append(max(0.0, value - ci[0]))
        highs.append(max(0.0, ci[1] - value))
    return lows, highs


def render_quality_matrix(bundle: dict) -> None:
    qm = bundle.get("quality_matrix") or {}
    rows = qm.get("rows") or []
    if not rows:
        return
    labels = [row["label"] for row in rows]
    values = [row["exact_match_pct"] for row in rows]
    lows, highs = _ci_error_bars(rows)
    colors = [SLATE, MINT, CORAL, AMBER, "#7C3AED"][: len(rows)]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=220)
    bars = ax.bar(labels, values, yerr=[lows, highs], capsize=4, color=colors, edgecolor="none")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 3,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=INK,
        )
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"Exact Match (%, n = {qm.get('eval_count', 0)})", fontsize=9.5)
    ax.set_title("Base vs LoRA vs Full FT vs PEFT Baselines", fontsize=11.5, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelsize=8.8)
    ax.yaxis.grid(True, alpha=0.55)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "quality_matrix.png", bbox_inches="tight")
    plt.close(fig)


def render_rank_sweep(bundle: dict) -> None:
    rk = bundle.get("rank_sweep") or {}
    rows = sorted(rk.get("rows") or [], key=lambda r: r["rank"])
    if not rows:
        return
    ranks = [row["rank"] for row in rows]
    values = [row["exact_match_pct"] for row in rows]
    lows, highs = _ci_error_bars(rows)

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=220)
    ax.errorbar(
        ranks,
        values,
        yerr=[lows, highs],
        marker="o",
        linewidth=2.2,
        capsize=4,
        color=MINT,
        ecolor=MUTED,
    )
    for x, y, row in zip(ranks, values, rows):
        params = row.get("trainable_params")
        ax.annotate(
            f"{y:.1f}%\n{params:,}p",
            xy=(x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([f"r={r}" for r in ranks], fontsize=9)
    ax.set_xlabel("LoRA Rank (α/r fixed)", fontsize=9.5)
    ax.set_ylabel(f"Exact Match (%, n = {rk.get('eval_count', 0)})", fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_title("Rank Sweep: Quality vs. Trainable Parameters", fontsize=11.5, fontweight="bold", pad=12)
    ax.yaxis.grid(True, alpha=0.55)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rank_sweep.png", bbox_inches="tight")
    plt.close(fig)


def render_peft_baselines(bundle: dict) -> None:
    peft = bundle.get("peft_baselines") or {}
    rows = peft.get("rows") or []
    if not rows:
        return
    labels = [row["label"] for row in rows]
    values = [row["exact_match_pct"] for row in rows]
    lows, highs = _ci_error_bars(rows)
    colors = [MINT, AMBER, CORAL, SLATE][: len(rows)]

    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=220)
    bars = ax.bar(labels, values, yerr=[lows, highs], capsize=4, color=colors, edgecolor="none")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 3,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=INK,
        )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Exact Match (%)", fontsize=9.5)
    ax.set_title("PEFT Comparison (same data, same seed)", fontsize=11.5, fontweight="bold", pad=12)
    ax.yaxis.grid(True, alpha=0.55)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "peft_baselines.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _apply_dark_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))

    render_before_after(bundle)
    render_training_loss(bundle)
    render_latency(bundle)
    render_amplification(bundle)
    render_subspace_similarity(bundle)
    render_quality_matrix(bundle)
    render_rank_sweep(bundle)
    render_peft_baselines(bundle)
    print(f"Rendered obsidian dark figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
