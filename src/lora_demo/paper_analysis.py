"""Section 7 Paper Proofs: SVD Feature Amplification (Table 7) & Subspace Similarity (Fig. 3).

Implements the exact linear-algebraic diagnostics from Hu et al. (2021):
- Section 7.3 & Appendix H.4: Project W_0 onto the top-r singular directions of
  Delta W = (alpha / r) * B @ A and compute the feature amplification factor
  ||Delta W||_F / ||U^T W_0 V||_F compared against top-r W_0 and random subspaces.
- Section 7.2 & Appendix G (Eq. 4): Compute Grassmann normalized subspace similarity
  phi(A_{r1}, A_{r2}, i, j) = ||U_{A1}^{i T} U_{A2}^j||_F^2 / min(i, j)
  between adapters trained at rank r=8 and rank r=32.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from safetensors.torch import load_file as load_safetensors

from lora_demo.config import DemoConfig
from lora_demo.device import HardwareProfile, empty_cache
from lora_demo.model import load_base_model
from lora_demo.train import train_lora_adapter

_LAYER_KEY_RE = re.compile(
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.lora_(A|B)\.weight$"
)


def compute_subspace_similarity_matrix(
    a_small: torch.Tensor,
    a_large: torch.Tensor,
) -> np.ndarray:
    """Compute Grassmann normalized subspace similarity phi(A_small, A_large, i, j).

    Args:
        a_small: Matrix of shape (r1, k). Callers pass ``B.T`` (PEFT ``lora_B`` is
            ``(k, r)``), so ``a_small.T`` is the ``(k, r)`` matrix whose left-singular
            vectors span the column space of ``B``.
        a_large: Matrix of shape (r2, k), same convention.

    Returns:
        Matrix `phi` of shape (r1, r2) with values in [0, 1], where entry (i-1, j-1)
        is ||U_1^i^T U_2^j||_F^2 / min(i, j) using orthonormal left-singular bases in
        R^k (Hu et al., 2021, Footnote 7 & Appendix G: apply the analysis to B).
    """
    # SVD of A^T in R^(k x r) yields orthonormal columns U in R^(k x r)
    u1, _, _ = torch.linalg.svd(a_small.detach().float().T, full_matrices=False)
    u2, _, _ = torch.linalg.svd(a_large.detach().float().T, full_matrices=False)

    # Pairwise squared inner products M[p, q] = (u1[:, p] . u2[:, q])^2
    overlap_sq = (u1.T @ u2).pow(2)  # shape (r1, r2)
    # Cumulative Frobenius norm squared for top-i by top-j subspaces
    cum_frob_sq = overlap_sq.cumsum(dim=0).cumsum(dim=1)

    r1, r2 = cum_frob_sq.shape
    i_idx = torch.arange(1, r1 + 1, dtype=torch.float32).unsqueeze(1)
    j_idx = torch.arange(1, r2 + 1, dtype=torch.float32).unsqueeze(0)
    denom = torch.minimum(i_idx, j_idx)
    phi = (cum_frob_sq / denom).clamp(0.0, 1.0)
    return phi.cpu().numpy()


def compute_feature_amplification(
    w0: torch.Tensor,
    delta_w: torch.Tensor,
    rank: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Table 7 / Appendix H.4 SVD projections and feature amplification factor.

    Given W_0 in R^(d x k) and Delta W = (alpha/r) B A in R^(d x k) of rank r:
      Delta W = U_dw S_dw Vh_dw  (U_dw in R^(d x r), Vh_dw in R^(r x k))
      Projection Frobenius norm = ||U^T W_0 Vh^T||_F
      Amplification factor = ||Delta W||_F / ||U_dw^T W_0 Vh_dw^T||_F
    """
    w0_f = w0.detach().float().cpu()
    dw_f = delta_w.detach().float().cpu()
    d_out, d_in = w0_f.shape
    r = min(rank, d_out, d_in)

    # 1. Top-r singular directions of Delta W
    u_dw, s_dw, vh_dw = torch.linalg.svd(dw_f, full_matrices=False)
    u_dw_r = u_dw[:, :r]
    vh_dw_r = vh_dw[:r, :]
    proj_dw = float((u_dw_r.T @ w0_f @ vh_dw_r.T).norm().item())

    # 2. Top-r singular directions of W_0 itself (upper bound on rank-r capture of W_0)
    _, s_w0, _ = torch.linalg.svd(w0_f, full_matrices=False)
    proj_w0_top_r = float(s_w0[:r].norm().item())

    # 3. Random rank-r orthonormal subspace (baseline correlation)
    gen = torch.Generator().manual_seed(seed)
    rand_mat = torch.randn(d_out, d_in, generator=gen)
    u_rand, _, vh_rand = torch.linalg.svd(rand_mat, full_matrices=False)
    proj_random = float((u_rand[:, :r].T @ w0_f @ vh_rand[:r, :].T).norm().item())

    w0_frob = float(w0_f.norm().item())
    dw_frob = float(dw_f.norm().item())
    amplification = dw_frob / max(proj_dw, 1e-12)
    correlation_vs_random = proj_dw / max(proj_random, 1e-12)

    # Singular value energy distribution of Delta W (shows effective intrinsic rank)
    s_vals = s_dw[:r].numpy()
    s_energy = (s_vals**2) / max(float((s_vals**2).sum()), 1e-12)

    return {
        "rank": r,
        "w0_frobenius": round(w0_frob, 4),
        "delta_w_frobenius": round(dw_frob, 4),
        "proj_on_delta_w": round(proj_dw, 4),
        "proj_on_w0_top_r": round(proj_w0_top_r, 4),
        "proj_on_random": round(proj_random, 4),
        "amplification_factor": round(amplification, 2),
        "correlation_vs_random_x": round(correlation_vs_random, 2),
        "top_singular_values": [round(float(v), 5) for v in s_vals],
        "top1_energy_pct": round(float(s_energy[0]) * 100.0, 1) if len(s_energy) else 0.0,
        "top2_energy_pct": round(float(s_energy[:2].sum()) * 100.0, 1) if len(s_energy) >= 2 else 100.0,
    }


def _load_adapter_matrices(adapter_dir: Path) -> tuple[dict[tuple[int, str], dict[str, torch.Tensor]], float, int]:
    """Load saved LoRA A and B tensors and scaling factor from an adapter directory."""
    cfg_data = json.loads((adapter_dir / "adapter_config.json").read_text())
    r = int(cfg_data["r"])
    alpha = float(cfg_data["lora_alpha"])
    scaling = alpha / r

    sf_path = adapter_dir / "adapter_model.safetensors"
    if sf_path.exists():
        state = load_safetensors(str(sf_path), device="cpu")
    else:
        state = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)

    grouped: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        match = _LAYER_KEY_RE.search(key)
        if not match:
            continue
        layer_idx = int(match.group(1))
        proj = match.group(2)
        ab = match.group(3)
        grouped.setdefault((layer_idx, proj), {})[ab] = tensor.float().cpu()

    return grouped, scaling, r


def _plot_amplification_across_layers(
    layer_rows: list[dict[str, Any]],
    save_path: Path,
) -> Path:
    """Plot Table 7 feature amplification factor across all Transformer layers."""
    q_rows = sorted([r for r in layer_rows if r["proj"] == "q_proj"], key=lambda x: x["layer"])
    v_rows = sorted([r for r in layer_rows if r["proj"] == "v_proj"], key=lambda x: x["layer"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)

    if q_rows:
        ax1.plot(
            [r["layer"] for r in q_rows],
            [r["amplification_factor"] for r in q_rows],
            marker="o",
            linewidth=2.0,
            color="#2563eb",
            label="ΔW_q (q_proj)",
        )
    if v_rows:
        ax1.plot(
            [r["layer"] for r in v_rows],
            [r["amplification_factor"] for r in v_rows],
            marker="s",
            linewidth=2.0,
            color="#7c3aed",
            label="ΔW_v (v_proj)",
        )
    ax1.set_title("Feature Amplification Factor ||ΔW||_F / ||Uᵀ W₀ V||_F", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Transformer Layer Index", fontsize=10.5)
    ax1.set_ylabel("Amplification Factor (×)", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    if q_rows:
        ax2.plot(
            [r["layer"] for r in q_rows],
            [r["correlation_vs_random_x"] for r in q_rows],
            marker="o",
            linewidth=2.0,
            color="#059669",
            label="ΔW_q vs. Random",
        )
    if v_rows:
        ax2.plot(
            [r["layer"] for r in v_rows],
            [r["correlation_vs_random_x"] for r in v_rows],
            marker="s",
            linewidth=2.0,
            color="#d97706",
            label="ΔW_v vs. Random",
        )
    ax2.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.2, label="Random Baseline (1×)")
    ax2.set_title("Subspace Correlation with W₀ vs. Random Subspace", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Transformer Layer Index", fontsize=10.5)
    ax2.set_ylabel("||U_ΔWᵀ W₀ V_ΔW||_F / ||U_randᵀ W₀ V_rand||_F", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()

    fig.suptitle(
        "LoRA Paper Section 7.3 / Table 7: ΔW Amplifies Task-Specific Features in W₀",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _plot_subspace_similarity_heatmaps(
    phi_q: np.ndarray,
    phi_v: np.ndarray,
    phi_rand: np.ndarray,
    r_small: int,
    r_large: int,
    layer_idx: int,
    save_path: Path,
) -> Path:
    """Plot Figure 3–style Grassmann subspace similarity heatmaps (left-singular basis of B, Footnote 7)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), dpi=150)
    panels = [
        (phi_q, f"ΔW_q (Layer {layer_idx})\nφ(B_r={r_small}, B_r={r_large})"),
        (phi_v, f"ΔW_v (Layer {layer_idx})\nφ(B_r={r_small}, B_r={r_large})"),
        (phi_rand, f"Random Gaussian Control\nφ(Rand_{r_small}, Rand_{r_large})"),
    ]

    for ax, (mat, title) in zip(axes, panels):
        sns.heatmap(
            mat,
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            cmap="rocket",
            cbar=(ax is axes[-1]),
            xticklabels=max(1, r_large // 8),
            yticklabels=1,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"j (top-j dirs of r={r_large})", fontsize=9.5)
        ax.set_ylabel(f"i (top-i dirs of r={r_small})", fontsize=9.5)
        # 1-based ticks matching Figure 3 in the paper
        ax.set_yticklabels([str(i) for i in range(1, r_small + 1)], rotation=0)

    fig.suptitle(
        "LoRA Paper Section 7.2 / Figure 3: Grassmann Subspace Similarity Across Ranks",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def run_paper_analysis(cfg: DemoConfig, hw: HardwareProfile) -> dict[str, Any]:
    """Run Section 7.3 SVD Feature Amplification and Section 7.2 Subspace Similarity."""
    cfg.ensure_dirs()
    primary_r = cfg.lora.r
    primary_dir = cfg.adapter_path(primary_r)
    if not primary_dir.exists():
        raise FileNotFoundError(
            f"Primary adapter (r={primary_r}) not found at {primary_dir}. Run `train` first."
        )

    # Load base model on CPU for fast, exact float32 SVD computations
    base_model, _ = load_base_model(cfg.model.model_id, device=torch.device("cpu"), dtype=torch.float32)
    num_layers = len(base_model.model.layers)
    highlight_layer = (
        cfg.analysis.highlight_layer
        if cfg.analysis.highlight_layer is not None
        else num_layers // 2
    )

    primary_mats, scaling_p, r_p = _load_adapter_matrices(primary_dir)

    # Section 7.3: Feature amplification across all layers for q_proj & v_proj
    layer_rows: list[dict[str, Any]] = []
    for (layer_idx, proj), ab in sorted(primary_mats.items()):
        w0 = getattr(base_model.model.layers[layer_idx].self_attn, proj).weight.detach().float().cpu()
        delta_w = scaling_p * (ab["B"] @ ab["A"])
        stats = compute_feature_amplification(
            w0, delta_w, rank=r_p, seed=cfg.train.seed + layer_idx * 10 + (0 if proj == "q_proj" else 1)
        )
        layer_rows.append({"layer": layer_idx, "proj": proj, **stats})

    del base_model
    empty_cache(hw.torch_device)

    amp_plot = _plot_amplification_across_layers(
        layer_rows, cfg.plots_dir / "amplification_factor.png"
    )

    highlight_q = next(
        (r for r in layer_rows if r["layer"] == highlight_layer and r["proj"] == "q_proj"),
        layer_rows[0],
    )
    highlight_v = next(
        (r for r in layer_rows if r["layer"] == highlight_layer and r["proj"] == "v_proj"),
        layer_rows[-1],
    )

    # Section 7.2: Subspace similarity between r=8 and r=32
    subspace_result: dict[str, Any] = {"skipped": cfg.analysis.skip_second_rank}
    if not cfg.analysis.skip_second_rank:
        sec_r = cfg.analysis.secondary_rank
        sec_dir = cfg.adapter_path(sec_r)
        if not sec_dir.exists():
            # Train secondary adapter with identical alpha (Paper Section 4.1)
            train_lora_adapter(
                cfg,
                hw,
                rank=sec_r,
                alpha=cfg.lora.lora_alpha,
                save_plot=False,
            )

        sec_mats, _, r_s = _load_adapter_matrices(sec_dir)
        # Paper Footnote 7 & Appendix G: use left-singular unitary matrices of B (B^T has shape (r, d_out)).
        # Because B is initialized to 0, its column space captures 100% pure learned task directions
        # without the random initialization residual present in A on short fine-tuning runs.
        b_q_small = primary_mats[(highlight_layer, "q_proj")]["B"].T
        b_q_large = sec_mats[(highlight_layer, "q_proj")]["B"].T
        b_v_small = primary_mats[(highlight_layer, "v_proj")]["B"].T
        b_v_large = sec_mats[(highlight_layer, "v_proj")]["B"].T

        phi_q = compute_subspace_similarity_matrix(b_q_small, b_q_large)
        phi_v = compute_subspace_similarity_matrix(b_v_small, b_v_large)

        # Random Gaussian control with identical shapes (using q_proj ambient dim)
        gen = torch.Generator().manual_seed(cfg.train.seed)
        rand_small = torch.randn(b_q_small.shape, generator=gen)
        rand_large = torch.randn(b_q_large.shape, generator=gen)
        phi_rand = compute_subspace_similarity_matrix(rand_small, rand_large)

        subspace_plot = _plot_subspace_similarity_heatmaps(
            phi_q=phi_q,
            phi_v=phi_v,
            phi_rand=phi_rand,
            r_small=r_p,
            r_large=r_s,
            layer_idx=highlight_layer,
            save_path=cfg.plots_dir / "subspace_similarity.png",
        )

        # Compute mean top-1 overlap across all layers for robustness
        q_top1_all = [
            float(
                compute_subspace_similarity_matrix(
                    primary_mats[(l, "q_proj")]["B"].T, sec_mats[(l, "q_proj")]["B"].T
                )[0, 0]
            )
            for l in range(num_layers)
        ]
        v_top1_all = [
            float(
                compute_subspace_similarity_matrix(
                    primary_mats[(l, "v_proj")]["B"].T, sec_mats[(l, "v_proj")]["B"].T
                )[0, 0]
            )
            for l in range(num_layers)
        ]

        subspace_result = {
            "skipped": False,
            "basis": "left_singular_B (Paper Footnote 7 & Appendix G)",
            "r_small": r_p,
            "r_large": r_s,
            "highlight_layer": highlight_layer,
            "highlight_q_top1_phi": round(float(phi_q[0, 0]), 4),
            "highlight_q_top1_in_all_large": round(float(phi_q[0, -1]), 4),
            "highlight_v_top1_phi": round(float(phi_v[0, 0]), 4),
            "highlight_v_top1_in_all_large": round(float(phi_v[0, -1]), 4),
            "random_control_top1_phi": round(float(phi_rand[0, 0]), 4),
            "random_control_top1_in_all_large": round(float(phi_rand[0, -1]), 4),
            "mean_all_layers_q_top1_phi": round(float(np.mean(q_top1_all)), 4),
            "mean_all_layers_v_top1_phi": round(float(np.mean(v_top1_all)), 4),
            "plot_path": str(subspace_plot),
        }

    mean_amp_q = float(np.mean([r["amplification_factor"] for r in layer_rows if r["proj"] == "q_proj"]))
    mean_amp_v = float(np.mean([r["amplification_factor"] for r in layer_rows if r["proj"] == "v_proj"]))
    mean_corr_q = float(np.mean([r["correlation_vs_random_x"] for r in layer_rows if r["proj"] == "q_proj"]))
    mean_corr_v = float(np.mean([r["correlation_vs_random_x"] for r in layer_rows if r["proj"] == "v_proj"]))

    payload = {
        "highlight_layer": highlight_layer,
        "num_layers": num_layers,
        "table7_highlight": {
            "q_proj": highlight_q,
            "v_proj": highlight_v,
        },
        "all_layers_summary": {
            "mean_amplification_q_proj": round(mean_amp_q, 2),
            "mean_amplification_v_proj": round(mean_amp_v, 2),
            "mean_corr_vs_random_q_proj": round(mean_corr_q, 2),
            "mean_corr_vs_random_v_proj": round(mean_corr_v, 2),
        },
        "amplification_plot_path": str(amp_plot),
        "layer_rows": layer_rows,
        "subspace_similarity": subspace_result,
    }

    (cfg.metrics_dir / "paper_analysis.json").write_text(json.dumps(payload, indent=2))
    return payload
