"""Generate a consolidated Markdown summary report (`outputs/DEMO_REPORT.md`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lora_demo.config import DemoConfig


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _md_escape(text: str) -> str:
    return text.replace("\n", " ").replace("|", "\\|").strip()


def generate_demo_report(cfg: DemoConfig) -> Path:
    """Compile all persisted phase metrics and plots into `outputs/DEMO_REPORT.md`."""
    hw = _load_json(cfg.metrics_dir / "hardware_check.json")
    inspect = _load_json(cfg.metrics_dir / "lora_inspect.json")
    train = _load_json(cfg.metrics_dir / f"train_history_r{cfg.lora.r}.json")
    verify = _load_json(cfg.metrics_dir / "verify_claims.json")
    analysis = _load_json(cfg.metrics_dir / "paper_analysis.json")

    lines: list[str] = [
        "# LoRA Paper Demonstration Report (Meta Llama 3.2 1B on Apple Silicon)",
        "",
        "Empirical local reproduction of **Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685v2`)** on **Natural Language to SQL** (`b-mc2/sql-create-context`).",
        "",
    ]

    if hw:
        lines.extend(
            [
                "## Phase 1: Hardware & Precision Profile",
                "",
                "| Property | Value |",
                "| --- | --- |",
                f"| Chip | {hw['chip']} |",
                f"| Unified Memory | {hw['unified_memory_gb']} GB |",
                f"| PyTorch / Device | `torch {hw['torch_version']}` on `{hw['device']}` |",
                f"| Precision | `{hw['dtype_name']}` (bf16 verified: `{hw['bf16_verified']}`) |",
                f"| Base Model | `{cfg.model.model_id}` |",
                "",
            ]
        )

    if inspect:
        pa = inspect["parameter_audit"]
        zi = inspect["zero_init_check"]
        lines.extend(
            [
                "## Phase 4: LoRA Parameter Audit & Zero-Init Identity (Section 4.1–4.2)",
                "",
                f"- **Total Parameters:** `{pa['total_params']:,}`",
                f"- **Frozen Base Parameters ($W_0$):** `{pa['frozen_params']:,}`",
                f"- **Trainable LoRA Parameters ($A, B$):** `{pa['trainable_params']:,}` (**{pa['trainable_pct']}%**)",
                f"- **Analytical Formula Match:** `{pa['analytical_matches_actual']}` (`{pa['analytical_lora_params']:,}` across `{pa['num_adapted_linear_layers']}` linear projections)",
                f"- **Step-0 Identity ($B = 0 \\implies \\Delta W = 0$):** max $|B| = {zi['max_lora_B_abs']}$, max logit diff $= {zi['max_logit_abs_diff']}$ (verified: `{zi['zero_init_verified']}`)",
                "",
            ]
        )

    if train:
        lines.extend(
            [
                "## Phase 5: Fine-Tuning Convergence (`SFTTrainer`)",
                "",
                f"- **Config:** `r={train['rank']}`, `alpha={train['lora_alpha']}`, `targets={train['target_modules']}`, `lr={cfg.train.learning_rate}`, `epochs={train['epochs']}`, `samples={train['train_samples']}`",
                f"- **Training Loss:** `{train['initial_loss']}` → `{train['final_loss']}` over `{train['global_steps']}` optimizer steps",
                f"- **Wall-Clock Time:** `{train['elapsed_seconds']}s` (`{train['samples_per_second']}` samples/s)",
                f"- **Peak/Post-Train Accelerator Memory:** `{train['memory_mb']['allocated_mb']} MB` allocated (`{train['memory_mb']['driver_mb']} MB` driver)",
                "",
                "![Training Loss](plots/training_loss.png)",
                "",
            ]
        )

    if verify:
        q = verify["quality_comparison"]
        b_sum = q["baseline_summary"]
        l_sum = q["lora_summary"]
        sz = verify["checkpoint_size"]
        lat = verify["latency_and_merge"]
        sw = verify["hot_swap"]

        lines.extend(
            [
                "## Phase 6: Proving All Claims from the Paper",
                "",
                "### 1. Quality Jump (Before vs. After on Held-Out SQL Queries)",
                "",
                f"| Metric (n={l_sum['count']}) | Base Model (Before) | LoRA r={cfg.lora.r} (After) | Gain |",
                "| --- | --- | --- | --- |",
                f"| Raw SQL Format Compliance | {b_sum['raw_format_pct']}% | **{l_sum['raw_format_pct']}%** | +{l_sum['raw_format_pct'] - b_sum['raw_format_pct']:.1f} pp |",
                f"| SQLite Schema-Valid (Compiles) | {b_sum['sqlite_valid_pct']}% | **{l_sum['sqlite_valid_pct']}%** | +{l_sum['sqlite_valid_pct'] - b_sum['sqlite_valid_pct']:.1f} pp |",
                f"| Exact Normalized SQL Match | {b_sum['exact_match_pct']}% | **{l_sum['exact_match_pct']}%** | +{l_sum['exact_match_pct'] - b_sum['exact_match_pct']:.1f} pp |",
                "",
                "![Before vs After Metrics](plots/before_after_metrics.png)",
                "",
                "#### Side-by-Side Fixed Demo Prompts",
                "",
                "| # | Category | Question | Gold SQL | Base Output (Before) | LoRA Output (After) |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for idx, row in enumerate(q["fixed_before_after"], start=1):
            lines.append(
                f"| {idx} | `{row['category']}` | {_md_escape(row['question'])} | "
                f"`{_md_escape(row['gold_sql'])}` | `{_md_escape(row['base_prediction'][:140])}` | "
                f"`{_md_escape(row['lora_prediction'][:140])}` |"
            )

        lines.extend(
            [
                "",
                "### 2. Checkpoint Size Proof (Section 4.2 & Footnote 4)",
                "",
                f"- **Base Llama 3.2 1B (`bf16`):** `{sz['base_model_size_gb']} GB` (`{sz['base_model_size_mb']} MB`)",
                f"- **Saved LoRA Adapter (`adapter_model.safetensors`):** **`{sz['adapter_weights_mb']} MB`** (**{sz['compression_ratio_x']}× smaller**)",
                f"- **100 Specialized Tasks Storage:** `{sz['storage_100_tasks_full_ft_gb']} GB` (Full FT) vs. **`{sz['storage_100_tasks_lora_gb']} GB`** (1 Base + 100 LoRA adapters)",
                "",
                "### 3. Zero Additional Inference Latency (`merge_and_unload()`, Section 4.1 & Table 1)",
                "",
                f"| Model State (Batch=1, SeqLen={lat['seq_len']}, {lat['trials']} trials) | Mean Latency (ms) | Std (ms) | Overhead vs. Base |",
                "| --- | --- | --- | --- |",
                f"| Base Model ($W_0$) | {lat['base']['mean_ms']} | {lat['base']['std_ms']} | baseline |",
                f"| Unmerged LoRA ($W_0 x + \\frac{{\\alpha}}{{r}} B A x$) | {lat['unmerged_lora']['mean_ms']} | {lat['unmerged_lora']['std_ms']} | {lat['unmerged_overhead_pct']:+.2f}% |",
                f"| **Merged LoRA ($W = W_0 + \\frac{{\\alpha}}{{r}} BA$)** | **{lat['merged_lora']['mean_ms']}** | **{lat['merged_lora']['std_ms']}** | **{lat['merged_overhead_pct']:+.2f}%** |",
                "",
                f"- **Exact Weight Equivalence:** $\\|W_{{\\text{{merged}}}} - (W_0 + \\frac{{\\alpha}}{{r}} BA)\\|_F = {lat['merge_weight_frobenius_err']}$ (relative error `{lat['merge_weight_relative_err']}`)",
                f"- **Greedy Output Equivalence (Merged == Unmerged):** `{lat['merged_output_matches_unmerged']}`",
                "",
                "![Latency Comparison](plots/latency_comparison.png)",
                "",
                "### 4. Hot Adapter Swapping (No Model Reload)",
                "",
                f"- **Disable / Enable Toggle Time:** `{sw['toggle_disable_ms']} ms` / `{sw['toggle_enable_ms']} ms`",
                f"- **Question:** {_md_escape(sw['question'])}",
                f"- **Adapter Disabled (Base):** `{_md_escape(sw['adapter_disabled_output'][:180])}`",
                f"- **Adapter Enabled (LoRA):** `{_md_escape(sw['adapter_enabled_output'][:180])}`",
                "",
            ]
        )

    if analysis:
        hq = analysis["table7_highlight"]["q_proj"]
        hv = analysis["table7_highlight"]["v_proj"]
        al = analysis["all_layers_summary"]
        lines.extend(
            [
                f"## Section 7 Paper Proofs: Understanding Low-Rank Updates (Layer {analysis['highlight_layer']}/{analysis['num_layers']})",
                "",
                "### Table 7 Reproduction: SVD Feature Amplification Factor (Section 7.3 & Appendix H.4)",
                "",
                "| Matrix | $\\|W_0\\|_F$ | $\\|\\Delta W\\|_F$ | $\\|U_{\\Delta W}^\\top W_0 V_{\\Delta W}\\|_F$ | $\\|U_{W_0}^\\top W_0 V_{W_0}\\|_F$ | $\\|U_{\\text{rand}}^\\top W_0 V_{\\text{rand}}\\|_F$ | Amplification Factor | Corr vs. Random |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                f"| `q_proj` (L{hq['layer']}) | {hq['w0_frobenius']} | {hq['delta_w_frobenius']} | {hq['proj_on_delta_w']} | {hq['proj_on_w0_top_r']} | {hq['proj_on_random']} | **{hq['amplification_factor']}×** | {hq['correlation_vs_random_x']}× |",
                f"| `v_proj` (L{hv['layer']}) | {hv['w0_frobenius']} | {hv['delta_w_frobenius']} | {hv['proj_on_delta_w']} | {hv['proj_on_w0_top_r']} | {hv['proj_on_random']} | **{hv['amplification_factor']}×** | {hv['correlation_vs_random_x']}× |",
                "",
                f"- **All-Layer Mean Amplification:** `q_proj = {al['mean_amplification_q_proj']}×`, `v_proj = {al['mean_amplification_v_proj']}×`",
                f"- **All-Layer Mean Correlation vs. Random:** `q_proj = {al['mean_corr_vs_random_q_proj']}×`, `v_proj = {al['mean_corr_vs_random_v_proj']}×`",
                "",
                "![Amplification Factor](plots/amplification_factor.png)",
                "",
            ]
        )

        sub = analysis["subspace_similarity"]
        if not sub.get("skipped", True):
            lines.extend(
                [
                    "### Figure 3 Reproduction: Grassmann Subspace Similarity $\\phi(B_{r_1}, B_{r_2}, i, j)$ (Section 7.2, Footnote 7 & Eq. 4)",
                    "",
                    f"- **Basis:** Left-singular unitary matrices of zero-initialized $B$ (Hu et al., 2021, Footnote 7 & Appendix G)",
                    f"- **Compared Ranks:** `r={sub['r_small']}` vs. `r={sub['r_large']}` (Layer {sub['highlight_layer']})",
                    f"- **Top-1 Singular Direction Overlap $\\phi(1, 1)$:** `ΔW_q = {sub['highlight_q_top1_phi']}`, `ΔW_v = {sub['highlight_v_top1_phi']}` vs. Random Gaussian `{sub['random_control_top1_phi']}`",
                    f"- **Top-1 Contained in Full $r={sub['r_large']}$ Subspace $\\phi(1, {sub['r_large']})$:** `ΔW_q = {sub['highlight_q_top1_in_all_large']}`, `ΔW_v = {sub['highlight_v_top1_in_all_large']}` vs. Random `{sub['random_control_top1_in_all_large']}`",
                    f"- **Mean Top-1 Overlap Across All {analysis['num_layers']} Layers:** `ΔW_q = {sub['mean_all_layers_q_top1_phi']}`, `ΔW_v = {sub['mean_all_layers_v_top1_phi']}`",
                    "",
                    "![Subspace Similarity](plots/subspace_similarity.png)",
                    "",
                ]
            )

    report_path = cfg.output_dir / "DEMO_REPORT.md"
    report_path.write_text("\n".join(lines))
    return report_path
