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
    quality = _load_json(cfg.metrics_dir / "quality_matrix.json")
    ranks = _load_json(cfg.metrics_dir / "rank_sweep.json")
    peft = _load_json(cfg.metrics_dir / "peft_baselines.json")
    seeds = _load_json(cfg.metrics_dir / "seed_variance.json")
    swap = _load_json(cfg.metrics_dir / "adapter_swap.json")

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

    if quality:
        lines.extend(
            [
                "## Phase 6.5: Comparative Quality Matrix (Full FT + PEFT Baselines)",
                "",
                f"All methods evaluated on the same `n={quality['eval_count']}` held-out queries.",
                "",
                "| Method | Trainable Params | Exact Match | 95% CI | SQLite Valid | Peak Mem (MB) | Adapter/Model (MB) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in quality["rows"]:
            params = f"{row['trainable_params']:,}" if row.get("trainable_params") else "0"
            ci = row.get("exact_match_ci95") or "n/a"
            peak = row.get("peak_memory_mb")
            lines.append(
                f"| {row['label']} | {params} | **{row['exact_match_pct']}%** | {ci} | "
                f"{row['sqlite_valid_pct']}% | {peak if peak is not None else 'n/a'} | {row.get('adapter_mb')} |"
            )

        ft_delta = quality["deltas"]["lora_vs_full_ft"]["exact_match"]
        base_delta = quality["deltas"]["lora_vs_base"]["exact_match"]
        lines.extend(["", "**Paired bootstrap deltas (exact match):**", ""])
        if base_delta:
            lines.append(
                f"- **LoRA − Base:** `{base_delta['mean_diff_pct']} pp` "
                f"(95% CI [{100 * base_delta['ci_low']:.1f}, {100 * base_delta['ci_high']:.1f}], "
                f"significant=`{base_delta['significant']}`)"
            )
        if ft_delta:
            lines.append(
                f"- **LoRA − Full FT:** `{ft_delta['mean_diff_pct']} pp` "
                f"(95% CI [{100 * ft_delta['ci_low']:.1f}, {100 * ft_delta['ci_high']:.1f}], "
                f"significant=`{ft_delta['significant']}`)"
            )
        else:
            lines.append("- **LoRA − Full FT:** not available (full fine-tuning did not run).")
        lines.extend(["", "![Quality Matrix](plots/quality_matrix.png)", ""])

    if ranks and ranks.get("rows"):
        lines.extend(
            [
                "## Phase 6.6: Rank Sweep (Downstream Quality)",
                "",
                "| Rank | Trainable Params | Exact Match | 95% CI | SQLite Valid |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for row in sorted(ranks["rows"], key=lambda r: r["rank"]):
            params = f"{row['trainable_params']:,}" if row.get("trainable_params") else "?"
            lines.append(
                f"| r={row['rank']} | {params} | **{row['exact_match_pct']}%** | "
                f"{row.get('exact_match_ci95')} | {row['sqlite_valid_pct']}% |"
            )
        lines.extend(
            [
                "",
                "_α is scaled with r so α/r stays fixed at the primary value, isolating rank from update magnitude._",
                "",
                "![Rank Sweep](plots/rank_sweep.png)",
                "",
            ]
        )

    if peft and peft.get("rows"):
        lines.extend(
            [
                "## Phase 6.7: PEFT Method Comparison (not Houlsby adapters)",
                "",
                "| Method | Trainable Params | Exact Match | 95% CI |",
                "| --- | --- | --- | --- |",
            ]
        )
        for row in peft["rows"]:
            params = f"{row['trainable_params']:,}" if row.get("trainable_params") else "?"
            lines.append(
                f"| {row['label']} | {params} | **{row['exact_match_pct']}%** | {row.get('exact_match_ci95')} |"
            )
        lines.extend(
            [
                "",
                "_Scope: Prefix Tuning and IA3 are substituted for the paper's Houlsby adapters; "
                "they are the same family of parameter-efficient methods but not identical baselines._",
                "",
                "![PEFT Baselines](plots/peft_baselines.png)",
                "",
            ]
        )

    if seeds and seeds.get("per_seed"):
        lines.extend(
            [
                f"## Phase 6.8: Seed Variance (r={seeds['rank']} LoRA)",
                "",
                "| Metric | Mean | Std | Per-Seed Values |",
                "| --- | --- | --- | --- |",
            ]
        )
        for metric, agg in seeds["aggregate"].items():
            lines.append(f"| {metric} | {agg['mean']} | {agg['std']} | {agg['values']} |")
        lines.extend(
            [
                "",
                "_MPS seeds are not bit-exact; this quantifies run-to-run spread rather than claiming determinism._",
                "",
            ]
        )

    if swap:
        lines.extend(
            [
                "## Phase 6.9: Two-Task Adapter Swap (no base reload)",
                "",
                f"- **Base weights unchanged:** `{swap['base_weights_unchanged']}`",
                f"- **Disk load (`load_adapter`):** `{swap['load_adapter_ms']} ms`",
                f"- **In-memory activation (`set_adapter`):** `{swap['set_adapter_ms']} ms`",
                f"- **Swap back:** `{swap['swap_back_ms']} ms`",
                "",
                "| Prompt | SQL Adapter Output | Task-B Adapter Output | Differ |",
                "| --- | --- | --- | --- |",
                f"| SQL: {_md_escape(swap['sql_prompt']['question'])} | "
                f"`{_md_escape(swap['sql_prompt']['sql_adapter_output'][:140])}` | "
                f"`{_md_escape(swap['sql_prompt']['task_b_adapter_output'][:140])}` | "
                f"`{swap['sql_prompt']['outputs_differ']}` |",
                f"| Task-B: {_md_escape(swap['task_b_prompt']['instruction'])} | "
                f"`{_md_escape(swap['task_b_prompt']['sql_adapter_output'][:140])}` | "
                f"`{_md_escape(swap['task_b_prompt']['task_b_adapter_output'][:140])}` | "
                f"`{swap['task_b_prompt']['outputs_differ']}` |",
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
