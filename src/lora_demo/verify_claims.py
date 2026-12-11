"""Phase 6: Prove all core claims from the LoRA paper on Apple Silicon MPS.

1. Quality Jump (Before vs. After on fixed prompts + 50 held-out eval examples)
2. Checkpoint Size Reduction (adapter_model.safetensors vs full 1B model + 100-task scaling)
3. Zero Additional Inference Latency (merge_and_unload() mathematical equivalence + MPS timing)
4. Hot Adapter Swapping (disable_adapter() / enable_adapter() in-place without reloading base weights)
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from lora_demo.config import DemoConfig
from lora_demo.data import load_eval_splits
from lora_demo.device import HardwareProfile, empty_cache, sync_device, timed_call
from lora_demo.evaluate import evaluate_model, generate_sql
from lora_demo.model import load_base_model, load_trained_adapter


def measure_checkpoint_sizes(
    cfg: DemoConfig,
    base_model: torch.nn.Module,
    dtype: torch.dtype,
    rank: int | None = None,
) -> dict[str, Any]:
    """Compare on-disk LoRA adapter size against the full base model footprint."""
    adapter_dir = cfg.adapter_path(rank)
    weights_file = adapter_dir / "adapter_model.safetensors"
    if not weights_file.exists():
        bin_file = adapter_dir / "adapter_model.bin"
        weights_file = bin_file if bin_file.exists() else weights_file

    adapter_bytes = weights_file.stat().st_size if weights_file.exists() else 0
    total_folder_bytes = sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file())

    base_params = sum(p.numel() for p in base_model.parameters())
    bytes_per_param = torch.tensor([], dtype=dtype).element_size()
    base_bytes = base_params * bytes_per_param

    adapter_mb = adapter_bytes / (1024**2)
    base_mb = base_bytes / (1024**2)
    compression_ratio = (base_bytes / adapter_bytes) if adapter_bytes > 0 else 0.0

    # Paper Footnote 4 multi-task storage comparison (100 specialized tasks)
    storage_100_full_gb = (100 * base_bytes) / (1024**3)
    storage_100_lora_gb = (base_bytes + 100 * adapter_bytes) / (1024**3)

    return {
        "adapter_weights_file": str(weights_file),
        "adapter_weights_mb": round(adapter_mb, 3),
        "adapter_folder_total_mb": round(total_folder_bytes / (1024**2), 3),
        "base_model_params": base_params,
        "base_model_size_mb": round(base_mb, 2),
        "base_model_size_gb": round(base_bytes / (1024**3), 3),
        "compression_ratio_x": round(compression_ratio, 1),
        "storage_100_tasks_full_ft_gb": round(storage_100_full_gb, 2),
        "storage_100_tasks_lora_gb": round(storage_100_lora_gb, 2),
    }


@torch.inference_mode()
def benchmark_forward_latency(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    trials: int = 50,
) -> dict[str, Any]:
    """Measure synchronized single-forward-pass latency (Table 1 online inference regime)."""
    model.eval()
    for _ in range(warmup):
        _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    sync_device(device)

    latencies_ms: list[float] = []
    for _ in range(trials):
        _, elapsed_ms = timed_call(
            device,
            lambda: model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False),
        )
        latencies_ms.append(elapsed_ms)

    return {
        "mean_ms": round(statistics.mean(latencies_ms), 3),
        "median_ms": round(statistics.median(latencies_ms), 3),
        "std_ms": round(statistics.stdev(latencies_ms), 3) if len(latencies_ms) > 1 else 0.0,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "trials": trials,
        "raw_ms": [round(v, 3) for v in latencies_ms],
    }


def _plot_before_after_metrics(
    baseline_summary: dict[str, Any],
    lora_summary: dict[str, Any],
    save_path: Path,
) -> Path:
    """Create grouped bar chart comparing Untouched Base vs. LoRA on all SQL metrics."""
    labels = ["Raw SQL\nFormat Compliance", "SQLite Schema\nValid (Compiles)", "Exact Normalized\nSQL Match"]
    base_vals = [
        baseline_summary["raw_format_pct"],
        baseline_summary["sqlite_valid_pct"],
        baseline_summary["exact_match_pct"],
    ]
    lora_vals = [
        lora_summary["raw_format_pct"],
        lora_summary["sqlite_valid_pct"],
        lora_summary["exact_match_pct"],
    ]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    bars1 = ax.bar(x - width / 2, base_vals, width, label="Base Llama 3.2 1B (Before)", color="#94a3b8")
    bars2 = ax.bar(x + width / 2, lora_vals, width, label="LoRA Fine-Tuned (After, r=8)", color="#16a34a")

    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_title(
        f"NL-to-SQL Quality Jump: Base vs. LoRA (n={lora_summary['count']} Held-Out Queries)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def _plot_latency_comparison(latency_data: dict[str, Any], save_path: Path) -> Path:
    """Plot Base vs. Unmerged LoRA vs. Merged LoRA single-forward-pass latency."""
    names = ["Base Model\n(W_0)", "Unmerged LoRA\n(W_0 + BAx)", "Merged LoRA\n(W = W_0 + BA)"]
    keys = ["base", "unmerged_lora", "merged_lora"]
    means = [latency_data[k]["mean_ms"] for k in keys]
    stds = [latency_data[k]["std_ms"] for k in keys]
    colors = ["#475569", "#dc2626", "#16a34a"]

    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=150)
    bars = ax.bar(names, means, yerr=stds, capsize=6, color=colors, width=0.5, alpha=0.92)

    base_mean = means[0]
    ax.axhline(base_mean, color="#475569", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.set_ylabel("Forward Pass Latency (ms)", fontsize=11)
    ax.set_ylim(0, max(means) * 1.32)
    ax.set_title(
        f"Zero-Latency Merge Proof on Apple Silicon MPS (Batch=1, SeqLen={latency_data['seq_len']}, {latency_data['trials']} trials)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for idx, bar in enumerate(bars):
        m = means[idx]
        delta_pct = ((m - base_mean) / base_mean) * 100.0 if base_mean > 0 else 0.0
        tag = "baseline" if idx == 0 else f"{delta_pct:+.1f}%"
        ax.annotate(
            f"{m:.2f} ms\n({tag})",
            xy=(bar.get_x() + bar.get_width() / 2, m + stds[idx]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def _select_hot_swap_prompt(
    baseline_eval: dict[str, Any],
    lora_eval: dict[str, Any],
    eval_samples: list[dict[str, Any]],
    fixed_prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select the clearest held-out contrast for hot adapter swapping.

    Prioritizes a held-out sample where the untouched base model fails both raw SQL
    formatting and SQLite compilation (e.g. Markdown fence) while LoRA produces an
    exact normalized SQL match. Falls back to the first exact-match gain.
    """
    sample_by_id = {s["id"]: s for s in eval_samples}
    lora_by_id = {r["id"]: r for r in lora_eval["eval_results"]}

    for base_row in baseline_eval["eval_results"]:
        sid = base_row["id"]
        lora_row = lora_by_id.get(sid)
        if not lora_row or sid not in sample_by_id:
            continue
        if (not base_row["raw_format_ok"]) and (not base_row["sqlite_valid"]) and lora_row["exact_match"]:
            return sample_by_id[sid]

    for base_row in baseline_eval["eval_results"]:
        sid = base_row["id"]
        lora_row = lora_by_id.get(sid)
        if lora_row and sid in sample_by_id and (not base_row["exact_match"]) and lora_row["exact_match"]:
            return sample_by_id[sid]

    return fixed_prompts[0]


def verify_all_claims(cfg: DemoConfig, hw: HardwareProfile) -> dict[str, Any]:
    """Execute all four Phase 6 paper claim verifications and persist reports + charts."""
    cfg.ensure_dirs()
    fixed_prompts, eval_samples = load_eval_splits(cfg)

    # Load baseline results if already recorded at the current eval size; otherwise recompute
    baseline_path = cfg.metrics_dir / "baseline_eval.json"
    baseline_eval = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    if not baseline_eval or baseline_eval.get("summary", {}).get("count") != len(eval_samples):
        base_model_tmp, tok_tmp = load_base_model(cfg.model.model_id, hw.torch_device, hw.torch_dtype)
        baseline_eval = evaluate_model(
            base_model_tmp,
            tok_tmp,
            fixed_prompts,
            eval_samples,
            device=hw.torch_device,
            max_new_tokens=cfg.eval.max_new_tokens,
            save_path=baseline_path,
            label="base_untouched",
            bootstrap_samples=cfg.eval.bootstrap_samples,
            confidence=cfg.eval.confidence,
            seed=cfg.train.seed,
        )
        del base_model_tmp
        empty_cache(hw.torch_device)

    # Load frozen base + trained LoRA adapter (r=8 by default)
    peft_model, tokenizer = load_trained_adapter(cfg, hw.torch_device, hw.torch_dtype, rank=cfg.lora.r)

    # 1. Quality Jump ("After" evaluation)
    lora_eval_path = cfg.metrics_dir / "lora_eval.json"
    lora_eval = evaluate_model(
        peft_model,
        tokenizer,
        fixed_prompts,
        eval_samples,
        device=hw.torch_device,
        max_new_tokens=cfg.eval.max_new_tokens,
        save_path=lora_eval_path,
        label=f"lora_r{cfg.lora.r}",
        bootstrap_samples=cfg.eval.bootstrap_samples,
        confidence=cfg.eval.confidence,
        seed=cfg.train.seed,
    )
    metrics_plot = _plot_before_after_metrics(
        baseline_eval["summary"],
        lora_eval["summary"],
        cfg.plots_dir / "before_after_metrics.png",
    )

    # 2. Hot Adapter Swapping (Claim 4 — done before merge_and_unload consumes the adapter)
    swap_prompt = _select_hot_swap_prompt(baseline_eval, lora_eval, eval_samples, fixed_prompts)
    t0 = time.perf_counter()
    with peft_model.disable_adapter():
        disable_switch_ms = (time.perf_counter() - t0) * 1000.0
        base_toggle_out = generate_sql(
            peft_model, tokenizer, swap_prompt, hw.torch_device, max_new_tokens=cfg.eval.max_new_tokens
        )
    t1 = time.perf_counter()
    # Adapter automatically re-enabled upon exiting context
    enable_switch_ms = (time.perf_counter() - t1) * 1000.0
    lora_toggle_out = generate_sql(
        peft_model, tokenizer, swap_prompt, hw.torch_device, max_new_tokens=cfg.eval.max_new_tokens
    )

    if (not base_toggle_out["raw_format_ok"]) and lora_toggle_out["exact_match"]:
        change_summary = (
            "Base wrapped SQL in Markdown (SQLite rejected); "
            "LoRA returned clean raw SQL matching the reference."
        )
    elif (not base_toggle_out["exact_match"]) and lora_toggle_out["exact_match"]:
        change_summary = "Base missed the reference SQL; LoRA produced an exact normalized match."
    else:
        change_summary = "Adapter toggle changed model output without reloading base weights."

    hot_swap_proof = {
        "prompt_id": swap_prompt["id"],
        "context": swap_prompt["context"],
        "question": swap_prompt["question"],
        "gold_sql": swap_prompt["answer"],
        "toggle_disable_ms": round(disable_switch_ms, 4),
        "toggle_enable_ms": round(enable_switch_ms, 4),
        "adapter_disabled_output": base_toggle_out["prediction"],
        "adapter_enabled_output": lora_toggle_out["prediction"],
        "base_raw_format_ok": base_toggle_out["raw_format_ok"],
        "base_sqlite_valid": base_toggle_out["sqlite_valid"],
        "base_exact_match": base_toggle_out["exact_match"],
        "lora_raw_format_ok": lora_toggle_out["raw_format_ok"],
        "lora_sqlite_valid": lora_toggle_out["sqlite_valid"],
        "lora_exact_match": lora_toggle_out["exact_match"],
        "change_summary": change_summary,
        "outputs_differ": base_toggle_out["prediction"] != lora_toggle_out["prediction"],
    }

    # 3. Benchmark Base vs. Unmerged LoRA vs. Merged LoRA (Claim 3 — Table 1 & Section 4.1)
    sample_seq_ids = torch.randint(
        low=10,
        high=min(1000, tokenizer.vocab_size - 1),
        size=(1, cfg.eval.latency_seq_len),
        device=hw.torch_device,
    )
    sample_mask = torch.ones_like(sample_seq_ids)

    # Benchmark Unmerged LoRA
    unmerged_lat = benchmark_forward_latency(
        peft_model,
        sample_seq_ids,
        sample_mask,
        device=hw.torch_device,
        warmup=cfg.eval.latency_warmup_runs,
        trials=cfg.eval.latency_trials,
    )

    # Capture layer 0 q_proj W_0, A, B before merge to prove exact mathematical W_0 + (alpha/r) BA
    q0 = peft_model.base_model.model.model.layers[0].self_attn.q_proj
    w0_before = q0.base_layer.weight.detach().float().cpu().clone()
    a0 = q0.lora_A["default"].weight.detach().float().cpu().clone()
    b0 = q0.lora_B["default"].weight.detach().float().cpu().clone()
    scaling = float(q0.scaling["default"])
    expected_w_merged = w0_before + scaling * (b0 @ a0)

    # Merge W_0 + (alpha/r) * BA in place and unload adapter wrappers
    merged_model = peft_model.merge_and_unload()
    merged_model.to(hw.torch_device)

    w_merged_actual = merged_model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu()
    merge_frobenius_err = float((w_merged_actual - expected_w_merged).norm().item())
    merge_rel_err = merge_frobenius_err / max(float(expected_w_merged.norm().item()), 1e-12)

    # Verify merged model generates identical SQL to unmerged LoRA on fixed prompt #0
    merged_pred_check = generate_sql(
        merged_model, tokenizer, swap_prompt, hw.torch_device, max_new_tokens=cfg.eval.max_new_tokens
    )

    # Benchmark Merged LoRA
    merged_lat = benchmark_forward_latency(
        merged_model,
        sample_seq_ids,
        sample_mask,
        device=hw.torch_device,
        warmup=cfg.eval.latency_warmup_runs,
        trials=cfg.eval.latency_trials,
    )

    # Checkpoint Size Proof (Claim 2) using merged_model's base parameter count
    size_proof = measure_checkpoint_sizes(cfg, merged_model, dtype=hw.torch_dtype, rank=cfg.lora.r)

    # Release merged model and load pure untouched base model for clean Base latency benchmark
    del merged_model, peft_model
    empty_cache(hw.torch_device)

    pure_base, _ = load_base_model(cfg.model.model_id, hw.torch_device, hw.torch_dtype)
    base_lat = benchmark_forward_latency(
        pure_base,
        sample_seq_ids,
        sample_mask,
        device=hw.torch_device,
        warmup=cfg.eval.latency_warmup_runs,
        trials=cfg.eval.latency_trials,
    )
    del pure_base
    empty_cache(hw.torch_device)

    unmerged_overhead_pct = ((unmerged_lat["mean_ms"] - base_lat["mean_ms"]) / base_lat["mean_ms"]) * 100.0
    merged_overhead_pct = ((merged_lat["mean_ms"] - base_lat["mean_ms"]) / base_lat["mean_ms"]) * 100.0

    latency_proof = {
        "seq_len": cfg.eval.latency_seq_len,
        "trials": cfg.eval.latency_trials,
        "base": {k: v for k, v in base_lat.items() if k != "raw_ms"},
        "unmerged_lora": {k: v for k, v in unmerged_lat.items() if k != "raw_ms"},
        "merged_lora": {k: v for k, v in merged_lat.items() if k != "raw_ms"},
        "unmerged_overhead_pct": round(unmerged_overhead_pct, 2),
        "merged_overhead_pct": round(merged_overhead_pct, 2),
        "merge_weight_frobenius_err": round(merge_frobenius_err, 6),
        "merge_weight_relative_err": round(merge_rel_err, 8),
        "merged_output_matches_unmerged": (
            merged_pred_check["prediction"] == lora_toggle_out["prediction"]
        ),
    }

    latency_plot = _plot_latency_comparison(latency_proof, cfg.plots_dir / "latency_comparison.png")

    result = {
        "quality_comparison": {
            "baseline_summary": baseline_eval["summary"],
            "lora_summary": lora_eval["summary"],
            "fixed_before_after": [
                {
                    "id": b["id"],
                    "category": b.get("category", ""),
                    "question": b["question"],
                    "gold_sql": b["gold_sql"],
                    "base_prediction": b["prediction"],
                    "lora_prediction": a["prediction"],
                    "base_exact": b["exact_match"],
                    "lora_exact": a["exact_match"],
                    "base_sqlite_valid": b["sqlite_valid"],
                    "lora_sqlite_valid": a["sqlite_valid"],
                    "base_latency_ms": b["latency_ms"],
                    "lora_latency_ms": a["latency_ms"],
                }
                for b, a in zip(baseline_eval["fixed_results"], lora_eval["fixed_results"])
            ],
            "plot_path": str(metrics_plot),
        },
        "checkpoint_size": size_proof,
        "latency_and_merge": {
            **latency_proof,
            "plot_path": str(latency_plot),
        },
        "hot_swap": hot_swap_proof,
    }

    (cfg.metrics_dir / "verify_claims.json").write_text(json.dumps(result, indent=2))
    return result
