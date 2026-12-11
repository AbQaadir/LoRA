"""Command-line interface for running each phase of the local LoRA paper demo."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from lora_demo.config import DemoConfig
from lora_demo.data import load_eval_splits, prepare_datasets
from lora_demo.device import detect_hardware, empty_cache, set_seed
from lora_demo.evaluate import evaluate_model
from lora_demo.full_finetune import FullFTOOM, evaluate_full_ft, train_full_ft
from lora_demo.model import (
    audit_lora_parameters,
    inject_lora,
    load_base_model,
    verify_zero_init_identity,
)
from lora_demo.paper_analysis import run_paper_analysis
from lora_demo.report import generate_demo_report
from lora_demo.sweeps import (
    build_quality_matrix,
    run_peft_baselines,
    run_rank_sweep,
    run_seed_variance,
)
from lora_demo.task_swap import run_task_swap
from lora_demo.train import train_lora_adapter
from lora_demo.verify_claims import verify_all_claims

console = Console()


def _build_config(args: argparse.Namespace) -> DemoConfig:
    cfg = DemoConfig()
    if getattr(args, "model", None):
        cfg.model.model_id = args.model
    if getattr(args, "output_dir", None):
        cfg.output_dir = Path(args.output_dir)
    if getattr(args, "rank", None) is not None:
        cfg.lora.r = args.rank
    if getattr(args, "alpha", None) is not None:
        cfg.lora.lora_alpha = args.alpha
    if getattr(args, "epochs", None) is not None:
        cfg.train.num_train_epochs = args.epochs
    if getattr(args, "train_samples", None) is not None:
        cfg.data.train_samples = args.train_samples
    if getattr(args, "eval_samples", None) is not None:
        cfg.data.eval_samples = args.eval_samples
    if getattr(args, "skip_second_rank", False):
        cfg.analysis.skip_second_rank = True
    if getattr(args, "secondary_rank", None) is not None:
        cfg.analysis.secondary_rank = args.secondary_rank
    if getattr(args, "full_ft_max_length", None) is not None:
        cfg.full_ft.max_length = args.full_ft_max_length
    if getattr(args, "task_b_samples", None) is not None:
        cfg.sweep.task_b_samples = args.task_b_samples
    return cfg


def cmd_check(cfg: DemoConfig) -> None:
    cfg.ensure_dirs()
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    (cfg.metrics_dir / "hardware_check.json").write_text(json.dumps(asdict(hw), indent=2))

    table = Table(title="Phase 1: Apple Silicon Hardware & PyTorch MPS Profile")
    table.add_column("Property", style="cyan", no_wrap=True)
    table.add_column("Value", style="bold white")
    table.add_row("Chip", hw.chip)
    table.add_row("Unified Memory", f"{hw.unified_memory_gb} GB" if hw.unified_memory_gb else "N/A")
    table.add_row("OS", hw.os_version)
    table.add_row("Python / PyTorch", f"{hw.python_version} / torch {hw.torch_version}")
    table.add_row("Selected Device", hw.device)
    table.add_row("Verified Precision", f"{hw.dtype_name} (bf16 probe: {hw.bf16_verified})")
    table.add_row("Model Checkpoint", cfg.model.model_id)
    console.print(table)


def cmd_prepare(cfg: DemoConfig, force: bool = False) -> None:
    res = prepare_datasets(cfg, force=force)
    status = "loaded cached splits" if res["cached"] else "downloaded & created splits"
    console.print(
        Panel.fit(
            f"[bold green]Phase 2 Complete[/bold green] ({status})\n"
            f"Dataset: [cyan]{cfg.data.dataset_id}[/cyan]\n"
            f"Train: [bold]{len(res['train_records'])}[/bold] | "
            f"Eval: [bold]{len(res['eval_records'])}[/bold] | "
            f"Fixed Demo Prompts: [bold]{len(res['fixed_prompts'])}[/bold]",
            title="Dataset Preparation",
        )
    )
    table = Table(title="Frozen 5 Fixed Demo Prompts")
    table.add_column("#", style="cyan")
    table.add_column("Category", style="magenta")
    table.add_column("Question")
    table.add_column("Gold SQL", style="green")
    for idx, p in enumerate(res["fixed_prompts"], start=1):
        table.add_row(str(idx), p.get("category", ""), p["question"], p["answer"])
    console.print(table)


def cmd_baseline(cfg: DemoConfig) -> None:
    cfg.ensure_dirs()
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    set_seed(cfg.data.seed)
    fixed_prompts, eval_samples = load_eval_splits(cfg)

    console.print(f"[bold cyan]Phase 3:[/bold cyan] Loading untouched base model `{cfg.model.model_id}` on `{hw.device}` ({hw.dtype_name})...")
    base_model, tokenizer = load_base_model(cfg.model.model_id, hw.torch_device, hw.torch_dtype)
    res = evaluate_model(
        base_model,
        tokenizer,
        fixed_prompts,
        eval_samples,
        device=hw.torch_device,
        max_new_tokens=cfg.eval.max_new_tokens,
        save_path=cfg.metrics_dir / "baseline_eval.json",
        label="base_untouched",
    )
    del base_model
    empty_cache(hw.torch_device)

    s = res["summary"]
    table = Table(title=f"Phase 3: Untouched Base Model Baseline (n={s['count']})")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", style="bold yellow")
    table.add_row("Raw SQL Format Compliance", f"{s['raw_format_pct']}%")
    table.add_row("SQLite Schema-Valid (Compiles)", f"{s['sqlite_valid_pct']}%")
    table.add_row("Exact Normalized SQL Match", f"{s['exact_match_pct']}%")
    table.add_row("Mean Latency / Query", f"{s['mean_latency_ms']} ms ({s['mean_tokens_per_sec']} tok/s)")
    console.print(table)


def cmd_inspect(cfg: DemoConfig) -> None:
    cfg.ensure_dirs()
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    set_seed(cfg.train.seed)

    console.print(f"[bold cyan]Phase 4:[/bold cyan] Injecting LoRA (r={cfg.lora.r}, alpha={cfg.lora.lora_alpha}, targets={list(cfg.lora.target_modules)})...")
    base_model, tokenizer = load_base_model(cfg.model.model_id, hw.torch_device, hw.torch_dtype)
    peft_model = inject_lora(base_model, cfg.lora)
    peft_model.print_trainable_parameters()

    audit = audit_lora_parameters(peft_model, cfg.lora, dtype=hw.torch_dtype)
    zero_check = verify_zero_init_identity(peft_model, tokenizer, hw.torch_device)

    payload = {"parameter_audit": audit.to_dict(), "zero_init_check": zero_check}
    (cfg.metrics_dir / "lora_inspect.json").write_text(json.dumps(payload, indent=2))

    table = Table(title="Phase 4: LoRA Parameter & Section 4.1 Zero-Init Audit")
    table.add_column("Check", style="cyan")
    table.add_column("Result", style="bold green")
    table.add_row("Total Parameters", f"{audit.total_params:,}")
    table.add_row("Frozen Base Weights (W_0)", f"{audit.frozen_params:,}")
    table.add_row("Trainable LoRA Weights (A, B)", f"{audit.trainable_params:,} ({audit.trainable_pct}%)")
    table.add_row(
        "Analytical Formula Match",
        f"{audit.analytical_matches_actual} ({audit.analytical_lora_params:,} across {audit.num_adapted_linear_layers} layers)",
    )
    table.add_row("Max |lora_B| at Step 0", str(zero_check["max_lora_B_abs"]))
    table.add_row("Max Logit Diff (LoRA vs Base at Step 0)", str(zero_check["max_logit_abs_diff"]))
    table.add_row("Zero-Init Identity Verified", str(zero_check["zero_init_verified"]))
    console.print(table)

    del peft_model, base_model
    empty_cache(hw.torch_device)


def cmd_train(cfg: DemoConfig) -> None:
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print(
        f"[bold cyan]Phase 5:[/bold cyan] Fine-tuning LoRA (r={cfg.lora.r}, alpha={cfg.lora.lora_alpha}) "
        f"on `{hw.device}` ({hw.dtype_name}) for {cfg.train.num_train_epochs} epochs..."
    )
    summary = train_lora_adapter(cfg, hw, rank=cfg.lora.r, alpha=cfg.lora.lora_alpha, save_plot=True)
    console.print(
        Panel.fit(
            f"[bold green]Training Complete![/bold green]\n"
            f"Loss: [bold]{summary['initial_loss']}[/bold] -> [bold green]{summary['final_loss']}[/bold green] "
            f"({summary['global_steps']} steps in {summary['elapsed_seconds']}s)\n"
            f"Adapter saved to: [cyan]{summary['adapter_dir']}[/cyan]\n"
            f"Loss plot saved to: [cyan]{summary['plot_path']}[/cyan]",
            title="Phase 5 Summary",
        )
    )


def cmd_verify(cfg: DemoConfig) -> None:
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print("[bold cyan]Phase 6:[/bold cyan] Verifying Quality Jump, Checkpoint Size, Zero-Latency Merge & Hot Swap...")
    res = verify_all_claims(cfg, hw)

    b_sum = res["quality_comparison"]["baseline_summary"]
    l_sum = res["quality_comparison"]["lora_summary"]
    sz = res["checkpoint_size"]
    lat = res["latency_and_merge"]
    sw = res["hot_swap"]

    t1 = Table(title=f"Phase 6.1: Before vs. After Quality Jump (n={l_sum['count']})")
    t1.add_column("Metric", style="cyan")
    t1.add_column("Base (Before)", style="yellow")
    t1.add_column("LoRA (After)", style="bold green")
    t1.add_row("Raw SQL Format Compliance", f"{b_sum['raw_format_pct']}%", f"{l_sum['raw_format_pct']}%")
    t1.add_row("SQLite Schema-Valid", f"{b_sum['sqlite_valid_pct']}%", f"{l_sum['sqlite_valid_pct']}%")
    t1.add_row("Exact Normalized Match", f"{b_sum['exact_match_pct']}%", f"{l_sum['exact_match_pct']}%")
    console.print(t1)

    t2 = Table(title="Phase 6.2–6.4: Storage, Zero-Latency Merge & Hot Swap Proofs")
    t2.add_column("Paper Claim", style="cyan")
    t2.add_column("Measured Result", style="bold white")
    t2.add_row(
        "Checkpoint Size",
        f"{sz['adapter_weights_mb']} MB vs {sz['base_model_size_gb']} GB ({sz['compression_ratio_x']}x smaller)",
    )
    t2.add_row(
        "100-Task Storage",
        f"{sz['storage_100_tasks_lora_gb']} GB (LoRA) vs {sz['storage_100_tasks_full_ft_gb']} GB (Full FT)",
    )
    t2.add_row(
        "Latency: Base / Unmerged / Merged",
        f"{lat['base']['mean_ms']} ms / {lat['unmerged_lora']['mean_ms']} ms ({lat['unmerged_overhead_pct']:+.1f}%) / "
        f"[bold green]{lat['merged_lora']['mean_ms']} ms ({lat['merged_overhead_pct']:+.1f}%)[/bold green]",
    )
    t2.add_row(
        "Merge Exactness",
        f"rel_err={lat['merge_weight_relative_err']}, greedy_match={lat['merged_output_matches_unmerged']}",
    )
    t2.add_row(
        "Hot Adapter Toggle",
        f"disable={sw['toggle_disable_ms']} ms, enable={sw['toggle_enable_ms']} ms (changed={sw['outputs_differ']})",
    )
    console.print(t2)


def cmd_analyze(cfg: DemoConfig) -> None:
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print("[bold cyan]Section 7:[/bold cyan] Running SVD Feature Amplification (Table 7) & Subspace Similarity (Fig. 3)...")
    res = run_paper_analysis(cfg, hw)

    hq = res["table7_highlight"]["q_proj"]
    hv = res["table7_highlight"]["v_proj"]
    t = Table(title=f"Section 7.3 / Table 7 Reproduction (Layer {res['highlight_layer']}/{res['num_layers']})")
    t.add_column("Proj", style="cyan")
    t.add_column("||W_0||_F")
    t.add_column("||ΔW||_F")
    t.add_column("Proj(ΔW)")
    t.add_column("Proj(W_0)")
    t.add_column("Proj(Rand)")
    t.add_column("Amplification", style="bold green")
    t.add_column("Corr vs Rand", style="magenta")
    for row in (hq, hv):
        t.add_row(
            row["proj"],
            str(row["w0_frobenius"]),
            str(row["delta_w_frobenius"]),
            str(row["proj_on_delta_w"]),
            str(row["proj_on_w0_top_r"]),
            str(row["proj_on_random"]),
            f"{row['amplification_factor']}x",
            f"{row['correlation_vs_random_x']}x",
        )
    console.print(t)

    sub = res["subspace_similarity"]
    if not sub.get("skipped", True):
        console.print(
            Panel.fit(
                f"Ranks compared: r={sub['r_small']} vs r={sub['r_large']} (Layer {sub['highlight_layer']})\n"
                f"Top-1 overlap φ(1,1): ΔW_q=[bold green]{sub['highlight_q_top1_phi']}[/bold green], "
                f"ΔW_v=[bold green]{sub['highlight_v_top1_phi']}[/bold green] "
                f"(Random Gaussian: {sub['random_control_top1_phi']})\n"
                f"Top-1 contained in r={sub['r_large']} φ(1,{sub['r_large']}): "
                f"ΔW_q=[bold]{sub['highlight_q_top1_in_all_large']}[/bold], "
                f"ΔW_v=[bold]{sub['highlight_v_top1_in_all_large']}[/bold] "
                f"(Random: {sub['random_control_top1_in_all_large']})\n"
                f"Plot: [cyan]{sub['plot_path']}[/cyan]",
                title="Section 7.2 / Figure 3: Subspace Similarity",
            )
        )


def cmd_full_ft(cfg: DemoConfig, skip: bool = False) -> None:
    if skip:
        console.print("[yellow]Skipping full fine-tuning baseline (--skip-full-ft).[/yellow]")
        return
    cfg.ensure_dirs()
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print(
        f"[bold cyan]Full FT:[/bold cyan] Training all 1.24B parameters on `{hw.device}` "
        f"({hw.dtype_name}) with gradient checkpointing..."
    )
    try:
        summary = train_full_ft(cfg, hw)
    except FullFTOOM as exc:
        (cfg.metrics_dir / "full_ft_oom.json").write_text(json.dumps({"error": str(exc)}, indent=2))
        console.print(
            Panel.fit(
                f"[yellow]Full fine-tuning did not fit on this device.[/yellow]\n{exc}",
                title="Full FT unavailable",
            )
        )
        return

    result = evaluate_full_ft(cfg, hw)
    summary_eval = result["summary"]
    table = Table(title=f"Full Fine-Tuning Baseline (n={summary_eval['count']})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Trainable Parameters", f"{summary['trainable_params']:,}")
    table.add_row("Loss", f"{summary['initial_loss']} -> {summary['final_loss']}")
    table.add_row("Peak Driver Memory", f"{summary['peak_memory_mb']['driver_mb']} MB")
    table.add_row("Exact Match", f"{summary_eval['exact_match_pct']}% (CI {summary_eval.get('exact_match_ci95')})")
    table.add_row("SQLite Valid", f"{summary_eval['sqlite_valid_pct']}%")
    console.print(table)


def cmd_sweep_ranks(cfg: DemoConfig, force: bool = False) -> None:
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print(f"[bold cyan]Rank sweep:[/bold cyan] ranks={list(cfg.sweep.ranks)} on n={cfg.data.eval_samples}...")
    res = run_rank_sweep(cfg, hw, force=force)
    table = Table(title="Rank Sweep (downstream exact match)")
    table.add_column("Rank", style="cyan")
    table.add_column("Trainable Params")
    table.add_column("Exact Match %")
    table.add_column("95% CI")
    for row in res["rows"]:
        table.add_row(
            f"r={row['rank']}",
            f"{row['trainable_params']:,}" if row.get("trainable_params") else "?",
            f"{row['exact_match_pct']}",
            str(row.get("exact_match_ci95")),
        )
    console.print(table)


def cmd_baselines(cfg: DemoConfig, force: bool = False) -> None:
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print("[bold cyan]PEFT baselines:[/bold cyan] training Prefix Tuning and IA3...")
    res = run_peft_baselines(cfg, hw, force=force)
    table = Table(title="PEFT Method Comparison (exact match)")
    table.add_column("Method", style="cyan")
    table.add_column("Trainable Params")
    table.add_column("Exact Match %")
    table.add_column("95% CI")
    for row in res["rows"]:
        table.add_row(
            row["label"],
            f"{row['trainable_params']:,}" if row.get("trainable_params") else "?",
            f"{row['exact_match_pct']}",
            str(row.get("exact_match_ci95")),
        )
    console.print(table)


def cmd_task_swap(cfg: DemoConfig, force: bool = False) -> None:
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print("[bold cyan]Two-task swap:[/bold cyan] training/using a second adapter...")
    res = run_task_swap(cfg, hw, force=force)
    table = Table(title="In-Memory Adapter Swap (no base reload)")
    table.add_column("Check", style="cyan")
    table.add_column("Result", style="bold white")
    table.add_row("Base weights unchanged", str(res["base_weights_unchanged"]))
    table.add_row("load_adapter()", f"{res['load_adapter_ms']} ms")
    table.add_row("set_adapter()", f"{res['set_adapter_ms']} ms")
    table.add_row("SQL prompt outputs differ", str(res["sql_prompt"]["outputs_differ"]))
    table.add_row("Task-B prompt outputs differ", str(res["task_b_prompt"]["outputs_differ"]))
    console.print(table)


def cmd_seed_variance(cfg: DemoConfig, force: bool = False) -> None:
    hw = detect_hardware(prefer_bf16=cfg.model.prefer_bf16)
    console.print(f"[bold cyan]Seed variance:[/bold cyan] seeds={list(cfg.sweep.seeds)}...")
    res = run_seed_variance(cfg, hw, force=force)
    table = Table(title="Seed Variance (r=8 LoRA)")
    table.add_column("Metric", style="cyan")
    table.add_column("Mean", style="bold white")
    table.add_column("Std")
    for metric, agg in res["aggregate"].items():
        table.add_row(metric, str(agg["mean"]), str(agg["std"]))
    console.print(table)


def cmd_matrix(cfg: DemoConfig) -> None:
    res = build_quality_matrix(cfg)
    table = Table(title=f"Consolidated Quality Matrix (n={res.get('eval_count', 0)})")
    table.add_column("Method", style="cyan")
    table.add_column("Trainable Params")
    table.add_column("Exact Match %")
    table.add_column("95% CI")
    for row in res["rows"]:
        table.add_row(
            row["label"],
            f"{row['trainable_params']:,}" if row.get("trainable_params") else "0",
            f"{row['exact_match_pct']}",
            str(row.get("exact_match_ci95")),
        )
    ft = res["deltas"]["lora_vs_full_ft"]["exact_match"]
    if ft:
        console.print(
            Panel.fit(
                f"LoRA - Full FT exact-match delta: [bold]{ft['mean_diff_pct']} pp[/bold] "
                f"(95% CI [{100 * ft['ci_low']:.1f}, {100 * ft['ci_high']:.1f}], "
                f"significant={ft['significant']})",
                title="LoRA vs Full Fine-Tuning",
            )
        )
    console.print(table)


def cmd_run_all(cfg: DemoConfig, skip_full_ft: bool = False, skip_seeds: bool = False) -> None:
    cmd_check(cfg)
    cmd_prepare(cfg)
    cmd_baseline(cfg)
    cmd_inspect(cfg)
    cmd_train(cfg)
    cmd_verify(cfg)
    cmd_full_ft(cfg, skip=skip_full_ft)
    cmd_sweep_ranks(cfg)
    cmd_baselines(cfg)
    cmd_task_swap(cfg)
    if skip_seeds:
        console.print("[yellow]Skipping seed variance (--skip-seeds).[/yellow]")
    else:
        cmd_seed_variance(cfg)
    cmd_analyze(cfg)
    cmd_matrix(cfg)
    report_path = generate_demo_report(cfg)
    console.print(
        Panel.fit(
            f"[bold green]Full LoRA Paper Demo Complete![/bold green]\n"
            f"Summary report generated at: [cyan]{report_path}[/cyan]",
            title="All Phases Verified",
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lora-demo",
        description="Local Apple Silicon demonstration of the LoRA paper (Hu et al., 2021) with Meta Llama 3.2 1B.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", type=str, default=None, help="Hugging Face model ID (default: unsloth/Llama-3.2-1B-Instruct)")
    common.add_argument("--output-dir", type=str, default=None, help="Output directory (default: outputs)")
    common.add_argument("--rank", type=int, default=None, help="Primary LoRA rank r (default: 8)")
    common.add_argument("--alpha", type=int, default=None, help="LoRA scaling alpha (default: 16)")
    common.add_argument("--epochs", type=int, default=None, help="Training epochs (default: 2)")
    common.add_argument("--train-samples", type=int, default=None, help="Number of training samples (default: 1000)")
    common.add_argument("--eval-samples", type=int, default=None, help="Number of held-out eval samples (default: 50)")
    common.add_argument("--secondary-rank", type=int, default=None, help="Second rank for Section 7.2 subspace similarity (default: 32)")
    common.add_argument("--skip-second-rank", action="store_true", help="Skip training the secondary r=32 adapter in Section 7.2")
    common.add_argument("--skip-full-ft", action="store_true", help="Skip the full fine-tuning baseline")
    common.add_argument("--skip-seeds", action="store_true", help="Skip the multi-seed variance runs")
    common.add_argument("--full-ft-max-length", type=int, default=None, help="Override full fine-tuning max sequence length")
    common.add_argument("--task-b-samples", type=int, default=None, help="Rows for the second-task adapter (default: 500)")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", parents=[common], help="Phase 1: Verify Apple Silicon MPS & bf16 precision")
    prep = sub.add_parser("prepare", parents=[common], help="Phase 2: Prepare NL-to-SQL train/eval/fixed splits")
    prep.add_argument("--force", action="store_true", help="Force re-downloading/re-creating dataset splits")
    sub.add_parser("baseline", parents=[common], help="Phase 3: Evaluate untouched base model")
    sub.add_parser("inspect", parents=[common], help="Phase 4: Inject LoRA, audit params & verify B=0 step-0 identity")
    sub.add_parser("train", parents=[common], help="Phase 5: Fine-tune LoRA adapter with SFTTrainer")
    sub.add_parser("verify", parents=[common], help="Phase 6: Prove quality jump, disk size, merge latency & hot swap")
    sub.add_parser("full-ft", parents=[common], help="Train & evaluate the full fine-tuning baseline")
    sweep = sub.add_parser("sweep-ranks", parents=[common], help="Train/evaluate LoRA at r=1,4,8,32")
    sweep.add_argument("--force", action="store_true", help="Retrain adapters even if present")
    base = sub.add_parser("baselines", parents=[common], help="Train/evaluate Prefix Tuning and IA3 baselines")
    base.add_argument("--force", action="store_true", help="Retrain baselines even if present")
    swap = sub.add_parser("task-swap", parents=[common], help="Train a second-task adapter and prove in-memory swapping")
    swap.add_argument("--force", action="store_true", help="Retrain the second-task adapter")
    seeds = sub.add_parser("seed-variance", parents=[common], help="Train/evaluate r=8 LoRA across seeds")
    seeds.add_argument("--force", action="store_true", help="Retrain seed adapters even if present")
    sub.add_parser("matrix", parents=[common], help="Build the consolidated quality matrix")
    sub.add_parser("analyze", parents=[common], help="Section 7: SVD feature amplification (Table 7) & subspace similarity (Fig. 3)")
    sub.add_parser("report", parents=[common], help="Regenerate outputs/DEMO_REPORT.md from saved metrics")
    sub.add_parser("run-all", parents=[common], help="Run all phases end-to-end and write outputs/DEMO_REPORT.md")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _build_config(args)

    if args.command == "check":
        cmd_check(cfg)
    elif args.command == "prepare":
        cmd_prepare(cfg, force=args.force)
    elif args.command == "baseline":
        cmd_baseline(cfg)
    elif args.command == "inspect":
        cmd_inspect(cfg)
    elif args.command == "train":
        cmd_train(cfg)
    elif args.command == "verify":
        cmd_verify(cfg)
    elif args.command == "full-ft":
        cmd_full_ft(cfg, skip=args.skip_full_ft)
    elif args.command == "sweep-ranks":
        cmd_sweep_ranks(cfg, force=args.force)
    elif args.command == "baselines":
        cmd_baselines(cfg, force=args.force)
    elif args.command == "task-swap":
        cmd_task_swap(cfg, force=args.force)
    elif args.command == "seed-variance":
        cmd_seed_variance(cfg, force=args.force)
    elif args.command == "matrix":
        cmd_matrix(cfg)
    elif args.command == "analyze":
        cmd_analyze(cfg)
    elif args.command == "report":
        path = generate_demo_report(cfg)
        console.print(f"[green]Report generated:[/green] {path}")
    elif args.command == "run-all":
        cmd_run_all(cfg, skip_full_ft=args.skip_full_ft, skip_seeds=args.skip_seeds)


if __name__ == "__main__":
    main()
