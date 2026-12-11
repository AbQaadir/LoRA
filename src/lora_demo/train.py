"""Phase 5/6: Fine-tuning LoRA and other PEFT methods via TRL SFTTrainer on MPS."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import PeftConfig, PeftModel
from trl import SFTConfig, SFTTrainer

from lora_demo.callbacks import PeakMemoryCallback
from lora_demo.config import DemoConfig, LoraConfigSpec
from lora_demo.data import load_sft_train_dataset
from lora_demo.device import (
    HardwareProfile,
    empty_cache,
    get_accelerator_memory_mb,
    set_seed,
    sync_device,
)
from lora_demo.model import audit_lora_parameters, inject_lora, inject_peft, load_base_model


def plot_training_loss(history: list[dict[str, Any]], save_path: Path, title: str) -> Path:
    """Plot training loss convergence and learning rate schedule."""
    steps = [entry["step"] for entry in history if "loss" in entry]
    losses = [entry["loss"] for entry in history if "loss" in entry]
    lrs = [entry.get("learning_rate", 0.0) for entry in history if "loss" in entry]

    fig, ax1 = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    color_loss = "#2563eb"
    color_lr = "#ea580c"

    ax1.plot(steps, losses, color=color_loss, linewidth=2.2, marker="o", markersize=3.5, label="Training Loss")
    ax1.set_xlabel("Optimizer Step", fontsize=11)
    ax1.set_ylabel("Cross-Entropy Loss (Completion Only)", color=color_loss, fontsize=11)
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.grid(True, linestyle="--", alpha=0.35)

    if any(lr > 0 for lr in lrs):
        ax2 = ax1.twinx()
        ax2.plot(steps, lrs, color=color_lr, linestyle="--", linewidth=1.6, alpha=0.8, label="Learning Rate")
        ax2.set_ylabel("Learning Rate", color=color_lr, fontsize=11)
        ax2.tick_params(axis="y", labelcolor=color_lr)
        ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    ax1.set_title(title, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def _run_sft(
    cfg: DemoConfig,
    hw: HardwareProfile,
    peft_model: PeftModel,
    tokenizer: Any,
    *,
    tag: str,
    title: str,
    train_dataset: Dataset,
    history_name: str,
    save_plot: bool,
    plot_path: Path | None,
    summary_extra: dict[str, Any],
) -> dict[str, Any]:
    """Shared SFTTrainer loop for any PEFT method."""
    effective_batch = cfg.train.per_device_train_batch_size * cfg.train.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / effective_batch))
    total_steps = steps_per_epoch * cfg.train.num_train_epochs
    warmup_steps = max(1, int(total_steps * cfg.train.warmup_ratio))

    run_dir = cfg.output_dir / "trainer_runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(run_dir),
        num_train_epochs=cfg.train.num_train_epochs,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        warmup_steps=warmup_steps,
        weight_decay=cfg.train.weight_decay,
        max_length=cfg.train.max_length,
        completion_only_loss=True,
        bf16=(hw.torch_dtype == torch.bfloat16),
        fp16=False,
        logging_steps=cfg.train.logging_steps,
        save_strategy="no",
        report_to="none",
        dataloader_pin_memory=False,
        seed=cfg.train.seed,
        optim="adamw_torch",
    )

    peak_cb = PeakMemoryCallback(hw.torch_device)
    trainer = SFTTrainer(
        model=peft_model,
        args=sft_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=[peak_cb],
    )

    sync_device(hw.torch_device)
    started = time.perf_counter()
    train_output = trainer.train()
    sync_device(hw.torch_device)
    elapsed = time.perf_counter() - started

    memory = get_accelerator_memory_mb(hw.torch_device)
    peak_mb = max(peak_cb.peak_mb, memory["driver_mb"])
    adapter_dir = cfg.tagged_adapter_path(tag)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_history = [dict(row) for row in trainer.state.log_history]
    losses = [row["loss"] for row in log_history if "loss" in row]

    target_plot: Path | None = None
    if save_plot and losses:
        if plot_path is not None:
            target_plot = plot_path
        elif tag == f"r{cfg.lora.r}":
            target_plot = cfg.plots_dir / "training_loss.png"
        else:
            target_plot = cfg.plots_dir / f"training_loss_{tag}.png"
        plot_training_loss(log_history, target_plot, title=title)

    summary = {
        "tag": tag,
        "train_samples": len(train_dataset),
        "epochs": cfg.train.num_train_epochs,
        "learning_rate": cfg.train.learning_rate,
        "effective_batch_size": effective_batch,
        "global_steps": int(train_output.global_step),
        "initial_loss": round(float(losses[0]), 4) if losses else None,
        "final_loss": round(float(losses[-1]), 4) if losses else None,
        "train_loss_avg": round(float(train_output.training_loss), 4),
        "elapsed_seconds": round(elapsed, 2),
        "samples_per_second": round(
            (len(train_dataset) * cfg.train.num_train_epochs) / max(elapsed, 1e-6), 2
        ),
        "memory_mb": memory,
        "peak_memory_mb": {"driver_mb": round(peak_mb, 1)},
        "adapter_dir": str(adapter_dir),
        "plot_path": str(target_plot) if target_plot else None,
        "log_history": log_history,
        **summary_extra,
    }

    (cfg.metrics_dir / history_name).write_text(json.dumps(summary, indent=2))

    del trainer, peft_model
    empty_cache(hw.torch_device)
    return summary


def train_lora_adapter(
    cfg: DemoConfig,
    hw: HardwareProfile,
    rank: int | None = None,
    alpha: int | None = None,
    target_modules: tuple[str, ...] | list[str] | None = None,
    seed: int | None = None,
    tag: str | None = None,
    save_plot: bool = True,
    plot_path: Path | None = None,
    history_name: str | None = None,
    train_dataset: Dataset | None = None,
) -> dict[str, Any]:
    """Train a LoRA adapter, optionally at a custom rank/targets/seed/tag."""
    cfg.ensure_dirs()
    effective_seed = seed if seed is not None else cfg.train.seed
    set_seed(effective_seed)

    effective_r = rank if rank is not None else cfg.lora.r
    effective_alpha = alpha if alpha is not None else cfg.lora.lora_alpha
    effective_targets = tuple(target_modules) if target_modules is not None else cfg.lora.target_modules
    lora_spec = replace(
        cfg.lora, r=effective_r, lora_alpha=effective_alpha, target_modules=effective_targets
    )
    effective_tag = tag or f"r{effective_r}"
    dataset = train_dataset if train_dataset is not None else load_sft_train_dataset(cfg)

    base_model, tokenizer = load_base_model(cfg.model.model_id, hw.torch_device, hw.torch_dtype)
    base_model.config.use_cache = False
    peft_model = inject_lora(base_model, lora_spec)
    param_audit = audit_lora_parameters(peft_model, lora_spec, dtype=hw.torch_dtype)

    return _run_sft(
        cfg,
        hw,
        peft_model,
        tokenizer,
        tag=effective_tag,
        title=f"LoRA Fine-Tuning Convergence on Apple Silicon MPS (Llama 3.2 1B, r={effective_r}, seed={effective_seed})",
        train_dataset=dataset,
        history_name=history_name or f"train_history_r{effective_r}.json",
        save_plot=save_plot,
        plot_path=plot_path,
        summary_extra={
            "kind": "lora",
            "rank": effective_r,
            "lora_alpha": effective_alpha,
            "target_modules": list(effective_targets),
            "seed": effective_seed,
            "parameter_audit": param_audit.to_dict(),
        },
    )


def train_peft_adapter(
    cfg: DemoConfig,
    hw: HardwareProfile,
    peft_cfg: PeftConfig,
    *,
    tag: str,
    title: str,
    seed: int | None = None,
    save_plot: bool = False,
    history_name: str | None = None,
    train_dataset: Dataset | None = None,
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Train a non-LoRA PEFT baseline (Prefix Tuning / IA3) on the same data."""
    cfg.ensure_dirs()
    effective_seed = seed if seed is not None else cfg.train.seed
    set_seed(effective_seed)
    dataset = train_dataset if train_dataset is not None else load_sft_train_dataset(cfg)

    base_model, tokenizer = load_base_model(
        cfg.model.model_id,
        hw.torch_device,
        hw.torch_dtype,
        attn_implementation=attn_implementation,
    )
    base_model.config.use_cache = False
    peft_model = inject_peft(base_model, peft_cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())

    return _run_sft(
        cfg,
        hw,
        peft_model,
        tokenizer,
        tag=tag,
        title=title,
        train_dataset=dataset,
        history_name=history_name or f"train_{tag}.json",
        save_plot=save_plot,
        plot_path=None,
        summary_extra={
            "kind": str(peft_cfg.peft_type).lower(),
            "seed": effective_seed,
            "trainable_params": int(trainable),
            "total_params": int(total),
            "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
        },
    )
