"""Phase 5: Fine-tuning Llama 3.2 1B with LoRA via TRL SFTTrainer on Apple Silicon MPS."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from trl import SFTConfig, SFTTrainer

from lora_demo.config import DemoConfig
from lora_demo.data import load_sft_train_dataset
from lora_demo.device import (
    HardwareProfile,
    empty_cache,
    get_accelerator_memory_mb,
    set_seed,
    sync_device,
)
from lora_demo.model import audit_lora_parameters, inject_lora, load_base_model


def plot_training_loss(history: list[dict[str, Any]], save_path: Path, rank: int) -> Path:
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

    ax1.set_title(
        f"LoRA Fine-Tuning Convergence on Apple Silicon MPS (Llama 3.2 1B, r={rank})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def train_lora_adapter(
    cfg: DemoConfig,
    hw: HardwareProfile,
    rank: int | None = None,
    alpha: int | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """Train a LoRA adapter on the prepared NL-to-SQL split and persist weights + metrics."""
    cfg.ensure_dirs()
    set_seed(cfg.train.seed)

    effective_r = rank if rank is not None else cfg.lora.r
    # Paper Section 4.1: keep alpha fixed across ranks (default 16) unless explicitly overridden
    effective_alpha = alpha if alpha is not None else cfg.lora.lora_alpha
    lora_spec = replace(cfg.lora, r=effective_r, lora_alpha=effective_alpha)

    train_dataset = load_sft_train_dataset(cfg)
    base_model, tokenizer = load_base_model(
        cfg.model.model_id,
        device=hw.torch_device,
        dtype=hw.torch_dtype,
    )
    base_model.config.use_cache = False
    peft_model = inject_lora(base_model, lora_spec)
    param_audit = audit_lora_parameters(peft_model, lora_spec, dtype=hw.torch_dtype)

    effective_batch = cfg.train.per_device_train_batch_size * cfg.train.gradient_accumulation_steps
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / effective_batch))
    total_steps = steps_per_epoch * cfg.train.num_train_epochs
    warmup_steps = max(1, int(total_steps * cfg.train.warmup_ratio))

    adapter_dir = cfg.adapter_path(effective_r)
    run_dir = cfg.output_dir / "trainer_runs" / f"r{effective_r}"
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

    trainer = SFTTrainer(
        model=peft_model,
        args=sft_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    sync_device(hw.torch_device)
    start_time = time.perf_counter()
    train_output = trainer.train()
    sync_device(hw.torch_device)
    elapsed_sec = time.perf_counter() - start_time

    mem_after = get_accelerator_memory_mb(hw.torch_device)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_history = [dict(row) for row in trainer.state.log_history]
    losses = [row["loss"] for row in log_history if "loss" in row]

    plot_path: str | None = None
    if save_plot and losses:
        target_plot = (
            cfg.plots_dir / "training_loss.png"
            if effective_r == cfg.lora.r
            else cfg.plots_dir / f"training_loss_r{effective_r}.png"
        )
        plot_training_loss(log_history, target_plot, rank=effective_r)
        plot_path = str(target_plot)

    summary = {
        "rank": effective_r,
        "lora_alpha": effective_alpha,
        "target_modules": list(lora_spec.target_modules),
        "train_samples": len(train_dataset),
        "epochs": cfg.train.num_train_epochs,
        "effective_batch_size": effective_batch,
        "global_steps": int(train_output.global_step),
        "initial_loss": round(float(losses[0]), 4) if losses else None,
        "final_loss": round(float(losses[-1]), 4) if losses else None,
        "train_loss_avg": round(float(train_output.training_loss), 4),
        "elapsed_seconds": round(elapsed_sec, 2),
        "samples_per_second": round(
            (len(train_dataset) * cfg.train.num_train_epochs) / max(elapsed_sec, 1e-6), 2
        ),
        "memory_mb": mem_after,
        "parameter_audit": param_audit.to_dict(),
        "adapter_dir": str(adapter_dir),
        "plot_path": plot_path,
        "log_history": log_history,
    }

    history_path = cfg.metrics_dir / f"train_history_r{effective_r}.json"
    history_path.write_text(json.dumps(summary, indent=2))

    # Release accelerator memory cleanly before next phase
    del trainer, peft_model, base_model
    empty_cache(hw.torch_device)

    return summary
