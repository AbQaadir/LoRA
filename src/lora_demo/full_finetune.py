"""Full fine-tuning baseline (no adapter) under a 24 GB Apple Silicon MPS budget.

This is the comparison the original LoRA paper relies on ("LoRA matches or exceeds
full fine-tuning"). It trains every parameter of Llama 3.2 1B with gradient
checkpointing and a small batch, and records peak accelerator memory so the paper's
memory claim can be checked against a measured baseline.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from lora_demo.callbacks import PeakMemoryCallback
from lora_demo.config import DemoConfig
from lora_demo.data import load_eval_splits, load_sft_train_dataset
from lora_demo.device import (
    HardwareProfile,
    empty_cache,
    get_accelerator_memory_mb,
    set_seed,
    sync_device,
)
from lora_demo.evaluate import evaluate_model
from lora_demo.model import load_base_model, load_tokenizer


class FullFTOOM(RuntimeError):
    """Raised when full fine-tuning does not fit in accelerator memory."""


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "mps backend out of memory" in text


def _train_once(
    cfg: DemoConfig,
    hw: HardwareProfile,
    model_id: str,
    max_length: int,
    tag: str,
) -> dict[str, Any]:
    set_seed(cfg.train.seed)
    train_dataset = load_sft_train_dataset(cfg)
    base_model, tokenizer = load_base_model(model_id, hw.torch_device, hw.torch_dtype)
    base_model.config.use_cache = False
    if cfg.full_ft.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()

    effective_batch = (
        cfg.full_ft.per_device_train_batch_size * cfg.full_ft.gradient_accumulation_steps
    )
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / effective_batch))
    total_steps = steps_per_epoch * cfg.full_ft.num_train_epochs
    warmup_steps = max(1, int(total_steps * cfg.full_ft.warmup_ratio))

    sft_args = SFTConfig(
        output_dir=str(cfg.output_dir / "trainer_runs" / tag),
        num_train_epochs=cfg.full_ft.num_train_epochs,
        per_device_train_batch_size=cfg.full_ft.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.full_ft.gradient_accumulation_steps,
        learning_rate=cfg.full_ft.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=warmup_steps,
        weight_decay=cfg.full_ft.weight_decay,
        max_length=max_length,
        completion_only_loss=True,
        bf16=(hw.torch_dtype == torch.bfloat16),
        fp16=False,
        logging_steps=cfg.full_ft.logging_steps,
        save_strategy="no",
        report_to="none",
        dataloader_pin_memory=False,
        seed=cfg.train.seed,
        optim="adamw_torch",
        gradient_checkpointing=cfg.full_ft.gradient_checkpointing,
    )

    peak_cb = PeakMemoryCallback(hw.torch_device)
    trainer = SFTTrainer(
        model=base_model,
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

    out_dir = cfg.tagged_adapter_path(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    losses = [row["loss"] for row in trainer.state.log_history if "loss" in row]
    total_params = sum(p.numel() for p in trainer.model.parameters())
    summary = {
        "kind": "full_ft",
        "model_id": model_id,
        "max_length": max_length,
        "train_samples": len(train_dataset),
        "epochs": cfg.full_ft.num_train_epochs,
        "learning_rate": cfg.full_ft.learning_rate,
        "effective_batch_size": effective_batch,
        "global_steps": int(train_output.global_step),
        "initial_loss": round(float(losses[0]), 4) if losses else None,
        "final_loss": round(float(losses[-1]), 4) if losses else None,
        "train_loss_avg": round(float(train_output.training_loss), 4),
        "elapsed_seconds": round(elapsed, 2),
        "samples_per_second": round(
            (len(train_dataset) * cfg.full_ft.num_train_epochs) / max(elapsed, 1e-6), 2
        ),
        "memory_mb": memory,
        "peak_memory_mb": {"driver_mb": round(peak_mb, 1)},
        "trainable_params": int(total_params),
        "total_params": int(total_params),
        "output_dir": str(out_dir),
        "log_history": trainer.state.log_history,
    }

    (cfg.metrics_dir / f"{tag}_train.json").write_text(json.dumps(summary, indent=2))

    del trainer, base_model
    empty_cache(hw.torch_device)
    return summary


def train_full_ft(
    cfg: DemoConfig,
    hw: HardwareProfile,
    max_length: int | None = None,
    model_id: str | None = None,
    tag: str = "full_ft",
) -> dict[str, Any]:
    """Train a full fine-tuning baseline, retrying once with a shorter sequence on OOM.

    Raises `FullFTOOM` if both attempts exceed accelerator memory. The caller should
    record that honestly rather than silently substituting a different model.
    """
    cfg.ensure_dirs()
    primary_model = model_id or cfg.model.model_id
    lengths = [max_length or cfg.full_ft.max_length]
    if lengths[0] != cfg.full_ft.fallback_max_length:
        lengths.append(cfg.full_ft.fallback_max_length)

    last_exc: BaseException | None = None
    for length in lengths:
        try:
            return _train_once(cfg, hw, primary_model, length, tag)
        except RuntimeError as exc:  # noqa: PERF203 - fallback path is the point
            if not _is_oom(exc):
                raise
            last_exc = exc
            empty_cache(hw.torch_device)

    raise FullFTOOM(
        f"Full fine-tuning of {primary_model} did not fit after retrying max_length="
        f"{lengths}. Last error: {last_exc}"
    )


def evaluate_full_ft(
    cfg: DemoConfig,
    hw: HardwareProfile,
    tag: str = "full_ft",
) -> dict[str, Any]:
    """Evaluate a saved full fine-tuned model on the shared held-out split."""
    model_dir = cfg.tagged_adapter_path(tag)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Full fine-tuned model not found at {model_dir}. Run `full-ft` first."
        )
    cfg.ensure_dirs()
    fixed_prompts, eval_samples = load_eval_splits(cfg)
    tokenizer = load_tokenizer(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=hw.torch_dtype)
    model.to(hw.torch_device)
    model.config.use_cache = True

    result = evaluate_model(
        model,
        tokenizer,
        fixed_prompts,
        eval_samples,
        device=hw.torch_device,
        max_new_tokens=cfg.eval.max_new_tokens,
        save_path=cfg.metrics_dir / "full_ft_eval.json",
        label=tag,
        bootstrap_samples=cfg.eval.bootstrap_samples,
        confidence=cfg.eval.confidence,
        seed=cfg.train.seed,
    )
    del model
    empty_cache(hw.torch_device)
    return result
