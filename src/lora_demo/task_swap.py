"""Real two-task adapter swap: no base-model reload between tasks.

The original repo only toggled one adapter on/off. This module trains a second
adapter on a different task (instruction following) and swaps between the SQL
adapter and the instruction adapter in memory, recording disk-load vs. in-memory
activation latency and proving the frozen base weights are not reloaded.
"""

from __future__ import annotations

import json
import time
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from lora_demo.config import DemoConfig
from lora_demo.data import build_prompt_messages, build_task_b_messages
from lora_demo.device import HardwareProfile, empty_cache, sync_device
from lora_demo.model import load_base_model
from lora_demo.train import train_lora_adapter


def _generate_messages(
    model: torch.nn.Module,
    tokenizer: Any,
    messages: list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 96,
) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True).strip()


def _base_weight_fingerprint(model: PeftModel) -> tuple[int, int]:
    weight = model.base_model.model.model.embed_tokens.weight
    return (id(weight), weight.data_ptr())


def run_task_swap(cfg: DemoConfig, hw: HardwareProfile, force: bool = False) -> dict[str, Any]:
    """Train/load two task adapters and demonstrate an in-memory swap."""
    cfg.ensure_dirs()
    sql_tag = f"r{cfg.lora.r}"
    task_b_tag = "task_b"
    task_b_dir = cfg.tagged_adapter_path(task_b_tag)

    if force or not (task_b_dir / "adapter_config.json").exists():
        from lora_demo.data import load_task_b_dataset

        train_lora_adapter(
            cfg,
            hw,
            rank=cfg.lora.r,
            alpha=cfg.lora.lora_alpha,
            tag=task_b_tag,
            history_name="train_task_b.json",
            train_dataset=load_task_b_dataset(cfg),
            save_plot=False,
        )

    from lora_demo.data import load_eval_splits

    fixed_prompts, _ = load_eval_splits(cfg)
    sql_prompt = fixed_prompts[0]
    task_b_messages = build_task_b_messages(
        "Explain in one sentence why the sky appears blue."
    )

    base_model, _ = load_base_model(cfg.model.model_id, hw.torch_device, hw.torch_dtype)
    peft_model = PeftModel.from_pretrained(
        base_model, str(cfg.tagged_adapter_path(sql_tag))
    )
    peft_model.to(hw.torch_device)
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.tagged_adapter_path(sql_tag)))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    fingerprint_before = _base_weight_fingerprint(peft_model)

    sql_messages = build_prompt_messages(sql_prompt["context"], sql_prompt["question"])
    sql_output_sql_adapter = _generate_messages(
        peft_model, tokenizer, sql_messages, hw.torch_device
    )
    sql_output_taskb_adapter = None

    sync_device(hw.torch_device)
    load_started = time.perf_counter()
    peft_model.load_adapter(str(task_b_dir), adapter_name="task_b")
    peft_model.to(hw.torch_device)
    sync_device(hw.torch_device)
    load_adapter_ms = (time.perf_counter() - load_started) * 1000.0

    sync_device(hw.torch_device)
    switch_started = time.perf_counter()
    peft_model.set_adapter("task_b")
    sync_device(hw.torch_device)
    set_adapter_ms = (time.perf_counter() - switch_started) * 1000.0

    taskb_output_taskb_adapter = _generate_messages(
        peft_model, tokenizer, task_b_messages, hw.torch_device
    )
    sql_output_taskb_adapter = _generate_messages(
        peft_model, tokenizer, sql_messages, hw.torch_device
    )

    sync_device(hw.torch_device)
    swap_back_started = time.perf_counter()
    peft_model.set_adapter("default")
    sync_device(hw.torch_device)
    swap_back_ms = (time.perf_counter() - swap_back_started) * 1000.0
    taskb_output_sql_adapter = _generate_messages(
        peft_model, tokenizer, task_b_messages, hw.torch_device
    )

    fingerprint_after = _base_weight_fingerprint(peft_model)
    result = {
        "sql_adapter": sql_tag,
        "task_b_adapter": task_b_tag,
        "task_b_dataset": cfg.sweep.task_b_dataset_id,
        "base_weights_unchanged": fingerprint_before == fingerprint_after,
        "load_adapter_ms": round(load_adapter_ms, 3),
        "set_adapter_ms": round(set_adapter_ms, 4),
        "swap_back_ms": round(swap_back_ms, 4),
        "sql_prompt": {
            "question": sql_prompt["question"],
            "gold_sql": sql_prompt["answer"],
            "sql_adapter_output": sql_output_sql_adapter,
            "task_b_adapter_output": sql_output_taskb_adapter,
            "outputs_differ": sql_output_sql_adapter != sql_output_taskb_adapter,
        },
        "task_b_prompt": {
            "instruction": task_b_messages[-1]["content"],
            "task_b_adapter_output": taskb_output_taskb_adapter,
            "sql_adapter_output": taskb_output_sql_adapter,
            "outputs_differ": taskb_output_taskb_adapter != taskb_output_sql_adapter,
        },
    }
    (cfg.metrics_dir / "adapter_swap.json").write_text(json.dumps(result, indent=2))

    del peft_model, base_model
    empty_cache(hw.torch_device)
    return result
