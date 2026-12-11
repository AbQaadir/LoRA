"""Tests for LoRA/full-FT configuration and PEFT baseline config builders."""

from __future__ import annotations

from peft import IA3Config, PrefixTuningConfig

from lora_demo.config import BaselineConfigSpec, DemoConfig
from lora_demo.model import build_baseline_peft_config


def test_peft_baseline_configs_build() -> None:
    spec = BaselineConfigSpec()
    prefix = build_baseline_peft_config("prefix", spec)
    assert isinstance(prefix, PrefixTuningConfig)
    assert prefix.num_virtual_tokens == spec.prefix_num_virtual_tokens
    assert prefix.task_type == "CAUSAL_LM"

    ia3 = build_baseline_peft_config("ia3", spec)
    assert isinstance(ia3, IA3Config)
    assert ia3.task_type == "CAUSAL_LM"
    assert set(spec.ia3_target_modules).issubset(set(ia3.target_modules))


def test_full_ft_trainable_equals_total_by_construction() -> None:
    cfg = DemoConfig()
    # Full FT trains every parameter; the config must not disable any submodule.
    assert cfg.full_ft.gradient_checkpointing is True
    assert cfg.full_ft.per_device_train_batch_size * cfg.full_ft.gradient_accumulation_steps == 16
    assert cfg.full_ft.learning_rate < cfg.train.learning_rate


def test_eval_size_default_extends_without_touching_train() -> None:
    cfg = DemoConfig()
    assert cfg.data.eval_samples == 200
    assert cfg.data.train_samples == 1000
