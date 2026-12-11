"""Base model loading, PEFT LoRA injection, and Section 4.1 mathematical checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from peft import (
    IA3Config,
    LoraConfig,
    PeftConfig,
    PeftModel,
    PrefixTuningConfig,
    PromptTuningConfig,
    get_peft_model,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_demo.config import BaselineConfigSpec, DemoConfig, LoraConfigSpec


@dataclass
class ParameterAudit:
    """Exact trainable vs. frozen parameter breakdown for LoRA."""

    total_params: int
    trainable_params: int
    frozen_params: int
    trainable_pct: float
    analytical_lora_params: int
    analytical_matches_actual: bool
    num_adapted_linear_layers: int
    estimated_base_size_mb: float
    estimated_adapter_size_mb: float
    per_target_breakdown: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_tokenizer(model_id: str) -> Any:
    """Load tokenizer with safe padding configuration for Llama 3.2 Instruct."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    attn_implementation: str | None = None,
) -> tuple[AutoModelForCausalLM, Any]:
    """Load the untouched pretrained Llama 3.2 1B Instruct model and tokenizer.

    `attn_implementation` is exposed because Prefix Tuning's virtual-token cache is
    incompatible with the SDPA path in some transformers/peft combinations; passing
    `"eager"` is the documented workaround.
    """
    tokenizer = load_tokenizer(model_id)
    kwargs: dict[str, Any] = {}
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        **kwargs,
    )
    model.to(device)
    model.config.use_cache = True
    return model, tokenizer


def build_peft_lora_config(spec: LoraConfigSpec) -> LoraConfig:
    """Create a PEFT LoraConfig matching Hu et al. (2021)."""
    return LoraConfig(
        r=spec.r,
        lora_alpha=spec.lora_alpha,
        target_modules=list(spec.target_modules),
        lora_dropout=spec.lora_dropout,
        bias=spec.bias,
        task_type="CAUSAL_LM",
    )


def inject_lora(base_model: torch.nn.Module, spec: LoraConfigSpec) -> PeftModel:
    """Freeze W_0 and inject trainable low-rank matrices A and B into attention layers."""
    lora_cfg = build_peft_lora_config(spec)
    return get_peft_model(base_model, lora_cfg)


def build_baseline_peft_config(kind: str, spec: BaselineConfigSpec) -> PeftConfig:
    """Create a non-LoRA PEFT baseline config (Prefix Tuning or IA3)."""
    if kind == "prefix":
        return PrefixTuningConfig(
            num_virtual_tokens=spec.prefix_num_virtual_tokens,
            task_type="CAUSAL_LM",
        )
    if kind == "prompt":
        return PromptTuningConfig(
            num_virtual_tokens=spec.prompt_num_virtual_tokens,
            task_type="CAUSAL_LM",
        )
    if kind == "ia3":
        return IA3Config(
            target_modules=list(spec.ia3_target_modules),
            feedforward_modules=list(spec.ia3_feedforward_modules),
            task_type="CAUSAL_LM",
        )
    raise ValueError(
        f"Unknown PEFT baseline kind: {kind!r} (expected 'prefix', 'prompt', or 'ia3')"
    )


def inject_peft(base_model: torch.nn.Module, peft_cfg: PeftConfig) -> PeftModel:
    """Attach any PEFT configuration (used for Prefix Tuning / IA3 baselines)."""
    return get_peft_model(base_model, peft_cfg)


def compute_analytical_lora_params(
    base_model: torch.nn.Module,
    target_modules: tuple[str, ...] | list[str],
    r: int,
) -> tuple[int, int, dict[str, dict[str, int]]]:
    """Compute exact LoRA parameter count analytically from linear layer shapes.

    For each adapted weight W_0 in R^(d_out x d_in):
        A in R^(r x d_in), B in R^(d_out x r) => r * (d_in + d_out) parameters.
    This naturally handles Grouped-Query Attention (GQA) where W_v is rectangular
    (512 x 2048 in Llama 3.2 1B) rather than square (2048 x 2048).
    """
    target_set = set(target_modules)
    total_lora = 0
    layer_count = 0
    breakdown: dict[str, dict[str, int]] = {}

    for name, module in base_model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in target_set and isinstance(module, torch.nn.Linear):
            d_out, d_in = module.out_features, module.in_features
            params = r * (d_in + d_out)
            total_lora += params
            layer_count += 1
            entry = breakdown.setdefault(
                leaf,
                {"layers": 0, "d_in": d_in, "d_out": d_out, "params_per_layer": params, "total_params": 0},
            )
            entry["layers"] += 1
            entry["total_params"] += params

    return total_lora, layer_count, breakdown


def audit_lora_parameters(
    peft_model: PeftModel,
    spec: LoraConfigSpec,
    dtype: torch.dtype,
) -> ParameterAudit:
    """Inspect trainable vs. frozen parameter counts and verify against analytical math."""
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    frozen = total - trainable

    # Inspect base linear layers (underlying `base_layer` inside PEFT LoraLinear wrappers)
    target_set = set(spec.target_modules)
    analytical = 0
    layer_count = 0
    breakdown: dict[str, dict[str, int]] = {}

    for name, module in peft_model.named_modules():
        parts = name.split(".")
        if len(parts) >= 2 and parts[-1] == "base_layer" and parts[-2] in target_set:
            if isinstance(module, torch.nn.Linear):
                leaf = parts[-2]
                d_out, d_in = module.out_features, module.in_features
                params = spec.r * (d_in + d_out)
                analytical += params
                layer_count += 1
                entry = breakdown.setdefault(
                    leaf,
                    {
                        "layers": 0,
                        "d_in": d_in,
                        "d_out": d_out,
                        "params_per_layer": params,
                        "total_params": 0,
                    },
                )
                entry["layers"] += 1
                entry["total_params"] += params

    bytes_per_base_param = torch.tensor([], dtype=dtype).element_size()
    # PEFT stores adapter weights in float32 by default during training
    est_base_mb = (frozen * bytes_per_base_param) / (1024**2)
    est_adapter_mb = (trainable * 4) / (1024**2)

    return ParameterAudit(
        total_params=total,
        trainable_params=trainable,
        frozen_params=frozen,
        trainable_pct=round(100.0 * trainable / total, 4),
        analytical_lora_params=analytical,
        analytical_matches_actual=(trainable == analytical),
        num_adapted_linear_layers=layer_count,
        estimated_base_size_mb=round(est_base_mb, 2),
        estimated_adapter_size_mb=round(est_adapter_mb, 2),
        per_target_breakdown=breakdown,
    )


@torch.inference_mode()
def verify_zero_init_identity(
    peft_model: PeftModel,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Prove Section 4.1: B = 0 at initialization => Delta W = BA = 0 => exact base logits."""
    peft_model.eval()
    sample = tokenizer("SELECT count(*) FROM employees WHERE", return_tensors="pt").to(device)

    logits_lora = peft_model(**sample).logits.float()
    with peft_model.disable_adapter():
        logits_base = peft_model(**sample).logits.float()

    max_abs_diff = float((logits_lora - logits_base).abs().max().item())

    # Also verify every lora_B matrix is identically zero and lora_A is non-zero
    max_b_abs = 0.0
    min_a_norm = float("inf")
    for name, param in peft_model.named_parameters():
        if "lora_B" in name:
            max_b_abs = max(max_b_abs, float(param.detach().abs().max().item()))
        elif "lora_A" in name:
            min_a_norm = min(min_a_norm, float(param.detach().float().norm().item()))

    return {
        "max_logit_abs_diff": max_abs_diff,
        "max_lora_B_abs": max_b_abs,
        "min_lora_A_frobenius_norm": round(min_a_norm, 4) if min_a_norm != float("inf") else 0.0,
        "zero_init_verified": (max_b_abs == 0.0 and max_abs_diff == 0.0),
    }


def load_trained_adapter(
    cfg: DemoConfig,
    device: torch.device,
    dtype: torch.dtype,
    rank: int | None = None,
    tag: str | None = None,
) -> tuple[PeftModel, Any]:
    """Load the frozen base model and attach a previously saved PEFT adapter."""
    adapter_dir = cfg.tagged_adapter_path(tag) if tag else cfg.adapter_path(rank)
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory not found at {adapter_dir}. Run `train` first."
        )
    base_model, tokenizer = load_base_model(cfg.model.model_id, device=device, dtype=dtype)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    peft_model.to(device)
    return peft_model, tokenizer
