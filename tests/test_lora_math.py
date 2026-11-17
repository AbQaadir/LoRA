"""Offline unit tests for LoRA linear algebra, PEFT parameter counts, and Section 7 proofs."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model

from lora_demo.config import LoraConfigSpec
from lora_demo.model import audit_lora_parameters, compute_analytical_lora_params
from lora_demo.paper_analysis import (
    compute_feature_amplification,
    compute_subspace_similarity_matrix,
)


class _TinyGQAAttention(torch.nn.Module):
    """Minimal Grouped-Query Attention block mirroring Llama 3.2's rectangular v_proj."""

    def __init__(self, d_model: int = 64, kv_dim: int = 16) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.k_proj = torch.nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = torch.nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = torch.nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x)) + self.v_proj(x).sum(dim=-1, keepdim=True)


class _TinyLlamaLikeModel(torch.nn.Module):
    def __init__(self, num_layers: int = 3, d_model: int = 64, kv_dim: int = 16) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [_TinyGQAAttention(d_model=d_model, kv_dim=kv_dim) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_analytical_gqa_param_count_matches_peft() -> None:
    model = _TinyLlamaLikeModel(num_layers=3, d_model=64, kv_dim=16)
    spec = LoraConfigSpec(r=4, lora_alpha=8, target_modules=("q_proj", "v_proj"), lora_dropout=0.0)

    expected_per_layer = 4 * (64 + 64) + 4 * (64 + 16)  # q_proj + v_proj
    expected_total = 3 * expected_per_layer

    analytical, num_layers, breakdown = compute_analytical_lora_params(
        model, spec.target_modules, spec.r
    )
    assert analytical == expected_total
    assert num_layers == 6
    assert breakdown["q_proj"]["total_params"] == 3 * 4 * 128
    assert breakdown["v_proj"]["total_params"] == 3 * 4 * 80

    peft_cfg = LoraConfig(
        r=spec.r,
        lora_alpha=spec.lora_alpha,
        target_modules=list(spec.target_modules),
        lora_dropout=0.0,
        bias="none",
    )
    peft_model = get_peft_model(model, peft_cfg)
    audit = audit_lora_parameters(peft_model, spec, dtype=torch.float32)

    assert audit.trainable_params == expected_total
    assert audit.analytical_lora_params == expected_total
    assert audit.analytical_matches_actual is True


def test_zero_init_and_exact_linear_merge_identity() -> None:
    torch.manual_seed(0)
    base = _TinyLlamaLikeModel(num_layers=2, d_model=32, kv_dim=8)
    x = torch.randn(2, 5, 32)
    with torch.inference_mode():
        y_base = base(x).clone()

    peft_cfg = LoraConfig(
        r=4,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
    )
    peft_model = get_peft_model(base, peft_cfg)
    peft_model.eval()

    # Step 0: B = 0 => output equals untouched base exactly
    with torch.inference_mode():
        y_step0 = peft_model(x)
    assert torch.allclose(y_step0, y_base, atol=1e-6)

    # Simulate trained non-zero B weights
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(mean=0.0, std=0.1)

    with torch.inference_mode():
        y_unmerged = peft_model(x).clone()
    assert not torch.allclose(y_unmerged, y_base, atol=1e-4)

    # Merge W_0 + (alpha/r) * B @ A and verify exact output equivalence
    merged = peft_model.merge_and_unload()
    merged.eval()
    with torch.inference_mode():
        y_merged = merged(x)

    assert torch.allclose(y_merged, y_unmerged, atol=1e-5)


def test_grassmann_subspace_similarity_bounds_and_extremes() -> None:
    torch.manual_seed(7)
    k = 128
    # Identical 4D subspace => phi(i, j) == 1.0 along diagonal
    a1 = torch.randn(4, k)
    phi_same = compute_subspace_similarity_matrix(a1, a1)
    assert phi_same.shape == (4, 4)
    assert np.allclose(np.diag(phi_same), np.ones(4), atol=1e-5)

    # Orthogonal subspaces => phi == 0.0 everywhere
    q, _ = torch.linalg.qr(torch.randn(k, 8))
    u_a = q[:, :4].T  # (4, k)
    u_b = q[:, 4:8].T  # (4, k)
    phi_orth = compute_subspace_similarity_matrix(u_a, u_b)
    assert np.allclose(phi_orth, np.zeros((4, 4)), atol=1e-5)

    # Embedded subspace: r=4 spans exact top-4 directions inside r=16
    a_small = q[:, :4].T
    extra = torch.randn(12, k)
    a_large = torch.cat([10.0 * a_small, 0.01 * extra], dim=0)
    phi_embed = compute_subspace_similarity_matrix(a_small, a_large)
    assert phi_embed.shape == (4, 16)
    assert phi_embed[0, 3] > 0.99
    assert phi_embed[3, 15] > 0.99


def test_feature_amplification_detects_amplified_weak_directions() -> None:
    torch.manual_seed(123)
    d, k, r = 64, 64, 4
    u, _ = torch.linalg.qr(torch.randn(d, d))
    v, _ = torch.linalg.qr(torch.randn(k, k))

    # Construct W_0 with strong top singular values (10.0) and weak tail directions (0.1)
    s_w0 = torch.cat([torch.full((8,), 10.0), torch.full((d - 8,), 0.1)])
    w0 = u @ torch.diag(s_w0) @ v.T

    # Construct Delta W that amplifies 4 weak directions (indices 10..14) by 20x (from 0.1 -> 2.0)
    u_task = u[:, 10 : 10 + r]
    v_task = v[:, 10 : 10 + r]
    delta_w = u_task @ torch.diag(torch.full((r,), 2.0)) @ v_task.T

    stats = compute_feature_amplification(w0, delta_w, rank=r, seed=42)
    # ||Delta W||_F = sqrt(4 * 4) = 4.0; ||U^T W_0 V||_F = sqrt(4 * 0.01) = 0.2 => amplification == 20.0
    assert stats["amplification_factor"] == pytest.approx(20.0, rel=1e-2)
    assert stats["proj_on_w0_top_r"] > stats["proj_on_delta_w"]
