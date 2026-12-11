"""Schema checks for the new comparison artifacts (skipped until generated)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS = PROJECT_ROOT / "outputs" / "metrics"


def _load(name: str) -> dict:
    path = METRICS / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet")
    return json.loads(path.read_text())


def test_quality_matrix_schema() -> None:
    payload = _load("quality_matrix.json")
    assert payload["eval_count"] > 0
    for row in payload["rows"]:
        for key in ("label", "exact_match_pct", "sqlite_valid_pct", "raw_format_pct"):
            assert key in row
    assert "lora_vs_full_ft" in payload["deltas"]


def test_rank_sweep_schema() -> None:
    payload = _load("rank_sweep.json")
    ranks = {row["rank"] for row in payload["rows"]}
    assert {1, 4, 8, 32}.issubset(ranks)
    for row in payload["rows"]:
        assert row["trainable_params"] > 0
        assert 0.0 <= row["exact_match_pct"] <= 100.0


def test_peft_baselines_schema() -> None:
    payload = _load("peft_baselines.json")
    kinds = {row["kind"] for row in payload["rows"]}
    assert {"lora", "ia3"}.issubset(kinds)
    # Prefix Tuning may be substituted by Prompt Tuning on incompatible PEFT versions.
    assert "prefix" in kinds or "prompt" in kinds


def test_adapter_swap_schema() -> None:
    payload = _load("adapter_swap.json")
    assert payload["base_weights_unchanged"] is True
    assert payload["sql_prompt"]["outputs_differ"] is True
    assert payload["task_b_prompt"]["outputs_differ"] is True
    assert payload["set_adapter_ms"] >= 0.0


def test_seed_variance_schema() -> None:
    payload = _load("seed_variance.json")
    assert len(payload["per_seed"]) >= 2
    assert "exact_match_pct" in payload["aggregate"]
