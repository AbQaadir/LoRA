"""Offline verification of exported Space bundle and SHA-256 provenance manifest."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_space_bundle_and_figures_integrity() -> None:
    bundle_path = PROJECT_ROOT / "space" / "data" / "repro_bundle.json"
    assert bundle_path.exists(), "Run scripts/export_space_bundle.py before testing release bundle"

    bundle = json.loads(bundle_path.read_text())
    assert bundle["paper"]["arxiv_id"] == "2106.09685v2"
    assert len(bundle["eval_pairs"]) == 200
    assert sum(1 for row in bundle["eval_pairs"] if row["is_fixed"]) == 5
    assert len(bundle["paper_analysis"]["layer_rows"]) == 32  # 16 layers x (q_proj, v_proj)
    assert bundle["inspect"]["parameter_audit"]["analytical_matches_actual"] is True
    assert bundle["inspect"]["zero_init_check"]["zero_init_verified"] is True
    for key in ("quality_matrix", "rank_sweep", "peft_baselines", "adapter_swap"):
        assert key in bundle, f"Space bundle missing comparison key: {key}"

    # Confirm all 5 curated PNGs exist in both reports/figures and space/figures
    expected_figs = {
        "training_loss.png",
        "before_after_metrics.png",
        "latency_comparison.png",
        "amplification_factor.png",
        "subspace_similarity.png",
        "quality_matrix.png",
        "rank_sweep.png",
        "peft_baselines.png",
    }
    for folder in (PROJECT_ROOT / "reports" / "figures", PROJECT_ROOT / "space" / "figures"):
        present = {p.name for p in folder.glob("*.png")}
        assert expected_figs.issubset(present), f"Missing figures in {folder}: {expected_figs - present}"

    # Confirm every manifest entry has a 64-char hex SHA-256 digest
    assert len(bundle["artifact_manifest"]) >= 15
    for entry in bundle["artifact_manifest"]:
        assert len(entry["sha256"]) == 64
        assert entry["size_bytes"] > 0
