"""Export curated figures, SHA-256 artifact manifest, and `space/data/repro_bundle.json`."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"
SPACE_DIR = PROJECT_ROOT / "space"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def human_size(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num_bytes} B"


def build_artifact_manifest(project_root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    """Collect the canonical Source-of-Truth file list and compute SHA-256 digests."""
    outputs = project_root / "outputs"
    reports = project_root / "reports"

    entries: list[tuple[str, Path]] = []
    for name in ("REPLICATION_REPORT.md", "VERDICT.md"):
        p = reports / name
        if p.exists():
            entries.append((f"reports/{name}", p))

    for p in sorted((outputs / "data").glob("*.json")):
        entries.append((f"data/{p.name}", p))

    for p in sorted((outputs / "metrics").glob("*.json")):
        entries.append((f"metrics/{p.name}", p))

    pytest_log = outputs / "metrics" / "pytest.log"
    if pytest_log.exists():
        entries.append(("metrics/pytest.log", pytest_log))

    for p in sorted((outputs / "plots").glob("*.png")):
        entries.append((f"figures/{p.name}", p))

    manifest: list[dict[str, Any]] = []
    for rel_path, abs_path in entries:
        size = abs_path.stat().st_size
        manifest.append(
            {
                "path": rel_path,
                "size_bytes": size,
                "size_human": human_size(size),
                "sha256": sha256_file(abs_path),
            }
        )
    return manifest


def export_bundle(project_root: Path = PROJECT_ROOT) -> Path:
    """Copy verified PNG plots and write `space/data/repro_bundle.json`."""
    outputs = project_root / "outputs"
    reports_figs = project_root / "reports" / "figures"
    space_figs = project_root / "space" / "figures"
    space_data = project_root / "space" / "data"

    reports_figs.mkdir(parents=True, exist_ok=True)
    space_figs.mkdir(parents=True, exist_ok=True)
    space_data.mkdir(parents=True, exist_ok=True)

    for png in sorted((outputs / "plots").glob("*.png")):
        shutil.copy2(png, reports_figs / png.name)
        shutil.copy2(png, space_figs / png.name)

    def _read_json(rel: str) -> dict[str, Any]:
        return json.loads((outputs / rel).read_text())

    hardware = _read_json("metrics/hardware_check.json")
    inspect = _read_json("metrics/lora_inspect.json")
    train_r8 = _read_json("metrics/train_history_r8.json")
    train_r32_path = outputs / "metrics" / "train_history_r32.json"
    train_r32 = json.loads(train_r32_path.read_text()) if train_r32_path.exists() else None
    baseline = _read_json("metrics/baseline_eval.json")
    lora_eval = _read_json("metrics/lora_eval.json")
    verify = _read_json("metrics/verify_claims.json")
    paper_analysis = _read_json("metrics/paper_analysis.json")
    fixed_prompts = json.loads((outputs / "data" / "fixed_prompts.json").read_text())

    def _optional_json(name: str) -> Any | None:
        path = outputs / "metrics" / name
        return json.loads(path.read_text()) if path.exists() else None

    quality_matrix = _optional_json("quality_matrix.json")
    rank_sweep = _optional_json("rank_sweep.json")
    peft_baselines = _optional_json("peft_baselines.json")
    seed_variance = _optional_json("seed_variance.json")
    adapter_swap = _optional_json("adapter_swap.json")
    full_ft_train = _optional_json("full_ft_train.json")

    fixed_map = {item["id"]: item.get("category", "") for item in fixed_prompts}
    lora_by_id = {item["id"]: item for item in lora_eval["eval_results"]}

    eval_pairs: list[dict[str, Any]] = []
    for base_row in baseline["eval_results"]:
        sid = base_row["id"]
        lora_row = lora_by_id[sid]
        eval_pairs.append(
            {
                "id": sid,
                "is_fixed": sid in fixed_map,
                "category": fixed_map.get(sid, ""),
                "context": base_row["context"],
                "question": base_row["question"],
                "gold_sql": base_row["gold_sql"],
                "base": {
                    "prediction": base_row["prediction"],
                    "raw_format_ok": base_row["raw_format_ok"],
                    "sqlite_valid": base_row["sqlite_valid"],
                    "exact_match": base_row["exact_match"],
                    "latency_ms": base_row["latency_ms"],
                },
                "lora": {
                    "prediction": lora_row["prediction"],
                    "raw_format_ok": lora_row["raw_format_ok"],
                    "sqlite_valid": lora_row["sqlite_valid"],
                    "exact_match": lora_row["exact_match"],
                    "latency_ms": lora_row["latency_ms"],
                },
            }
        )

    manifest = build_artifact_manifest(project_root)

    # Strip verbose per-step log_history from Space bundle, keeping compact loss_curve points
    train_r8_slim = {k: v for k, v in train_r8.items() if k != "log_history"}
    train_r8_slim["loss_curve"] = [
        {"step": int(row["step"]), "loss": round(float(row["loss"]), 4)}
        for row in train_r8.get("log_history", [])
        if "loss" in row and "step" in row
    ]
    train_r32_slim = (
        {k: v for k, v in train_r32.items() if k != "log_history"} if train_r32 else None
    )

    bundle = {
        "schema_version": "1.0.0",
        "paper": {
            "title": "LoRA: Low-Rank Adaptation of Large Language Models",
            "authors": "Edward Hu et al. (2021)",
            "arxiv_id": "2106.09685v2",
        },
        "hardware": hardware,
        "inspect": inspect,
        "train_r8": train_r8_slim,
        "train_r32": train_r32_slim,
        "verify": verify,
        "paper_analysis": paper_analysis,
        "quality_matrix": quality_matrix,
        "rank_sweep": rank_sweep,
        "peft_baselines": peft_baselines,
        "seed_variance": seed_variance,
        "adapter_swap": adapter_swap,
        "full_ft_train": full_ft_train,
        "eval_pairs": eval_pairs,
        "artifact_manifest": manifest,
    }

    bundle_path = space_data / "repro_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2))
    print(f"Exported Space bundle to {bundle_path} ({len(eval_pairs)} eval pairs, {len(manifest)} artifacts)")
    return bundle_path


if __name__ == "__main__":
    export_bundle()
