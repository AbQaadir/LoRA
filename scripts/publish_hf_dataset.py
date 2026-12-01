"""Stage and publish the Source-of-Truth replication archive to Hugging Face Dataset Hub (`Qaadir/LoRA-repro-artifacts`)."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "Qaadir/LoRA-repro-artifacts"

DATASET_CARD = """---
license: mit
language:
- en
tags:
- lora
- peft
- llama-3.2
- paper-reproduction
- text-to-sql
- svd-analysis
- apple-silicon
- artifacts
size_categories:
- 1K<n<10K
---

# LoRA Paper Replication — Source-of-Truth Artifacts (`arXiv:2106.09685v2`)

Canonical, SHA-256 checksummed **Source-of-Truth** artifact archive for the local Apple Silicon (M5 Pro, `mps` + `bfloat16`) replication of **Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*** on **Meta Llama 3.2 1B Instruct** (`b-mc2/sql-create-context`).

- **Interactive Replication Explorer (HF Space):** [`Qaadir/LoRA`](https://huggingface.co/spaces/Qaadir/LoRA)
- **PEFT LoRA Adapters (HF Model):** [`Qaadir/LoRA-Llama-3.2-1B-SQL`](https://huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL)
- **Codebase & Reproducible CLI (GitHub):** [`AbQaadir/LoRA`](https://github.com/AbQaadir/LoRA)

---

## Archive Directory Layout

| Directory | Contents | Purpose |
| --- | --- | --- |
| `reports/` | `REPLICATION_REPORT.md`, `VERDICT.md` | Full mathematical derivations (Eq. 1–4, GQA params, SVD amplification, Grassmann similarity) & 9-claim scorecard |
| `data/` | `train_samples.json` (1,000), `eval_samples.json` (50), `fixed_prompts.json` (5) | Exact deterministic splits (`seed=42`) from `b-mc2/sql-create-context` |
| `metrics/` | `hardware_check.json`, `lora_inspect.json`, `baseline_eval.json`, `lora_eval.json`, `train_history_r8.json`, `train_history_r32.json`, `verify_claims.json`, `paper_analysis.json`, `pytest.log` | Complete raw JSON telemetry, per-query predictions, 50-trial MPS latencies, 16-layer SVD tables, and unit test verification |
| `figures/` | `training_loss.png`, `before_after_metrics.png`, `latency_comparison.png`, `amplification_factor.png`, `subspace_similarity.png` | Publication-grade 150 DPI plots generated directly from the verified run |
| `SHA256SUMS.txt` | Cryptographic SHA-256 digests | Bit-exact integrity verification for every file in this repository |

---

## Headline Verified Metrics

- **Trainable Parameters (Sec. 4.2):** `851,968 / 1,236,666,368` (**`0.0689%`**) across 32 GQA `q_proj`/`v_proj` layers; step-0 zero-init logit diff = **`0.0`**.
- **Training Convergence (Sec. 5.5):** Completion-only loss **`0.2708` → `0.0616`** over 126 steps (`236.5s` on Apple M5 Pro MPS `bf16`).
- **Held-Out NL-to-SQL Quality ($n=50$):** Raw format `72.0%` → **`100.0%`**, SQLite compiles `72.0%` → **`98.0%`**, Exact Match `14.0%` → **`64.0%` (+50.0 pp)**.
- **Storage & Zero-Latency Merge (Sec. 4.1–4.2, Table 1):** `3.258 MB` adapter (`723.5×` smaller than `2.302 GB` base); Batch=1 SeqLen=128 latency: Base `20.61 ms` | Unmerged `22.13 ms` (`+7.38%`) | **Merged `20.48 ms` (`-0.65%`)**.
- **Section 7 Proofs (Table 7 & Figure 3):** Layer 8 SVD projection `0.217` vs `16.00` top-$W_0$ (all-layer mean amplification `1.44×` `q_proj` / `1.70×` `v_proj`); Grassmann overlap ($r=8$ vs $r=32$, left-singular $B$): L8 $\\phi(1,32) = 0.939 / 0.975$ vs `0.013` random, 16-layer mean $\\phi(1,1) = 0.789 / 0.906$.

## Verify Integrity Locally

```bash
huggingface-cli download Qaadir/LoRA-repro-artifacts --repo-type dataset --local-dir ./lora-artifacts
cd lora-artifacts && shasum -a 256 -c SHA256SUMS.txt
```
"""


def _write_sha256sums(root: Path) -> None:
    lines: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.relative_to(root).as_posix()
        lines.append(f"{h}  {rel}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")


def publish_dataset(repo_id: str = DEFAULT_REPO_ID, dry_run: bool = False) -> None:
    outputs = PROJECT_ROOT / "outputs"
    reports = PROJECT_ROOT / "reports"

    with tempfile.TemporaryDirectory(prefix="lora_hf_dataset_") as tmp:
        stage = Path(tmp)
        for sub in ("reports", "data", "metrics", "figures"):
            (stage / sub).mkdir(parents=True, exist_ok=True)

        for name in ("REPLICATION_REPORT.md", "VERDICT.md"):
            shutil.copy2(reports / name, stage / "reports" / name)

        for p in sorted((outputs / "data").glob("*.json")):
            shutil.copy2(p, stage / "data" / p.name)

        for p in sorted((outputs / "metrics").glob("*.json")):
            shutil.copy2(p, stage / "metrics" / p.name)

        pytest_log = outputs / "metrics" / "pytest.log"
        if pytest_log.exists():
            shutil.copy2(pytest_log, stage / "metrics" / "pytest.log")

        for p in sorted((outputs / "plots").glob("*.png")):
            shutil.copy2(p, stage / "figures" / p.name)

        shutil.copy2(PROJECT_ROOT / "LICENSE", stage / "LICENSE")
        (stage / "README.md").write_text(DATASET_CARD)
        _write_sha256sums(stage)

        staged_files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
        print(f"Staged {len(staged_files)} files for HF Dataset `{repo_id}`:", staged_files)
        if dry_run:
            return

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Publish LoRA paper replication Source-of-Truth artifacts, reports, figures & SHA256SUMS",
            delete_patterns=["*"],
        )
        print(f"Published dataset repo: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    publish_dataset(repo_id=args.repo_id, dry_run=args.dry_run)
