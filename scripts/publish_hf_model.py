"""Stage and publish the LoRA PEFT adapters to Hugging Face Model Hub (`Qaadir/LoRA-Llama-3.2-1B-SQL`)."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "Qaadir/LoRA-Llama-3.2-1B-SQL"

MODEL_CARD = """---
base_model: unsloth/Llama-3.2-1B-Instruct
library_name: peft
license: mit
language:
- en
datasets:
- b-mc2/sql-create-context
tags:
- lora
- peft
- llama-3.2
- text-to-sql
- nl2sql
- paper-reproduction
- apple-silicon
- pytorch-mps
pipeline_tag: text-generation
---

# LoRA-Llama-3.2-1B-SQL (Replication of Hu et al., 2021)

Low-Rank Adaptation (**LoRA**) adapters for **Meta Llama 3.2 1B Instruct** trained natively on **Apple Silicon (M5 Pro, PyTorch MPS + `bfloat16`)** as part of a full empirical replication of **Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685v2`)**.

- **Interactive Replication Explorer (HF Space):** [`Qaadir/LoRA`](https://huggingface.co/spaces/Qaadir/LoRA)
- **Source-of-Truth Artifacts & Telemetry (HF Dataset):** [`Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts)
- **Full Codebase & Technical Reports (GitHub):** [`AbQaadir/LoRA`](https://github.com/AbQaadir/LoRA)

---

## Repository Contents

- **Root (`adapter_model.safetensors`, `adapter_config.json`, tokenizer files):** Primary **rank $r = 8$, $\alpha = 16$** LoRA adapter (`3.258 MB`, `851,968` trainable parameters = `0.0689%` of the 1.236B model) targeting `q_proj` and `v_proj` across all 16 layers. Directly loadable via `PeftModel.from_pretrained`.
- **`adapters/r32/`:** Secondary **rank $r = 32$, $\alpha = 16$** LoRA adapter trained on the identical split & seed to reproduce **Section 7.2 / Figure 3** Grassmann subspace similarity $\\phi(B_{r=8}, B_{r=32}, i, j)$.
- **`SHA256SUMS.txt`:** Cryptographic checksums for all files in this repository.

---

## Core LoRA Formulas Verified

- **Low-Rank Reparametrization (Eq. 3):** $h = W_0 x + \\frac{\\alpha}{r} B A x$, initialized with $B_0 = \\mathbf{0}$ (verified step-0 max logit diff $= 0.0$).
- **Exact GQA Parameter Count (Llama 3.2 1B):** $16 \\times 8 \\times ((2048 + 2048) + (2048 + 512)) = 851{,}968$ (`0.0689%`).
- **Zero-Latency Deployment Merge:** $W_{\\text{merged}} = W_0 + \\frac{\\alpha}{r} B A$ via `merge_and_unload()`.

---

## Verified Benchmark Results (`n = 50` Held-Out NL-to-SQL Queries)

| Metric | Base `Llama-3.2-1B-Instruct` | LoRA `r=8` (This Adapter) | Gain |
| --- | --- | --- | --- |
| **Raw SQL Format Compliance** | `72.0%` | **`100.0%`** | `+28.0 pp` |
| **SQLite Schema-Valid (Compiles)** | `72.0%` | **`98.0%`** | `+26.0 pp` |
| **Exact Normalized SQL Match** | `14.0%` | **`64.0%`** | **`+50.0 pp (4.6×)`** |
| **Adapter Disk Size vs. Base (`bf16`)** | `2.302 GB` | **`3.258 MB`** | **`723.5× smaller`** |
| **Online Latency (Batch=1, SeqLen=128)** | `20.61 ms` | **`20.48 ms` (merged)** vs. `22.13 ms` (unmerged) | **`-0.65%` (zero overhead)** |

---

## Quickstart Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "unsloth/Llama-3.2-1B-Instruct"
adapter_id = "Qaadir/LoRA-Llama-3.2-1B-SQL"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id, dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)

# Optional: fold W_0 + (alpha/r) * B @ A for zero additional inference latency
merged = model.merge_and_unload()

messages = [
    {
        "role": "system",
        "content": (
            "You are an expert SQL assistant. Given a database schema and a question, "
            "return ONLY a valid SQL query with no explanation or markdown formatting."
        ),
    },
    {
        "role": "user",
        "content": (
            "Schema:\\nCREATE TABLE employees (name VARCHAR, department VARCHAR, salary INTEGER)\\n\\n"
            "Question:\\nWhat is the average salary of employees in Engineering?"
        ),
    },
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(merged.device)
out = merged.generate(**inputs, max_new_tokens=96, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Training Hyperparameters

- **Method:** Pure 16-bit LoRA (`bf16` on Apple M5 Pro MPS, no 4-bit quantization)
- **Target Modules:** `q_proj`, `v_proj` (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`)
- **Dataset:** 1,000 shuffled samples (`seed=42`) from `b-mc2/sql-create-context`
- **Optimizer:** AdamW, `lr=2e-4`, linear decay with 6% warmup, `epochs=2`, effective batch size `16`, `completion_only_loss=True`
- **Loss Convergence:** `0.2708` → `0.0616` in 126 steps (`236.5s` on M5 Pro)
"""


def _write_sha256sums(root: Path) -> None:
    lines: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.relative_to(root).as_posix()
        lines.append(f"{h}  {rel}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")


def publish_model(repo_id: str = DEFAULT_REPO_ID, dry_run: bool = False) -> None:
    r8_dir = PROJECT_ROOT / "outputs" / "adapters" / "r8"
    r32_dir = PROJECT_ROOT / "outputs" / "adapters" / "r32"
    if not (r8_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Primary adapter missing at {r8_dir}")

    with tempfile.TemporaryDirectory(prefix="lora_hf_model_") as tmp:
        stage = Path(tmp)
        for fname in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ):
            src = r8_dir / fname
            if src.exists():
                shutil.copy2(src, stage / fname)

        if (r32_dir / "adapter_model.safetensors").exists():
            sub_r32 = stage / "adapters" / "r32"
            sub_r32.mkdir(parents=True, exist_ok=True)
            for fname in ("adapter_model.safetensors", "adapter_config.json"):
                src = r32_dir / fname
                if src.exists():
                    shutil.copy2(src, sub_r32 / fname)

        shutil.copy2(PROJECT_ROOT / "LICENSE", stage / "LICENSE")
        (stage / "README.md").write_text(MODEL_CARD)
        _write_sha256sums(stage)

        staged_files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
        print(f"Staged {len(staged_files)} files for HF Model `{repo_id}`:", staged_files)
        if dry_run:
            return

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Publish LoRA Llama-3.2-1B-SQL adapters (r=8 primary + r=32 analysis) & Model Card",
            delete_patterns=["*"],
        )
        print(f"Published model repo: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    publish_model(repo_id=args.repo_id, dry_run=args.dry_run)
