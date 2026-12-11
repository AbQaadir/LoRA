# LoRA Paper Replication on Apple Silicon (Meta Llama 3.2 1B)

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2106.09685v2-b31b1b.svg)](https://arxiv.org/abs/2106.09685v2)
[![HF Space](https://img.shields.io/badge/🤗%20Space-Qaadir%2FLoRA-blue.svg)](https://huggingface.co/spaces/Qaadir/LoRA)
[![HF Model](https://img.shields.io/badge/🤗%20Adapters-Qaadir%2FLoRA--Llama--3.2--1B--SQL-yellow.svg)](https://huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL)
[![HF Artifacts](https://img.shields.io/badge/🤗%20Source%20of%20Truth-Qaadir%2FLoRA--repro--artifacts-green.svg)](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)
[![Hardware](https://img.shields.io/badge/Apple%20Silicon-M5%20Pro%20MPS%20bf16-black.svg)](#hardware--environment)

A clean, end-to-end local replication of **Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685v2`)** using **Meta Llama 3.2 1B Instruct** on **Natural Language to SQL** (`b-mc2/sql-create-context`), engineered natively for **Apple Silicon (PyTorch MPS + `bfloat16`)**.

Every claim from the paper—parameter efficiency, zero-init identity, downstream quality jump, tiny checkpoint size, zero-latency weight merging, hot adapter swapping, **Table 7 SVD feature amplification**, and **Figure 3 Grassmann subspace similarity**—is empirically verified with SHA-256 checksummed source-of-truth artifacts archived on Hugging Face Hub.

> **Scope note:** this repository is a *transfer* of the LoRA method to Llama 3.2 1B / NL-to-SQL. It validates the paper's algorithmic and deployment claims on a modern open-weight model; it does not reproduce the paper's GPT-2/GPT-3 result tables.

> **Read the full technical analysis:** [Detailed Replication Report (`reports/REPLICATION_REPORT.md`)](reports/REPLICATION_REPORT.md) | [Executive Claim-by-Claim Verdict (`reports/VERDICT.md`)](reports/VERDICT.md) | [Interactive Explorer (HF Space)](https://huggingface.co/spaces/Qaadir/LoRA)

> **What's new in v0.2.0:** [Release Notes (`reports/RELEASE_NOTES_v0.2.0.md`)](reports/RELEASE_NOTES_v0.2.0.md) — 200-query held-out run, full-FT/rank/PEFT comparisons, and the LoRA-vs-full-FT caveat.

---

## Key Replication Results (Apple M5 Pro, 24 GB Unified Memory)

| Claim from Hu et al. (2021) | Measured Result | Status |
| --- | --- | --- |
| **Trainable Parameters** (Sec. 4.2, $W_q, W_v, r=8$) | **`851,968` / `1,236,666,368` (`0.0689%`)** — exact GQA formula match | Verified |
| **Step-0 Zero-Init Identity** (Sec. 4.1, $B_0 = 0$) | $\max \|B_0\|_\infty = 0.0$, $\max \|\text{logits}_{\text{LoRA}} - \text{logits}_{\text{Base}}\| = 0.0$ | Verified |
| **Training Speed & Convergence** (Sec. 5.5, 1k samples, 2 ep) | Loss **`0.274` → `0.0619`** in **`254.6 s`** (`2.37 GB` MPS alloc, `6.28 GB` peak driver) | Verified |
| **NL-to-SQL Quality Jump** ($n=200$ held-out queries) | Exact Match: `7.5%` → **`55.5%` (+48.0 pp, 95% CI `[49.0, 62.5]`)** \| SQLite Valid: `61.0%` → **`95.0%`** (extracted: `90.0%` → `95.0%`) \| Raw Format: `67.5%` → **`100.0%`** | Verified |
| **Checkpoint Size** (Sec. 4.2 & Footnote 4) | **`3.258 MB`** vs. `2.302 GB` base (**`723.5×` smaller**; 100 tasks: **`2.62 GB`** vs. `230.19 GB`) | Verified |
| **Zero-Latency Merge** (Sec. 4.1 & Table 1, B=1, L=128) | Base `21.127 ms` \| Unmerged `22.796 ms` (`+7.90%`) \| **Merged `21.063 ms` (`-0.30%`, within noise)** | Verified |
| **Hot Adapter Swapping** (Sec. 4.1) | `disable_adapter()` / `enable_adapter()` in **`1.84 ms` / `<0.01 ms`** (zero reload) | Verified |
| **Table 7 SVD Amplification** (Sec. 7.3 & App. H.4) | L8 `q_proj` proj `0.2146` vs `15.997` top-$W_0$; mean amp **`1.44×` (`q`) / `1.71×` (`v`)**; top-2 energy **`77.1%` / `75.2%`** | Verified |
| **Figure 3 Subspace Overlap** (Sec. 7.2, Eq. 4, Fn. 7) | $r=8$ vs $r=32$ left-singular $B$: L8 $\phi(1,32) =$ **`0.9381` / `0.9744`** vs `0.0134` Random; 16-layer mean $\phi(1,1) =$ **`0.7897` / `0.9049`** | Verified |
| **Full Fine-Tuning Baseline** (Sec. 2 & Table 4) | LoRA `55.5%` vs. Full FT **`70.5%`** exact match ($n=200$); paired Δ **`-15.0 pp`** (95% CI `[-21.0, -9.5]`) | Full FT stronger at 1B / 1k (not reproduced at this scale) |
| **Rank Sweep** (Sec. 7.1) | `r=1` `49.5%`, `r=4` `54.0%`, `r=8` `55.0%`, `r=32` `63.5%` (base `7.5%`; $\alpha/r$ fixed) | Verified |
| **PEFT Baselines** (Table 4) | LoRA `55.5%` \| IA3 `35.0%` \| Prompt Tuning `0.5%` | Verified |
| **Seed Variance** ($r=8$) | **`56.5% ± 1.32`** exact match across 3 seeds | Verified |

---

## Visual Proofs

| NL-to-SQL Quality Jump (Before vs. After) | Zero-Latency Merge Proof (`merge_and_unload()`) |
| :---: | :---: |
| ![Before vs After SQL Metrics](reports/figures/before_after_metrics.png) | ![Zero-Latency Merge Proof](reports/figures/latency_comparison.png) |

| Training Convergence (`SFTTrainer`, MPS `bf16`) | Section 7.3 / Table 7: Feature Amplification |
| :---: | :---: |
| ![Training Loss Curve](reports/figures/training_loss.png) | ![Table 7 SVD Amplification](reports/figures/amplification_factor.png) |

<p align="center">
  <img src="reports/figures/subspace_similarity.png" alt="Figure 3 Grassmann Subspace Similarity" width="95%" />
</p>

---

## Core Formulas Implemented & Verified

- **Low-Rank Forward Pass (Eq. 3):** $h = W_0 x + \frac{\alpha}{r} B A x$ with $A \in \mathbb{R}^{r \times d_{\text{in}}}, B \in \mathbb{R}^{d_{\text{out}} \times r}, B_0 = \mathbf{0}$.
- **GQA Trainable Parameters (Llama 3.2 1B):** $|\Theta| = 16 \times 8 \times \big((2048+2048) + (2048+512)\big) = 851{,}968\ (0.0689\%)$.
- **Zero-Latency Deployment Merge:** $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$.
- **SVD Feature Amplification (Sec. 7.3 & App. H.4):** $\frac{\|\Delta W\|_F}{\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F}$.
- **Grassmann Subspace Similarity (Eq. 4 & Fn. 7):** $\phi(B_{r_1}, B_{r_2}, i, j) = \frac{\|U_{B_{r_1}}^{i\top} U_{B_{r_2}}^j\|_F^2}{\min(i, j)} \in [0, 1]$.

---

## Use the Published Adapter Directly (Hugging Face Hub)

Load the verified `3.26 MB` LoRA adapter directly on top of `Llama-3.2-1B-Instruct`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "unsloth/Llama-3.2-1B-Instruct"
adapter_id = "Qaadir/LoRA-Llama-3.2-1B-SQL"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)

# Optional: fold W_0 + (alpha/r) * B @ A for zero additional inference latency
merged_model = model.merge_and_unload()
```

---

## Local Reproduction Quickstart

### Hardware & Environment
Tested on **Apple M5 Pro (24 GB Unified Memory, macOS 27.2.1, Python 3.12, `uv`)**. Works on any Apple Silicon Mac ($\ge 16\text{ GB}$ RAM) or CUDA GPU.

```bash
# 1. Sync environment
source .venv/bin/activate
uv sync

# 2. Run fast offline unit tests
pytest -v

# 3. Run the entire paper replication pipeline (Phases 1-7 + report)
uv run lora-demo run-all
```

Or run `./reproduce.sh` for a single-command end-to-end reproduction + Space bundle export. Use `./reproduce.sh --fast` to skip the full fine-tuning baseline and multi-seed runs.

### Step-by-Step CLI Commands

```bash
uv run lora-demo check          # Phase 1: Verify Apple Silicon MPS & bf16 precision
uv run lora-demo prepare        # Phase 2: Deterministic b-mc2/sql-create-context split (n=200 held-out)
uv run lora-demo baseline       # Phase 3: Untouched base model evaluation
uv run lora-demo inspect        # Phase 4: LoRA injection, GQA param audit & B=0 step-0 check
uv run lora-demo train          # Phase 5: SFTTrainer fine-tuning + loss convergence plot
uv run lora-demo verify         # Phase 6: Before/After, disk size, merge latency & hot swap
uv run lora-demo full-ft        # Full fine-tuning baseline (all 1.24B params) + eval
uv run lora-demo sweep-ranks    # Train/evaluate LoRA at r=1, 4, 8, 32
uv run lora-demo baselines      # IA3 and Prompt Tuning comparisons (Prefix Tuning substitution)
uv run lora-demo task-swap      # Two-task adapter swap without base reload
uv run lora-demo seed-variance  # r=8 across 3 seeds (mean ± std)
uv run lora-demo analyze        # Section 7: Table 7 SVD amplification & Fig. 3 subspace overlap
uv run lora-demo matrix         # Consolidated Base/LoRA/Full-FT/PEFT quality matrix
uv run lora-demo report         # Regenerate outputs/DEMO_REPORT.md
```

### Interactive Presentation Notebook

```bash
uv run jupyter lab notebooks/lora_paper_demo.ipynb
```

---

## Repository Structure

```text
LoRA/
├── LICENSE                          # MIT License
├── README.md                        # Project overview & visual proofs
├── pyproject.toml                   # uv / hatchling package config
├── reproduce.sh                     # One-command full reproduction script
├── main.py                          # CLI entry point delegate
├── notebooks/
│   └── lora_paper_demo.ipynb        # Interactive presentation notebook
├── reports/
│   ├── REPLICATION_REPORT.md        # Detailed scientific report with full formulas
│   ├── VERDICT.md                   # Claim-by-claim pass/fail verification scorecard
│   └── figures/                     # Curated high-DPI figures (5 PNGs)
├── space/                           # Static Hugging Face Space (Qaadir/LoRA)
│   ├── index.html                   # Interactive 200-query & 16-layer explorer (KaTeX)
│   ├── styles.css
│   ├── app.js
│   ├── data/repro_bundle.json       # Exported telemetry bundle
│   └── figures/
├── scripts/                         # Deterministic export & HF Hub publishing scripts
│   ├── export_space_bundle.py
│   ├── publish_hf_model.py
│   ├── publish_hf_dataset.py
│   └── publish_hf_space.py
├── src/lora_demo/                   # Core Python package
│   ├── config.py, device.py, data.py, evaluate.py, stats.py
│   ├── model.py, train.py, callbacks.py, verify_claims.py, paper_analysis.py
│   ├── full_finetune.py, sweeps.py, task_swap.py
│   ├── report.py, cli.py
└── tests/                           # Fast offline unit tests (pytest)
    ├── test_lora_math.py, test_sql_eval.py, test_stats.py
    ├── test_peft_configs.py, test_comparison_artifacts.py
    ├── test_narration_manifest.py
    └── test_release_bundle.py
```

---

## Citation

If you use this replication or the published adapters/artifacts, please cite the original LoRA paper:

```bibtex
@inproceedings{hu2022lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Edward J. Hu and Yelong Shen and Phillip Wallis and Zeyuan Allen-Zhu and Yuanzhi Li and Shean Wang and Lu Wang and Weizhu Chen},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2022},
  url={https://arxiv.org/abs/2106.09685}
}
```
