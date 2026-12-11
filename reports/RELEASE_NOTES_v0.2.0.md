# Release Notes — v0.2.0

**Release date:** 2026-12-11
**Branch:** `release/v0.2.0-200q`
**Scope:** Completed 200-query held-out replication plus new comparative experiments (full fine-tuning, rank sweep, PEFT baselines, seed variance, latency, adapter swap, Section 7 analysis).

---

## Summary of Changes

This release upgrades the replication from a single-adapter demonstration to a fully comparative study on a held-out set of **n = 200** queries. The base model and LoRA adapter are unchanged in method; what is new is the breadth of baselines, the statistical treatment of results, and the explicit accounting of where LoRA does **not** match full fine-tuning at this scale.

- Held-out evaluation expanded to **n = 200** with 95% confidence intervals.
- Added **full fine-tuning** baseline (same data, same schedule).
- Added **rank sweep** (`r = 1, 4, 8, 32`, `α/r` fixed).
- Added **PEFT baselines** (IA3, Prompt Tuning; Prefix Tuning substituted).
- Added **seed variance** across seeds 42/43/44 at `r = 8`.
- Added **paired significance testing** for LoRA vs. full FT.
- Added **latency** benchmarking (unmerged vs. merged) and **two-task adapter swap**.
- Added consolidated quality matrix, rank-sweep and PEFT figures.
- Version bumped to `0.2.0`; repo planning files (`.kilo/`) ignored.

---

## Headline Results (held-out n = 200)

| Configuration | Exact Match | SQLite Valid | Raw Format |
| --- | --- | --- | --- |
| Base Llama 3.2 1B | 7.5% `[4.0, 11.0]` | 61.0% | 67.5% |
| LoRA `r = 8` | 55.5% `[49.0, 62.5]` | 95.0% | 100% |
| Full fine-tuning | 70.5% `[64.0, 76.5]` | 97.0% | 100% |

**LoRA vs. Full FT (paired):** exact-match delta **−15.0 pp** (95% CI `[−21.0, −9.5]`, significant).

| Property | LoRA `r = 8` | Full fine-tuning |
| --- | --- | --- |
| Trainable params | 851,968 (0.0689%) | 1,235,814,400 |
| Adapter/checkpoint size | 3.258 MiB | 2,357.1 MiB (2.302 GiB), 723.5× larger |
| Peak driver memory | 6,283.3 MB | 15,425.8 MB |
| Training time | 254.55 s | 477.56 s (126 steps) |
| Train loss | 0.274 → 0.0619 | 0.2272 → 0.0142 |

---

## Additional Experiments

| Experiment | Result |
| --- | --- |
| Rank sweep (`α/r` fixed) | `r=1` 49.5%; `r=4` 54.0%; `r=8` 55.0%; `r=32` 63.5% (base 7.5%) |
| PEFT baselines | IA3 35.0%; Prompt Tuning 0.5% (Prefix Tuning could not be trained with this PEFT/transformers version) |
| Seed variance (`r = 8`, seeds 42/43/44) | Exact match 56.5% ± 1.32; SQLite 95.67 ± 0.76; raw 100 ± 0 |
| Latency (B=1, L=128, 50 MPS trials) | base 21.127 ms; unmerged 22.796 ms (+7.90%); merged 21.063 ms (−0.30%, within noise); merge rel. error 0.001446; greedy parity `True` |
| Section 7 amplification | mean 1.44× `q` / 1.71× `v`; L8 `φ(1,32)` 0.9381 / 0.9744 vs. 0.0134 random; 16-layer mean `φ(1,1)` 0.7897 / 0.9049 |
| Two-task swap | base weights unchanged `True`; `load_adapter` 34.4 ms; `set_adapter` 1.07 ms; both prompts differ |
| Checkpoint size | 3.258 MiB vs. 2,357.1 MiB (2.302 GiB), 723.5× smaller |

---

## Important Caveat: LoRA Is Not ≈ Full FT Here

At **1B parameters and 1,000 training samples**, full fine-tuning reaches **70.5%** exact match versus **55.5%** for LoRA `r = 8`—a **15.0 pp** gap that is significant (95% CI `[−21.0, −9.5]`).

The paper's claim that LoRA is roughly equivalent to full fine-tuning is **not reproduced** at this scale. LoRA remains dramatically cheaper (0.0689% of parameters, 723.5× smaller checkpoints, ~40% of the peak memory) and clearly beats the other PEFT methods tested, but it leaves measurable accuracy on the table relative to full FT here.

---

## New Artifacts and Files

**Reports and figures**
- `reports/RELEASE_NOTES_v0.2.0.md` (this file)
- `reports/figures/quality_matrix.png`
- `reports/figures/rank_sweep.png`
- `reports/figures/peft_baselines.png`
- Updated `reports/REPLICATION_REPORT.md` and `reports/VERDICT.md`

**Metrics (`outputs/metrics/`)**
- `full_ft_train.json`, `full_ft_eval.json`
- `rank_eval_r1.json`, `rank_eval_r4.json`, `rank_eval_r8.json`, `rank_eval_r32.json`, `rank_sweep.json`
- `seed_eval_r8_s42.json`, `seed_eval_r8_s43.json`, `seed_eval_r8_s44.json`, `seed_variance.json`
- `ia3_eval.json`, `prompt_eval.json`, `peft_baselines.json`, `peft_baselines_status.json`
- `adapter_swap.json`, `train_task_b.json`, `quality_matrix.json`
- `train_history_sweep_r1.json`, `train_history_sweep_r4.json`, `train_history_sweep_r32.json`, `train_history_r8_seed43.json`, `train_history_r8_seed44.json`

**Code**
- `src/lora_demo/full_finetune.py`, `src/lora_demo/sweeps.py`, `src/lora_demo/task_swap.py`, `src/lora_demo/stats.py`
- New/updated CLI commands: `full-ft`, `sweep-ranks`, `baselines`, `task-swap`, `seed-variance`, `matrix`
- New tests under `tests/` covering comparison artifacts, PEFT configs, and statistics

---

## Verification

Run from the repository root on Apple Silicon:

```bash
uv run pytest -q                              # 25 tests
uv run lora-demo matrix                       # rebuild outputs/metrics/quality_matrix.json
uv run python scripts/export_space_bundle.py  # rebuild space/data/repro_bundle.json
```

All numbers in this document are sourced from checked-in JSON under `outputs/metrics/`.

---

## Deferred (not part of this branch push)

- The Space **source** is included in this branch, but **nothing was re-uploaded or published to Hugging Face** (Model, Dataset, or Space) in this release.
- **Narration re-recording** is **deferred**. Existing narration/audio is unchanged, and no audio was regenerated.

These items are tracked for a later release and are explicitly out of scope for the `release/v0.2.0-200q` push.
