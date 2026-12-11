# LoRA Paper Replication Verdict (`arXiv:2106.09685v2`)

**Paper:** Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen — *LoRA: Low-Rank Adaptation of Large Language Models* ([arXiv:2106.09685v2](https://arxiv.org/abs/2106.09685v2))  
**Target Model:** Meta Llama 3.2 1B Instruct (`unsloth/Llama-3.2-1B-Instruct`, 1.236B parameters, pure `bfloat16`)  
**Downstream Task:** Natural Language to SQL (`b-mc2/sql-create-context`, 1,000 train / 200 held-out eval / 5 frozen showcase queries)  
**Hardware:** Local Apple M5 Pro (24 GB Unified Memory, PyTorch `2.15.0` MPS + native `bfloat16`)  
**Source-of-Truth Artifacts:** [`Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts) | **Adapters:** [`Qaadir/LoRA-Llama-3.2-1B-SQL`](https://huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL) | **Interactive Explorer:** [`Qaadir/LoRA`](https://huggingface.co/spaces/Qaadir/LoRA)

> **Scope:** this is a *transfer* of the LoRA method to **Llama 3.2 1B / NL-to-SQL**, not a reproduction of the paper's GPT-2/GPT-3 result tables. All claims below are self-verified by this repository's automated tests and raw JSON artifacts; they are not third-party independently verified.

---

## Claim-by-Claim Verification Scorecard

| # | Paper Claim & Reference | Verification Metric | Measured Result | Verdict |
| --- | --- | --- | --- | --- |
| 1 | **Parameter Efficiency** (Sec. 4.2, Eq. 3) | Trainable params on $W_q, W_v$ ($r=8, \alpha=16$) | **`851,968` / `1,236,666,368` (`0.0689%`)** — exact match to GQA analytical formula across 32 projections | **PASS** |
| 2 | **Zero-Initialization Identity** (Sec. 4.1) | $\max \|B_0\|_\infty$ and step-0 logit diff vs. untouched base | $\max \|B_0\| = 0.0$, $\max \|\text{logits}_{\text{LoRA}} - \text{logits}_{\text{Base}}\| = 0.0$ | **PASS** |
| 3 | **Fast, Low-Memory Convergence** (Sec. 5.5, Table 12) | Completion-only loss & wall-clock time on M5 Pro MPS (`bf16`) | Loss **`0.274` → `0.0619`** over 126 steps (`254.6 s`); `2.37 GB` allocated / `6.28 GB` peak driver | **PASS** |
| 4 | **Downstream Quality Jump** (Sec. 2, Table 4) | Held-out NL-to-SQL ($n=200$) Base vs. LoRA `r=8` | Raw Format: `67.5%` → **`100.0%`**; SQLite Compiles: `61.0%` → **`95.0%`** (extracted: `90.0%` → `95.0%`); Exact Normalized Match: `7.5%` → **`55.5%`** (`+48.0 pp`, 95% CI `[49.0, 62.5]`) | **PASS** |
| 5 | **Massive Checkpoint Reduction** (Sec. 4.2, Fn. 4) | `adapter_model.safetensors` vs. `bf16` base model | **`3.258 MiB` weights** vs. `2.302 GiB` (**`723.5×` smaller**; full folder `19.686 MiB`; 100 tasks: **`2.62 GiB`** vs. `230.19 GiB` Full FT) | **PASS** |
| 6 | **Zero Additional Inference Latency** (Sec. 4.1, Table 1) | Batch=1, SeqLen=128, 50 synchronized MPS trials | Base: `21.127 ms` \| Unmerged LoRA: `22.796 ms` (**`+7.90%`**) \| **Merged LoRA: `21.063 ms` (`-0.30%`, within noise)**; exact greedy output parity (`True`) | **PASS** |
| 7 | **Hot Task / Adapter Swapping** (Sec. 4.1) | In-memory `disable_adapter()` / `enable_adapter()` toggle | **`1.84 ms`** disable / **`<0.01 ms`** enable without reloading base weights; outputs change with adapter enabled | **PASS** |
| 8 | **Task-Specific Feature Amplification** (Sec. 7.3, Table 7, App. H.4) | SVD projection $\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F$ vs. $\|U_{W_0}^\top W_0 V_{W_0}\|_F$ & amplification | Layer 8 `q_proj`: `0.2146` vs `15.997`; 16-layer mean amplification **`1.44×` (`q_proj`) / `1.71×` (`v_proj`)**; top-2 singular values hold **`77.1%` (`q_proj`) / `75.2%` (`v_proj`)** of update energy | **PASS** |
| 9 | **Intrinsic Low-Rank Subspace Overlap** (Sec. 7.2, Eq. 4, Fig. 3, Fn. 7) | Grassmann similarity $\phi(B_{r=8}, B_{r=32}, i, j)$ vs. Random Gaussian | Layer 8 $\phi(1, 32) =$ **`0.9381` (`ΔW_q`) / `0.9744` (`ΔW_v`)** vs `0.0134` Random; 16-layer mean $\phi(1, 1) =$ **`0.7897` (`ΔW_q`) / `0.9049` (`ΔW_v`)** vs `0.0014` Random | **PASS** |

---

## Additional Comparative Experiments (outside the paper's tables)

These were added to make the replication defensible; they are reported honestly even where the paper's headline framing is **not** reproduced.

| Comparison | Measured Result | Interpretation |
| --- | --- | --- |
| **LoRA vs. full fine-tuning** ($n=200$) | LoRA `55.5%` `[49.0, 62.5]` vs. Full FT **`70.5%`** `[64.0, 76.5]`; paired Δ **`-15.0 pp`** (95% CI `[-21.0, -9.5]`, significant) | **Full FT is stronger at 1B / 1k samples.** The paper's "LoRA ≈ full FT" result is **not** reproduced at this scale; LoRA is competitive for `0.0689%` of parameters but leaves accuracy on the table. |
| **Rank sweep** ($\alpha/r$ fixed) | `r=1`: `49.5%`; `r=4`: `54.0%`; `r=8`: `55.0%`; `r=32`: `63.5%` (base `7.5%`) | Even **`r=1`** captures most of the gain, supporting the "tiny rank suffices" claim; `r=32` is best on this task. |
| **PEFT baselines** | LoRA `55.5%`; IA3 `35.0%`; Prompt Tuning `0.5%` | LoRA is the strongest tested PEFT method here. Prefix Tuning was **not runnable** with this PEFT/transformers version (prefix-cache/attention-mask mismatch); Prompt Tuning was substituted and is reported as such. |
| **Seed variance** ($r=8$, 3 seeds) | Exact match **`56.5% ± 1.32`**; SQLite `95.67% ± 0.76`; raw format `100% ± 0` | Run-to-run spread is small; MPS seeds are not bit-exact. |
| **Peak training memory** | LoRA `6.28 GB` vs. Full FT `15.43 GB` driver-allocated | LoRA uses ~40% of the full-FT memory footprint at this scale. |
| **Two-task adapter swap** | Base weights unchanged: `True`; `load_adapter` `34.4 ms`; `set_adapter` `1.07 ms`; both prompts change with the active adapter | The paper's swap claim holds with two genuinely different task adapters, not just one adapter toggled on/off. |

---

## Overall Verdict

**ALL 9 CORE METHOD CLAIMS VALIDATED** on local consumer Apple Silicon hardware with the repository's own automated tests, raw JSON telemetry, and SHA-256 checksummed artifacts.

**Important caveat:** the added full-fine-tuning comparison shows **LoRA does not match full FT at 1B / 1,000 samples** (`55.5%` vs. `70.5%` exact match). This does not refute the paper (whose result is at GPT-3 scale, where full FT is impractical); it shows that the "LoRA ≈ full FT" claim is scale- and data-dependent and is **not reproduced by this transfer**. The rank sweep, PEFT baselines, seed variance, and two-task swap are included so the report can be judged on more than the base-vs-LoRA delta alone.
