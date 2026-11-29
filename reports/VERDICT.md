# LoRA Paper Replication Verdict (`arXiv:2106.09685v2`)

**Paper:** Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen — *LoRA: Low-Rank Adaptation of Large Language Models* ([arXiv:2106.09685v2](https://arxiv.org/abs/2106.09685v2))  
**Target Model:** Meta Llama 3.2 1B Instruct (`unsloth/Llama-3.2-1B-Instruct`, 1.236B parameters, pure `bfloat16`)  
**Downstream Task:** Natural Language to SQL (`b-mc2/sql-create-context`, 1,000 train / 50 held-out eval / 5 frozen showcase queries)  
**Hardware:** Local Apple M5 Pro (24 GB Unified Memory, PyTorch `2.15.0` MPS + native `bfloat16`)  
**Source-of-Truth Artifacts:** [`Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts) | **Adapters:** [`Qaadir/LoRA-Llama-3.2-1B-SQL`](https://huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL) | **Interactive Explorer:** [`Qaadir/LoRA`](https://huggingface.co/spaces/Qaadir/LoRA)

---

## Claim-by-Claim Verification Scorecard

| # | Paper Claim & Reference | Verification Metric | Measured Result | Verdict |
| --- | --- | --- | --- | --- |
| 1 | **Parameter Efficiency** (Sec. 4.2, Eq. 3) | Trainable params on $W_q, W_v$ ($r=8, \alpha=16$) | **`851,968` / `1,236,666,368` (`0.0689%`)** — exact match to GQA analytical formula across 32 projections | **PASS** |
| 2 | **Zero-Initialization Identity** (Sec. 4.1) | $\max \|B_0\|_\infty$ and step-0 logit diff vs. untouched base | $\max |B_0| = 0.0$, $\max |\text{logits}_{\text{LoRA}} - \text{logits}_{\text{Base}}| = 0.0$ | **PASS** |
| 3 | **Fast, Low-Memory Convergence** (Sec. 5.5, Table 12) | Completion-only loss & wall-clock time on M5 Pro MPS (`bf16`) | Loss **`0.2708` → `0.0616`** over 126 steps (`236.5s`, `8.46 samples/s`); `2.37 GB` allocated / `7.24 GB` driver | **PASS** |
| 4 | **Downstream Quality Jump** (Sec. 2, Table 4) | Held-out NL-to-SQL ($n=50$) Base vs. LoRA `r=8` | Raw Format: `72.0%` → **`100.0%`** (+28.0 pp); SQLite Compiles: `72.0%` → **`98.0%`** (+26.0 pp); Exact Normalized Match: `14.0%` → **`64.0%`** (**+50.0 pp, 4.6×**) | **PASS** |
| 5 | **Massive Checkpoint Reduction** (Sec. 4.2, Fn. 4) | `adapter_model.safetensors` vs. `bf16` base model | **`3.258 MiB` weights** vs. `2.302 GiB` (**`723.5×` smaller**; full folder `19.686 MiB` incl. 16 MiB tokenizer; 100 tasks: **`2.62 GiB`** vs. `230.19 GiB` Full FT) | **PASS** |
| 6 | **Zero Additional Inference Latency** (Sec. 4.1, Table 1) | Batch=1, SeqLen=128, 50 synchronized MPS trials | Base: `20.09 ms` \| Unmerged LoRA: `22.43 ms` (**`+11.67%`**) \| **Merged LoRA ($W_0 + \frac{\alpha}{r}BA$): `20.59 ms` (`+2.48%`, within ±1 ms std)**; exact greedy output parity (`True`) | **PASS** |
| 7 | **Hot Task / Adapter Swapping** (Sec. 4.1) | In-memory `disable_adapter()` / `enable_adapter()` toggle on `eval_4` | **`1.83 ms`** disable / **`<0.01 ms`** enable without reloading base weights; Base wraps SQL in Markdown (SQLite rejected) → LoRA returns exact raw SQL | **PASS** |
| 8 | **Task-Specific Feature Amplification** (Sec. 7.3, Table 7, App. H.4) | SVD projection $\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F$ vs. $\|U_{W_0}^\top W_0 V_{W_0}\|_F$ & amplification | Layer 8 `q_proj`: `0.2171` vs `15.997` (does not repeat top $W_0$ dirs); 16-layer mean amplification **`1.44×` (`q_proj`) / `1.70×` (`v_proj`)**; top-2 singular values hold **`77.0%` (`q_proj`) / `75.3%` (`v_proj`)** of update energy | **PASS** |
| 9 | **Intrinsic Low-Rank Subspace Overlap** (Sec. 7.2, Eq. 4, Fig. 3, Fn. 7) | Grassmann similarity $\phi(B_{r=8}, B_{r=32}, i, j)$ vs. Random Gaussian | Layer 8 $\phi(1, 32) =$ **`0.9390` (`ΔW_q`) / `0.9751` (`ΔW_v`)** vs `0.0134` Random; **16-layer mean $\phi(1, 1) =$ `0.7887` (`ΔW_q`) / `0.9059` (`ΔW_v`)** vs `0.0014` Random | **PASS** |

---

## Overall Verdict

**ALL 9 CORE CLAIMS REPRODUCED AND INDEPENDENTLY VERIFIED** on local consumer Apple Silicon hardware with deterministic seeds, automated unit tests (`pytest`: 8/8 passing + release bundle checks), raw JSON telemetry, and SHA-256 checksummed source-of-truth artifacts hosted on Hugging Face Hub.
