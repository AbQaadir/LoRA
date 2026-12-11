# Detailed Paper Replication Report: LoRA (Hu et al., 2021) on Apple Silicon

> **Reference Paper:** Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685v2, October 2021.  
> **Author & Maintainer:** Abdul Qaadir  
> **Codebase:** [`github.com/AbQaadir/LoRA`](https://github.com/AbQaadir/LoRA)  
> **Model Adapters:** [`huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL`](https://huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL)  
> **Source-of-Truth Artifacts:** [`huggingface.co/datasets/Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts)  
> **Interactive Space:** [`huggingface.co/spaces/Qaadir/LoRA`](https://huggingface.co/spaces/Qaadir/LoRA)

---

## 1. Executive Overview

This repository provides a transparent, zero-shortcut, end-to-end validation of the core algorithmic, deployment, and linear-algebraic claims of **LoRA (Low-Rank Adaptation)** on a modern open-weight Transformer (**Meta Llama 3.2 1B Instruct**, 1.236B parameters) running **100% locally on an Apple M5 Pro (24 GB Unified Memory)** in pure 16-bit precision (**PyTorch MPS + native `bfloat16`**, without 4-bit quantization).

> **Scope:** this is a *transfer* of the LoRA method to Llama 3.2 1B / NL-to-SQL, not a reproduction of the paper's GPT-2/GPT-3 result tables. Absolute numbers are therefore compared qualitatively, not numerically, to the original paper.

Matching the paper's motivating **Natural Language to SQL (NL2SQL)** benchmark (Section 2 & Appendix C), we fine-tune only **`0.0689%`** of model parameters (`851,968` out of `1,236,666,368`) on 1,000 schema-conditioned SQL pairs from `b-mc2/sql-create-context` in under 4 minutes, and verify:

1. **Exact Mathematical Formulation (Section 4.1–4.2):** Step-0 zero-init identity ($B_0 = 0 \implies \Delta W = 0$) and exact Grouped-Query Attention (GQA) parameter accounting.
2. **Dramatic Downstream Adaptation (Section 2 & Table 4):** Exact normalized SQL match jumps from **`7.5%` → `55.5%` (+48.0 pp, 95% CI `[49.0, 62.5]`)**, SQLite schema-valid compilation jumps from **`61.0%` → `95.0%`**, and raw format compliance reaches **`100.0%`** (all `n=200`).
3. **Production Deployment Claims (Section 3, Table 1 & Section 4.1–4.2):** Adapter checkpoint drops to **`3.258 MB` (`723.5×` smaller than the `2.302 GB` base model)**, `merge_and_unload()` eliminates the **`+7.90%`** unmerged parallel-branch latency overhead (`21.063 ms` merged vs. `21.127 ms` base, i.e. `-0.30%` and within run-to-run noise), and `disable_adapter()` / `enable_adapter()` switches task behavior in **`<2 ms`** without reloading base weights.
4. **Section 7 Empirical Insights (Table 7 & Figure 3):** SVD analysis confirms $\Delta W$ amplifies task-specific directions under-emphasized in $W_0$ with over **75% of energy concentrated in the top 2 singular values**, and Grassmann subspace similarity across ranks ($r=8$ vs. $r=32$) reproduces the Figure 3 phenomenon with **`φ(1,32) = 0.9381` (`ΔW_q`) / `0.9744` (`ΔW_v`)** vs. `0.0134` for a random Gaussian control.
5. **Comparative baselines (added):** a full fine-tuning baseline reaches **`70.5%`** exact match vs. LoRA's **`55.5%`** (`-15.0 pp`, 95% CI `[-21.0, -9.5]`), and a rank sweep shows even `r=1` reaches `49.5%` (base `7.5%`). These results are reported in full below, including where they depart from the paper's framing.

---

## 2. Mathematical Foundations & Exact Derivations

### 2.1 Conditional Language Modeling with Low-Rank Parameter Increments (Section 2, Eq. 1–2)

Given a pre-trained autoregressive language model $P_{\Phi_0}(y \mid x)$ and a downstream task dataset $\mathcal{Z} = \{(x_i, y_i)\}_{i=1}^{N}$ (here, $x_i = \{\text{CREATE TABLE schema}, \text{natural language question}\}$ and $y_i = \{\text{SQL query}\}$), full fine-tuning optimizes all $|\Phi_0|$ weights:

$$\max_{\Phi} \sum_{(x, y) \in \mathcal{Z}} \sum_{t=1}^{|y|} \log P_{\Phi}(y_t \mid x, y_{<t}) \tag{1}$$

LoRA freezes $\Phi_0$ and encodes the task-specific weight increment $\Delta \Phi = \Delta \Phi(\Theta)$ using a drastically smaller parameter set $|\Theta| \ll |\Phi_0|$:

$$\max_{\Theta} \sum_{(x, y) \in \mathcal{Z}} \sum_{t=1}^{|y|} \log P_{\Phi_0 + \Delta \Phi(\Theta)}(y_t \mid x, y_{<t}) \tag{2}$$

In our `SFTTrainer` setup (`completion_only_loss=True`), the inner sum runs strictly over the SQL completion tokens $y_t$, masking out system/schema/question prompt tokens $x$ so gradients match Equation (2) verbatim.

### 2.2 Low-Rank Reparametrization & Step-0 Identity (Section 4.1, Eq. 3)

For any adapted pre-trained weight matrix $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA constrains its update to a low-rank product of rank $r \ll \min(d_{\text{out}}, d_{\text{in}})$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x \tag{3}$$

where $A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$, and $\alpha$ is a fixed scaling constant (`r = 8`, `alpha = 16`, scaling factor $\frac{\alpha}{r} = 2.0$).

- **Initialization:** $A$ uses random Kaiming initialization while $B = \mathbf{0}$, guaranteeing $\Delta W_0 = B_0 A_0 = \mathbf{0}$ at step 0.
- **Verified Check (`outputs/metrics/lora_inspect.json`):** $\max |B_0| = 0.0$, $\min \|A_0\|_F = 2.3075$, and $\max |\text{logits}_{\text{LoRA}} - \text{logits}_{\text{Base}}| = 0.0$.

### 2.3 Exact Grouped-Query Attention (GQA) Parameter Accounting (Section 4.2 & 7.1)

Following Table 5 of the paper, we adapt the Query ($W_q$) and Value ($W_v$) projections (`target_modules = ["q_proj", "v_proj"]`) across all $L = 16$ Transformer decoder layers of Llama 3.2 1B (`hidden_size = 2048`, `num_attention_heads = 32`, `num_key_value_heads = 8`, `head_dim = 64`).

Unlike standard Multi-Head Attention where $W_q, W_v \in \mathbb{R}^{d \times d}$, Llama 3.2 1B uses **Grouped-Query Attention (GQA)**, making $W_v$ rectangular ($512 \times 2048$):

- **Per-layer `q_proj` ($2048 \times 2048$):** $r \cdot (d_{\text{in}} + d_{\text{out}}) = 8 \times (2048 + 2048) = 32{,}768$ parameters
- **Per-layer `v_proj` ($512 \times 2048$):** $r \cdot (d_{\text{in}} + d_{\text{out}}) = 8 \times (2048 + 512) = 20{,}480$ parameters
- **Total across $L = 16$ layers (32 adapted linear modules):**

$$|\Theta| = 16 \times (32{,}768 + 20{,}480) = 16 \times 53{,}248 = 851{,}968\ \text{parameters}$$

$$\frac{|\Theta|}{|\Phi_0| + |\Theta|} = \frac{851{,}968}{1{,}236{,}666{,}368} = 0.0689\%$$

Our runtime audit (`audit_lora_parameters`) matches this analytical formula to the exact integer (`851,968 == 851,968`).

### 2.4 Zero-Latency Deployment Merge (Section 4.1)

Because both $W_0$ and $\frac{\alpha}{r} B A$ live in $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, deployment merges them linearly prior to inference (`peft_model.merge_and_unload()`):

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

This collapses the parallel LoRA branch back into a single matrix multiplication, guaranteeing zero structural latency overhead by construction.

### 2.5 SVD Feature Amplification Factor (Section 7.3 & Appendix H.4)

Let $\Delta W = U_{\Delta W} \Sigma_{\Delta W} V_{\Delta W}^\top$ be the thin SVD of the rank-$r$ update $\Delta W = \frac{\alpha}{r} B A$ ($U_{\Delta W} \in \mathbb{R}^{d_{\text{out}} \times r}$, $V_{\Delta W}^\top \in \mathbb{R}^{r \times d_{\text{in}}}$). Projecting the frozen pre-trained matrix $W_0$ onto the $r$-dimensional subspace learned by $\Delta W$ yields $U_{\Delta W}^\top W_0 V_{\Delta W} \in \mathbb{R}^{r \times r}$. The **feature amplification factor** is defined as:

$$\text{Amplification}(\Delta W, W_0) = \frac{\|\Delta W\|_F}{\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F}$$

Comparing $\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F$ against the top-$r$ subspace of $W_0$ ($\|U_{W_0}^\top W_0 V_{W_0}\|_F$) and a random $r$-dimensional subspace ($\|U_{\text{rand}}^\top W_0 V_{\text{rand}}\|_F$) tests whether $\Delta W$ repeats $W_0$'s dominant singular directions or amplifies latent task-specific directions that were not emphasized during pre-training.

### 2.6 Grassmann Normalized Subspace Similarity (Section 7.2, Eq. 4, Footnote 7 & Appendix G)

Given two adapters trained at ranks $r_1 = 8$ and $r_2 = 32$ on the same base model and dataset, let $U_1^i \in \mathbb{R}^{d_{\text{out}} \times i}$ and $U_2^j \in \mathbb{R}^{d_{\text{out}} \times j}$ denote the top-$i$ and top-$j$ orthonormal left-singular column vectors of $B_{r_1}$ and $B_{r_2}$ respectively. Their Grassmann projection subspace similarity is:

$$\phi(B_{r_1}, B_{r_2}, i, j) = \frac{\| U_1^{i\top} U_2^j \|_F^2}{\min(i, j)} \in [0, 1] \tag{4}$$

**Why left-singular vectors of $B$ (Footnote 7 & Appendix G)?** In Hu et al. (2021), Footnote 7 notes that the analysis applies symmetrically to $B$ (left-singular unitary matrices) and $A$ (right-singular unitary matrices). On a short 126-step fine-tuning run, $A$ starts from random Kaiming initialization and still retains most of its random initial subspace, whereas **$B$ is initialized to exact zero ($B_0 = \mathbf{0}$)**. Consequently, every non-zero singular vector of $B$ reflects 100% learned downstream gradient signal, cleanly isolating the intrinsic low-rank overlap between $r=8$ and $r=32$.

---

## 3. Experimental Setup & Apple Silicon Engineering

| Component | Configuration |
| --- | --- |
| **Hardware** | Apple M5 Pro, 24.0 GB Unified Memory, macOS 27.2.1 (`arm64`) |
| **Software Stack** | Python `3.12.13`, `torch 2.15.0` (`mps`), `transformers 5.27.0`, `peft 0.22.0`, `trl 1.19.0`, `datasets 5.2.0` |
| **Precision** | Native `torch.bfloat16` on MPS (verified via forward + backward grad norm probe; avoids `fp16` `GradScaler` limitations on Metal) |
| **Base Checkpoint** | `unsloth/Llama-3.2-1B-Instruct` (ungated mirror with identical weights to `meta-llama/Llama-3.2-1B-Instruct`) |
| **Dataset** | `b-mc2/sql-create-context` (78,577 rows shuffled with `seed=42`; deterministic slice: `1,000` train / `200` held-out eval / `5` diverse fixed showcase prompts) |
| **Optimizer & Schedule** | AdamW (`adamw_torch`), `lr = 2e-4`, linear decay, `6%` warmup (`7` steps), weight decay `0.01`, `2` epochs, effective batch size `16` (`4 × 4` grad accum), `max_length = 512` |
| **Evaluation Protocol** | Deterministic greedy decoding (`do_sample=False`, `max_new_tokens=128`), `torch.mps.synchronize()` wall-clock timing, `sqlparse` normalization, and in-memory `sqlite3` `EXPLAIN QUERY PLAN` schema verification |

---

## 4. Empirical Results (Phases 3–6)

### 4.1 Training Convergence (Phase 5)

Fine-tuning on 1,000 NL-to-SQL pairs for 2 epochs (126 optimizer steps) completed in **254.55 seconds** on Apple M5 Pro MPS, using **`2,369.9 MB`** allocated memory (`6,283.3 MB` peak driver footprint — about a quarter of 24 GB unified memory). Completion-only cross-entropy loss converged smoothly from **`0.274` → `0.0619`**.

![Training Loss Convergence](figures/training_loss.png)

### 4.2 Downstream NL-to-SQL Quality Jump (Phase 6.1)

Evaluating the untouched base model against the `r=8` LoRA adapter on all 200 held-out test queries:

| Evaluation Metric ($n = 200$ Held-Out Queries) | Base Llama 3.2 1B (Before) | LoRA `r=8` (After) | Improvement |
| --- | --- | --- | --- |
| **Raw SQL Format Compliance** (no markdown / chatter) | `67.5%` | **`100.0%`** | **+32.5 pp** |
| **SQLite Schema-Valid** (compiles via `EXPLAIN QUERY PLAN`) | `61.0%` | **`95.0%`** | **+34.0 pp** |
| **Exact Normalized SQL Match** (strict raw output) | `7.5%` | **`55.5%`** (95% CI `[49.0, 62.5]`) | **+48.0 pp (7.4×)** |
| **Extracted SQL Exact Match** (even after stripping markdown fences) | `10.0%` | **`55.5%`** | **+45.5 pp** |
| **Mean End-to-End Generation Latency** | `308.6 ms` (`76.9 tok/s`) | `256.1 ms` (`87.3 tok/s`) | `-52.5 ms` (more concise SQL) |

Notice that even after stripping markdown fences from the base model's output (`extracted_exact_match_pct`), the base model only scores `10.0%` vs. `55.5%` for LoRA—proving LoRA learned both strict formatting *and* exact SQL semantics (numeric typing, operator syntax, quoting conventions, and schema column alignment).

![Before vs After Metrics](figures/before_after_metrics.png)

#### Representative Side-by-Side Fixed Showcase Examples

| Query Category | Question | Untouched Base Output (Before) | LoRA `r=8` Output (After) |
| --- | --- | --- | --- |
| `min_max_avg` (`eval_6`) | *Which Lost is the lowest one that has a Name of esc holzkirchen, and Played smaller than 14?* | ```` ```sql\nSELECT MIN(lost)\nFROM table_name_79\nWHERE name = 'esc holzkirchen' AND played < 14;\n``` ```` *(fails raw format & SQLite)* | `SELECT MIN(lost) FROM table_name_79 WHERE name = "esc holzkirchen" AND played < 14` *(exact match)* |
| `multi_condition` (`eval_15`) | *What is the lowest number of dances with a less than 2 place and an average smaller than 27.5?* | ```` ```sql\nSELECT MIN(number_of_dances)\nFROM table_name_83\nWHERE place < '2' AND average < '27.5';\n``` ```` *(wrong string-quoted numbers + markdown)* | `SELECT MIN(number_of_dances) FROM table_name_83 WHERE place < 2 AND average < 27.5` *(exact match)* |
| `group_by` (`eval_11`) | *What are the ids, names and genders of the architects who built two bridges or one mill?* | Wrapped in markdown fence and hallucinated nonexistent `architect_id` column on `architect` table *(fails SQLite)* | Clean raw SQL using correct table alias `T1.id`, `T1.name`, `T1.gender` and valid `JOIN` *(compiles in SQLite)* |

### 4.3 Checkpoint Size & Multi-Task Storage Scaling (Phase 6.2, Section 4.2 & Footnote 4)

| Storage Metric | Full Fine-Tuning (`bf16`) | LoRA `r=8` (`q_proj`, `v_proj`) | Ratio |
| --- | --- | --- | --- |
| **Single Task Checkpoint** | `2,357.13 MB` (`2.302 GB`) | **`3.258 MB`** (`adapter_model.safetensors`) | **`723.5×` smaller** |
| **100 Specialized Tasks** | `230.19 GB` | **`2.62 GB`** (`1 × 2.302 GB + 100 × 3.258 MB`) | **`87.9×` smaller** |

*(Note: On GPT-3 175B with $d_{\text{model}} = 12{,}288$ and $r = 4$, the same quadratic-vs-linear ratio $\frac{d^2}{2rd} = \frac{d}{2r}$ scales from $723.5\times$ on Llama 3.2 1B up to $\sim 10{,}000\times$ as reported in Section 4.2 of the paper.)*

### 4.4 Zero-Latency Merge & Hot Adapter Swapping (Phase 6.3–6.4, Section 4.1 & Table 1)

Benchmarking a single forward pass in the online inference regime (**Batch Size = 1, Sequence Length = 128**, 10 warmup passes + 50 synchronized MPS trials via `torch.mps.synchronize()`):

| Model Configuration | Mean Latency (ms) | Median (ms) | Std (ms) | P95 (ms) | Delta vs. Base |
| --- | --- | --- | --- | --- | --- |
| **Base Model ($W_0$)** | `21.127` | `21.169` | `0.485` | `21.898` | baseline |
| **Unmerged LoRA ($W_0 x + \frac{\alpha}{r} B A x$)** | `22.796` | `22.489` | `1.277` | `24.129` | **`+7.90%` overhead** |
| **Merged LoRA ($W = W_0 + \frac{\alpha}{r} BA$)** | **`21.063`** | **`21.052`** | **`0.419`** | **`21.792`** | **`-0.30%` (within noise)** |

- **Matrix Merge Exactness (Layer 0 `q_proj`):** $\|W_{\text{merged}} - (W_0 + \frac{\alpha}{r} B A)\|_F = 0.1068$, relative Frobenius error `0.001446` (within `bfloat16` mantissa precision $2^{-8} \approx 0.0039$).
- **Greedy Output Parity (Merged == Unmerged):** `True` (token-for-token identical SQL output).
- **Hot Adapter Swapping (`eval_4`, In-Memory Toggle):** Calling `peft_model.disable_adapter()` took **`1.8385 ms`** and re-enabling took **`0.0001 ms`**. With adapter disabled, Base wrapped SQL in a Markdown fence (rejected by SQLite); with adapter enabled, LoRA immediately returned exact raw SQL matching the reference without reloading the `2.302 GiB` base weights.

![Zero-Latency Merge Proof](figures/latency_comparison.png)

### 4.5 Comparative Baselines, Rank Sweep, Seed Variance & Two-Task Swap

These experiments were added to make the replication defensible. They are reported even where they depart from the paper's framing.

**Full fine-tuning baseline.** All 1,235,814,400 parameters were trained for 2 epochs (126 steps, lr `2e-5`, batch 1 × grad-accum 16, gradient checkpointing). Training took `477.6 s` and peaked at `15,425.8 MB` driver-allocated memory; final loss `0.2272 → 0.0142`.

| Method | Trainable Params | Exact Match | 95% CI | SQLite Valid | Peak Mem (MB) | Adapter/Model (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| Base (no FT) | 0 | `7.5%` | `[4.0, 11.0]` | `61.0%` | — | 2302 |
| **LoRA `r=8`** | **`851,968`** | **`55.5%`** | `[49.0, 62.5]` | `95.0%` | **`6,283.3`** | **`3.258`** |
| **Full Fine-Tuning** | `1,235,814,400` | **`70.5%`** | `[64.0, 76.5]` | `97.0%` | `15,425.8` | `2,357.1` |
| IA3 | `147,456` | `35.0%` | `[28.5, 41.5]` | `93.0%` | `7,275.3` | `0.568` |
| Prompt Tuning | `40,960` | `0.5%` | `[0.0, 1.5]` | `8.5%` | `9,351.9` | `0.156` |

**Paired bootstrap (exact match, `n=200`):** LoRA − Full FT = **`-15.0 pp`** (95% CI `[-21.0, -9.5]`, significant). Full fine-tuning is stronger at this scale; the paper's "LoRA ≈ full FT" claim is **not** reproduced at 1B / 1,000 samples.

**Rank sweep (`α/r` fixed, so rank is isolated from update magnitude):**

| Rank | Trainable Params | Exact Match | 95% CI | SQLite Valid |
| --- | --- | --- | --- | --- |
| r=1 | `106,496` | `49.5%` | `[43.0, 56.5]` | `96.0%` |
| r=4 | `425,984` | `54.0%` | `[47.5, 61.0]` | `93.5%` |
| r=8 | `851,968` | `55.0%` | `[48.0, 62.0]` | `95.0%` |
| r=32 | `3,407,872` | `63.5%` | `[57.0, 70.0]` | `95.0%` |

Even `r=1` moves exact match from `7.5%` to `49.5%`, supporting the paper's low-rank premise; `r=32` is the best on this task.

**Seed variance (`r=8`, seeds 42/43/44):** exact match **`56.5% ± 1.32`**, SQLite `95.67% ± 0.76`, raw format `100% ± 0`. MPS seeds are not bit-exact.

**PEFT baselines.** LoRA (`55.5%`) outperforms IA3 (`35.0%`) and Prompt Tuning (`0.5%`). Prefix Tuning could not be trained with this PEFT/transformers combination (prefix-cache/attention-mask size mismatch); Prompt Tuning was substituted and is labelled as such in `outputs/metrics/peft_baselines_status.json`.

**Two-task adapter swap.** A second LoRA adapter was trained on `tatsu-lab/alpaca` (500 rows). Loading it took `34.4 ms`; in-memory `set_adapter` took `1.07 ms`; the frozen base weight tensor identity was unchanged. On the SQL prompt and on an unrelated instruction prompt, the two adapters produce different outputs, demonstrating task switching without reloading base weights.

---

## 5. Section 7 Linear-Algebraic Proofs

### 5.1 Table 7 Reproduction: SVD Feature Amplification (Section 7.3 & Appendix H.4)

Middle Transformer layer (**Layer 8 of 16**, analogous to Layer 48 of 96 in GPT-3):

| Matrix (Layer 8) | $\|W_0\|_F$ | $\|\Delta W\|_F$ | $\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F$ | $\|U_{W_0}^\top W_0 V_{W_0}\|_F$ | $\|U_{\text{rand}}^\top W_0 V_{\text{rand}}\|_F$ | Amplification Factor | Top-2 Energy (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_proj` | `51.1656` | `0.3576` | `0.2146` | `15.9970` | `0.1961` | **`1.67×`** | **`77.1%`** |
| `v_proj` | `12.9320` | `0.1767` | `0.0937` | `2.7747` | `0.1020` | **`1.89×`** | **`75.2%`** |

Key takeaways matching Section 7.3 of Hu et al. (2021):
1. **Does not repeat top singular directions of $W_0$:** $\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F = 0.2146$ is nearly **74× smaller** than $\|U_{W_0}^\top W_0 V_{W_0}\|_F = 15.9970$.
2. **Amplifies latent task-specific features:** Across all 16 layers, mean amplification is **`1.44×` (`q_proj`)** and **`1.71×` (`v_proj`)**, while `q_proj` exhibits consistently stronger-than-random correlation with $W_0$ (**`1.15×`** mean across all layers).
3. **Strongly rank-deficient energy spectrum:** Even inside rank $r=8$, the top 2 singular values alone capture **77.1%** (`q_proj`) and **75.2%** (`v_proj`) of total $\|\Delta W\|_F^2$ energy.

![SVD Feature Amplification Across All 16 Layers](figures/amplification_factor.png)

### 5.2 Figure 3 Reproduction: Grassmann Subspace Similarity Across Ranks (Section 7.2 & Eq. 4)

Training a second LoRA adapter at $r = 32$ (with identical $\alpha = 16$, dataset, and seed; loss `0.2715` → `0.0614` in 126 steps) and measuring $\phi(B_{r=8}, B_{r=32}, i, j)$ using the left-singular unitary matrices of zero-initialized $B$ (Footnote 7 & Appendix G):

| Metric | $\Delta W_q$ (`q_proj`) | $\Delta W_v$ (`v_proj`) | Random Gaussian Control |
| --- | --- | --- | --- |
| **Layer 8 Top-1 Overlap $\phi(1, 1)$** | **`0.3525`** | **`0.9439`** | `0.0014` |
| **Layer 8 Top-1 in $r=32$ Subspace $\phi(1, 32)$** | **`0.9381`** | **`0.9744`** | `0.0134` |
| **All-16-Layer Mean Top-1 Overlap $\phi(1, 1)$** | **`0.7897`** | **`0.9049`** | `0.0014` |

Across all 16 layers, the dominant task direction learned by a rank-8 adapter overlaps with the dominant direction of a rank-32 adapter by **`79.0%` (`q_proj`) and `90.5%` (`v_proj`)**—more than **560× to 640× higher** than random subspaces—visually explaining why tiny ranks ($r \in \{1, 4, 8\}$) suffice for downstream adaptation.

![Grassmann Subspace Similarity Heatmap](figures/subspace_similarity.png)

---

## 6. Scope, Limitations & Reproducibility

- **Scale Differences vs. Original Paper:** Hu et al. (2021) evaluated WikiSQL on GPT-3 175B across 56,355 training examples, whereas this local validation uses Meta Llama 3.2 1B Instruct on 1,000 examples from `b-mc2/sql-create-context`. Absolute amplification magnitudes ($\sim 1.5\text{–}2.1\times$ at 1B / 126 steps vs. $\sim 20\times$ on GPT-3 175B / full WikiSQL) reflect the smaller model width and shorter adaptation horizon while preserving the exact qualitative laws.
- **Comparative baselines:** The pipeline now trains a **full fine-tuning baseline** (all 1.24B parameters, gradient checkpointing, batch 1) and compares LoRA against **Prompt Tuning** and **IA3** on the same split. Prefix Tuning could not be trained with this PEFT/transformers version (prefix-cache/attention-mask mismatch), so Prompt Tuning was substituted. Houlsby bottleneck adapters are *not* included (the `adapters` library is not part of this environment).
- **Rank sweep:** LoRA is trained and evaluated at $r \in \{1, 4, 8, 32\}$ with $\alpha$ scaled so $\alpha/r$ stays fixed, isolating rank from update magnitude. This measures the paper's "tiny rank suffices" claim directly rather than inferring it from subspace similarity alone.
- **Statistical uncertainty:** The held-out set is expanded to $n=200$; proportions carry bootstrap 95% CIs, and the headline $r=8$ result is repeated across 3 seeds. MPS seeds are not bit-exact, so run-to-run spread is reported instead of a determinism claim.
- **Two-task swap:** A second adapter is trained on an instruction-following dataset and swapped in memory, proving that changing task does not reload the frozen base weights (the original single-adapter disable/enable toggle is retained as a separate metric).
- **Exact Reproduction:** Run `./reproduce.sh` (or `uv run lora-demo run-all`) on any Apple Silicon Mac with $\ge 16\text{ GB}$ unified memory (or CUDA GPU). Use `./reproduce.sh --fast` to skip full FT and multi-seed runs. All raw metrics, splits, and cryptographic digests are archived in [`Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts).
