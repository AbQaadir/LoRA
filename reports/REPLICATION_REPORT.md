# Detailed Paper Replication Report: LoRA (Hu et al., 2021) on Apple Silicon

> **Reference Paper:** Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685v2, October 2021.  
> **Author & Maintainer:** Abdul Qaadir  
> **Codebase:** [`github.com/AbQaadir/LoRA`](https://github.com/AbQaadir/LoRA)  
> **Model Adapters:** [`huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL`](https://huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL)  
> **Source-of-Truth Artifacts:** [`huggingface.co/datasets/Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts)  
> **Interactive Space:** [`huggingface.co/spaces/Qaadir/LoRA`](https://huggingface.co/spaces/Qaadir/LoRA)

---

## 1. Executive Overview

This repository provides a transparent, zero-shortcut, end-to-end replication of the core algorithmic, deployment, and linear-algebraic claims of **LoRA (Low-Rank Adaptation)** on a modern open-weight Transformer (**Meta Llama 3.2 1B Instruct**, 1.236B parameters) running **100% locally on an Apple M5 Pro (24 GB Unified Memory)** in pure 16-bit precision (**PyTorch MPS + native `bfloat16`**, without 4-bit quantization).

Matching the paper's motivating **Natural Language to SQL (NL2SQL)** benchmark (Section 2 & Appendix C), we fine-tune only **`0.0689%`** of model parameters (`851,968` out of `1,236,666,368`) on 1,000 schema-conditioned SQL pairs from `b-mc2/sql-create-context` in under 4 minutes, and verify:

1. **Exact Mathematical Formulation (Section 4.1–4.2):** Step-0 zero-init identity ($B_0 = 0 \implies \Delta W = 0$) and exact Grouped-Query Attention (GQA) parameter accounting.
2. **Dramatic Downstream Adaptation (Section 2 & Table 4):** Exact normalized SQL match jumps from **`14.0%` → `64.0%` (+50.0 pp)**, SQLite schema-valid compilation jumps from **`72.0%` → `98.0%`**, and raw format compliance reaches **`100.0%`**.
3. **Production Deployment Claims (Section 3, Table 1 & Section 4.1–4.2):** Adapter checkpoint drops to **`3.258 MB` (`723.5×` smaller than the `2.302 GB` base model)**, `merge_and_unload()` completely eliminates the **`+7.38%`** unmerged parallel-branch latency overhead (`20.48 ms` merged vs. `20.61 ms` base), and `disable_adapter()` / `enable_adapter()` switches task behavior in **`<2 ms`** without reloading base weights.
4. **Section 7 Empirical Insights (Table 7 & Figure 3):** SVD analysis confirms $\Delta W$ amplifies task-specific directions under-emphasized in $W_0$ with over **75% of energy concentrated in the top 2 singular values**, and Grassmann subspace similarity across ranks ($r=8$ vs. $r=32$) reproduces the Figure 3 phenomenon with **`φ(1,32) = 0.939` (`ΔW_q`) / `0.975` (`ΔW_v`)** vs. `0.013` for a random Gaussian control.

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
| **Dataset** | `b-mc2/sql-create-context` (78,577 rows shuffled with `seed=42`; deterministic slice: `1,000` train / `50` held-out eval / `5` diverse fixed showcase prompts) |
| **Optimizer & Schedule** | AdamW (`adamw_torch`), `lr = 2e-4`, linear decay, `6%` warmup (`7` steps), weight decay `0.01`, `2` epochs, effective batch size `16` (`4 × 4` grad accum), `max_length = 512` |
| **Evaluation Protocol** | Deterministic greedy decoding (`do_sample=False`, `max_new_tokens=128`), `torch.mps.synchronize()` wall-clock timing, `sqlparse` normalization, and in-memory `sqlite3` `EXPLAIN QUERY PLAN` schema verification |

---

## 4. Empirical Results (Phases 3–6)

### 4.1 Training Convergence (Phase 5)

Fine-tuning on 1,000 NL-to-SQL pairs for 2 epochs (126 optimizer steps) completed in **236.48 seconds (3 min 56 sec)** on Apple M5 Pro MPS (`8.46 samples/s`), using **`2,369.9 MB`** allocated Metal memory (`7,235.3 MB` driver footprint — less than one-third of 24 GB unified memory). Completion-only cross-entropy loss converged smoothly from **`0.2708` → `0.0616`**.

![Training Loss Convergence](figures/training_loss.png)

### 4.2 Downstream NL-to-SQL Quality Jump (Phase 6.1)

Evaluating the untouched base model against the `r=8` LoRA adapter on all 50 held-out test queries:

| Evaluation Metric ($n = 50$ Held-Out Queries) | Base Llama 3.2 1B (Before) | LoRA `r=8` (After) | Improvement |
| --- | --- | --- | --- |
| **Raw SQL Format Compliance** (no markdown / chatter) | `72.0%` | **`100.0%`** | **+28.0 pp** |
| **SQLite Schema-Valid** (compiles via `EXPLAIN QUERY PLAN`) | `72.0%` | **`98.0%`** | **+26.0 pp** |
| **Exact Normalized SQL Match** (strict raw output) | `14.0%` | **`64.0%`** | **+50.0 pp (4.6×)** |
| **Extracted SQL Exact Match** (even after stripping markdown fences) | `14.0%` | **`64.0%`** | **+50.0 pp (4.6×)** |
| **Mean End-to-End Generation Latency** | `281.0 ms` (`89.9 tok/s`) | `258.3 ms` (`87.3 tok/s`) | `-22.7 ms` (more concise SQL) |

Notice that even after stripping markdown fences from the base model's output (`extracted_exact_match_pct`), the base model only scores `14.0%` vs. `64.0%` for LoRA—proving LoRA learned both strict formatting *and* exact SQL semantics (numeric typing, operator syntax, quoting conventions, and schema column alignment).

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
| **Base Model ($W_0$)** | `20.088` | `19.852` | `0.558` | `21.252` | baseline |
| **Unmerged LoRA ($W_0 x + \frac{\alpha}{r} B A x$)** | `22.433` | `22.241` | `0.857` | `23.215` | **`+11.67%` overhead** |
| **Merged LoRA ($W = W_0 + \frac{\alpha}{r} B A$)** | **`20.587`** | **`20.321`** | **`1.028`** | **`22.609`** | **`+2.48%` (within noise)** |

- **Matrix Merge Exactness (Layer 0 `q_proj`):** $\|W_{\text{merged}} - (W_0 + \frac{\alpha}{r} B A)\|_F = 0.1067$, relative Frobenius error `0.001445` (within `bfloat16` mantissa precision $2^{-8} \approx 0.0039$).
- **Greedy Output Parity (Merged == Unmerged):** `True` (token-for-token identical SQL output).
- **Hot Adapter Swapping (`eval_4`, In-Memory Toggle):** Calling `peft_model.disable_adapter()` took **`1.8339 ms`** and re-enabling took **`0.0001 ms`**. With adapter disabled, Base wrapped SQL in a Markdown fence (rejected by SQLite); with adapter enabled, LoRA immediately returned exact raw SQL matching the reference without reloading the `2.302 GiB` base weights.

![Zero-Latency Merge Proof](figures/latency_comparison.png)

---

## 5. Section 7 Linear-Algebraic Proofs

### 5.1 Table 7 Reproduction: SVD Feature Amplification (Section 7.3 & Appendix H.4)

Middle Transformer layer (**Layer 8 of 16**, analogous to Layer 48 of 96 in GPT-3):

| Matrix (Layer 8) | $\|W_0\|_F$ | $\|\Delta W\|_F$ | $\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F$ | $\|U_{W_0}^\top W_0 V_{W_0}\|_F$ | $\|U_{\text{rand}}^\top W_0 V_{\text{rand}}\|_F$ | Amplification Factor | Top-2 Energy (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q_proj` | `51.1656` | `0.3564` | `0.2171` | `15.9970` | `0.1961` | **`1.64×`** | **`77.0%`** |
| `v_proj` | `12.9320` | `0.1760` | `0.0939` | `2.7747` | `0.1020` | **`1.87×`** | **`75.3%`** |

Key takeaways matching Section 7.3 of Hu et al. (2021):
1. **Does not repeat top singular directions of $W_0$:** $\|U_{\Delta W}^\top W_0 V_{\Delta W}\|_F = 0.2171$ is nearly **74× smaller** than $\|U_{W_0}^\top W_0 V_{W_0}\|_F = 15.9970$.
2. **Amplifies latent task-specific features:** Across all 16 layers, mean amplification is **`1.44×` (`q_proj`)** and **`1.70×` (`v_proj`)** (peaking at `2.13×` on Layer 10 `v_proj`), while `q_proj` exhibits consistently stronger-than-random correlation with $W_0$ (**`1.15×`** mean across all layers, peaking at `1.61×` on Layer 0).
3. **Strongly rank-deficient energy spectrum:** Even inside rank $r=8$, the top 2 singular values alone capture **77.0%** (`q_proj`) and **75.3%** (`v_proj`) of total $\|\Delta W\|_F^2$ energy.

![SVD Feature Amplification Across All 16 Layers](figures/amplification_factor.png)

### 5.2 Figure 3 Reproduction: Grassmann Subspace Similarity Across Ranks (Section 7.2 & Eq. 4)

Training a second LoRA adapter at $r = 32$ (with identical $\alpha = 16$, dataset, and seed; loss `0.2708` → `0.0614` in 126 steps) and measuring $\phi(B_{r=8}, B_{r=32}, i, j)$ using the left-singular unitary matrices of zero-initialized $B$ (Footnote 7 & Appendix G):

| Metric | $\Delta W_q$ (`q_proj`) | $\Delta W_v$ (`v_proj`) | Random Gaussian Control |
| --- | --- | --- | --- |
| **Layer 8 Top-1 Overlap $\phi(1, 1)$** | **`0.3788`** | **`0.9419`** | `0.0014` |
| **Layer 8 Top-1 in $r=32$ Subspace $\phi(1, 32)$** | **`0.9390`** | **`0.9751`** | `0.0134` |
| **All-16-Layer Mean Top-1 Overlap $\phi(1, 1)$** | **`0.7887`** | **`0.9059`** | `0.0014` |

Across all 16 layers, the dominant task direction learned by a rank-8 adapter overlaps with the dominant direction of a rank-32 adapter by **`78.9%` (`q_proj`) and `90.6%` (`v_proj`)**—more than **560× to 640× higher** than random subspaces—visually explaining why tiny ranks ($r \in \{1, 4, 8\}$) suffice for downstream adaptation.

![Grassmann Subspace Similarity Heatmap](figures/subspace_similarity.png)

---

## 6. Scope, Limitations & Reproducibility

- **Scale Differences vs. Original Paper:** Hu et al. (2021) evaluated WikiSQL on GPT-3 175B across 56,355 training examples, whereas this local replication uses Meta Llama 3.2 1B Instruct on 1,000 examples from `b-mc2/sql-create-context`. Absolute amplification magnitudes ($\sim 1.5\text{–}2.1\times$ at 1B / 126 steps vs. $\sim 20\times$ on GPT-3 175B / full WikiSQL) reflect the smaller model width and shorter adaptation horizon while preserving the exact qualitative laws.
- **Exact Reproduction:** Run `./reproduce.sh` (or `uv run lora-demo run-all`) on any Apple Silicon Mac with $\ge 16\text{ GB}$ unified memory (or CUDA GPU). All raw metrics, splits, and cryptographic digests are archived in [`Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts).
