# Closing the College of Experts Loop: Post-Pruned Repair and Enhancement Training (`ppret`) of a 50%-Pruned MoE Python Specialist on Consumer Hardware

**Author:** J. Thomas  
**Context:** College of Experts Architecture Validation — Proof of Principle (Paper 4)  
**Date:** December 2026  
**DOI:** [10.5281/zenodo.24914643](https://doi.org/10.5281/zenodo.24914643)  
**Repositories:** [College-of-Experts-AI](https://github.com/JThomas-CoE/College-of-Experts-AI) · [CoE-coder-16GB](https://github.com/JThomas-CoE/CoE-coder-16GB)  
**Starting Model:** [JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m](https://huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m)  
**Trained Release:** [JThomas-CoE/coe-qwen3.6-hc-coding_python-ppret-r25-19b-a3b-q4_k_m](https://huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-ppret-r25-19b-a3b-q4_k_m)

---

## Abstract

Prior work in the **College of Experts (CoE)** program established three foundational results: (1) sparse Mixture-of-Experts (MoE) architectures can be decomposed via temporal locality into disk-resident domain specialists on consumer hardware (Thomas, Feb 2026, `doi:10.5281/zenodo.23403227`); (2) domain knowledge is physically separable inside MoE weights, allowing 50% routed-expert pruning of an 80B model into independent Python and Web specialists with no post-surgery training (Thomas, Mar 2026, `doi:10.5281/zenodo.23403231`); and (3) automated activation profiling generalizes across ten MMLU-Pro domains on `Gemma4-26B` with strong semantic localization ($R^2 = 0.796$, Thomas, May 2026, `doi:10.5281/zenodo.23403233`).

However, pruning reasoning-capable MoE models by 50% exposes a critical failure mode: **loop-suppression experts** — which fire on metacognitive closure signals at the end of a `<think>` block — lack a concentrated domain-specific activation signature and are disproportionately excised. As a result, untrained pruned specialists such as `coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m` suffer severe think-on collapse (60% loop rate on HumanEval at 16,013 tokens/problem; ~18–21/75 on LiveCodeBench v6) and must be deployed in think-off mode. Furthermore, Papers 1–3 left untested the final claim of the CoE thesis: that a pruned specialist can be **independently trained and upgraded** to match or exceed its unpruned parent in its target domain.

I demonstrate **Post-Pruned Repair and Enhance Training (`ppret`)**, a two-stage, exact-grid fused quantization-aware training recipe executed entirely on a single consumer AMD Ryzen AI Max (Radeon 8060S / Strix Halo) APU in **~4.7 hours of total training wall-clock time** under a **strict zero-size-growth constraint** (`13,376,130,240` bytes on disk, identical to the pruned base, zero runtime LoRA overhead):

1. **Stage 1 — Think-On Repair (`fusedbase`, ~2 h 50 min):** Two epochs (1 h 25 min/epoch) of rank-16 LoRA across full-attention and shared-expert projections (160 tensors) fused into `Q8_0` weights eliminate think-on loop collapse, lifting HumanEval think-on loop-clean accuracy from **94/164** to **157/164** (cutting tokens ~11× from 16,013 to 1,411/qid) and LiveCodeBench-75 think-on from **~18–21/75** to **54/75**.
2. **Stage 2 — Early-Layer Shared-Expert Enhancement (`kshared3` / `ppret`, 1 h 50 min, 37.4 GiB peak):** One epoch (93 optimizer steps on 372 filtered DS-1000 training rows) of rank-128 LoRA on the shared expert in three empirically selected early layers (`3, 4, 1`), fused directly onto the base quantization grid.

Across four coding benchmarks evaluated in matched think-on mode against the unpruned 35B parent (`Qwen3.6-35B-A3B-UD-Q4_K_M`, 22.7 GB):

- **DS-1000 holdout (3 seeds, strict):** `ppret` reaches **34.7 pass@1 / 54.3 cum@3** vs. **29.3 / 52.7** for the unpruned parent (+5.4 pass@1) at **2.7× fewer mean try-1 tokens** (2,256 vs. 6,116; median 600 vs. 4,393).
- **HumanEval-164 (think-on):** `ppret` reaches **161/164 raw (151/164 loop-clean)** at 1,849 tokens/qid vs. **160/164 raw (78/164 loop-clean)** at 2,577 tokens/qid for the parent.
- **LiveCodeBench v6 (75 tasks, 3 seeds, think-on):** `ppret` averages **52.0/75 (69.3%)** vs. **29.7/75 (39.6%)** for the unpruned parent (+22.3 points), cutting 900s timeouts from 118/225 (52%) to 32/225 (14%).
- **BigCodeBench clean-354 (zero training overlap):** `ppret` reaches **242/354 (68.4%)** at 2,060 gen tokens/qid vs. **273/354 (77.1%)** at 3,727 gen tokens/qid for the parent, identifying BCB-aligned data as the clear remaining lever.

Controlled ablations further reveal why **where** updates are placed matters as much as the data: training routed `ffn_down_exps` (Q6_K) pushes DS-1000 even higher (39.3/55.0 SFT; 37.3/57.3 RFT) but causes severe out-of-distribution regression on BigCodeBench (179/354, −63 tasks) and LiveCodeBench, whereas early-layer shared-expert fusion preserves broad Python capability. Together, these results close the CoE loop: a 13.38 GB pruned specialist can be cheaply repaired, upgraded independently of its parent, and fused back into a drop-in GGUF that beats a 22.7 GB unpruned parent on three of four Python benchmarks at a fraction of the inference token cost.

---

## 1. Introduction: The Missing Link in the College of Experts Thesis

The College of Experts (CoE) program set out to replace monolithic, datacenter-bound Mixture-of-Experts models with a modular library of disk-resident domain specialists runnable on consumer hardware:

- **Paper 1 (Feb 2026, `doi:10.5281/zenodo.23403227`):** Formulated the architectural framework — combining MoE activation sparsity with session-level temporal locality — and explicitly proposed *piecewise upgradability*, in which individual domain specialists are trained and improved independently without retraining the parent or touching other domains.
- **Paper 2 (Mar 2026, `doi:10.5281/zenodo.23403231`):** Proved physical separability by slicing `Qwen3-Coder-Next-80B-A3B` (`512 → 256` experts/layer) into a Python specialist (93% vs. 94% base on HumanEval) and a Web specialist (29% on HumanEval, full fidelity on HTML/CSS/JS UI generation) with zero post-surgery training.
- **Paper 3 (May 2026, `doi:10.5281/zenodo.23403233`):** Scaled the surgery pipeline to ten automated MMLU-Pro specialists from `Gemma4-26B` (`128 → 64` experts/layer), showing all ten released models stayed within 1σ of the parent and establishing semantic localization ($R^2 = 0.796$ on 20-pair near/far transfer), again with zero post-surgery training.

Applying this surgery to reasoning-capable MoE models (`Qwen3.6-35B-A3B`, 40 layers × 256 routed experts → 128 experts, `r25` Python mask; [coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m](https://huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m)) surfaced two open problems:

1. **Think-on collapse after pruning:** Because loop-suppression experts fire on generic metacognitive closure signals rather than domain-specific vocabulary, domain-directed 50% pruning disproportionately removes them. In think-on mode, the untrained `r25` specialist enters runaway reasoning loops on 60% of HumanEval tasks (16,013 mean tokens/qid) and collapses to ~18–21/75 on LiveCodeBench-75, forcing think-off deployment in [CoE-coder-16GB](https://github.com/JThomas-CoE/CoE-coder-16GB).
2. **Untested post-pruning enhancement:** Even in think-off mode, an untrained pruned specialist trails its unpruned parent (e.g., 52/75 vs. 61/75 on LCB-75). Closing the CoE loop requires demonstrating that cheap post-pruning training on consumer hardware can both **repair** the pruning defect and **enhance** the specialist past its unpruned parent — while preserving the exact single-file GGUF footprint.

---

## 2. Hard Constraints & Exact-Grid Fusion Methodology

All experiments were run on a single consumer AMD Ryzen AI Max APU (Radeon 8060S / Strix Halo, unified memory, training ceiling <95 GiB) under two non-negotiable engineering constraints:

1. **Exact zero-size-growth fusion:** Every trained delta must fuse back onto the base GGUF's existing quantization grid (`Q8_0` for attention, `Q4_K`/`Q6_K` for shared and routed FFN tensors), producing an independent drop-in GGUF of **exactly `13,376,130,240` bytes** with zero runtime LoRA overhead.
2. **Single-definition quantization-aware training (QAT):** Fusion, amplitude diagnostics, and the training forward pass share one exact grid-rounding implementation so that the fused GGUF's weight delta matches the training forward pass index-for-index (verified by round-trip pack/unpack and dequantization assertions).

### 2.1 Stage 1 — Think-On Repair (`fusedbase`)
Starting from the untrained pruned `r25` K128 checkpoint, a rank-16 (`alpha = 32`) LoRA targeting full-attention (`q/k/v/o_proj`, 10 full-attention layers) and shared-expert (`gate/up/down_proj`, 40 layers) projections — 160 tensors total — was trained for 2 epochs (**1 h 25 min/epoch**, ~2 h 50 min total) on algorithmic Python reasoning traces and fused cleanly into `Q8_0` weights (`k128_run3e2_q8.gguf`, `13,376,130,240` bytes). This stage repairs think-on control flow and closure without altering the pruned routed-expert pool.

### 2.2 Stage 2 — Early-Layer Shared-Expert Enhancement (`kshared3` / `ppret`)
On top of `fusedbase`, I trained a rank-128 LoRA on the shared expert (`gate_proj`, `up_proj`, `down_proj`) in three early layers selected by measured bulk-amplitude authority (**layers `3, 4, 1`**, rather than late layers `38, 34, 20` which only dominate in the extreme delta tail):
- **Corpus:** `ds1000/train_round2.jsonl` — 384 filtered DS-1000 training examples (372 training + 12 held-out validation rows; strictly disjoint from the 100-task stratified DS-1000 holdout and containing **zero** BigCodeBench tasks).
- **Schedule & compute:** 1 epoch (93 optimizer steps, gradient accumulation 4), cosine LR `2e-4` → `2e-5`, calibrated to target 2.5 quantization LSBs (`SHARED_B_RMS = 1.79e-3`), wall-clock time **1 h 50 min**, peak memory **37.4 GiB**. Fused directly onto the base quantization grid to produce `kshared3.gguf` (`13,376,130,240` bytes, SHA-256 `c164ec599db67bde2f4132328e92e8eeaa58b154af5395ade13c4c850cd58579`). Total combined training time across both stages is **~4.7 hours** on one consumer APU.

---

## 3. Experimental Protocol & Evaluation Suite

To prevent benchmark overfitting — a known risk when iterating against a single 100-task holdout — final evaluation spans four distinct Python benchmarks under one matched `llama-server` **think-on** harness (`temperature=0.6`, 4 parallel slots, server `/props` verified before every run):

1. **DS-1000 holdout (100 tasks, 3 seeds: 42/43/44):** Stratified across all seven data-science libraries; strict grading, cap 3 tries, 12,288 max tokens. Reports `pass@1` mean, `cum@3` mean, and mean/median try-1 tokens.
2. **HumanEval-164 (think-on, lean profile):** Failed-only retries across seeds 42/142/242 (parent evaluated at seed 42). Reports both **raw pass** and **loop-clean pass** (excluding loop-aborted attempts), plus total prompt+completion tokens normalized per qid.
3. **LiveCodeBench v6 (75 tasks, 3 seeds: 42/43/44):** Canonical upstream grader, 24,576 max tokens, 900s per-task timeout, 25 easy / 25 medium / 25 hard.
4. **BigCodeBench clean-354 (seed 42, zero training overlap):** Union of the 100 held-out BCB tasks (`heldout-100`) and 254 tasks excluded from prior BCB training pools because the base solved them consistently (`allpass-254`), verified **0 overlap** against every training corpus in the project. Because `allpass-254` is biased easy, both the full 354-task total and the harder `heldout-100` sub-split are reported.

To summarize joint accuracy and inference cost, I also report a **token-efficiency adjusted score** giving **1 percentage point per 20% token reduction** relative to the unpruned parent (anchored at `Parent = 100.00`):

$$\text{Net} = 100 \cdot \frac{\text{Score}_{\text{model}}}{\text{Score}_{\text{parent}}} + 5 \cdot \frac{T_{\text{parent}} - T_{\text{model}}}{T_{\text{parent}}}$$

---

## 4. Main Results: Repair and Enhancement Across Four Benchmarks

| Model | Size (GB) | DS-1000 pass@1 / cum@3 (try-1 tok) | HumanEval raw / clean (tok/qid) | LCB-75 think-on (non-TO tok, TOs) | BCB clean-354 (gen tok) |
|---|---:|---|---|---|---|
| **Untrained pruned (`r25_base`)** | 13.38 | *not run* | 157 / **94** (16,013) | ~18–21/75 | *not run* |
| **Stage 1: Attention repair (`fusedbase`)** | 13.38 | 21 / 35 *(s42)* (1,796) | 160 / **157** (1,411) | **54/75** *(s42)* | *— (22/100 heldout)* |
| **Stage 2: `ppret` (`kshared3`, release)** | **13.38** | **34.7 / 54.3** (2,256) | **161 / 151** (1,849) | **52.0/75** (5,107, 32 TO) | **242/354** (2,060) |
| `ks3r16l6m10` (`kshared3` + small routed dose) | 13.38 | 34.7 / 52.3 (2,272) | **161 / 158** (1,743) | 50.7/75 (4,401, 37 TO) | **242/354** (1,780) |
| `RFT-down` (routed Q6_K down-proj RFT) | 13.38 | **37.3 / 57.3** (1,892) | 158 / 155 (1,693) | 47.7/75 (6,373, 22 TO) | 179/354 (1,299) |
| **Unpruned 35B Parent (`UD-Q4_K_M`)** | **22.66** | 29.3 / 52.7 (6,116) | 160 / 78 *(s42)* (2,577) | 29.7/75 (16,261, 118 TO) | **273/354** (3,727) |

### Token-Efficiency Adjusted Summary (`Parent = 100.00`)

| Model | DS-1000 pass@1 net | DS-1000 cum@3 net | HumanEval raw net | LCB-75 net | BCB clean-354 net |
|---|---:|---:|---:|---:|---:|
| **`ppret` (`kshared3`)** | **121.34** | **106.32** | **102.04** | **178.71** | **90.88** |
| `ks3r16l6m10` | 121.32 | 102.51 | **102.24** | 174.43 | **91.26** |
| `RFT-down` | **130.73** | **112.31** | 100.46 | 163.71 | 68.83 |
| **Unpruned 35B Parent** | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

### Key Findings

1. **Think-on collapse is fully repaired at zero footprint cost:** Stage 1 (`fusedbase`) takes HumanEval think-on loop-clean passes from 94 to 157/164 while cutting tokens 11×, and lifts LCB-75 think-on from ~20 to 54/75. Stage 2 (`kshared3`) preserves this stability: on HumanEval, raw pass@1 is saturated for both models (`160/164` parent seed 42 vs. `161/164` `ppret` 3-seed), while loop-clean think-on stability separates them sharply (`78/164` parent and `94/164` `r25_base` vs. `151/164` `ppret` and `157/164` `fusedbase`).
2. **Think-on LCB-75 timeout pathology vs. think-off context:** On LCB-75 under the identical 4-slot, 900 s per-task think-on harness, `ppret` averages **52.0/75** vs. **29.7/75** for the unpruned parent (+22.3 points). The parent's low think-on score is driven by verbosity/runaway timeouts (118/225 attempts hit 900 s, and even non-timeout completions averaged **16,261 tokens** — 3.2× `ppret`'s 5,107 tokens). For full context, under **think-off** mode in [CoE-coder-16GB](https://github.com/JThomas-CoE/CoE-coder-16GB) (Ollama, best-of-3), the unpruned parent scores **61/75** vs. **52/75** for untrained `r25`. Thus `ppret` brings a 13.38 GB think-on specialist well past the parent's practical think-on operating point while eliminating its runaway-latency failure mode.
3. **DS-1000 gains & statistical honesty:** On DS-1000 holdout, `ppret` lifts pass@1 by +13.7 points over `fusedbase` (21 → 34.7) and +5.4 points over the unpruned parent (29.3 → 34.7) while using **2.7× fewer mean try-1 tokens** (median 600 vs. 4,393). On a 100-task holdout, +5.4 pass@1 vs. the parent is within qid-level sign-test noise (`p = 0.70`, +16 net passes over 3 seeds) and subject to selection across ~30 experimental arms — which is specifically why evaluation was expanded to HumanEval, LCB-75, and zero-overlap BCB clean-354 rather than relying on DS-1000 alone.
4. **Zero-overlap BigCodeBench reveals the remaining gap:** On BCB clean-354 (zero tasks in any training corpus), `ppret` reaches **242/354 (68.4%)** (`20/100` on `heldout-100`, `222/254` on `allpass-254`; `ks3r16l6m10` reaches `242/354` with `25/100` on `heldout-100`) at 1.8× fewer generated tokens than the unpruned parent (**273/354, 77.1%**, `44/100` on `heldout-100`, `229/254` on `allpass-254`). Closing this remaining gap with BCB-aligned training data is a well-scoped data step rather than an architectural barrier.

---

## 5. Mechanistic Lessons & Ablations (What Worked and What Regressed)

Over ~30 fused training arms evaluated on the same holdout and regression suites, four clear engineering principles emerged for post-pruning MoE adaptation:

1. **Layers are not equal:** `kshared3` (layers `3, 4, 1`, shared expert only) delivered the best overall balance across DS-1000, HumanEval, LCB, and BCB. Adding a small routed dose on top (`ks3r16l6m10`) kept BCB tied at 242/354 (and lifted `heldout-100` from 20 to 25) while slightly trading DS-1000 cum@3 (52.3 vs. 54.3) and LCB (50.7 vs. 52.0). The same layer sensitivity holds for routed layers: the highest-leverage layers can be identified approximately via empirical perturbation probing — injecting controlled perturbations into one layer at a time and measuring the resulting output delta.
2. **Routed `ffn_down_exps` (Q6_K) over-specializes and hurts general Python:** Training five routed down-projection layers pushed DS-1000 to the highest single-benchmark scores (`SFT-down` 39.3/55.0; `RFT-down` 37.3/57.3), and weight-space analysis showed SFT-down and RFT-down learned nearly orthogonal deltas (cosine ~0.01–0.025) that solved almost the same DS-1000 questions (62 shared of 67/68). However, broad evaluation exposed severe forgetting: `SFT-down` dropped to 136/164 clean HumanEval and 43.3/75 LCB-75, and `RFT-down` dropped **−63 tasks** on BCB clean-354 (179 vs. 242 for `kshared3`), losing 58 tasks even on the easy `allpass-254` subset. Whether this is an ordering effect or can be overcome with better/broader training data remains an open question. Multi-benchmark evaluation covering the target domain at sufficient breadth is essential before claiming specialist improvement.
3. **Router training helped before shared fusion, hurt after:** One standalone router epoch on `fusedbase` (`router_e1`) improved all four benchmarks simultaneously (DS-1000 21/35 → 31/45, LCB 54 → 56, HE clean 157 → 161, BCB-100 22 → 23). By contrast, running a router epoch *after* shared-expert training (`r12rtshlr7 → r12rtshlr7rt`) regressed DS-1000 pass@1 by −4.3 points mean (−13 on seed 42).
4. **Weight-merging orthogonal Q6_K deltas does not combine their peaks:** Merging `SFT-down` and `RFT-down` post-shape at $\lambda = 0.71$ (amplitude-matched, no retraining) produced 34.7/55.0 on DS-1000 — beating the parent, but below both unmerged arms.

---

## 6. Conclusion & Transition to Qwen4

This work completes the empirical proof of principle arc of the College of Experts program:

1. **Hypothesis (Feb 2026):** Disk-resident MoE specialists with independent upgradability.
2. **Separability (Mar 2026):** 50% slicing cleanly separates Python and Web lobes in an 80B MoE.
3. **Automation & Localization (May 2026):** Automated profiling generalizes across 10 domains ($R^2 = 0.796$).
4. **Custom harness routing & loop recovery (Oct 2026):** The `CoE-coder-16GB` harness routes to domain specialists and overcomes much of the looping pathology, achieving approximate parity with the unpruned parent model.
5. **Repair & Enhancement (Dec 2026, this work):** Lightweight, exact-grid fused post-pruning training (`ppret`, ~4.7 hours total on one consumer APU) repairs think-on loop collapse directly in the weights and elevates a 13.38 GB specialist above its 22.66 GB unpruned parent on DS-1000, HumanEval, and think-on LiveCodeBench at 1.4×–3.2× lower token cost.

Rather than investing further compute into closing the remaining BigCodeBench gap on Qwen3.6, I release `coe-qwen3.6-hc-coding_python-ppret-r25-19b-a3b-q4_k_m` as the Qwen3.6 proof of principle and carry the `ppret` methodology forward to the newly released `Qwen4-35B-A3B` architecture (hybrid Gated DeltaNet + Qwen Sparse Attention + 20B Engram + MTP).

---

## References

1. J. Thomas, *College of Experts: Decomposing Mixture-of-Experts Architectures into Disk-Resident Specialist Networks for Consumer Hardware* (technical report v0.9, February 2026). [doi:10.5281/zenodo.23403227](https://doi.org/10.5281/zenodo.23403227)
2. J. Thomas, *Separability of Intelligence in Mixture-of-Experts: Slicing Qwen3-Coder into Independent Domain Specialists* (whitepaper, March 2026). [doi:10.5281/zenodo.23403231](https://doi.org/10.5281/zenodo.23403231)
3. J. Thomas, *Gemma4 College of Experts MMLU-Pro Domain Specialists: Automated Profiling Pipeline and Near/Far Transfer Analysis* (model card documentation, May 2026). [doi:10.5281/zenodo.23403233](https://doi.org/10.5281/zenodo.23403233)
4. J. Thomas, *College-of-Experts-AI* (surgery & profiling scripts): [github.com/JThomas-CoE/College-of-Experts-AI](https://github.com/JThomas-CoE/College-of-Experts-AI)
5. J. Thomas, *CoE-coder-16GB* (local 16 GB specialist runtime & benchmark harness): [github.com/JThomas-CoE/CoE-coder-16GB](https://github.com/JThomas-CoE/CoE-coder-16GB)
6. J. Thomas, *coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m* (starting untrained pruned model): [huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m](https://huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m)
