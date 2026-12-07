---
license: apache-2.0
base_model: Qwen/Qwen3.6-35B-A3B
tags:
  - moe
  - pruned
  - gguf
  - python
  - coding
  - qwen3.6
  - college-of-experts
  - ppret
language:
  - en
---

# coe-qwen3.6-hc-coding_python-ppret-r25-19b-a3b-q4_k_m

**Post-Pruned Repair & Enhance Trained (`ppret`)** Python specialist derived from [JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m](https://huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m) — itself a 50% routed-expert pruned slice (`256 → 128` experts/layer, `r25` Python activation mask) of [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) — and trained in two lightweight, exact-grid fused stages with **zero file-size growth** (`13,376,130,240` bytes / 13.38 GB on disk, identical to the pruned base, zero runtime LoRA overhead).

This release serves as a proof of principle for the **College of Experts (CoE)** thesis: an activation-guided pruned MoE specialist can operate at a significantly smaller memory footprint (~40%+ smaller than its 35B parent, fitting comfortably in a 16 GB VRAM budget) and be repaired and enhanced cheaply after pruning to **match or exceed the unpruned parent in think-on mode** on in-domain tasks, at a fraction of the token cost.

---

## ⚠️ Beta Release — Safety Disclaimer

This model is a **research artifact**, not a production-ready system. Expert surgery retains domain-relevant experts based on activation profiling and has no mechanism to identify or preserve experts responsible for alignment, ethical reasoning, or safety guardrails; post-pruning Python training likewise targets coding correctness only. Appropriate use is the sole responsibility of the end user.

---

## What Changed vs. the Untrained `r25` Starting Model (Think-On Restored)

The untrained starting specialist ([coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m](https://huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m)) **required think-off mode**: pruning 50% of routed experts disproportionately removes loop-suppression experts that fire on metacognitive closure signals at the end of a `<think>` block, causing severe thinking loops in think-on mode (60% loop rate on HumanEval think-on at ~16,013 tokens/problem; ~18–21/75 on LiveCodeBench think-on).

`ppret` directly resolves this limitation:
- **Think-on mode works natively** without closed-think prefill hacks.
- HumanEval think-on loop-clean passes rise from **94/164** (`r25_base`) to **151/164** (raw **161/164**), while mean token usage drops ~8.7× (16,013 → 1,849 tokens/qid).
- LiveCodeBench-75 think-on rises from **~18–21/75** (`r25_base`) to **52.0/75**, outperforming the unpruned 35B parent (**29.7/75** under the same 900s think-on harness).

---

## Context in the College of Experts (CoE) Research Program

This release closes the loop on three prior CoE publications and two open-source repositories:

1. **Architectural framework & hypothesis:** J. Thomas, *College of Experts: Decomposing Mixture-of-Experts Architectures into Disk-Resident Specialist Networks for Consumer Hardware* (technical report v0.9, February 2026). [doi:10.5281/zenodo.23403227](https://doi.org/10.5281/zenodo.23403227) — introduces task-level temporal locality, disk-resident specialist networks, and piecewise independent upgradability of domain specialists.
2. **Physical separability proof of principle:** J. Thomas, *Separability of Intelligence in Mixture-of-Experts: Slicing Qwen3-Coder into Independent Domain Specialists* (whitepaper, March 2026). [doi:10.5281/zenodo.23403231](https://doi.org/10.5281/zenodo.23403231) — demonstrates 50% expert slicing (`512 → 256`) on `Qwen3-Coder-Next-80B-A3B` into independent Python (93% vs. 94% base) and Web (29% on HumanEval) specialists with no post-surgery training.
3. **Automated multi-domain confirmation:** J. Thomas, *Gemma4 College of Experts MMLU-Pro Domain Specialists: Automated Profiling Pipeline and Near/Far Transfer Analysis* (model card documentation, May 2026). [doi:10.5281/zenodo.23403233](https://doi.org/10.5281/zenodo.23403233) — validates automated MMLU-Pro profiling across 10 `Gemma4-26B` specialists (`128 → 64`, all within 1σ of parent) and quantifies semantic localization via 20-pair near/far transfer ($R^2 = 0.796$).
4. **Post-pruning repair & enhancement (Paper 4, this release):** J. Thomas, *Closing the College of Experts Loop: Post-Pruned Repair and Enhancement Training (`ppret`) of a 50%-Pruned MoE Python Specialist on Consumer Hardware* (whitepaper, December 2026). [doi:10.5281/zenodo.24914643](https://doi.org/10.5281/zenodo.24914643) · [GitHub copy](https://github.com/JThomas-CoE/College-of-Experts-AI/blob/main/WHITEPAPER_PPRET_December_2026.md)
5. **Repositories & starting checkpoint:**
   - General CoE surgery & profiling repository: [github.com/JThomas-CoE/College-of-Experts-AI](https://github.com/JThomas-CoE/College-of-Experts-AI)
   - 16 GB local specialist runtime & harness: [github.com/JThomas-CoE/CoE-coder-16GB](https://github.com/JThomas-CoE/CoE-coder-16GB)
   - Starting untrained pruned checkpoint: [huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m](https://huggingface.co/JThomas-CoE/coe-qwen3.6-hc-coding_python-r25-19b-a3b-q4_k_m)

Where Papers 1–3 established that MoE domain specialists can be **surgically extracted** without post-surgery training, this `ppret` release demonstrates the final half of the CoE thesis: that an extracted specialist can be **independently repaired and enhanced** on consumer hardware to surpass its unpruned parent in its target domain.

---

## Method (Pruning + Two-Stage `ppret` Fusion)

1. **Domain-guided expert pruning (`r25`, K128):**
   - Retains 128 of 256 routed experts per layer across all 40 layers (shared expert and MTP head preserved), reducing disk footprint from ~22.7 GB (`UD-Q4_K_M` parent) to 13.38 GB.
   - Untrained pruned models suffer severe think-on loop/dithering collapse (60% loop rate on HumanEval think-on, ~20/75 on LiveCodeBench think-on).
2. **Stage 1 — Think-on repair (`fusedbase`, 2 epochs, ~2 h 50 min):**
   - Rank-16 (`alpha = 32`) LoRA across full-attention (`q/k/v/o_proj`) and shared-expert (`gate/up/down_proj`) projections (160 tensors), trained for 2 epochs (~1 h 25 min/epoch) on algorithmic Python traces and fused cleanly into `Q8_0` weights.
   - Eliminates think-on loop collapse (HumanEval think-on clean passes 94 → 157/164; LiveCodeBench-75 think-on ~20 → 54/75).
3. **Stage 2 — Shared-expert enhancement (`kshared3`, 1 epoch, 1 h 50 min, 37.4 GiB peak):**
   - Rank-128 LoRA on the shared expert (`gate_proj`, `up_proj`, `down_proj`) in early high-authority layers (`3, 4, 1`), trained for 1 epoch (93 optimizer steps) on 372 filtered DS-1000 training examples (`train_round2.jsonl`), calibrated to 2.5 quantization LSBs and fused directly onto the base quantization grid.
   - Combined training compute: **~4.7 hours** on a single consumer AMD Ryzen AI Max (Radeon 8060S / Strix Halo) APU. Zero size growth (`13,376,130,240` bytes), exact-grid fused, no external adapter required at inference.

---

## Benchmark Results (Think-On, Matched `llama-server` Harness)

All evaluations below were run in **think-on** mode on the same `llama-server` harness (`temperature=0.6`, 4 slots). **Zero** BigCodeBench, **zero** DS-1000 holdout, **zero** LCB, and **zero** HumanEval tasks appear in the Stage 2 training corpus.

| Benchmark | Protocol | Untrained Pruned (`r25_base`) | Stage-1 Repaired (`fusedbase`) | **`ppret` (`kshared3`, this model)** | Unpruned 35B Parent (`UD-Q4_K_M`) |
|---|---|---:|---:|---:|---:|
| **DS-1000 holdout** (100 tasks) | strict, 3 seeds (42/43/44), pass@1 / cum@3 | *not run* | 21 / 35 *(s42)* | **34.7 / 54.3** | 29.3 / 52.7 |
| **DS-1000 try-1 tokens** | mean (median) tokens/qid | — | 1,796 (820) | **2,256 (600)** | 6,116 (4,393) |
| **HumanEval-164** | raw / loop-clean (seeds 42/142/242)¹ | 157 / 94 | 160 / 157 | **161 / 151** | 160 / 78 *(s42)* |
| **HumanEval tokens** | mean prompt+output tokens/qid | 16,013 | 1,411 | **1,849** | 2,577 |
| **LiveCodeBench v6 (75 tasks)** | 3 seeds (42/43/44) | ~18–21/75 | 54/75 *(s42)* | **52.0/75** (52/53/51) | 29.7/75 (33/27/29)² |
| **LCB non-timeout tokens** | mean tokens (900s timeouts / 225) | — | — | **5,107** (32 TO) | 16,261 (118 TO) |
| **BigCodeBench clean-354** | seed 42, zero training overlap | *not run* | — *(22/100 heldout)* | **242/354** (68.4%) | **273/354** (77.1%) |
| **BCB gen tokens** | mean (median) gen tokens/qid | — | — | **2,060 (743)** | 3,727 (3,481) |

¹ Trained models use failed-only retries on seeds 42/142/242; parent is seed 42 (`160/164` raw, `78/164` loop-clean).
² Under think-on with a 900s per-problem timeout, the unpruned parent timed out on 118/225 attempts; `ppret` reduced timeouts to 32/225 and improved think-on accuracy by +22.3 points.

### Token-Efficiency Adjusted Score (1 pp per 20% Token Reduction vs Parent = 100.00)

Formula: `net = 100 * (model / parent) + 5 * ((parent_tokens - model_tokens) / parent_tokens)`

| Benchmark | `ppret` (`kshared3`) | Unpruned Parent |
|---|---:|---:|
| DS-1000 pass@1 net | **121.34** | 100.00 |
| DS-1000 cum@3 net | **106.32** | 100.00 |
| HumanEval raw net | **102.04** | 100.00 |
| LiveCodeBench-75 net | **178.71** | 100.00 |
| BigCodeBench clean-354 net | **90.88** | 100.00 |

### Limitations & Scope
- **General library-based Python (BigCodeBench):** On zero-overlap BCB clean-354, this model scores 242/354 (68.4%) vs 273/354 (77.1%) for the unpruned 35B parent, at ~1.8× fewer generated tokens. Because no BCB data was included in the Stage 2 corpus, closing the remaining BCB gap with BCB-aligned data is left open (active development is moving to Qwen4).
- **Domain scope:** Pruned and trained specifically for Python coding; non-coding domains are intentionally traded off for footprint and speed.

---

## Usage

### `llama.cpp` (`llama-server`)
```bash
llama-server \
  -m coe-qwen3.6-hc-coding_python-ppret-r25-19b-a3b-q4_k_m.gguf \
  --port 8080 -c 32768 -ngl 999
```

### Ollama
*Verified on `llama.cpp` (`llama-server`) and **Ollama 0.40.6** (`ollama create` + `/api/chat` with native `thinking` / `content` separation). Compatibility with earlier pinned builds (such as Ollama 0.34.0 used in `CoE-coder-16GB`) has not yet been separately tested.*

```bash
ollama create coe-qwen3.6-python-ppret -f Modelfile
ollama run coe-qwen3.6-python-ppret
```

## Checksums
- **File:** `coe-qwen3.6-hc-coding_python-ppret-r25-19b-a3b-q4_k_m.gguf`
- **Size:** `13,376,130,240` bytes
- **MD5:** `fb6eb28eceef9ac71282835354163009`
- **SHA-256:** `c164ec599db67bde2f4132328e92e8eeaa58b154af5395ade13c4c850cd58579`

---

## Model Details
- **Base model:** `Qwen/Qwen3.6-35B-A3B` (Apache 2.0)
- **Architecture:** 40 layers × 256 routed experts/layer + 1 shared expert/layer (`TOP_K=8` routed + 1 shared per token)
- **CoE construction:** 50% routed-expert pruning (`256 → 128` routed experts/layer) with `r25` Python activation mask, followed by two-stage exact-grid fused `ppret` training
- **Quantization:** `Q4_K_M`

## Citation / Attribution

Research and engineering by **JThomas-CoE**.

Base model: `Qwen/Qwen3.6-35B-A3B` by the Qwen team. All specialist weights are derived from the publicly released checkpoint. Usage of the base model is subject to the Apache License, Version 2.0.

The project also publishes a Gemma4-based CoE series under the same general approach.

## License
- **Model weights:** Apache 2.0 (inherited from `Qwen/Qwen3.6-35B-A3B`).
- **Code and tooling:** PolyForm Noncommercial 1.0.0. Commercial licensing: see `LICENSE-COMMERCIAL.md`.
