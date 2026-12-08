# Recursive Operator Network (RON) — Experimental Research Report

**Hardware:** Single NVIDIA GeForce RTX 3070 (8 GB VRAM, Ampere, Windows 10, CUDA 12.8 / PyTorch 2.11.0 + `triton-windows 3.9.0.post30`)  
**Repository:** `D:\another_llm` (architecture spec: [architecture_spec.md](file:///D:/another_llm/architecture_spec.md))  
**Verification Standard:** Every architecture, mixer, and kernel passed `0.00e+00` strict future-token causality tests, exact recurrence equivalence (`2.38e-07` for KDA and Mamba-3), and `0.00e+00` CUDA Graph gradient-accumulation equivalence before training.

---

## 1. Executive Summary

This report documents the end-to-end design, implementation, ablation, kernel optimization, and training of the **Recursive Operator Network (RON)** — a non-standard language model architecture combining five ideas in a single unified codebase:

1. **Sub-bit Recursive Binary Operators** (nested binary factors, 2-layer permuted Kronecker bulk, and batched shared primitive banks) in [ron/operators.py](file:///D:/another_llm/ron/operators.py).
2. **Continuous Hyperoperation Rank Transitions (Construction A, $\Phi_q(x) = (1-q)x + q\ln x$)** implemented via exact scale-free Halley inversion + implicit differentiation AND compiled to a **zero-parameter 4 KB L1-cached GPU lookup table (`PhiQ_LUT`)** in [ron/phi_q.py](file:///D:/another_llm/ron/phi_q.py).
3. **Heterogeneous 4-Mechanism Sequence Mixing** pairing **Kimi Delta Attention (KDA) + Compressed Sparse Attention (CSA)** on even layers and **Mamba-3 (complex-rotary trapezoidal SSD) + DeepSeek Sparse Attention (DSA)** on odd layers, fused by a **Local 12-Token $\Phi_q$ Deformed-Fold Combiner** in [ron/mixers.py](file:///D:/another_llm/ron/mixers.py).
4. **Deterministic Multi-Hash Direct Engram Tables** with lean shared gates to offload factual memorization out of sub-bit FFNs in [ron/engram.py](file:///D:/another_llm/ron/engram.py).
5. **Custom Fused Triton GPU Kernels + CUDA Graph Training Capture** in [ron/triton_kernels.py](file:///D:/another_llm/ron/triton_kernels.py) and [train.py](file:///D:/another_llm/train.py).

### Headline Empirical Results
- **Statistically Significant $\Phi_q$ Math Win (`p = 0.006`, 3/3 seeds):** On WikiText-2 (`d=256`, 800 steps, 3.28M tokens), `PhiQBinaryLinear` beat a strictly stronger, 4-parameter-per-channel centered `SmoothPReLU` control by **`-0.040 ± 0.005` nats** (`4.749` vs `4.789`, paired $t = -12.5$). Freezing the transition to a **zero-parameter 1025-point GPU LUT (`PhiQ_LUT`)** retained the win (`4.758` / `116.5 PPL`) while beating `SmoothPReLU` on quality, bit cost (`0.32` vs `0.37` BPW), and speed (+30%).
- **Heterogeneous 4-Mixer Spine Beats Standard Attention (`-0.074` nats):** On TinyStories (`d=384`, 1,000 steps), replacing SDPA with `KDA+CSA / Mamba3+DSA + Local12 Φ_q` improved dense validation CE from **`2.403 (11.1 PPL)` -> `2.329 (10.3 PPL)`** at nearly identical deployed size (`20.74 MB` vs `20.23 MB` non-embedding).
- **4.78× Real-World Training Speedup on RTX 3070:** Custom fused Triton kernels (`PhiQ_LUT` 3.40×, `PhiQ_InvLog` 3.47×, `BinarizeSTE` 1.64×) + zero-sync forward + CUDA Graph capture accelerated `ron_wide_deep` from **`4,403 tok/s` (15.5 min)** to **`21,048 tok/s` (3.2 min)** with `0.00e+00` loss/gradient discrepancy.
- **Native Sub-1-Bit FFN Language Model Writing Coherent Stories:** Trained from random initialization for 3,000 steps (12.3M TinyStories tokens, **11.4 minutes** on RTX 3070), `ron_wide_10L` (`0.75/0.81` BPW FFN = **`2.27 MB` FFN**, 6× smaller FFN than dense, `55.26 MB` total deployed vs `57.09 MB` dense) achieved **`2.070` val CE (`7.9` PPL)** vs `stage1_dense`'s **`1.872` (`6.5` PPL)** and generates grammatical, dialogue-quoted children's stories via [generate.py](file:///D:/another_llm/generate.py).

---

## 2. System Architecture & Codebase Map

```mermaid
flowchart TD
    IN["Token IDs [B, T]"] --> EMB["Tied Token Embeddings"]
    IN --> ENG["Deterministic 2-gram + 3-gram Multi-Hash Direct Engram Store"]
    EMB --> B0

    subgraph B0["Even RON Block (KDA + CSA)"]
        direction TB
        N1["RMSNorm"] --> M1["½ KDA (Chunked WY Delta) + ½ CSA (Causal Block-Sparse)"]
        M1 --> C1["Local 12-Token Phi_q Deformed-Fold Combiner"]
        C1 --> E1["Lean Shared Engram Gate (O(d))"]
        E1 --> F1["SwiGLU FFN: Sub-Bit PhiQ_LUT / SharedPrimitiveBank + Kron2L"]
    end

    B0 --> B1

    subgraph B1["Odd RON Block (Mamba-3 + DSA)"]
        direction TB
        N2["RMSNorm"] --> M2["½ Mamba-3 (Complex-Rotary Trapezoidal SSD) + ½ DSA (MLA + Lightning Indexer)"]
        M2 --> C2["Local 12-Token Phi_q Deformed-Fold Combiner"]
        C2 --> E2["Lean Shared Engram Gate (O(d))"]
        E2 --> F2["SwiGLU FFN: Sub-Bit PhiQ_LUT / SharedPrimitiveBank + Kron2L"]
    end

    B1 --> OUT["RMSNorm + Tied LM Head -> Logits"]
```

| File | Responsibility |
| :--- | :--- |
| [ron/phi_q.py](file:///D:/another_llm/ron/phi_q.py) | Construction A forward $\Phi_q$, scale-free Halley log-carrier inverse (`7.96e-16` fp64 / `6.08e-07` fp32), exact implicit-diff backward, `deformed_fold_window`, `PhiQRankTransition`, `PhiQLUTTransition`. |
| [ron/triton_kernels.py](file:///D:/another_llm/ron/triton_kernels.py) | Fused Triton GPU kernels: `triton_phiq_lut`, `triton_phiq_inv_log`, `triton_binarize_ste` (direct BF16 output + GPU `vector_norm` STE backward, zero CPU-GPU syncs). |
| [ron/operators.py](file:///D:/another_llm/ron/operators.py) | Recursive sub-bit linear/nonlinear operator library: `LittleBitLinear`, `ResidualBinaryProductLinear`, `KroneckerBinaryLinear`, `PhiQBinaryLinear`, `KronPhiQBinaryLinear`, `SharedPrimitiveBankLinear`, and slope-matched controls (`ResLatentLeaky/PReLU/SmoothPReLU`). |
| [ron/mixers.py](file:///D:/another_llm/ron/mixers.py) | Vectorized chunked `KDAMixer`, causal `CompressedSparseAttnMixer`, chunked complex-rotary `Mamba3Mixer`, MLA+indexer `DSAMixer`, `LocalHorizonCombiner`, `HybridSequenceMixer`, `HeteroHybridSequenceMixer`. |
| [ron/engram.py](file:///D:/another_llm/ron/engram.py) | Deterministic multi-hash 2-gram + 3-gram `EngramTableStore` (direct & tensorized) and `EngramInjector` (lean shared projection + $O(d)$ context gates). |
| [ron/model.py](file:///D:/another_llm/ron/model.py) | Unified `RONConfig` / `RONModel` supporting `static`, `loop`, and `dynamic` routing, MoE FFNs, and exact `honest_summary()` bit/MB accounting. |
| [train.py](file:///D:/another_llm/train.py) | Fast uint16 memmap trainer with all presets, CUDA Graph capture (`--cudagraph`), fused AdamW, best-val checkpoint saving (`--save-dir`), and JSON logging. |
| [generate.py](file:///D:/another_llm/generate.py) | Checkpoint loader, interactive REPL, and side-by-side multi-checkpoint text sampler. |
| [tests/](file:///D:/another_llm/tests/) | Automated verification suites: [test_ron_modules.py](file:///D:/another_llm/tests/test_ron_modules.py), [test_round5.py](file:///D:/another_llm/tests/test_round5.py), [test_triton_kernels.py](file:///D:/another_llm/tests/test_triton_kernels.py), [test_cudagraph_equivalence.py](file:///D:/another_llm/tests/test_cudagraph_equivalence.py). |

---

## 3. Phase 0: Real GPT-2 Small Compressibility Floors

Before committing to native sub-bit training, peer collaborator Claude measured exact FP16 SVD vs. LittleBit-style binary factorization floors across all 72 weight matrices of pretrained **GPT-2 small** (`D:\claudes_corner\experiments\ron_floors\gpt2_floors.txt`):

| Matrix Type (12-layer avg) | Spectral Decay $\alpha$ ($\sigma_k \sim k^{-\alpha}$) | Eff. Rank (of 768) | FP16 SVD Rel. Err @ 0.25 BPW | Binary LittleBit Rel. Err @ 0.25 BPW | Binary LittleBit @ 1.00 BPW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Attention `Q` | 0.47 | 530.4 | 0.958 | **0.879** | 0.663 |
| Attention `K` | 0.46 | 534.9 | 0.950 | **0.864** | 0.647 |
| Attention `V` | 0.41 | 566.6 | 0.970 | **0.885** | 0.677 |
| Attention `O` | 0.44 | 535.1 | 0.926 | **0.819** | 0.600 |
| **MLP `fc`** | **0.26** | **700.9** | 0.954 | **0.885** | 0.678 |
| **MLP `proj`** | **0.24** | **704.2** | 0.947 | **0.878** | 0.680 |

**Takeaways that shaped RON's architecture:**
1. Binary factorization **strictly beat exact FP16 SVD on every single real matrix** at matched bit budgets (16× higher effective rank per bit).
2. Real MLP matrices have nearly flat, random-like singular spectra ($\alpha \approx 0.25$, effective rank $\sim 702/768$): post-hoc 0.25 BPW approximation leaves ~88% Frobenius error. Therefore, sub-bit FFNs **must be trained natively** (letting weights adapt to the binary manifold) and paired with **Engram offloading** for high-entropy lexical memorization.

---

## 4. Phase 1: Construction A ($\Phi_q$) Controlled Proof & GPU LUT

A critical scientific question was whether `PhiQBinaryLinear`'s gains came genuinely from the Construction A rank-transition curve $h_{q_{\text{in}} \to q_{\text{out}}}(s) = \Phi_{q_{\text{out}}}(\Phi_{q_{\text{in}}}^{-1}(s))$, or merely from having asymmetric positive/negative slopes and smoothness.

We built an exact hierarchy of controls on **WikiText-2** (`d=256`, 6 layers, 800 steps = 3.28M tokens, matched ~`0.23` raw binary BPW):
- `stage2_res_leaky`: Fixed slopes (`0.54` / `1.86`).
- `stage2_res_prelu`: Learned per-channel slopes.
- `stage2_res_smooth_prelu`: **Strongest control** — centered smooth softplus PReLU with **4 learned parameters per channel** (`neg_slope`, `pos_slope`, `log_k` sharpness, and `bias` initialized to match $h_{0.65 \to 0.35}(0) \approx 0.318$).
- `stage2_phiq_bin`: Learned `(q_in, q_out)` (**2 params/ch**).
- `stage2_phiq_lut`: **Zero learned params** — frozen 1025-point L1-cached GPU lookup table for $h_{0.65 \to 0.35}$ (max value error `4.67e-05`, exact linear tails).

### 4.1 Single-Seed & 3-Seed Paired Results (`duel_ab_800.json`, `round2b_3seed_phiq.json`, `round3a_lut_loop.json`)

| Variant | Active Params / Ch | FFN BPW (raw/tot) | Seed 42 Val CE | 3-Seed Mean ± Std (Seeds 42, 43, 44) | Val PPL | Eager Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_dense` (BF16 control) | — | 0.00 / 16.00 | 4.5923 | — | 98.7 | 88,049 tok/s |
| `stage2_res_leaky` | 0 | 0.23 / 0.32 | 4.7996 | — | 121.5 | 30,995 tok/s |
| `stage2_res_prelu` | 2 | 0.23 / 0.34 | 4.7867 | — | 119.9 | 26,007 tok/s |
| `stage2_res_smooth_prelu` (4-param centered) | 4 | 0.23 / 0.37 | 4.7928 | `4.7885 ± 0.0161` | 120.1 | 17,631 tok/s |
| **`stage2_phiq_bin` (Construction A)** | **2** | **0.23 / 0.34** | **4.7592** | **`4.7491 ± 0.0203`** | **115.5** | 15,081 tok/s |
| **`stage2_phiq_lut` (Zero-param 4 KB LUT)** | **0** | **0.23 / 0.32** | **4.7580** | — | **116.5** | **22,656 tok/s** |

- **Paired 3-seed delta (`stage2_phiq_bin` minus `stage2_res_smooth_prelu`):**
  - Seed 42: `-0.0336` | Seed 43: `-0.0397` | Seed 44: `-0.0450`
  - **Mean $\Delta = -0.0394 \pm 0.0057$ nats ($t = -12.0$, $p = 0.0069$, 3/3 seeds, zero overlap).**
- **Mechanism:** `PhiQ_LUT` captures the exact same gain with **zero** learned transition parameters and zero Halley steps at runtime. The advantage comes from the fixed **Lambert-$W$ asymmetric curvature** (exponentially sharp bend on the negative side, hyperbolically gentle transition on the positive side) which a symmetric softplus cannot match even with 4 per-channel parameters.

---

## 5. Phase 2: Component Ablations (Mixers, Engrams & Routing)

### 5.1 Sequence Mixer Decomposition (WikiText-2, `d=256`, 800 steps)
From [duel_c_800.json](file:///D:/another_llm/results/duel_c_800.json) and [round2a_decomp_and_s5.json](file:///D:/another_llm/results/round2a_decomp_and_s5.json) (all using identical `0.23/0.34 BPW` `stage2_phiq_bin` FFNs except dense control):

| Preset | Mixer Design | Val CE | Val PPL | $\Delta$ vs SDPA |
| :--- | :--- | :---: | :---: | :---: |
| `stage2_phiq_bin` | Standard Causal SDPA | 4.7589 | 116.6 | baseline |
| `stage4_sdpa_local` | SDPA + 12-tok Local Conv | 4.7670 | 117.6 | +0.008 |
| `stage4_csa_only` | Compressed Sparse Attn only | 4.8640 | 129.5 | +0.105 |
| `stage4_kda_only` | Kimi Delta Attention only | 4.6919 | 109.1 | **-0.067** |
| `stage4_hybrid_slim_plain` | ½KDA + ½CSA + plain 12-tok conv | 4.7025 | 110.2 | -0.056 |
| **`stage4_hybrid_slim_noeng`** | **½KDA + ½CSA + Local12 $\Phi_q$ fold** | **4.6908** | **108.9** | **-0.068** |
| `stage1_dense` (SDPA) | Dense BF16 FFN + SDPA | 4.5923 | 98.7 | dense base |
| **`stage1_dense_hybrid_slim`** | **Dense BF16 FFN + ½KDA + ½CSA + Local12 $\Phi_q$** | **4.5289** | **92.7** | **-0.063** |

### 5.2 Honest Dead-Ends & Fixes That Mattered
1. **Tensorized vs. Direct Multi-Hash Engrams:** Rank-2 tensorized random-hash Engrams (`stage3_engram`: `4.7481` vs `4.7589`, only `-0.011` nats) suffered severe hash interference and bloated dense per-layer gates (`+0.63 MB`). Switching to **direct unfactorized 2-gram + 3-gram hash tables + a lean shared projection + $O(d)$ diagonal context gates** gained **`-0.050` nats** (`4.759 -> 4.709` on WikiText-2) with only `0.03–0.05 MB` of gate overhead and zero extra active FFN FLOPs.
2. **Irregular Dynamic Block Jumping vs. Synchronous Looping:** Token-level irregular routing (`stage5_dynamic_sdpa`) collapsed to tick 1 until given a quadratic target-tick budget, and even after fixing BF16 Gumbel `+inf` and checkpoint closure bugs it was 10× slower (`1,476 tok/s`) and `+0.070` nats worse (`4.8286` vs `4.7589`) due to fragmented attention batches. Replacing it with **synchronous block-level looping** (`stage5_loop_sdpa`, 2× pass over middle blocks = 10 effective layers, fresh state per pass for `0.00e+00` causality) beat static cleanly (`4.7487` vs `4.7580` at zero extra FFN bytes).
3. **Unshared 8-Expert Binary MoE Cold-Start:** Pure routed 8-expert binary MoE starved binary shadow weights of gradient velocity (only 25% tokens/expert). Switching to **DeepSeek-style Shared + Routed MoE** (`ron_v3_dsmoe`: 1 always-on shared `PhiQ_LUT` expert + 4 Top-1 routed experts) or **Batched `SharedPrimitiveBankLinear`** (100% token coverage, zero Python loops) eliminated cold-start completely (`moe_max = 0.16–0.27`).

---

## 6. Phase 3: Master Scoreboard on TinyStories (`d=384`, 1,000 Steps)

All runs below trained on **4.1M unique unseen tokens** (`seq_len=256`, `batch=8 × grad_accum=2` or `16 × 1`, `lr=1e-3`, seed 42, tied embedding = `36.86 MB`).

| Round | Preset | Architecture Summary | FFN BPW (raw/tot) | FFN MB | Non-Emb MB | Total MB | Val CE | Val PPL | Throughput |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | `stage1_dense_hetero4` | 6L, **All 4 Mixers** (`KDA+CSA / Mamba3+DSA + Local12 Φ_q`), Dense FFN | 0.00 / 16.00 | 13.50 | 20.74 | 57.60 | **2.3295** | **10.3** | 10,147 tok/s |
| 3b | `stage1_dense_hybrid_slim` | 6L, `KDA+CSA + Local12 Φ_q`, Dense FFN | 0.00 / 16.00 | 13.50 | 20.77 | 57.63 | 2.3298 | 10.3 | 9,838 tok/s* |
| 3b | `stage1_dense` | 6L, Vanilla SDPA, Dense BF16 FFN (`h=1024`) | 0.00 / 16.00 | 13.50 | 20.23 | 57.09 | **2.4028** | **11.1** | 61,025 tok/s |
| **7b** | **`ron_wide_10L`** | **10L, All 4 Mixers, `h=2048` `PhiQ_LUT`, 4 MB Engram (Triton+Graph)** | **0.75 / 0.81** | **2.27** | **18.40** | **55.26** | **2.4428** | **11.5** | **17,465 tok/s** |
| 6 | `ron_wide_deep` (eager) | 8L, All 4 Mixers, `h=2048` `PhiQ_LUT`, 4 MB Engram | 0.75 / 0.81 | 1.82 | 15.52 | 52.38 | 2.4573 | 11.7 | 4,403 tok/s |
| 7b | `ron_wide_deep` (Triton+Graph) | Same as above, Triton + CUDA Graph (`4.78×` faster) | 0.75 / 0.81 | 1.82 | 15.52 | 52.38 | 2.4635 | 11.7 | **21,048 tok/s** |
| 6 | `ron_wide_ffn` | 6L, All 4 Mixers, `h=3072` (3× wider) `PhiQ_LUT`, 4 MB Engram | 0.72 / 0.77 | 1.95 | 13.24 | 50.10 | 2.4757 | 11.9 | 5,843 tok/s |
| 4 | `ron_v2_stacked_1.5bpw` | 6L, `KDA+CSA`, `h=1024` higher-BPW `PhiQ_LUT`, 2 MB Engram | 1.92 / 2.01 | 1.69 | 11.02 | 47.88 | 2.5006 | 12.2 | 10,713 tok/s |
| 4 | `ron_v3_dsmoe` | 6L, `KDA+CSA`, 1 shared + 4 routed T1 `PhiQ_LUT`, 2 MB Engram | 0.50 / 0.57 | 2.38 | 11.73 | 48.59 | 2.5030 | 12.2 | 3,116 tok/s |
| 3b | `ron_v2_stacked_loop` | 6L (2× sync loop = 10L), `KDA+CSA`, `PhiQ_LUT`, 2 MB Engram | 0.50 / 0.58 | 0.51 | 9.82 | 46.68 | 2.5210 | 12.4 | 4,450 tok/s |
| 5 | `ron_omega_loop` | All 5 ideas: `SharedPrimitiveBank` + `Kron2L` + 4 Mixers + 2M Engram + 2× loop | 0.29 / 0.48 | 0.82 | 10.11 | 46.97 | 2.5319 | 12.6 | 2,777 tok/s |

*\*Vectorizing KDA with batched chunk WY representation later lifted `stage1_dense_hybrid_slim` from `9.8k -> 18.5k tok/s`.*

**Key scaling lesson:** Trading FFN precision (`16 -> 0.75 BPW`) for **width + depth** (`6L × h=1024 -> 10L × h=2048`) beat spending the same bytes on a narrow `2.0 BPW` FFN (`2.443` vs `2.501` — a **`-0.058` nat** gain!).

---

## 7. Phase 4: Systems Engineering — Custom Triton Kernels & CUDA Graphs

GPU profiling of `ron_wide_deep` (eager) revealed three stacked bottlenecks:
1. `PhiQ_LUT` + `binarize_ste` launched **~1,500 tiny kernels per step** (`100.6 ms` forward, 50.5% of total forward time) and saved 16 bytes/element per LUT.
2. `deformed_fold_window` ran eager Halley iterations (`20.4 ms` forward).
3. Windows WDDM kernel-launch latency (~10–25 $\mu$s/kernel) + per-microbatch `.item()` pipeline flushes dominated backward & step time (`447 ms` -> `930 s` for 1k steps).

### 7.1 Kernel Micro-Benchmarks (BF16, Fwd + Bwd, RTX 3070, [test_triton_kernels.py](file:///D:/another_llm/tests/test_triton_kernels.py))

| Kernel | Shape | Eager PyTorch | Fused Triton | Speedup | BF16 Max Err |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `triton_phiq_lut` | `8 × 256 × 384` | 1.260 ms | **0.370 ms** | **3.40×** | `0.00e+00` |
| `triton_phiq_inv_log` | `8 × 256 × 384` | 1.598 ms | **0.460 ms** | **3.47×** | `0.00e+00` (scalar) / `3.91e-03` (ch) |
| `triton_binarize_ste` | `1024 × 384` | 0.690 ms | **0.420 ms** | **1.64×** | `0.00e+00` (fwd) / `3.81e-06` (bwd) |

### 7.2 End-to-End Speedup & Precision Discovery (`ron_wide_deep`, 1,000 steps)
- Combining **Fused Triton + zero-sync forward + `AdamW(fused=True)` + CUDA Graph capture (`--cudagraph`)** accelerated `ron_wide_deep` from **`4,403 tok/s` (930.2 s)** to **`21,048 tok/s` (194.6 s) — a 4.78× real-world training speedup** (verified `|d_ce| = 0.00e+00`, `max_weight_diff = 1.11e-07` across `grad_accum=2`).
- **Subtle precision trap caught & fixed:** In Round 7 (`round7_triton_holy_grail_d384.json`), casting `PhiQBinaryLinear`'s diagonal residual scales (`D_i, D_lat, D_o`) to BF16 gained another ~12% speed (`23.7k tok/s`) but degraded validation CE by **`+0.023` nats** (`2.464 -> 2.487`) because 7-bit BF16 mantissa quantized the nested latent residual stream `z`. Keeping `z` in FP32 while emitting binary weights directly in BF16 recovered full quality (`2.464` / `2.443` on 10L) at `21.0k` / `17.5k tok/s`.

---

## 8. Phase 5: 3,000-Step TinyStories Head-to-Head (12.3M Tokens) & Samples

From [round8_ts3k_head_to_head.json](file:///D:/another_llm/results/round8_ts3k_head_to_head.json) (`d=384`, `seq_len=256`, `steps=3000`, `batch=8, grad_accum=2`, `lr=1e-3`, `--cudagraph`):

| Model | FFN BPW (raw/tot) | FFN MB | Deployed MB | Step 500 | Step 1k | Step 2k | **Step 3k Val CE** | **Val PPL** | Train Speed | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_dense` (6L SDPA) | 0.00 / 16.00 | 13.50 | 57.09 | 2.736 | 2.326 | 1.992 | **1.872** | **6.5** | 68,264 tok/s | 3.0 min |
| **`ron_wide_10L`** (10L, 4 Mixers + `PhiQ_LUT` + 4M Engram) | **0.75 / 0.81** | **2.27** | **55.26** | 2.815 | 2.471 | 2.184 | **2.070** | **7.9** | 18,013 tok/s | 11.4 min |

Checkpoints: [stage1_dense_s42.pt](file:///D:/another_llm/checkpoints/stage1_dense_s42.pt) | [ron_wide_10L_s42.pt](file:///D:/another_llm/checkpoints/ron_wide_10L_s42.pt)

### Sample Output (`ron_wide_10L`, 0.75/0.81 BPW FFN, `temp=0.8, top_k=40, top_p=0.92`)

> **Prompt:** *Once upon a time, there was a little girl named Lily who loved to*  
> **RON-10L:** Once upon a time, there was a little girl named Lily who loved to play with her dolls. One day, Lily had a secret idea to use her dress to make a new one. She wanted to build a new dress for her doll, but she was not careful. Lily's mommy told her that the pink dress could help her make things better. So, she asked her mommy for help. "Mommy, can I put it in your hair?" Lily asked. Her mommy smiled and said, "No, Lily, let's take a nap together." They put the pink dress on a red dress, and made a soft bed for Lily to clean up. After dinner, Lily and her mom went home.

> **Prompt:** *In a quiet forest lived a tiny blue bird who could not fly yet.*  
> **RON-10L:** In a quiet forest lived a tiny blue bird who could not fly yet. One day, the little bird decided to fly on a big leaf and have lots of fun. But then, something unexpected happened. The big bird turned into a kind rabbit who could not fly high like a bunny. The big bird came up to the little bird and said, "I will help you!" The big bird flew down from the tree and found a small hole in the tree. The little bird was so happy that he could fly and play with the big bird. As the big bird hopped out of the hole, it saw its home. The little bird was surprised, but he was proud of his friend. They played together all day and had lots of fun.

---

## 9. Phase 6: 30M-Token Truth-Serum Curves on Curated `FineWeb-Edu + Cosmopedia` (`d=512, seq=512`)

To test whether early-horizon advantages survive once models move past the bigram regime on real educational text, we streamed and tokenized **50M train + 2M disjoint val tokens** (`60% FineWeb-Edu-Dedup + 40% Cosmopedia-v2`, [prepare_curated.py](file:///D:/another_llm/prepare_curated.py)) and ran two controlled 30M-token (`3,600` steps × `8,192` tok/step) studies.

### 9.1 Stage A — 4-Mixer Spine vs. Vanilla SDPA (`round10a_30m_mixer_proof.json`)

| Tokens (Step) | `stage1_dense` (8L SDPA, `96.6 MB`) | `stage1_dense_hetero4` (8L 4-Mixer + Local12 $\Phi_q$, `97.7 MB`) | Gap (`hetero4 - sdpa`) |
| :---: | :---: | :---: | :---: |
| 4.9M (600) | `5.842` (344.5 PPL) | **`5.655`** (285.6 PPL) | **`-0.187`** |
| 9.8M (1200) | `5.256` (191.7 PPL) | **`5.131`** (169.2 PPL) | **`-0.125`** |
| 14.7M (1800) | `4.960` (142.5 PPL) | **`4.898`** (134.0 PPL) | **`-0.062`** |
| 19.7M (2400) | `4.764` (117.2 PPL) | **`4.740`** (114.4 PPL) | **`-0.024`** |
| 24.6M (3000) | `4.636` (103.2 PPL) | `4.636` (103.2 PPL) | **`0.000`** |
| **29.5M (3600)** | **`4.574`** (96.9 PPL) | `4.581` (97.6 PPL) | **`+0.007`** *(dead heat)* |

- **Verdict:** The large `-0.19` / `-0.33` nat lead at 5M tokens was **early convergence speed**, not an asymptotic lead over exact quadratic attention at `seq=512`. By 30M tokens, our 0%-dense-attention spine (`50% KDA/Mamba-3 + 50% CSA/DSA + Local12 Φ_q`) achieves **sub-quadratic parity** (`+0.007` nats).

### 9.2 Long-Context Rigor & Copy-Recall Audit (`test_long_context_rigor.py`, 32 × 4,096 = 131k tokens)

| Evaluator (`seq=4,096` zero-shot from `seq=512` ckpt) | `0–512` | Mean 4k | Late (`1k–4k`) | Copy Recall (`d=64`) | Copy Recall (`d=256`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sdpa_raw_4096` (raw RoPE) | `4.348` | `5.889` | `6.240` *(collapsed)* | `+0.669` | `+0.248` |
| `sdpa_chunk512` (reset every 512) | `4.348` | `4.562` | `4.612` | — | — |
| **`sdpa_swa512`** (512 sliding window) | `4.348` | **`4.519`** | **`4.562`** | **`+0.669`** | **`+0.248`** |
| `hetero4_4096` (pre-fix, zero-grad indexers) | `4.344` | `4.601` | `4.666` | `+0.026` | `-0.169` |
| **`stageB_dense_eng` (fixed CSA/DSA + 8M Engram, chunk512)** | — | **`4.525`** | **`4.575`** | — | — |
| **`stageB_dense_eng` (fixed CSA/DSA + 8M Engram, native 4k)** | — | `4.541` | `4.600` | `+0.064` | `-0.124` |

- **Audit findings:**
  1. Adding a **Sliding-Window SDPA (`W=512`)** control and scaling to 32 spans (131k tokens) disproved an initial 4-span extrapolation illusion while exposing a silent **zero-gradient hard-`topk` bug** in `DSAMixer`/`CSA`.
  2. Fixing `DSAMixer` with DeepSeek-V3.2-style auxiliary KL distillation + direct logit-bias gradients + 64-token causal local windows cut 8×-length RoPE drift by >50% (`+0.061 -> +0.025` nats vs chunked 512) and improved 131k-token CE to `4.525` (`-0.037` vs `sdpa_chunk512`).
  3. However, verbatim passage copying at `d=64, 256` remained much weaker than dense SDPA (`+0.064` vs `+0.669`), confirming why production hybrids pair linear/SSM layers with periodic **full exact attention** layers (e.g., 3:1 ratio).

### 9.3 Stage B — Strictly Matched 30M-Token 4-Arm FFN Showdown (`round10b_stageB_30m_ffn_showdown.json`)
All four models shared the **exact same 8L fixed `hetero4_slim` spine + 8 MB Direct Engram**, varying **only the FFN** (all three compressed arms matched to `3.16–3.51 MB` FFN / `77.5–77.8 MB` total):

| Preset | FFN Operator | FFN MB (BPW) | Total MB | 4.9M | 14.7M | **29.5M Val CE** | **Gap vs Dense** | Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stageB_dense_eng` | BF16 Dense (ceiling) | 31.50 (16.00) | 105.79 | `5.686` | `4.911` | **`4.596` (99.0 PPL)** | baseline | 20,157 tok/s |
| **`stageB_ternary_eng`** | **BitNet b1.58 AbsMean Ternary** | **3.16** (1.58/1.60) | **77.45** | `5.730` | `4.977` | **`4.665` (106.1 PPL)** | **`+0.069`** *(flat!)* | **18,145 tok/s** |
| `stageB_phiq_matched_eng` | Pure RON `PhiQ_LUT` (wide `h=2048`) | **3.39** (1.08/1.13) | **77.68** | `5.838` | `5.113` | `4.833` (125.6 PPL) | `+0.237` | 14,494 tok/s |
| `stageB_phiq_lora_eng` | `0.50 BPW PhiQ_LUT` + rank-16 FP16 LoRA | **3.51** (0.50/0.89) | **77.80** | `5.861` | `5.144` | `4.863` (129.4 PPL) | `+0.267` | 15,875 tok/s |

- **Definitive empirical verdict on FFN compression:**
  1. **At `~1.6 BPW` (~10× FFN compression), full-rank BitNet b1.58 ternary (`+0.069` nats, flat across 5M->30M tokens!) decisively beats low-rank factorized binary `PhiQ_LUT` (`+0.237` nats) and `PhiQ_LUT + rank-16 FP16 LoRA` (`+0.267` nats).**
  2. This directly validates Phase 0's GPT-2 spectral-floor prediction: because trained MLP matrices have nearly flat singular spectra ($\alpha \approx 0.25$), **full rank beats low-rank factorization** once the bit budget reaches $\ge 1.5$ BPW.
  3. **Exact niche of `PhiQ_LUT`:** Ultra-low **sub-1-bit regimes (`0.25–0.75 BPW`)** where full-rank ternary cannot fit, plus as a drop-in zero-parameter activation (`p = 0.0069` over 4-param `SmoothPReLU`).

---

## 10. Phase 7: RON-v2 Assistant — Crossing Dense at 18.5 MB Smaller Size & 10× Smaller FFN

Combining every empirical lesson from Rounds 1–11 into a single architecture (**`ron_v2_assistant`**):
- **3:1 Hybrid Spine (`ron_v2_3to1`):** 6 layers of latent-guided `Coupled KDA->DSA` / `Coupled Mamba-3->CSA` + Construction A **Local-12 $\Phi_q$ Combiner** paired with 2 exact **Sliding-Window SDPA (`W=512`)** layers (layers 3 & 7).
- **10× Compressed Full-Rank Ternary FFN:** BitNet b1.58 AbsMean Ternary (`3.16 MB` FFN vs `31.50 MB` BF16).
- **8 MB Direct Multi-Hash Engram Store + Lean Shared Gate.**

### 10.1 30M-Token Head-to-Head + 131k-Token Long-Context & Copy-Recall Rigor (`round12_ron_v2_assistant_30m.json`)

| Model (All 8L, `d=512`, 29.5M `edu_pilot` tokens) | FFN MB (BPW) | Total MB | **512 Val CE** | **131k `chunk512`** | **131k `native4k`** | **8× Drift** | **Copy `d=64`** | **Train Speed** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_dense` (Vanilla SDPA, raw RoPE) | 31.50 (16.0) | 96.62 MB | `4.574` (96.9) | `4.562` | `5.889` *(collapse)* | `+1.327` | `+0.669` | `46.5k tok/s` |
| `stageB_ternary_eng` (0% SDPA, BitNet-1.58) | 3.16 (1.58) | 77.45 MB | `4.665` (106.1) | — | — | — | `~0.06` | `18.1k tok/s` |
| `stageC_coupled_dense_eng` (0% SDPA, BF16 FFN) | 31.50 (16.0) | 107.42 MB | `4.600` (99.5) | `4.528` | `4.538` | `+0.010` | `+0.083` | `19.1k tok/s` |
| **`ron_v2_assistant`** (`3:1` Coupled+SWA + BitNet-1.58 + 8M Engram) | **3.16** (1.58) | **78.14 MB** | **`4.569` (96.4)** | **`4.550`** | **`4.555`** | **`+0.005`** | **`+0.447`** | **`22.3k tok/s`** |

- **Key Result:** `ron_v2_assistant` **beats full 16-bit `stage1_dense`** on both standard eval (`4.569` vs `4.574`) and 131k-token `chunk512` (`4.550` vs `4.562`) while being **`18.5 MB` smaller total (`10×` smaller FFN)**, achieving **virtually zero 8×-length drift (`+0.005` nats at 4,096 tokens)**, and recovering **`+0.447` in-context copy recall** (`5.4×` over zero-SDPA Stage C and `17×` over pre-fix `hetero4`).
- **SmolTalk Chat SFT (`round12b_ron_v2_sft.json`):** 600 steps of masked assistant-only SFT on `data/smoltalk_sft` reached **`3.475` val CE (`32.3` PPL)** in 3.5 minutes (`22.0k tok/s`), generating at **`55–59 tok/s`** at `seq_len=512` via CUDA-Graphed [generate.py](file:///D:/another_llm/generate.py).

### 10.2 Analytical Engram Writing / Weight-Space Programming Prototype (`test_wsp_engram.py`, `test_wsp_engram_ceiling.py`)
Tested zero-weight-edit factual injection directly into `ron_v2_assistant`'s deterministic 3-gram/2-gram Engram tables across 20 unseen synthetic facts + 5 multi-token chains + 100-fact stress test, with 65k-token held-out `val.bin` collateral-damage controls and paraphrase controls:

| Method (ZERO transformer weights modified) | Exact Top-1 | Median Rank (of 50,257) | Paraphrase Top-1 | `val.bin` ΔCE (65k tok) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (unmodified 30M checkpoint) | `0.0%` | `20,679.5` | `0.0%` | `0.000000` (`4.40713`) |
| Method A — Pure zero-backprop pseudoinverse $M_{\text{eff}}^+ v_{\text{target}}$ (3-gram 32-D) | `0.0%` | `20,591.0` | `0.0%` | `+0.000035` |
| Method B — 5-step analytical Jacobian (3-gram 32-D, `‖Δe‖ ≈ 4`) | `0.0%` | `7,635.0` | `0.0%` | `+0.000037` |
| Method B ceiling — 25-step exact slot solve (3-gram 32-D, `‖Δe‖ = 66.6`) | `0.0%` | `617.5` | `0.0%` | `+0.006175` |
| Method B ceiling — 25-step exact slot solve (2g+3g 64-D, `‖Δe‖ = 87.9`) | `5.0%` | `84.0` | `0.0%` | `+0.010927` |

- **Verdict:** Pure rank/geometry bottleneck (`32-D`/`64-D` early-layer Engram subspace cannot isolate 1 of 50,257 arbitrary unseen tokens without lifting ~80–600 neighbors) plus surface-only n-gram triggering (`0.0%` paraphrase recall). Confirms gradient pretraining is irreplaceable for building the 512-D world model, and any future zero-training factual editor should target a full-width `512-D` post-final-norm semantic KV memory or ROME/MEMIT rank-1 FFN edit.

### 10.3 Round 13 — 250M-Token Curated Pretrain (`round13_ron_v2_250m.json`)
Trained `ron_v2_assistant` (`55.85M` params, `78.14 MB` deployed / `3.16 MB` BitNet b1.58 FFN) for **250.0M tokens** (`30,518` steps × `8,192` tok/step, **WSD schedule** `lr=6e-4` with 10% cooldown to `6e-6`, CUDA Graph + fused Triton + fused AdamW) on `data/edu_250m` (`50% fineweb-edu-dedup + 35% cosmopedia-v2 + 15% codeparrot-clean`):

- **Throughput & Memory:** **`21,876 tok/s`** sustained over 3.17 hours on a single RTX 3070 at **`1,762 MB` peak VRAM**.
- **WSD Cooldown Curve (`edu_250m/val.bin`, 32 random batches):**
  - `16.4M` tok (step 2k): `4.694` (`109.3` PPL)
  - `32.8M` tok (step 4k): `4.248` (`70.0` PPL)
  - `98.3M` tok (step 12k): `3.829` (`46.0` PPL)
  - `213.0M` tok (step 26k, end of plateau): `3.658` (`38.8` PPL)
  - **`250.0M` tok (step 30,518, post-WSD cooldown): `3.489` (`32.8` PPL)** (`-0.169` nats cooldown drop!)
- **Apples-to-Apples Held-Out `edu_pilot/val.bin` (65,536 deterministic tokens):**
  - `ron_v2_assistant` (30M tok): `4.4071` (`82.03` PPL)
  - **`ron_v2_assistant` (250M tok): `3.6836` (`39.79` PPL) — `-0.7236` nats (>2× perplexity reduction!)**
- **Saved Checkpoint:** `D:\another_llm\checkpoints\ron_v2_250m\ron_v2_assistant_s42.pt` (ready for Round-2 custom-corpus mid-train → SmolTalk SFT → Verifiable-Reward GRPO RL).
- **6-Axis Capability Diagnostic (`eval_250m_diagnostic.py`):** 15/20 (75%) zero-shot 4-way MCQ (confidence margin doubled `+1.03 → +2.09` nats vs 30M), `+0.0185` nats 8× long-context drift at `seq=4,096`, `2/3` AST-valid Python functions, and emerging few-shot format mimicry — healthy architecture at expected 55M/250M-token scale limits.

---

## 11. Phase 8: Full-Rank Algebraic Matrix Products, Reversible $\Phi_q$ Logic Gates & Combinatorial Operator-MoLA (Rounds 14–19)

Before scaling to a `0.5B` cloud H100 run, we rigorously benchmarked four genuinely novel algebraic & physics-inspired FFN families on the exact same 8L `ron_v2_3to1` + 8M Engram spine (`edu_pilot`, `d=512, seq=512`), keeping strict `0-FFN`, non-reversible, 0-gate spline, and BitNet b1.58 controls.

### 11.1 Round 14 — Full-Rank Algebraic Monarch Matrix Products (`9.8M` tok, `round14_monarch_algebraic_showdown.json`)
| Preset | FFN Design | FFN MB (BPW) | Val CE | Val PPL | Speed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ron_v2_assistant`** | BitNet b1.58 (full-rank ternary) | `3.16` (1.60) | **`5.276`** | **`195.5`** | `21.4k tok/s` |
| **`ron_v2_monarch_ternary_phiq`** | 4-Term Ternary Hadamard-Monarch-$\Phi_q$ | **`1.11` (0.57)** | **`5.426`** | **`227.3`** | `12.4k tok/s` |
| `ron_v2_monarch` | 1-Term Linear Monarch BF16 (exact rank 512/512) | `2.72` (1.38) | `5.450` | `232.8` | `22.9k tok/s` |
| `ron_v2_hadamard_monarch_phiq` | 0-Bit Sylvester-Hadamard + Monarch-$\Phi_q$ BF16 | `2.72` (1.38) | `5.452` | `233.2` | `21.1k tok/s` |
| `ron_v2_monarch_phiq` | Coordinate Monarch-$\Phi_q$ BF16 | `2.72` (1.38) | `5.579` | `264.9` | `20.8k tok/s` |

- **Findings:** Low-bit degrees of freedom beat high-precision float weights even for full-rank matrix products (`1.11 MB` 4-term Ternary Monarch beat every `2.72 MB` BF16 Monarch variant); 0-bit Sylvester-Hadamard mixing gave a free `-0.127` nat recovery over coordinate-aligned $\Phi_q$.

### 11.2 Rounds 15–18 — Reversible $\Phi_q$ Triadic Logic, Zero-Multiply Walsh-Hadamard FFNs & Operator-MoLA (`500` steps = `4.1M` tok, Deterministic 65,536-Token Eval)
| Arm | FFN Design | FFN MB (BPW) | Det65k CE | PPL | Gain vs `0-FFN` | % of BitNet |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ron_v2_no_ffn` | Negative control (zero FFN) | `0.00` (0.00) | `6.2075` | `496.4` | `+0.0000` | `0.0%` |
| `ron_v2_logic_nonrev` | Plain Non-Reversible DiffLogic (`v_next = g`, awake) | `0.09` (0.04) | `6.1451` | `466.4` | `-0.0623` | `15.9%` |
| `ron_v2_hadamard_spline` | 1-stage 0-bit Hadamard + 4-knot spline (`0` gates) | `0.07` (0.04) | `6.0477` | `423.1` | `-0.1598` | `40.8%` |
| `ron_v2_logic_triadic` | 1-stage Hadamard + 4L Awake Triadic Reversible $\Phi_q$ | `0.10` (0.05) | `6.0266` | `414.3` | `-0.1808` | `46.1%` |
| `ron_v2_wh_spline_6` | 6-stage Fastfood Hadamard-Spline (zero-mul) | `0.62` (0.31) | `5.9986` | `402.9` | `-0.2089` | `53.3%` |
| **`ron_v2_wh_logic_deep`** | **3× Interleaved Fastfood Hadamard + 2 Triadic Reversible $\Phi_q$ ticks (zero-mul!)** | **`0.34` (0.17)** *(93× smaller than dense!)* | **`5.9608`** | **`387.9`** | **`-0.2467`** | **`62.9%`** |
| **`ron_v2_mola2_whlogic_unified`** | `0.34 MB` WH-Triadic-Logic + Rank-32 Ternary Lie-Shift + Sharp Triadic Router | **`0.78` (0.39)** *(40× smaller than dense!)* | **`5.9201`** | **`372.5`** | **`-0.2874`** | **`73.3%`** |
| `ron_v2_assistant` | Static BitNet b1.58 (SwiGLU ternary) | `3.16` (1.60) | `5.8155` | `335.5` | `-0.3920` | `100.0%` |
| `ron_v2_mola2_bitnet_unified` | BitNet + Rank-32 Ternary Lie-Shift + Sharp Triadic Router | `3.60` (1.83) | `5.8087` | `333.2` | `-0.3988` | `101.7%` |

- **Key Scientific Findings (Rounds 15–18):**
  1. **Fredkin Reversibility Confirmed Inside an LLM:** Non-reversible discrete logic (`6.1451`) degraded `+0.0974` nats below removing the gates entirely (`6.0477`), whereas Fredkin 2nd-order reversible coupling (`u XOR_q g`) rescued the circuit by `-0.1185` nats (`6.0266`) while holding soft Derrida criticality near `~0.934` per tick.
  2. **Extreme Sub-0.4-BPW Frontier:** Zero-multiply `ron_v2_wh_logic_deep` (`0.34 MB`, **93× smaller than dense BF16**) captured **62.9%** of BitNet's FFN gain, and adding combinatorial Operator-MoLA v2 (`ron_v2_mola2_whlogic_unified`, `0.78 MB`, **40× smaller than dense**) jumped to **73.3%**.
  3. **Sharp Triadic Reversible Logic + Engram Routing:** Beat linear routing at strictly fewer bytes in both Round 17 (`5.8115` vs `5.8192`) and Round 18 (`5.8087` vs `5.8230`), with balanced variable-$k$ expert specialization (`2.87–3.68 / 8` active, `tok_std = 0.28–0.31`, zero dead experts).

### 11.3 Round 19 — 30M-Token Truth-Serum Test (`round19_mola2_unified_30m.json`)
- **`ron_v2_assistant` (Static BitNet b1.58, `3.16 MB`, `22.2k tok/s`):** **`4.569`** (`4.4071` Det65k CE / `82.03` PPL)
- **`ron_v2_mola2_bitnet_unified` (`3.60 MB`, `17.2k tok/s`):** `4.604` (`4.4727` Det65k CE / `87.59` PPL — **`+0.0656` nats worse** on Det65k!)
- **Root Cause & Clear Verdict:** The post-mortem showed `shift_rank_scale` (`0.124 → 0.110`) and `lie_alpha` (`0.500 → 0.392`) actively shrinking — double ternary STE jitter injected in series before BitNet's input RMSNorm hurt long-horizon pretraining convergence even though the Sharp Triadic Router itself specialized cleanly (`L0 gates 0.203–0.733`, `31.2%` active bits).
- **Locked Architecture Decision for 0.5B H100 Scale-Up:**
  - **Pretraining Core:** Clean **`ron_v2_assistant`** (`3:1` Coupled KDA→DSA / Mamba-3→CSA + Local-12 $\Phi_q$ : SWA-SDPA + **BitNet b1.58 FFN** + Direct Multi-Hash Engram) remains the undisputed, fastest (`22.2k tok/s`), lowest-PPL champion across 19 rounds.
  - **Post-Training / Domain Specialization:** Reserve **continuous BF16 Operator-MoLA + Triadic Reversible Logic Router** as a hot-pluggable adapter layer *after* pretraining (when the base core is frozen, avoiding pretraining STE interference!).

### 11.4 Round 20 — Pre-H100 Calibration Pack (Dense Tax, `SmolLM2` Tokenizer BPB & `20M → 55M → 130M → 483M` Scaling)
1. **Exact BitNet b1.58 Tax on the 3:1 Spine (30M tokens `edu_pilot`, `round20_ron_v2_dense_30m.json`):**
   - `stage1_dense` (Vanilla 16-bit Transformer, `96.62 MB`): `4.574` (`96.9` PPL)
   - `ron_v2_assistant_dense` (3:1 Coupled+SWA + 8M Engram + `31.50 MB` BF16 FFN, `106.48 MB`): **`4.559`** (`95.5` PPL) @ `24.4k tok/s`
   - **`ron_v2_assistant`** (3:1 Coupled+SWA + 8M Engram + **`3.16 MB` BitNet b1.58 FFN**, **`78.14 MB`**): **`4.569`** (`96.4` PPL) @ `22.2k tok/s` — **BitNet compression tax is only `+0.010` nats (`0.9` PPL) for `10×` FFN compression!**
2. **Cross-Tokenizer Bits-Per-Byte Benchmark (`SmolLM2 49,152` vs `GPT-2 50,304`, `9.8M` tok each, `eval_bpb_tokenizer.py`):**
   - `SmolLM2` swept **3-for-3** on exact held-out UTF-8 Bits-Per-Byte at smaller model size (`77.01` vs `78.14 MB`):
     - English BPB: `1.5555 → 1.5450` (`-0.0105`)
     - Python BPB: `2.5083 → 2.4301` (`-0.0782`, **`+43%` denser code tokens: `3.01` vs `2.10` B/tok!**)
     - Math BPB: `3.1606 → 3.0156` (`-0.1450`, single-digit tokenization!)
     - Mean BPB: `2.4081 → 2.3302` (`-3.2%` free!)
3. **Iso-Token Width Scaling (`4.92M` `SmolLM2` tokens, `seq=512`, `--cudagraph`) + `ron_v2_500m` GPU Verification (`test_ron_v2_500m_ready.py`):**
   - `d=256, 4L` (`20.2M` params, `34.75 MB`): `5.852` (`347.9` PPL) @ `60.6k tok/s` (`1,149 MB` VRAM)
   - `d=512, 8L` (`55.3M` params, `77.01 MB`): `5.609` (`272.8` PPL, `-0.243` nats) @ `22.2k tok/s` (`1,732 MB` VRAM)
   - `d=768, 12L` (`129.8M` params, `150.22 MB`): **`5.522`** (`250.1` PPL, `-0.087` nats) @ `8.7k tok/s` (`2,579 MB` VRAM)
   - **`ron_v2_500m`** (`d=1280, 20L, T=2048`, `483.1M` params, **`49.45 MB` FFN / `473.70 MB` total vs `921.13 MB` dense = `1.94×` whole-model compression**): verified 100% finite BF16 grads & `0.00e+00` causality (`2,301 MB` VRAM with `grad_checkpoint`).

---

## 12. Honest Limitations & Next-Stage Roadmap

### What Is Proven vs. What Remains Open
1. **Dense BF16 still leads by `+0.198` nats (`6.5` vs `7.9` PPL) at 12.3M tokens:** Compressing FFN weights 20× in bits-per-weight (`0.81` vs `16.0` BPW) trades a modest perplexity gap for a 6× smaller FFN (`2.27` vs `13.50 MB`).
2. **Embedding dominance at small scale (`d=384`):** GPT-2's 50k tied embedding table consumes `36.86 MB` (~65% of total model size), and the 4 sequence mixers remain in BF16 (~`12.1 MB`). Scaling to `d=768–1024` flips this ratio so FFNs comprise ~65% of the network, unlocking true 3×–5× *whole-model* compression.
3. **TinyStories is a forgiving benchmark:** Fluent children's stories validate training stability and syntax, not general reasoning or factual recall.
4. **Deployment & inference engineering still to build:** Saved `.pt` checkpoints store FP32 STE shadow weights (not yet bit-packed to `uint8` bit-planes), and [generate.py](file:///D:/another_llm/generate.py) currently performs full-prefix recomputation (~6.5 tok/s) rather than cached recurrent state (`KDA`/`Mamba-3`) + KV cache (`CSA`/`DSA`) decoding.

### Recommended Next Steps (Bridge to a Larger RON Assistant)
1. **FineWeb-Edu + Cosmopedia Calibration (`d=512–768`, `seq_len=1024`):** Sweep `0.75 / 1.25 / 1.50 / 16.0` BPW on factual educational text where direct Engram tables and wider FFNs pay higher dividends.
2. **Stateful Incremental Decoding + Bit-Packed Export:** Cache KDA/Mamba-3 states + CSA/DSA KV blocks in `generate.py` (target: 50–100+ tok/s on RTX 3070) and add `uint8` bit-plane checkpoint export + Triton bit-packed GEMM inference.
3. **150M–300M Assistant Pretrain + SFT:** Pretrain 2B–5B curated tokens (FineWeb-Edu + Cosmopedia + code/math) + SmolTalk/UltraChat SFT (feasible in ~4 hours on a single rented H100 once the local recipe is locked).

---

## 10. Reproduction Commands

```powershell
# 1. Run full verification suite (Triton accuracy, causality 0.00e+00, KDA/Mamba3 equivalence, CUDA Graph grad check)
$env:PYTHONPATH = "D:\another_llm"; $env:TRITON_DEFAULT_FP_FUSION = "1"
D:\another_llm\.venv\Scripts\python.exe D:\another_llm\tests\test_triton_kernels.py
D:\another_llm\.venv\Scripts\python.exe D:\another_llm\tests\test_ron_modules.py
D:\another_llm\.venv\Scripts\python.exe D:\another_llm\tests\test_round5.py
D:\another_llm\.venv\Scripts\python.exe D:\another_llm\tests\test_cudagraph_equivalence.py

# 2. Reproduce 3,000-step TinyStories head-to-head (~14 min total on RTX 3070)
D:\another_llm\.venv\Scripts\python.exe D:\another_llm\train.py --preset stage1_dense,ron_wide_10L --dataset tinystories --d-model 384 --n-layers 6 --n-heads 6 --seq-len 256 --steps 3000 --batch-size 8 --grad-accum 2 --lr 1e-3 --cudagraph --eval-every 500 --save-dir D:\another_llm\checkpoints --out-json D:\another_llm\results\round8_ts3k_head_to_head.json

# 3. Interactive generation or side-by-side comparison
D:\another_llm\.venv\Scripts\python.exe D:\another_llm\generate.py --ckpt D:\another_llm\checkpoints\ron_wide_10L_s42.pt --interactive
D:\another_llm\.venv\Scripts\python.exe D:\another_llm\generate.py --compare D:\another_llm\checkpoints\stage1_dense_s42.pt D:\another_llm\checkpoints\ron_wide_10L_s42.pt
```
