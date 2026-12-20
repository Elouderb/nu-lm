# RON: Recursive Operator Network (`RON-v5.6`)

**RON** is an end-to-end research language-model stack exploring what happens when you replace the standard `Attention → Dense FFN + AdamW + BPE` recipe with structured algebraic operators across the entire pipeline:

- **Architecture (`RON-v5.6`, `ron_v56_hex6d`):** a coupled **Post-Transformer `120U`** block arranged in **2× looped Mid-CSA Hex-6 macro-blocks** (`[MLA → GDA → KDA → CSA → KDA → KDA] × 2`, 67% `O(1)` recurrent), paired with a **4-Algebra sub-bit Mixture-of-Algebras** FFN (`0.313 BPW`), **Φ_q hyperoperation** composition gates, **5D 1-launch nilpotent causal macro-depth (`causal_nilp8`)**, and **Engram** hashed n-gram memory.
- **Optimizer (`RGOANSOptimizer v2.6`):** hybrid `64×64` / `32×32` block-Kronecker Newton-Schulz with Momentum-Gram, `m=4` Simplex-Gram, and BF16 stochastic rounding (`4.27 B/p`).
- **Tokenizer (`RON-Hankel-V3`):** space-cured Hankel/CCA singular-value vocabulary exported to a linear-time Rust DFA `Unigram` Viterbi engine (`V = 49,152`, atomic digits, pure 4-space indentation, native `<|think|>` / tool tags).

> **Status:** active research code — not a released pretrained model. Every experiment reported here ran on a single 8 GB consumer GPU (RTX 3070) at 3M–66M parameters and up to 30M tokens (250M for an older RON-v2 run). Flagship `d=1792` (`541.4M`) presets and `8× H100` launch scripts exist in [`scripts/`](scripts/) and are ready for cloud validation, not yet trained. See [Limitations](#limitations) and [Negative & Null Results](#5-negative-and-null-results).  
> **Visual overview:** open [`ron_v55_architecture.html`](ron_v55_architecture.html) in any browser for an interactive, novelty-filtered diagram of the full stack.

---

## Contents

- [Novel Components & Baseline Tradeoffs](#novel-components--baseline-tradeoffs)
- [The Mixture-of-Algebras Approach](#the-mixture-of-algebras-approach)
- [RON-v5.6 Architecture Overview](#ron-v56-architecture-overview)
- [Ties to the Companion `operator_theory` Papers](#ties-to-the-companion-operator_theory-papers)
- [Experimental Results](#experimental-results)
- [Limitations](#limitations)
- [Repository Layout](#repository-layout)
- [Quickstart](#quickstart)
- [Data, Credits, Citation & License](#data-credits-citation--license)

---

## Novel Components & Baseline Tradeoffs

Seven components in this repository depart substantially from standard LLM stacks. Below is how each compares to its standard counterpart — including where it still pays a cost.

| Novel Component | Standard Baseline | Measured Gain | Honest Tradeoff / Caveat | Source |
|---|---|---|---|---|
| **Mid-CSA Hex-6 Macro-Loops** (`[MLA→GDA→KDA→CSA→KDA→KDA] × 2`) | Full attention / `Quad-Triad (3×4)` | **−8.9 PPL**, **−0.024 Mean BPB**, **−0.055 Math BPB**, better 320-tok `CopyGain` (`−0.113` vs `−0.126`), **−50% KV cache** (`1.75` vs `3.50 KB/t` @ `d=1792`, **~14× vs GQA / ~56× vs MHA**) | Slightly more non-FFN params (`+2.9M` @ `d=512`); at `T ≤ 2K`, recurrent chunk solves are still slower per token than barebones Flash SDPA | [`ron_v55_macro_loop_5way.json`](results/ron_v55_macro_loop_5way.json), [`ron_v55_hex6_flip_duel.json`](results/ron_v55_hex6_flip_duel.json) |
| **4-Algebra Sub-Bit Quartet + `120U` Coupled Block** (`0.313 BPW`) | Dense BF16 SwiGLU / BitNet-1.58 | Beats BitNet-1.58 (4.94 MB) at half the FFN RAM (2.45 MB: `5.594` vs `5.624`); 4 bridged algebras beat 4× homo-quaternion (`−0.015` nats); `120U` coupling adds `−0.006` nats; `51.9 MB` FFN @ `d=1792` | Embeddings + mixers stay in BF16 and dominate deployed MB (`567 MB` total @ `d=1792`); more kernel launches per block than dense SwiGLU (~8–10× slower than barebones 8L Llama on short-context training) | [`round42`](results/round42_dense_moo_d512_summary.json), [`round49`](results/round49_d512_championship_summary.json), [`round52`](results/round52_ffn_width_screen_summary.json) |
| **Geodesic Delta Attention (`GDA`) + Steerable `Weyl-MLA`** | Usual KDA / GQA | `GDA` integrates `SO(2)` rotation + decay + delta erasure *jointly* in one `4×4` Van Loan matrix exponential (`1.19e-6` ODE parity, 100% vs 3.2% protected-key recall); `Weyl-MLA` cuts GQA KV cache `4×` via `0.198-BPW` ternary up-proj with external `q_input` steering | `GDA` alone loses variable reassignment to KDA (13.8% vs 100%) — which is why Hex-6 pairs 1 GDA with 3 KDAs; `Weyl-MLA` applies RoPE after up-projection so K/V cannot be absorbed into Q during decode | [`ron/gda.py`](ron/gda.py), [`round33b`](results/round33b_synthetic_memory_summary.json), [`round39`](results/round39_quat_mla_lcsp2_d512_summary.json) |
| **5D 1-Launch Nilpotent Macro-Depth (`causal_nilp8`)** | Plain residual stream / `causal_kgram` | Exact `(I − Q(K))⁻¹ H` depth resolvent across 8 stages in 1 Triton launch (`4.44×` vs cuSOLVER); routes 56–64% weight across earlier multi-hop stages; beats stacking Octonion-SwiGLU on top (`6.162` vs `6.170`) | Fixed 8-stage kernel (taps every `effective_layers // 8` ticks); adds a small overhead (~269K params @ `d=512`) | [`ron/five_d_integration.py`](ron/five_d_integration.py), [`rgoa_v55_stack_verify.json`](results/rgoa_v55_stack_verify.json) |
| **Fused Triton Fwd+Bwd + Analytical `GDA/KDA` Bwd + Tier-1 Stack** | Eager PyTorch / `O(T²)` masked CSA | Native-GQA `O(T(W+N_c))` Flash `MultiResCSA` (**25.1×** faster, `8K`-ready), 1-launch affine scans (**2.7×**), per-step CUDA-Graphed cached ternary expansion (`0.00e+00` parity), native BF16 params + FP32 master sync in `RGOA-NS`, chunked `lm_head + CE` (no `[B,T,V]` logits spike), register-clean `Phi_q` residual + fused stream scale, vectorized `_foreach_zero_`, and BF16-Tensor-Core analytical-backward `KDA`/`GDA`: **`2,808 → 3,954 tok/s` (+41.0%)** on `RON-v5.6` with **`4,432 MB`** peak reserved VRAM (`−1.27 GB` on RTX 3070) | Still needs fused C++/CUDA or CUDA-Graph decode kernels to translate the `567 MB` footprint into peak batch-1 inference tok/s | [`ron/triton_mixer_kernels.py`](ron/triton_mixer_kernels.py), [`ron/triton_ternary_basis.py`](ron/triton_ternary_basis.py), [`ron/triton_res_kernel.py`](ron/triton_res_kernel.py), [`tests/rgoa/test_triton_v55_fusions.py`](tests/rgoa/test_triton_v55_fusions.py) |
| **`RGOANSOptimizer v2.6`** (`--optimizer rgoa_ns`) | Fused AdamW (`8.0 B/p`) / Muon (`6.9 B/p`) | **`4.27 B/p` (−47% optimizer RAM)**; beats AdamW by **−116.1 PPL** on `RON-v5.5` CUDA Graph (`−103.8` @ equal wall-clock) and beats **both** AdamW (`−153 PPL`) and Muon (`−162 PPL`, `2.19×` faster) @ equal wall-clock on dense Transformers | Extra Kronecker NS step every 16 steps; uses automatic `32×32` fallback on dims not divisible by 64 (e.g., `v5_h_herm=672`) | [`optimizers/rgoa/rgoa_ns.py`](optimizers/rgoa/rgoa_ns.py), [`rgoa_ron_v55_cudagraph_duel.json`](results/rgoa_ron_v55_cudagraph_duel.json), [`rgoa_v26_horizon.json`](results/rgoa_v26_horizon.json) |
| **Space-Cured `RON-Hankel-V3` Tokenizer** (`V = 49,152`) | `SmolLM2` Rust BPE (`V = 49,152`) | **−0.036 Mean BPB** on full-stack 63M duel (**−0.047** OOD Python, **−0.031** Math/LaTeX, **−0.073** ChatML/`<\|think\|>`), **+5.4%** faster Rust encode (`9.78` vs `9.28 MB/s`), **+42%** OOD Python Engram 3-gram hit rate | Slightly fewer bytes/token on English prose (`4.25` vs `4.59 B/t`, ~7% more tokens for pure English), trading raw English token compression for cleaner code/math/Engram structure | [`ron/hankel_rust_export.py`](ron/hankel_rust_export.py), [`full_stack_prod_tokenizer_duel.json`](results/full_stack_prod_tokenizer_duel.json) |

---

## The Mixture-of-Algebras Approach

Standard Mixture-of-Experts (MoE) scales capacity by replicating the **same** dense SwiGLU matrix architecture across many experts. RON takes an orthogonal approach — a **Mixture-of-Algebras (MoA)** — where a single block composes **four structurally distinct algebraic operators** inside one iso-memory budget:

### 1. Structured Sub-Bit Ternary Operators (`0.099–0.396 BPW`)
In [`ron/heisenberg.py`](ron/heisenberg.py) (`StructuredTernaryLinear`), each $2N \times 2N$ weight block is parameterized as a sparse ternary linear combination over a **fixed algebraic basis** $\{M_j\}_{j=1}^K$:

$$A = \sum_{j=1}^{K} c_j M_j, \qquad c_j \in \{-1, 0, +1\}$$

trained with a Straight-Through Estimator (STE) and learned per-visit input/output scales. The dense $2N \times 2N$ matrix is never stored; our coalesced Triton kernel ([`ron/triton_ternary_basis.py`](ron/triton_ternary_basis.py)) projects activations directly through the algebraic basis. This gives an ideal storage cost of $K\log_2(3)/(4N^2)$ bits per weight: **`0.198 BPW`** for Weyl ($N=4, K=8$) and **`0.396 BPW`** for 4D algebras ($N=2, K=4$). At `d=1792`, `1.39B` nominal FFN weights compress to **`51.9 MB` (`0.313` total BPW)**.

### 2. Why Four Complementary Algebras Instead of One
Each algebra in the quartet supplies a different geometric inductive bias — corresponding to **Quantum Phase-Space** plus all **three Cartan real forms of $\mathrm{SL}(2, \mathbb{C})$**:

| Stage | Algebra | Basis / Signature | BPW | Geometric Role in the Block |
|---|---|---|---:|---|
| **1. Broadcast** | **Weyl–Heisenberg + Block-DFT** | Shift/clock $W_{a,b} = X^a Z^b$ ($H_4$) + zero-param dual-domain DFT gate | `0.198` | Wide (`2×`) frequency/phase-space feature expansion |
| **2A. Cartan Complement** | **Hermitian Pauli + $\Phi_q$** | Realified $\{I, \sigma_x, \sigma_y, \sigma_z\}$ (all symmetric, eigenvalues $\pm 1$) | `0.396` | Symmetric feature gating + **steers sequence-mixer queries** via $B_{mf}^\top$ |
| **2B. Compact Elliptic** | **Hamilton Quaternion $\mathrm{SU}(2)$** | $\mathbb{H}$ ($i^2=j^2=k^2=-1$; 1 sym + 3 skew) | `0.396` | Norm-preserving 4D orthogonal rotations on mixer-coupled states |
| **3. Hyperbolic Readout** | **Split-Quaternion $\mathrm{SL}(2, \mathbb{R})$** | $\mathbb{H}' \cong M_2(\mathbb{R})$ ($i^2=-1, j^2=k^2=+1$) | `0.396` | Indefinite-metric Lorentzian boosts & sharp contrast readout |

Controlled iso-MB ablations confirm that heterogeneity matters: bridging these four algebras beats a matched 4× homogeneous quaternion bank (`5.5705` vs `5.5859` CE in Round 42) and beats full-rank BitNet-1.58 at half the FFN memory (`5.5938` vs `5.6239` CE).

### 3. Canonical $O(8)$ Intertwiners, `120U` Adjoint Coupling & $\Phi_q$ Composition
Simply adding outputs from incompatible algebras (e.g., frequency-domain Weyl features and hyperbolic Split-Quaternion features) causes representation clash. RON resolves this in three steps:

1. **Dynamic $O(8)$ Intertwiner Bridges (`ron/dynamic_bridge.py`):** Between every algebra boundary sits a token-conditioned convex mixture of five fixed $8\times 8$ orthogonal matrices (orthogonality `9.18e-17` in FP64):
   $$\{I,\; J_{\text{cartan}}\;(\text{Herm}\leftrightarrow\text{Quat}),\; F_{\text{dft}},\; F_{\text{inv}}\;(\text{Phase}\leftrightarrow\text{Real}),\; W_{\text{wick}}\;(\text{Elliptic}\leftrightarrow\text{Hyperbolic})\}$$
   In trained models, the router actively suppresses the identity $I$ down to `1.6%–9.0%`, preferring $W_{\text{wick}}$ and $J_{\text{cartan}} / F_{\text{dft}}$ depending on the boundary.
2. **Connectome-Derived `120U` Reciprocal Coupling (`ron/gauge_attention.py`, `ron/pfc_clique.py`):** Modeled on the hyper-enriched *C. elegans* `120U` motif (`A ↔ B → C`, $z = +35.1$) and macaque PFC laminar reciprocity ($\text{SLN}(u\!\to\!v) + \text{SLN}(v\!\to\!u) \approx 1.0055$), the Hermitian expert and the Sequence Mixer exchange states through an exact adjoint bridge pair $(2s B_{mf},\; 2(1-s) B_{mf}^\top)$: **the algebra steers what the mixer attends to**, and the mixer transports context directly into the Quaternion/Hermitian core.
3. **$\Phi_q$ Hyperoperation Composition (`ron/phi_q.py`, `ron/residual_gates.py`):** Rather than only summing the five block streams `[z_w, m_1, f_2, z_q, z_sq]`, per-token soft-routed streams are folded via Construction A $\Phi_q$ gates that smoothly interpolate between additive (`q → 0`) and signed multiplicative (`q → 1`) updates.

---

## RON-v5.6 Architecture Overview

The promoted architecture (`ron_v56_hex6d_512` / `ron_v56_hex6d_1792`) arranges 12 physical `PostTransformer120UQuadBlock` layers into **2 looped Mid-CSA Hex-6 macro-blocks** (`R = 2` → **24 effective layers**, scaling naturally to `4 × 6 × 2 = 48` effective layers at 24 physical blocks):

```text
raw UTF-8 ──► RON-Hankel-V3 Rust DFA (V=49,152) ──► tied BF16 embedding ──► h
    └──► Engram store: hashed 2-gram + 3-gram tables ──► shared proj ──► engram_raw

for macro_loop g in 0..1:                  # 2 Hex-6 groups: blocks [0..5], [6..11]
    for visit v in 0..R-1:                 # R=2 in training (12 physical -> 24 effective)
        for i in [6g .. 6g+5]:             # Pattern: [MLA, GDA, KDA, CSA, KDA, KDA]
            h = PostTransformer120UQuadBlock_i(h, visit=v, engram_raw)
            if executed_ticks % 3 == 0:    # 8 evenly spaced trajectory taps (ticks 3,6,...,24)
                traj.append(h)             # + causal boundary condensation
h = NilpotentDepth8Condenser(traj)         # 1-launch Triton Y = (I - Q(K))^{-1} H
logits = tied_lm_head(RMSNorm(h))
```

Inside each `PostTransformer120UQuadBlock` (`ron/gauge_attention.py`):

```text
if i even: h += EngramGate(h, engram_raw)
x   = RMSNorm(h)
z_w = WeylDFT(x)                                         # 1. Phase-space broadcast (0.198 BPW)
x0  = RMSNorm(x + a0 · B_entry z_w)                      #    Fused 8x8 O(8) bridge
f1  = HermPhiQ(x0)                                       # 2A. Hermitian Pauli + Φ_q gate
x_q = RMSNorm(x0 + a1 · 2(1-s) · B_mfᵀ f1)               #    Reverse adjoint steers mixer
m1  = Mixer_i(x0, q_input=x_q)   if pos==0 (Weyl-MLA)    #    Mixer: MLA / GDA / KDA / Flash MRes-CSA
      Mixer_i(x_q)               otherwise               #    (exact 0.00e+00 GDA/KDA chunk recompute)
m   = 2s · B_mf m1                                       #    Forward adjoint back to algebras
z_q = Quat(RMSNorm(x + a2·m + a3·2s'·B_hq f1))           # 2B. Hamilton Quaternion SU(2)
f2  = HermPhiQ(RMSNorm(x + ½a4·m + a4(1-s')·B_hqᵀ z_q))  #    Reciprocal Hermitian pass
z_s = SplitQuat(RMSNorm(x + a5·B_exit ½(f2 + z_q)))      # 3. Split-Quaternion SL(2,R) readout
y   = fold_Φq(softmax(router(x) + visit_bias[v]), [z_w, m1, f2, z_q, z_s])
return PhiQHyperopResidual(h, y)                         # 4-root Halley-exp Triton residual
```

**Why Mid-CSA Hex-6 (`[MLA, GDA, KDA, CSA, KDA, KDA]`)?**
- **67% `O(1)` latent recurrent state (`2 GDA + 6 KDA`)** cuts linear KV cache in half vs. `Quad-Triad` (`1.75` vs `3.50 KB/tok` @ `d=1792`, `~224 MB` @ 128K context).
- Placing `Weyl-MLA` at position `0` and `Flash MRes-CSA` at position `3` spaces attention anchors evenly every 3 blocks (no token traverses more than 2 recurrent blocks without direct attention/sparse-attention access).
- Putting `GDA` immediately after `Weyl-MLA` lets continuous-time `SO(2)` rotational dynamics evolve freshly retrieved global features before `KDA` indexes them.

**Optional promoted variants in [`train.py`](train.py):** `ron_v56_hex6c_{512,1792}` (4-GDA co-champion `[MLA, GDA, KDA, CSA, GDA, KDA]`), `ron_v55_post120u_{512,1792}` (`Quad-Triad`), and `octonion_swiglu` / `--v5-octonion-gate` (1-launch 8D Hurwitz Octonion-SwiGLU for dense Transformers and non-depth RON-v5; intentionally kept off inside `causal_nilp8` after stack verification).

---

## Ties to the Companion `operator_theory` Papers

The algebraic primitives in this repository are GPU implementations and empirical tests of constructions developed and formally verified (Lean 4 + Mathlib, zero `sorry` / zero custom axioms) in the companion repository [**`operator_theory`**](https://github.com/Elouderb/operator_theory):

| Companion Paper (`operator_theory`) | Mathematical Construction | Implementation in `nu-lm` | Empirical Status |
|---|---|---|---|
| **Paper 1** — *A Lambert-W deformation of the hyperoperation ladder* (`paper/`) & **Paper 3** — *Rank as a variable* (`paper3/`) | Construction A: $\Phi_q(x) = (1-q)x + q\ln x$, continuous add$\leftrightarrow$multiply deformation $A_q, M_q$ with closed-form Lambert-W inverse | [`ron/phi_q.py`](ron/phi_q.py), [`ron/residual_gates.py`](ron/residual_gates.py), [`ron/triton_res_kernel.py`](ron/triton_res_kernel.py) (4-root Halley-exp fwd+bwd) | **Promoted (Prod):** beats 4-param smooth-PReLU 3/3 seeds (`−0.0395` nats, R2b) and drives all RON-v5/v5.6 stream & residual folds |
| **Paper 4** — *Ambient structures & the elliptic pencil* (`paper4/`) & **Paper 7** — *Below rank zero & $(s,u,q)$ surface* (`paper7/`) | Dequantized $\boxplus$ semimodule, 3-regime elliptic $\Phi_{\text{ell}}(x) = \ln x + \alpha x - \beta/x$, and rank-conditioned geometry | [`ron/elliptic_boxplus.py`](ron/elliptic_boxplus.py) (composition ablations); geometry motivating `optimizers/rgoa/` | **Ablated (Null):** $\boxplus$ and $\Phi_{\text{ell}}$ did not beat $\Phi_q$ in R45/R47; rank-conditioned curvature inspired `RGOA-NS` |
| **Paper 8** — *The 5D Elliptic Master Space and Non-Commutative, Hypercomplex, and Operator Ranks* (`paper8/`) | Finite Weyl–Heisenberg operators, hypercomplex division/split algebras ($\mathbb{H}, \mathbb{H}', \mathbb{O}$), and non-commutative operator interpolation | [`ron/heisenberg.py`](ron/heisenberg.py), [`ron/hetero_moe.py`](ron/hetero_moe.py), [`ron/dynamic_bridge.py`](ron/dynamic_bridge.py), [`ron/complex_ffn.py`](ron/complex_ffn.py) | **Promoted (Prod):** core 4-Algebra Quartet (`0.313 BPW`) + canonical $O(8)$ intertwiners + optional fused 8D Octonion-SwiGLU |
| **Paper 12** — *Universal Function Encodings, Boolean Circuits & Complexity* (`paper12/`) & **Paper 13** — *Higher-Order 5D/7D Jet Self-Encodings & Operator Collapse* (`paper13/`) | Certified strictly lower-triangular nilpotent resolvents $(I - Q(K))^{-1}$ on the 5D Master Space (`TRI-37/38`), polynomial Boolean interactions, and reversible logic | [`ron/five_d_integration.py`](ron/five_d_integration.py), [`ron/triton_5d_kernels.py`](ron/triton_5d_kernels.py), [`ron/logic_gates.py`](ron/logic_gates.py), [`ron/operator_mola.py`](ron/operator_mola.py) | **Promoted (Prod):** 1-launch 5D `causal_nilp8` macro-depth resolvent; Fredkin triadic router kept for Phase-3 `Operator-MoLA v2` |

Proofs, referee reports, and Lean 4 formalizations live in [`operator_theory`](https://github.com/Elouderb/operator_theory); this repository holds only the PyTorch/Triton kernels and empirical benchmarks.

---

## Experimental Results

**Common setup unless noted:** single NVIDIA RTX 3070 (8 GB), BF16 autocast, seed 42. Because CE/PPL cannot be compared across different tokenizers, cross-tokenizer evaluations report exact **Bits-Per-Byte (BPB)** over identical raw UTF-8 held-out documents (`Edu_Val`, `OOD_Python`, `Math_LaTeX`, `ChatML_Think`).

### 1. 30M-Token Evolution & Llama-Style Baselines

**A. Same-Tokenizer Head-to-Head vs. Plain BF16 Llamas (Round 50, `edu_35m_smollm2`, `SmolLM2` vocab, AdamW, `Det65k`):**  
Source: [`results/round50_30m_duel_summary.json`](results/round50_30m_duel_summary.json).

| Model (`d=512`, `30.00M` non-overlapping tok) | Params | Deployed MB | FFN MB | CE @ 3.28M | @ 10M | @ 20M | **@ 30M (PPL)** | Train tok/s | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama 8L (BF16, GQA, SwiGLU) | `49.55M` | `94.52` | `34.50` | `5.7981` | `5.1533` | `4.6757` | **`4.4734`** (`87.65`) | `33,119` | `15.1m` |
| Llama 24L (BF16, GQA, SwiGLU) | `95.97M` | `183.05` | `99.00` | `5.9762` | `5.2872` | `4.7824` | **`4.5715`** (`96.69`) | `12,811` | `39.0m` |
| RON-v5 (`12→24`, `1.0×` FFN, AdamW) | `51.49M` | `76.90` | `2.48` | `5.5106` | `4.9524` | `4.5852` | **`4.4362`** (`84.45`) | `2,557` | `195.5m` |
| RON-v5.5 (`12→24`, `2.0×` FFN, `kgram`, `RGOA v2.5`) | `63.18M` | `83.24` | `4.30` | `5.4280` | `4.8684` | `4.4821` | **`4.3241`** (`75.50`) | `2,098` | `238.4m` |

**B. Full-Stack `RON-v5` → `RON-v5.5` → `RON-v5.6` Exact Cross-Tokenizer BPB Showdown (`30.00M` tok on exact same `edu_35m` raw bytes):**  
Sources: [`results/ron_30m_evolution_bpb_duel.json`](results/ron_30m_evolution_bpb_duel.json), [`results/ron_v56_30m_edu_hv3_summary.json`](results/ron_v56_30m_edu_hv3_summary.json).

| 30M-Token Checkpoint | Mean BPB | Edu_Val | OOD_Python | Math_LaTeX | ChatML_Think | 320-Tok CopyGain | Wall (3070) | KV @ `d=1792` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RON-v5`** (Round 50, `SmolLM2`, `84.45 PPL`) | `2.1517` | `1.2669` | `2.0263` | `2.6697` | `2.6437` | `−0.1687` | `195.5m` | `3.50 KB/t` |
| **`RON-v5.5`** (`RGOA v2.5`, `SmolLM2`, `75.50 PPL`) | `2.0467` | `1.2345` | `1.8831` | `2.4846` | `2.5844` | `+0.1819` | `238.4m` | `3.50 KB/t` |
| **`RON-v5.6` Full Stack** (`Hex6D + nilp8 + RGOA v2.6 + HV3`) | **`1.9183`** | **`1.1958`** | **`1.7538`** | **`2.4232`** | **`2.3006`** | **`+0.2949`** | **`178.0m`** | **`1.75 KB/t`** |
| **Gain `v5.5 → v5.6`** | **`−0.1284`** | **`−0.0387`** | **`−0.1293`** | **`−0.0614`** | **`−0.2838`** | **`+0.1130`** | **−60.4m** | **−50% KV** |

*Takeaway:* `RON-v5.6` achieved `1.3560` est. `Det65k` Val BPB by **20M tokens** — matching `RON-v5.5`'s entire 30M finish (`1.3562`) in 33% fewer tokens (`~63.9` SmolLM2-eq. PPL at 30M), while cutting wall-clock by a full hour (`2,808 tok/s` sustained) and raising 320-token in-context copy recall (`+0.295 nats`) at half the KV cache. Note that on pure short-context training speed, the barebones 8L Llama is still ~10× faster per token in this PyTorch/Triton implementation.

### 2. 9-Arm Macro-Loop Topology Duel (`Stage-1 Common Pile`, `1.64M` tok)

All arms use `d=512`, 12 physical → 24 effective layers, `causal_nilp8`, `Engram`, `RGOA-NS v2.6`, and `ron_hankel_v3`.  
Sources: [`results/ron_v55_macro_loop_5way.json`](results/ron_v55_macro_loop_5way.json), [`results/ron_v55_hex6_flip_duel.json`](results/ron_v55_hex6_flip_duel.json).

| Arm (`R=2`) | Repeating Pattern | Stage-1 ValCE (PPL) | Mean BPB | OOD_Py | Math_LaTeX | CopyGain | KV @ `1792` |
|---|---|---:|---:|---:|---:|---:|---:|
| `QuadTriad_3x4` *(v5.5 baseline)* | `4× [M, K/G, C]` | `5.5720` (`263.0`) | `2.7788` | `2.9290` | `3.1131` | `−0.1256` | `3.50 KB/t` |
| `Quad4_MGKC` *(`4×3`, 50% rec)* | `3× [M, G, K, C]` | `5.5488` (`256.9`) | `2.7649` | `2.9312` | `3.0999` | **`−0.0998`** | `2.62 KB/t` |
| `Hex6A_MGKGKC` *(end CSA)* | `2× [M, G, K, G, K, C]` | `5.5496` (`257.1`) | `2.7705` | `2.9334` | `3.1081` | `−0.1361` | `1.75 KB/t` |
| `Hex6B_MGKKKC` *(end CSA)* | `2× [M, G, K, K, K, C]` | `5.5388` (`254.4`) | `2.7779` | `2.9226` | `3.0974` | `−0.1439` | `1.75 KB/t` |
| `Hex6C_MGKCGK` *(mid CSA, 4 GDA)* | `2× [M, G, K, C, G, K]` | `5.5386` (`254.3`) | **`2.7517`** | `2.9096` | `3.0649` | `−0.1059` | `1.75 KB/t` |
| `Hex6C_Flip_MKGCKG` *(KDA-first)* | `2× [M, K, G, C, K, G]` | `5.5422` (`255.2`) | `2.7530` | `2.9086` | `3.0594` | `−0.1298` | `1.75 KB/t` |
| **`Hex6D_MGKCKK`** *(promoted)* | **`2× [M, G, K, C, K, K]`** | **`5.5377` (`254.1`)** | `2.7544` | `2.9086` | **`3.0578`** | `−0.1125` | **`1.75 KB/t`** |
| `Hex6D_Flip_MKGCKK` *(KDA-first)* | `2× [M, K, G, C, K, K]` | `5.5529` (`258.0`) | **`2.7517`** | **`2.9083`** | `3.0962` | `−0.1329` | `1.75 KB/t` |

### 3. Optimizer & Tokenizer Duels

- **`RGOANSOptimizer v2.6` vs. AdamW & Muon:**
  - On `63.7M` `RON-v5.5` (`--cudagraph`, [`rgoa_ron_v55_cudagraph_duel.json`](results/rgoa_ron_v55_cudagraph_duel.json)): beats fused AdamW by **−116.1 PPL** per step (`−103.8 PPL` @ equal wall-clock) and `RGOA-NS v2.5` by **−17.4 PPL**, saving `226 MB` optimizer state (`4.27` vs `8.00 B/p`).
  - On `transformer_6L` (`4.10M` tok, [`rgoa_v26_horizon.json`](results/rgoa_v26_horizon.json)): hits `280.9 PPL` at `2.19×` the speed of Muon TF32 (`4.28` vs `6.91 B/p`), beating **both** AdamW (`−153.1 PPL`) and Muon (`−161.8 PPL`) at equal wall-clock (`62.8s`).
- **`RON-Hankel-V3` vs. `SmolLM2` (`63.1M` `RON-v5.5` + `RGOA-NS v2.6`, `1.84M` tok, [`full_stack_prod_tokenizer_duel.json`](results/full_stack_prod_tokenizer_duel.json)):**
  - `RON-Hankel-V3`: **`2.7173` Mean BPB** (`Edu 1.6455`, **`OOD_Py 2.6648`**, **`Math 3.3294`**, **`ChatML 3.2297`**) at **`3,360 tok/s`**.
  - `SmolLM2`: `2.7534` Mean BPB (`Edu 1.6395`, `OOD_Py 2.7113`, `Math 3.3602`, `ChatML 3.3029`) at `3,184 tok/s`.

### 4. Selected Ablation & Connectome Milestones

- **`d=512` Ablation Ladder (Rounds 24–52, `3.28M` tok, `Det65k`):** BitNet-1.58 `5.6239` → Weyl `N=8` (`0.099 BPW`, `1.22 MB`) `5.6105` → Quat + Weyl-MLA `5.5973` → 4× Homo-Quat `5.5859` → 4-Algebra Bridge Cascade `5.5705` → `RON-v5` `120U` `1.0×` `5.5642` → `2.0×` Asym `5.5443` ([`round34`](results/round34_quad3_bitnet_ctrl_summary.json)–[`round52`](results/round52_ffn_width_screen_summary.json)).
- **Connectome Triad Census ([`connectome/`](connectome/)):** *C. elegans* `120U` (`552` vs `83.1` null, $z=+35.12$); macaque PFC reciprocal laminar sum $\text{SLN}(u\!\to\!v) + \text{SLN}(v\!\to\!u) = 1.0055 \pm 0.2305$ (`77` pairs). Rate-model dynamical fits did *not* distinguish real from degree-matched null motifs ($R^2 = 0.356$ vs $0.369$), so motifs are used strictly as **topology templates**.
- Earlier Rounds 1–20 (including 3-seed $\Phi_q$ proof `R2b` and the 250M-token `ron_v2_assistant` run `R13`) are detailed in [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md).

### 5. Negative and Null Results

- **Stacking Octonion-SwiGLU onto `causal_nilp8`:** hurt slightly (`6.1702` vs `6.1620` CE, [`rgoa_v55_stack_verify.json`](results/rgoa_v55_stack_verify.json)), so `v5_octonion_gate` stays `False` in `causal_nilp8` presets.
- **Optimizer ablations that failed:** tile-RMS `POLAR_MODE` (`7.25` ValCE) and `inv_fourth=True` (`6.503` vs `6.419`) were removed/disabled.
- **Loop expansion `R=2 → 4` after 30M tokens:** zero disruption (`0.0`), but negligible gain (`4.4311` vs `4.4313` control, [`round50`](results/round50_30m_duel_summary.json)).
- **Algorithmic reasoning probe (Round 51):** null — at `d=256` / 2,000 steps none of the models learned S₅, VAR, or ARITH beyond baseline, and 12L Llama led on BOOL ([`round51`](results/round51_reasoning_duel_summary.json)).
- **Composition & topology ablations that lost:** $\boxplus$ and $\Phi_{\text{ell}}$ vs $\Phi_q$ (R45/R47); 5-algebra / PFC `300`-clique / per-token dynamic programs vs `120U` (R41/R46/R47); Gauge-Lorentz split-metric attention & Cartan-adjoint GDA-v2 (R48); triadic-logic bridge controller (`+0.074` nats, R43); `Operator-MoLA` during pretraining (`+0.036` nats, R19 — reserved strictly for frozen-base post-training); sub-bit RON vs dense BF16 on TinyStories (`2.070` vs `1.873`, R8).

---

## Limitations

- **Scale:** Largest models trained here are ~66M params (30M tokens) and ~100M params (250M tokens on older RON-v2). Whether the `v5.6` gains hold at `541M` / `100B` tokens is unverified until cloud training runs.
- **Seeds & Baselines:** Most ablations are single-seed (`seed=42`); several micro-gaps (`0.005–0.02` nats) sit near single-seed noise. Round-50 Llama baselines shared RON's LR without per-model LR sweeps.
- **Short-Context Training Speed & Decode Runtime:** At `T ≤ 2K`, RON still trains slower per token than a barebones dense Llama. Realizing the `567 MB` / `1.75 KB/t` inference advantage at batch=1 requires CUDA-Graph or C++/CUDA decode kernels (not naive eager Python).
- **Downstream Evals:** Standard zero-shot benchmarks (MMLU, ARC, GSM8K, HumanEval) have not yet been run at 30M scale.

---

## Repository Layout

```text
ron/                          Model, mixers, algebras, tokenizer, and Triton kernels
  model.py                    RONConfig / RONModel, macro_loop / quad_triad, honest_summary()
  gauge_attention.py          PostTransformer120UQuadBlock, SteerableWeylMLAMixer
  heisenberg.py               StructuredTernaryLinear (Weyl, Quat, Split-Quat, Herm)
  hetero_moe.py               4-Algebra Quartet expert heads
  dynamic_bridge.py           Canonical 8x8 O(8) intertwiner bridges
  pfc_clique.py               Adjoint gauge edge (SLN split) & PFC 300-clique ablations
  five_d_integration.py       5D NilpotentDepth8Condenser (causal_nilp8)
  phi_q.py, residual_gates.py Construction A Φ_q (Lambert-W inverse) & PhiQHyperopResidual
  gda.py, mixers.py           Geodesic Delta Attention (GDA), KDA (+ exact chunk recompute)
  compressed_attn.py          Weyl-MLA 4x KV compression
  rog_primitives.py           MultiResSlidingConvCSA
  engram.py                   Deterministic multi-hash 2-/3-gram Engram store
  hankel_rust_export.py       Space-Cured RON-Hankel-V3 -> Rust DFA Unigram exporter
  tokenizer.py                Unified tokenizer wrapper (ron_hankel_v3 / smollm2 / gpt2)
  cache.py                    Incremental hybrid KV + recurrent inference cache
  triton_*.py                 Fused Triton fwd+bwd kernels (mixer, ternary basis, res, 5D, GDA)
optimizers/rgoa/              RGOANSOptimizer v2.6 (64x64/32x32 Kronecker NS + Simplex-Gram + BF16-SR)
connectome/                   C. elegans & macaque PFC triad census, null models, rate-model fits
benchmarks/                   Round evaluation scripts & RGOA / macro-loop / 30M benchmark suites
results/                      Summary JSONs for all experiments (checkpoints are gitignored)
tests/                        Parity, causality, kernel, optimizer, and tokenizer tests
scripts/                      Tokenizer builder & 8x H100 100B launch scripts
train.py                      Production trainer & preset registry (get_preset)
prepare_curated.py            Bounded-RAM streaming uint16 dataset & SFT builder
generate.py, rl_grpo.py       Sampling REPL & critic-free GRPO RL script
ron_v55_architecture.html     Interactive full-stack architecture & novelty-tier blueprint
```

---

## Quickstart

**Environment.** Python 3.12, PyTorch with CUDA, and Triton (tested with PyTorch 2.11 + `triton-windows` 3.9 on CUDA 12.8).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch triton numpy tokenizers tiktoken requests scipy huggingface_hub pyarrow
export PYTHONPATH=$(pwd)
```

**1. Build the `RON-Hankel-V3` tokenizer (`V = 49,152`, local CPU ~9 min incl. HF streaming):**

```bash
python scripts/build_ron_hankel_tokenizer.py --vocab-size 49152
```

**2. Stream a local Stage-1 dataset into `uint16` memmaps:**

```bash
python prepare_curated.py --mode common_pile --stage 1 --tokenizer ron_hankel_v3 \
    --tokens 15000000 --val-tokens 1000000 --shard-tokens 0 --cleanup-cache \
    --out-dir data/stage1_pilot_hankel_v3
```

**3. Train `RON-v5.6` (`ron_v56_hex6d_512`) with `RGOA-NS v2.6` + CUDA Graphs:**

```bash
python train.py --preset ron_v56_hex6d_512 --data-dir data/stage1_pilot_hankel_v3 \
    --optimizer rgoa_ns --cudagraph --batch-size 2 --grad-accum 2 --seq-len 512 \
    --lr 1.5e-3 --schedule wsd --decay-frac 0.15 --steps 2400 \
    --save-every 600 --save-opt --save-dir checkpoints/v56_pilot
```

**4. Reproduce the 30M benchmark or run verification tests:**

```bash
python benchmarks/rgoa/run_ron_v56_30m.py --preset ron_v56_hex6d_512 --data-dir data/edu_35m_hankel_v3 --tag edu_hv3
python tests/test_ron_hankel_v3.py
python tests/rgoa/test_triton_v55_fusions.py
```

---

## Data, Credits, Citation & License

- **Data & credits:** Dataset sources, licenses, connectome attributions, and prior work are documented in [`docs/DATA_AND_CREDITS.md`](docs/DATA_AND_CREDITS.md). No raw datasets, tokenized shards, or checkpoints are committed.
- **Design notes:** Pre-experiment proposals and hypotheses live in [`docs/design/`](docs/design/).
- **License:** GNU General Public License v3.0 — see [`LICENSE`](LICENSE).

```bibtex
@misc{ron2026,
  title  = {RON: Recursive Operator Networks},
  author = {Ethan Louderback},
  year   = {2026},
  note   = {Research code},
  url    = {https://github.com/Elouderb/nu-lm}
}
```
