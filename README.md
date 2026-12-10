# RON: Recursive Operator Network

RON is a research language-model architecture. It replaces the dense FFN with sub-bit, structured-ternary experts, each built on a different small algebra (Weyl–Heisenberg, quaternion, split-quaternion, Hermitian/Pauli). Instead of adding expert outputs together, it combines them with a continuous add↔multiply hyperoperation, Φ_q, which comes from a Lambert-W deformation. The routing structure is taken from motifs that are over-represented in real connectomes (*C. elegans* and macaque prefrontal cortex). All experiments ran on a single 8 GB consumer GPU (RTX 3070). Models range from about 3M to 100M parameters and were trained on up to 250M tokens; most comparisons use 0.8M–30M tokens.

**Status:** research code. This is not a released or pretrained model. Most results are single-seed runs at small scale (see [Limitations](#limitations)).

---

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
  - [RON-v5 forward pass](#ron-v5-forward-pass)
  - [Component map](#component-map)
- [Results](#results)
  - [30M-token head-to-head against Llama-style baselines](#1-30m-token-head-to-head-against-llama-style-baselines-round-50)
  - [d=512 ablation ladder](#2-d512-ablation-ladder-800-steps-328m-tokens-rounds-2452)
  - [d=256 screens: multi-algebra MoE, bridges, connectome motifs](#3-d256-screens-multi-algebra-moe-bridges-connectome-motifs-rounds-4048)
  - [Algorithmic-reasoning probe](#4-algorithmic-reasoning-probe-round-51)
  - [Connectome motif analysis](#5-connectome-motif-analysis)
  - [Earlier generations (RON-v1/v2)](#6-earlier-generations-ron-v1v2-selected)
  - [Negative and null results](#7-negative-and-null-results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Quickstart](#quickstart)
- [Companion math repository](#companion-math-repository)
- [Data and credits](#data-and-credits) · [Design notes](#design-notes) · [Citation](#citation) · [License](#license)

---

## Highlights

Five mechanisms in this codebase depart from their standard counterparts in ways we think are worth a look. They are interesting whether or not they won on loss. The [Component map](#component-map) gives the status of each one.

### 1. KV-cache reduction

At d=512 (8 query heads, head_dim 64, 2 KV heads), each Weyl-MLA layer caches one 64-dimensional latent per token. The comparison is:

| Attention type | Values cached per token per layer | Ratio vs Weyl-MLA |
|---|---:|---:|
| Weyl-MLA latent | 64 | 1× |
| GQA, K and V | 2 × 2 × 64 = 256 | 4× |
| MHA, K and V | 2 × 8 × 64 = 1,024 | 16× |

These ratios come from the configuration, not from a measured memory profile.

The KV-cache path (`_mla_cached_attention` in [`ron/cache.py`](ron/cache.py)) stores only this latent, under the cache key `mla_c`. Only 4 of the 12 physical layers are KV-caching attention layers. The KDA and GDA layers keep a fixed-size recurrent state instead.

**Measured cost at d=512, 3.28M tokens:**

- Swapping BF16 GQA for Weyl-MLA moved Det65k CE from 5.5938 to 5.5973 ([`round31`](results/round31_ron_v4_d512_summary.json) vs [`round39`](results/round39_quat_mla_lcsp2_d512_summary.json)).
- Training throughput went from 3,855.7 to 4,009.4 tok/s over the same pair of runs.
- At d=256 the same swap cost +0.0155 nats: 6.4597 vs 6.4442 ([`round38a_compressed_attn_summary.json`](results/round38a_compressed_attn_summary.json)).

### 2. Weyl-MLA latent attention

`WeylMLAGQAMixer` is in [`ron/compressed_attn.py`](ron/compressed_attn.py), and `SteerableWeylMLAMixer` is in [`ron/gauge_attention.py`](ron/gauge_attention.py). As in DeepSeek MLA, K and V are reconstructed from one shared down-projected latent `c_t`. It differs from DeepSeek MLA in four ways:

1. **Ternary up-projections.** The latent→K and latent→V up-projections are 0.198-BPW structured ternary Weyl–Heisenberg maps (`StructuredTernaryLinear`, N=4, K=8), not dense matrices.
2. **Grouped heads.** The up-projection produces GQA-grouped KV heads (2 KV heads shared by 8 query heads), not one head per query.
3. **No absorption trick.** RoPE is applied to K after up-projection, and there is no decoupled RoPE key. As a result, the up-projection cannot be absorbed into the query, and decoding re-expands K and V from the cached latents at every step. We trade compute for a smaller cache.
4. **Query steering.** In RON-v5 the queries can come from a separate input (`q_input`): an algebraic expert's output steers what the layer attends to, while K and V still come from the residual stream.

### 3. Multi-resolution sliding-conv CSA

`MultiResSlidingConvCSA` is in [`ron/rog_primitives.py`](ron/rog_primitives.py). Each query attends, in **one softmax**, over:

- an exact local window of 16 tokens, with K and V enriched by zero-initialised causal depthwise convolutions (kernel sizes 2 and 4);
- causal strided-conv block summaries of the past, at strides 8 and 16, each with a learned per-head scale bias.

It differs from DeepSeek NSA-style compressed sparse attention and DSA in that there is **no top-k block selection and no lightning indexer**. Every compressed block is attended to, so the layer is fully differentiable. The earlier top-k CSA/DSA mixers are in [`ron/mixers.py`](ron/mixers.py). They had a zero-gradient bug in the hard top-k step that took auxiliary losses to fix ([`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) §9.2).

By design the attention cost is O(T·(16 + T/8 + T/16)). However, the current training implementation still computes masked T×T local logits, so that saving is not realized yet.

**Measured.** At d=256, it scored 6.4907 vs 6.5040 for a multi-scale sliding-conv pyramid arm ([`round29_rog_multiscale_summary.json`](results/round29_rog_multiscale_summary.json)).

### 4. Sub-bit FFN weights (down to ~0.1 bit per weight)

`StructuredTernaryLinear` in [`ron/heisenberg.py`](ron/heisenberg.py) writes each 2N×2N weight block as `Σ_j c_j M_j`. The coefficients `c_j ∈ {−1, 0, +1}` are trained with a straight-through estimator, and the `M_j` are a fixed algebraic basis. The weight matrix is never materialized. The ideal cost is `K·log₂3 / (4N²)` bits per weight, which gives 0.396 BPW (quaternion, N=2), 0.198 BPW (Weyl, N=4), and 0.099 BPW (Weyl, N=8). BPW counts FFN weights only. Embeddings and mixers stay in BF16 and dominate total model size (e.g. 76.90 MB deployed vs 2.48 MB of FFN in §1 of Results).

| Approach | FFN size | Result | Cost vs dense | Source |
|---|---|---|---|---|
| Weyl N=8 ternary FFN, d=512 | 0.0991 BPW, 1.22 MB | Det65k 5.6105, vs 5.6239 for BitNet-1.58 (4.94 MB) and 5.5938 for quaternion 0.396 BPW | Not measured: no dense-FFN arm in this ladder | [`round38b`](results/round38b_weyl_lcsp_d512_summary.json), [`round34`](results/round34_quad3_bitnet_ctrl_summary.json), [`round31`](results/round31_ron_v4_d512_summary.json) |
| Zero-multiply Walsh–Hadamard + reversible logic FFN, 500 steps | 0.17 BPW, 0.34 MB | Det65k 5.9608, vs 5.8155 for BitNet-1.58 and 6.2075 with no FFN; recovers 62.9% of BitNet's gain over no FFN | Not measured against a dense FFN | [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) §11.2 |
| LittleBit-style binary FFN with Φ_q LUT, TinyStories, 12.3M tokens | 0.81 BPW, 2.27 MB | 2.0695, vs 1.8725 for a dense BF16 transformer | +0.197 nats | [`round8_ts3k_head_to_head.json`](results/round8_ts3k_head_to_head.json) |
| Full-rank BitNet-1.58 ternary FFN, 29.5M tokens | 1.60 BPW, 3.16 MB | 4.5688, vs 4.5586 for the same model with a 31.50 MB BF16 FFN | +0.010 nats | [`round12`](results/round12_ron_v2_assistant_30m.json), [`round20`](results/round20_ron_v2_dense_30m.json) |

The 0.17-BPW row's JSON ([`round16_wh_logic_deep.json`](results/round16_wh_logic_deep.json)) stores a different validation metric (`val_ce` 6.056), so the Det65k values above are quoted from the report.

### 5. GDA: geodesic delta attention

`GDAMixer` is in [`ron/gda.py`](ron/gda.py), with fused kernels in [`ron/triton_gda_kernels.py`](ron/triton_gda_kernels.py). GDA treats the fast-weight memory `S` as a continuous-time ODE that combines two families of recurrent layer:

- **From KDA (gated delta rule):** the associative write `+η v kᵀ` and the error-correcting erase `−η k kᵀ`.
- **From Mamba-style state-space models:** a data-dependent step size Δ, an exponential decay γ, and a rotating state. Here the rotation is a learned skew-symmetric generator `a bᵀ − b aᵀ`, a real analogue of complex or rotary SSM states. It is not Mamba-3's trapezoidal discretization: GDA uses the exact exponential of the ODE.

In each step, η, γ, and Δ are per-head softplus outputs of the input. The readout is `y_t = S_t q_t`, followed by RMSNorm and a SiLU output gate.

```
dS/dt = S·(a bᵀ − b aᵀ − γ I − η k kᵀ) + η v kᵀ
S_t   = α_t (S_{t−1} + S_{t−1} Q_t W_t Q_tᵀ) + v_t k̃_tᵀ ,   y_t = S_t q_t
```

`Q_t` spans the rank-3 subspace {k, a, b}. `α_t`, `W_t`, and `k̃_t` come from a 4×4 Van Loan augmented matrix exponential over one step Δ. That single exponential gives both the transition and the φ₁ forcing integral, with no matrix inversion.

**What is new.** Rotation, decay, and delta-rule correction are exponentiated *jointly*, so their non-commutativity is kept. The split mode (`mode="split"`) is a control that applies the rotation and the delta step one after the other. Training runs chunk-parallel through an exact block-WY form; production uses `gda_chunk_size=32`.

**In RON-v5.** GDA is the position-1 mixer in triads 1 and 3 (layers 4 and 10). Triads 0 and 2 use KDA there. Variants are in [`ron/fc_gda.py`](ron/fc_gda.py) and [`ron/spectral_gda.py`](ron/spectral_gda.py).

**Measured (single seed):**

- **Mixer screen, d=256.** GDA alone was slightly worse than KDA: 6.4748 vs 6.4606. Alternating KDA and GDA tied KDA at 6.4607, and the SJ-GDA variant reached 6.4520 ([`round33a_fc_sj_hda_summary.json`](results/round33a_fc_sj_hda_summary.json)).
- **Synthetic probes, softmax-free.** GDA solved protected-key recall (100% vs 3.2% for KDA) but failed variable reassignment (13.8% vs 100%) ([`round33b_synthetic_memory_summary.json`](results/round33b_synthetic_memory_summary.json)).
- **S₄ composition.** The split mode beat KDA on final-step accuracy (10.4% vs 4.1%) ([`round28a_octonion_gda_summary.json`](results/round28a_octonion_gda_summary.json)).
- **d=512.** An all-GDA quad-triad scored 5.6083, and alternating KDA/GDA scored 5.5938 ([`round31_ron_v4_d512_summary.json`](results/round31_ron_v4_d512_summary.json)). Alternation is why both appear in production.

---

## Architecture

The current model is **RON-v5**, the "post-transformer 120U" stack: `block_type="post_transformer_120u"` in [`ron/model.py`](ron/model.py), with the block itself in `PostTransformer120UQuadBlock` ([`ron/gauge_attention.py`](ron/gauge_attention.py)). A standard transformer block runs attention and then an FFN. A RON-v5 block instead couples one sequence mixer and four algebraic FFN experts inside a single block. A per-token, per-visit soft router weights five output streams, and Φ_q hyperoperation gates fold those streams into the residual.

### RON-v5 forward pass

The model has 12 physical blocks arranged as 4 **triads**. Each triad is looped R=2 times (`loop_mode="quad_triad"`), which gives 24 effective layers. Every block conditions on its visit index `v` through a per-visit router bias and per-visit scales, so the second pass can compute something different from the first.

```
token ids ──► tied embedding (SmolLM2 vocab 49,152) ──► h
    └──► Engram store: hashed 2-gram + 3-gram tables ──► shared proj ──► engram_raw

for triad g in 0..3:                      # blocks 3g, 3g+1, 3g+2
    for visit v in 0..R-1:                # R=2 in training (12 → 24 effective layers)
        for block i in triad g:
            h = Block_i(h, v)
logits = tied_lm_head(RMSNorm(h))

Block_i(h, v):                             # PostTransformer120UQuadBlock
    if i even: h += EngramGate(h, engram_raw)
    x   = RMSNorm(h)
    w   = softmax(stage_router(x) + visit_bias[v])           # 5-way soft router
    z_w = WeylDFT(x)                                         # expert 1: phase-space broadcast
    x0  = RMSNorm(x + a0 · B_entry z_w)                      # dynamic 8x8 bridge
    f1  = HermPhiQ(x0)                                       # expert 2: Hermitian/Pauli + Φ_q gate
    (B_mf, s) = AdjointEdge(x)                               # bridge + SLN split s ∈ (0,1)
    x_q = RMSNorm(x0 + a1 · 2(1-s) · B_mfᵀ f1)               # reverse edge uses exact transpose
    m1  = Mixer_i(x0, query_from = x_q)  if i%3==0           # Weyl-MLA: expert steers the queries
          Mixer_i(x_q)                   otherwise           # KDA / GDA / MultiRes-CSA
    m   = 2s · B_mf m1                                       # forward edge back to the experts
    (B_hq, s') = AdjointEdge'(x)
    z_q = Quat(RMSNorm(x + a2·m + a3 · 2s' · B_hq f1))        # expert 3: quaternion
    f2  = HermPhiQ(RMSNorm(x + ½a4·m + a4(1-s') · B_hqᵀ z_q)) # expert 2 again (reciprocal pair)
    z_s = SplitQuat(RMSNorm(x + a5 · B_exit ½(f2 + z_q)))    # expert 4: split-quaternion readout
    y   = w0·z_w ⊕Φq w1·m1 ⊕Φq w2·f2 ⊕Φq w3·z_q ⊕Φq w4·z_s   # 4 Φ_q composition gates
    return PhiQHyperopResidual(h, y)
```

Sequence mixer by position (`i % 3`). In each triad: position 0 is Steerable Weyl-MLA, position 1 is KDA in triads 0 and 2 and GDA in triads 1 and 3, and position 2 is MultiRes sliding-conv CSA.

Each bridge `B` is a token-dependent convex mixture of five fixed 8×8 orthogonal matrices {I, J_cartan, F_dft, F_inv, W_wick}, applied blockwise across the hidden dimension. The exchange between the Herm+Φ_q expert and the mixer is a reciprocal pair: the forward edge uses `B`, the reverse edge uses `Bᵀ`, and the two are weighted by `s` and `1−s`. Two connectome observations motivated this design (see [Results §5](#5-connectome-motif-analysis)):

- the `120U` motif ("A ↔ B → C"), which is strongly over-represented in *C. elegans*;
- reciprocal SLN laminar weights in macaque PFC, where SLN(u→v) + SLN(v→u) ≈ 1.

At d=512 the reference configuration has 51.5M parameters (most of them in the embedding and the mixers), a 2.48 MB algebraic FFN in total, and a 4× smaller KV cache than GQA on the Weyl-MLA layers. The production preset `ron_v5_post120u_512` in [`train.py`](train.py) uses the wider "2.0× asymmetric" FFN from Round 52 (Weyl 2688 / Herm 672 / Quat 1344 / Split 1344). The 30M-token duel in Round 50 used the 1.0× widths (1344 / 672 / 672 / 672). A `d=1792` preset (`ron_v5_post120u_1792`) and multi-GPU launch scripts exist in [`scripts/`](scripts/), but no results from those configurations are reported here.

### Component map

**Status legend.** **Prod** means the component is in the RON-v5 production stack. **Earlier gen** means it was used by RON-v1 through v4 and was superseded. **Ablated** means it was tested and not adopted. **Exp.** means it is implemented and has had limited or no testing.

**Token mixers**

| Component | What it is | File | Status |
|---|---|---|---|
| Steerable Weyl-MLA | K and V share one RMS-normed latent (`kv_latent_dim=64`), up-projected by 0.198-BPW Weyl ternary maps. Queries can come from a separate steering input. | [`ron/gauge_attention.py`](ron/gauge_attention.py), [`ron/compressed_attn.py`](ron/compressed_attn.py) | Prod (pos 0) |
| KDA (Kimi-style delta attention) | Chunked WY gated delta rule with a short causal conv | [`ron/mixers.py`](ron/mixers.py) | Prod (pos 1, triads 0/2) |
| GDA (geodesic delta attention) | Delta rule with a rotational term, using a Van Loan matrix exponential on a rank-3 subspace | [`ron/gda.py`](ron/gda.py) | Prod (pos 1, triads 1/3) |
| MultiRes sliding-conv CSA | Exact W=16 local attention plus a strided-conv KV pyramid (strides 8, 16) | [`ron/rog_primitives.py`](ron/rog_primitives.py) | Prod (pos 2) |
| FC-GDA / SJ-GDA / HDA, Spectral GDA | Hyperoperation-integrated and spectral variants of GDA | [`ron/fc_gda.py`](ron/fc_gda.py), [`ron/spectral_gda.py`](ron/spectral_gda.py) | Ablated (R33, R35) |
| Heisenberg GQA / CSA, HAA | Weyl-operator-transformed queries and keys | [`ron/heisenberg_attn.py`](ron/heisenberg_attn.py), [`ron/heisenberg.py`](ron/heisenberg.py) | Ablated (R36–R37) |
| Gauge-Lorentz attention, Cartan-adjoint GDA-v2, bridged mixer cascade | Per-token O(8) transport of Q/K with split-metric heads | [`ron/gauge_attention.py`](ron/gauge_attention.py) | Ablated (R48) |
| Mamba-3-style SSD, DSA, compressed sparse attention, hybrid combiners | Earlier heterogeneous mixer spine | [`ron/mixers.py`](ron/mixers.py) | Earlier gen (R1–R20) |

**FFNs and experts** (structured ternary: `A = Σ_j c_j M_j`, with `c_j ∈ {−1, 0, +1}` over a fixed algebraic basis `M_j`; [`ron/heisenberg.py`](ron/heisenberg.py) `StructuredTernaryLinear`)

| Component | What it is | File | Status |
|---|---|---|---|
| Weyl+DFT expert | Finite Heisenberg–Weyl basis (N=4, K=8, 0.198 BPW) with block-DFT dual-domain gating | [`ron/hetero_moe.py`](ron/hetero_moe.py) | Prod |
| Hermitian+Φ_q expert | Realified Pauli basis {I, σx, σy, σz} (0.396 BPW) with a Φ_q gate | [`ron/hetero_moe.py`](ron/hetero_moe.py) | Prod |
| Quaternion expert | Hamilton basis (0.396 BPW) with SwiGLU | [`ron/hetero_moe.py`](ron/hetero_moe.py), [`ron/complex_ffn.py`](ron/complex_ffn.py) | Prod |
| Split-quaternion expert | M₂(ℝ) basis (0.396 BPW) with SwiGLU | [`ron/hetero_moe.py`](ron/hetero_moe.py) | Prod |
| Complex / dual / split-complex / octonion FFNs | Other geometric ternary algebras | [`ron/complex_ffn.py`](ron/complex_ffn.py) | Ablated (R26–R28) |
| QSP / QnSP FFNs, LCSP commutator FFNs | Quaternionic signal processing and learned-commutator (BCH) gates | [`ron/qsp_ffn.py`](ron/qsp_ffn.py), [`ron/lcsp.py`](ron/lcsp.py) | Ablated (R35–R39) |
| Walsh–Hadamard / reversible Φ_q logic FFNs | Zero-multiply Hadamard-spline and Fredkin-reversible triadic logic | [`ron/algebraic_ffn.py`](ron/algebraic_ffn.py), [`ron/logic_gates.py`](ron/logic_gates.py) | Earlier gen / Ablated |
| Operator-MoLA v2 | BF16 Lie-shift adapter experts with a triadic router, meant for post-training over a frozen base | [`ron/operator_mola.py`](ron/operator_mola.py) | Exp. (hurt pretraining in R19 and R25) |
| Sub-bit binary operators | LittleBit-style, Kronecker, and shared-primitive-bank linears | [`ron/operators.py`](ron/operators.py) | Earlier gen |

**Multi-algebra MoE and connectome-derived routing**

| Component | What it is | File | Status |
|---|---|---|---|
| Hetero-MoO | Dense, soft-routed mixture of different algebraic experts, composed by sum or by Φ_q | [`ron/hetero_moe.py`](ron/hetero_moe.py) | Superseded by the v5 block |
| Canonical 8×8 bridges | {I, J_cartan, F_dft, F_inv, W_wick} intertwiners, mixed per token | [`ron/dynamic_bridge.py`](ron/dynamic_bridge.py) | Prod |
| Sequential / dynamic-program bridge FFNs | Cascade of algebras joined by bridges, or a per-token choice of algebra order | [`ron/dynamic_bridge.py`](ron/dynamic_bridge.py) | Ablated (R41–R43) |
| Adjoint gauge edge (SLN split) | Bridge `B` forward and `Bᵀ` reverse, weighted `s` / `1−s` | [`ron/pfc_clique.py`](ron/pfc_clique.py) | Prod |
| `120U` reciprocal cascade, temporal motif bridges | *C. elegans* motif rendered as an FFN, plus causal integrator/differentiator bridges | [`ron/motif_bridge.py`](ron/motif_bridge.py) | Superseded by the v5 block (R44, R49) |
| PFC `300`-clique FFN | Complete 3-clique over the Herm/Quat/Split experts, with an optional zero-trace A₂ projection | [`ron/pfc_clique.py`](ron/pfc_clique.py), [`ron/grand_synthesis.py`](ron/grand_synthesis.py) | Ablated (R46–R47) |
| Connectome analysis | Triad census, degree-preserving nulls, rate-model operator fitting | [`connectome/`](connectome/) | Analysis tooling |

**Activations, composition, residuals, memory, quantization**

| Component | What it is | File | Status |
|---|---|---|---|
| Φ_q (Construction A) | `Φ_q(x) = (1−q)x + q·ln x`. The inverse is a Lambert-W expression, computed with a Halley solver and implicit-diff backward; a frozen LUT variant is also included. | [`ron/phi_q.py`](ron/phi_q.py) | Prod |
| `PhiQHyperopResidual` | Residual and composition gate that interpolates between additive and signed multiplicative updates | [`ron/residual_gates.py`](ron/residual_gates.py) | Prod |
| Dequantized ⊞ (boxplus) semimodule; 3-regime elliptic Φ_ell | Alternative composition operators: `u ⊞ v`; `ln x + αx − β/x` | [`ron/elliptic_boxplus.py`](ron/elliptic_boxplus.py) | Ablated (R45, R47) |
| Engram memory | Deterministic multi-hash 2-/3-gram tables with lean per-layer gates (even layers) | [`ron/engram.py`](ron/engram.py) | Prod |
| Ternary STE quantization | Structured ternary (0.099–0.396 BPW) and BitNet-b1.58-style full-rank ternary | [`ron/heisenberg.py`](ron/heisenberg.py), [`ron/operators.py`](ron/operators.py) | Prod / Earlier gen |
| Looping with visit conditioning | Synchronous block-group repeats; R can be expanded from 2 to 4 after training | [`ron/model.py`](ron/model.py) | Prod |
| Inference cache | Incremental KV cache plus recurrent state, shared across loop visits | [`ron/cache.py`](ron/cache.py) | Prod (parity-tested) |
| Triton kernels | Fused algebraic prep/out, bridge+add+RMSNorm, GDA Van Loan, Φ_q residual | [`ron/triton_*.py`](ron/) | Prod |

---

## Results

**Common setup (unless a section says otherwise).**

- **Hardware:** one RTX 3070 (8 GB), BF16 autocast.
- **Optimizer:** AdamW (β = 0.9, 0.95), cosine LR schedule.
- **Seed:** 42 for every run.
- **Metric:** validation cross-entropy in nats per token (lower is better). "Det65k" means a deterministic evaluation over the first 128 × 512 = 65,536 validation tokens.
- **Data (Rounds 24–52):** `edu_35m_smollm2`, a 35M-token training and 2M-token validation split built by `prepare_curated.py --mode pretrain --tokenizer smollm2`, with SmolLM2 vocabulary 49,152.
- **Comparability:** CE values from runs with different tokenizers or datasets cannot be compared with each other.

### 1. 30M-token head-to-head against Llama-style baselines (Round 50)

**Setup.**

- **Training:** a single pass over 30.00M non-overlapping tokens: seq 512, 4,096 tokens per step, 7,324 steps, LR 1e-3 with 100-step warmup and cosine decay to 0.1×. All arms used the same LR, and it was not tuned per arm.
- **Baselines:** plain BF16 Llama-style models (RMSNorm, RoPE, GQA 8/4 heads, SwiGLU) at d=512 with 8 or 24 layers.
- **RON-v5:** d=512, 12 physical blocks looped to 24 effective layers, 1.0× FFN widths.

Source: [`results/round50_30m_duel_summary.json`](results/round50_30m_duel_summary.json).

| Model | Params | Deployed MB | FFN MB | CE @ 3.28M tok | @ 10M | @ 20M | **@ 30M (PPL)** | Train tok/s | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama, 8L | 49.55M | 94.52 | 34.5 | 5.7981 | 5.1533 | 4.6757 | **4.4734** (87.65) | 33,118.6 | 15.1 min |
| Llama, 24L | 95.97M | 183.05 | 99.0 | 5.9762 | 5.2872 | 4.7824 | **4.5715** (96.69) | 12,811.1 | 39.0 min |
| RON-v5 (12→24) | 51.49M | 76.90 | 2.48 | 5.5106 | 4.9524 | 4.5852 | **4.4362** (84.45) | 2,557.0 | 195.5 min |

*Tok/s note:* the RON arm above already used the fused Triton kernels. Later kernel work reached 3,114.2 tok/s on the same 1.0× FFN configuration. With wider FFNs it reached 2,799.0 tok/s (1.5×) and 2,645.2 tok/s (2.0×) ([`round52_ffn_width_screen_summary.json`](results/round52_ffn_width_screen_summary.json)). The 1.0× figure is still about 10.6× below the 8-layer Llama.

**What this shows.**

- At 30M tokens, RON-v5 is 0.037 nats below the 8-layer Llama with a similar parameter count (49.55M vs 51.49M).
- The gap shrinks as training continues: −0.288 nats at 3.28M tokens, −0.201 at 10M, −0.091 at 20M, −0.037 at 30M. An earlier mixer study (Round 10a, [§6](#6-earlier-generations-ron-v1v2-selected)) followed the same pattern: an early lead fell to parity by 30M tokens. We therefore make no claim about larger token budgets.
- RON-v5 trains about **13× slower** than the 8-layer Llama in this implementation (2,557 vs 33,119 tok/s).
- The 24-layer Llama scored below the 8-layer one at this budget and LR. It is probably under-trained or mistuned, so it is a weak upper reference.

**Loop depth at test time.** Same checkpoint, varying the number of passes R:

- R=1 (12 effective layers): CE 4.845. R=2: 4.4362.
- Expanding R from 2 to 4 and fine-tuning for 250 more steps (1.02M fresh tokens) gives R=4 CE 4.4311. A matched R=2 control trained on the same tokens reaches 4.4313.
- The expansion itself causes zero disruption (`disruption = 0.0`), but the extra depth gains a negligible 0.0002 nats over the control.

Source: the `r_sweep` and `r2_to_r4` fields of the same JSON; script [`benchmarks/eval_round50b_r2_to_r4.py`](benchmarks/eval_round50b_r2_to_r4.py).

### 2. d=512 ablation ladder (800 steps, 3.28M tokens, Rounds 24–52)

**Setup.** All arms are d=512 with 12 physical blocks looped to 24 effective layers, Det65k CE, and seed 42. This ladder contains **no dense-transformer arm**; the external baseline is in §1. Each row cites the summary JSON it was taken from.

| Round | Model | Params | Deployed MB | FFN MB | Det65k CE | R=1 CE | Source |
|---|---|---:|---:|---:|---:|---:|---|
| R24 | RON-v3: twin loop + BitNet-1.58 FFN | 65.46M | 82.28 | – | 5.6469 | – | [`round24_loops_summary.json`](results/round24_loops_summary.json) |
| R34 | Quad-triad mixers + BitNet-1.58 FFN | 63.72M | 78.97 | 4.94 | 5.6239 | 5.7344 | [`round34_quad3_bitnet_ctrl_summary.json`](results/round34_quad3_bitnet_ctrl_summary.json) |
| R38B | Quad-triad + Weyl N=8 FFN (0.099 BPW) | 45.03M | 75.25 | 1.22 | 5.6105 | – | [`round38b_weyl_lcsp_d512_summary.json`](results/round38b_weyl_lcsp_d512_summary.json) |
| R39 | RON-v4: quaternion FFN + Weyl-MLA | 50.87M | 75.73 | 2.45 | 5.5973 | – | [`round39_quat_mla_lcsp2_d512_summary.json`](results/round39_quat_mla_lcsp2_d512_summary.json) |
| R31 | RON-v4: quaternion FFN + BF16 GQA | 51.26M | 76.48 | 2.45 | 5.5938 | – | [`round31_ron_v4_d512_summary.json`](results/round31_ron_v4_d512_summary.json) |
| R42 | Homogeneous 4× quaternion + Φ_q (control) | 51.55M | 77.03 | 2.51 | 5.5859 | – | [`round42_dense_moo_d512_summary.json`](results/round42_dense_moo_d512_summary.json) |
| R43 | 4-algebra bridge + triadic-logic controller | 51.58M | 77.08 | 2.50 | 5.6448 | 5.7335 | [`round43_triadic_bridge_d512_summary.json`](results/round43_triadic_bridge_d512_summary.json) |
| R42 | 4-algebra sequential bridge cascade | 51.64M | 77.20 | 2.50 | 5.5705 | – | [`round42_dense_moo_d512_summary.json`](results/round42_dense_moo_d512_summary.json) |
| R49 | `120U` reciprocal-pair FFN | 51.67M | 77.26 | 2.50 | 5.5758 | 5.6644 | [`round49_d512_championship_summary.json`](results/round49_d512_championship_summary.json) |
| R49 | Cascade + temporal motif bridges | 51.72M | 77.35 | 2.50 | 5.5748 | 5.6597 | [`round49_d512_championship_summary.json`](results/round49_d512_championship_summary.json) |
| R49 | **RON-v5 block, 1.0× FFN** | 51.50M | 76.92 | 2.50 | **5.5642** | 5.6287 | [`round49_d512_championship_summary.json`](results/round49_d512_championship_summary.json) |
| R52 | RON-v5, 1.5× uniform FFN | 57.71M | 78.12 | 3.69 | 5.5592 | 5.6300 | [`round52_ffn_width_screen_summary.json`](results/round52_ffn_width_screen_summary.json) |
| R52 | **RON-v5, 2.0× asymmetric FFN** | 60.81M | 78.73 | 4.30 | **5.5443** | 5.6221 | [`round52_ffn_width_screen_summary.json`](results/round52_ffn_width_screen_summary.json) |

**What the ladder suggests, at this single scale and seed.**

- Low-BPW algebraic FFNs (2.45 MB) beat the BitNet-1.58 FFN baseline (4.94 MB): 5.5938 vs 5.6239.
- Mixing four algebras through bridges beats a matched homogeneous quaternion bank by 0.015 nats (5.5705 vs 5.5859).
- Coupling the mixer into the expert loop (RON-v5) adds another 0.006 nats.
- The differences between the top arms are 0.005–0.02 nats from single-seed runs.

### 3. d=256 screens: multi-algebra MoE, bridges, connectome motifs (Rounds 40–48)

**Setup.** These are quick screens: d=256, 6 layers, 400 steps × 4 × 512 tokens (0.82M tokens), LR 1.5e-3, validation CE over 64 × 512 tokens, seed 42, about 19.5M params, and a 0.645 MB FFN in every arm (equal FFN size). For a sense of scale, an earlier d=256 run with three seeds had a seed-to-seed standard deviation of about 0.016–0.020 nats ([`round2b_3seed_phiq.json`](results/round2b_3seed_phiq.json); different setup). **Most gaps below are within that range.**

| Round | Arm | Val CE | Source |
|---|---|---:|---|
| R40 | Control: 4× quaternion heads + soft router | 6.4388 | [`round40_hetero_moo_summary.json`](results/round40_hetero_moo_summary.json) |
| R40 | 4 different algebras, soft-routed | 6.4338 | 〃 |
| R40 | 4 different algebras, Φ_q composition | 6.4246 | 〃 |
| R40 | Algebras varied by depth instead of width | 6.4568 | 〃 |
| R41 | Control: 4× quaternion + Φ_q | 6.4202 | [`round41_dynamic_bridge_summary.json`](results/round41_dynamic_bridge_summary.json) |
| R41 | Parallel bank + dynamic bridges | 6.4297 | 〃 |
| R41 | Sequential bridge cascade | 6.4200 | 〃 |
| R41 | Per-token dynamic algebra program | 6.4423 | 〃 |
| R44 | Control: plain learned causal conv bridges | 6.4326 | [`round44_motif_and_logic_summary.json`](results/round44_motif_and_logic_summary.json) |
| R44 | Temporal motif bridges (integrator / I1-FFL differentiator) | 6.4105 | 〃 |
| R44 | `120U` reciprocal pair (*C. elegans* motif) | **6.4087** | 〃 |
| R44 | Continuous triadic logic stage (0.485 MB FFN) | 6.4202 | 〃 |
| R45 | `120U` + temporal bridges, Φ_q composition | 6.4283 | [`round45_elliptic_boxplus_summary.json`](results/round45_elliptic_boxplus_summary.json) |
| R45 | Same, ⊞ (boxplus) composition | 6.4321 | 〃 |
| R45 | Same, 3-regime elliptic Φ_ell composition | 6.4263 | 〃 |
| R45 | Same, sub-bit logic entry | 6.4469 | 〃 |
| R46 | PFC `300`-clique, adjoint edges | 6.4222 | [`round46_pfc_clique300_summary.json`](results/round46_pfc_clique300_summary.json) |
| R46 | PFC `300`-clique + zero-trace A₂ projection | 6.4193 | 〃 |
| R47 | `120U` clean hybrid | 6.4107 | [`round47_grand_synthesis_summary.json`](results/round47_grand_synthesis_summary.json) |
| R47 | All 5 algebras (adds triadic logic) | 6.4292 | 〃 |
| R47 | All 5 algebras + Gauss–Seidel `300`-clique | 6.4295 | 〃 |
| R47 | All 5 algebras + elliptic Φ_ell | 6.4421 | 〃 |
| R48 | Gauge-Lorentz split-metric attention | 6.4352 | [`round48_post_transformer_summary.json`](results/round48_post_transformer_summary.json) |
| R48 | Bridged mixer cascade (KDA → Weyl-MLA) | 6.4425 | 〃 |
| R48 | Cartan-adjoint GDA-v2 | 6.4318 | 〃 |
| R48 | Post-transformer `120U` block | 6.4136 | 〃 |
| R48B | Post-transformer `120U`, clean KDA mixer | 6.4095 | [`round48b_post_transformer_clean_summary.json`](results/round48b_post_transformer_clean_summary.json) |
| R48B | Post-transformer `120U`, GDA-v2 mixer | 6.4265 | 〃 |

**Patterns seen at this scale.**

- Heterogeneous algebras with Φ_q composition did slightly better than a matched homogeneous bank.
- The *C. elegans*-derived `120U` reciprocal pair and the temporal motif bridges beat a plain-conv control by about 0.02 nats.
- Stacking more components onto the best arm (all five algebras, cliques, elliptic composition) consistently made results **worse**.
- The arms that carried forward to d=512 (§2) were picked from these screens.

### 4. Algorithmic-reasoning probe (Round 51)

**Setup.**

- **Tasks:** four procedurally generated tasks with ID and OOD lengths: S₅ composition, register-program execution, Boolean/MUX circuits, and modular arithmetic.
- **Data:** vocabulary of 128 tokens, loss on the answer token only.
- **Training:** 2,000 steps, batch 32, LR 1.5e-3, seed 42.
- **Metric:** accuracy, in %.

Source: [`results/round51_reasoning_duel_summary.json`](results/round51_reasoning_duel_summary.json).

| Model | Params | S5 ID/OOD | VAR ID/OOD | BOOL ID/OOD | ARITH ID/OOD | ID avg | OOD avg | Wall |
|---|---:|---|---|---|---|---:|---:|---:|
| Llama 6L (d=256) | 4.16M | 18.75 / 17.97 | 13.67 / 20.70 | 53.12 / 51.95 | 5.08 / 4.69 | 22.66 | 23.83 | 76 s |
| Llama 12L (d=256) | 8.30M | 18.75 / 17.97 | 13.67 / 20.70 | 66.41 / 60.94 | 5.08 / 4.69 | 25.98 | 26.07 | 139 s |
| RON-v5 6→12 (d=256) | 3.29M | 19.14 / 17.97 | 14.84 / 20.70 | 62.89 / 59.38 | 5.47 / 4.69 | 25.59 | 25.68 | 1,566 s |

**Result: null.**

- On S₅, VAR, and ARITH, the two Llamas score identically and the scores barely move over training. In other words, none of the three models learned those tasks beyond a constant-prediction level in this budget.
- Only BOOL separates the models, and there the 12-layer Llama is ahead of RON-v5.
- Running the trained RON with R=3 at test time gives ID/OOD averages of 25.88 / 25.88.

### 5. Connectome motif analysis

**Method.** A 13-class directed triad census on each real network, compared with 100 degree-preserving (Maslov–Sneppen) null graphs, with BH-FDR correction. With 100 nulls, the smallest empirical p-value possible is 0.0198, and the significant motifs below sit at that floor.

Sources: [`results/connectome_celegans_m1_m2.json`](results/connectome_celegans_m1_m2.json), [`results/connectome_macaque_pfc_m5.json`](results/connectome_macaque_pfc_m5.json).

| Network | Motif | Real count | Null mean | Fold | z |
|---|---|---:|---:|---:|---:|
| *C. elegans* chemical synapses (279 neurons, 2,194 edges) | `120U` regulating mutual pair | 552 | 83.06 | 6.646 | 35.12 |
| 〃 | `300` complete 3-clique | 48 | 1.36 | 35.294 | 35.08 |
| 〃 | `120D` regulated mutual pair | 385 | 100.33 | 3.837 | 19.30 |
| Macaque cortex, 89 areas (FLN ≥ 0.005, 645 edges) | `300` | 69 | 1.20 | 57.5 | 49.20 |
| Macaque frontal/PFC, 34 areas (FLN ≥ 0.005, 251 edges) | `300` | 38 | 5.13 | 7.407 | 12.85 |
| 〃 | `120U` | 17 | 29.72 | 0.572 | −2.28 |

**Macaque PFC laminar reciprocity.** The mean of SLN(u→v) + SLN(v→u) is 1.0537 ± 0.1822 (51 reciprocal pairs, FLN ≥ 0.005) and 1.0055 ± 0.2305 (77 pairs, FLN ≥ 0.001). This near-complementarity is what the `s / 1−s` split on the adjoint edges is modeled on.

**Caveat (null).** We also fitted rate-model dynamical operators to real and degree-matched null motifs. They classify the same way: for example, `030T` comes out 100% "integrator" for both, with held-out R² of 0.356 for real motifs and 0.369 for null motifs. So the motifs are used here only as **topology templates**; the fits do not show that the real motifs carry distinct dynamics.

### 6. Earlier generations (RON-v1/v2, selected)

Different datasets and tokenizers from §1–§4, so these CE values are not comparable with those sections. All runs are seed 42 except R2b.

| Round | Setting | Result | Source |
|---|---|---|---|
| R2b | WikiText-2, d=256, 6L, 3.28M tok, 3 seeds: Φ_q activation vs 4-param smooth-PReLU | 4.7491 ± 0.0203 vs 4.7886 ± 0.0161. Paired Δ = −0.0395 ± 0.0057 (3/3 seeds) | [`round2b_3seed_phiq.json`](results/round2b_3seed_phiq.json) |
| R8 | TinyStories, 12.3M tok: dense BF16 transformer (57.09 MB) vs `ron_wide_10L` (0.81-BPW FFN, 55.26 MB) | **Dense wins**: 1.8725 vs 2.0695 | [`round8_ts3k_head_to_head.json`](results/round8_ts3k_head_to_head.json) |
| R10a | FineWeb-Edu/Cosmopedia mix (GPT-2 tok), d=512 8L, 29.5M tok: SDPA vs 4-mixer spine | 4.5737 vs 4.5807 (early lead disappeared) | [`round10a_30m_mixer_proof.json`](results/round10a_30m_mixer_proof.json) |
| R10b | Same data, FFN only varied: dense / BitNet-1.58 / low-rank binary Φ_q / +LoRA | 4.5955 / 4.6647 / 4.8334 / 4.8629 | [`round10b_stageB_30m_ffn_showdown.json`](results/round10b_stageB_30m_ffn_showdown.json) |
| R12/R20 | Same data, 29.5M tok: `ron_v2_assistant` (3.16 MB ternary FFN, 78.14 MB) vs dense SDPA transformer (96.63 MB) vs same spine with dense FFN | 4.5688 vs 4.5737 vs 4.5586 | [`round12_ron_v2_assistant_30m.json`](results/round12_ron_v2_assistant_30m.json), [`round20_ron_v2_dense_30m.json`](results/round20_ron_v2_dense_30m.json) |
| R13 | `ron_v2_assistant`, 250M tok (FineWeb-Edu/Cosmopedia/code), WSD schedule. No matched baseline. | Final val CE 3.4895 | [`round13_ron_v2_250m.json`](results/round13_ron_v2_250m.json) |

A longer narrative of Rounds 1–20, including kernel speedups and long-context audits, is in [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md).

### 7. Negative and null results

These were tried and did not help, or were inconclusive:

- **Loop depth beyond R=2:** expanding to R=4 after training matched a same-token R=2 control to within 0.0002 nats (§1).
- **Reasoning probe:** no advantage on the procedural tasks, and most tasks went unlearned by every model (§4).
- **Throughput:** RON-v5 trains about 13× slower than a same-size Llama with the current kernels (§1).
- **Composition operators:** the ⊞ (boxplus) and 3-regime elliptic Φ_ell operators did not beat Φ_q (R45, R47).
- **More components:** the all-five-algebras stacks, the PFC `300`-clique, and per-token dynamic algebra programs all did worse than the simpler `120U` pair (R41, R46, R47).
- **Mixers:** gauge-transported and split-metric attention, Cartan-adjoint GDA-v2, and bridged mixer cascades lost to plain mixers (R48). A triadic-logic bridge controller cost +0.074 nats at d=512 (R43).
- **Operator-MoLA adapters:** worse during pretraining: +0.0356 nats at 29.5M tokens (R19, [`round19_mola2_unified_30m.json`](results/round19_mola2_unified_30m.json)) and no gain in loop fine-tuning (R25, [`round25_mola_loops_summary.json`](results/round25_mola_loops_summary.json)).
- **Low-rank binary FFNs:** lost clearly to full-rank ternary at about 1.6 BPW (R10b).
- **Dense still wins sometimes:** a dense BF16 transformer beat the sub-bit RON on TinyStories (R8).
- **Connectome dynamics:** real motifs could not be distinguished from null motifs at the level of fitted dynamics (§5).

---

## Limitations

- **Scale.** The largest model trained is about 100M parameters, and the largest token count is 250M, for an older RON-v2 run with no matched baseline. The flagship comparison uses 51M parameters and 30M tokens.
- **Seeds.** Almost all results are single-seed (seed 42), and many gaps are 0.005–0.02 nats, comparable to the seed variance we measured.
- **Baselines.** The Llama baselines used the same LR as RON, without tuning. The 800-step ladders compare RON variants with each other only.
- **Speed.** RON-v5 is much slower than a plain transformer per token in this implementation.
- **No downstream evaluation.** No standard benchmarks (e.g. HellaSwag, MMLU) have been run on RON-v5.

---

## Repository layout

```
ron/                    Model code
  model.py              RONConfig / RONModel: all presets' building blocks, looping, honest size accounting
  gauge_attention.py    RON-v5 block (PostTransformer120UQuadBlock), Steerable Weyl-MLA, gauge attention variants
  hetero_moe.py         Algebraic expert heads (Weyl+DFT, Hermitian+Φ_q, quaternion, split-quaternion), Hetero-MoO
  dynamic_bridge.py     Canonical 8x8 bridges and bridged-composition FFNs
  motif_bridge.py       120U reciprocal cascade, temporal motif bridges, triadic logic stage
  pfc_clique.py         Adjoint gauge edge (SLN split), PFC 300-clique FFN
  grand_synthesis.py    Five-algebra synthesis FFNs (ablations)
  elliptic_boxplus.py   ⊞ semimodule and elliptic Φ_ell composition (ablations)
  phi_q.py              Construction A Φ_q, Lambert-W inverse, LUT variant
  residual_gates.py     Φ_q hyperoperation residual / composition gates
  mixers.py, gda.py, compressed_attn.py, rog_primitives.py, ...   Sequence mixers
  engram.py             Hashed n-gram memory
  cache.py              Incremental inference cache
  triton_*.py           Fused Triton kernels
connectome/             Connectome ingestion, triad census + null models, rate-model operator fitting
benchmarks/             One script per experiment round (eval_roundNN_*.py) + analysis/profiling
results/                Summary JSON for every round (checkpoints are not committed)
tests/                  Causality, parity, kernel-accuracy, and production-preset tests
docs/design/            Design notes behind individual components
docs/DATA_AND_CREDITS.md
scripts/                Multi-GPU launch scripts for d=1792 presets (not run for any reported result)
train.py                Trainer and preset registry (get_preset)
prepare_curated.py      Dataset download + tokenization to uint16 memmaps
generate.py             Sampling / chat REPL from saved checkpoints
rl_grpo.py              Critic-free GRPO with verifiable rewards (experimental, no reported results)
EXPERIMENT_REPORT.md    Narrative report for Rounds 1–20
architecture_spec.md, recursive_operator_llm.md   Original concept documents
ron_architecture.html   Visual architecture overview
```

---

## Quickstart

**Environment.** Python 3.12, PyTorch with CUDA, and Triton. Results were produced with PyTorch 2.11 and `triton-windows` 3.9 on CUDA 12.8. Other imports are `numpy`, `tiktoken`, `requests`, `scipy`, `huggingface_hub`, and `pyarrow`. There is **no `requirements.txt` yet**. The Triton kernels fall back to PyTorch on CPU tensors, but training and the GPU tests assume an NVIDIA GPU.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch triton numpy tiktoken requests scipy huggingface_hub pyarrow   # use triton-windows on Windows
export PYTHONPATH=$(pwd)
```

**Data.** The data-prep script writes `train.bin`, `val.bin`, and `meta.json` to `--out-dir`:

```bash
# ~35M train / 2M val tokens of the FineWeb-Edu / Cosmopedia / code mix, SmolLM2 tokenizer
python prepare_curated.py --mode pretrain --tokenizer smollm2 --tokens 35000000 --val-tokens 2000000 --out-dir data/edu_35m_smollm2
```

**Train.** `--preset` selects a configuration from `get_preset` in `train.py`. The flags below exist in `train.py`'s argument parser:

```bash
python train.py --preset ron_v5_post120u_512 --data-dir data/edu_35m_smollm2 \
    --seq-len 512 --steps 800 --batch-size 1 --grad-accum 8 --lr 1e-3 \
    --cudagraph --eval-every 200 --save-dir checkpoints --out-json results/my_run.json
```

Other useful flags: `--schedule {cosine,wsd}`, `--seeds 42,43,44`, `--grad-ckpt`, `--resume`, `--compile`, and `--tokenizer {gpt2,smollm2}`. Run `python train.py --help` for the full list.

**Round scripts.** Each `benchmarks/eval_roundNN_*.py` script reproduces one round. They currently hardcode their data and output paths at the top of the file, so edit those before running. Run them as modules from the repo root, for example `python -m benchmarks.eval_round49_d512_championship`.

**Generate.**

```bash
python generate.py --ckpt checkpoints/<run>.pt --interactive
python generate.py --ckpt checkpoints/<run>.pt --prompt "The theory of" --max-new-tokens 120
```

**Tests.** Most of these need a CUDA GPU. They can be run with pytest, or individually as scripts:

```bash
python tests/test_ron_v5_production.py   # causality, cache parity, R=2→4 expansion, CUDA-graph capture
python tests/test_triton_v5_kernels.py   # fused-kernel accuracy vs reference
python -m pytest tests -q
```

---

## Companion math repository

The operators come from the companion repository [**operator_theory**](https://github.com/Elouderb/operator_theory), which has a Lean 4 formalization:

- **Φ_q.** Construction A, `Φ_q(x) = (1−q)x + q·ln x`, is a continuous deformation between adjacent hyperoperations (addition and multiplication). Its inverse is given in closed form by the Lambert-W function.
- **Elliptic Φ_ell and ⊞.** These composition operators were tested in Rounds 45 and 47 and come from the same work.
- **Other algebraic structures.** The repository also covers the Weyl–Heisenberg and SL(2) real-form structures used by the experts.

This repository contains only the GPU implementations and the empirical tests. Proofs and derivations are in the companion repository.

## Data and credits

The datasets, their licenses, tokenizers, connectome sources, and the published work this code builds on are listed in [docs/DATA_AND_CREDITS.md](docs/DATA_AND_CREDITS.md). No training data, tokenized shards, or checkpoints are committed.

## Design notes

Design notes for individual components (geodesic delta attention, geometric ternary FFNs, finite-Heisenberg attention, hyperoperation-integrated delta memories, LCSP, QSP FFNs, phase-space memory, and the connectome operator algebra) are in [docs/design/](docs/design/). They are proposals written **before** each experiment, so their claims are hypotheses. The outcomes are recorded in the result files above.

## Citation

```bibtex
@misc{ron2026,
  title  = {RON: Recursive Operator Networks},
  author = {TBD},
  year   = {2026},
  note   = {Research code},
  url    = {https://github.com/Elouderb/nu-lm}
}
```

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE). Third-party datasets keep their own licenses; see [docs/DATA_AND_CREDITS.md](docs/DATA_AND_CREDITS.md).
