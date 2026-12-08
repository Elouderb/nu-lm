# RON v1 — Unified Architecture Specification

**Working name:** Recursive Operator Network (RON)  
**Companion docs:** [recursive_operator_llm.md](file:///D:/another_llm/recursive_operator_llm.md) · [operator_theory/theorems/DEFINITIONS.md](file:///D:/Math/operator_theory/theorems/DEFINITIONS.md)

This document locks in the concrete v1 design so every module is built once, cleanly, with swappable toggles for rapid ablation and iteration.

---

## 1. High-Level Separation of Concerns

```text
Input tokens
   │
   ▼
Embedding + Deterministic Tensorized Engram Store (O(1) factual / n-gram memory)
   │
   ▼
┌──► [ Synchronous Outer Tick Loop: τ = 0 .. T_max - 1 ] ──► Exit Buffer ──► LM Head
│           │
│           ▼  (Per-block learned router: Δ ∈ {-2, -1, 0, +1, +2, EXIT}, initialized → +1)
│     Block i (conditioned on per-token visit count v_i):
│       ├─ Optional gated Engram injection
│       ├─ Dual Sequence Mixer Bank (parallel):
│       │    • Branch 1 (Linear / Stateful): KDA (Gated Delta Attention) or Mamba-3
│       │    • Branch 2 (Sparse / Exact):    CSA (Compressed Sparse) or DSA (DeepSeek Sparse)
│       ├─ Local 8–16 Token Horizon Combiner (fuses Branch 1 + Branch 2 + residual;
│       │    optional Construction-A Φ_q deformed-fold scan)
│       └─ Compressed SwiGLU / Φ_q-Operator FFN (sub-bit recursive binary operators,
│            visit-conditioned diagonal scales / composition coefficients)
└───────────┘
```

### Why these pieces belong together
1. **Engram Tables offload Shannon-incompressible facts** so the MLP/FFN projections only need to represent structured algorithmic computation—making extreme sub-bit compression (0.1–0.3 BPW) actually viable.
2. **Recursive Binary Operators shrink each block** so maintaining multiple specialized blocks and dispatching tokens across them on dynamic ticks stays cheap in VRAM.
3. **Visit-Count Conditioning** lets re-entered blocks behave differently on pass 0 (draft) vs. pass 1+ (refine) by modulating tiny diagonal scales $D_k(v)$, composition coefficients $\lambda(v)$, or rank $q(v)$—adding almost zero bits.
4. **Local 8–16 Token Combiner** bridges the linear recurrent branch and the sparse exact-recall branch over a local syntactic phrase window, rather than making noisy token-independent gating choices.

---

## 2. Construction A ($\Phi_q$) Integration Rules

Grounded directly in the proved theorems of `D:\Math\operator_theory`:
- **Stay strictly inside a strip:** $q \in (0, 1)$, never expecting smooth gradient flow across the proved $r=2$ kink (Paper 1 Thm 1–2; Paper 3).
- **Exact elementwise inverse + implicit backward:**
  $$\Phi_q(x) = (1-q)x + q\ln x \quad (x > 0), \qquad \Phi_q^{-1}(s) = \frac{1}{\alpha} W_0\!\left(\alpha e^{s/q}\right), \quad \alpha = \frac{1-q}{q}.$$
  Forward uses 3 vectorized Halley iterations from an asymptotic guess (stable across all $s \in \mathbb{R}$, no `exp` overflow). Backward uses exact implicit differentiation without differentiating through Halley steps:
  $$\frac{\partial y}{\partial s} = \frac{y}{(1-q)y + q} \in \left(0, \frac{1}{1-q}\right), \qquad \frac{\partial y}{\partial q} = \frac{y(y - \ln y)}{(1-q)y + q}.$$
- **Three concrete slots where $\Phi_q$ earns its keep ($O(d)$ cost, zero matrix logs):**
  1. **Rank-Transition Activation ($h_{q_1 \to q_2}$):** Between consecutive compressed binary factors $B_1, B_2$ at learned ranks $q_1, q_2 \in (0, 1)$, the coordinate change $h_{q_1 \to q_2}(s) = \Phi_{q_2}(\Phi_{q_1}^{-1}(s))$ is a smooth, globally Lipschitz, bijective PReLU-like nonlinearity with exact asymptotic slopes $q_2/q_1$ (at $-\infty$) and $(1-q_2)/(1-q_1)$ (at $+\infty$).
  2. **$\Phi_q$-Conjugated Binary Projection / $\Phi_q$-GLU:** Running a 1-bit binary matrix inside $\Phi_q$-space smoothly interpolates between signed sums ($q \to 0$) and products/ratios ($q \to 1$) without the exponential gradient explosion of log-exp / NALU layers (since $\Phi_q^{-1}(s) \sim s/(1-q)$ as $s \to +\infty$).
  3. **Local Deformed-Fold Combiner (Paper 2):** Folding $A_q$ across the local 8–16 token horizon ($\Phi_q^{-1}(\sum_{k=0}^{w-1} \gamma_k \Phi_q(u_{t-k}))$) interpolates between additive smoothing and multiplicative local gating.

---

## 3. Re-entry & Parallel-Training Semantics

When a token loops back to an earlier Block $i$:
- **Latent / Recurrent Branch (KDA / Mamba-3):** Writes to the recurrent state $S_t$ so subsequent tokens see refined internal state.
- **KV Branch (CSA / DSA):** Overwrites token $t$'s KV entry at Block $i$ (preserving latest refinement without growing cache length).
- **Parallel Training Execution:** Run **synchronous outer ticks** $\tau = 0, \dots, T_{\max}-1$ against persistent per-block buffers (`block_kv[i]`, `block_state[i]`). On tick $\tau$, tokens not routed to Block $i$ execute a masked no-op ($\alpha_t = 1, \beta_t = 0$ for KDA/Mamba; no KV overwrite), keeping chunked scans and attention fully batched and GPU-friendly.

---

## 4. Staged Build & Ablation Plan (Fast Iteration First)

Every novel mechanism is a clean config switch on top of one shared codebase:

| Stage | Module / Toggle | What It Proves Before Moving On |
|---|---|---|
| **Stage 0** | `ron/phi_q.py` + `ron/operators.py` + `benchmarks/phase0_operators.py` | Gradcheck passes; Construction A identities hold; matched-BPW matrix approximation & throughput measured for LittleBit vs. Residual Binary vs. Kronecker vs. $A \oplus_\lambda B$ vs. $\Phi_q$-Binary. |
| **Stage 1** | `ron/model.py` (tiny 15–50M dense SwiGLU baseline + training loop) | Fast end-to-end LM pilot (minutes per run on local RTX 3070) with clean val-loss / tok/s / VRAM logging. |
| **Stage 2** | Swap `Linear` $\to$ best Phase 0 `RecursiveOperator` + `PhiQ` FFN | Beats or matches 2-factor LittleBit at equal deployed BPW and wall time. |
| **Stage 3** | Add **Deterministic Tensorized Engram** tables | Measurable perplexity drop & factual recall recovery under extreme FFN compression (0.1–0.3 BPW). |
| **Stage 4** | Add **Dual Sequence Mixer (KDA + CSA) + Local 8–16 Combiner** | Dual mixer + local horizon combiner beats single-mixer baselines (then plug in Mamba-3 / DSA variants). |
| **Stage 5** | Add **Learned Per-Block Router + Visit-Conditioned Ops** | Adaptive forward/backward routing + compute penalty beats fixed-depth spine at matched average ticks. |
