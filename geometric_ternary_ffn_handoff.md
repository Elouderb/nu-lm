# Geometric Ternary FFNs and Geodesic Delta Attention

**Research handoff — December 7, 2026**  
**Status:** Proposed architecture; mathematical identities derived analytically, implementation and empirical claims unverified.  
**Target:** A custom approximately 500M-parameter language model, with smaller controlled prototypes first.

## 1. Objective and research context

The current model direction combines a low-bit (nominally 1.58-bit ternary) FFN with a proposed recurrent attention mechanism called Exponential Delta Attention (EDA), or its low-rank rotational specialization, Geodesic Delta Attention (GDA). The new idea is to make the FFN operate in a compatible latent geometry rather than introduce arbitrary coordinate-wise nonlinearities or phase changes after attention.

The initial insight is that a structured 2×2 block of real ternary weights can represent multiplication by a complex number. Generalizing the multiplication law yields circular, parabolic, and hyperbolic operators, all of which can be interpreted as infinitesimal generators of continuous transformations. This suggests a native low-bit computational algebra, rather than merely quantizing an otherwise conventional neural network.

The immediate goal is to isolate whether structured ternary blocks, geometry-compatible gating, and shared attention/FFN geometry improve capability per independent parameter, stored bit, or unit of compute. Do not assume these are equivalent metrics.

## 2. Existing attention proposal: EDA and GDA

Let $S\in\mathbb R^{d_v\times d_k}$ be recurrent memory, $k,q\in\mathbb R^{d_k}$ keys and queries, and $v\in\mathbb R^{d_v}$ the value. The general EDA flow is

$$\dot S=SA+\eta(v-Sk)k^\top+B=SG+F,$$

where $G=A-\eta kk^\top$, $F=\eta vk^\top+B$, and $\eta\ge0$. For coefficients frozen over a token interval $\Delta\ge0$,

$$S_t=S_{t-1}e^{\Delta G_t}+\Delta F_t\varphi_1(\Delta G_t),\qquad y_t=S_tq_t,$$

with $\varphi_1(X)=\sum_{n=0}^\infty X^n/(n+1)!$. This is defined even at singular generators; avoid explicit matrix inversion.

For $A=B=0$ and unit-normalized $k$, this reduces exactly to the ordinary delta rule with $\beta=1-e^{-\eta\Delta}$. General KDA includes additional channel-wise forgetting; joint integration of forgetting and correction is not generally identical to sequential KDA. For $\eta=0$ and independent forcing $B$, the general linear SSM equation is recovered, not automatically the specific Mamba-3 discretization.

The GDA specialization is

$$\boxed{\dot S=S(ab^\top-ba^\top)-\gamma S+\eta(v-Sk)k^\top}.$$

Here $a,b$ determine a token-dependent rotational plane, $\gamma\ge0$ is scalar decay, and $\Omega=ab^\top-ba^\top$ is skew-symmetric. The non-isotropic generator $G_0=\Omega-\eta kk^\top$ has rank at most three. With an orthonormal basis $Q$ of $\operatorname{span}\{a,b,k\}$ and $M=Q^\top G_0 Q$,

$$e^{\Delta(G_0-\gamma I)}=e^{-\gamma\Delta}[I+Q(e^{\Delta M}-I)Q^\top].$$

The forcing is likewise reducible to this subspace when $B=0$. This enables exact token-wise integration using at most a 3×3 exponential and matrix function. Rank-deficient cases need robust handling. Efficient chunk-parallel training is an open implementation problem: products of low-rank corrections do not retain constant rank.

The homogeneous transition is nonexpansive because

$$\frac{d}{dt}\|S\|_F^2=-2\gamma\|S\|_F^2-2\eta\|Sk\|^2.$$

Joint integration differs from sequential rotation and delta correction when their generators do not commute. With $P=kk^\top$ and $u=\Omega k$,

$$[\Omega,P]=uk^\top+ku^\top.$$

This rank-at-most-two interaction is a useful diagnostic and the core distinction to test against split-operator baselines. Neither nonzero commutators nor stability alone establish superior reasoning.

## 3. Native complex ternary FFN

Pair adjacent real channels into complex coordinates $z=x+iy$. Restrict each 2×2 block to

$$C(a,b)=\begin{pmatrix}a&-b\\b&a\end{pmatrix},\qquad a,b\in\{-1,0,1\}.$$

This is exactly multiplication by $a+bi$. A general 2×2 real matrix does **not** have this form; this is deliberate parameter sharing.

| Coefficient | Transformation |
|---|---|
| 0 | Zero |
| ±1 | Identity or half-turn |
| ±i | Quarter-turn |
| ±1±i | Diagonal-angle rotation with magnitude $\sqrt2$ |

A block has nine possibilities rather than 81 unrestricted ternary matrices. Ideal entropy capacity is $2\log_2 3\approx3.17$ bits/block, or 0.7925 bits per expanded real entry. There are only two independent ternary coefficients, not four. Actual packed storage includes quantization scales, padding, metadata, and possibly full-precision parameters. The 1.58-bit figure is a radix-based capacity, not necessarily measured entropy or physical storage.

For even input/output widths, a complex matrix is represented by two real ternary matrices $A,B$ of half-sized dimensions:

$$y_r=Ax_r-Bx_i,\qquad y_i=Bx_r+Ax_i.$$

The first implementation should use this direct formulation and compare it numerically with the expanded real block matrix. Do not infer a speedup from compression alone: naive complex evaluation still uses four real matvecs of reduced size, and practical performance depends on packing, fusion, scales, and memory traffic.

## 4. Generalized quadratic algebra: circular, dual, and hyperbolic

Define the real two-dimensional algebra $\mathcal A_\kappa=\mathbb R[j]/(j^2-\kappa)$, with elements $a+bj$. The multiplication law is

$$(a+bj)(x+yj)=(ax+\kappa by)+(ay+bx)j.$$

The corresponding real operator is

$$M_\kappa(a,b)=aI+bJ_\kappa=\begin{pmatrix}a&\kappa b\\b&a\end{pmatrix},\qquad J_\kappa=\begin{pmatrix}0&\kappa\\1&0\end{pmatrix},\quad J_\kappa^2=\kappa I.$$

| $\kappa$ | Algebra | Generator action |
|---|---|---|
| −1 | Complex | Circular rotation |
| 0 | Dual | Parabolic shear |
| +1 | Split-complex (hyperbolic) | Hyperbolic boost |

The user's reference to Einsteinian numbers is interpreted provisionally as split-complex/relativistic algebra; confirm if a different formalism was intended.

The generalized exponential is

$$e^{\theta J_\kappa}=C_\kappa(\theta)I+S_\kappa(\theta)J_\kappa,$$

$$C_\kappa(\theta)=\sum_{n\ge0}\frac{\kappa^n\theta^{2n}}{(2n)!},\quad S_\kappa(\theta)=\sum_{n\ge0}\frac{\kappa^n\theta^{2n+1}}{(2n+1)!}.$$

For negative $\kappa$, these are $\cos(\sqrt{-\kappa}\theta)$ and $\sin(\sqrt{-\kappa}\theta)/\sqrt{-\kappa}$; for zero they are $1,\theta$; for positive $\kappa$, use $\cosh(\sqrt\kappa\theta)$ and $\sinh(\sqrt\kappa\theta)/\sqrt\kappa$. Series expansions near zero avoid numerical cancellation and problematic divisions. The family is analytic in $\kappa$ for fixed $\theta$.

Important qualifications: all strictly negative $\kappa$ algebras are isomorphic to complex numbers after rescaling, and all strictly positive ones to split-complex numbers. Learned continuous $\kappa$ changes coordinate scaling as well as geometry and is not a continuum of inequivalent algebra types. For $\kappa\notin\{-1,0,1\}$, the expanded entries $\kappa b$ are not necessarily ternary; only the underlying coefficients remain ternary. Track the cost of learned $\kappa$ separately.

### 4.1 Invariant geometry

The quadratic form $N_\kappa(x,y)=x^2-\kappa y^2$ is preserved by $e^{\theta J_\kappa}$. Indeed, with $H_\kappa=\operatorname{diag}(1,-\kappa)$,

$$J_\kappa^\top H_\kappa+H_\kappa J_\kappa=0.$$

For $\kappa<0$, the metric is positive definite; for $\kappa>0$, indefinite; at zero, degenerate. Preserving an indefinite form does not bound Euclidean activation norms. Hyperbolic boosts can amplify exponentially, and null vectors can have zero invariant despite nonzero Euclidean magnitude. Dual numbers also have zero divisors. Consequently, do not blindly reuse complex magnitudes, division, or normalization in these branches. Begin with bounded gates and monitor ordinary Euclidean norms; treat exact noncompact equivariance as a separate research problem.

## 5. Geometry-compatible nonlinear FFN

A conventional independent real activation can distort complex phase. A phase-preserving alternative is

$$f(z)=z\,g(|z|^2),$$

with real nonnegative $g$. An initial complex SwiGLU-style block is

$$h=W_ax,\quad u=W_bx,\quad f(x)=W_o[h\odot\operatorname{SiLU}(|u|)].$$

Here the multiplication is by a real scalar per complex pair. Use complex-structured ternary projections, no fixed additive biases initially, and paired magnitude normalization. This is globally U(1)-equivariant under a common phase rotation, assuming projections, normalization, and residuals respect that symmetry. Different independently rotated channels are not generally equivariant under dense complex mixing. The complete language model need not preserve global phase through embeddings and logits; define the intended symmetry of the internal blocks precisely.

Implement an epsilon-safe magnitude (e.g. sqrt of squared magnitude plus epsilon), shared scales within pairs, and paired RMSNorm with tied gains. Compare both independent coordinate activations and magnitude gates under the same structured weights.

Complex linear weights can intentionally rotate phase; phase-equivariance is not the claim that phase never changes. The goal is to avoid uncontrolled phase distortion while permitting learned transformations.

## 6. Generator-based FFN: the second design branch

Interpret ternary coefficients as generator instructions:

$$G=aI+bJ_\kappa,\qquad T(x)=e^{\Delta(x)G}=e^{a\Delta(x)}[C_\kappa(b\Delta(x))I+S_\kappa(b\Delta(x))J_\kappa].$$

Here $a$ controls dilation, $b$ the direction of motion, $\kappa$ the algebra, and the input-dependent scalar $\Delta$ the transformation strength. This is nonlinear when the gate depends on the input. Bound $\Delta$ initially and favor zero/near-identity initialization. Exponentials may be more expensive than direct ternary operations; compare both.

**Scope distinction:** exponentiating each 2×2 weight block is not equivalent to exponentiating the full matrix assembled from those blocks. In particular a zero generator exponentiates to identity, not a zero cross-channel weight. Start with local paired flows plus a ternary mixing projection, or define an explicit low-rank generator on a square residual space. Do not exponentiate every cross-channel block and sum them without a deliberate normalization and sparsity design. A standard rectangular expansion FFN is not itself a valid matrix-exponential generator.

A more general residual-space flow is

$$f(x)=e^{G(x)}x,\qquad G(x)=\Omega(x)+H(x),\quad \Omega^\top=-\Omega,\ H^\top=H.$$

The symmetric part allows amplification/contraction; constrain its spectrum or gate it if stability is required. An optional forcing term enables new directions and richer mappings. A low-rank construction analogous to GDA can be used for tractability. Note that exponentials are invertible for finite generators, while conventional projections and zeroing operations need not be. Input-dependent generators also do not automatically ensure equivariance or global invertibility of the nonlinear map.

## 7. Coupling attention and FFN geometry (central research question)

GDA rotates in its **key-space**, while its retrieved vector $y=S q$ lies in **value-space**. Consequently, a complex FFN acting on residual/value coordinates does not automatically inherit the GDA key rotation. Establish an explicit representation map before claiming shared phase.

Three progressively stronger approaches:

1. **Shared fixed complex structure.** Introduce a paired channel basis $J$ in residual space and corresponding structures in key/value spaces. Constrain projections to intertwine these structures where appropriate. Restrict rotational generators to commute with $J$ (real representations of complex-linear transformations). Generic rank-two $ab^\top-ba^\top$ does not commute with a fixed $J$; either restrict planes to $b=Ja$ or construct a projected generator $\frac12(\Omega-J\Omega J)$ for standard $J^2=-I$. The projected generator can have higher rank. For a globally phase-equivariant attention module, specify how memory, keys, values, queries, and generators transform and check the full recurrence, including correction and forcing.
2. **Transport the dynamic frame.** Carry a token-dependent frame or generator from GDA into the FFN, map it into residual/value space with a defined transport, and use it for paired gating or a low-rank flow. A local frame may be discontinuous near rank changes; do not assume QR sign conventions are stable latent phases. Prefer basis-invariant formulations where possible.
3. **Bilateral geometry.** Extend the state equation to $\dot S=A_vS+SA_k+\eta(v-Sk)k^\top$. This explicitly allows value-space evolution as well as key-space evolution. A value-side generator can be shared with the FFN more directly. It increases implementation complexity; the original rank-three reduction does not automatically apply to the entire bilateral operator.

For any claimed symmetry $R$, test $f(Rx)\approx Rf(x)$ and the appropriate state covariance identity. For example, under orthogonal key/value changes $R_k,R_v$, use $S'=R_v S R_k^\top$, $k'=R_k k$, $v'=R_v v$, $q'=R_kq$ and $G'=R_kGR_k^\top$, $F'=R_vFR_k^\top$; then $y'=R_v y$. This requires the learned projections and generators to transform consistently, not just the abstract recurrence.

An optional mixture of geometries could assign $\kappa$ per layer, head, or channel group. Mixing incompatible algebras requires explicit inter-space maps; start with fixed group assignments. Periodicity for circular channels, hierarchical scaling for hyperbolic channels, and accumulation for dual channels are hypotheses, not established semantic roles.

## 8. Connection to the author's prior mathematical research

The earlier mathematical program concerns continuous interpolation between adjacent arithmetic operations using admissible generators under real analyticity and degeneracy-locus constraints. The reported foundational characterization identifies a span of identity and logarithmic functions under its assumptions, with closed-form expressions involving Lambert W and formalized central results in Lean 4.

This architecture is related at the methodological level: interpolate the underlying generators or algebraic laws rather than directly mixing evaluated outputs.

For attention, an example is

$$G_\lambda=(1-\lambda)\Omega-\lambda\eta kk^\top-D,\quad T_\lambda=e^{\Delta G_\lambda},\quad 0\le\lambda\le1.$$

For the FFN, interpolate the algebraic law $j^2=\kappa$, crossing the degenerate dual-number case between circular and hyperbolic regimes. At another level, generator compositions yield $e^{A+B}$ rather than $e^Ae^B$; their difference is governed by noncommutativity and the Baker–Campbell–Hausdorff series.

These are conceptual extensions, not consequences of the existing scalar characterization theorem. The earlier manuscript has not been independently checked in this handoff. A natural mathematical follow-up would characterize admissible matrix-valued generators under constraints such as endpoint recovery, equivariance, bounded rank, contractivity, and algebra degeneration. Determine whether an analogue of the earlier theorem exists rather than assuming it transfers to noncommutative settings.

## 9. Implementation and ablation plan

Keep the first experiments small (roughly 30–100M parameters or smaller synthetic prototypes). Use a shared tokenizer, dataset, optimizer, token budget, seeds, and comparable residual backbone; the eventual target is ~500M. The existing ternary FFN is the control. Preserve exact training configurations and checkpoints.

| ID | Attention | FFN | Purpose |
|---|---|---|---|
| A | Existing baseline | Unstructured ternary | Control |
| B | Same as A | Complex ternary, coordinate activation | Isolate weight structure |
| C | Same as A | Complex ternary, radial gate | Isolate phase-compatible activation |
| D | Same as A | Generalized ternary algebra, fixed κ | Compare circular/dual/hyperbolic |
| E | Same as A | Learned κ, bounded | Test adaptive algebra |
| F | Same as A | Paired or low-rank exponential FFN | Test generator instructions |
| G | GDA | Conventional ternary | Isolate attention contribution |
| H | GDA | Complex ternary, radial gate | Test combined mechanisms without explicit frame coupling |
| I | Geometry-constrained GDA | Matched geometric FFN | Test explicit shared geometry |
| J | Split rotation + delta | Same FFN as I | Isolate joint integration with matched generator capacity |

Also compare dense real baselines and an unstructured ternary baseline matched for independent parameters or packed storage. Run separate equal-width, equal-parameter, equal-bit, and compute-matched comparisons as resources permit; a single baseline cannot generally match all simultaneously.

### 9.1 First implementation checklist

- Verify complex block multiplication against expanded real matrices, including all nine coefficient combinations.
- Implement ternary quantization-aware training using the current model's scaling and estimator scheme; keep master-weight, optimizer, and inference storage accounting separate. Do not assume the exact existing quantizer implementation without inspecting the code.
- Implement radial activation and paired normalization; unit-test global phase equivariance and zero-input gradients.
- Implement generalized algebra multiplication and exponential; verify negative/zero/positive κ, near-zero κ, and gradients against dense matrix exponentials.
- Check GDA reduced recurrence against full dense augmented-matrix exponential in FP64/FP32, including collinear vectors, zero rotation, zero correction, and scalar decay.
- Begin with ordinary complex ternary blocks before adding arbitrary learned planes or hyperbolic generators.
- For the exponential FFN, use bounded gates and compare direct versus exponential forms; check that inactive transformations have the intended identity/zero semantics.
- Record throughput, peak VRAM, and packed inference bytes. Delay custom kernels until correctness and an empirical benefit are established.

### 9.2 Evaluation and diagnostics

Evaluate language validation loss (bits per byte if comparing tokenizers), associative recall, multi-query recall, variable reassignment, modular arithmetic, finite-state tracking, permutation composition, context extrapolation, and general reasoning. Include synthetic tasks that specifically require both state evolution and associative correction.

Log the following internal measurements:

- Recurrent state norm and singular-value distribution; activation norms and gradient norms by layer.
- Rotation strength, correction rate, forgetting rate, and effective step size. Note that separately learned rates and step sizes can be non-identifiable through their products; initially fix one or regularize appropriately.
- Commutator norm $\|[\Omega,kk^\top]\|_F$ and joint-versus-split transition difference. Nonzero values indicate available interaction, not proof that it improves task performance.
- Phase-equivariance error under controlled rotations; phase distortion across FFN and normalization; frame alignment between attention and FFN where defined.
- Distribution of κ, saturation of hyperbolic gates, effective independent parameter counts, ternary coefficient utilization, actual packed bytes, tokens/sec, and training FLOPs or measured wall time.

Use multiple seeds and confidence intervals when feasible. Compare matched architectures on both loss and systems metrics. Distinguish faster convergence per token from faster convergence per second.

## 10. What would count as a meaningful result?

- Complex structured weights match or exceed an equal-storage unstructured ternary model: evidence for useful algebraic parameter sharing.
- Radial gates outperform coordinate activations with the same structured projections: evidence for the nonlinear geometry choice.
- Explicit geometry coupling improves over independently geometric attention and FFN: evidence for the central shared-geometry hypothesis.
- Joint integration beats a matched split baseline: evidence for the noncommutative integration contribution.
- Learned κ beats fixed algebra controls without instability: evidence for adaptive geometry rather than merely added scales or parameters.

Negative results remain informative: compression, stability, optimization, symmetry restrictions, and expressivity can trade off. Do not use a single combined architecture comparison to attribute gains to any one component.

## 11. Open questions and literature verification

The ideas are proposals, not verified new research contributions. Before making novelty claims, review complex-valued neural networks and modReLU/radial gates, complex and hypercomplex quantization, parameterized hypercomplex multiplication, split-complex and dual-number neural networks, equivariant networks, neural ODEs and Lie-group neural networks, DeltaNet/KDA and generalized delta rules, Mamba-3, and low-rank exponential recurrent transitions. Verify current papers and naming collisions independently; no literature search was performed for this handoff.

The name Geodesic Delta Attention is provisional: pure rotational subflows may be geodesics for appropriate metrics, but the full dissipative forced flow generally is not.

## 12. Direction for the receiving agent

First inspect the actual existing ternary FFN and attention implementations. Implement the smallest reversible experiment: complex ternary projections and radial gating with paired normalization, behind a configuration flag. Establish numeric equivalence tests and fair controls. Then explore explicit geometry coupling with GDA, and only afterward introduce learned algebra laws or generator-based FFNs. Keep separate branches for direct algebraic multiplication and exponentiated generators.

The guiding idea is that attention and feed-forward computation may become different instances of the same mathematical language: memory evolves through a learned flow, while immediate representations undergo geometry-compatible nonlinear transformations. Low-bit weights encode constrained operators or generator coefficients instead of unrestricted scalar approximations. This is the hypothesis to test, not an assumed outcome.
