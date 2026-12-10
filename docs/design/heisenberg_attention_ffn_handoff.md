# Finite Heisenberg Neural Computation — Architecture Handoff

**Scope:** Classical GPU implementation of Heisenberg Ambiguity Attention (HAA), dual-domain FFNs, and sparse ternary Weyl FFNs. Companion to the SJ-GDA, ROG, and quaternionic signal processing handoffs.

**Status:** Mathematical identities below are established; specific neural designs are experimental. No quantum hardware, quantum simulation, or quantum speedup is assumed. Preserve the current winning architecture as the control. This note derives from the design conversation, not a repository audit or comprehensive novelty review.

## 1. Motivation and existing architecture

The project has progressed from a continuous bridge between Mamba-3 and KDA to multi-timescale symmetric split–joint GDA, quaternionic ternary FFNs, multiresolution context processing, and recursive Quad-Triad blocks. Earlier reported experiments motivate retaining these components rather than replacing them all at once. The current quaternionic FFN uses approximately 0.396 ideal bits per expanded real weight and a width of 2688 in the larger prototype.

The next hypothesis is that the model should represent not only objects and associations, but also **operations relating objects**. HAA identifies such operations, a Weyl FFN executes them, and a dual-domain FFN changes to coordinates in which particular operations are simpler. This extends the generator-based philosophy of the hyperoperation research and the observer-relative transport ideas of ROG. It is not a deduction from their original theorems.

## 2. Mathematical substrate

Let N be a positive integer, ω = exp(2πi/N), and use column vectors indexed modulo N. Define

$$X e_j=e_{j+1},\qquad Z e_j=\omega^j e_j,$$

$$ZX=\omega XZ,\qquad W_{a,b}=X^a Z^b.$$

The exact composition, inverse, and commutator are

$$W_{a,b}W_{c,d}=\omega^{bc}W_{a+c,b+d},$$
$$W_{a,b}^\dagger=\omega^{ab}W_{-a,-b},$$
$$W_{a,b}W_{c,d}W_{a,b}^{-1}W_{c,d}^{-1}=\omega^{bc-ad}I.$$

All indices are modular. The central phase is essential: the quotient displacement group Z_N² is Abelian while its lifted Heisenberg group is not. Represent a group element by (a,b,c), meaning ω^c W_ab; composition is (a+a', b+b', c+c'+ba'). This is associative and supports exact prefix scans for token-conditioned discrete operations. It is nilpotent of class two and cannot represent arbitrary non-Abelian histories faithfully.

For the unitary DFT F_jk = ω^(-jk)/√N,

$$FXF^\dagger=Z^{-1},\qquad FZF^\dagger=X.$$

Thus Fourier conjugation maps W_ab to Z^(-a)X^b = ω^(-ab)W_(b,-a). Test these signs explicitly.

For N=4, all primitive phase factors are ±1 or ±i. A complex vector may be stored as paired real channels; multiplication by i maps (r,s) to (-s,r). Operators require only permutations and sign changes, apart from scaling and aggregation. No dense operator matrix is needed.

## 3. Heisenberg Ambiguity Attention (HAA)

### 3.1 Core operation

Conventional attention compares q and k directly. HAA computes their cross-ambiguity coefficients over a fixed dictionary D of K Weyl operators:

$$A_{q,k}(a,b)=q^\dagger W_{a,b}k.$$

Interpretation: under which candidate transformation does the key align with the query? Test signed real scores, magnitude squared, and phase-aware learned readouts. Normalize q and k where useful; use a learned temperature. Magnitude scores are blind to central phase and may make distinct relationships indistinguishable. Include identity in the dictionary and test a null/no-alignment option.

### 3.2 Explicit sequence version

$$\alpha_{j,a,b}=\operatorname{softmax}_{j,a,b}(\tau\operatorname{Re} A_{q,k_j}(a,b)),$$
$$y=\sum_{j,a,b}\alpha_{j,a,b}V_{a,b}v_j.$$

V_ab is a value-space representation of the operator; use W_ab only when key and value spaces have compatible frames and dimensions. Compare transformed values against ordinary values with identical scores. Apply causal and padding masks before normalization. Joint normalization differs from a hierarchical key-then-transform softmax; compare both if useful.

Naive sequence cost scales as O(T² K N) per head, with potentially O(T² K) score storage. Begin with small K, local windows or shortlisted keys. An alternative is to transform each query by W† and reuse standard attention kernels; joint normalization must be preserved if this is intended to reproduce the equation exactly. Do not claim linear sequence complexity for this version.

### 3.3 Fixed-state recurrent HAA readout (preferred first integration)

Keep SJ-GDA writes unchanged. For memory S_t of shape d_v × N,

$$y_j=S_t W_j^\dagger q_t,\qquad y=\sum_j g_j y_j.$$

Construct g from token features, candidate readouts, or both. A cheap first version predicts g from x_t alone; a memory-conditioned version can score y_j against a value-space target or learned query projection. A token-only gate is not evidence of transformation discovery, so retain a memory-conditioned arm. Use a residual interpolation y_out = y_identity + α(y - y_identity), with α initially small. If gates are known before readout, aggregate transformed queries before multiplying by S_t. Otherwise K memory reads are required. Neither version reconstructs explicit individual historical keys from compressed state.

This is an observer-perspective readout, not identical to explicit HAA. Memory size remains fixed in sequence length. Because the readout does not modify the recurrence within the same layer, the existing affine scan can remain intact. Feeding memory-dependent gates into writes would change that property.

### 3.4 Reference pseudocode (PyTorch, complex reference only)

```python
import torch

def weyl(x, a, b):
    n = x.shape[-1]
    j = torch.arange(n, device=x.device, dtype=x.real.dtype)
    phase = torch.exp(2j * torch.pi * b * j / n)
    return torch.roll(x * phase, shifts=a, dims=-1)

def ambiguity(q, k, dictionary):
    # q,k broadcastable [..., N]; output [..., K]
    return torch.stack([(q.conj()*weyl(k,a,b)).sum(-1)
                        for a,b in dictionary], -1)

def recurrent_candidates(S, q, dictionary):
    # S [..., dv, N], q [..., N]
    n = q.shape[-1]
    out = []
    for a,b in dictionary:
        phase = torch.exp(torch.as_tensor(2j*torch.pi*a*b/n,
                                          device=q.device, dtype=q.dtype))
        out.append((S @ (phase*weyl(q,-a,-b)).unsqueeze(-1)).squeeze(-1))
    return torch.stack(out, dim=-2)  # [..., K, dv]
```

This reference is untested. Implement production N=4 in real pairs, fuse dictionary operations, and check gradients against the reference.

## 4. Dual-domain FFN

### Parallel version

$$h_d=W_d\sigma(V_dx),\qquad h_s=F^\dagger W_s\sigma(V_sFx),$$
$$y=(1-g)h_d+gh_s.$$

Allocate a fixed total width/parameter budget across branches rather than doubling capacity. Fourier transforms here are over latent channel blocks, not future sequence positions. Define paired complex channels and use compatible input/output block sizes explicitly.

### Sequential version

$$x_1=\sigma(W_1x),\quad x_2=F^\dagger\sigma(W_2Fx_1),\quad y=W_3x_2.$$

A cheaper variant inserts a block DFT–activation–inverse DFT within the current quaternionic FFN. Preserve coordinate SwiGLU as the baseline given earlier negative radial-gate results. Nonlinear operations between basis changes are essential: otherwise fixed transforms can often be absorbed into adjacent unconstrained linear maps. In structured low-bit layers, even a linear basis change may alter the restricted hypothesis class.

Start with four complex channels (eight real channels), unitary normalization 1/2, implemented via add/subtract/swap butterflies. Compare N=8 and a real normalized Walsh–Hadamard transform; also compare a fixed random orthogonal transform and a learned orthogonal transform. DFT frequencies over arbitrary latent coordinates need not have physical or semantic meaning. The benefit must be demonstrated, not assumed.

## 5. Heisenberg Ternary FFN

Represent each real 2N × 2N expanded block by the realification of

$$A=\sum_{j=1}^K c_j W_{a_j,b_j},\qquad c_j\in\{-1,0,1\}.$$

For complex A=B+iC, the realification in split real/imag layout is [[B,-C],[C,B]]; interleaved pairs require a fixed permutation. For rectangular full projections, tile these blocks over input and output channel groups. Each block has independent ternary coefficients with shared fixed dictionary. Train latent floating weights using the existing ternary quantizer/STE; match scaling and initialization to existing quaternion controls.

Ideal expanded real weight density is K log2(3)/(4N²). This is not the number of bits per independent coefficient or whole-model BPW. Include packing overhead, scales, padding and dictionary metadata in measured deployment size.

| N complex | Real block | K | Ideal expanded BPW |
|---:|---:|---:|---:|
| 2 | 4 | 4 | 0.39624 |
| 4 | 8 | 8 | 0.19812 |
| 8 | 16 | 16 | 0.09906 |
| 16 | 32 | 32 | 0.04953 |

A full complex Weyl basis spans all complex matrices with complex coefficients; real ternary coefficients restrict it further. Arbitrary sums are not unitary, norm-multiplicative, or a division algebra. N=2 is not automatically equivalent to quaternion multiplication: phase choices and coefficient constraints matter. Compare fixed width, equal independent coefficients, equal deployed bytes and equal measured compute separately.

Candidate dictionaries for N=4: shifts only (K=4), phases only (K=4), mixed K=8, and random signed permutations matched in K and block size. One provisional mixed dictionary is {(0,0),(1,0),(2,0),(3,0),(0,1),(0,2),(1,1),(1,2)}. It is an engineering choice, not an optimal set. Compare alternative dictionaries, including adjoint-closed or Fourier-conjugation-closed sets where possible. Fourier closure up to a central phase may require adding phase-multiplied operators or allowing complex coefficients; account for those extra bits.

Implementation stages: dense realification for correctness; grouped direct application for performance; packed ternary fused kernel for deployment. Avoid materializing expanded matrices in production. Direct application of K operators costs O(KN) per block, not O(N) for an arbitrary sum. Benchmark against optimized GEMM; fewer multiplications do not guarantee faster GPU execution.

## 6. Composition, twisted convolution, and QnSP

A product of sparse operator sums can generate dense effective operators:

$$A_L\cdots A_1,\qquad A_l=I+\alpha_l\sum_j c_{lj}W_j.$$

Initialize residual strengths small; monitor spectral norms. Without intermediate input-dependent gates or nonlinearities this is still one linear operator. Add local QnSP transformations between factors as a separate experimental branch, not part of the first FFN comparison.

For A = Σ f_ab W_ab and B = Σ g_cd W_cd, the coefficient array of AB is

$$h(p,q)=\sum_{a,b}f(a,b)g(p-a,q-b)\omega^{b(p-a)}.$$

This twisted convolution is an exact operator composition law. It offers an optional operator-space feature representation or engram composition mechanism. A full coefficient grid has N² entries; no automatic storage advantage. Sparse products may densify rapidly.

## 7. Integration with SJ-GDA and engrams

Keep the successful multi-timescale symmetric split–joint recurrence as the primary memory mechanism. HAA may first operate only at its readout. Subsequently expose inferred operator coefficients to the FFN:

$$A_{ctx}=\sum_j g_j W_j,\qquad h'=h+\alpha A_{ctx}h.$$

Use shared dictionaries and explicit frame compatibility. Compare shared versus independently permuted dictionaries to test whether shared algebra matters beyond additional gating capacity. A convex combination of unitary operators is contractive, not necessarily unitary; unrestricted signed mixtures may amplify norms.

An optional later transport arm substitutes W_ab for the rotational factor in an SJ-GDA split update, with diagonal retention and associative correction retained. Hard operator choices require a training strategy; soft mixtures do not preserve exact unitary transport. A skew-Hermitian sum Σ θ_j(W_j−W_j†) can instead define a unitary exponential, but generally loses the rank-three efficiency of GDA. Do not introduce a dense exponential in the main candidate without a compute justification.

Engram binding: e = W_ab v and unbinding v = W_ab† e. Superposition M=Σ W_j v_j introduces interference, not perfect multi-item recall. Compare against quaternion binding, ordinary learned keys, and identical-capacity random signed permutations. Use phase-aware readouts if ordered relations matter.

## 8. Mathematical research links

- **ROG:** query perspectives, quotient vs lifted transformations, exact phase-valued holonomy. A closed displacement path can retain central phase. Deriving this extension from ROG axioms remains open.
- **Hyperoperation:** distinguish additive superposition of operators from their ordered composition, and investigate generator interpolation between composition laws. The finite group is not globally linearizable by a scalar logarithm; do not claim the scalar characterization theorem applies directly.
- **Quantum mechanics:** Weyl commutation, Fourier-dual representations, finite Heisenberg groups and theta groups of elliptic curves. The classical implementation uses explicit vector coordinates; it has no quantum speedup.
- **QSP:** local SU(2) nonlinear transformations followed by structured Weyl transport could form a geometric computational circuit. Treat this as a later integration experiment.

## 9. Experimental roadmap

Use the current winning configuration, same dataset/tokenizer, optimizer, sequence length, training tokens and validation set. Start with d=256 and the established short-run protocol; record actual seeds and exact baseline commit. Retest promising variants at longer budgets and d=512 before H100 scaling.

| Arm | Change | Question |
|---|---|---|
| A | Current quaternionic SJ-GDA architecture | Control |
| B | Weyl N=4 K=8 FFN | Competitive with octonion at equal expanded BPW? |
| C | Weyl N=8 K=16 FFN | Does larger structured sharing work? |
| D | Random signed-permutation FFN | Is the group structure specifically helpful? |
| E | Quaternion FFN + block DFT | Benefit of complementary basis? |
| F | Quaternion FFN + Hadamard/random orthogonal | Basis-change control |
| G | Weyl FFN + block DFT | Shared algebra interaction |
| H | Explicit local HAA K=8 | Transformed retrieval |
| I | SJ-GDA recurrent HAA, token gate | Cheap perspective readout |
| J | SJ-GDA recurrent HAA, memory-conditioned gate | Actual relational retrieval |
| K | HAA + Weyl FFN with shared dictionary | Joint synergy |
| L | Same as K with unrelated dictionaries | Shared-geometry control |

If individual components succeed, run a 2×2 factorial HAA on/off × Weyl FFN on/off, and an independent DFT on/off comparison. Interaction in loss is L11−L10−L01+L00; report uncertainty across seeds. Avoid attributing width or parameter changes to algebra alone.

## 10. Synthetic tasks and diagnostics

1. Transformed associative recall: store random key/value pairs, query using W applied to a key. Evaluate both original and transformed value targets separately. Prevent shortcut labels by randomizing keys, operators, positions and held-out examples.
2. Transformation identification: infer (a,b) from q=W_ab k plus noise; include ambiguous keys and a null class. Score displacement and phase separately; compare direct similarity and random dictionary controls.
3. Compositional relation tracking: compose several operator-labelled edges, test held-out lengths and unseen combinations. Include central phase in targets to distinguish order.
4. Closed-loop holonomy: sequences with same net displacement but differing bc−ad phase. Test chance baseline and exact symbolic oracle. Magnitude-only readout should fail when global phase is the only distinction.
5. Existing variable reassignment, protected recall, and S4 composition probes. Do not assume Weyl group tracking generalizes to S4.
6. Cyclic pattern and modular arithmetic tests, comparing DFT and non-DFT branches.

Record validation CE/PPL, tokens/s, wall-clock-to-loss, peak VRAM, actual packed storage, independent trainable parameters, expanded width, estimated FLOPs, gradient norms, operator selection entropy, identity selection rate, alignment margins and phase sensitivity. Compare equal-token and equal-time curves. Use multiple seeds before declaring a winner; short runs are screening only.

## 11. Correctness checklist

- Exhaustively verify N=4 Weyl multiplication, inverse, adjoint, commutator and DFT conjugation against explicit matrices.
- Verify norm preservation for individual operators, not arbitrary sums.
- Verify dense realification vs paired-real implementation, forward and backward, FP64 then FP32/BF16.
- Check packed ternary scale and dictionary storage accounting, and compare quantization gradients with baseline.
- Test HAA masking, identity recovery, transformed-key oracle, phase ambiguity and finite gradients near zero norms.
- Confirm recurrent readout leaves SJ-GDA write states and scan equivalence unchanged.
- Verify DFT/inverse round trip and normalized energy preservation; compare actual kernel latency.
- Profile before promising fusion speedups. Keep a reproducible unfused reference.

## 12. Decision priorities

First implement N=4 Weyl primitives and tests, then HAA transformed-recall probe and the iso-storage N=4 FFN. Test block DFT with quaternionic weights independently. Only combine winners after matched controls. The most scientifically interesting outcome would be evidence that a shared operator dictionary lets the network discover a transformation in memory and execute it in the FFN more effectively than unrelated parameter-matched modules.

Established background to review before novelty claims: finite Heisenberg groups and Weyl systems, discrete cross-ambiguity functions and time-frequency analysis, twisted convolution, structured diagonal/circulant neural layers, group-equivariant attention, holographic/vector-symbolic memory, and quantum signal processing. This handoff does not claim a literature search or tested repository integration.
