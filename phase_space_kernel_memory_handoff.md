# Research handoff: Persistent Kernel Tracking and Phase-Space Neural Memory

**Status:** Proposed research branch; classical GPU implementation only.  
**Context:** Companion to the SJ-GDA, finite Heisenberg/Weyl, quaternionic signal processing, and learned commutator handoffs. Preserve the current winning architecture as the experimental control.

## 1. Motivation and research lineage

The original video-compression idea was to identify localized spectral/color kernels and track them through successive frames, storing reusable prototypes and their trajectories instead of independently reconstructing every frame. In schematic form,

$$V(x,y,t)\approx\sum_{j=1}^K c_j(t)\mathcal T_j(t)\psi_j(x,y)+\epsilon(x,y,t).$$

The proposed neural analogue is

$$h_t\approx\sum_{j=1}^K c_j(t)\mathcal T_j(t)\psi_j+\epsilon_t.$$

Here the kernels are latent prototypes, the transformations describe contextual changes, and the residual describes information not explained by the existing prototypes. A kernel need not correspond to a human-interpretable concept; that is an empirical question. The hypothesis is that recurrent neural information has enough temporal coherence and reusable structure to make prototype-plus-trajectory encoding advantageous.

This connects the existing research strands:

| Research strand | Computational role |
|---|---|
| Video Fourier-kernel compression | Persistent prototypes and compact trajectories |
| Hyperoperation research | Generator-defined operations and continuous interpolation of composition laws |
| Recursive Observer Geometry (ROG) | Observation, inaccessible fibers, reconciliation, transport and holonomy |
| SJ-GDA | Selective forgetting, associative correction and geometric memory evolution |
| Finite Heisenberg/Weyl algebra | Structured displacement, modulation and composition |
| LCSP / SJ-QnSP | Explicit interactions between generators and nonlinear geometric computation |
| Quantum phase-space mathematics | Operator symbols, twisted products and commutators |
| Engram memory | Reusable prototypes and compositional addressing |

The ROG and hyperoperation connections are based on the preceding research discussions, not a fresh audit of the original manuscripts. None of the proposed mechanisms requires quantum hardware, quantum measurement, or a claim of quantum speedup.

## 2. Algebraic foundation: Weyl operators

Use a complex latent block of dimension $N$, with $\omega=e^{2\pi i/N}$, $X|j\rangle=|j+1\bmod N\rangle$, and $Z|j\rangle=\omega^j|j\rangle$. Define

$$W_{a,b}=X^aZ^b,\qquad ZX=\omega XZ.$$

All indices below are modulo $N$. The exact composition and inverse laws are

$$W_{a,b}W_{c,d}=\omega^{bc}W_{a+c,b+d},\qquad W_{a,b}^{\dagger}=\omega^{ab}W_{-a,-b}.$$

The group commutator is

$$W_{a,b}W_{c,d}W_{a,b}^{-1}W_{c,d}^{-1}=\omega^{bc-ad}I.$$

A trajectory can therefore store a group element $(a,b,m)$ representing $\omega^m W_{a,b}$. Its multiplication law is $(a,b,m)(c,d,n)=(a+c,b+d,m+n+bc)$. Track multiplication order explicitly. The phase records a specific central holonomy; it does not encode arbitrary histories. Magnitude-only retrieval discards this central phase.

For the unitary DFT convention $F_{jk}=N^{-1/2}\omega^{-jk}$,

$$FXF^\dagger=Z^{-1},\quad FZF^\dagger=X,\quad FW_{a,b}F^\dagger=\omega^{-ab}W_{b,-a}.$$

Start with $N=4$ or $8$ and fixed dictionaries. In $N=4$, phase operations are signs and real/imaginary swaps. For a real existing state, distinguish treating it as a complex matrix with zero imaginary part from introducing a paired-channel complex representation: the latter changes dimensions and potentially architecture. Do not silently reinterpret arbitrary real matrices as complex-linear operators.

## 3. Heisenberg Kernel Attention (HKA)

Maintain prototypes $\psi_j\in\mathbb C^N$. Compare an incoming representation $h$ against transformed prototypes using the ambiguity function

$$A(j,a,b)=\langle W_{a,b}\psi_j,h\rangle=(W_{a,b}\psi_j)^\dagger h.$$

For a single candidate $u=W_{a,b}\psi_j$, its optimal complex amplitude in least squares is

$$c=\frac{u^\dagger h}{u^\dagger u},\qquad \epsilon=h-cu.$$

This is exact for nonzero $u$. Select using normalized correlation magnitude or residual energy; preserve complex amplitude for reconstruction. For multiple atoms, use matching pursuit (sequential residual subtraction) or a regularized least-squares fit; independent coefficients are not generally jointly optimal in a nonorthogonal dictionary.

$$\widehat h=\sum_{j,a,b}c_{j,a,b}W_{a,b}\psi_j,\qquad \epsilon=h-\widehat h.$$

Distinguish HKA from HAA: HAA identifies transformations between query/key representations; HKA uses that machinery to explain new observations through persistent reusable prototypes. A practical first version uses a fixed small dictionary and top-1 or top-2 matching, or a differentiable soft mixture during training. Top-k selection and dynamic allocation introduce discrete decisions; use soft routing initially or explicitly test straight-through estimators.

A full dictionary has $KN^2$ candidates. For small fixed subsets, direct dot products suffice. For full Weyl search, each displacement's correlations over modulations can be computed by a DFT. Avoid materializing all transformed vectors where possible.

**Tests:** transformed associative recall, held-out transformations, prototype reuse across contexts, comparison to ordinary cosine dictionary retrieval and random signed-permutation dictionaries. Report reconstruction error and actual downstream retrieval accuracy separately.

## 4. Kernel-tracked SJ-GDA memory

For a state $S_t\in\mathbb C^{d_v\times d_k}$ with affine recurrence

$$S_t=S_{t-1}T_t+U_t,$$

write a factorized approximation

$$S_t\approx\sum_{j=1}^K c_j v_j k_j^\dagger.$$

Right multiplication by $T_t$ exactly transports key factors as $k_j\mapsto T_t^\dagger k_j$, leaving value factors unchanged. Left-side transport, if used, acts on value factors. The full forcing $U_t$ must be taken from the actual SJ-GDA implementation. In a discrete delta rule it can be rank one, but the integrated forcing need not be rank one in all variants; distinguish residual-form writes from the equivalent affine input term. Do not double-count the correction already included in $T_t$.

For example, with decay $D$ followed by normalized-key delta correction,

$$S_t=S_{t-1}D(I-\beta kk^\dagger)+\beta vk^\dagger.$$

A bounded track list can append factors representing $U_t$, then merge, truncate or evict. First use exact low-rank factor updates and periodic SVD/QR-based compression as a reference; later investigate learned prototype dictionaries and trajectory tracking. A fixed rank budget is lossy in general. An associative memory with many independent keys may require high rank.

| Real 64×64 state | Stored factor scalars (excluding metadata) |
|---|---:|
| Dense | 4096 |
| Rank 16 | 2048 |
| Rank 8 | 1024 |
| Rank 4 | 512 |

If amplitudes are stored separately, add their cost; complex factors cost two real scalars per entry. Measure actual bytes and update cost, not only theoretical rank savings. Compare with dense SJ-GDA, ordinary low-rank memory, and equal-byte sparse memory. Rank control or state-dependent merging can break the affine parallel scan; do not assume the current fast training kernel remains usable.

## 5. Exact Weyl representation of recurrent memory

For a square complex $N\times N$ matrix $S$, the complete Weyl basis satisfies

$$\operatorname{Tr}(W_{a,b}^\dagger W_{c,d})=N\delta_{a,c}\delta_{b,d}.$$

Thus

$$s(a,b)=\frac1N\operatorname{Tr}(W_{a,b}^\dagger S),\qquad S=\sum_{a,b}s(a,b)W_{a,b}.$$

This basis change is exact and lossless, not compression by itself. Parseval's identity is $\|S\|_F^2=N\sum_{a,b}|s(a,b)|^2$. For rectangular memory use a compatible square blocking scheme or a separate rectangular operator basis; the simple twisted product below applies to square operators only.

The coefficients can be computed without storing a dense dictionary: for the above convention,

$$s(a,b)=\frac1N\sum_{j=0}^{N-1}S_{j+a,j}\omega^{-bj}.$$

Gather cyclic diagonals and Fourier transform each one. Inversion is the corresponding inverse transform and scatter. This costs $O(N^2\log N)$ rather than evaluating $N^2$ dense trace products.

### Reference PyTorch diagnostics

```python
import torch

def weyl_coeff(S):
    # S: [..., N, N], real or complex
    N = S.shape[-1]
    assert S.shape[-2] == N
    j = torch.arange(N, device=S.device)
    a = j[:, None]
    diag = S[(..., (a+j) % N, j.expand(N, N))]
    return torch.fft.fft(diag, dim=-1) / N

def weyl_inverse(s):
    N = s.shape[-1]
    j = torch.arange(N, device=s.device)
    a = j[:, None]
    diag = torch.fft.ifft(s * N, dim=-1)
    S = torch.zeros_like(diag)
    S[(..., (a+j) % N, j.expand(N, N))] = diag
    return S

def energy_curve(s):
    e = s.abs().square().flatten(-2).sort(dim=-1, descending=True).values
    return e.cumsum(-1) / e.sum(-1, keepdim=True).clamp_min(1e-30)
```

Reference code is intended for correctness and diagnostics, not a fused training kernel. Test on small random matrices before using it on checkpoints.

## 6. Phase-Space Geodesic Delta Attention (PS-GDA)

Define the twisted convolution

$$(s\star g)(p,q)=\sum_{a,b}s(a,b)g(p-a,q-b)\omega^{b(p-a)}.$$

The Weyl symbol of a matrix product is exactly the twisted convolution of the symbols. Therefore the continuous GDA equation

$$\dot S=SG+F$$

becomes

$$\boxed{\dot s=s\star g+f.}$$

For the actual discrete SJ-GDA recurrence, the corresponding exact update is $s_t=s_{t-1}\star t_t+u_t$. This avoids assuming that the split-joint update is identical to one continuous joint generator. The identity symbol $\delta$ is one at $(0,0)$ and zero elsewhere. Define $\exp_\star(g)=\delta+g+g\star g/2!+\cdots$. Its matrix counterpart is the ordinary exponential.

The affine scan remains associative when transitions and writes are token-conditioned independently of the current memory; in symbol space the same algebra holds. State-dependent truncation or kernel matching generally destroys this property.

Dense twisted convolution is not automatically fast. A direct implementation costs $O(N^4)$, versus ordinary dense multiplication at conventional $O(N^3)$. Sparse supports of sizes $K_s,K_g$ can be combined in $O(K_sK_g)$ pair contributions, before collisions and pruning. A sparse or localized symbol must be demonstrated empirically; the current low-rank GDA generator need not have a sparse Weyl symbol. Keep the optimized matrix-space SJ-GDA as the primary control.

## 7. Persistent phase-space kernel tracks

Instead of retaining a full coefficient map at each time, approximate

$$s_t(a,b)\approx\sum_{j=1}^K c_j(t)\psi_j(a-a_j(t),b-b_j(t))+\epsilon_t(a,b).$$

This is the closest literal analogue of the original video idea: track kernels over $(a,b,t)$. The map is complex-valued on a periodic discrete grid. Candidate kernels may be learned complex patches, localized Gabor-like templates, or empirical atoms. Ordinary translations in coefficient space and twisted translations induced by operator multiplication are different: for instance, right multiplication by $W_{c,d}$ sends $s(p-c,q-d)$ to $s(p-c,q-d)\omega^{(q-d)c}$. Retain this phase when modeling algebraic transport.

Begin by tracking coefficient support overlap and fitting translated templates offline. Compare against independent top-k truncation, temporal delta coding, DCT/FFT compression, SVD, and random basis controls at equal actual byte budgets. Count prototypes, indices, complex amplitudes, phase, residuals and trajectory metadata. Temporal smoothness alone does not imply semantic interpretability.

For an online variant, maintain a fixed budget of tracks with amplitudes, displacement, phase and lifetime. Predict the next map, reconcile against the incoming update, allocate only unexplained residuals, and periodically merge or retire tracks. Hard allocation is an inference-first experiment; differentiable soft allocation can be tested later.

## 8. Quantum-mechanical overlap: phase-space operator dynamics

The Weyl representation above is related to characteristic-function/operator-symbol representations of quantum mechanics. It is not necessarily a discrete Wigner function: conventional Wigner symbols involve a further transform and phase convention. No positivity, Hermiticity, unit trace or Born-rule assumption is imposed on neural memory.

A bilateral extension for square memory is

$$\dot S=[\Omega,S]-\tfrac12(DS+SD)+F,$$

with $\Omega^\dagger=-\Omega$, $D\succeq0$. Pure transport has solution $S(t)=e^{t\Omega}S(0)e^{-t\Omega}$ and preserves the Frobenius norm. The dissipative homogeneous term is nonexpansive. In symbol space,

$$\dot s=\omega_s\star s-s\star\omega_s-\tfrac12(d\star s+s\star d)+f.$$

Here $\omega_s$ denotes the symbol of $\Omega$, not the root of unity. The twisted commutator is the exact finite operator-algebra counterpart of the phase-space commutator; the continuous Moyal bracket involves additional conventions and scaling. The analogy to von Neumann evolution is mathematical, not a claim of quantum state simulation.

Bilateral transport changes both the key and value sides and should be tested as a separate architecture. It need not preserve the useful associative write semantics of SJ-GDA without further design.

## 9. Hyperoperation and learned commutators in operator space

The established split-joint interpolation carries over exactly under the full Weyl basis map:

$$U_\lambda=\exp_\star((1-\lambda)f)\star\exp_\star(\lambda(f+g))\star\exp_\star((1-\lambda)g).$$

At $\lambda=0$ this is split composition; at $\lambda=1$ it is joint integration. For small generators the leading bracket coefficient is $(1-\lambda^2)/2$. The LCSP2 counterpart is

$$U=\exp_\star(f+g+\alpha[f,g]_\star),\qquad [f,g]_\star=f\star g-g\star f.$$

The central research question is whether kernel localization or sparsity makes these operations cheaper or gives a useful regularization, not whether the change of coordinates by itself increases expressivity. Truncation can break algebraic identities, unitarity and contractivity. For dissipative memory, preserve stability through a skew-Hermitian plus negative-semidefinite generator construction or explicitly verify the transition norm. The scalar identity–logarithm characterization theorem from the earlier hyperoperation work has not been extended here to noncommutative operator algebras.

## 10. Trajectory engrams and ROG reconciliation

An engram track might store $(j,a,b,m,c,\tau)$: prototype ID, displacement, modulation, central phase, amplitude, and lifetime. Decode as $c\omega^m W_{a,b}\psi_j$. If $c$ is unrestricted complex, the central phase can be absorbed into it; preserve a separate phase only if the architecture explicitly tracks path information or restricts the amplitude convention.

Given an observation $h_t$, compute a best reconstruction $\widehat h_t$ and defect $\epsilon_t=h_t-\widehat h_t$. A normalized novelty criterion is

$$d_t=\frac{\|\epsilon_t\|^2}{\|h_t\|^2+\varepsilon}.$$

Low defect favors reuse/update; high defect favors a new track or residual storage. A fixed threshold is a control; a learned gate can balance reconstruction quality and storage cost. For example, augment the LM objective with $\lambda_r\|\epsilon_t\|^2+\lambda_b\operatorname{cost}(\text{tracks})$; sweep both coefficients, including zero. Do not optimize reconstruction at the expense of downstream language modeling without measuring the trade-off.

ROG interpretation: the query exposes an observer-relative projection; the null space of that projection is inaccessible; reconciliation accounts for the unexplained defect; transport updates the prototype's representation; the Weyl central phase records a particular path-dependent invariant. These are concrete mathematical analogues, not a derivation of physical ROG claims. Orbit equivalence under a group action and the linear query-null fiber are distinct quotient constructions.

## 11. Spectral trajectory analysis and computational structure

For an evolving coefficient or amplitude $c_j(t)$, examine a causal window of its trajectory using Fourier analysis. Periodic signals may reveal reusable transition patterns. Compare against autoregression and simple periodic baselines. Dynamic mode decomposition (DMD) and Koopman-inspired methods are also relevant: fit $Y\approx AX$ from consecutive latent states, then test whether the fitted modes predict unseen states. Fit only on past data; no future-token leakage. The link to Shor's algorithm is the general idea of exposing structure through Fourier representations, not quantum period-finding efficiency or a cryptographic result.

## 12. Experimental roadmap: measure before redesigning

### Stage A: checkpoint diagnostics (highest priority)

1. Instrument trained SJ-GDA checkpoints to save representative recurrent states, transitions and writes across layers, heads, tokens and tasks. Record actual shapes, dtype, orientation and normalization.
2. Compute Weyl symbols and verify round-trip reconstruction, Parseval, and product identities against matrix-space references.
3. Measure energy concentration $E_K=\sum_{i\le K}|s_{(i)}|^2/\sum_i|s_i|^2$ and compare with SVD, DCT/FFT and random orthogonal/unitary basis controls. Use actual equal byte budgets, since complex coefficients and sparse indices have costs.
4. Measure temporal persistence: support Jaccard overlap, amplitude autocorrelation, residual after a best shift/modulation, track lifetimes, and prototype reuse. Compare with shuffled-time controls.
5. Evaluate state truncation both as a one-time perturbation and repeatedly during recurrence. Record validation CE, variable reassignment, protected-key recall and transformed recall. Energy preservation alone does not guarantee useful memory preservation.
6. Analyze transitions and writes independently; memory sparsity does not imply transition sparsity.

### Stage B: lightweight architectural probes

| Arm | Mechanism | Question |
|---|---|---|
| A | Current winning dense SJ-GDA + existing FFN | Baseline |
| B | Low-rank/SVD state | Generic state compression control |
| C | Sparse Weyl state | Does the operator basis aid compression? |
| D | Random-basis sparse state | Is Weyl structure specifically useful? |
| E | Prototype engram + ordinary similarity | Generic prototype reuse |
| F | HKA prototype matching | Does transformation-aware matching help? |
| G | Trajectory engram with phase | Does central phase aid ordered retrieval? |
| H | Trajectory engram without phase | Holonomy ablation |
| I | Kernel-tracked factorized SJ-GDA | Does online tracking preserve recall? |
| J | Sparse PS-GDA | Can symbol-space recurrence be competitive? |
| K | Bilateral phase-space transport | Does value-side evolution help? |
| L | Phase-space LCSP/split-joint | Does structured composition benefit from symbol locality? |

Use the existing rapid small-model test harness first (the prior discussions used d=256, L=6 and 400-step probes), then repeat promising configurations at longer budgets and multiple seeds. Preserve tokenizer, training data, optimizer, architecture and evaluation protocols wherever possible. Compare equal-token and equal-wall-clock/FLOP budgets. Log peak VRAM, throughput, actual deployed bytes, state bytes, residual allocation rate and gradient norms. Include both training and inference costs.

### Stage C: targeted synthetic tests

- Variable reassignment and protected-key recall, with increasing distractor counts and extrapolated lengths.
- Transformed associative recall and held-out operator compositions.
- Closed-path phase tracking, with a phase-sensitive target and a control where phase is irrelevant.
- Persistent prototype reuse across changing contexts, with novel prototypes and collisions.
- Cyclic trajectory prediction and non-Abelian composition (report final-step accuracy, not only all-position accuracy).
- Downstream LM evaluation with identical checkpoints or matched training runs.

## 13. Correctness and engineering gates

Verify Weyl multiplication, inverse, DFT conjugation, transform round-trip and Parseval in FP64, then FP32 and deployment precision. Verify $\mathcal W(AB)=\mathcal W(A)\star\mathcal W(B)$, affine scan parity and backward-gradient parity for any optimized implementation. Check rank truncation residuals and repeated-update drift. Test zero inputs, degenerate prototypes, periodic wraparound, ties, and mixed precision. For soft routing, use stable normalization and monitor collapse. For hard routing, explicitly account for differentiability and training parallelism.

Keep diagnostic storage bounded by sampling heads and windows; do not dump every state of a large training run. Implement sparse support and trajectory bookkeeping only after profiling the dense reference. Existing fast kernels are valuable controls, not disposable infrastructure.

## 14. Literature leads (not an exhaustive novelty review)

Relevant established areas: Mallat and Zhang's matching pursuit with time-frequency dictionaries; Gabor frames and ambiguity functions; finite Heisenberg representations and Weyl operator bases; Wigner–Weyl phase-space representations and twisted convolution; dynamic mode decomposition and Koopman operator methods; vector symbolic architectures/holographic reduced representations; low-rank recurrent fast-weight memory. Search these areas before claiming novelty of HKA or PS-GDA. The proposed integration with the user's specific SJ-GDA, LCSP, Weyl ternary and ROG-inspired architecture is the research hypothesis, not an established literature result.

## 15. Decision criteria and next action

**First action: run Stage A on existing checkpoints without changing the architecture.** If Weyl coefficients are neither concentrated nor temporally persistent relative to controls, do not prioritize phase-space kernel compression. If concentration exists but retrieval is sensitive to truncation, investigate task-aware allocation rather than raw magnitude pruning. If HKA or trajectory engrams improve transformed recall at matched budget, develop those independently of full PS-GDA. Only pursue a new phase-space recurrent kernel if the measured sparsity or locality provides a realistic computational advantage.

The core hypothesis is

$$\boxed{\text{Information}=\text{persistent structure}+\text{transformation}+\text{unexplained residual}.}$$

This is a design principle rather than a universal mathematical identity. The most compelling exact bridge is the Weyl transformation of the existing affine GDA recurrence into a twisted-convolution recurrence. The most important unresolved empirical assumption is whether that representation actually admits useful persistent, compressible kernels. The most useful near-term test is therefore a checkpoint diagnostic, not another large architectural rewrite.
