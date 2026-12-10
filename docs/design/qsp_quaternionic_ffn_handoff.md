# Research handoff: Classical quaternionic signal processing FFNs

**Status:** Experimental proposal, not a validated architecture. **Target:** The existing quaternionic ternary LLM, with expanded FFN width 2688, nominal 0.396 BPW relative to expanded real FFN weights, and SJ-GDA / MultiResCSA / GQA mixers and recursive processing. Keep the current winning configuration as the control; verify its exact settings in the repository. All proposed computation runs on ordinary classical GPUs (initial rapid tests on RTX 3070). No quantum hardware, quantum simulation of many qubits, or claimed quantum speedup is involved.

## 1. Motivation and relationship to the existing research

The current quaternionic FFN obtains substantial weight sharing through structured Hamilton multiplication. Its coordinate-wise SwiGLU has so far been more successful than radial or half-angle gates. A likely limitation of the latter is reducing four independent gate outputs to one scalar. A unit quaternion can instead encode a complete orientation transformation, with an independent amplitude gate providing suppression and amplification. The question is whether a short sequence of input-conditioned quaternion operations supplies useful nonlinear expressivity per stored bit and per FLOP.

Quantum signal processing (QSP) provides an established mathematical precedent: sequences of small SU(2) transformations implement constrained polynomial response functions. SU(2) is isomorphic to the group of unit quaternions, so the relevant operations can be implemented directly using four real numbers. This is a classical borrowing of mathematical structure, not a quantum algorithm.

The proposal also relates to the author's hyperoperation work (operations induced by generators and repeated composition), and Recursive Observer Geometry (ROG: phase-relative observation, complementary gates, reconciliation and recursive transport). The existing split–joint GDA results motivate testing continuous interpolation between noncommuting operator compositions in the FFN. These are conceptual links, not deductions from the original characterization theorems or validation of ROG's physical claims.

## 2. Mathematical foundation

For a bounded scalar signal $x\in[-1,1]$, define

$$W(x)=\begin{pmatrix}x&i\sqrt{1-x^2}\\i\sqrt{1-x^2}&x\end{pmatrix},\qquad R(\phi)=\operatorname{diag}(e^{i\phi},e^{-i\phi}).$$

Both are SU(2) matrices. A degree-$L$ QSP sequence is

$$U_{\boldsymbol\phi}(x)=R(\phi_0)\prod_{j=1}^{L}[W(x)R(\phi_j)].$$

Its matrix elements have constrained polynomial structure: the diagonal is a complex polynomial $P(x)$ of degree at most $L$ and parity $L$; off-diagonal entries contain $\sqrt{1-x^2}$ times polynomials of degree at most $L-1$ and opposite parity. Unitarity constrains their squared magnitudes. Do not assume arbitrary polynomial coefficients or arbitrary activation shapes are accessible with a fixed degree and parity. Real-part readouts, mixed parity branches, and affine output scales expand practical options.

With every phase zero,

$$W(x)^L=\exp(iL\arccos(x)X),\qquad P_L(x)=\cos(L\arccos x)=T_L(x),$$

where $T_L$ is a Chebyshev polynomial. For example, $T_2=2x^2-1$, $T_3=4x^3-3x$, and $T_4=8x^4-8x^2+1$. Noncommuting phase rotations change the response. This motivates an ordinary Chebyshev activation as an essential control: scalar QSP may offer no intrinsic advantage over a direct polynomial evaluation.

### Quaternion realization

Use scalar-first coordinates $(w,x,y,z)$ and standard Hamilton multiplication, with $\mathbf i\mathbf j=\mathbf k$. Choose perpendicular imaginary axes and define

$$w(s)=s+\mathbf i\sqrt{1-s^2},\qquad r(\phi)=\cos\phi+\mathbf k\sin\phi.$$

$$q_L(s)=r(\phi_0)\otimes\prod_{j=1}^{L}[w(s)\otimes r(\phi_j)].$$

This is equivalent to a QSP construction under a consistent SU(2) axis convention. The exact mapping of signs to Pauli matrices depends on that convention; verify against a reference before comparing components. Each intermediate has unit norm in exact arithmetic. All four real coordinates are accessible on a classical device. Unit norm does not guarantee well-conditioned gradients: depth, saturation and initialization still matter.

## 3. Proposed mechanisms

Let $h=W_{up}x$ and $u=W_{gate}x$ denote the existing quaternionic ternary projections (reshape into four-coordinate groups), and $W_{down}$ the existing output projection. Preserve projection widths and scaling in initial tests.

### A. Scalar QSP activation (control and simplest integration)

$$s=\tanh(u/\tau),\quad g=\alpha\operatorname{Re}q_L(s)+b,\quad y=W_{down}(h\odot g).$$

Apply per real coordinate initially to preserve conventional gate dimensionality. Alternative: per quaternion block, but label that separately because it changes gate capacity. Use mixed even/odd depth branches or a residual SwiGLU branch if parity constraints impede the task. Compare to learned Chebyshev polynomials with identical parameter budget, output scaling and signal normalization.

At width 2688, 672 quaternion blocks each with nine phases (depth eight) require 6048 independent phase scalars per FFN; sharing across 16 groups requires only 144, excluding scales. Per-coordinate phases instead require 24192 scalars without sharing. Account for these explicitly.

### B. Quaternion-valued QSP gate (priority)

Construct a signed invariant signal and a separate amplitude:

$$p=\frac{\langle h,u\rangle}{\sqrt{\|h\|^2+\epsilon}},\qquad s=\tanh(\alpha p+b),$$

$$a=\operatorname{SiLU}(p)\quad\text{(initial candidate)},\qquad f(h,u)=a\,[h\otimes q_L(s)].$$

The amplitude can alternatively use a learned projection of invariant features such as $\|h\|,\|u\|,\langle h,u\rangle$. Test a unit-amplitude variant as a diagnostic only; it cannot suppress or amplify the value norm. The signed amplitude candidate can vanish and grow, unlike a bounded half-angle gate.

Under common **left** multiplication by a unit quaternion $r$, the dot product and norms are invariant. If the amplitude and QSP controls are invariant, associativity implies

$$f(r\otimes h,r\otimes u)=r\otimes f(h,u).$$

Right multiplication by the generated gate is essential for this particular symmetry. This proves equivariance of the gate, not of the entire FFN: arbitrary left Hamilton-weight projections, coordinate normalization, biases and residual mixing may fail the same symmetry. A single invariant scalar still bottlenecks information; B should not be described as automatically restoring four independently controllable gate degrees of freedom.

### C. Multivariate quaternionic signal processing (QnSP; priority)

Relax strict univariate QSP. Generate several independent signals $s_j$ and fixed or learned unit imaginary axes $\mathbf n_j$:

$$g_j=\exp(\theta_j(s_j)\mathbf n_j)=\cos\theta_j+\mathbf n_j\sin\theta_j,$$
$$q=\prod_{j=1}^{L}[g_j\otimes r_j],\qquad f(h,u)=a(h,u)h\otimes q.$$

Example:

$$e^{a\mathbf i}e^{b\mathbf j}=\cos a\cos b+\mathbf i\sin a\cos b+\mathbf j\cos a\sin b+\mathbf k\sin a\sin b.$$

Reversing the order reverses the sign of the cross term. This produces multiplicative and order-sensitive features without explicit dense higher-order tensors. Unlike strict QSP, multivariate QnSP does not automatically inherit its polynomial synthesis theorem. Use different invariant signals (norms, dot products, and invariant pairwise features from nearby groups) for an equivariant version; use coordinate projections for an unconstrained version. Compare against ordinary low-rank multiplicative gating with matched compute.

Start with L=2,4; only extend to 8 if useful. A useful initialization is a residual mixture of baseline SwiGLU and the experimental output, with small but nonzero experimental weight. Also test direct replacement to avoid mistaking residual ensembling for a benefit.

## 4. Hyperoperation-inspired extensions

### 4.1 Signal-coordinate deformation

$$\widetilde\Psi_\kappa(p)=(1-\kappa)p+\kappa\operatorname{sgn}(p)\log(1+|p|),\quad s=\tanh(\widetilde\Psi_\kappa(p)/\tau).$$

This is an engineering signed extension of the identity–logarithm generator, not necessarily real analytic at zero or covered by the original theorem. Test only after the simpler construction; it may be redundant with flexible scalar gates, as suggested by earlier scalar HDA experiments.

### 4.2 Split–joint composition (most direct link to SJ-GDA)

For imaginary quaternion generators $A,B$ and $\lambda\in[0,1]$,

$$U_\lambda=e^{(1-\lambda)A}e^{\lambda(A+B)}e^{(1-\lambda)B}.$$

At zero this is split $e^Ae^B$; at one it is joint $e^{A+B}$. Every factor is a unit quaternion. A fixed midpoint and learned interpolation initialized at midpoint should both be tested. The leading split versus joint discrepancy involves $[A,B]=AB-BA$, which equals twice the vector cross product for imaginary quaternions. Measure commutator magnitudes and order-swap sensitivity; compare to a simple symmetric split as well. No benefit is implied by the interpolation alone.

### 4.3 Fractional operation counts

$$q^\lambda=\exp(\lambda\log q)=\cos(\lambda\theta)+\mathbf n\sin(\lambda\theta).$$

Learn the effective transformation strength directly via the generator $\theta\mathbf n$, avoiding a quaternion log and its branch issues near $-1$. This is an instance of scaling generator coordinates, conceptually related to $[n]_\Phi(x)=\Phi^{-1}(n\Phi(x))$ in the earlier research.

## 5. ROG-inspired observation and complementary gates

For normalized $q=(q_0,q_1,q_2,q_3)$, the readout

$$p=q_0^2+q_3^2,\qquad 1-p=q_1^2+q_2^2$$

is a complementary pair of bounded gates in the chosen axis convention. It generalizes the previous single half-angle response into a sequence-conditioned response. Could route between two FFN branches or gate recurrent refinement; keep total branch FLOPs controlled. Probability-like normalization does not make the mechanism quantum or establish a physical Born-rule derivation. Since these gates are bounded and nonnegative, use independent amplitude modulation when required. A negative result with prior half-angle gates warrants caution.

## 6. Reference PyTorch implementation

The following uses real tensors only. Signals have shape `[..., groups]`; phases are broadcastable to `[..., groups, L+1]`. For group-shared phases, explicitly gather the phase bank by group index. This reference is not a fused implementation.

```python
import torch
import torch.nn.functional as F

def hamilton(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ), dim=-1)

def phase_quat(phi):
    z = torch.zeros_like(phi)
    return torch.stack((phi.cos(), z, z, phi.sin()), -1)

def qsp_quaternion(signal, phases):
    # signal is pre-tanh; evaluate sech smoothly at zero.
    x = signal.tanh()
    sech = torch.exp(-torch.logaddexp(signal, -signal)) * 2
    z = torch.zeros_like(x)
    w = torch.stack((x, sech, z, z), -1)
    q = phase_quat(phases[..., 0])
    for j in range(1, phases.shape[-1]):
        q = hamilton(hamilton(q, w), phase_quat(phases[..., j]))
    return q

def quaternion_gate(h, u, phases, alpha=1., bias=0., eps=1e-6):
    # h and u already shaped [..., groups, 4]
    p = (h*u).sum(-1) / (h.square().sum(-1)+eps).sqrt()
    q = qsp_quaternion(alpha*p+bias, phases)
    return F.silu(p).unsqueeze(-1)*hamilton(h, q)

def exp_imag(v):
    # v: [..., 3]; sinc convention is sin(pi*x)/(pi*x)
    t = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cat((t.cos(), torch.sinc(t/torch.pi)*v), -1)

def split_joint(a, b, lam):
    return hamilton(hamilton(exp_imag((1-lam)*a),
                              exp_imag(lam*(a+b))),
                     exp_imag((1-lam)*b))
```

Implementation note: the smooth logaddexp form of sech avoids the artificial absolute-value cusp in an alternative implementation. Prefer FP32 accumulation for the small quaternion chain when training in low precision. Avoid explicit arccos or sqrt(1-tanh²) at saturated signals. Test gradients at zero and extreme inputs. The reference has not been executed in the target repo.

## 7. Low-bit geometric instructions

After continuous-phase performance is established, try $\phi_j=\alpha_j c_j$, $c_j\in\{-1,0,1\}$, with shared learned magnitudes and straight-through training or quantization-aware fine-tuning. Alternatively use a small learned rotation dictionary with fixed-width indices. Compare continuous phases, fixed random phases and quantized phases at the same depth. Include scales, dictionary, routing and phase storage in deployment accounting. 0.396 BPW describes idealized existing expanded quaternion FFN matrices, not the total model or these new parameters.

A fused implementation can keep four accumulators per block in registers, precompute fixed phase sine/cosine at inference, and avoid materializing intermediate matrices. Forward and backward costs must be measured; operator depth increases arithmetic and sequential dependency. A direct Chebyshev recurrence may be substantially faster for scalar-only readout.

## 8. Experimental plan

Use the current winning architecture and identical data order, tokenizer, batch, optimizer, LR schedule, token budget, evaluation split and precision. Keep attention and recursive passes fixed. First screen using the established roughly five-minute experiments; repeat promising arms across at least three seeds and longer schedules. Report both equal-token and equal-wall-clock/FLOP results. Do not select based on a single small CE difference.

| Arm | Change | Main purpose |
|---|---|---|
| A | Current quaternionic coordinate SwiGLU | Baseline |
| B | Learned Chebyshev scalar activation | Non-geometric polynomial control |
| C | Scalar QSP, L=4 | Parameterization test |
| D | Unit quaternion gate, L=4 | Orientation-only diagnostic |
| E | Quaternion QSP + signed amplitude, L=4 | Full gate candidate |
| F | Multivariate QnSP, L=2/4 | Cross-feature interactions |
| G | QnSP L=8 | Composition scaling |
| H | Split–joint QnSP, lambda=0,.5,1 then learned | Interpolated operation |
| I | Ternary phases | Instruction storage |
| J | Ordinary multiplicative gate / extra FFN at matched FLOPs | Compute control |
| K | Direct Hamilton gate without chain | Is sequence composition necessary? |
| L | Complementary squared-coordinate routing | ROG readout |

Priority: A/B/C/E/F/K, then H if composition contributes. Keep a baseline with same extra parameters and normalization where possible. For multivariate arms compare order-swapped and commuting-axis versions; retrain controls as well as doing inference interventions.

### Correctness tests

1. Hamilton product against explicit quaternion matrix multiplication; associativity, identity and norm multiplicativity in FP64.
2. Quaternion QSP versus independent SU(2) reference with matched axis convention. Zero phases must give real part $T_L(\tanh(signal))$.
3. Norm drift across depths and dtypes; finite outputs and gradients for zero, very large positive/negative and random inputs.
4. Autograd gradient check and fused/unfused forward AND backward parity.
5. Test common left-action equivariance of B numerically with random unit quaternions; report full-FFN equivariance separately if desired.
6. Split–joint endpoint equality, continuity and unit norm; commuting generators must produce the same result at all lambda values.
7. Complementary readout sums to one within precision tolerance.
8. Group broadcasting, causality (no sequence mixing in this FFN), and checkpoint serialization tests.

### Metrics

- Validation CE/PPL, loss per token and per second, throughput and peak VRAM.
- Independent trainable coefficients, actual packed inference bytes and expanded width; report activation memory separately.
- Phase distribution, amplitude saturation, norm drift, gradient statistics, commutator magnitude, learned lambda and branch utilization.
- Synthetic tasks: multiplication/composition of bounded signals, modular arithmetic, permutation composition, variable binding, held-out lengths and combinations. QSP's bounded polynomial response does not itself guarantee symbolic reasoning.
- Ablate composition depth, axis diversity, shared vs independent phase groups, amplitude and residual mixture.

## 9. Decision criteria and research questions

Proceed if a variant reproducibly improves quality at comparable stored bytes and competitive compute, or provides measurable task-specific capability not explained by a conventional polynomial/multiplicative control. If scalar QSP loses to Chebyshev, retain that finding and focus on quaternion-valued/multivariate variants. If direct Hamilton gating matches the chain, prefer the simpler mechanism. If equivariance hurts quality, consider learned symmetry breaking rather than imposing it everywhere. If longer sequences provide no gains, avoid adding sequential overhead.

The larger hypothesis is that nonlinear capacity can scale through compact geometric instruction sequences rather than solely dense FFN width. It is not established by QSP theory or by the current quaternionic FFN results. Architectural novelty requires a literature review covering classical quaternion neural networks, unitary networks, learnable polynomial activations, QSP-inspired ML, geometric gating and structured low-bit operators. A starting reference for established QSP mathematics is Gilyén et al., *Quantum singular value transformation and beyond* (arXiv:1806.01838); this note is a design handoff, not a fresh literature survey.

**Requested deliverable from the implementing agent:** reproduce the control; implement the reference gate and correctness tests; run the prioritized controlled arms; return raw metrics/configs/seeds, compute/storage accounting, and a recommendation on whether to proceed with QnSP, split–joint interpolation or instruction quantization. Preserve negative results. No changes to the production architecture until the isolated mechanism is evaluated.
