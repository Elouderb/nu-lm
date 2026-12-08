# Recursive Observer Geometry × Geometric Latent Attention
## Research handoff: observer quotients, reconciliation, transport, and algebraic computation

**Status:** Experimental architecture proposal; mathematical identities are distinguished from architectural hypotheses and physical interpretations. Companion to `geometric_ternary_ffn_handoff.md`. Target: initial small-model experiments, followed by a roughly 500M-parameter model.

## 1. Origin and motivation

Recursive Observer Geometry (ROG) is an earlier mathematical physics research program exploring whether familiar geometric and physical structures can be reconstructed from observer-relative representations, recursive observation, reconciliation between perspectives, and consistency of transport. Its investigated directions include half-angle probability laws associated with quantum measurement, Bloch geometry, observer-relative clocks, spacetime signatures and symmetry groups. These are research objectives and reported derivations, not established new physical laws. This handoff is based on the conversation's account of ROG, not a fresh audit of the original manuscripts or Lean proofs.

The current neural architecture project independently arrived at related mathematics through a different problem: unifying Mamba-style continuous state evolution with KDA-style associative correction, and then building a low-bit FFN that respects the geometry of its latent representations. Exponential Delta Attention (EDA), its low-rank rotational specialization Geodesic Delta Attention (GDA), and structured ternary FFNs provide a concrete computational setting in which to test ideas inspired by ROG without assuming its physical interpretation is correct.

A separate prior mathematical program investigates continuous interpolation between arithmetic operations through generators and preservation constraints, including identity/logarithmic generator characterizations and Lambert W representations. The connection here is methodological: interpolate or constrain generators rather than merely mixing outputs. Those scalar characterization theorems do not automatically extend to noncommutative matrix generators.

**Central hypothesis:** A recurrent model may benefit when retrieval is treated as an observer-relative quotient, writing as reconciliation, computation as geometric transformation, and additional reasoning as state-dependent refinement. Test these claims separately.

## 2. Existing EDA/GDA baseline

Let $S\in\mathbb R^{d_v\times d_k}$ be a recurrent memory, $k,q\in\mathbb R^{d_k}$ keys and queries, and $v\in\mathbb R^{d_v}$ a value. EDA is

$$\dot S=SA+\eta(v-Sk)k^\top+B=SG+F,$$
$$G=A-\eta kk^\top,\qquad F=\eta vk^\top+B.$$

For coefficients held fixed during an interval $\Delta$,

$$S^+=Se^{\Delta G}+\Delta F\varphi_1(\Delta G),\qquad \varphi_1(X)=\sum_{n=0}^\infty\frac{X^n}{(n+1)!}.$$

Readout is $y=S^+q$. With $A=B=0$ and unit $k$, the standard delta rule is recovered with $\beta=1-e^{-\eta\Delta}$. With $\eta=0$ and independent forcing $B$, this is a linear state-space flow (not automatically the exact Mamba-3 implementation).

GDA sets $B=0$ and

$$A=\Omega-\gamma I,\qquad \Omega=ab^\top-ba^\top,\qquad \gamma\ge0.$$

The non-isotropic generator $G_0=\Omega-\eta kk^\top$ has rank at most three. With orthonormal $Q$ spanning $a,b,k$ and $M=Q^\top G_0Q$,

$$e^{\Delta G}=e^{-\gamma\Delta}[I+Q(e^{\Delta M}-I)Q^\top].$$

For the homogeneous flow, $d\|S\|_F^2/dt=-2\gamma\|S\|_F^2-2\eta\|Sk\|^2\le0$. This does not guarantee bounded forced dynamics or training stability. The joint exponential differs from split rotation and correction when the operators do not commute. In particular $[\Omega,kk^\top]=uk^\top+ku^\top$ with $u=\Omega k$.

## 3. Observer quotients and refinement fibers

Define an observer as a readout map $\pi_k(S)=Sk$. Two states are equivalent for that observer iff

$$S\sim_k S'\iff (S-S')k=0.$$

For nonzero $k$, the fiber is $S+\ker\pi_k$, of dimension $d_v(d_k-1)$. At $d_k=d_v=64$, the 4096-dimensional state has a 64-dimensional readout and a 4032-dimensional invisible fiber. This is linear algebra, not a claim of 4032 independently usable memory slots.

For unit $k$, write $P=kk^\top$ and decompose

$$S=SP+S(I-P).$$

The first term is determined by the readout; the second is invisible to it. With multiple observer directions collected in a matrix $K$, use $P_K=KK^+$ (Moore–Penrose pseudoinverse) to project onto their span. A rank-$r$ observation exposes $d_vr$ dimensions.

### Reconciliation as minimum-change writing

The discrepancy $e=v-Sk$ is the reconciliation defect. For unit $k$, the exact minimum-Frobenius-norm update satisfying $(S+\delta S)k=v$ is

$$\delta S=ek^\top.$$

For arbitrary nonzero $k$, divide by $\|k\|^2$. A partial correction $\beta ek^\top$ scales the defect by $1-\beta$ and preserves $S(I-P)$ exactly. This property already exists in DeltaNet; the novel experiment must add something beyond merely naming it a quotient.

### Proposed extensions

- Protect the span of previously important keys: with projector $P_H$, set $u=(I-P_H)k$. For $u\ne0$, use $\delta S=e u^\top/\|u\|^2$, which writes the new association while preserving $SP_H$. Near-zero $u$ is a conflict: use regularization, relax protection, or route elsewhere rather than divide by zero.
- Learn a second query when the first readout is insufficient; evaluate whether multiple complementary observations improve binding and reasoning.
- Measure fiber leakage $\|(S^+-S)(I-P)\|_F$ in isolated correction and full GDA. Rotation and global decay do not preserve the fixed query fiber in general; this is a feature to measure, not an invariant to assume.
- Compare protected memory against standard delta, GDA and equally budgeted extra heads. Protection consumes state and may prevent useful updates.

## 4. Transport, gauge covariance and holonomy

ROG's direct-versus-recursive transport idea suggests studying how latent representations change along different computational paths. For pure rotations $R_i=e^{\Omega_i}\in SO(d)$, the loop

$$H=R_1R_2R_1^{-1}R_2^{-1}$$

is generally nonidentity. With small generators, $\log H=[\Omega_1,\Omega_2]+O(\epsilon^3)$. This group commutator is a holonomy-like algebraic primitive; a literal geometric holonomy requires a defined connection and loop in a base space.

For column-vector transport, two paths with common endpoints have $T_{\rm rec}=T_3T_2T_1$ and $T_{\rm dir}$. Define $D=T_{\rm rec}-T_{\rm dir}$ or, if invertible, $H=T_{\rm dir}^{-1}T_{\rm rec}$. In recurrent right-multiplication conventions, reverse the product convention as appropriate. Use actual task semantics: two paths are not always supposed to agree. A consistency loss should apply only to paths known or learned to be equivalent; other loops may encode meaningful order dependence.

### Coordinate frames

For latent key and value frames $U_t,V_t$ orthogonal, let

$$k'=Uk,\quad q'=Uq,\quad v'=Vv,\quad S'=VSU^\top.$$

Then $S'q'=VSq$. The generator transforms as $G'=UGU^\top$ in a fixed frame, and $F'=VFU^\top$. For frame changes across tokens, transport $T_{t,s}'=U_tT_{t,s}U_s^{-1}$ for column vectors. In continuous time a moving frame introduces connection terms; simply conjugating $G$ is insufficient. For instance $\dot S'=V\dot S U^\top+\dot V V^\top S'-S'\dot U U^\top$.

**Important integration issue:** GDA rotates key space, while the FFN acts on value/residual space. A shared dimension alone does not identify them. Options: use an explicit learned orthogonal intertwiner $L$ with $R_v=L R_k L^\top$; restrict both modules to a shared block geometry; or transport both spaces with a bilateral flow. A bilateral equation $\dot S=A_vS+SG_k+F$ has homogeneous solution $e^{\Delta A_v}Se^{\Delta G_k}$ for frozen coefficients; its forcing integral must be derived separately.

### Tests

Train on permutation composition, order-sensitive symbol transformations, inverse/commutator loops, and tasks with equivalent alternate paths. Log $\|H-I\|_F$, readout disagreement, and task accuracy. Prefer direct difference or orthogonal-only loops rather than inverting a heavily damped transition. Full GDA transitions are invertible at finite coefficients but inversion may amplify numerical error; affine forcing also needs accounting if comparing complete memory maps.

## 5. Recursive clocks and defect-driven refinement

The learned integration duration $\Delta_t$ is an analogue of an internal computational clock, not a physical time reconstruction. A possible state-dependent controller is

$$e^{(n)}=v^{(n)}-S^{(n)}k^{(n)},\qquad \Delta^{(n)}=\Delta_{\max}\,\sigma(f_\theta(x,e^{(n)})).$$

Perform a bounded number of refinements and optionally stop when a calibrated defect is small. Recompute keys, values, gates or generators after each refinement; repeated exact integration of a frozen affine flow is equivalent to a single longer step by the semigroup property and does not add new computational structure.

Prototype: start with 1–4 fixed iterations; recompute projections from the evolving readout; use a learned halting head only after the fixed-depth test works. Compare with equal-FLOP fixed loops and longer single steps. Include a compute penalty for adaptive halting. A small associative defect does not establish correct reasoning, and repeated writes may destroy memory. Consider a temporary scratch state with one final committed write.

## 6. Half-angle and Bloch-style geometric gates

An identity discussed in the prior physics reconstruction is

$$\zeta(z)=\frac{1+z^2}{2},\qquad z=e^{i\theta/2},\qquad |\zeta|^2=\cos^2(\theta/2).$$

The complementary expression $(1-z^2)/2$ has squared magnitude $\sin^2(\theta/2)$. For unit complex scalars $z,w$ with relative phase $\theta$,

$$g_+(z,w)=\frac{1+\operatorname{Re}(\bar zw)}2,\qquad g_-=1-g_+.$$

The gates are in $[0,1]$, sum to one, and are invariant to a common phase rotation. More generally, with real unit vectors the same formula is a rescaled cosine similarity. This offers a low-cost baseline; it is not itself a new probability law or quantum operation.

For a Bloch-ball parameter $r\in\mathbb R^3$, $\|r\|\le1$, and unit $n$,

$$g_\pm(n,r)=\frac{1\pm n\cdot r}{2}.$$

Here $\|r\|$ controls preference strength. Classical implementation: normalize query $n$ and use $r=u/\sqrt{1+\|u\|^2}$ for a smooth bounded vector. For complex gating normalize magnitudes with an epsilon and define behavior at zero explicitly (e.g. neutral gate). Near-zero vectors and saturated aligned gates need gradient tests.

Potential uses: interpolate two FFN branches $g_+h_1+g_-h_2$, control associative write rate, route between rotation and correction, or blend persistent and scratch memory. Compare against sigmoid dot-product gates, standard cosine gates, and parameter-matched SwiGLU. Do not conflate the full Bloch sphere with the one-dimensional circle of scalar complex phases.

## 7. Shared algebraic FFN: complex, dual, split-complex and quaternionic

The preceding handoff proposes $j_\kappa^2=\kappa$ with structured multiplication

$$M_\kappa(a,b)=\begin{pmatrix}a&\kappa b\\b&a\end{pmatrix},\qquad J_\kappa^2=\kappa I.$$

At $\kappa=-1,0,+1$ the algebras are complex, dual, split-complex respectively. Their pure generator exponentials are circular rotations, shears, and hyperbolic boosts. The preserved quadratic form for $e^{\theta J_\kappa}$ is $x^2-\kappa y^2$ (for $\kappa=0$ degenerate; check coordinate convention: with the matrix above the invariant is $x^2-\kappa y^2$). For nonzero $\kappa$, its magnitude can be absorbed by rescaling a basis coordinate, so signs and degeneration matter intrinsically; learned magnitudes can still matter under fixed network coordinates and normalization.

With ternary $a,b$, complex blocks use two trits per four expanded real entries. The theoretical packed rate is $\log_2(3)/2\approx0.7925$ bits per expanded entry, excluding scales, metadata, alignment and nonternary parameters. This is a structural constraint, not an equivalently expressive dense matrix.

Complex radial gating $f(z)=z g(|z|^2)$ with real $g\ge0$ preserves phase. Complex-linear layers, compatible normalization and such activations yield common global $U(1)$ equivariance when biases and other components respect it. Arbitrary independent channel phases and arbitrary GDA plane rotations are not automatically supported. Token logits need invariant readout if the symmetry is intended end-to-end.

Quaternion multiplication $q=a+bi+cj+dk$ has real left-multiplication block

$$L(q)=\begin{pmatrix}a&-b&-c&-d\\b&a&-d&c\\c&d&a&-b\\d&-c&b&a\end{pmatrix}.$$

Four ternary coefficients represent sixteen expanded entries: theoretical rate $\log_2(3)/4\approx0.3962$ bits per expanded entry. Unit quaternions form $SU(2)$ and act by conjugation as the double cover of $SO(3)$ rotations on imaginary quaternions. Left multiplication instead acts on the four-real-dimensional quaternion space. Do not conflate these actions. Quaternion-linear layers with left multiplication commute with a common right unit-quaternion action; radial gates preserve that equivariance. Test quaternion structure against equally sized complex and real models before combining with GDA.

## 8. Hermitian/Lorentz geometry from ROG

The prior ROG work considered the standard correspondence between positive semidefinite $2\times2$ complex Hermitian matrices and the future Lorentz cone. Let

$$X=tI+x\sigma_x+y\sigma_y+z\sigma_z,$$
$$\sigma_x=\begin{pmatrix}0&1\\1&0\end{pmatrix},\quad\sigma_y=\begin{pmatrix}0&-i\\i&0\end{pmatrix},\quad\sigma_z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}.$$

Then $\det X=t^2-x^2-y^2-z^2$, and $X\succeq0$ iff $t\ge\sqrt{x^2+y^2+z^2}$. Trace-one positive matrices correspond to $X=(I+r\cdot\sigma)/2$, $\|r\|\le1$.

Congruence $X'=AXA^\dagger$ preserves positivity. For $A\in SL(2,\mathbb C)$ it preserves determinant and realizes proper orthochronous Lorentz transformations via a double cover; for $A\in SU(2)$ it preserves trace and rotates the Bloch vector. General $A$ changes trace and determinant. This is classical matrix algebra; no quantum hardware or physical spacetime interpretation is required.

### Prototype Hermitian FFN

Encode each four-channel group as $(t,r)$ with $t=\sqrt{\|r\|^2+\epsilon}+\operatorname{softplus}(s)$; this ensures cone membership but restricts the representable signed features. Alternatively use a separate cone-valued branch rather than forcing the entire residual stream into the cone.

Parameterize $A=e^C$ with traceless complex $C=\sum_i(\alpha_i+i\beta_i)\sigma_i$, where real $\alpha_i$ produce boost-like generators and $\beta_i$ produce rotations. Low-bit coefficients plus learned scale/input-dependent steps are possible. Apply congruence, optional positive rescaling, then decode or retain the cone representation. For mixtures, nonnegative sums preserve the cone; arbitrary signed linear combinations do not.

An associated flow is $\dot X=CX+XC^\dagger$ for constant $C$, giving $X(t)=e^{tC}X(0)e^{tC^\dagger}$. This is a natural bridge to bilateral GDA-style generators, but the memory correction term must separately preserve positivity if applied to Hermitian states. Standard delta writes need not do so.

Boosts can amplify Euclidean norms exponentially even while preserving the Lorentz invariant. Cap generator magnitudes/steps, monitor condition numbers, and test normalization. Trace normalization preserves positivity but changes the determinant and generally removes the original Lorentz scale. Treat this as a later experimental branch, not a prerequisite to testing GDA.

## 9. Architecture map and integration order

| ROG concept | Neural implementation | Status |
|---|---|---|
| Observer quotient | Linear query map and affine fiber | Exact identity |
| Reconciliation | Delta correction / protected updates | Exact baseline; proposed extension |
| Recursive transport | Frame-covariant latent maps | Mathematical construction |
| Holonomy | Group commutators and alternate path defects | Proposed diagnostic/objective |
| Recursive clocks | Learned steps and state-dependent loops | Hypothesis |
| Half-angle/Bloch geometry | Normalized relative-alignment gates | Exact identity; utility untested |
| Stabilizer groups | Shared equivariance constraints | Requires explicit implementation |
| Lorentz cone | Hermitian positive latent branch | Exact correspondence; utility untested |
| Algebraic interpolation | Generator/algebra families | Mathematical design methodology |

Recommended staged build: retain a conventional residual backbone and GDA reference first. Add geometric FFN and relative alignment gating independently. Then add quotient-aware memory, refinement, and explicit transport. Quaternionic and Hermitian branches come later. Do not change all blocks at once.

## 10. Experimental plan and acceptance criteria

| ID | Variant | Primary question |
|---|---|---|
| A0 | Real ternary FFN + conventional delta/KDA | Baseline |
| A1 | GDA + same FFN | Joint generator benefit |
| A2 | Split rotation/correction + same projections | Does joint integration matter? |
| B1 | Complex ternary FFN, standard activation | Structural compression |
| B2 | Complex ternary FFN, radial activation | Phase preservation |
| B3 | B2 + relative-phase gate vs matched cosine/sigmoid | Gating usefulness |
| C1 | A1 + protected observer subspace | Interference reduction |
| C2 | A1 + complementary queries | Multiple perspectives |
| D1 | State-dependent refinement vs fixed loops | Defect-guided computation |
| D2 | Explicit frame transport/path objective | Path consistency |
| E1 | Quaternion ternary FFN | Noncommuting algebraic structure |
| E2 | Hermitian cone branch | Rotational/boost geometry |
| F1 | Best validated modules combined | End-to-end interaction |

Begin with synthetic tasks and small 30–100M language models, then scale promising variants toward 500M. Use identical tokenizers, datasets, seeds, training-token budgets and evaluation sets where feasible. Report matched expanded width, independent parameter count, actual packed bytes, FLOPs, wall time and peak memory; no single matching criterion is sufficient for structured weights.

Tasks: associative recall and reassignment, multi-query retrieval, protected-key interference, permutation composition, modular arithmetic, equivalent-path consistency, long-context extrapolation, language modeling and reasoning. Record validation loss, bits per byte if tokenizers differ, throughput, latency and memory. Multiple seeds and uncertainty estimates are important.

Diagnostics: rotation strength, normalized commutator strength, gate distributions, key/plane alignment, memory singular spectrum, fiber leakage, readout defects, refinement steps, frame covariance residual, cone violation rate and Euclidean norm growth. Nonzero commutators show noncommutativity is present, not that it improves predictions; intervene or ablate to establish usefulness.

### Correctness tests before training

1. Compare reduced GDA update and gradients against dense FP64 matrix exponentials; include rank-deficient and nearly collinear $a,b,k$, small/large steps and zero rates. Use augmented block exponential or stable series for $\varphi_1$ rather than explicit inverse near singularity.
2. Verify delta endpoint, homogeneous contraction and semigroup property for frozen coefficients; test affine forcing separately.
3. Verify pure correction preserves the invisible fiber and protected updates preserve $SP_H$; test conflict fallback.
4. Verify transport covariance numerically under random frame changes and compare direct versus composed paths in known examples.
5. Verify complex/quaternion block multiplication and radial equivariance; verify ternary quantization and actual packed representation separately.
6. Verify gate range/complementarity, invariance and finite gradients at zero inputs.
7. Verify Hermitian positivity, determinant invariance for unit determinant maps, trace invariance for unitary maps, and bounded numerical behavior of boosts.
8. Benchmark kernels independently; do not assume low-rank asymptotics imply faster hardware execution or efficient chunk-parallel training.

## 11. Mathematical follow-up and scope

Potential formal work includes characterizing admissible generators under contractivity, rank limits, observer-fiber preservation and equivariance; studying noncommuting interpolations; determining when path defects are invariant or covariant; and formalizing exact identities in Lean. For example the homogeneous Euclidean contraction constraint is equivalent to $G+G^\top\preceq0$ when required for every initial state. Fiber preservation adds separate restrictions and may conflict with unrestricted rotations. These are concrete theorem targets rather than established extensions of the prior scalar interpolation theorem.

The initial priority is the smallest falsifiable experiment: GDA versus split rotation and correction, followed by a phase-compatible ternary FFN and quotient-aware memory protection. The more elaborate ROG ideas should earn their place through controlled ablations. A successful neural architecture would demonstrate computational utility of these mathematical structures, not validate ROG's physics claims. Conversely, a negative result would not disprove its mathematical identities or physical hypotheses.

**Outstanding limitations:** no fresh manuscript verification, literature novelty review, code execution, or benchmark results were performed for this handoff. Names are provisional. The proposed transport, halting and cone modules require further design and validation. Einsteinian numbers were interpreted provisionally as split-complex in the preceding handoff; confirm terminology with the author before publication.
