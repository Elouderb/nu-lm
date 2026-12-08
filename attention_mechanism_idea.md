# Exponential and Geodesic Delta Attention
### A Continuous-Time Unification of State-Space Dynamics and Associative Memory

## Abstract

We propose a family of recurrent latent attention mechanisms that unify the continuous-time dynamical systems underlying modern state-space models, particularly Mamba-3, with the error-correcting associative memory mechanisms underlying DeltaNet and Kimi Delta Attention (KDA).

The proposed construction, **Exponential Delta Attention (EDA)**, formulates associative memory as a continuous matrix differential equation whose generator simultaneously incorporates rotation, dissipation, and error-directed memory correction.

A specialized extension, **Geodesic Delta Attention (GDA)**, introduces token-dependent, low-rank skew-symmetric generators, permitting dynamic rotations within learned latent subspaces. This construction admits exact integration using small matrix exponentials while retaining fixed-size recurrent memory and the asymptotic recurrent computational complexity of delta-rule attention.

The framework establishes a continuous mathematical connection between state-space dynamics and associative memory, with potential applications to state tracking, contextual reasoning, variable binding, and persistent latent memory.

---

## 1. Motivation

Contemporary recurrent language model architectures generally approach latent memory through two distinct mathematical paradigms.

State-space models treat memory as the evolving state of a dynamical system:

\[
\dot S=SA+B.
\]

Delta-rule architectures treat memory as an adaptive associative function:

\[
S_t=S_{t-1}+
\beta_t(v_t-S_{t-1}k_t)k_t^\top.
\]

Mamba-3 introduces rotational dynamics through complex-valued state transitions, enabling richer temporal representations. KDA introduces channel-dependent decay and targeted error-correcting memory updates.

Although both architectures maintain fixed-size recurrent states, their respective strengths arise from different mechanisms:

- State-space models emphasize the evolution of existing information.
- Delta-rule models emphasize the correction and retrieval of stored associations.

Rather than combining these mechanisms through separate layers or sequential transformations, we seek a common generator from which both mechanisms emerge.

---

## 2. Exponential Delta Attention

### 2.1 Continuous associative memory

Let the recurrent memory state be

\[
S\in\mathbb R^{d_v\times d_k},
\]

with key, value, and query vectors

\[
k,q\in\mathbb R^{d_k},
\qquad
v\in\mathbb R^{d_v}.
\]

Define the associative memory objective:

\[
\mathcal L(S)=\frac12\|Sk-v\|^2.
\]

Its gradient is

\[
\nabla_S\mathcal L=(Sk-v)k^\top.
\]

The corresponding continuous gradient flow is

\[
\dot S=\eta(v-Sk)k^\top,
\]

where \(\eta\geq0\) controls the rate of associative correction.

Introduce an independent state-space generator \(A\) and optional input forcing \(B\):

\[
\boxed{
\dot S=SA+\eta(v-Sk)k^\top+B.
}
\]

Rearranging yields

\[
\dot S=SG+F,
\]

where

\[
G=A-\eta kk^\top,
\]

\[
F=\eta vk^\top+B.
\]

This is a nonhomogeneous linear matrix differential equation.

### 2.2 Exact integration

Assuming token-dependent coefficients remain constant within each token interval of duration \(\Delta_t\), the exact recurrent update is

\[
\boxed{
S_t=S_{t-1}e^{\Delta_tG_t}
+\Delta_tF_t\varphi_1(\Delta_tG_t).
}
\]

Here,

\[
\varphi_1(X)=
\sum_{n=0}^{\infty}\frac{X^n}{(n+1)!}.
\]

For invertible \(X\),

\[
\varphi_1(X)=X^{-1}(e^X-I).
\]

Retrieval is performed through

\[
y_t=S_tq_t.
\]

Unlike a sequential hybrid, the resulting transition jointly integrates associative correction and state-space evolution.

---

## 3. Recovery of Existing Mechanisms

### 3.1 Delta rule

Let

\[
A=0,\qquad B=0,\qquad \|k\|=1.
\]

Since \(kk^\top\) is an orthogonal projector,

\[
e^{-\eta\Delta kk^\top}
=
I+(e^{-\eta\Delta}-1)kk^\top.
\]

Defining

\[
\beta=1-e^{-\eta\Delta},
\]

the exact solution reduces to

\[
\boxed{
S_t=S_{t-1}+
\beta(v-S_{t-1}k)k^\top.
}
\]

Thus, the standard delta rule is recovered exactly as the integration of a continuous associative gradient flow.

Full KDA additionally requires its channel-dependent decay mechanism. A sequential integration of decay and associative correction recovers a KDA-like transition, while their joint integration generally produces a distinct transition.

### 3.2 State-space models

Setting

\[
\eta=0
\]

produces

\[
\boxed{
\dot S=SA+B.
}
\]

This recovers the general linear state-space formulation.

Mamba-3 occupies a particular region of this broader formulation, employing its own generator parameterization, input projections, and exponential-trapezoidal discretization.

EDA therefore provides a common continuous-time framework encompassing the mathematical foundations of both architectural families, rather than reproducing every implementation detail of either.

---

## 4. Decomposition of the Memory Generator

Define

\[
A=\Omega-D,
\]

where

\[
\Omega^\top=-\Omega,
\qquad
D=D^\top\succeq0.
\]

The combined generator becomes

\[
\boxed{
G=\Omega-D-\eta kk^\top.
}
\]

The resulting differential equation is

\[
\dot S=
\underbrace{S\Omega}_{\text{rotation}}
-\underbrace{SD}_{\text{dissipation}}
-\underbrace{\eta Skk^\top}_{\text{correction}}
+\underbrace{\eta vk^\top}_{\text{insertion}}
+B.
\]

Each term has a distinct mathematical interpretation.

| Component | Geometric interpretation | Functional role |
|---|---|---|
| \(\Omega\) | Skew-symmetric transformation | Latent rotation |
| \(D\) | Positive semidefinite dissipation | Controlled forgetting |
| \(kk^\top\) | Rank-one directional projection | Targeted memory correction |
| \(vk^\top\) | Rank-one forcing | Associative insertion |
| \(B\) | Independent forcing | State-space input injection |
| \(e^{\Delta G}\) | Integrated flow | Joint memory evolution |

The memory state is consequently governed by a unified rotational, dissipative, and associative dynamical system.

---

## 5. Noncommutativity and Architectural Distinction

A conventional rotational delta-rule hybrid might implement

\[
T_{\mathrm{split}}
=e^{\Delta\Omega}e^{-\Delta\eta kk^\top}.
\]

EDA instead implements

\[
T_{\mathrm{joint}}
=e^{\Delta(\Omega-\eta kk^\top)}.
\]

These transformations are generally unequal.

By the Baker–Campbell–Hausdorff expansion,

\[
\log(e^Xe^Y)
=X+Y+\frac12[X,Y]+\cdots.
\]

Let

\[
P=kk^\top,\qquad u=\Omega k.
\]

Then

\[
\boxed{
[\Omega,P]=uk^\top+ku^\top.
}
\]

This interaction has rank at most two.

The noncommuting generators imply that associative correction operates relative to an evolving latent coordinate system. In a rotating reference frame, the effective direction of associative correction changes continuously throughout the token interval.

This provides a potentially novel inductive bias: **associative memory correction along a latent trajectory rather than solely along a fixed latent direction.**

Unlike Complex KDA, which extends the expressivity of discrete delta-rule transitions through generalized gating and reflection-like transformations, EDA introduces rotation and associative correction directly into a shared continuous generator.

Whether this distinction produces meaningful improvements in learning, reasoning, or memory remains an empirical question.

---

## 6. Geodesic Delta Attention

### 6.1 Dynamic rotational subspaces

A specialized extension can be constructed by generating two additional vectors from each input token:

\[
a,b\in\mathbb R^{d_k}.
\]

Define the skew-symmetric generator

\[
\boxed{
\Omega=ab^\top-ba^\top.
}
\]

This operator has rank at most two and generates rotations within the plane spanned by \(a\) and \(b\).

Introducing scalar dissipation \(\gamma\geq0\), we obtain

\[
\boxed{
\dot S=
S(ab^\top-ba^\top)
-\gamma S
+\eta(v-Sk)k^\top.
}
\]

We provisionally call this mechanism **Geodesic Delta Attention (GDA)**.

The name refers to its rotational component, which follows a one-parameter subgroup of the orthogonal group. The complete dissipative and forced trajectory is not necessarily a geodesic.

### 6.2 Token-dependent memory geometry

Each token determines:

- \(a,b\): the plane of latent rotation.
- \(k\): the associative memory address.
- \(v\): the desired stored representation.
- \(q\): the retrieval address.
- \(\eta\): the associative correction rate.
- \(\gamma\): the dissipation rate.
- \(\Delta\): the duration of latent evolution.

Rather than restricting rotation to predefined coordinate pairs, GDA allows the input to dynamically construct the subspace through which memory evolves.

This may permit the model to learn context-dependent transformations of its internal memory geometry.

---

## 7. Computational Efficiency

The non-isotropic component of the GDA generator is

\[
G_0=ab^\top-ba^\top-\eta kk^\top.
\]

It satisfies

\[
\operatorname{rank}(G_0)\leq3.
\]

Furthermore, its action is confined to

\[
\mathcal U=\operatorname{span}\{a,b,k\}.
\]

Let

\[
Q\in\mathbb R^{d_k\times r}
\]

be an orthonormal basis for this subspace, where \(r\leq3\).

We can express

\[
G_0=QMQ^\top,
\]

with

\[
M=Q^\top G_0Q
\in\mathbb R^{r\times r}.
\]

The exponential reduces exactly to

\[
\boxed{
e^{\Delta G_0}
=
I+Q(e^{\Delta M}-I)Q^\top.
}
\]

Including scalar dissipation,

\[
e^{\Delta(G_0-\gamma I)}
=
e^{-\gamma\Delta}
\left[I+Q(e^{\Delta M}-I)Q^\top\right].
\]

The forcing term also remains within the reduced subspace when \(B=0\):

\[
\Delta F\varphi_1(\Delta G)
=
\eta\Delta v(k^\top Q)
\varphi_1\bigl(\Delta(M-\gamma I_r)\bigr)Q^\top.
\]

Consequently, exact token-wise integration requires only a matrix exponential and associated matrix function of dimension at most three.

| Operation | Complexity |
|---|---|
| Basis construction | \(O(d_kr^2)\) |
| Reduced matrix exponential | \(O(r^3)\) |
| Recurrent state transformation | \(O(d_vd_kr)\) |
| Recurrent memory storage | \(O(d_vd_k)\) |
| Full sequence recurrent processing | \(O(Ld_vd_kr)\) |

For constant \(r\leq3\), GDA preserves the asymptotic recurrent complexity of conventional delta-rule architectures.

Practical performance will depend on kernel fusion, numerical integration, hardware utilization, and efficient chunk-parallel training.

In particular, products of rank-three transition corrections do not generally remain rank three. Efficient parallel training therefore requires further investigation.

---

## 8. Stability

Consider the homogeneous dynamics

\[
\dot S=S(\Omega-D-\eta kk^\top).
\]

The squared Frobenius norm evolves according to

\[
\frac{d}{dt}\|S\|_F^2
=
-2\operatorname{tr}(SDS^\top)
-2\eta\|Sk\|^2.
\]

The skew-symmetric rotational component contributes no change in norm.

Provided

\[
D\succeq0,\qquad\eta\geq0,
\]

we obtain

\[
\boxed{
\frac{d}{dt}\|S\|_F^2\leq0.
}
\]

This establishes nonexpansiveness of the homogeneous recurrent dynamics.

With scalar dissipation,

\[
\|S(t)\|_F
\leq e^{-\gamma t}\|S(0)\|_F.
\]

Rotation can therefore preserve memory magnitude, while dissipation and associative correction provide controlled mechanisms for removing information.

This result does not independently guarantee boundedness under arbitrary forcing, stable backpropagation, or stability of the surrounding neural network.

---

## 9. Connection to Prior Mathematical Research

### 9.1 Continuous interpolation between operations

The author's prior mathematical research investigates continuous interpolation between adjacent operations, particularly between addition, multiplication, and exponentiation.

That research considers admissible generators under real analyticity and preservation of specified degeneracy loci. Its foundational results characterize admissible generators through the span of identity and logarithmic functions, with corresponding closed-form representations involving the Lambert W function.

The proposed attention mechanism shares a broader structural philosophy:

**An intermediate operation may be constructed through interpolation of its underlying generator, rather than interpolation of its evaluated outputs.**

Define

\[
\boxed{
G_\lambda=
(1-\lambda)\Omega
-\lambda\eta kk^\top
-D,
\qquad \lambda\in[0,1].
}
\]

The corresponding transition family is

\[
T_\lambda=e^{\Delta G_\lambda}.
\]

This establishes a continuous family between rotational state-space dynamics and associative memory correction.

At the endpoints:

\[
T_0=e^{\Delta(\Omega-D)},
\]

\[
T_1=e^{\Delta(-\eta kk^\top-D)}.
\]

For intermediate values of \(\lambda\), the memory evolves according to a coupled dynamical system.

The full affine operation can likewise interpolate its forcing:

\[
F_\lambda=(1-\lambda)B+\lambda\eta vk^\top.
\]

### 9.2 Generator interpolation versus output interpolation

A naive interpolation might take the form

\[
T_\lambda^{\mathrm{linear}}
=(1-\lambda)T_0+\lambda T_1.
\]

Generator interpolation instead produces

\[
T_\lambda^{\mathrm{generator}}
=
\exp\left(
\Delta[(1-\lambda)G_0+\lambda G_1]
\right).
\]

The latter preserves the interpretation of the transition as the integrated flow of a dynamical system.

It additionally retains structural properties, such as contractivity, when the interpolated generators satisfy appropriate conditions.

This suggests a general architectural design principle:

> Neural operations may be constructed by identifying their infinitesimal generators and defining intermediate or composite mechanisms within the corresponding generator space.

### 9.3 Potential theoretical extensions

Several connections to the earlier operator research warrant further investigation:

1. Characterization of admissible memory generators under stability, equivariance, and degeneracy-preservation constraints.
2. Continuous interpolation between recurrent memory mechanisms through their infinitesimal generators.
3. Recursive composition and interpolation of latent transformations.
4. Classification of low-rank generator families according to expressivity and computational complexity.
5. Investigation of noncommutative extensions of scalar operation interpolation.
6. Formal verification of stability, endpoint recovery, and structural invariants in Lean 4.

The earlier characterization theorem is not directly invoked in deriving EDA or GDA. Its applicability to matrix-valued and noncommutative operations would require additional mathematical development.

Nevertheless, this architecture provides a concrete computational setting in which the broader generator-based approach to operation interpolation can be investigated.

---

## 10. Proposed Experimental Architecture

An initial implementation should use a conventional transformer-style residual backbone, replacing attention blocks with the proposed recurrent mechanism.

For each token:

\[
(q,k,v,a,b)=\operatorname{Proj}(x_t).
\]

Additional projections parameterize the positive scalar controls:

\[
\eta=\operatorname{softplus}(W_\eta x_t),
\]

\[
\gamma=\operatorname{softplus}(W_\gamma x_t),
\]

\[
\Delta=\operatorname{softplus}(W_\Delta x_t).
\]

The recurrent block then performs:

1. Normalize the associative key.
2. Construct the rotational and associative generator.
3. Identify the reduced rotational-associative subspace.
4. Compute the reduced exponential and integrated forcing.
5. Update the recurrent memory.
6. Retrieve information through the query vector.
7. Apply output projection, gating, and residual connection.

### Suggested initial configuration

| Parameter | Initial value |
|---|---:|
| Target model size | 30–100M parameters |
| Subsequent target | 500M parameters |
| Hidden dimension for 500M target | 768–1024 |
| Key dimension per head | 64 |
| Value dimension per head | 64 |
| Rotation rank | 2 |
| Combined non-isotropic generator rank | At most 3 |
| Tokenizer vocabulary | 16K–32K |
| Embedding tying | Enabled |
| Initial integration | Exact reduced exponential |

The smaller experimental models should isolate the mechanism before substantial resources are committed to a larger model.

---

## 11. Experimental Methodology

### 11.1 Baselines and ablations

| Experiment | Memory mechanism |
|---|---|
| A | Standard DeltaNet |
| B | Kimi Delta Attention |
| C | Mamba-3 |
| D | Complex KDA |
| E | Delta rule with separate rotational transition |
| F | EDA with fixed rotational generator |
| G | GDA with token-dependent rotational planes |
| H | GDA with multiple rotational planes |
| I | GDA hybridized with periodic softmax attention |

The critical comparison is between experiments E and G, controlling for parameter count and rotational expressivity.

This comparison isolates the effect of jointly integrating noncommuting generators rather than sequentially applying equivalent transformations.

### 11.2 Evaluation tasks

The architecture should be evaluated across:

- Associative recall.
- Multi-query associative recall.
- Variable reassignment.
- Modular arithmetic.
- Permutation composition.
- Finite-state tracking.
- Sequential transformations.
- Long-context information retrieval.
- Language modeling.
- Mathematical reasoning.
- Context-length extrapolation.
- Recurrent inference throughput.
- Training stability and memory consumption.

### 11.3 Hypotheses

**H1:** Joint rotational-associative integration improves state tracking relative to conventional delta-rule architectures.

**H2:** Error-directed memory correction improves associative recall relative to conventional state-space architectures.

**H3:** Token-dependent rotational subspaces provide greater representational flexibility than fixed rotational planes at comparable state dimension.

**H4:** Noncommutative joint integration provides measurable advantages over sequential rotation and correction.

**H5:** Reduced-dimensional exact integration makes the proposed mechanism computationally competitive with existing recurrent attention mechanisms.

These hypotheses remain unverified.

---

## 12. Potential Extensions

The continuous generator formulation naturally admits additional architectural developments.

### Multi-plane Geodesic Delta Attention

\[
\Omega=
\sum_{i=1}^{m}(a_ib_i^\top-b_ia_i^\top).
\]

With \(n\) simultaneous associative correction directions, the non-isotropic generator has rank at most

\[
2m+n.
\]

This provides an adjustable trade-off between transition expressivity and computational cost.

### Bilateral memory evolution

\[
\dot S=A_vS+SA_k+\eta(v-Sk)k^\top.
\]

This allows the value and key dimensions of the associative memory to evolve independently.

### Persistent associative memory

The recurrent state could potentially be serialized, restored, frozen, partitioned, or selectively updated, permitting experiments with persistent latent knowledge banks.

### Learned operator interpolation

Different generator families could be combined through token-dependent interpolation coefficients:

\[
G_t=\sum_{i=1}^{m}\lambda_{t,i}G_{t,i}.
\]

This would allow the model to dynamically interpolate among different forms of memory evolution, potentially creating a mixture of latent memory operations without maintaining separate full recurrent states.

---

## 13. Open Research Questions

The principal unresolved questions are:

- Does joint integration offer measurable benefits over sequential operator composition?
- Can the model effectively learn useful token-dependent rotational planes?
- What is the optimal ratio between rotational and associative dynamics?
- How does memory capacity scale with generator rank?
- Can efficient chunk-parallel kernels be developed?
- Can matrix-function evaluation remain numerically stable in reduced precision?
- Does the mechanism improve reasoning efficiency in small language models?
- How does its expressivity compare to generalized DeltaNet and other recurrent fast-weight architectures?
- Can the generator family be characterized through axioms derived from prior operator interpolation research?

A systematic literature review is also necessary before establishing formal architectural novelty.

---

## 14. Conclusion

Exponential Delta Attention provides a continuous-time framework for jointly modeling latent state evolution and associative memory correction.

Geodesic Delta Attention specializes this framework through token-dependent low-rank rotational generators, yielding a recurrent mechanism that combines:

- Dynamic latent rotation.
- Error-directed associative learning.
- Controlled dissipation.
- Fixed-size recurrent memory.
- Noncommutative memory transformations.
- Exact reduced-dimensional integration.
- Provably nonexpansive homogeneous dynamics.

Its defining equation is

\[
\boxed{
\frac{dS}{dt}
=
S(ab^\top-ba^\top)
-\gamma S
+\eta(v-Sk)k^\top.
}
\]

The proposed construction represents a concrete application of generator-based mathematical design to neural architectures. Rather than treating state-space models and associative attention as fundamentally separate mechanisms, it positions them within a continuous family of latent memory operations.

If experimentally successful, the framework could provide a foundation for more expressive recurrent attention mechanisms, particularly in parameter-constrained language models.