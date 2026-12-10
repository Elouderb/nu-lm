# Connectome-derived operator algebra for language models

**Research handoff | December 2026**

## 1. Objective

Investigate whether biological neuronal connectivity and dynamics can be reduced to a compact, compositional algebra of computational operators, and whether those operators can improve the efficiency, expressivity, recurrence, or generalization of the LLM currently under development.

The goal is not to simulate a brain neuron by neuron. It is to discover reusable mathematical primitives that biological circuits implement, identify their composition laws, and incorporate the resulting operators into an artificial architecture. This complements the existing work on continuous interpolation between operations, Weyl operators, recursive matrix factorization, LittleBit-style compression, and mixtures of operator experts.

**Status:** exploratory hypothesis. Previous discussion examined published connectome findings and idealized circuit equations; the raw adjacency matrix was not successfully retrieved or independently enumerated. No biological algebra has yet been recovered experimentally.

## 2. Core mathematical formulation

Represent a circuit as a directed, weighted, typed graph G with state x, inputs u, and outputs y. A starting rate model is

$$
\dot x=-Dx+\sigma(Wx+Bu+b),\qquad y=Cx.
$$

Extend this with delays, conductance dynamics, synaptic plasticity, and modulatory variables when necessary. Topology constrains possible computations but does not uniquely determine them.

Associate each open circuit with a causal input-output operator:

$$
\Phi(C): (u_{0:t},x_0)\mapsto (y_{0:t},x_t).
$$

Define functional equivalence relative to an interface, input distribution, initial-state convention, and time horizon. Exact equivalence is equality of observable behavior. Approximate equivalence is measured by a task-specific distance; a tolerance relation alone is not generally transitive and should not be called a quotient equivalence relation.

If exact equivalence is a congruence under the chosen wiring operations, the quotient of circuits by functional equivalence inherits a compositional structure. A typed operad, symmetric monoidal category, or category of open dynamical systems is a better initial formalism than assuming a vector-space algebra of arbitrary nonlinear maps. For linear operators, ordinary operator algebras become appropriate.

Candidate composition rules:

| Rule | Meaning |
|---|---|
| A ∘ B | Sequential transformation |
| A ⊕ B | Parallel processing on separate channels |
| A ⊗ B | Tensor-product representation, where defined |
| Feedback(A) | Close a designated output/input loop, subject to well-posedness |
| Aⁿ | Repeated compatible transformation |
| exp(tA) | Flow for a linear generator A |
| [A,B] = AB − BA | Order dependence of linear operators |
| Lie bracket | Interaction of nonlinear vector fields |

## 3. Candidate elementary operators

These are hypotheses and idealizations, not established irreducible biological generators.

| Circuit motif | Effective operator | Possible LLM role |
|---|---|---|
| Excitatory convergence | Weighted summation/integration | Feature aggregation |
| Divergence | Broadcast/projection | Routing, shared features |
| Inhibition | Suppression or gating | Attention, expert selection |
| Delayed incoherent feedforward | Temporal difference | Novelty/change detection |
| Positive recurrence | Leaky accumulation or attractor | Persistent memory |
| Signed negative feedback | Damped rotation/regulation | Phase and relational state |
| Mutual inhibition | Competitive selection | Sparse routing |
| Modulated synapse/dendritic coincidence | Multiplicative gating | Feature interaction |
| Bistable recurrence | State retention | Working memory |
| Expansion–contraction | Sparse associative transformation | Recall and feature binding |

### 3.1 Differentiation and integration

A fast excitatory branch and delayed inhibitory branch can approximate

$$D_\tau f(t)=\frac{f(t)-f(t-\tau)}{\tau}\to f'(t).$$

Recurrent leaky accumulation is modeled by

$$\dot y=f(t)-\lambda y,\qquad y(t)=\int_0^t e^{-\lambda(t-s)}f(s)\,ds$$

for zero initial state. As leakage vanishes this approaches integration. These operations require appropriate weights, signs and timescales; wiring alone is insufficient.

### 3.2 Weyl algebra hypothesis

For differentiation D and multiplication by the same coordinate q, M_q f(q)=qf(q),

$$[D,M_q]f=f,\qquad [D,M_q]=I.$$

Test whether neuronal circuit families approximate this relation on a shared representation. Temporal differentiation paired with arbitrary feature gating does **not** automatically constitute a Weyl pair. In finite dimension, an exact identity commutator is impossible because tr([D,M])=0 while tr(I)=n. Evaluate on a restricted subspace or distribution, explicitly measure boundary errors, and avoid claiming exact finite-dimensional realization.

### 3.3 Rotation and Lie algebra

An idealized signed feedback pair can yield

$$J=\begin{pmatrix}0&-1\\1&0\end{pmatrix},\quad J^2=-I,\quad e^{tJ}=I\cos t+J\sin t.$$

Leakage gives e^{-λt}e^{tJ}. This suggests stable phase representations and potentially larger Lie algebras from coupled modules. Test closure of fitted generators and whether their commutators predict actual circuit dynamics. Negative feedback need not be oscillatory in general.

### 3.4 Continuous operation interpolation

The existing continuous-operation research may supply parameterized families T_α, e.g. transitions between additive integration and multiplicative interaction. Test whether biological modulation actually traces these families, rather than presupposing the interpolation. Respect the original mathematical framework's domains, degeneracy constraints and branch restrictions. Compare against ordinary gated mixtures and polynomial approximations.

## 4. Scale hierarchy and datasets

| Scale / target | Approximate size | Research purpose |
|---|---:|---|
| C. elegans somatic connectome (Varshney et al.) | 279 neurons | Exhaustive triad analysis, elementary generators |
| Larval Drosophila brain | 3,016 neurons | Hierarchical composition |
| Adult female Drosophila brain (FlyWire) | 139,000 neurons | Functional modules, cross-region composition |
| Fly central complex | Hundreds to thousands, depending on boundary | Ring attractors, heading and geometric operators |
| Fly mushroom body | Thousands | Associative memory, sparse expansion |
| MICrONS mouse visual cortex volume | ~120,000 neurons | Connectivity paired with physiological activity |
| H01 human cortical fragment | ~16,000 neurons | Human cortical structural motifs |
| Octopus vertical lobe | ~25 million neurons, estimated | Large-scale expansion–contraction architecture; not a complete synaptic connectome |

Other candidates include larval zebrafish, retina, hippocampus, entorhinal cortex, basal ganglia and cerebellum. Larger or newer reconstructions may exist; verify current releases, proofreading, coverage and licensing before use. Neuron totals are approximate and refer to different reconstruction scopes, not directly comparable complete brains.

### Functional structures worth abstracting

- **Central complex:** heading ring attractors suggest SO(2) rotations, R_αR_β=R_(α+β). Explore SE(2) only if translation and heading transformations are jointly supported by data.
- **Mushroom body / octopus vertical lobe / cerebellar pathways:** expansion, sparse nonlinear encoding, contraction and plasticity. A candidate abstraction is F(x)=Cσ(Ex), but the biological learning rules and connectivity differ across species.
- **Hippocampal / entorhinal systems:** attractors, metric and toroidal representations, relational memory.
- **Basal ganglia:** competitive gating and action selection.
- **Cortex:** layered recurrent processing and heterogeneous microcircuits; do not assume a universal identical cortical column.

### Starting references and data access

- Varshney et al. (2011), *Structural Properties of the Caenorhabditis elegans Neuronal Network*: https://doi.org/10.1371/journal.pcbi.1001066
- OpenWorm Varshney data repository: https://github.com/openworm/VarshneyEtAl2011
- Netzschleuder network archive: https://networks.skewed.de/net/celegans_varshney
- Winding et al. (2023), *The connectome of an insect brain*: https://doi.org/10.1126/science.add9330
- FlyWire Codex: https://codex.flywire.ai/
- MICrONS Explorer: https://www.microns-explorer.org/
- H01 human cortex: https://h01-release.storage.googleapis.com/landing.html
- Reimann et al. (2017), *Cliques of Neurons Bound into Cavities Provide a Missing Link between Structure and Function*: https://doi.org/10.3389/fncom.2017.00048

These are starting pointers, not a newly verified literature review. Prior conversation also discussed signed-motif enrichment and larger recent connectomes; independently verify those claims before treating them as evidence.

## 5. Empirical extraction pipeline

1. **Ingest graphs.** Preserve direction, chemical versus electrical edges, weights, transmitter/receptor evidence, neuron classes and provenance. Unknown polarity must remain unknown or be sampled under uncertainty; transmitter type alone may not establish postsynaptic effect.
2. **Enumerate motifs.** For 279 neurons there are 3,580,779 unordered three-node subsets. Canonicalize directed typed triads; use connected-subgraph enumeration or sampling for larger motifs. Preserve interfaces to the surrounding network.
3. **Quantify enrichment.** Compare motif counts to degree-preserving, sign-aware and ideally spatial/cell-type-constrained null graphs. Correct for multiple comparisons. Motif enrichment alone does not establish computation.
4. **Simulate.** Sweep plausible gains, time constants, initial states, stimuli and uncertain signs. Use linear systems first (transfer functions and eigenmodes), then nonlinear rate and spiking models where justified.
5. **Identify operators.** Fit impulse/frequency responses, state-space models, symbolic regression, sparse identification of nonlinear dynamics, Koopman observables, and candidate analytic operator families. Prefer compact models that generalize beyond fitted stimuli.
6. **Test algebraic relations.** Evaluate closure, commutators, composition prediction, fixed points, stability, and error under repeated composition.
7. **Coarse-grain.** Use graph communities and functional interfaces to replace circuits with effective operators. Preserve hidden state where needed. Validate against the full simulation and, when available, actual neural recordings.
8. **Cross-species validation.** Search for equivalent operations in different biological implementations. Distinguish convergent functional structure from shared ancestry and common modeling assumptions.

A central target is approximate compositionality across scales:

$$\Phi_k(A\circ B)\approx\Phi_k(A)\circ\Phi_k(B).$$

This must be measured, not assumed. Eliminating internal nodes can produce memory kernels and nonlocal interactions; a stateful reduced operator may be necessary even when individual neurons obey Markovian dynamics.

## 6. Integration into the current LLM

### 6.1 Minimal intervention: operator residual block

Start with a small causal language model or the existing experimental architecture, preserving its tokenizer, attention and training pipeline initially. Insert an operator bank as a residual branch in selected layers.

$$h_{l+1}=h_l+F_l(h_l)+\gamma_l\sum_{j\in\mathrm{TopK}(r_l)}p_j\,\mathcal O_j(h_l,s_{j,t};\theta_j).$$

Here F is the existing transformation, r is a learned router, p is normalized routing weight, s is optional persistent state, and γ is a learned residual scale initialized small. Operators must return compatible shapes. State must respect causal masking and document boundaries; define what happens to inactive expert states.

Initial operator bank:

| Expert | Implementation sketch |
|---|---|
| Difference | h_t − h_(t−1), optionally learned stable filters |
| Accumulator | s_t=λs_(t−1)+Bh_t, with stable λ |
| Rotation | Paired channels with learned angles; norm-preserving or damped recurrence |
| Associative | Sparse expansion E, activation and contraction C |
| Multiplicative | (Ah) ⊙ σ(Bh) |
| Competitive | Sparse feature or expert gating |
| Conventional | Matched MLP fallback/control |

These are engineering proxies for motifs, not claims of biological fidelity. The first three are natural state-space/filter primitives; the latter three overlap with existing MLP and MoE mechanisms. The proposed novelty must be demonstrated through extracted structure, composition laws, or performance rather than renaming standard mechanisms.

### 6.2 Mixture of operator experts

The existing design idea is to give experts distinct mathematical toolsets (Weyl, quantum-inspired, elliptic, hyperoperation-derived). Add a connectome-derived family and test whether the router learns specialized regimes. Alternatively, permit each expert to compose a small library of shared primitives, rather than assigning each a single fixed operation.

Possible structure:

```text
Token embedding → existing attention / sequence mixer
                → operator router
                    ├─ conventional MLP
                    ├─ Weyl-inspired feature operators
                    ├─ stable feedback / geometric operators
                    ├─ associative expansion–contraction
                    └─ interpolated operation family
                → gated residual merge → next block
```

A later version may learn short typed operator programs or recursive compositions. Cap depth, constrain numerical domains and monitor activation/gradient norms. Treat quantum-inspired operations as classical mathematical transforms unless actual quantum hardware is involved.

### 6.3 Compression and recursive factorization

The connectome hourglass and recurring motifs suggest shared transformations rather than independently parameterized dense matrices. Investigate operators of the form W≈P_out K P_in, where K is a reusable operator core, and products of structured factors with residual correction. Compare against ordinary low-rank factorization, LittleBit-style factors and parameter sharing. Repeated composition may amplify errors, and sparse routing or custom kernels may not accelerate real inference. Measure both parameter storage and actual runtime.

### 6.4 Memory and causal execution

Use recurrent states for accumulation and attractor-like persistence; use sparse associative operators for recall. Separate transient state, learned parameters and external retrieval. If a state-space update is linear and associative, parallel scan may support efficient training. Nonlinear feedback can require sequential execution, so benchmark latency and throughput before scaling.

## 7. First experiment matrix

| Run | Architecture | Question |
|---|---|---|
| A | Existing model | Baseline |
| B | Matched conventional residual MLP | Does extra capacity explain gains? |
| C | Matched standard gated MoE | Does routing alone explain gains? |
| D | Fixed idealized motif operator bank | Do structured primitives help? |
| E | Learned motif operator bank | Does parameter adaptation help? |
| F | Connectome-fitted operator bank | Does biological extraction add value? |
| G | Randomized-connectome-fitted bank | Is actual biological topology important? |
| H | Hybrid with Weyl/interpolation operators | Are the mathematical families complementary? |

Keep training tokens, data order, tokenizer, optimizer, context length and evaluation protocol fixed; match active parameters and compute where possible, reporting mismatches. Use several random seeds and held-out evaluation. Begin with synthetic tasks and a small LM before attempting the full model. Do not invent current architecture dimensions; inspect the actual repository and recent experiment logs first.

### Metrics

- Language modeling loss/perplexity, downstream task accuracy, and out-of-distribution compositional generalization.
- Synthetic differentiation/integration, delayed recall, associative binding, periodic tracking, order-sensitive composition, and long-context retrieval.
- Operator fit error, algebraic identity residuals, closure error, and reduced-versus-full-circuit reconstruction error.
- Parameter count, active FLOPs, VRAM, prefill/decode throughput, state memory, training stability and routing balance.
- Ablate each operator family and compare against unconstrained learned operators with similar budgets.

Example Weyl residual on test observables f:

$$\epsilon_W=\frac{\|D(Mf)-M(Df)-f\|}{\|f\|+\varepsilon}.$$

Evaluate restricted domains and boundaries explicitly. For rotations, measure group-composition error and norm drift. For feedback, measure spectral stability or boundedness under long rollouts.

## 8. Suggested implementation milestones

- **M0:** Inspect the existing LLM code, identify insertion points and baseline metrics. Write a reproducible experiment config; do not change the tokenizer simultaneously.
- **M1:** Retrieve and validate C. elegans data. Enumerate motifs, generate null networks, and save counts and metadata.
- **M2:** Build a small circuit simulator and operator-fitting harness. Recover known ideal operations as positive controls; quantify failure regimes.
- **M3:** Implement the residual operator bank and matched conventional controls. Run synthetic tests and small language-model training.
- **M4:** Substitute empirically fitted operators, evaluate against randomized-connectome controls, and test composition and ablations.
- **M5:** Extend to fly central complex and mushroom body; only then consider whole-fly or MICrONS scale. Use sparse adjacency and targeted graph partitions rather than dense matrices or exhaustive large-subgraph enumeration.
- **M6:** Investigate recursive algebra extraction and integration with the existing operation-interpolation and compression research if earlier milestones justify it.

Suggested module boundaries: `connectome/`, `motifs/`, `dynamics/`, `operator_fit/`, `llm/operators/`, `experiments/`, `tests/`. Save data provenance, random seeds, configurations, fit parameters, plots, and negative results.

## 9. What would constitute a meaningful result?

A strong result would be a compact library of operators that reproduces held-out circuit dynamics, composes predictably at larger scales, and improves a matched language-model baseline. A stronger result would show that operators extracted from real connectomes outperform those extracted from randomized graphs, and that similar functional identities recur across species.

A negative result is equally informative: if topology cannot predict useful operations without detailed physiology, or if standard gated/state-space modules perform equally well, report that rather than claiming a biological algebra was discovered.

**Immediate instruction to the receiving agent:** inspect the current LLM architecture and existing operator experiments; propose the smallest compatible residual operator-bank implementation and a separate connectome motif-extraction experiment. Keep biological discovery and engineering performance as distinct hypotheses until the evidence links them.
