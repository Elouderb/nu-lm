# Recursive Operator Networks
## From LittleBit compression to learned algebraic composition

**Research concept and conversation synthesis — December 3, 2026**

This document traces the progression from native sub-bit language-model pretraining to a proposed hierarchy of recursively composed operators. It distinguishes mathematical consequences from architectural hypotheses and outlines a practical experimental program. It is a research proposal, not a claim that the architecture has already been validated.

## 1. Motivation and progression of the discussion

### 1.1 Training a language model from scratch

A conventional dense transformer has an approximate pretraining cost of

$$C \approx 6ND,$$

where $N$ is parameter count and $D$ is the number of training tokens. This is a useful first-order estimate, not a complete accounting of attention, embeddings, optimizer work, or hardware overhead.

At 20 tokens per parameter, a 1B model requires approximately $1.2\times10^{20}$ FLOPs and a 10B model requires $1.2\times10^{22}$ FLOPs. At the same token-to-parameter ratio, scaling the model by ten increases compute by approximately one hundred. This motivated exploring architectures that retain large hidden dimensions without paying for independently stored dense matrices.

### 1.2 Native LittleBit-style training

The first idea was to train a model directly in a sub-bit factorized representation rather than quantizing a pretrained dense model. A simplified LittleBit-style projection is

$$W\approx D_o B_o D_r B_i D_i,$$

where $B_i\in\{-1,+1\}^{r\times n}$ and $B_o\in\{-1,+1\}^{m\times r}$ are binary factors and the $D$ terms are diagonal scales. For a square $d\times d$ matrix, ignoring metadata and scales,

$$\mathrm{BPW}=\frac{2dr}{d^2}=\frac{2r}{d}.$$

At 0.1 BPW the latent rank is roughly 5% of width; at 0.3 BPW it is 15%. Applying the factors separately reduces projection arithmetic as well as deployed weight storage. Native pretraining might allow the network to develop representations suited to this bottleneck, but that is unproven. Optimization will likely require floating-point shadow weights and a straight-through estimator or another surrogate for binary gradients.

Importantly, a 10B-shaped network at 0.1 BPW is not a conventional 10B-parameter model: the nominal dense count describes matrix dimensions, not independent learned degrees of freedom. BPW should always be reported both for targeted matrices and for the entire deployed model.

### 1.3 Sparse activation and recurrent computation

The next proposal was to combine sub-bit factorization with a nominal 10B A1B mixture-of-experts (MoE) architecture, where approximately 1B dense-equivalent parameters are active per token. Sparse expert selection reduces active arithmetic, while factorization reduces the cost of each selected transformation.

Recurrence adds a third dimension: repeat a shared block several times, potentially selecting different experts or operators on each pass. This trades computation for stored capacity, without creating new independently learned information. Training should explicitly expose the model to the intended recurrence schedule rather than assuming post-hoc looping recovers quality.

### 1.4 More than two irreducible matrices

The discussion then shifted from compression to parameterization. Instead of a fixed pair of binary factors, a transformation could be a composition of many primitive matrices:

$$W=B_oD_kB_k\cdots D_1B_1B_i.$$

Adding a square $r\times r$ binary latent factor costs only $r^2$ bits. For example, at $d=4096$, $r=256$, the outer factors cost 2,097,152 bits (0.125 BPW); eight additional latent factors raise this to 2,621,440 bits (0.15625 BPW), excluding scales. This is inexpensive in storage, although serial kernel launches and inefficient small matrix multiplications can erode real speedups.

A crucial limitation is that a purely linear chain cannot exceed the rank of its narrowest factor. Additional factors may improve the representation of a low-rank operator, but cannot eliminate its bottleneck.

### 1.5 A neural network inside a neural network

The conceptual breakthrough in the conversation was to treat primitive transformations as the objects being learned and composed, not just scalar weights. One can construct residual products

$$T_k=(I+F_k)\cdots(I+F_1),$$

where each $F_i$ is itself a compressed operator. For three factors,

$$T_3=I+F_1+F_2+F_3+F_2F_1+F_3F_1+F_3F_2+F_3F_2F_1.$$

The expansion has $2^k$ ordered terms for $k$ factors, yet the forward application requires only $k$ residual stages. These terms are not independent parameters or independent experts. The significance is compact representation of interacting transformations.

An alternative is to insert a nonlinearity into each latent stage:

$$z_{j+1}=z_j+\alpha_j\sigma(F_jz_j).$$

This makes the projection a small neural network in its own right. The resulting mapping need not be linear, although a fixed initial bottleneck still limits what input information is accessible. This distinction matters: linear recursive operators can be compiled into a matrix; nonlinear or input-conditioned operators generally cannot.

### 1.6 Recursively factorizing the composition

The next question was whether the primitives and the composition rule could themselves be reduced. Simple nested products flatten by associativity, so parentheses alone do not produce a meaningful new hierarchy. Real gains require at least one of: shared subexpressions, structured operators, nonlinearities, input-dependent routing, or composition rules whose parameters differ at each node.

A possible endpoint is a learned operator graph or grammar: a small library of primitives, reusable subexpressions, and rules for constructing task-specific transformations. This resembles a learned instruction set, but the analogy is conceptual rather than proof of symbolic reasoning.

### 1.7 Connection to the prior operator-theory project

The user previously developed an operator-theory program with Claude across three papers, with a particularly interesting result involving continuous operations between addition and exponentiation. The discussion suggested using that theory to parameterize the algebraic relationships among compressed neural operators.

The equations discussed in chat are reproduced in Section 5 as working definitions. The original papers were not supplied or independently checked for this document; their exact definitions, domains, and theorem statements should be reconciled before a formal research write-up.

## 2. Proposed architecture: recursive operator network (working title)

The outer model remains an autoregressive transformer or related residual sequence model. Its attention and feed-forward projections may be represented by a hierarchy of compressed operators rather than independently stored dense matrices.

```text
Token embeddings / residual stream
              |
       Shared attention
              |
      Operator router (optional)
              |
       Composition graph
       /       |       \\
    Node A   Node B   Node C
       \       |       /
     Shared primitive library
    binary / diagonal / structured
              |
     Residual update to stream
              |
     Optional recurrent execution
```

The graph is a description of the executed transformations, not necessarily a dense weight generator. Apply its operators directly to activations whenever possible. Materializing full matrices at every node would defeat much of the proposed efficiency.

### Architecture components

| Component | Proposed function |
|---|---|
| Residual stream | Higher-precision, wide representation shared by the outer network |
| Primitive library | Learned binary factors, scales, permutations, structured operators |
| Composition nodes | Additive, multiplicative, or residual compositions with learned coefficients |
| Operator graph | Reuse subexpressions across projections, experts, and potentially layers |
| Router | Select a small subset and ordering of primitives or graph paths |
| Latent recurrence | Repeated transformations within a compressed subspace |
| Outer recurrence | Repeated reasoning or refinement at block level |
| Knowledge experts | Optional specialized operators or higher-precision memory modules |

Start with a static graph and ordinary residual connections. Dynamic graph topology, routing, recurrence, and separate knowledge modules are later experiments, not prerequisites.

## 3. Candidate primitive structures

### 3.1 Low-rank residual operators

Let $F_i=U_iD_iV_i$ with binary rectangular factors. Then

$$T=\prod_{i=k}^{1}(I+U_iD_iV_i).$$

Unlike a single low-rank product, $T$ can be full rank. However,

$$\operatorname{rank}(T-I)\leq\sum_i r_i.$$

This follows by telescoping the product into a sum of transformed low-rank updates. Thus full rank alone does not imply broad expressivity: most directions may remain unchanged. With matched total rank, a residual product also does not automatically represent a larger set of matrices than an unrestricted low-rank update. Its possible benefit is the binary parameterization, optimization geometry, and reuse of primitives.

For $d=4096$ and total rank 256, one rank-256 update, four rank-64 updates, or sixteen rank-16 updates all use 0.125 raw BPW. Compare them at matched bits and measured compute. Square identity residuals are appropriate only when input and output dimensions agree; rectangular projections require explicit adapters or a compatible base map. In a transformer that already has an outer skip connection, avoid accidentally adding an unintended second identity path.

### 3.2 Kronecker and tensor structures

A primitive can be constructed as

$$B=\bigotimes_{i=1}^{k}A_i,$$

or as a sum of several such products. The rank of a Kronecker product is the product of component ranks, so a highly compressed structured matrix can be full rank. A $4096\times4096$ binary matrix can, in an extreme example, be represented by six $4\times4$ binary factors: 96 bits, or 12 bytes, before metadata. This describes a severely restricted family, not arbitrary binary matrices.

Useful variants include sums of Kronecker products, tensor trains, butterfly transforms, permutations between factors, and shared structured suboperators. These can mix coordinates across different tensor axes. Implement through tensor reshaping and contraction, not explicit expansion.

### 3.3 Other algebraic primitives

- Diagonal operators: cheap feature-wise scaling.
- Permutations: coordinate mixing without learned dense weights; indices still cost storage.
- Householder reflections: orthogonal transformations defined by vectors; useful for norm-preserving mixing.
- Low-rank projections: selective access to learned subspaces.
- Sparse or butterfly operators: structured communication between coordinates.
- Small binary dense matrices: flexible transformations within latent spaces.

The central tradeoff is compactness versus the family of transformations representable. Full rank is only one property, and is not a substitute for approximation quality or downstream language-model performance.

## 4. Recursive graph and operator reuse

Consider three effective weights:

$$W_1=ABC+DE,\quad W_2=ABF+DE,\quad W_3=ABG+DE.$$

A shared graph stores $P=AB$ and $Q=DE$ as reusable expressions, then defines $W_i=PC_i+Q$. The graph can itself be recursively factored. Parameter sharing reduces storage; actual compute savings require compatible inputs or reusable activations, and should not be assumed from sharing weights alone.

A router might select ordered paths from a primitive bank. With $m$ primitives and $k$ selections with replacement, there are $m^k$ possible sequences. Noncommutativity makes ordering potentially significant. But this is a count of paths, not of distinct learned operators or independent capabilities. Redundancy and router collapse are likely risks.

Possible implementation: start with a fixed directed acyclic graph, learn continuous gates over a small set of allowed edges, then optionally prune or discretize. A later model may select an operator sequence per token or per sequence. Per-sequence routing may be more hardware-friendly than highly irregular token-level routing.

## 5. Integrating continuous operator theory

### 5.1 Scalar foundation discussed in the conversation

The working scalar construction is a conjugated operation on positive reals:

$$A_\Phi(a,b)=\Phi^{-1}(\Phi(a)+\Phi(b)),$$

$$M_\Phi(a,b)=\Phi^{-1}(b\Phi(a)),$$

with an illustrative generator

$$\Phi_q(x)=(1-q)x+q\log x,\qquad q\in[0,1].$$

At $q=0$, the first construction reduces to addition and the second to multiplication. At $q=1$, they reduce to multiplication and exponentiation respectively. Intermediate operations smoothly alter the relationship between operands on the appropriate domain. For $0<q\leq1$, the generator is strictly increasing and onto the real line on positive inputs; at $q=0$ its range is only positive, so the domain of the inverse matters.

This is a working reconstruction from the conversation, not a verified reproduction of the original papers' full operator-rank theory.

### 5.2 Cheap matrix-compatible bridge

A useful starting point is

$$A\oplus_\lambda B=A+B+\lambda AB.$$

For fixed scalar $\lambda$, this operation is associative by direct expansion, generally noncommutative, and satisfies

$$I+\lambda(A\oplus_\lambda B)=(I+\lambda A)(I+\lambda B).$$

It interpolates between addition and residual multiplicative composition. It does **not** approach pure multiplication at large $\lambda$ unless an appropriate normalization is introduced. Applied to activations,

$$(A\oplus_\lambda B)x=Ax+Bx+\lambda A(Bx).$$

No dense matrix product need be formed. For a single node, if $A$ and $B$ are arbitrary trainable operators, some scaling effects may be absorbed into them. To establish that learned composition is useful, compare with matched flexible scaling baselines and examine whether $\lambda$ is identifiable under the chosen normalization.

Allowing distinct coefficients or diagonal gates at different nodes, for instance

$$\Psi(A,B)=A+B+ADB,$$

can make the recursive tree meaningful. The same fixed residual operation everywhere remains associative; tree structure alone does not add expressivity.

### 5.3 Extending interpolation to matrices

One possible spectral extension is

$$\Phi_q(X)=(1-q)X+q\log X,$$

$$\mathcal{A}_q(X,Y)=\Phi_q^{-1}(\Phi_q(X)+\Phi_q(Y)).$$

On symmetric positive-definite matrices this is well-defined by spectral calculus for $0<q\leq1$. At $q=1$ the operation is $\exp(\log X+\log Y)$, which equals $XY$ for commuting matrices but not in general. This operation is itself commutative, so it cannot capture the order-sensitive multiplication of arbitrary matrices. General signed binary matrices need not admit suitable real logarithms, and matrix powers and inverse generators introduce domain and branch issues.

The full scalar interpolation therefore should not be assumed to transfer directly. Matrix logarithms, exponentials, and spectral decompositions can also be too expensive for the intended fast inference path. Use a small SPD latent-space experiment if pursuing this direction.

### 5.4 Noncommutative alternative: Lie-algebraic composition

The Baker–Campbell–Hausdorff expansion, locally where it converges, connects addition with multiplicative composition of exponentials:

$$\log(e^Ae^B)=A+B+\tfrac12[A,B]+\tfrac1{12}[A,[A,B]]+\tfrac1{12}[B,[B,A]]+\cdots,$$

where $[A,B]=AB-BA$. Nested commutators construct higher-order interactions from the same primitives. A practical experimental operator could include a small number of such terms with learned coefficients, applied implicitly to activations. It is not automatically cheaper than ordinary residual products; each additional ordered product costs work, and cancellation may be numerically sensitive.

**Recommendation:** retain conventional matrix algebra as the execution substrate, while using the prior operator theory to constrain or parameterize the composition rules. Do not replace the whole computational algebra before simpler variants establish a measurable advantage.

## 6. Compute and storage: corrected budgeting assumptions

The earlier conversation used optimistic projection-only estimates. A better first-order model is

$$C\approx6N_{\rm active}D\big[(1-f)+fb\big]+C_{\rm extra},$$

where $f$ is the fraction of baseline projection work targeted for compression, $b$ is the retained factor-entry ratio (approximately the targeted BPW for one-bit factors), and $C_{\rm extra}$ accounts for attention score computation, routing, activation recomputation, extra recursion, and other work not already counted. For repeated operators, apply the recurrence multiplier only to the repeated part. FLOP conventions and achieved throughput must be consistent.

Illustrative assumptions: nominal 10B A1B MoE, 80% of active projection work factorized, one pass, H100 delivering 150–300 sustained TFLOPS, rental at $2/hour. These are modeling assumptions, not benchmark results or verified rental prices.

| Tokens | Expert BPW | Projection FLOPs | H100 time (days) | Rental cost |
|---:|---:|---:|---:|---:|
| 20B | 0.1 | 3.36e19 | 1.30–2.59 | $62–124 |
| 20B | 0.3 | 5.28e19 | 2.04–4.07 | $98–196 |
| 100B | 0.1 | 1.68e20 | 6.48–12.96 | $311–622 |
| 100B | 0.3 | 2.64e20 | 10.19–20.37 | $489–978 |
| 200B | 0.1 | 3.36e20 | 12.96–25.93 | $622–1,244 |
| 200B | 0.3 | 5.28e20 | 20.37–40.74 | $978–1,956 |

These exclude additional overhead; small or irregular expert kernels could achieve substantially less throughput. The earlier idealized all-factorized, 450 TFLOPS projections are best treated as arithmetic scenarios, not practical forecasts. Binary weights do not automatically create binary training arithmetic: BF16 activations, shadow weights, and gradient operations remain.

Deployment storage for 10B *fully factorized* nominal weights would be 125 MB at 0.1 BPW or 375 MB at 0.3 BPW, before scales and metadata. This is not the storage of a mixed-precision model with uncompressed shared components. With conventional AdamW at roughly 16 bytes per shadow parameter, factor optimizer states alone could require 16 GB or 48 GB respectively. Add uncompressed parameters, activations, gradients as appropriate to the optimizer accounting, routing, and buffers. One H100 may suffice for a carefully configured 0.1 BPW model, but feasibility requires a memory profile.

## 7. Assessment and research priorities

### What appears most promising

1. **Residual products of low-rank binary factors.** Minimal departure from the LittleBit baseline; tests whether distributed updates improve learning under a fixed bit budget.
2. **Structured full-rank mixing.** Kronecker or butterfly operators may address bottlenecks without storing dense matrices. Pair with permutations and residual updates to avoid overly separable representations.
3. **Learned composition coefficients.** A cheap implementation of the operator-theory connection; tests whether learning relationships between operators is useful.
4. **Shared operator graphs.** Potentially reduce repeated storage across layers and experts; best introduced once individual operators are demonstrably useful.
5. **Nonlinear latent recurrence and routing.** Potentially substantial gains in expressivity, but more difficult to optimize and benchmark fairly.
6. **Full continuous-rank matrix algebra.** A separate, higher-risk mathematical research track; valuable only if it yields useful operations with tractable implementation.

### Main risks

- Binary optimization instability, gradient-estimator bias, scale drift, and vanishing or exploding singular values.
- Rank or separability restrictions that prevent useful representation learning despite apparent full rank.
- Sequential depth, activation memory, routing imbalance, and GPU underutilization offsetting arithmetic savings.
- Parameter sharing reducing specialization; combinatorial path counts exaggerating actual capacity.
- Confounding architectural changes: depth, nonlinearities, training compute, and data exposure must be controlled separately.
- Native training quality may be substantially worse than quantization-aware recovery from a pretrained teacher.
- An operation parameter may be redundant with learned scales; its interpretability needs explicit controls.

## 8. Experimental roadmap

### Phase 0 — operator-level validation

Before training an LLM, implement a reference PyTorch operator library. Test random and structured matrix approximation, gradient stability, effective rank, singular-value distributions, and forward/backward correctness. Profile actual tokens or vectors per second and peak memory on available hardware. Compare against dense and ordinary low-rank implementations. Include matrix targets with controlled spectra and structure so failures can be diagnosed.

### Phase 1 — small language-model ablations

Use a 50–300M nominal dense-equivalent transformer and a fixed tokenizer, data mixture, validation set, sequence length, and training schedule. Start with short pilot runs, then scale promising variants to billions of tokens. Use at least a few seeds for close comparisons.

| ID | Variant | Main hypothesis |
|---|---|---|
| A | Dense BF16 | Quality baseline at same nominal shape |
| B | Smaller dense BF16 | Control at matched actual parameters / compute |
| C | Two-factor binary | Native LittleBit-style reference |
| D | Multi-factor linear chain | Extra latent factors improve approximation |
| E | Residual low-rank products | Distributed updates improve optimization or expressivity |
| F | Structured Kronecker/butterfly | Compact mixing improves quality per bit |
| G | Learned $A+B+\lambda AB$ | Trainable composition adds useful inductive bias |
| H | Nonlinear latent stages | Nested computation improves capability |
| I | Shared static graph | Reuse improves storage efficiency |
| J | Dynamic routing / recurrence | Conditional paths improve compute allocation |

Run distinct matched comparisons: same deployed bit budget, same training FLOPs, same token count, and same measured wall time. These constraints cannot always be met simultaneously. Also report actual trainable shadow parameter count and deployment metadata; comparing only nominal model size is misleading.

### Phase 2 — scale and sparse experts

Scale the strongest variants to a 1B nominal dense architecture, then a small MoE, before committing to 10B A1B. Keep router and shared attention at higher precision initially, and compress experts first. Sweep targeted BPW (0.1, 0.2, 0.3), expert rank, number of factors, and active expert count. Add recurrence independently, training with the intended number of passes.

A dual RTX 3060 setup is useful for correctness tests and initial convergence pilots; rent an H100 once measured throughput and memory justify it. First establish a real cost per billion training tokens, rather than relying on theoretical peak throughput. Save checkpoints and optimizer state to persistent storage and ensure the dataset pipeline is not the bottleneck.

### Phase 3 — operator-theory track

Recover the three original papers and map their precise operation families, domains, and identities to candidate matrix-compatible operators. Prove or test closure, associativity, identity, commutativity, invertibility, and gradient behavior where relevant. Compare learned composition ranks with independent free coefficients and static operations. Investigate whether learned coefficients exhibit stable layer-wise or expert-wise patterns across seeds, and whether intervening on them changes model behavior predictably.

### Evaluation metrics

- Validation cross-entropy / perplexity and convergence versus tokens and FLOPs.
- Downstream reasoning, factual recall, language modeling, and basic tool-use capability where model scale permits.
- Actual deployed bytes, trainable degrees of freedom, optimizer memory, and peak activation memory.
- Measured training tokens/s, inference prefill throughput, decode throughput, and latency.
- Singular-value spectra, effective rank, gradient norms, binary sign changes, and scale distributions.
- Router utilization, path diversity, expert specialization, and quality versus recurrence depth.

### Decision gates

Proceed to larger experiments only if a candidate shows a reproducible improvement over the two-factor baseline at a matched resource budget. A strong initial result would be better validation loss at equal deployed storage and comparable training compute. An even stronger result would show improved end-to-end throughput or reasoning quality at equal storage. Stop or revise a variant if quality gains require disproportionate serial compute, if it fails to converge, or if simpler controls reproduce the gains.

## 9. Longer-term direction: a learned algebraic grammar

The speculative endpoint is a model represented by

$$\mathcal G=(\mathcal P,\mathcal O,\mathcal R),$$

where $\mathcal P$ is a primitive library, $\mathcal O$ a family of composition operators, and $\mathcal R$ a graph or routing rule. Effective transformations are programs over this grammar, rather than explicitly stored arrays. The objective could penalize both description length and execution cost:

$$\mathcal L=\mathcal L_{\rm LM}+\lambda_B\,\operatorname{Bits}(\mathcal G)+\lambda_C\,\operatorname{Cost}(\mathcal G).$$

Actual discrete bit counts and hardware latency are not generally differentiable; practical training would require differentiable proxies, explicit constraints, pruning, or search. A compact description does not imply fast execution, and arbitrary learned matrices need not have compact descriptions.

This links to minimum description length, deep matrix factorization, tensor networks, structured transforms, hypernetworks, modular networks, conditional computation, recurrent transformers, and Lie algebra. These are related research directions, not evidence that the particular proposed combination is novel or effective. A literature and prior-art review is needed before making originality claims.

## 10. Overall read

The strongest idea is not simply reducing numerical precision. It is shifting the unit of learning from scalar weights toward reusable transformations, and eventually toward the rules that govern their interaction. LittleBit provides a concrete starting point because factorization is both a storage representation and an executable computation.

The most defensible near-term hypothesis is that residual, structured, and learnably composed binary factors can improve language-model quality per stored bit relative to ordinary two-factor binary projections. The more ambitious hypothesis is that a recursive grammar of operators can express reasoning computations efficiently through reuse and conditional composition. Neither is established.

The earlier operator theory is on base as a source of inductive biases and mathematically motivated composition rules. It should be developed alongside traditional algebra, not used as a wholesale replacement for it. Start with an inexpensive operator whose meaning is clear, compare it to strong controls, and introduce recursion only when the previous abstraction earns its place empirically.

The ultimate question is whether a network can learn a compact description of useful transformations rather than storing each transformation explicitly, while still executing that description efficiently.

---

**Scope note:** This synthesis uses the conversation's descriptions of LittleBit and the prior operator-theory papers. No new literature search, original-paper verification, implementation, or benchmark was performed for this document. Numerical budgets are illustrative analytical estimates; architecture names and phase ordering are proposed working choices.
