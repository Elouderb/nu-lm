# Hyperoperation-integrated KDA/GDA
## Technical research handoff — three candidate memory mechanisms

### 1. Motivation and scope

Round 31 suggests that KDA and Geodesic Delta Attention (GDA) are complementary: the alternating Quad-Triad obtained validation CE 5.5938 versus 5.6083 for the pure-GDA Quad-Triad, and 3,856 versus 3,292 tok/s. These are preliminary results, not a proof that a unified mechanism will outperform alternating layers. Round 28 also favored split GDA over joint GDA on final-step permutation composition (10.4% versus 4.7%).

The original GDA design sacrificed KDA's per-channel forgetting for scalar decay to retain a rank-three exponential. This handoff proposes three independently testable extensions: (1) factorized channel-wise GDA, (2) split–joint GDA interpolation, and (3) identity–logarithm hyperoperation delta attention. Keep the successful quaternionic ternary FFN, coordinate SwiGLU, and mixer arrangement fixed during attention ablations.

The prior hyperoperation research studies interpolation through generators, including the identity–logarithm family and Lambert W inversion. Here that philosophy is applied to memory operations. The scalar deformation in mechanism 3 is a direct algebraic application; mechanisms 1 and 2 are related operator constructions, not consequences of the prior scalar characterization theorem. No matrix-valued extension of that theorem is assumed.

### 2. Notation and reference mechanisms

Use row-oriented memory state $S\in\mathbb R^{d_v\times d_k}$, unit key $k$, value $v$, retrieval query $p$, and output $y=Sp$. All vectors are columns. Let $P=kk^\top$, $\Omega=ab^\top-ba^\top$ (skew-symmetric, rank at most two), $D=\operatorname{diag}(d_i)$ with $0<d_i\le1$, and $0\le\beta<1$. Confirm actual baseline normalization and gate conventions against the implementation before comparing.

KDA's full affine update in this convention is

$$S^+=SD(I-\beta P)+\beta vk^\top.$$

GDA's reference ODE is

$$\dot S=S(\Omega-\gamma I-\eta P)+\eta vk^\top.$$

For frozen token coefficients, define $G=\Omega-\gamma I-\eta P$, $F=\eta vk^\top$. Then

$$S^+=S e^{\Delta G}+\Delta F\varphi_1(\Delta G),\qquad \varphi_1(X)=\sum_{n=0}^\infty X^n/(n+1)!.$$

The homogeneous transition and forcing must both be matched to claim exact endpoint recovery. Use $\beta=1-e^{-\Delta\eta}$ for unit keys, or $\Delta\eta=-\log(1-\beta)$. KDA channel decay is not generally interchangeable with scalar damping.

### 3. Mechanism 1: Factorized Channel-Wise GDA (FC-GDA)

**Priority: highest.** Restore selective forgetting without introducing a full-dimensional matrix exponential.

Define $A=\Delta\rho\Omega-\Delta\eta P$, with rotational strength $\rho\in[0,1]$, and decay placement $\lambda\in[0,1]$. Consider the ordered affine maps: decay by $D^\lambda$, integrate the geometric correction for duration $\Delta$, then decay by $D^{1-\lambda}$.

$$T_{\rho,\lambda}=D^\lambda e^A D^{1-\lambda},$$

$$U_{\rho,\lambda}=\Delta\eta vk^\top\varphi_1(A)D^{1-\lambda},$$

$$S^+=ST_{\rho,\lambda}+U_{\rho,\lambda}.$$

This specifies a consistent write convention; post-decay also attenuates the new write. Test separately if decay should affect only old state. At $\rho=0,\lambda=1$, the full update exactly equals KDA for unit keys and matched $\beta$. At $D=I,\rho=1$, it recovers GDA without isotropic damping. With scalar $D=e^{-\gamma\Delta}I$, the homogeneous transition matches original GDA, but the forcing generally differs. To recover the original damped affine GDA exactly, include $-\gamma I$ inside the geometric flow and reserve $D$ for additional channel-wise decay; set $D=I$ at the GDA endpoint and $\gamma=0$ at the KDA endpoint. This is the recommended implementation if exact boundaries matter.

At $\lambda=1/2$ the homogeneous transition is symmetric in decay placement (a Strang-style composition of decay and the central flow); this approximates fully coupled diagonal decay, not its exact integration. Learned placement permits asymmetric ordering.

#### Low-rank execution

Let $Q$ span $\{a,b,k\}$, with $r\le3$ and orthonormal columns, and $M=Q^\top A Q$. Then

$$e^A=I+Q(e^M-I)Q^\top,$$

$$\Delta\eta vk^\top\varphi_1(A)=\Delta\eta v(k^\top Q)\varphi_1(M)Q^\top.$$

For scalar damping inside the flow replace $M$ by $M-\gamma\Delta I_r$ in the forcing and multiply the homogeneous exponential by $e^{-\gamma\Delta}$. Avoid dense transitions: apply diagonal scales, multiply $SQ$, apply the small correction, and project back. Use rank-aware orthogonalization; near-collinear $a,b,k$ require care. Compare with a dense FP64 oracle before optimizing.

Per-token state update costs $O(d_vd_kr+d_kr^2+r^3)$, excluding token projections. Chunk-parallel implementations require additional engineering because products of low-rank corrections generally increase rank. The transition remains affine and admits associative composition when parameters depend only on token representations, not on the current recurrent state.

### 4. Mechanism 2: Split–Joint GDA (SJ-GDA)

**Priority: high.** Learn the degree of operator separation, motivated by mixed results from joint and split GDA.

Let $R=\Delta\rho\Omega$, $B=\log D$, $C=\log(1-\beta)P$, and let $q\in[0,1]$ control integration. The homogeneous candidate from the discussion is

$$T_{\rho,q}=e^{(1-q)R}e^{(1-q)B}e^{q(R+B+C)}e^{(1-q)C}.$$

The endpoints are KDA ($\rho=0,q=0$), split rotational KDA ($q=0$), and fully joint channel-wise GDA ($q=1$). For noncommuting generators these are genuinely different transition paths. The central term with arbitrary diagonal $B$ is generally full rank; use a dense reference first, then compare a factorized approximation rather than claiming rank-three exactness.

#### Full affine construction

Define a flow $\mathcal F_{X,J}(t)$ by

$$\mathcal F_{X,J}(t)(S)=S e^{tX}+tJ\varphi_1(tX).$$

In dimensionless token time set $m=-\log(1-\beta)$ and $J=m vk^\top$, so $C=-mP$. Apply, in order:

1. $\mathcal F_{R,0}(1-q)$;
2. $\mathcal F_{B,0}(1-q)$;
3. $\mathcal F_{R+B+C,J}(q)$;
4. $\mathcal F_{C,J}(1-q)$.

For $q=0,\rho=0$, this yields the full KDA update, including $\beta vk^\top$. For $q=1$, it yields the full jointly integrated ODE with channel-wise decay. Scalar decay recovers the original GDA when coefficients match. The stages sum to one unit of each generator and one unit of associative forcing. For sequential row-state affine maps $(T_1,U_1)$ followed by $(T_2,U_2)$, compose as $(T_1T_2,U_1T_2+U_2)$.

#### Cheap rank-three alternative

Factor channel decay externally as in FC-GDA and interpolate rotation and correction only. Inside the diagonal factors apply:

$$\mathcal F_{R,0}(1-q)\;\text{ then }\;\mathcal F_{R+C,J}(q)\;\text{ then }\;\mathcal F_{C,J}(1-q).$$

The central homogeneous transition is $e^{(1-q)R}e^{q(R+C)}e^{(1-q)C}$. It uses the same low-rank subspace; no full matrix exponential is necessary. Use $\lambda=1,\rho=0$ for exact KDA. With no external decay and scalar damping incorporated consistently, the $q=1$ endpoint is original GDA.

The BCH expansion explains why ordering can matter:

$$\log(e^R e^C)=R+C+\tfrac12[R,C]+O((\|R\|+\|C\|)^3).$$

For $C=-mP$, $[R,C]=-m[ R,P]$, and $[\Omega,P]=(\Omega k)k^\top+k(\Omega k)^\top$ has rank at most two. Split operation can introduce useful commutator effects absent from the joint logarithm. Neither variant is inherently superior.

Start with fixed $q=0,1/2,1$ and then learned per-head $q$. Monitor whether gates settle near endpoints or in the interior. Do not infer specialization from gate values alone; perform interventions and compare fixed controls.

### 5. Mechanism 3: Hyperoperation Delta Attention (HDA)

**Priority: exploratory.** Directly use the identity–logarithm deformation from the earlier scalar operator research.

For deformation parameter $\kappa\in[0,1]$, define centered generator

$$\Psi_\kappa(x)=(1-\kappa)(x-1)+\kappa\log x,\quad x>0.$$

Centering makes $x=1$ neutral. The operation $x\star_\kappa y=\Psi_\kappa^{-1}(\Psi_\kappa(x)+\Psi_\kappa(y))$ interpolates between $x+y-1$ and $xy$ where defined. For $\kappa>0$ the inverse exists on all real arguments. At $\kappa=0$, positivity requires arguments greater than $-1$.

Define retention $r_\kappa(s)=\Psi_\kappa^{-1}(-s)$ for $s\ge0$. Then

$$r_0(s)=1-s\;(s<1),\qquad r_1(s)=e^{-s},$$

$$\frac{dr_\kappa}{ds}=-\frac{r_\kappa}{(1-\kappa)r_\kappa+\kappa}.$$

For $0<\kappa<1$, putting $\alpha=(1-\kappa)/\kappa$ gives the real principal Lambert W expression

$$r_\kappa(s)=\frac{W_0(\alpha\exp(\alpha-s/\kappa))}{\alpha}.$$

Use a numerically stable solve instead of forming the exponential for small $\kappa$. Solve in log space $z=\log r\le0$:

$$f(z)=(1-\kappa)\operatorname{expm1}(z)+\kappa z+s=0,$$

$$f'(z)=(1-\kappa)e^z+\kappa.$$

For $\kappa>0$, $z\in[-s/\kappa,0]$ brackets the root. Safeguarded Newton or bisection works as an oracle. Handle endpoints separately, use FP32/FP64 for solver checks, and differentiate implicitly if necessary: $\partial r/\partial s=-r/((1-\kappa)r+\kappa)$ and $\partial r/\partial\kappa=-[\log r-(r-1)]/[(1-\kappa)+\kappa/r]$. Avoid $s\ge1$ near the linear endpoint for clean smooth comparisons.

#### HDA-A: diagonal retention deformation

Replace $D_{ii}=e^{-s_i}$ with $D_{ii}=r_\kappa(s_i)$ in FC-GDA. This is inexpensive and isolates the scalar generator. At $\kappa=1$ it recovers exponential channel retention. A flexible existing decay projection may already learn the same retention values, so compare against matched learned-gate controls; the deformation may merely change optimization rather than expressivity. Token-wise repeated multiplication still occurs in the ordinary recurrence; it is not the same as accumulation under $\star_\kappa$ unless implemented explicitly.

#### HDA-B: coupled spectral deformation

Let $L=\Gamma+mP$ with $\Gamma\succeq0$ diagonal, $m\ge0$. Define $T_\kappa=r_\kappa(L)$ by real symmetric spectral calculus. To specify the full affine update, use

$$S^+=S r_\kappa(L)+m vk^\top h_\kappa(L),$$

$$h_\kappa(s)=\frac{1-r_\kappa(s)}{s},\qquad h_\kappa(0)=1.$$

This choice gives Euler at $\kappa=0$ (with $\lambda_{\max}(L)<1$ for positive retention) and exact dissipative affine integration at $\kappa=1$. For pure unit-key rank-one correction, it reduces to the delta rule with effective $\beta=1-r_\kappa(m)$; that alone is only a gate reparameterization. With several eigenvalues, the deformation changes spectral selectivity in a coupled operator. For cheap experiments use scalar damping plus a low-rank PSD component or a small reduced subspace. Arbitrary channel decay requires dense eigendecomposition or an approximation.

A rotational extension can place $e^{R}$ around the dissipative affine flow, using the split placement as a controlled variable. Do not apply the real symmetric spectral construction directly to a nonsymmetric $\Omega-L$; complex matrix functions require branch choices and additional stability proofs. Also do not claim $r_\kappa$ is an ordinary exponential semigroup for intermediate $\kappa$: generally $r_\kappa(s+t)\ne r_\kappa(s)r_\kappa(t)$.

### 6. Stability, numerical checks, and implementation

For $\Omega^\top=-\Omega$, $\eta,\gamma\ge0$, the symmetric part of GDA's generator is negative semidefinite. Homogeneous flows are Euclidean nonexpansive; products with diagonal contractions remain nonexpansive. HDA spectral transitions are contractions when all eigenvalue retentions lie in $[0,1]$. This does not imply bounded forced state under arbitrary inputs, stable gradients, or full model stability.

For small matrix functions avoid explicit inverse of a potentially singular generator. Use a series or an augmented exponential: the upper-right block of $\exp\left(\begin{smallmatrix}M&I\\0&0\end{smallmatrix}\right)$ equals $\varphi_1(M)$. Compute recurrence and basis in FP32 initially; use FP64 reference tests. Use log-domain decay powers and `-log1p(-beta)` with controlled endpoints.

Minimum correctness tests:

- Full FC-GDA KDA endpoint (random states, keys and values; compare output and gradients).
- Full SJ-GDA KDA and GDA endpoints, including forcing and write order.
- Reduced exponential and forcing versus dense augmented exponential; include degenerate spans and zero rotation.
- Spectral HDA endpoint identities, monotonicity, implicit derivative versus finite differences, and solver residual.
- Contractivity of homogeneous transitions via largest singular value; test long sequences and finite gradients separately.
- Sequential versus chunked affine composition equivalence; no state-conditioned gates in this initial comparison.
- Verify actual packed storage, activation FLOPs, parameters, and wall-clock throughput rather than inferring speed from BPW or asymptotics.

### 7. Suggested experiment matrix

| Arm | Mechanism | Purpose |
|---|---|---|
| A | Standard KDA | Exact associative control |
| B | Current GDA | Original rotational control |
| C | Alternating KDA/GDA | Successful architecture control |
| D | FC-GDA, channel decay, fixed rotation | Isolate selective forgetting |
| E | FC-GDA, learned rotation | Learn KDA–GDA continuum |
| F | FC-GDA, learned decay placement | Test ordering |
| G | SJ-GDA split, fixed q=0 | Operator separation |
| H | SJ-GDA joint, fixed q=1 | Joint integration |
| I | SJ-GDA learned q | Intermediate composition |
| J | HDA-A learned kappa | Scalar decay deformation |
| K | HDA-B spectral deformation | Coupled hyperoperation effect |

Use the same data order, tokenizer, FFN, mixer positions, initialization policy, optimizer, and training token budget wherever possible. Keep headwise vs shared rotation planes controlled. Start with the established d=256, L=6, 400-step quick probes, then replicate winners across seeds and longer runs; confirm at d=512 and recursive passes. Record both equal-token and equal-time/FLOP results. For synthetic tasks use variable reassignment, multi-query recall, protected-key interference, and permutation composition at multiple depths; measure final-step and all-position accuracy separately. Adjust task difficulty to avoid floor effects.

Log validation CE, throughput, peak VRAM, recurrent state norms and effective rank, per-channel decay distribution, rotation strength, placement, integration and deformation gates, normalized commutator norm, gradient norms, and learned gate interventions. If needed use matched parameter controls for additional projections. Do not assume a single homogeneous layer can replace depth-wise specialization; compare alternating and unified mixers at matched locations and budgets.

### 8. Recommended implementation order and research interpretation

1. Implement FC-GDA with exact KDA endpoint and restore per-channel decay; test whether it closes the Round 31 gap before adding other complexity.
2. Test split–joint interpolation on the rank-three central operator; only then consider dense fully joint diagonal generators.
3. Test scalar HDA decay separately, then coupled spectral HDA if the scalar results justify further work.
4. Combine winners only after independent ablations; preserve the alternating KDA/GDA control.

The central research question is whether learned memory mechanisms occupy useful intermediate points between KDA and GDA, or whether explicit specialization is preferable. The hyperoperation connection provides a principled way to ask this question through operator coordinates and generator composition, rather than arbitrary architectural blending. Exact endpoint identities and homogeneous stability are mathematical results under stated assumptions; novelty, practical speed and empirical superiority remain unverified. The description of prior hyperoperation research is based on the discussion, not a fresh manuscript audit.
