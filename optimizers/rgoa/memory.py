"""GDA Associative Curvature Memory for RGOA/GAMD (Section 4).

Implements the continuous-time Geodesic Delta Attention associative memory ODE:
    Omega = a b^T - b a^T
    L_mem = Omega - gamma I - rho k k^T
    dS/dt = S L_mem + rho v k^T

For frozen inputs over step h > 0:
    S_next = S exp(h L_mem) + rho v k^T integral_0^h exp(t L_mem) dt

Provides THREE exact, zero-inversion, singularity-safe implementations:
  1. `gda_write_augmented_ref`: Full (r+1)x(r+1) Van Loan augmented matrix exponential (FP64 reference).
  2. `gda_write_rank1_ref`: Exact closed-form analytical rank-1 formula at Omega=0, ||k||=1 (O(K*r) oracle).
  3. `gda_write` / `memory_write`: Production O(K*r) low-rank span{k, a, b} 4x4 Van Loan update + exact
     scalar decay exp(-h*gamma) outside that 3D subspace (matches `gda_write_augmented_ref` to <1e-13!).

Also provides:
  - `memory_read(S, k)`: Associative recall `c_mem = S @ k` (supports `[K, r]` or batched `[..., K, r]`).
  - `combine_memory_coeffs(c_base, c_mem, alpha_mem, delta)`: `project_l1_ball(c_base + alpha_mem * c_mem, delta)`.
  - `ContextEncoder`: Deterministic, sign-invariant, zero-oracle context -> normalized key `k in R^r`
    combining scalar optimization telemetry + centered sign-invariant quadratic gradient projections
    (plus optional Weyl spectral alignment features).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .weyl import OperatorBasisSpec, project_l1_ball


def _phi1_scalar(x: torch.Tensor) -> torch.Tensor:
    """Exact singularity-safe phi_1(x) = (exp(x) - 1) / x (Taylor series near x = 0)."""
    small = x.abs() < 1e-4
    x_safe = torch.where(small, torch.ones_like(x), x)
    exact = torch.expm1(x_safe) / x_safe
    taylor = 1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * (1.0 / 24.0)))
    return torch.where(small, taylor, exact)


def normalize_key(k: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """L2-normalize key vector(s) along the last dimension; maps near-zero keys cleanly to zero."""
    nrm = torch.linalg.vector_norm(k, dim=-1, keepdim=True)
    safe = nrm.clamp(min=eps)
    valid = (nrm > eps).to(k.dtype)
    return (k / safe) * valid


def _as_broadcast_scalar(val: float | torch.Tensor, ref: torch.Tensor, extra_dims: int) -> torch.Tensor:
    """Convert scalar or batch tensor to broadcast cleanly against ref's leading dims + extra_dims."""
    if not isinstance(val, torch.Tensor):
        t = torch.tensor(float(val), device=ref.device, dtype=ref.dtype)
    else:
        t = val.to(device=ref.device, dtype=ref.dtype)
    while t.ndim < ref.ndim - 2 + extra_dims:
        t = t.unsqueeze(-1)
    return t


def gda_write_augmented_ref(
    S: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: float | torch.Tensor,
    rho: float | torch.Tensor,
    h: float = 1.0,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact (r+1)x(r+1) Van Loan augmented matrix-exponential reference for GDA memory write.

    Shapes:
        S: [..., K, r]
        k: [..., r]     (expected normalized ||k||_2 <= 1; exact for any k!)
        v: [..., K]
        a, b: optional [..., r] defining skew-symmetric Omega = a b^T - b a^T
    """
    *batch_shape, K, r = S.shape
    dtype, device = S.dtype, S.device

    k_t = k.to(device=device, dtype=dtype).expand(*batch_shape, r)
    v_t = v.to(device=device, dtype=dtype).expand(*batch_shape, K)
    g_t = _as_broadcast_scalar(gamma, S, extra_dims=2)  # [..., 1, 1]
    r_t = _as_broadcast_scalar(rho, S, extra_dims=2)    # [..., 1, 1]

    eye = torch.eye(r, device=device, dtype=dtype).expand(*batch_shape, r, r)
    kkT = k_t.unsqueeze(-1) * k_t.unsqueeze(-2)  # [..., r, r]
    L = -g_t * eye - r_t * kkT
    if a is not None and b is not None:
        a_t = a.to(device=device, dtype=dtype).expand(*batch_shape, r)
        b_t = b.to(device=device, dtype=dtype).expand(*batch_shape, r)
        Omega = a_t.unsqueeze(-1) * b_t.unsqueeze(-2) - b_t.unsqueeze(-1) * a_t.unsqueeze(-2)
        L = L + Omega

    # Build (r+1)x(r+1) lower-block-triangular Van Loan matrix:
    #     [[h * L, 0],
    #      [h * k^T, 0]]
    # Its matrix exponential has top-left = exp(h L) and bottom-left = k^T * int_0^h exp(t L) dt!
    M = torch.zeros(*batch_shape, r + 1, r + 1, device=device, dtype=dtype)
    M[..., :r, :r] = h * L
    M[..., r, :r] = h * k_t

    E = torch.linalg.matrix_exp(M)
    T = E[..., :r, :r]       # [..., r, r]
    w_row = E[..., r, :r]    # [..., r]

    forcing = (r_t.squeeze(-1) * v_t).unsqueeze(-1) * w_row.unsqueeze(-2)  # [..., K, r]
    return torch.matmul(S, T) + forcing


def gda_write_rank1_ref(
    S: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: float | torch.Tensor,
    rho: float | torch.Tensor,
    h: float = 1.0,
) -> torch.Tensor:
    """Exact closed-form analytical rank-1 GDA memory update at Omega=0 (exact for any ||k||!).

    When ||k|| = 1:
        S_next = exp(-h*gamma)*S
               + [(exp(-h*(gamma+rho)) - exp(-h*gamma)) * (S k) + rho * h * phi_1(-h*(gamma+rho)) * v] k^T
    Generalizes cleanly to arbitrary ||k|| = n by substituting rho_eff = rho * n^2 and k_hat = k / n.
    """
    *batch_shape, K, r = S.shape
    dtype, device = S.dtype, S.device

    k_t = k.to(device=device, dtype=dtype).expand(*batch_shape, r)
    v_t = v.to(device=device, dtype=dtype).expand(*batch_shape, K)
    g_t = _as_broadcast_scalar(gamma, S, extra_dims=1)  # [..., 1]
    r_t = _as_broadcast_scalar(rho, S, extra_dims=1)    # [..., 1]

    k_sq = (k_t * k_t).sum(dim=-1, keepdim=True)  # [..., 1]
    rho_eff = r_t * k_sq
    decay_perp = torch.exp(-h * g_t)              # [..., 1]
    decay_par = torch.exp(-h * (g_t + rho_eff))   # [..., 1]

    # Note: (decay_par - decay_perp) / k_sq = -h * rho * decay_perp * phi_1(-h * rho * k_sq)
    # Using phi_1 avoids 0/0 when k == 0!
    delta_coeff = -h * r_t * decay_perp * _phi1_scalar(-h * rho_eff)  # [..., 1]
    force_coeff = r_t * h * _phi1_scalar(-h * (g_t + rho_eff))        # [..., 1]

    Sk = torch.matmul(S, k_t.unsqueeze(-1)).squeeze(-1)  # [..., K]
    update_vec = delta_coeff * Sk + force_coeff * v_t    # [..., K]
    return decay_perp.unsqueeze(-1) * S + update_vec.unsqueeze(-1) * k_t.unsqueeze(-2)


def _gram_schmidt_3(
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Singularity-safe orthonormal basis Q [..., r, 3] for span{k, a, b} + coordinates."""
    eps = 1e-12 if k.dtype == torch.float64 else 1e-6

    k_nrm = torch.linalg.vector_norm(k, dim=-1, keepdim=True)
    k_valid = (k_nrm > eps).to(k.dtype)
    q1 = (k / k_nrm.clamp(min=eps)) * k_valid
    k1 = k_nrm * k_valid

    a1 = (a * q1).sum(dim=-1, keepdim=True)
    a_rem = a - a1 * q1
    a2_nrm = torch.linalg.vector_norm(a_rem, dim=-1, keepdim=True)
    a_valid = (a2_nrm > eps).to(k.dtype)
    q2 = (a_rem / a2_nrm.clamp(min=eps)) * a_valid
    a2 = a2_nrm * a_valid

    b1 = (b * q1).sum(dim=-1, keepdim=True)
    b2 = (b * q2).sum(dim=-1, keepdim=True)
    b_rem = b - b1 * q1 - b2 * q2
    b3_nrm = torch.linalg.vector_norm(b_rem, dim=-1, keepdim=True)
    b_valid = (b3_nrm > eps).to(k.dtype)
    q3 = (b_rem / b3_nrm.clamp(min=eps)) * b_valid
    b3 = b3_nrm * b_valid

    Q = torch.stack((q1, q2, q3), dim=-1)  # [..., r, 3]
    z = torch.zeros_like(k1)
    k_coef = torch.cat((k1, z, z), dim=-1)    # [..., 3]
    a_coef = torch.cat((a1, a2, z), dim=-1)   # [..., 3]
    b_coef = torch.cat((b1, b2, b3), dim=-1)  # [..., 3]
    return Q, k_coef, a_coef, b_coef


def gda_write(
    S: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: float | torch.Tensor,
    rho: float | torch.Tensor,
    h: float = 1.0,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Production exact O(K*r) GDA memory write exploiting span{k, a, b} + scalar decay outside.

    Matches `gda_write_augmented_ref` to machine precision (~1e-14 in FP64) while only exponentiating
    a tiny 4x4 matrix (or closed-form rank-1 when a or b is None).
    """
    if a is None or b is None:
        return gda_write_rank1_ref(S, k, v, gamma=gamma, rho=rho, h=h)

    *batch_shape, K, r = S.shape
    dtype, device = S.dtype, S.device

    k_t = k.to(device=device, dtype=dtype).expand(*batch_shape, r)
    v_t = v.to(device=device, dtype=dtype).expand(*batch_shape, K)
    a_t = a.to(device=device, dtype=dtype).expand(*batch_shape, r)
    b_t = b.to(device=device, dtype=dtype).expand(*batch_shape, r)
    g_t = _as_broadcast_scalar(gamma, S, extra_dims=2)  # [..., 1, 1]
    r_t = _as_broadcast_scalar(rho, S, extra_dims=2)    # [..., 1, 1]

    Q, k_c, a_c, b_c = _gram_schmidt_3(k_t, a_t, b_t)  # Q: [..., r, 3]

    eye3 = torch.eye(3, device=device, dtype=dtype).expand(*batch_shape, 3, 3)
    Omega3 = a_c.unsqueeze(-1) * b_c.unsqueeze(-2) - b_c.unsqueeze(-1) * a_c.unsqueeze(-2)
    kk3 = k_c.unsqueeze(-1) * k_c.unsqueeze(-2)
    L3 = Omega3 - g_t * eye3 - r_t * kk3  # [..., 3, 3]

    # Tiny 4x4 Van Loan augmented exponential!
    M4 = torch.zeros(*batch_shape, 4, 4, device=device, dtype=dtype)
    M4[..., :3, :3] = h * L3
    M4[..., 3, :3] = h * k_c

    E4 = torch.linalg.matrix_exp(M4)
    E3 = E4[..., :3, :3]   # [..., 3, 3]
    w3 = E4[..., 3, :3]    # [..., 3]

    decay = torch.exp(-h * g_t)  # [..., 1, 1]
    # Exact rank-3 update: S_next = exp(-h*gamma) S + (S Q)(E3 - exp(-h*gamma) I3) Q^T + rho v (Q w3)^T
    SQ = torch.matmul(S, Q)  # [..., K, 3]
    dE3 = E3 - decay * eye3  # [..., 3, 3]
    subspace_delta = torch.matmul(torch.matmul(SQ, dE3), Q.transpose(-1, -2))  # [..., K, r]
    w_full = torch.matmul(Q, w3.unsqueeze(-1)).squeeze(-1)  # [..., r]
    forcing = (r_t.squeeze(-1) * v_t).unsqueeze(-1) * w_full.unsqueeze(-2)  # [..., K, r]
    return decay * S + subspace_delta + forcing


def memory_read(S: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Associative curvature recall: c_mem = S @ k. Supports [K, r] or batched [..., K, r]."""
    k_t = k.to(device=S.device, dtype=S.dtype)
    if S.ndim > k_t.ndim + 1:
        # Broadcast shared key [r] across batched memory [n_blocks, K, r]
        k_t = k_t.expand(*S.shape[:-2], S.shape[-1])
    return torch.matmul(S, k_t.unsqueeze(-1)).squeeze(-1)


def memory_write(
    S: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    controls: "GDAMemoryControls",
) -> torch.Tensor:
    """Typed convenience wrapper matching the handoff public API."""
    gamma = max(float(controls.gamma), float(controls.gamma_min))
    rho = max(float(controls.rho), 0.0)
    return gda_write(S, k, v, gamma=gamma, rho=rho, h=controls.h, a=controls.a, b=controls.b)


def combine_memory_coeffs(
    c_base: torch.Tensor,
    c_mem: torch.Tensor,
    alpha_mem: float,
    delta: float,
) -> torch.Tensor:
    """Combine base/instantaneous coefficients with recalled memory inside the admissible L1 ball."""
    return project_l1_ball(c_base + alpha_mem * c_mem, delta)


@dataclass
class GDAMemoryControls:
    gamma: float = 0.02
    rho: float = 0.5
    h: float = 1.0
    gamma_min: float = 1e-4
    a: Optional[torch.Tensor] = None
    b: Optional[torch.Tensor] = None


class ContextEncoder:
    """Deterministic, sign-invariant, zero-oracle context -> normalized key k in R^r (Section 4).

    Why sign-invariant gradient projections?
      Curvature H is invariant under x - x* -> -(x - x*) (which flips g -> -g). If a key were odd
      in g (k(-g) = -k(g)), recalling S @ (-k) = -S @ k would NEGATE the curvature preconditioner!
      Using centered quadratic projections `(p_a^T g_hat)^2 - (p_b^T g_hat)^2` (plus optional Weyl
      Rayleigh features `g_hat^T Q_j g_hat`) guarantees:
        1. Exact sign invariance: encode(-g) == encode(+g)
        2. Zero mean under isotropic gradients (regime keys stay well-separated!)
        3. Zero oracle regime labels.
    """

    def __init__(
        self,
        d: int,
        r: int = 16,
        seed: int = 123,
        include_scalars: bool = True,
        spec: Optional[OperatorBasisSpec] = None,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device] = None,
    ) -> None:
        self.d = d
        self.r = r
        self.include_scalars = include_scalars
        self.spec = spec
        dev = device if device is not None else torch.device("cpu")

        n_scalars = 4 if include_scalars else 0
        if r <= n_scalars:
            raise ValueError(f"Key dim r={r} must exceed n_scalars={n_scalars}")
        self.n_scalars = n_scalars
        self.n_proj = r - n_scalars

        # Generate fixed deterministic paired unit projection directions (P_a, P_b) in R^{n_proj x d}
        gen = torch.Generator().manual_seed(seed)
        raw_a = torch.randn(self.n_proj, d, generator=gen, dtype=torch.float64)
        raw_b = torch.randn(self.n_proj, d, generator=gen, dtype=torch.float64)
        # Orthonormalize pairs against each other row-wise so (p_a^T g)^2 - (p_b^T g)^2 has clean variance!
        raw_a = raw_a / torch.linalg.vector_norm(raw_a, dim=-1, keepdim=True).clamp(min=1e-12)
        dot_ab = (raw_a * raw_b).sum(dim=-1, keepdim=True)
        raw_b = raw_b - dot_ab * raw_a
        raw_b = raw_b / torch.linalg.vector_norm(raw_b, dim=-1, keepdim=True).clamp(min=1e-12)
        self.P_a = raw_a.to(device=dev, dtype=dtype)
        self.P_b = raw_b.to(device=dev, dtype=dtype)

    def encode(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        prev_g: Optional[torch.Tensor] = None,
        curv_ratio: float = 1.0,
        secant_res: float = 1.0,
        g_ema_dir: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode current optimization state into an L2-normalized key k in R^r.

        If `g_ema_dir` (e.g. normalized recent gradient or secant dy) is provided, uses it alongside g
        for smoother regime fingerprinting.
        """
        dtype, device = g.dtype, g.device
        g_vec = g.reshape(-1)
        x_vec = x.reshape(-1)
        g_norm = torch.linalg.vector_norm(g_vec).clamp(min=1e-30)
        g_hat = g_vec / g_norm

        if g_ema_dir is not None:
            d_vec = g_ema_dir.reshape(-1)
            d_norm = torch.linalg.vector_norm(d_vec)
            if float(d_norm.item()) > 1e-12:
                g_hat = d_vec / d_norm

        Pa = self.P_a.to(device=device, dtype=dtype)
        Pb = self.P_b.to(device=device, dtype=dtype)

        feats = []
        # Optional Weyl spectral Rayleigh fingerprint: phi_j(g_hat) = 0.5 * g_hat^T (W_j + W_j^T) g_hat
        # Strictly even/sign-invariant (phi(-g) == phi(g)), optimum-independent, zero oracle!
        n_weyl_used = 0
        if self.spec is not None and len(self.spec.active_sym_indices) > 0:
            blk = self.spec.block_size
            n_full = self.d // blk
            if n_full > 0:
                main_d = n_full * blk
                g_blk = g_hat[:main_d].reshape(n_full, blk)
                # Exclude pure identity (0, 0) since g_hat^T I g_hat == 1 carries no directional info
                keep_pos = [
                    pos for pos, j in enumerate(self.spec.active_sym_indices)
                    if not (self.spec.kind == "weyl" and self.spec.pairs is not None and self.spec.pairs[j] == (0, 0))
                ]
                keep_pos = keep_pos[: self.n_proj]
                if keep_pos:
                    if self.spec.dense_Q_act is not None:
                        Q_sel = self.spec.dense_Q_act[keep_pos].to(device=device, dtype=dtype)  # [M, blk, blk]
                        # 0.5 * sum_g g_blk[g]^T Q_sel[m] g_blk[g]
                        rayleigh = 0.5 * torch.einsum("gr,mrc,gc->m", g_blk, Q_sel, g_blk)
                    else:
                        from .weyl import apply_basis_single
                        vals = []
                        for pos in keep_pos:
                            j = self.spec.active_sym_indices[pos]
                            vals.append(torch.dot(g_hat, apply_basis_single(g_hat, j, self.spec, adjoint=False)))
                        rayleigh = torch.stack(vals, dim=0)
                    weyl_feat = torch.tanh(rayleigh * (0.5 * math.sqrt(float(self.d))))
                    feats.append(weyl_feat)
                    n_weyl_used = len(keep_pos)

        n_rand_rem = self.n_proj - n_weyl_used
        if n_rand_rem > 0:
            # Centered sign-invariant quadratic projections, scaled by d/sqrt(2) -> O(1) unit variance!
            pa_g = torch.matmul(Pa[:n_rand_rem], g_hat)
            pb_g = torch.matmul(Pb[:n_rand_rem], g_hat)
            rand_feat = torch.tanh((pa_g * pa_g - pb_g * pb_g) * (float(self.d) / math.sqrt(2.0)))
            feats.append(rand_feat)

        proj_feat = torch.cat(feats, dim=0) if len(feats) > 1 else feats[0]

        if not self.include_scalars:
            return normalize_key(proj_feat)

        # Deterministic bounded scalar telemetry features (Section 4)
        # 1. Gradient alignment |cos(g, prev_g)| (sign-invariant!)
        if prev_g is not None:
            pg = prev_g.reshape(-1)
            pg_n = torch.linalg.vector_norm(pg)
            if float(pg_n.item()) > 1e-12:
                g_align = float((torch.dot(g_vec, pg) / (g_norm * pg_n)).abs().item())
            else:
                g_align = 0.0
        else:
            g_align = 0.0

        # 2. Log curvature ratio (captures regime stiffness scale!), 3. Secant residual, 4. Log param RMS
        log_curv = math.tanh(0.25 * math.log(max(curv_ratio, 1e-12)))
        res_feat = math.tanh(secant_res - 0.5)
        x_rms = math.tanh(0.25 * math.log(max(float(torch.sqrt((x_vec * x_vec).mean()).item()), 1e-12)))

        # Weight scalar features modestly (0.35) so spectral direction projections dominate regime separation
        scalars = torch.tensor(
            [0.35 * (2.0 * g_align - 1.0), 0.35 * log_curv, 0.35 * res_feat, 0.35 * x_rms],
            device=device,
            dtype=dtype,
        )
        raw_k = torch.cat((scalars, proj_feat), dim=0)
        return normalize_key(raw_k)


# ==============================================================================
# Semidirect Product `Simplex ⋉ Split-GDA` Curvature Memory (OPT-52 & LANG-44/45)
# ==============================================================================
@dataclass(frozen=True)
class SimplexGDAConfig:
    """Configuration for focus-routed `Simplex ⋉ Split-GDA` associative curvature memory.

    Resolves the Lean-proved Hilbert / von Neumann focus-switching obstruction (`OPT-52`)
    by pairing M strictly l2-contractive Euclidean GDA slots `S_0..S_{M-1}` with a sharp
    row-stochastic l1-simplex focus vector `p_t in Delta^{M-1}` that gates focused vs.
    background slot writes and bilinear readout (`LANG-44`, with boundary snapping per `LANG-45`).
    """

    n_slots: int = 8
    gamma_hit: float = 0.01
    gamma_miss: float = 1e-4       # protects unfocused slots while keeping strict contraction!
    rho_hit: float = 0.8
    h: float = 1.0
    temp: float = 0.08             # sharp softmax temperature to avoid soft-interior bias (LANG-45)
    novelty_thresh: float = 0.45   # cosine threshold below which a fresh unused slot is allocated
    proto_lr: float = 0.15         # prototype EMA tracking rate on focused slot
    hard_snap: bool = True         # snap high-confidence focus to simplex vertex (LANG-45)


@dataclass
class SimplexGDAState:
    S: torch.Tensor        # [M, K, r] M Euclidean GDA curvature slots
    U: torch.Tensor        # [M, r]    unit-normalized slot key prototypes
    used: torch.Tensor     # [M]       float mask in {0.0, 1.0}
    p_focus: torch.Tensor  # [M]       last simplex focus vector in Delta^{M-1}


def init_simplex_gda(
    K: int,
    r: int,
    n_slots: int = 8,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> SimplexGDAState:
    dev = device if device is not None else torch.device("cpu")
    p0 = torch.zeros(n_slots, device=dev, dtype=dtype)
    p0[0] = 1.0
    return SimplexGDAState(
        S=torch.zeros(n_slots, K, r, device=dev, dtype=dtype),
        U=torch.zeros(n_slots, r, device=dev, dtype=dtype),
        used=torch.zeros(n_slots, device=dev, dtype=dtype),
        p_focus=p0,
    )


def simplex_focus_route(
    k: torch.Tensor,
    U: torch.Tensor,
    used: torch.Tensor,
    cfg: SimplexGDAConfig,
) -> torch.Tensor:
    """Zero-oracle deterministic routing k -> p_t in l1-simplex Delta^{M-1}."""
    M = U.shape[0]
    k_t = normalize_key(k.to(device=U.device, dtype=U.dtype))
    n_used = int((used > 0.5).sum().item())

    if n_used == 0:
        p = torch.zeros(M, device=U.device, dtype=U.dtype)
        p[0] = 1.0
        return p

    sims = torch.matmul(U, k_t)  # [M]
    used_mask = used > 0.5
    sims_used = torch.where(used_mask, sims, torch.full_like(sims, -1e9))
    best_sim = float(sims_used.max().item())

    # Allocate a fresh unused slot if key is genuinely novel (e.g. unseen regime D!)
    if best_sim < cfg.novelty_thresh and n_used < M:
        free_idx = int((~used_mask).to(torch.int64).argmax().item())
        p = torch.zeros(M, device=U.device, dtype=U.dtype)
        p[free_idx] = 1.0
        return p

    logits = sims_used / max(cfg.temp, 1e-4)
    logits = logits - logits.max()
    p = torch.softmax(logits, dim=0)
    if cfg.hard_snap and float(p.max().item()) >= 0.55:
        idx = int(p.argmax().item())
        p_hard = torch.zeros_like(p)
        p_hard[idx] = 1.0
        return p_hard
    return p


def simplex_gda_read(
    state: SimplexGDAState,
    k: torch.Tensor,
    cfg: SimplexGDAConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Focus-routed bilinear readout: c_mem = sum_a p_t[a] * (S_a @ k), returns (c_mem, p_t)."""
    p_cur = simplex_focus_route(k, state.U, state.used, cfg)
    k_t = normalize_key(k.to(device=state.S.device, dtype=state.S.dtype))
    c_slots = memory_read(state.S, k_t)  # [M, K]
    c_mem = torch.matmul(p_cur.unsqueeze(0), c_slots).squeeze(0)  # [K]
    return c_mem, p_cur


def simplex_gda_write(
    state: SimplexGDAState,
    k_prev: torch.Tensor,
    v: torch.Tensor,
    p_prev: torch.Tensor,
    cfg: SimplexGDAConfig,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
) -> SimplexGDAState:
    """Semidirect product `Simplex ⋉ Split-GDA` write: p_prev gates hit vs. miss GDA updates per slot."""
    M = state.S.shape[0]
    k_t = normalize_key(k_prev.to(device=state.S.device, dtype=state.S.dtype))
    v_t = v.to(device=state.S.device, dtype=state.S.dtype)
    p_t = p_prev.to(device=state.S.device, dtype=state.S.dtype)

    # Per-slot contraction & write rates: focused slot writes at rho_hit; background slots stay protected!
    rho_slots = p_t * cfg.rho_hit
    gamma_slots = p_t * cfg.gamma_hit + (1.0 - p_t) * cfg.gamma_miss

    S_next = gda_write(
        state.S,
        k_t.unsqueeze(0).expand(M, -1),
        v_t.unsqueeze(0).expand(M, -1),
        gamma=gamma_slots,
        rho=rho_slots,
        h=cfg.h,
        a=None if a is None else a.unsqueeze(0).expand(M, -1),
        b=None if b is None else b.unsqueeze(0).expand(M, -1),
    )

    U_next = state.U.clone()
    used_next = state.used.clone()
    for idx in range(M):
        w = float(p_t[idx].item())
        if w <= 1e-6:
            continue
        if float(used_next[idx].item()) < 0.5 and w >= 0.5:
            U_next[idx] = k_t
            used_next[idx] = 1.0
        elif float(used_next[idx].item()) >= 0.5:
            eta = cfg.proto_lr * w
            U_next[idx] = normalize_key((1.0 - eta) * U_next[idx] + eta * k_t)

    return SimplexGDAState(S=S_next, U=U_next, used=used_next, p_focus=p_t.clone())

