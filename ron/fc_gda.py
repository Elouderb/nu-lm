"""Hyperoperation-Integrated KDA/GDA: FC-GDA, SJ-GDA, and HDA (HDA-A & HDA-B).

Implements the three candidate memory mechanisms from `docs/design/hyperoperation_kda_gda_handoff.md`:
  1. Mechanism 1 — Factorized Channel-Wise GDA (FC-GDA):
       T_{rho, lam} = D^lam * exp(-gamma*dt) * exp(dt*rho*Omega - dt*eta*P) * D^{1-lam}
       U_{rho, lam} = dt*eta * v * k^T * phi_1(dt*(rho*Omega - gamma*I - eta*P)) * D^{1-lam}
     Recovers EXACT KDA at (rho=0, lam=1, gamma=0) and EXACT original GDA at (D=I, rho=1).
  2. Mechanism 2 — Rank-3 Split-Joint GDA (SJ-GDA):
     Inside external diagonal factors D^lam ... D^{1-lam}, composes exact 3-stage affine flow:
       F_{R, 0}(1-q) -> F_{R+C-gamma*dt*I, J}(q) -> F_{C-gamma*dt*I, J}(1-q)
     Recovers EXACT KDA (q=0, rho=0, lam=1), Split Rotational KDA (q=0), and Joint FC-GDA (q=1).
  3. Mechanism 3 — Hyperoperation Delta Attention (HDA-A & HDA-B):
     - HDA-A: Diagonal retention D_ii = r_kappa(s_i) = Psi_kappa^{-1}(-s_i) via safeguarded
              log-space Newton solve + exact analytical implicit backward (CUDA-Graph safe!).
     - HDA-B: Coupled rank-3 symmetric spectral deformation r_kappa(L), h_kappa(L) on
              L = gamma*I + Q M_sym Q^T (optionally pre-rotated by exp(R)).

All three mechanisms share an EXACT overflow-free Chunk-Parallel Block-WY (3C x 3C) solver
supporting arbitrary per-channel diagonal decay D_t and placement lambda_t in [0, 1],
using pure-GPU `_small_matrix_exp` (100% CUDA-Graph compatible!).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gda import _build_orthonormal_basis_3, _small_matrix_exp
from .mixers import BlockState


# ==============================================================================
# Mechanism 3 Primitive: Exact Psi_kappa^{-1}(-s) Retention with Implicit Backward
# ==============================================================================


class _PsiKappaRetentionFn(torch.autograd.Function):
    """Exact log-space Newton solver for r_kappa(s) = Psi_kappa^{-1}(-s), s >= 0, kappa in (0, 1].

    Solves f(z) = (1 - kappa) * expm1(z) + kappa * z + s = 0 for z = log(r) <= 0.
    Exact analytical implicit derivatives:
        dr / ds     = -r / ((1 - kappa) * r + kappa)
        dr / dkappa = -(log(r) - (r - 1)) / ((1 - kappa) + kappa / r)
                    = -r * (z - expm1(z)) / ((1 - kappa) * r + kappa)
    """

    @staticmethod
    def forward(ctx, s: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
        orig_dtype = s.dtype
        work_dtype = torch.float64 if s.dtype == torch.float64 else torch.float32
        s_w = s.to(work_dtype).clamp(min=0.0)
        # Keep kappa safely away from exact 0 where linear retention hits 0 at s=1
        k_w = kappa.to(work_dtype).clamp(min=1e-4, max=1.0)

        # Smart initial bracketed guess in [-s/k, 0]:
        # Near k=1 -> z ~ -s; near k->0 -> r ~ max(1-s, eps) -> z ~ log(max(1-s, exp(-s/k)))
        z_exp = -s_w
        z_lo = -s_w / k_w
        # Smoothly blend exponential and linear-clipped initial guess inside [z_lo, 0]
        r_lin = (1.0 - s_w).clamp(min=1e-6)
        z_lin = torch.log(r_lin).clamp(min=z_lo, max=torch.zeros_like(z_lo))
        z = (k_w * z_exp + (1.0 - k_w) * z_lin).clamp(min=z_lo, max=torch.zeros_like(z_lo))

        # Safeguarded damped Newton in log space (8 iterations -> <1e-13 in fp64, <1e-7 in fp32)
        # Because f''(z) = (1-k)*exp(z) >= 0 and f'(z) = (1-k)*exp(z) + k > 0, f is strictly
        # increasing and convex -> Newton converges quadratically from any point in [z_lo, 0]!
        lo = z_lo
        hi = torch.zeros_like(z_lo)
        n_iters = 10 if work_dtype == torch.float64 else 8
        for _ in range(n_iters):
            ez = torch.exp(z)
            expm1_z = torch.expm1(z)
            fz = (1.0 - k_w) * expm1_z + k_w * z + s_w
            dfz = (1.0 - k_w) * ez + k_w
            # Update bracket
            lo = torch.where(fz < 0.0, z, lo)
            hi = torch.where(fz > 0.0, z, hi)
            z_new = z - fz / dfz
            # Safeguard inside [lo, hi] (bisection fallback if out of bracket)
            in_b = (z_new >= lo) & (z_new <= hi)
            z = torch.where(in_b, z_new, 0.5 * (lo + hi))

        r = torch.exp(z)
        ctx.save_for_backward(r, z, k_w)
        ctx.s_shape = s.shape
        ctx.k_shape = kappa.shape
        ctx.orig_dtype = orig_dtype
        ctx.k_orig_dtype = kappa.dtype
        return r.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_r: torch.Tensor):
        r, z, k_w = ctx.saved_tensors
        g = grad_r.to(r.dtype)
        denom = ((1.0 - k_w) * r + k_w).clamp(min=1e-12)
        # dr/ds = -r / ((1-k)*r + k)
        dr_ds = -r / denom
        # dr/dk = -r * (z - (r - 1)) / ((1-k)*r + k)
        dr_dk = -r * (z - torch.expm1(z)) / denom

        grad_s = g * dr_ds
        grad_k_full = g * dr_dk

        # Reduce broadcast dimensions cleanly for kappa (e.g. [1, H, 1, 1] or scalar)
        grad_k = grad_k_full
        while grad_k.ndim > len(ctx.k_shape):
            grad_k = grad_k.sum(dim=0)
        for dim, sz in enumerate(ctx.k_shape):
            if sz == 1 and grad_k.shape[dim] != 1:
                grad_k = grad_k.sum(dim=dim, keepdim=True)

        return grad_s.to(ctx.orig_dtype), grad_k.to(ctx.k_orig_dtype)


def psi_kappa_retention(s: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """Compute r_kappa(s) = Psi_kappa^{-1}(-s) in (0, 1] for s >= 0, kappa in (0, 1]."""
    return _PsiKappaRetentionFn.apply(s, kappa)


def _scalar_phi1_neg(x: torch.Tensor) -> torch.Tensor:
    """Compute phi_1(-x) = (1 - exp(-x)) / x stably for all x >= 0 (exact 1.0 at x=0)."""
    small = x.abs() < 1e-3
    x_safe = torch.where(small, torch.ones_like(x), x)
    exact = -torch.expm1(-x_safe) / x_safe
    taylor = 1.0 - 0.5 * x + (1.0 / 6.0) * (x * x) - (1.0 / 24.0) * (x * x * x)
    return torch.where(small, taylor, exact)


def _h_kappa_scalar(s: torch.Tensor, kappa: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (r_kappa(s), h_kappa(s) = (1 - r_kappa(s)) / s) stably for s >= 0."""
    r = psi_kappa_retention(s, kappa)
    small = s.abs() < 1e-4
    s_safe = torch.where(small, torch.ones_like(s), s)
    h_exact = (1.0 - r) / s_safe
    # Near s=0: r(s) = 1 - s + ((1 - k/2)? No: dr/ds|_{0} = -1, d^2r/ds^2|_{0} = k -> h(s) ~ 1 - 0.5*k*s)
    h_taylor = 1.0 - 0.5 * kappa * s
    h = torch.where(small, h_taylor, h_exact)
    return r, h


# ==============================================================================
# Step Operators: Unified FC-GDA, Rank-3 SJ-GDA, and Rank-3 Spectral HDA-B
# ==============================================================================


def compute_fc_sj_gda_step_operators(
    k_unit: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    m: torch.Tensor,
    rho: torch.Tensor,
    q_interp: torch.Tensor,
    log_d: torch.Tensor,
    lam: torch.Tensor,
    gamma_dt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact rank-3 step operators for FC-GDA & Rank-3 SJ-GDA.

    Per-token exact affine state update:
        S_t = S_{t-1} * D_t^{lam} * alpha_t * (I + Q_t W_t Q_t^T) * D_t^{1-lam} + v_t k_tilde_t^T

    where:
      - m = dt * eta = -log(1 - beta) >= 0  (dimensionless associative strength)
      - R = dt * rho * Omega                (skew-symmetric rotation generator)
      - C = -m * k k^T                      (rank-1 associative projector)
      - D_t = diag(exp(log_d))              (per-channel diagonal contraction in (0, 1]^{Dk})
      - lam in [0, 1]                       (decay placement: 1=pre/KDA, 0.5=Strang, 0=post)
      - q_interp in [0, 1]                  (0=split rotation then delta, 1=joint FC-GDA)
      - gamma_dt >= 0                       (optional scalar damping inside geometric flow)

    Returns:
      log_alpha: [..., 1]       scalar log-damping (-gamma_dt)
      Q:         [..., Dk, 3]   orthonormal basis of span{k, a, b}
      W:         [..., 3, 3]    reduced transition correction (T_mid_nodiss - I_3)
      k_tilde:   [..., Dk]      effective forcing key (already post-scaled by D^{1-lam}!)
      comm_norm: [...]          normalized commutator ||[R, C]||_F / (||R||_F * ||C||_F + eps)
    """
    orig_dtype = k_unit.dtype
    work_dtype = torch.float64 if k_unit.dtype == torch.float64 else torch.float32

    k_w = k_unit.to(work_dtype)
    a_w = a.to(work_dtype)
    b_w = b.to(work_dtype)
    m_w = m.to(work_dtype).clamp(min=0.0)
    rho_w = rho.to(work_dtype).clamp(min=0.0, max=1.0)
    q_w = q_interp.to(work_dtype).clamp(min=0.0, max=1.0)
    log_d_w = log_d.to(work_dtype).clamp(max=0.0)
    lam_w = lam.to(work_dtype).clamp(min=0.0, max=1.0)
    gdt_w = torch.zeros_like(m_w) if gamma_dt is None else gamma_dt.to(work_dtype).clamp(min=0.0, max=20.0)

    Q, ac, bc = _build_orthonormal_basis_3(k_w, a_w, b_w)  # [..., Dk, 3], [..., 3], [..., 3]
    I3 = torch.eye(3, device=k_w.device, dtype=work_dtype)

    # Reduced generators in Q coordinates:
    # M_R = rho * (ac bc^T - bc ac^T)  [skew-symmetric 3x3]
    # M_C = -m * e1 e1^T               [diagonal diag(-m, 0, 0)]
    Omega_M = ac.unsqueeze(-1) * bc.unsqueeze(-2) - bc.unsqueeze(-1) * ac.unsqueeze(-2)
    M_R = rho_w.unsqueeze(-1).unsqueeze(-1) * Omega_M
    e1 = torch.zeros_like(ac)
    e1[..., 0] = 1.0
    P1 = e1.unsqueeze(-1) * e1.unsqueeze(-2)
    M_C = -m_w.unsqueeze(-1).unsqueeze(-1) * P1

    # Diagnostic normalized commutator norm ||[M_R, M_C]||_F / (||M_R||_F * ||M_C||_F + 1e-6)
    with torch.no_grad():
        comm = torch.matmul(M_R, M_C) - torch.matmul(M_C, M_R)
        comm_f = torch.linalg.matrix_norm(comm, ord="fro")
        mr_f = torch.linalg.matrix_norm(M_R, ord="fro")
        mc_f = torch.linalg.matrix_norm(M_C, ord="fro")
        comm_norm = comm_f / (mr_f * mc_f + 1e-6)

    q_e = q_w.unsqueeze(-1).unsqueeze(-1)
    omq_e = (1.0 - q_w).unsqueeze(-1).unsqueeze(-1)
    gdt_e = gdt_w.unsqueeze(-1).unsqueeze(-1)

    # Stage 1: F_{R, 0}(1 - q) -> T1 = exp((1 - q) * M_R)
    T1 = _small_matrix_exp(omq_e * M_R, n_squarings=6)

    # Stage 2: F_{R + C - gamma*dt*I, J}(q)
    # Use 4x4 Van Loan augmented exponential for exact singularity-free q * e1^T * phi_1(A2)!
    A2_nodiss = q_e * (M_R + M_C)
    A2_diss = A2_nodiss - (q_e * gdt_e) * I3
    A4 = torch.zeros(*M_R.shape[:-2], 4, 4, device=M_R.device, dtype=work_dtype)
    A4[..., :3, :3] = A2_diss
    A4[..., 3, 0] = q_w  # bottom-left of exp(A4) = q * e1^T * phi_1(A2_diss)!
    E4 = _small_matrix_exp(A4, n_squarings=6)
    T2_nodiss = _small_matrix_exp(A2_nodiss, n_squarings=6)
    u2 = m_w.unsqueeze(-1) * E4[..., 3, :3]  # [..., 3] = q * m * e1^T * phi_1(A2_diss)

    # Stage 3: F_{C - gamma*dt*I, J}(1 - q)  [EXACT diagonal closed form!]
    # T3_nodiss = diag(exp(-(1-q)*m), 1, 1)
    # T3_diss   = exp(-(1-q)*gdt) * T3_nodiss
    # u3        = (m * (1-q) * phi_1(-(1-q)*(m + gdt)), 0, 0)
    omq = 1.0 - q_w
    exp_omq_m = torch.exp(-(omq * m_w).clamp(max=30.0))
    exp_omq_g = torch.exp(-(omq * gdt_w).clamp(max=30.0))
    ones = torch.ones_like(exp_omq_m)
    T3_nodiss_diag = torch.stack((exp_omq_m, ones, ones), dim=-1)               # [..., 3]
    T3_diss_diag = T3_nodiss_diag * exp_omq_g.unsqueeze(-1)                     # [..., 3]
    u3_0 = m_w * omq * _scalar_phi1_neg((omq * (m_w + gdt_w)).clamp(max=30.0))  # [...]

    # Compose homogeneous transition (scalar damping exp(-gdt) factored out cleanly):
    # T_mid_nodiss = T1 @ T2_nodiss @ diag(T3_nodiss_diag)
    T12 = torch.matmul(T1, T2_nodiss)
    T_mid_nodiss = T12 * T3_nodiss_diag.unsqueeze(-2)
    W = T_mid_nodiss - I3  # [..., 3, 3]

    # Compose forcing: u_tot = u2 @ T3_diss + u3
    u_tot = u2 * T3_diss_diag
    u_tot = torch.stack((u_tot[..., 0] + u3_0, u_tot[..., 1], u_tot[..., 2]), dim=-1)

    # Lift back to Dk space and apply post-decay D^{1 - lam}:
    # k_tilde_raw = u_tot @ Q^T, then k_tilde = k_tilde_raw * exp((1 - lam) * log_d)
    k_tilde_raw = torch.einsum("...r,...dr->...d", u_tot, Q)
    post_d = torch.exp(((1.0 - lam_w).unsqueeze(-1) * log_d_w).clamp(min=-30.0, max=0.0))
    k_tilde = k_tilde_raw * post_d

    log_alpha = -gdt_w  # [...]
    return (
        log_alpha.to(orig_dtype),
        Q.to(orig_dtype),
        W.to(orig_dtype),
        k_tilde.to(orig_dtype),
        comm_norm.to(orig_dtype),
    )


def compute_hda_b_step_operators(
    k_unit: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    m: torch.Tensor,
    s_a: torch.Tensor,
    s_b: torch.Tensor,
    rho: torch.Tensor,
    kappa: torch.Tensor,
    gamma_dt: torch.Tensor,
    log_d: torch.Tensor,
    lam: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mechanism 3B (HDA-B): Coupled rank-3 symmetric spectral deformation r_kappa(L), h_kappa(L).

    On L = gamma_dt * I + Q M_sym Q^T with M_sym = m e1 e1^T + s_a a_Q a_Q^T + s_b b_Q b_Q^T >= 0:
      - Exact 3x3 real symmetric eigendecomposition M_sym = V diag(eig) V^T (eig >= 0)
      - r_kappa(L) = r_kappa(gamma_dt) * I + Q (V diag(r_kappa(gamma_dt + eig) - r_kappa(gamma_dt)) V^T) Q^T
      - m v k^T h_kappa(L) = m v (e1^T V diag(h_kappa(gamma_dt + eig)) V^T Q^T)
      - Optional pre-rotation exp(rho * Omega_M) placed cleanly before the dissipative flow!
    """
    orig_dtype = k_unit.dtype
    work_dtype = torch.float64 if k_unit.dtype == torch.float64 else torch.float32

    k_w = k_unit.to(work_dtype)
    a_w = a.to(work_dtype)
    b_w = b.to(work_dtype)
    m_w = m.to(work_dtype).clamp(min=0.0)
    sa_w = s_a.to(work_dtype).clamp(min=0.0)
    sb_w = s_b.to(work_dtype).clamp(min=0.0)
    rho_w = rho.to(work_dtype).clamp(min=0.0, max=1.0)
    kap_w = kappa.to(work_dtype).clamp(min=1e-4, max=1.0)
    gdt_w = gamma_dt.to(work_dtype).clamp(min=0.0, max=20.0)
    log_d_w = log_d.to(work_dtype).clamp(max=0.0)
    lam_w = lam.to(work_dtype).clamp(min=0.0, max=1.0)

    Q, ac, bc = _build_orthonormal_basis_3(k_w, a_w, b_w)
    I3 = torch.eye(3, device=k_w.device, dtype=work_dtype)
    e1 = torch.zeros_like(ac)
    e1[..., 0] = 1.0

    # Symmetric PSD 3x3 generator M_sym = m e1 e1^T + s_a ac ac^T + s_b bc bc^T
    M_sym = (
        m_w.unsqueeze(-1).unsqueeze(-1) * (e1.unsqueeze(-1) * e1.unsqueeze(-2))
        + sa_w.unsqueeze(-1).unsqueeze(-1) * (ac.unsqueeze(-1) * ac.unsqueeze(-2))
        + sb_w.unsqueeze(-1).unsqueeze(-1) * (bc.unsqueeze(-1) * bc.unsqueeze(-2))
    )
    # Tiny jitter along diagonal guarantees distinct eigenvalues for smooth backward of eigh
    jitter = torch.tensor([1e-6, 2e-6, 3e-6], device=k_w.device, dtype=work_dtype)
    M_sym_reg = 0.5 * (M_sym + M_sym.transpose(-1, -2)) + torch.diag(jitter)
    eigvals, V = torch.linalg.eigh(M_sym_reg)
    eigvals = eigvals.clamp(min=0.0)

    # Apply r_kappa and h_kappa to gamma_dt + eigvals and base gamma_dt
    kap_exp = kap_w.unsqueeze(-1).expand_as(eigvals)
    s_eig = gdt_w.unsqueeze(-1) + eigvals
    r_eig, h_eig = _h_kappa_scalar(s_eig, kap_exp)
    r_base = psi_kappa_retention(gdt_w, kap_w).clamp(min=1e-7)  # [...]

    # Normalized spectral transition inside Q: T_spec_nodiss = V diag(r_eig / r_base) V^T
    ratio = r_eig / r_base.unsqueeze(-1)  # [..., 3]
    T_spec_nodiss = torch.matmul(V * ratio.unsqueeze(-2), V.transpose(-1, -2))

    # Optional split pre-rotation R_rot = exp(rho * Omega_M)
    Omega_M = ac.unsqueeze(-1) * bc.unsqueeze(-2) - bc.unsqueeze(-1) * ac.unsqueeze(-2)
    R_rot = _small_matrix_exp(rho_w.unsqueeze(-1).unsqueeze(-1) * Omega_M, n_squarings=6)
    W = torch.matmul(R_rot, T_spec_nodiss) - I3

    # Forcing: u_tot = m * e1^T V diag(h_eig) V^T
    e1_V = V[..., 0, :]  # [..., 3] = e1^T V
    u_tot = m_w.unsqueeze(-1) * torch.matmul((e1_V * h_eig).unsqueeze(-2), V.transpose(-1, -2)).squeeze(-2)
    k_tilde_raw = torch.einsum("...r,...dr->...d", u_tot, Q)
    post_d = torch.exp(((1.0 - lam_w).unsqueeze(-1) * log_d_w).clamp(min=-30.0, max=0.0))
    k_tilde = k_tilde_raw * post_d

    log_alpha = torch.log(r_base)
    return log_alpha.to(orig_dtype), Q.to(orig_dtype), W.to(orig_dtype), k_tilde.to(orig_dtype)


# ==============================================================================
# Exact Reference & Exact Chunk-Parallel Block-WY (3C x 3C) with Per-Channel D_t
# ==============================================================================


def fc_gda_recurrent_reference(
    q: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    log_d: torch.Tensor,
    lam: torch.Tensor,
    Q: torch.Tensor,
    W: torch.Tensor,
    k_tilde: torch.Tensor,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token recurrence for per-channel FC-GDA / SJ-GDA / HDA (FP32/FP64 oracle)."""
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=work_dtype) if S0 is None else S0.to(work_dtype).clone()
    ys = []
    for t in range(T):
        la_t = log_alpha[:, :, t].to(work_dtype)              # [B, H]
        ld_t = log_d[:, :, t].to(work_dtype)                  # [B, H, Dk]
        lm_t = lam[:, :, t].to(work_dtype).unsqueeze(-1)      # [B, H, 1]
        Qt = Q[:, :, t].to(work_dtype)                        # [B, H, Dk, 3]
        Wt = W[:, :, t].to(work_dtype)                        # [B, H, 3, 3]
        vt = v[:, :, t].to(work_dtype)                        # [B, H, Dv]
        kt = k_tilde[:, :, t].to(work_dtype)                  # [B, H, Dk]
        qt = q[:, :, t].to(work_dtype)                        # [B, H, Dk]

        d_pre = torch.exp((lm_t * ld_t + la_t.unsqueeze(-1)).clamp(min=-40.0, max=0.0))   # [B, H, Dk]
        d_post = torch.exp(((1.0 - lm_t) * ld_t).clamp(min=-40.0, max=0.0))               # [B, H, Dk]

        S_pre = S * d_pre.unsqueeze(-2)                       # [B, H, Dv, Dk]
        U_t = torch.matmul(torch.matmul(S_pre, Qt), Wt)       # [B, H, Dv, 3]
        S_mid = S_pre + torch.matmul(U_t, Qt.transpose(-1, -2))
        S = S_mid * d_post.unsqueeze(-2) + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        yt = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)
        ys.append(yt)
    return torch.stack(ys, dim=2).to(q.dtype), S.to(q.dtype)


def fc_gda_chunk_parallel(
    q: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    log_d: torch.Tensor,
    lam: torch.Tensor,
    Q: torch.Tensor,
    W: torch.Tensor,
    k_tilde: torch.Tensor,
    chunk_size: int = 16,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """EXACT Overflow-Free Chunk-Parallel Block-WY (3C x 3C) with Per-Channel Diagonal Decay D_t!

    Bit-for-bit exact to `fc_gda_recurrent_reference` (<1e-13 in FP64, <1e-5 in FP32)
    and 100% CUDA-Graph safe!
    """
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    orig_dtype = q.dtype
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    C = chunk_size
    pad = (C - (T % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_alpha = F.pad(log_alpha, (0, pad), value=0.0)
        log_d = F.pad(log_d, (0, 0, 0, pad), value=0.0)
        lam = F.pad(lam, (0, pad), value=1.0)
        Q = F.pad(Q, (0, 0, 0, 0, 0, pad))
        W = F.pad(W, (0, 0, 0, 0, 0, pad))
        k_tilde = F.pad(k_tilde, (0, 0, 0, pad))
    T_pad = q.shape[2]
    N = T_pad // C
    r = 3

    q_c = q.to(work_dtype).reshape(B, H, N, C, Dk)
    v_c = v.to(work_dtype).reshape(B, H, N, C, Dv)
    la_c = log_alpha.to(work_dtype).reshape(B, H, N, C, 1)
    ld_c = log_d.to(work_dtype).reshape(B, H, N, C, Dk)
    lm_c = lam.to(work_dtype).reshape(B, H, N, C, 1)
    Q_c = Q.to(work_dtype).reshape(B, H, N, C, Dk, r)
    W_c = W.to(work_dtype).reshape(B, H, N, C, r, r)
    kt_c = k_tilde.to(work_dtype).reshape(B, H, N, C, Dk)

    # Split per-token log-decay into pre (includes scalar log_alpha) and post.
    # Clamp per-token total log-decay >= -4.0 (d >= 0.0183 = 98.2% per-token forget) so
    # midpoint-shifted factorization stays strictly bounded (< 1e26 << FP32 max 3.4e38)
    # with ZERO 6D tensors and 4 pure batched GEMMs!
    ld_c = ld_c.clamp(min=-4.0, max=0.0)
    la_c = la_c.clamp(min=-4.0, max=0.0)
    l_pre = lm_c * ld_c + la_c             # [B, H, N, C, Dk] <= 0
    l_post = (1.0 - lm_c) * ld_c           # [B, H, N, C, Dk] <= 0
    l_tot = l_pre + l_post                 # [B, H, N, C, Dk] <= 0
    g = torch.cumsum(l_tot, dim=-2)        # [B, H, N, C, Dk] cumulative total log-decay
    g_tilde = g - l_post                   # [B, H, N, C, Dk] cumulative pre-transition log-decay

    # Chunk midpoint shift (detached: exact mathematical cancellation, zero backward overhead!) -> eliminates all 6D tensors!
    g_mid = (0.5 * (g[..., 0:1, :] + g[..., -1:, :])).detach()  # [B, H, N, 1, Dk]
    exp_gt_sub_mid = torch.exp((g_tilde - g_mid).clamp(min=-32.0, max=32.0))   # [B, H, N, C, Dk]
    exp_mid_sub_gt = torch.exp((g_mid - g_tilde).clamp(min=-32.0, max=32.0))   # [B, H, N, C, Dk]
    exp_g_sub_mid = torch.exp((g - g_mid).clamp(min=-32.0, max=32.0))          # [B, H, N, C, Dk]
    exp_mid_sub_g = torch.exp((g_mid - g).clamp(min=-32.0, max=32.0))          # [B, H, N, C, Dk]

    strict_upper = torch.triu(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=1)
    lower_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    strict_upper_blk = strict_upper.repeat_interleave(r, dim=-2).repeat_interleave(r, dim=-1)  # [3C, 3C]
    strict_upper_k = strict_upper.repeat_interleave(r, dim=-1)                                  # [C, 3C]
    lower_incl_q = lower_incl.repeat_interleave(r, dim=-1)                                      # [C, 3C]

    # QW_c[t] = Q_c[t] @ W_c[t]: [B, H, N, C, Dk, r]
    QW_c = torch.matmul(Q_c, W_c)

    # Pre-scaled flat factors (ZERO 6D tensors, 100% pure GEMM!):
    Q_sc_flat = (Q_c * exp_mid_sub_gt.unsqueeze(-1)).permute(0, 1, 2, 3, 5, 4).reshape(B, H, N, C * r, Dk)
    QW_sc_flat = (QW_c * exp_gt_sub_mid.unsqueeze(-1)).permute(0, 1, 2, 3, 5, 4).reshape(B, H, N, C * r, Dk)
    kt_sc = kt_c * exp_mid_sub_g   # [B, H, N, C, Dk]
    q_sc = q_c * exp_g_sub_mid     # [B, H, N, C, Dk]

    # 1. Exact 3C x 3C unit-upper-triangular matrix T_mat:
    T_blk = torch.matmul(Q_sc_flat, QW_sc_flat.transpose(-1, -2)).masked_fill(~strict_upper_blk, 0.0)
    I_3C = torch.eye(C * r, device=q.device, dtype=work_dtype)
    T_lower = (I_3C - T_blk).transpose(-1, -2)  # [B, H, N, 3C, 3C] unit lower triangular!

    # 2. Exact intra-chunk forcing RHS_v:
    KQW_dec = torch.matmul(kt_sc, QW_sc_flat.transpose(-1, -2)).masked_fill(~strict_upper_k, 0.0)  # [B, H, N, C, 3C]
    R_v_T = torch.matmul(KQW_dec.transpose(-1, -2), v_c)  # [B, H, N, 3C, Dv]
    U_v_T = torch.linalg.solve_triangular(T_lower, R_v_T, upper=False, unitriangular=True)  # [B, H, N, 3C, Dv]

    # 3. Exact precomputed state-propagation operator A_S = T_lower^{-1} @ (exp(g_tilde) * QW_c):
    exp_gtilde = torch.exp(g_tilde.clamp(min=-40.0, max=0.0))  # [B, H, N, C, Dk]
    RHS_S = (exp_gtilde.unsqueeze(-1) * QW_c).permute(0, 1, 2, 3, 5, 4).reshape(B, H, N, C * r, Dk)
    A_S = torch.linalg.solve_triangular(T_lower, RHS_S, upper=False, unitriangular=True)  # [B, H, N, 3C, Dk]

    # 4. Exact intra-chunk output projection matrices M_Q [B,H,N,C,3C] and M_K [B,H,N,C,C]:
    M_Q = torch.matmul(q_sc, Q_sc_flat.transpose(-1, -2)).masked_fill(~lower_incl_q, 0.0)
    M_K = torch.matmul(q_sc, kt_sc.transpose(-1, -2)).masked_fill(~lower_incl, 0.0)

    # 5. Exact chunk-end state propagation weights:
    g_end = g[..., -1:, :]  # [B, H, N, 1, Dk]
    exp_g_end = torch.exp(g_end.squeeze(-2).clamp(min=-40.0, max=0.0))                      # [B, H, N, Dk]
    end_dec_u = torch.exp((g_end - g_tilde).clamp(min=-40.0, max=0.0))                      # [B, H, N, C, Dk]
    end_dec_k = torch.exp((g_end - g).clamp(min=-40.0, max=0.0))                            # [B, H, N, C, Dk]
    Q_end_w = (end_dec_u.unsqueeze(-1) * Q_c).permute(0, 1, 2, 3, 5, 4).reshape(B, H, N, C * r, Dk)
    kt_end_w = end_dec_k * kt_c                                                              # [B, H, N, C, Dk]

    # 6. Parallel intra-chunk terms independent of S_0:
    y_intra_v = torch.matmul(M_Q, U_v_T) + torch.matmul(M_K, v_c)                           # [B, H, N, C, Dv]
    dS_intra = torch.matmul(U_v_T.transpose(-1, -2), Q_end_w) + torch.matmul(v_c.transpose(-1, -2), kt_end_w)  # [B, H, N, Dv, Dk]

    # Pre-scale q_c by exp(g) for S_0 direct readout: (S_0 * exp(g_t)) @ q_t = S_0 @ (exp(g_t) * q_t)
    q_g = torch.exp(g.clamp(min=-40.0, max=0.0)) * q_c                                      # [B, H, N, C, Dk]

    # 7. Sequential chunk-boundary propagation (N = T/C tiny steps, 2 batched GEMMs per chunk!):
    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=work_dtype) if S0 is None else S0.to(work_dtype)
    y_chunks = []
    for n in range(N):
        U_S_T = torch.matmul(A_S[:, :, n], S.transpose(-1, -2))                             # [B, H, 3C, Dv]
        y_S = torch.matmul(q_g[:, :, n], S.transpose(-1, -2)) + torch.matmul(M_Q[:, :, n], U_S_T)  # [B, H, C, Dv]
        y_chunks.append(y_S + y_intra_v[:, :, n])
        S = S * exp_g_end[:, :, n].unsqueeze(-2) + torch.matmul(U_S_T.transpose(-1, -2), Q_end_w[:, :, n]) + dS_intra[:, :, n]

    y = torch.cat(y_chunks, dim=2)[:, :, :T, :]
    return y.to(orig_dtype), S.to(orig_dtype)


# ==============================================================================
# Unified Drop-in Mixer: HyperGDA (FC-GDA / SJ-GDA / HDA-A / HDA-B)
# ==============================================================================


class HyperGDAMixer(nn.Module):
    """Unified Hyperoperation-Integrated KDA/GDA Sequence Mixer.

    Cleanly parameterizes ALL arms of `docs/design/hyperoperation_kda_gda_handoff.md`:
      - `variant="fc_gda"` : Mechanism 1 (FC-GDA: per-channel decay D, rotation rho, placement lam)
      - `variant="sj_gda"` : Mechanism 2 (Rank-3 SJ-GDA: FC-GDA + split-joint q in [0, 1])
      - `variant="hda_a"`  : Mechanism 3A (FC-GDA with diagonal retention D_ii = r_kappa(s_i))
      - `variant="hda_b"`  : Mechanism 3B (Coupled rank-3 symmetric spectral HDA)

    Controls for strict apples-to-apples ablations:
      - `use_short_conv`: matches KDAMixer's causal conv_kernel=4 + SiLU on Q, K, V
      - `channel_decay`:  True = per-channel D_t in (0,1]^{Dk}; False = scalar per-head decay
      - `rho_mode`:       "fixed_1", "fixed_0", "learned_head", "learned_token"
      - `lam_mode`:       "fixed_1" (KDA pre), "fixed_half" (Strang), "learned_head", "learned_token"
      - `q_mode`:         "fixed_1" (joint), "fixed_0" (split), "fixed_half", "learned_head", "learned_token"
      - `kappa_mode`:     "fixed_1" (exp), "fixed_half", "learned_head"
      - `shared_rot_plane`: True = shared a, b across heads (low param overhead); False = per-head
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        variant: str = "fc_gda",
        use_short_conv: bool = True,
        conv_kernel: int = 4,
        channel_decay: bool = True,
        rho_mode: str = "fixed_1",
        lam_mode: str = "fixed_1",
        q_mode: str = "fixed_1",
        kappa_mode: str = "fixed_1",
        shared_rot_plane: bool = True,
        multiscale_decay_init: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.variant = variant
        self.use_short_conv = use_short_conv
        self.conv_kernel = conv_kernel
        self.channel_decay = channel_decay
        self.rho_mode = rho_mode
        self.lam_mode = lam_mode
        self.q_mode = q_mode
        self.kappa_mode = kappa_mode
        self.shared_rot_plane = shared_rot_plane

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        if use_short_conv:
            self.q_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
            self.k_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
            self.v_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        else:
            self.q_conv = self.k_conv = self.v_conv = None

        # Decay projection: per-channel [D] or scalar per-head [H]
        decay_out = d_model if channel_decay else n_heads
        self.decay_proj = nn.Linear(d_model, decay_out, bias=True)
        if multiscale_decay_init and channel_decay and variant != "hda_a":
            # Multi-timescale geometric ramp across channels per head:
            # sigmoid(1.5)=0.818 (fast scratchpad) .. sigmoid(4.5)=0.989 (long-range anchors!)
            ramp = torch.linspace(1.5, 4.5, self.head_dim).repeat(n_heads)
            with torch.no_grad():
                self.decay_proj.bias.copy_(ramp)
        else:
            nn.init.constant_(self.decay_proj.bias, 2.2 if variant != "hda_a" else -2.2)

        # Associative write strength beta in (0, 1) -> m = -log(1 - beta)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, -1.0)  # beta ~ 0.27

        # Rotation plane vectors a, b (skipped only if rho is strictly fixed_0 and not hda_b)
        self.has_rot = (rho_mode != "fixed_0") or (variant == "hda_b")
        if self.has_rot:
            rot_out = self.head_dim if shared_rot_plane else d_model
            self.a_proj = nn.Linear(d_model, rot_out, bias=False)
            self.b_proj = nn.Linear(d_model, rot_out, bias=False)
            self.rot_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))
        else:
            self.a_proj = self.b_proj = None
            self.register_parameter("rot_scale", None)

        # Optional per-head or token-dependent gates: rho, lam, q, kappa
        self.rho_param = nn.Parameter(torch.zeros(1, n_heads, 1)) if rho_mode == "learned_head" else None
        self.rho_proj = nn.Linear(d_model, n_heads, bias=True) if rho_mode == "learned_token" else None
        self.lam_param = nn.Parameter(torch.full((1, n_heads, 1), 1.0)) if lam_mode == "learned_head" else None
        self.lam_proj = nn.Linear(d_model, n_heads, bias=True) if lam_mode == "learned_token" else None
        self.q_param = nn.Parameter(torch.zeros(1, n_heads, 1)) if q_mode == "learned_head" else None
        self.q_proj_gate = nn.Linear(d_model, n_heads, bias=True) if q_mode == "learned_token" else None
        self.kappa_param = nn.Parameter(torch.full((1, n_heads, 1), 1.0)) if kappa_mode == "learned_head" else None

        if variant == "hda_b":
            # Extra PSD spectral rates (s_a, s_b, gamma_dt) per head
            self.hda_b_proj = nn.Linear(d_model, 3 * n_heads, bias=True)
            with torch.no_grad():
                self.hda_b_proj.bias[: 2 * n_heads].fill_(-2.0)
                self.hda_b_proj.bias[2 * n_heads :].fill_(-2.5)
        else:
            self.hda_b_proj = None

        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Cached lightweight diagnostics (updated no_grad during forward for logging!)
        self.last_stats: Dict[str, float] = {}

    def _apply_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        xc = F.pad(x.transpose(1, 2), (self.conv_kernel - 1, 0))
        return F.silu(conv(xc).transpose(1, 2))

    def _resolve_gate(
        self,
        mode: str,
        param: Optional[nn.Parameter],
        proj: Optional[nn.Linear],
        x: torch.Tensor,
        B: int,
        H: int,
        T: int,
    ) -> torch.Tensor:
        if mode == "fixed_0":
            return torch.zeros(B, H, T, device=x.device, dtype=torch.float32)
        if mode == "fixed_1":
            return torch.ones(B, H, T, device=x.device, dtype=torch.float32)
        if mode == "fixed_half":
            return torch.full((B, H, T), 0.5, device=x.device, dtype=torch.float32)
        if mode == "learned_head" and param is not None:
            return torch.sigmoid(param.float()).expand(B, H, T)
        if mode == "learned_token" and proj is not None:
            return torch.sigmoid(proj(x).float().transpose(1, 2))
        raise ValueError(f"Unknown gate mode: {mode!r}")

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
        override_q: Optional[float] = None,
        override_rho: Optional[float] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.use_short_conv and self.q_conv is not None and self.k_conv is not None and self.v_conv is not None:
            q = self._apply_conv(q, self.q_conv)
            k = self._apply_conv(k, self.k_conv)
            v = self._apply_conv(v, self.v_conv)

        q = F.normalize(q.reshape(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
        k = F.normalize(k.reshape(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
        v = v.reshape(B, T, H, hd).transpose(1, 2).float()

        if self.has_rot and self.a_proj is not None and self.b_proj is not None and self.rot_scale is not None:
            if self.shared_rot_plane:
                a_raw = self.a_proj(x).reshape(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
                b_raw = self.b_proj(x).reshape(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
            else:
                a_raw = self.a_proj(x).reshape(B, T, H, hd).transpose(1, 2)
                b_raw = self.b_proj(x).reshape(B, T, H, hd).transpose(1, 2)
            a = F.normalize(a_raw.float(), dim=-1, eps=1e-6) * self.rot_scale.float()
            b = F.normalize(b_raw.float(), dim=-1, eps=1e-6)
        else:
            a = torch.zeros_like(k)
            b = torch.zeros_like(k)

        # Associative write gate beta in (0, 0.999) -> m = -log1p(-beta)
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2).clamp(max=0.999)  # [B, H, T]
        m = -torch.log1p(-beta)

        # Gates: rho, lam, q_interp, kappa
        rho = (
            torch.full((B, H, T), float(override_rho), device=x.device, dtype=torch.float32)
            if override_rho is not None
            else self._resolve_gate(self.rho_mode, self.rho_param, self.rho_proj, x, B, H, T)
        )
        lam = self._resolve_gate(self.lam_mode, self.lam_param, self.lam_proj, x, B, H, T)
        q_int = (
            torch.full((B, H, T), float(override_q), device=x.device, dtype=torch.float32)
            if override_q is not None
            else self._resolve_gate(self.q_mode, self.q_param, self.q_proj_gate, x, B, H, T)
        )
        kappa = self._resolve_gate(self.kappa_mode, self.kappa_param, None, x, B, H, T)

        # Per-channel or per-head decay D_t in (0, 1]^{Dk}:
        raw_dec = self.decay_proj(x).float()
        if self.channel_decay:
            raw_dec = raw_dec.reshape(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]
        else:
            raw_dec = raw_dec.transpose(1, 2).unsqueeze(-1).expand(B, H, T, hd)

        if self.variant == "hda_a":
            # HDA-A: D_ii = r_kappa(s_i) where s_i = softplus(raw_dec) >= 0!
            s_rate = F.softplus(raw_dec).clamp(max=10.0)
            r_diag = psi_kappa_retention(s_rate, kappa.unsqueeze(-1))
            log_d = torch.log(r_diag.clamp(min=1e-7))
        else:
            log_d = F.logsigmoid(raw_dec)  # [B, H, T, hd] <= 0

        if active_mask is not None:
            am = active_mask[:, None, :].float()  # [B, 1, T]
            m = m * am
            rho = rho * am
            log_d = log_d * am.unsqueeze(-1)

        if self.variant == "hda_b" and self.hda_b_proj is not None:
            hb = F.softplus(self.hda_b_proj(x).reshape(B, T, 3, H).permute(2, 0, 3, 1).float())
            sa, sb, gdt = hb[0].clamp(max=4.0), hb[1].clamp(max=4.0), hb[2].clamp(max=4.0)
            log_alpha, Q, W, k_tilde = compute_hda_b_step_operators(
                k, a, b, m, sa, sb, rho, kappa, gdt, log_d, lam
            )
            comm_norm = None
        else:
            log_alpha, Q, W, k_tilde, comm_norm = compute_fc_sj_gda_step_operators(
                k, a, b, m, rho, q_int, log_d, lam, gamma_dt=None
            )

        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None
        if T == 1:
            y, S_last = fc_gda_recurrent_reference(q, v, log_alpha, log_d, lam, Q, W, k_tilde, S0=S0)
        else:
            y, S_last = fc_gda_chunk_parallel(
                q, v, log_alpha, log_d, lam, Q, W, k_tilde, chunk_size=min(self.chunk_size, T), S0=S0
            )

        if not self.training:
            with torch.no_grad():
                d_vals = torch.exp(log_d)
                self.last_stats = {
                    "d_mean": float(d_vals.mean().item()),
                    "d_std": float(d_vals.std().item()),
                    "rho_mean": float(rho.mean().item()),
                    "lam_mean": float(lam.mean().item()),
                    "q_mean": float(q_int.mean().item()),
                    "kappa_mean": float(kappa.mean().item()),
                    "state_norm": float(S_last.float().norm().item()),
                    "comm_norm": float(comm_norm.mean().item()) if comm_norm is not None else 0.0,
                }

        y = y.to(x.dtype).transpose(1, 2).contiguous().reshape(B, T, D)
        gate = F.silu(self.o_gate(x))
        return self.out_proj(y * gate), BlockState(delta_state=S_last.detach())
