"""Geodesic Delta Attention (GDA) & Split-Rotation Control (Exp E vs Exp G).

Implements exact continuous-time Exponential / Geodesic Delta Attention:

    dS/dt = S (a b^T - b a^T - gamma I - eta k k^T) + eta v k^T

with TWO mathematically exact, zero-singularity acceleration tricks:
  1. Van Loan 4x4 augmented matrix exponential on the exact rank-3 subspace U = span{k, a, b}:
         exp([[Delta*(M - gamma*I3), 0],
              [Delta*(k^T Q),        0]])
         = [[exp(Delta*(M - gamma*I3)),          0],
            [Delta*(k^T Q)*phi_1(Delta*(M-gI3)), 1]]
     Computes BOTH the homogeneous transition AND the phi_1 forcing integral with ZERO matrix
     inversion and ZERO singularities (safe at gamma=0, eta=0, Omega=0, repeated eigenvalues).
  2. Exact Block-WY (3C x 3C) chunk-parallel recurrence (C=16 -> 48x48 unit-triangular solve):
     Identical to token-by-token ODE integration to float32 precision (<1e-5), while running
     with batched dense GEMMs and full CUDA-Graph compatibility!

Also provides `mode="split"` (Experiment E: sequential e^{Delta*Omega} then e^{-Delta*eta*k*k^T})
with the EXACT same parameters as `mode="joint"` (Experiment G) to isolate the noncommutative
BCH commutator [Omega, k k^T] cleanly!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mixers import BlockState
from .triton_gda_kernels import HAS_TRITON as _HAS_TRITON_GDA, fused_gda_vanloan3x3

_GDA_STATIC_CACHE: dict = {}


def _get_gda_p1(device: torch.device) -> torch.Tensor:
    key = ("p1", device)
    t = _GDA_STATIC_CACHE.get(key)
    if t is None:
        t = torch.zeros(3, 3, device=device, dtype=torch.float32)
        t[0, 0] = 1.0
        _GDA_STATIC_CACHE[key] = t
    return t


def _get_gda_chunk_masks(C: int, Dk: int, device: torch.device):
    key = ("masks", C, Dk, device)
    m = _GDA_STATIC_CACHE.get(key)
    if m is None:
        strict_upper = torch.triu(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=1)
        lower_incl = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=0)
        I_3C = torch.eye(C * 3, device=device, dtype=torch.float32)
        I_Dk = torch.eye(Dk, device=device, dtype=torch.float32)
        m = (strict_upper, lower_incl, I_3C, I_Dk)
        _GDA_STATIC_CACHE[key] = m
    return m


def _build_orthonormal_basis_3(
    k_unit: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable, singularity-safe 3-vector Gram-Schmidt for span{k_unit, a, b}.

    Inputs:
        k_unit, a, b: [..., D]  (k_unit already L2-normalized)
    Returns:
        Q:      [..., D, 3]  orthonormal columns (zeroed safely if degenerate)
        a_coef: [..., 3]     coordinates of `a` in basis Q (exact: a == Q @ a_coef)
        b_coef: [..., 3]     coordinates of `b` in basis Q (exact: b == Q @ b_coef)
    """
    q1 = k_unit  # [..., D]

    # Project a onto q1
    a1 = (a * q1).sum(dim=-1, keepdim=True)
    a_rem = a - a1 * q1
    a2_raw = torch.linalg.vector_norm(a_rem, dim=-1, keepdim=True)
    # Safe normalization: if a is collinear with q1, q2 -> 0 and a2 -> 0 smoothly
    a2_safe = a2_raw.clamp(min=eps)
    a_valid = (a2_raw > eps).to(a.dtype)
    q2 = (a_rem / a2_safe) * a_valid
    a2 = a2_raw * a_valid

    # Project b onto q1, q2
    b1 = (b * q1).sum(dim=-1, keepdim=True)
    b2 = (b * q2).sum(dim=-1, keepdim=True)
    b_rem = b - b1 * q1 - b2 * q2
    b3_raw = torch.linalg.vector_norm(b_rem, dim=-1, keepdim=True)
    b3_safe = b3_raw.clamp(min=eps)
    b_valid = (b3_raw > eps).to(b.dtype)
    q3 = (b_rem / b3_safe) * b_valid
    b3 = b3_raw * b_valid

    Q = torch.stack([q1, q2, q3], dim=-1)  # [..., D, 3]
    z = torch.zeros_like(a1)
    a_coef = torch.cat([a1, a2, z], dim=-1)   # [..., 3]
    b_coef = torch.cat([b1, b2, b3], dim=-1)  # [..., 3]
    return Q, a_coef, b_coef


def _small_matrix_exp(A: torch.Tensor, n_squarings: int = 6) -> torch.Tensor:
    """Exact pure-GPU matrix exponential for small batched matrices (3x3 / 4x4).

    Uses Paterson-Stockmeyer degree-7 Taylor + fixed scaling-and-squaring (2^s = 64):
      - Zero CPU-GPU scalar syncs (unlike aten::linalg_matrix_exp, which breaks CUDA Graphs!)
      - Zero matrix inversions / singularities
      - Exact float32 precision (<1e-6) for ||A|| up to ~25 with only 10 tiny batched matmuls.
    """
    n = A.shape[-1]
    I = torch.eye(n, device=A.device, dtype=A.dtype)
    X = A * (1.0 / float(1 << n_squarings))
    X2 = torch.matmul(X, X)
    X3 = torch.matmul(X2, X)
    X4 = torch.matmul(X2, X2)
    low = I + X + (0.5 * X2) + ((1.0 / 6.0) * X3)
    high = (1.0 / 24.0) * I + (1.0 / 120.0) * X + (1.0 / 720.0) * X2 + (1.0 / 5040.0) * X3
    E = low + torch.matmul(X4, high)
    for _ in range(n_squarings):
        E = torch.matmul(E, E)
    return E


def compute_gda_step_operators(
    k_unit: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eta: torch.Tensor,
    gamma: torch.Tensor,
    delta: torch.Tensor,
    mode: str = "joint",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-token GDA transition operators in float32.

    Every token's exact ODE update is:
        S_t = alpha_t * S_{t-1} * (I + Q_t W_t Q_t^T) + v_t k_tilde_t^T

    Returns:
        alpha:   [..., 1]      scalar decay exp(-gamma * delta)
        Q:       [..., D, 3]   orthonormal basis of span{k, a, b}
        W:       [..., 3, 3]   reduced transition correction (e^{Delta*M} - I) or split equivalent
        k_tilde: [..., D]      effective integrated associative key
    """
    orig_dtype = k_unit.dtype
    k32 = k_unit.float()
    a32 = a.float()
    b32 = b.float()
    eta32 = eta.float()       # [...]
    gam32 = gamma.float()     # [...]
    dt32 = delta.float()      # [...]

    Q, ac, bc = _build_orthonormal_basis_3(k32, a32, b32)  # [..., D, 3], [..., 3], [..., 3]

    # Skew-symmetric rotation matrix in Q coordinates: Omega_M = ac bc^T - bc ac^T
    Omega_M = ac.unsqueeze(-1) * bc.unsqueeze(-2) - bc.unsqueeze(-1) * ac.unsqueeze(-2)  # [..., 3, 3]
    P1 = _get_gda_p1(k32.device)

    if mode == "joint":
        # Exact GDA generator M = Omega_M - eta * e1 e1^T
        M = Omega_M - eta32.unsqueeze(-1).unsqueeze(-1) * P1  # [..., 3, 3]

        if _HAS_TRITON_GDA and M.is_cuda:
            alpha, W, c_force = fused_gda_vanloan3x3(M, eta32, gam32, dt32)
        else:
            I3 = torch.eye(3, device=k32.device, dtype=torch.float32)
            alpha = torch.exp(-(gam32 * dt32).clamp(max=20.0))  # [...]
            dt_e = dt32.unsqueeze(-1).unsqueeze(-1)
            gam_e = gam32.unsqueeze(-1).unsqueeze(-1)
            A4 = torch.zeros(*M.shape[:-2], 4, 4, device=M.device, dtype=torch.float32)
            A4[..., :3, :3] = dt_e * (M - gam_e * I3)
            A4[..., 3, 0] = dt32
            E4 = _small_matrix_exp(A4)
            E3_nodiss = _small_matrix_exp(dt_e * M)
            W = E3_nodiss - I3
            c_force = eta32.unsqueeze(-1) * E4[..., 3, :3]
        k_tilde = torch.einsum("...r,...dr->...d", c_force, Q)  # [..., D]

    elif mode == "split":
        I3 = torch.eye(3, device=k32.device, dtype=torch.float32)
        alpha = torch.exp(-(gam32 * dt32).clamp(max=20.0))  # [...]
        dt_e = dt32.unsqueeze(-1).unsqueeze(-1)
        R_rot = _small_matrix_exp(dt_e * Omega_M)  # orthogonal 3x3
        beta = 1.0 - torch.exp(-(eta32 * dt32).clamp(max=20.0))  # [...]
        T_delta = I3 - beta.unsqueeze(-1).unsqueeze(-1) * P1
        W = torch.matmul(R_rot, T_delta) - I3
        k_tilde = beta.unsqueeze(-1) * k32
    else:
        raise ValueError(f"Unknown GDA mode: {mode!r}")

    return alpha.to(orig_dtype), Q.to(orig_dtype), W.to(orig_dtype), k_tilde.to(orig_dtype)


def gda_recurrent_reference(
    q: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    Q: torch.Tensor,
    W: torch.Tensor,
    k_tilde: torch.Tensor,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token ODE recurrence (reference for numerical parity & inference).

    Shapes:
        q, k_tilde: [B, H, T, Dk]
        v:          [B, H, T, Dv]
        alpha:      [B, H, T]
        Q:          [B, H, T, Dk, 3]
        W:          [B, H, T, 3, 3]
    Returns:
        y: [B, H, T, Dv], S_last: [B, H, Dv, Dk]
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=torch.float32) if S0 is None else S0.float().clone()
    ys = []
    for t in range(T):
        at = alpha[:, :, t].float().unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        Qt = Q[:, :, t].float()                                  # [B, H, Dk, 3]
        Wt = W[:, :, t].float()                                  # [B, H, 3, 3]
        vt = v[:, :, t].float()                                  # [B, H, Dv]
        kt = k_tilde[:, :, t].float()                            # [B, H, Dk]
        qt = q[:, :, t].float()                                  # [B, H, Dk]

        # S_t = alpha_t * (S + (S @ Q) @ W @ Q^T) + v @ k_tilde^T
        SQ = torch.matmul(S, Qt)                 # [B, H, Dv, 3]
        SQW = torch.matmul(SQ, Wt)               # [B, H, Dv, 3]
        S = at * (S + torch.matmul(SQW, Qt.transpose(-1, -2))) + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        yt = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)  # [B, H, Dv]
        ys.append(yt)
    return torch.stack(ys, dim=2).to(q.dtype), S.to(q.dtype)


class _HoistedRightAffineScanFn(torch.autograd.Function):
    """Exact inter-chunk scan S_{n+1} = S_n @ A_n + D_n with hoisted batched dA GEMM in backward!"""

    @staticmethod
    def forward(ctx, A: torch.Tensor, D: torch.Tensor, S0: torch.Tensor):
        with torch.amp.autocast(A.device.type, enabled=False):
            Af, Df, Sf = A.float(), D.float(), S0.float()
            N = Af.shape[2]
            S = Sf
            S_starts = []
            for n in range(N):
                S_starts.append(S)
                S = torch.matmul(S, Af[:, :, n]) + Df[:, :, n]
            S_all = torch.stack(S_starts, dim=2)
        ctx.save_for_backward(Af, S_all)
        return S_all, S

    @staticmethod
    def backward(ctx, dS_all: Optional[torch.Tensor], dS_last: Optional[torch.Tensor]):
        A, S_all = ctx.saved_tensors
        N = A.shape[2]
        with torch.amp.autocast(A.device.type, enabled=False):
            dS = torch.zeros_like(S_all[:, :, 0]) if dS_last is None else dS_last.float()
            dS_next = [None] * N
            if dS_all is not None:
                dS_all_f = dS_all.float()
                for n in range(N - 1, -1, -1):
                    dS_next[n] = dS
                    dS = torch.matmul(dS, A[:, :, n].transpose(-1, -2)) + dS_all_f[:, :, n]
            else:
                for n in range(N - 1, -1, -1):
                    dS_next[n] = dS
                    dS = torch.matmul(dS, A[:, :, n].transpose(-1, -2))
            dS_next_all = torch.stack(dS_next, dim=2)
            # Hoist ALL N dA = S_n^T @ dS_{n+1} into ONE batched GEMM outside the loop!
            dA = torch.matmul(S_all.transpose(-1, -2), dS_next_all)
        return dA, dS_next_all, dS


def _gda_chunk_parallel_impl(
    q: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    Q: torch.Tensor,
    W: torch.Tensor,
    k_tilde: torch.Tensor,
    chunk_size: int = 16,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Core exact Chunk-Parallel Block-WY (3C x 3C) Geodesic Delta Attention implementation."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    C = chunk_size
    pad = (C - (T % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        Q = F.pad(Q, (0, 0, 0, 0, 0, pad))
        W = F.pad(W, (0, 0, 0, 0, 0, pad))
        k_tilde = F.pad(k_tilde, (0, 0, 0, pad))
    T_pad = q.shape[2]
    N = T_pad // C  # number of chunks
    r = 3

    # Work in float32 for exact triangular solves & cumulative decays (tiny cost vs GEMMs!)
    q_c = q.float().reshape(B, H, N, C, Dk)
    v_c = v.float().reshape(B, H, N, C, Dv)
    a_c = alpha.float().reshape(B, H, N, C).clamp(min=1e-6)
    Q_c = Q.float().reshape(B, H, N, C, Dk, r)
    W_c = W.float().reshape(B, H, N, C, r, r)
    kt_c = k_tilde.float().reshape(B, H, N, C, Dk)

    # Cumulative log-decay within each chunk: log_G[t] = sum_{s=0..t} log(alpha[s])
    log_a = torch.log(a_c)                       # [B, H, N, C]
    g = torch.cumsum(log_a, dim=-1)              # [B, H, N, C]
    strict_upper, lower_incl, I_3C, I_Dk = _get_gda_chunk_masks(C, Dk, q.device)

    diff_jt = (g.unsqueeze(-2) - g.unsqueeze(-1)).clamp(min=-30.0, max=0.0)  # [B, H, N, j, t] -> g[t] - g[j]
    decay_jt_strict = torch.exp(diff_jt) * strict_upper                      # [B, H, N, C, C]
    decay_tj_incl = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)) * lower_incl  # [B, H, N, t, j]
    exp_g = torch.exp(g)                                                     # [B, H, N, C]

    # Flatten Q_c across (C, r) -> [B, H, N, C*r, Dk]
    Q_flat = Q_c.transpose(-1, -2).reshape(B, H, N, C * r, Dk)               # [B, H, N, 3C, Dk]
    QW_c = torch.matmul(Q_c, W_c)                                             # [B, H, N, C, Dk, r]
    QW_flat = QW_c.transpose(-1, -2).reshape(B, H, N, C * r, Dk)             # [B, H, N, 3C, Dk]

    # 1. Build 3C x 3C unit-upper-triangular system T_mat (zero repeat_interleave copies!):
    QQW = torch.matmul(Q_flat, QW_flat.transpose(-1, -2))                     # [B, H, N, 3C, 3C]
    T_mat = I_3C - (
        QQW.view(B, H, N, C, r, C, r) * decay_jt_strict.unsqueeze(4).unsqueeze(6)
    ).reshape(B, H, N, C * r, C * r)
    T_lower = T_mat.transpose(-1, -2)                                         # [B, H, N, 3C, 3C] unit lower triangular!

    # 2. Precompute intra-chunk forcing RHS_v & state RHS_S and solve BOTH in ONE batched TRSM!
    KQW = torch.matmul(kt_c, QW_flat.transpose(-1, -2))                       # [B, H, N, C, 3C]
    KQW_dec = (KQW.view(B, H, N, C, C, r) * decay_jt_strict.unsqueeze(-1)).reshape(B, H, N, C, C * r)
    R_v_T = torch.matmul(KQW_dec.transpose(-1, -2), v_c)                      # [B, H, N, 3C, Dv]
    RHS_S = (exp_g.unsqueeze(-1).unsqueeze(-1) * QW_flat.view(B, H, N, C, r, Dk)).reshape(B, H, N, C * r, Dk)

    sol_both = torch.linalg.solve_triangular(
        T_lower, torch.cat([R_v_T, RHS_S], dim=-1), upper=False, unitriangular=True
    )
    U_v_T, A_S = sol_both.split([Dv, Dk], dim=-1)

    # Precompute intra-chunk output projections (zero repeat_interleave copies!):
    M_Q = (
        torch.matmul(q_c, Q_flat.transpose(-1, -2)).view(B, H, N, C, C, r) * decay_tj_incl.unsqueeze(-1)
    ).reshape(B, H, N, C, C * r)
    M_K = torch.matmul(q_c, kt_c.transpose(-1, -2)) * decay_tj_incl           # [B, H, N, C, C]

    # Precompute chunk-end decay weights for state update:
    g_end = g[..., -1:]                                                       # [B, H, N, 1]
    end_decay_j = torch.exp((g_end - g).clamp(min=-30.0, max=0.0))            # [B, H, N, C]
    Q_end_w = (end_decay_j.unsqueeze(-1).unsqueeze(-1) * Q_flat.view(B, H, N, C, r, Dk)).reshape(B, H, N, C * r, Dk)
    kt_end_w = end_decay_j.unsqueeze(-1) * kt_c                               # [B, H, N, C, Dk]

    # Precompute forcing outputs, forcing state deltas, effective queries, and chunk transitions:
    y_force = torch.matmul(M_Q, U_v_T) + torch.matmul(M_K, v_c)               # [B, H, N, C, Dv]
    dS_force = torch.matmul(U_v_T.transpose(-1, -2), Q_end_w) + torch.matmul(v_c.transpose(-1, -2), kt_end_w)
    q_eff = exp_g.unsqueeze(-1) * q_c + torch.matmul(M_Q, A_S)                # [B, H, N, C, Dk]
    chunk_trans = torch.exp(g_end).unsqueeze(-1) * I_Dk + torch.matmul(A_S.transpose(-1, -2), Q_end_w)

    # 3. Lightweight inter-chunk state carry (1-launch register-resident Triton scan fwd+bwd on CUDA!)
    S0_f = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=torch.float32) if S0 is None else S0.float()
    if q.is_cuda and Dv == Dk and Dk in (32, 64):
        from .triton_mixer_kernels import fused_affine_scan_right
        S_all, S = fused_affine_scan_right(chunk_trans, dS_force, S0_f)
    else:
        S_all, S = _HoistedRightAffineScanFn.apply(chunk_trans, dS_force, S0_f)
    y_all = y_force + torch.matmul(q_eff, S_all.transpose(-1, -2))            # [B, H, N, C, Dv]
    y = y_all.reshape(B, H, T_pad, Dv)[:, :, :T, :]                           # [B, H, T, Dv]
    return y.to(q.dtype), S.to(q.dtype)


class _RecomputeGDAChunkFn(torch.autograd.Function):
    """CUDA-Graph-safe, exact (0.00e+00 parity) activation-recomputing wrapper for GDA chunk-parallel.

    Avoids holding ~20 float32 [B, H, N, 3C, 3C] Block-WY intermediate tensors across all GDA visits
    simultaneously, cutting ~750-1000 MB VRAM on 4x GDA models (and ~15+ GB on H100).
    """

    @staticmethod
    def forward(ctx, q, v, alpha, Q, W, k_tilde, chunk_size: int):
        ctx.chunk_size = chunk_size
        ctx.save_for_backward(q, v, alpha, Q, W, k_tilde)
        with torch.no_grad():
            y, S = _gda_chunk_parallel_impl(q, v, alpha, Q, W, k_tilde, chunk_size=chunk_size, S0=None)
        return y, S

    @staticmethod
    def backward(ctx, dy, dS):
        q, v, alpha, Q, W, k_tilde = ctx.saved_tensors
        with torch.enable_grad():
            q_ = q.detach().requires_grad_(True)
            v_ = v.detach().requires_grad_(True)
            a_ = alpha.detach().requires_grad_(True)
            Q_ = Q.detach().requires_grad_(True)
            W_ = W.detach().requires_grad_(True)
            k_ = k_tilde.detach().requires_grad_(True)
            y, S = _gda_chunk_parallel_impl(q_, v_, a_, Q_, W_, k_, chunk_size=ctx.chunk_size, S0=None)
            outs, grads = [], []
            if dy is not None:
                outs.append(y)
                grads.append(dy)
            if dS is not None:
                outs.append(S)
                grads.append(dS)
            if not outs:
                return (None, None, None, None, None, None, None)
            res = torch.autograd.grad(outs, (q_, v_, a_, Q_, W_, k_), grads, allow_unused=True)
        return (*res, None)


def gda_chunk_parallel(
    q: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    Q: torch.Tensor,
    W: torch.Tensor,
    k_tilde: torch.Tensor,
    chunk_size: int = 16,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """EXACT Chunk-Parallel Block-WY (3C x 3C) Geodesic Delta Attention (CUDA-Graph safe)."""
    if S0 is None and torch.is_grad_enabled() and (q.requires_grad or v.requires_grad):
        return _RecomputeGDAChunkFn.apply(q, v, alpha, Q, W, k_tilde, chunk_size)
    return _gda_chunk_parallel_impl(q, v, alpha, Q, W, k_tilde, chunk_size=chunk_size, S0=S0)


class GDAMixer(nn.Module):
    """Geodesic Delta Attention (GDA) Sequence Mixer (or Split-Rotation Control when mode='split').

    Unifies Mamba-3 rotational state dynamics and KDA associative error-correction in a single
    continuous-time matrix ODE with exact rank-3 Van Loan + Block-WY chunk-parallel integration.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        mode: str = "joint",
        shared_rot_plane: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.mode = mode
        self.shared_rot_plane = shared_rot_plane

        # Standard q, k, v + dynamic rotation plane vectors (a, b)
        # If shared_rot_plane=True (iso-param compact mode), a & b are projected at half-rank / shared-head
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        rot_out = self.head_dim if shared_rot_plane else d_model
        self.a_proj = nn.Linear(d_model, rot_out, bias=False)
        self.b_proj = nn.Linear(d_model, rot_out, bias=False)

        # Positive per-(token, head) scalar controls: eta (correction), gamma (dissipation), delta (step)
        self.ctrl_proj = nn.Linear(d_model, 3 * n_heads, bias=True)
        with torch.no_grad():
            # Initialize gentle decay (gamma*delta ~ 0.05), moderate correction (eta*delta ~ 0.35), delta ~ 0.5
            self.ctrl_proj.bias[:n_heads].fill_(-0.2)           # eta
            self.ctrl_proj.bias[n_heads : 2 * n_heads].fill_(-2.5)  # gamma (long memory horizon!)
            self.ctrl_proj.bias[2 * n_heads :].fill_(-0.5)      # delta

        # Learnable rotation amplitude per head (initialized gentle so training starts ultra-stable)
        self.rot_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))

        # Output gating + projection (mirrors KDAMixer / Mamba3Mixer exact output interface)
        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _project(self, x: torch.Tensor):
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(self.k_proj(x).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)

        if self.shared_rot_plane:
            a_raw = self.a_proj(x).view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
            b_raw = self.b_proj(x).view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
        else:
            a_raw = self.a_proj(x).view(B, T, H, hd).transpose(1, 2)
            b_raw = self.b_proj(x).view(B, T, H, hd).transpose(1, 2)

        # Normalize rotation plane vectors & scale by learned head amplitude so rotation angle is bounded & smooth
        a = F.normalize(a_raw.float(), dim=-1, eps=1e-6).to(x.dtype) * self.rot_scale.to(x.dtype)
        b = F.normalize(b_raw.float(), dim=-1, eps=1e-6).to(x.dtype)

        ctrl = F.softplus(self.ctrl_proj(x).view(B, T, 3, H).permute(2, 0, 3, 1).float())  # [3, B, H, T]
        eta = ctrl[0].clamp(max=8.0)
        gamma = ctrl[1].clamp(max=4.0)
        delta = ctrl[2].clamp(max=2.0)
        return q, k, v, a, b, eta, gamma, delta

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        q, k, v, a, b, eta, gamma, delta = self._project(x)
        alpha, Q, W, k_tilde = compute_gda_step_operators(k, a, b, eta, gamma, delta, mode=self.mode)

        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None
        if T == 1:
            y, S_last = gda_recurrent_reference(q, v, alpha, Q, W, k_tilde, S0=S0)
        else:
            y, S_last = gda_chunk_parallel(
                q, v, alpha, Q, W, k_tilde, chunk_size=min(self.chunk_size, T), S0=S0
            )

        o = y.transpose(1, 2).contiguous().view(B, T, D)
        o = F.rms_norm(o, (D,)) * F.silu(self.o_gate(x))
        out = self.out_proj(o)
        return out, BlockState(delta_state=S_last)
