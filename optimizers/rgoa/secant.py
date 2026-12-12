"""Local Curvature Secant Estimator for RGOA/GAMD (Section 3 + Stage 2B Scale-Invariant & Per-Block Extensions).

Given a consecutive (same-batch or deterministic) secant pair:
    dx = x_t - x_{t-1},   dy = g_t - g_{t-1}
and fixed mirror metric `m = mirror_metric(x_{t-1}, q, s)`:
    u = M^{-1/2} dy,      z = M^{1/2} dx
Linearizing B(c) = ((I + sum c_j W_j)^T (I + sum c_j W_j) + eps I) / (1 + eps) around c = 0:
    B(c) u ≈ u + sum_j c_j Q_j u,    Q_j = (W_j + W_j^T) / (1 + eps)
    F[:, j] = Q_j u

Scale-Invariant Barzilai-Borwein Normalization (`scale_normalize=True`, default):
  In poorly scaled problems (e.g., kappa=1000 where ||dy|| >> ||dx||), raw `z - u ≈ -u`
  wastes the L1 budget ||c||_1 <= delta on the identity scalar direction instead of relative
  curvature conditioning. With `scale_normalize=True`, we compute the window-consistent
  Barzilai-Borwein curvature scale across all pooled secants:
      alpha = N_sec / sum_i (u_hat_i^T z_hat_i)    (where u_hat_i = u_i / ||u_i||, z_hat_i = z_i / ||u_i||)
  and fit `B(c) u_hat_i ≈ alpha * z_hat_i`. This guarantees:
    1. Exact invariance to rescaling H -> lambda * H for any lambda > 0
    2. Zero average scale residual on the identity direction (100% of ||c||_1 goes to relative conditioning!)
    3. Exact sliding-window caching via (G_i, b_z_i, b_u_i, s_uz_i) with zero design-matrix recomputation.

Per-Block Support (`per_block=True`):
  Fits independent `[n_blocks, K]` coefficients per full operator block of size `spec.block_size`,
  solving all blocks in a single batched `torch.linalg.solve` while sharing the global BB scale `alpha`
  so inter-block scale disparities are also captured!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch

from .weyl import OperatorBasisSpec, apply_basis_single, project_l1_ball


@dataclass
class SecantDiagnostics:
    accepted: bool
    reason: str
    dx_norm: float
    dy_norm: float
    dx_dy: float
    curv_cos: float
    rel_res_before: float
    rel_res_after: float
    c_l1: float
    bb_scale: float = 1.0


def _build_design_matrix(
    u: torch.Tensor,
    spec: OperatorBasisSpec,
    eps: float,
    active_indices: Tuple[int, ...],
) -> torch.Tensor:
    """Build [d, K_act] design matrix F[:, idx] = ((W_j + W_j^T) / (1 + eps)) @ u."""
    scale = 1.0 / (1.0 + eps)
    d = u.shape[-1]
    blk = spec.block_size
    n_full = d // blk
    main_d = n_full * blk
    if spec.dense_Q_act is not None and n_full > 0:
        Q_act = spec.dense_Q_act.to(device=u.device, dtype=u.dtype)  # [K_act, blk, blk]
        u_blk = u[:main_d].reshape(n_full, blk)
        F_main = torch.einsum("krc,gc->grk", Q_act, u_blk).reshape(main_d, Q_act.shape[0]) * scale
        if main_d == d:
            return F_main
        F_full = torch.zeros(d, Q_act.shape[0], device=u.device, dtype=u.dtype)
        F_full[:main_d] = F_main
        return F_full
    cols = []
    for j in active_indices:
        wu = apply_basis_single(u, j, spec, adjoint=False)
        wtu = apply_basis_single(u, j, spec, adjoint=True)
        cols.append((wu + wtu) * scale)
    return torch.stack(cols, dim=-1)


def _build_design_blocks(
    u_blk: torch.Tensor,
    spec: OperatorBasisSpec,
    eps: float,
    active_indices: Tuple[int, ...],
) -> torch.Tensor:
    """Build batched per-block design tensor [n_full, blk, K_act] from u_blk [n_full, blk]."""
    scale = 1.0 / (1.0 + eps)
    n_full, blk = u_blk.shape
    if spec.dense_Q_act is not None:
        Q_act = spec.dense_Q_act.to(device=u_blk.device, dtype=u_blk.dtype)  # [K_act, blk, blk]
        return torch.einsum("krc,gc->grk", Q_act, u_blk) * scale
    u_flat = u_blk.reshape(-1)
    cols = []
    for j in active_indices:
        wu = apply_basis_single(u_flat, j, spec, adjoint=False)
        wtu = apply_basis_single(u_flat, j, spec, adjoint=True)
        cols.append(((wu + wtu) * scale).reshape(n_full, blk))
    return torch.stack(cols, dim=-1)


def _ensure_spec64(spec: OperatorBasisSpec, device: torch.device) -> OperatorBasisSpec:
    ref = spec.cos_table if spec.cos_table is not None else (spec.diag_signs if spec.diag_signs is not None else spec.perm_signs)
    if ref is not None and ref.device == device and ref.dtype == torch.float64:
        return spec
    return spec.to(device=device, dtype=torch.float64)


def _secant_stats_shared(
    u: torch.Tensor,
    z: torch.Tensor,
    spec64: OperatorBasisSpec,
    eps: float,
    active: Tuple[int, ...],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """Compute scale-normalized Gram & separated RHS stats (G, bz, bu, s_uz, F_hat) for one shared secant."""
    u_norm = max(float(torch.linalg.norm(u).item()), 1e-30)
    u_hat = u / u_norm
    z_hat = z / u_norm
    F_hat = _build_design_matrix(u_hat, spec64, eps=eps, active_indices=active)
    G = F_hat.T @ F_hat
    bz = F_hat.T @ z_hat
    bu = F_hat.T @ u_hat
    s_uz = float(torch.dot(u_hat, z_hat).item())
    return G, bz, bu, s_uz, F_hat


def _secant_stats_per_block(
    u: torch.Tensor,
    z: torch.Tensor,
    spec64: OperatorBasisSpec,
    eps: float,
    active: Tuple[int, ...],
    min_norm: float,
    min_curv_cos: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-block Gram & separated RHS stats for all n_full blocks in parallel."""
    blk = spec64.block_size
    n_full = u.shape[0] // blk
    main_d = n_full * blk
    u_blk = u[:main_d].reshape(n_full, blk)
    z_blk = z[:main_d].reshape(n_full, blk)

    u_norms = torch.linalg.norm(u_blk, dim=-1)  # [n_full]
    z_norms = torch.linalg.norm(z_blk, dim=-1)  # [n_full]
    uz = (u_blk * z_blk).sum(dim=-1)            # [n_full]
    cos_b = uz / (u_norms * z_norms).clamp(min=1e-30)
    valid = (u_norms > min_norm) & (z_norms > min_norm) & (uz > 0.0) & (cos_b >= min_curv_cos)

    inv_u = torch.where(valid, 1.0 / u_norms.clamp(min=1e-30), torch.zeros_like(u_norms))
    u_hat = u_blk * inv_u.unsqueeze(-1)
    z_hat = z_blk * inv_u.unsqueeze(-1)

    F_blk = _build_design_blocks(u_hat, spec64, eps=eps, active_indices=active)  # [n_full, blk, K_act]
    G_blk = torch.einsum("grk,grl->gkl", F_blk, F_blk)
    bz_blk = torch.einsum("grk,gr->gk", F_blk, z_hat)
    bu_blk = torch.einsum("grk,gr->gk", F_blk, u_hat)
    s_uz_blk = torch.where(valid, (u_hat * z_hat).sum(dim=-1), torch.zeros_like(uz))
    w_valid = valid.to(torch.float64)
    return G_blk, bz_blk, bu_blk, s_uz_blk, w_valid, F_blk


def fit_secant(
    dx: torch.Tensor,
    dy: torch.Tensor,
    m: torch.Tensor,
    spec: OperatorBasisSpec,
    eps: float = 1e-4,
    delta: float = 0.5,
    ridge_rel: float = 1e-3,
    ridge_floor: float = 1e-6,
    min_norm: float = 1e-12,
    min_curv_cos: float = 1e-4,
    scale_normalize: bool = False,
    per_block: bool = False,
    extra_pairs: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    cached_grams: Optional[Sequence[tuple]] = None,
    return_gram_rhs: bool = False,
):
    """Fit linearized L1-bounded Weyl curvature target c_target from secant pair(s).

    Args:
        dx, dy: [d] displacement and gradient difference from identical/deterministic objective
        m: [d] mirror metric evaluated at the base point
        spec: OperatorBasisSpec
        scale_normalize: if True (recommended), removes global scalar scale via window-consistent
            Barzilai-Borwein normalization so 100% of ||c||_1 <= delta targets relative curvature
        per_block: if True, returns [n_blocks, K] per-block coefficients instead of shared [K]
        extra_pairs: optional list of previous (dx_i, dy_i, m_i) pairs to fit jointly
        cached_grams: optional list of precomputed cache tuples returned by previous calls
        return_gram_rhs: if True, returns (c_target, diag, cache_entry) so callers can cache cheaply
    """
    dx_f = dx.reshape(-1).to(torch.float64)
    dy_f = dy.reshape(-1).to(torch.float64)
    m_f = m.reshape(-1).to(torch.float64)
    d = dx_f.shape[0]
    n_full = d // spec.block_size

    dx_n = float(torch.linalg.norm(dx_f).item())
    dy_n = float(torch.linalg.norm(dy_f).item())
    dx_dy = float(torch.dot(dx_f, dy_f).item())
    zero_c = (
        torch.zeros(n_full, spec.K, device=dx.device, dtype=dx.dtype)
        if per_block
        else torch.zeros(spec.K, device=dx.device, dtype=dx.dtype)
    )

    def _reject(reason: str, cos_v: float = 0.0):
        d_obj = SecantDiagnostics(False, reason, dx_n, dy_n, dx_dy, cos_v, 1.0, 1.0, 0.0, 1.0)
        return (zero_c, d_obj, None) if return_gram_rhs else (zero_c, d_obj)

    if per_block and n_full == 0:
        return _reject("no_full_blocks")
    if not (torch.isfinite(dx_f).all() and torch.isfinite(dy_f).all() and torch.isfinite(m_f).all()):
        return _reject("nonfinite_input")
    if dx_n <= min_norm or dy_n <= min_norm:
        return _reject("small_norm")

    curv_cos = dx_dy / (dx_n * dy_n)
    if dx_dy <= 0.0 or curv_cos < min_curv_cos:
        return _reject("non_positive_curvature", curv_cos)

    active = spec.active_sym_indices
    if len(active) == 0:
        return _reject("no_active_symmetric_directions", curv_cos)

    spec64 = _ensure_spec64(spec, dx.device)
    K_act = len(active)
    u0 = dy_f * torch.rsqrt(m_f)
    z0 = dx_f * torch.sqrt(m_f)

    # ------------------------------------------------------------------
    # Path A: Per-block coefficients [n_full, K]
    # ------------------------------------------------------------------
    if per_block:
        G0, bz0, bu0, suz0, w0, F0 = _secant_stats_per_block(
            u0, z0, spec64, eps=eps, active=active, min_norm=min_norm, min_curv_cos=min_curv_cos
        )
        cache_entry = (G0, bz0, bu0, suz0, w0)

        G = G0.clone()
        bz = bz0.clone()
        bu = bu0.clone()
        suz_sum = suz0.clone()
        w_sum = w0.clone()

        if cached_grams is not None:
            for g_i, bz_i, bu_i, suz_i, w_i in cached_grams:
                G = G + g_i
                bz = bz + bz_i
                bu = bu + bu_i
                suz_sum = suz_sum + suz_i
                w_sum = w_sum + w_i

        if extra_pairs is not None:
            for px, py, pm in extra_pairs:
                ui = py.reshape(-1).to(torch.float64) * torch.rsqrt(pm.reshape(-1).to(torch.float64))
                zi = px.reshape(-1).to(torch.float64) * torch.sqrt(pm.reshape(-1).to(torch.float64))
                gi, bzi, bui, suzi, wi, _ = _secant_stats_per_block(
                    ui, zi, spec64, eps=eps, active=active, min_norm=min_norm, min_curv_cos=min_curv_cos
                )
                G = G + gi
                bz = bz + bzi
                bu = bu + bui
                suz_sum = suz_sum + suzi
                w_sum = w_sum + wi

        total_w = float(w_sum.sum().item())
        total_suz = float(suz_sum.sum().item())
        if total_w <= 0.0:
            return _reject("no_valid_blocks", curv_cos)

        # Global window-consistent BB scale across all valid blocks (preserves inter-block scaling!)
        alpha = (total_w / max(total_suz, 1e-30)) if scale_normalize else 1.0
        rhs = alpha * bz - bu  # [n_full, K_act]

        diag_G = torch.diagonal(G, dim1=-2, dim2=-1)  # [n_full, K_act]
        mean_diag = diag_G.mean(dim=-1).clamp(min=0.0)  # [n_full]
        lam = torch.clamp(ridge_rel * mean_diag, min=ridge_floor)  # [n_full]
        eye = torch.eye(K_act, device=dx.device, dtype=torch.float64).unsqueeze(0)
        A_sys = G + lam.view(n_full, 1, 1) * eye

        try:
            c_act = torch.linalg.solve(A_sys, rhs.unsqueeze(-1)).squeeze(-1)  # [n_full, K_act]
        except RuntimeError:
            return _reject("singular_gram", curv_cos)

        if not torch.isfinite(c_act).all():
            return _reject("nonfinite_solution", curv_cos)

        # Zero out any block with no valid observations at all
        c_act = torch.where((w_sum > 0.0).unsqueeze(-1), c_act, torch.zeros_like(c_act))

        c_full = torch.zeros(n_full, spec.K, device=dx.device, dtype=torch.float64)
        for idx_pos, j in enumerate(active):
            c_full[:, j] = c_act[:, idx_pos]
        c_proj = project_l1_ball(c_full, delta)

        # Diagnostics on current secant
        blk = spec.block_size
        main_d = n_full * blk
        u_blk = u0[:main_d].reshape(n_full, blk)
        z_blk = z0[:main_d].reshape(n_full, blk)
        u_n = torch.linalg.norm(u_blk, dim=-1, keepdim=True).clamp(min=1e-30)
        u_h = u_blk / u_n
        z_h = z_blk / u_n
        r_blk = alpha * z_h - u_h
        c_act_proj = torch.stack([c_proj[:, j] for j in active], dim=-1)  # [n_full, K_act]
        pred_blk = torch.einsum("grk,gk->gr", F0, c_act_proj)
        denom = max(float(torch.linalg.norm(alpha * z_h).item()), 1e-30)
        res_before = float(torch.linalg.norm(r_blk).item()) / denom
        res_after = float(torch.linalg.norm(r_blk - pred_blk).item()) / denom
        c_l1 = float(c_proj.abs().sum(dim=-1).mean().item())

        diag = SecantDiagnostics(True, "ok", dx_n, dy_n, dx_dy, curv_cos, res_before, res_after, c_l1, alpha)
        if return_gram_rhs:
            return c_proj.to(dx.dtype), diag, cache_entry
        return c_proj.to(dx.dtype), diag

    # ------------------------------------------------------------------
    # Path B: Shared coefficients [K]
    # ------------------------------------------------------------------
    G0, bz0, bu0, suz0, F0 = _secant_stats_shared(u0, z0, spec64, eps=eps, active=active)
    cache_entry = (G0, bz0, bu0, suz0)

    G = G0.clone()
    bz = bz0.clone()
    bu = bu0.clone()
    suz_sum = suz0
    n_sec = 1

    if cached_grams is not None:
        for item in cached_grams:
            if len(item) == 4:
                gi, bzi, bui, suzi = item
                G = G + gi
                bz = bz + bzi
                bu = bu + bui
                suz_sum += suzi
                n_sec += 1
            else:
                # Backward compatibility with legacy (G_i, rhs_i) 2-tuple cache
                gi, ri = item
                G = G + gi
                bz = bz + ri
                n_sec += 1

    if extra_pairs is not None:
        for px, py, pm in extra_pairs:
            ui = py.reshape(-1).to(torch.float64) * torch.rsqrt(pm.reshape(-1).to(torch.float64))
            zi = px.reshape(-1).to(torch.float64) * torch.sqrt(pm.reshape(-1).to(torch.float64))
            if float(torch.dot(ui, ui).item()) <= min_norm * min_norm:
                continue
            gi, bzi, bui, suzi, _ = _secant_stats_shared(ui, zi, spec64, eps=eps, active=active)
            G = G + gi
            bz = bz + bzi
            bu = bu + bui
            suz_sum += suzi
            n_sec += 1

    alpha = (float(n_sec) / max(suz_sum, 1e-30)) if scale_normalize else 1.0
    rhs = alpha * bz - bu

    mean_diag = float(torch.diag(G).mean().item())
    lam = max(ridge_floor, ridge_rel * mean_diag)
    eye = torch.eye(K_act, device=dx.device, dtype=torch.float64)

    try:
        c_act = torch.linalg.solve(G + lam * eye, rhs)
    except RuntimeError:
        return _reject("singular_gram", curv_cos)

    if not torch.isfinite(c_act).all():
        return _reject("nonfinite_solution", curv_cos)

    c_full = torch.zeros(spec.K, device=dx.device, dtype=torch.float64)
    for idx_pos, j in enumerate(active):
        c_full[j] = c_act[idx_pos]

    c_proj = project_l1_ball(c_full, delta)

    u0_norm = max(float(torch.linalg.norm(u0).item()), 1e-30)
    u0_hat = u0 / u0_norm
    z0_hat = z0 / u0_norm
    r0 = alpha * z0_hat - u0_hat
    target_norm = max(float(torch.linalg.norm(alpha * z0_hat).item()), 1e-30)
    res_before = float(torch.linalg.norm(r0).item()) / target_norm
    c_act_proj = torch.stack([c_proj[j] for j in active])
    res_after = float(torch.linalg.norm(r0 - F0 @ c_act_proj).item()) / target_norm
    c_l1 = float(c_proj.abs().sum().item())

    diag = SecantDiagnostics(True, "ok", dx_n, dy_n, dx_dy, curv_cos, res_before, res_after, c_l1, alpha)
    if return_gram_rhs:
        return c_proj.to(dx.dtype), diag, cache_entry
    return c_proj.to(dx.dtype), diag
