"""Stage 8 Production PyTorch Optimizer Wrapper: `RGOAOptimizer` (Section 6 & 8).

Wraps our validated Stage 0–6 RGOA/GAMD algebraic components into a GPU-fast `torch.optim.Optimizer`:
  - Per-tensor compact finite Weyl SPD preconditioner `B(c_p) = (A(c_p)^T A(c_p) + eps I) / (1 + eps)`
    applied via a single fused [blk, blk] Tensor-Core GEMM per 2D+ weight tensor (zero materialization
    of dense [d, d] matrices, zero CPU-GPU syncs in the hot step loop!).
  - Scale-invariant normalized EMA / Nesterov momentum (`beta1`, `nesterov=True`) + decoupled weight decay.
  - Configurable diagonal metric equalization (`rms_norm_mode`):
      * `"none"`   : pure variable-metric RGOA (`4 bytes/param` optimizer state)
      * `"tensor"` : per-tensor RMS equalization (`4 bytes/param` — HALF of AdamW's VRAM!)
      * `"coord"`  : per-coordinate Adam-style RMS metric `M_t` with non-diagonal Weyl `B(c_p)` acting
                     in the equalized metric space `M_t^{-1/2} B(c_p) M_t^{-1/2}` (`8 bytes/param`)
  - Per-tensor GDA associative curvature memory (`S_p in R^{K x r}`, Omega=0) with zero-oracle
    sign-invariant Weyl spectral keys (`ContextEncoder`) + zero-snapshot periodic same-batch secant updates!
  - Optional Stage-5/6 `Direct_MatchedParam` self-applying meta-controller (`enable_self_apply=True`)
    updating a small shared policy vector `p` via `update_cell_with_momentum` (zero hidden Adam/SGD!)
    from periodic independent probe-batch evaluations.
  - Full `state_dict()` / `load_state_dict()` serialization + exact `memory_summary()` byte accounting.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer

from .cell import update_cell_with_momentum
from .equilibrium import EquilibriumConfig
from .memory import gda_write, memory_read, normalize_key
from .policy import (
    PolicySpec,
    bound_policy_update,
    init_policy_vector,
    policy_controls,
)
from .weyl import (
    OperatorBasisSpec,
    build_operator_basis,
    project_l1_ball,
)
from .triton_rgoa_kernel import HAS_TRITON_RGOA, fused_rgoa_coord_step


def _build_B_blk_gpu(
    c: torch.Tensor,
    spec: OperatorBasisSpec,
    eps: float = 1e-4,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Form exact [blk, blk] symmetric SPD block preconditioner B(c) purely on GPU (zero syncs!)."""
    blk = spec.block_size
    assert spec.dense_W is not None, "Fast GPU B(c) requires blk <= 128 with dense_W precomputed"
    W_all = spec.dense_W.to(device=c.device, dtype=dtype)
    c_cast = c.to(dtype=dtype)
    eye = torch.eye(blk, device=c.device, dtype=dtype)
    A_blk = eye + torch.tensordot(c_cast, W_all, dims=([0], [0]))
    return (A_blk.T @ A_blk + eps * eye) * (1.0 / (1.0 + eps))


def _apply_B_blk_gpu(u: torch.Tensor, B_blk: torch.Tensor, blk: int) -> torch.Tensor:
    """Apply precomputed [blk, blk] symmetric SPD B_blk to arbitrary tensor u in 1 Tensor-Core GEMM."""
    n = u.numel()
    n_full = n // blk
    if n_full == 0:
        return u
    main_n = n_full * blk
    u_flat = u.reshape(-1)
    u_main = u_flat[:main_n].view(n_full, blk)
    out_main = torch.matmul(u_main, B_blk.to(dtype=u.dtype))
    if main_n == n:
        return out_main.reshape_as(u)
    out = u_flat.clone()
    out[:main_n] = out_main.reshape(-1)
    return out.reshape_as(u)


def _fast_apply_B_gpu(
    u: torch.Tensor,
    c: torch.Tensor,
    spec: OperatorBasisSpec,
    eps: float = 1e-4,
) -> torch.Tensor:
    """GPU-fast exact application of B(c) = (A(c)^T A(c) + eps I) / (1 + eps) in 1 Tensor-Core GEMM."""
    B_blk = _build_B_blk_gpu(c, spec, eps=eps, dtype=u.dtype)
    return _apply_B_blk_gpu(u, B_blk, spec.block_size)


def _weyl_spectral_key(
    g: torch.Tensor,
    spec: OperatorBasisSpec,
    r_key: int,
    curv_ratio: float = 1.0,
) -> torch.Tensor:
    """Fast GPU sign-invariant Weyl spectral key k in R^{r_key} with ZERO CPU-GPU syncs!"""
    blk = spec.block_size
    n = g.numel()
    n_full = n // blk
    device = g.device
    g_f = g.detach().float().reshape(-1)
    g_norm = torch.linalg.vector_norm(g_f).clamp(min=1e-12)
    g_hat = g_f / g_norm

    feats: List[torch.Tensor] = []
    if n_full > 0 and spec.dense_Q_act is not None:
        main_n = n_full * blk
        g_blk = g_hat[:main_n].view(n_full, blk)
        G_g = torch.matmul(g_blk.T, g_blk)  # [blk, blk]
        Q_act = spec.dense_Q_act.to(device=device, dtype=torch.float32)
        rayleigh = 0.5 * torch.einsum("rc,krc->k", G_g, Q_act)
        scale = 0.5 * math.sqrt(float(min(n, 4096)))
        feats.append(torch.tanh(rayleigh * scale))

    # Pure GPU scalar features — ZERO .item() CPU-GPU synchronization!
    g_rms = (g_norm * (1.0 / math.sqrt(max(n, 1)))).clamp(min=1e-12)
    f0 = 0.35 * torch.tanh(0.25 * torch.log(g_rms))
    f1 = torch.full((), 0.35 * math.tanh(0.25 * math.log(max(curv_ratio, 1e-12))), device=device, dtype=torch.float32)
    feats.append(torch.stack((f0, f1), dim=0))
    raw = torch.cat(feats, dim=0)
    if raw.numel() < r_key:
        pad = torch.zeros(r_key - raw.numel(), device=device, dtype=torch.float32)
        raw = torch.cat((raw, pad), dim=0)
    elif raw.numel() > r_key:
        raw = raw[:r_key]
    return normalize_key(raw)


def _fast_fit_secant_gpu(
    dx: torch.Tensor,
    dy: torch.Tensor,
    m_inv_sqrt: Optional[torch.Tensor],
    spec: OperatorBasisSpec,
    eps: float = 1e-4,
    delta: float = 0.8,
    ridge_rel: float = 1e-2,
    ridge_floor: float = 1e-5,
) -> Tuple[Optional[torch.Tensor], float]:
    """GPU-fast linearized Weyl secant solve in FP32/FP64 via ONE batched [blk, blk] Gram contraction!

    Notice the exact algebraic identity:
      If `U_blk = u.view(n_full, blk)` and `Z_blk = z.view(n_full, blk)`, then:
        F[:, k] = Q_k u / (1 + eps)
        (F^T F)_{k, l} = (1/(1+eps)^2) * tr( (U^T U) @ (Q_k Q_l) )
        (F^T (z - u))_k = (1/(1+eps)) * tr( (U^T (Z - U)) @ Q_k )
      Computing `C_uu = U^T U` and `C_uz = U^T Z` takes ONLY TWO tiny `[blk, n_full] @ [n_full, blk]`
      GEMMs — NEVER materializing the `[n, K]` design matrix `F` in VRAM!!
    """
    blk = spec.block_size
    n = dx.numel()
    n_full = n // blk
    if n_full == 0 or spec.dense_Q_act is None:
        return None, 1.0
    main_n = n_full * blk

    dx_f = dx.detach().float().reshape(-1)[:main_n]
    dy_f = dy.detach().float().reshape(-1)[:main_n]
    dx_n = float(torch.linalg.vector_norm(dx_f).item())
    dy_n = float(torch.linalg.vector_norm(dy_f).item())
    if not (math.isfinite(dx_n) and math.isfinite(dy_n)) or dx_n < 1e-10 or dy_n < 1e-10:
        return None, 1.0
    dx_dy = float(torch.dot(dx_f, dy_f).item())
    curv_ratio = dy_n / dx_n
    if dx_dy <= 0.0 or (dx_dy / (dx_n * dy_n)) < 1e-3:
        return None, curv_ratio

    if m_inv_sqrt is not None:
        mis = m_inv_sqrt.detach().float().reshape(-1)[:main_n]
        u = dy_f * mis
        z = dx_f / mis.clamp(min=1e-12)
    else:
        u = dy_f
        z = dx_f

    u_sq = float(torch.dot(u, u).item())
    if not math.isfinite(u_sq) or u_sq < 1e-20:
        return None, curv_ratio

    U_blk = u.view(n_full, blk)
    Z_blk = z.view(n_full, blk)
    # Exact O(n * blk) reduction to two tiny [blk, blk] matrices — ZERO [n, K] design matrix VRAM!
    C_uu = torch.matmul(U_blk.T, U_blk).to(torch.float64) * (1.0 / u_sq)  # [blk, blk]
    C_ur = torch.matmul(U_blk.T, Z_blk - U_blk).to(torch.float64) * (1.0 / u_sq)  # [blk, blk]

    Q_act = spec.dense_Q_act.to(device=dx.device, dtype=torch.float64)  # [K_act, blk, blk]
    scale = 1.0 / (1.0 + eps)
    # G[k, l] = scale^2 * sum_{a,b,c} C_uu[b, c] * Q_act[k, a, b] * Q_act[l, a, c]
    #         = scale^2 * tr( (Q_k C_uu) Q_l^T )
    QC = torch.matmul(Q_act, C_uu)  # [K_act, blk, blk]
    G = (scale * scale) * torch.einsum("kab,lab->kl", QC, Q_act)  # [K_act, K_act]
    # rhs[k] = scale * sum_b (Q_k u_b)^T (z_b - u_b) = scale * tr(Q_k @ C_ur)
    rhs = scale * torch.einsum("kab,ba->k", Q_act, C_ur)  # [K_act]

    K_act = Q_act.shape[0]
    mean_diag = float(torch.diag(G).mean().item())
    lam = max(ridge_floor, ridge_rel * mean_diag)
    eye = torch.eye(K_act, device=dx.device, dtype=torch.float64)
    try:
        c_act = torch.linalg.solve(G + lam * eye, rhs)
    except RuntimeError:
        return None, curv_ratio

    if not torch.isfinite(c_act).all():
        return None, curv_ratio

    c_full = torch.zeros(spec.K, device=dx.device, dtype=torch.float64)
    for pos, j in enumerate(spec.active_sym_indices):
        c_full[j] = c_act[pos]
    c_proj = project_l1_ball(c_full, delta).to(torch.float32)
    return c_proj, curv_ratio


class RGOAOptimizer(Optimizer):
    """Production GPU-Fast RGOA/GAMD PyTorch Optimizer (Stage 8).

    Supports:
      - `rms_norm_mode="coord"` (exact `M_t^{-1/2} B(c_p) M_t^{-1/2}` diagonal + Weyl metric)
      - `rms_norm_mode="tensor"` (half of AdamW's VRAM: `4 bytes/param` + per-tensor RMS + Weyl!)
      - `rms_norm_mode="none"` (pure Weyl + Nesterov variable metric)
      - Periodic zero-snapshot same-batch secant + GDA associative curvature memory (`secant_update`)
      - Optional `Direct_MatchedParam` self-applying shared-cell policy (`self_apply_step`)
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[Dict[str, Any]],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        nesterov: bool = True,
        weight_decay: float = 0.01,
        eps_rms: float = 1e-8,
        rms_norm_mode: str = "coord",
        block_size: int = 32,
        K: int = 8,
        r_key: int = 10,
        delta: float = 0.6,
        eps_weyl: float = 1e-4,
        gamma_mem: float = 0.01,
        rho_mem: float = 0.6,
        alpha_mem: float = 0.7,
        min_weyl_numel: int = 1024,
        max_weyl_dim0: int = 16384,
        key_cadence: int = 4,
        disable_weyl: bool = False,
        use_triton: bool = True,
        bf16_sr_state: bool = False,
        ieee_dot: bool = False,
        enable_self_apply: bool = False,
        meta_lr: float = 0.05,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if rms_norm_mode not in ("none", "tensor", "coord"):
            raise ValueError(f"Unknown rms_norm_mode: {rms_norm_mode!r}")

        defaults = dict(
            lr=lr,
            betas=betas,
            nesterov=nesterov,
            weight_decay=weight_decay,
            eps_rms=eps_rms,
            rms_norm_mode=rms_norm_mode,
            block_size=block_size,
            K=K,
            r_key=r_key,
            delta=delta,
            eps_weyl=eps_weyl,
            gamma_mem=gamma_mem,
            rho_mem=rho_mem,
            alpha_mem=alpha_mem,
            min_weyl_numel=min_weyl_numel,
            max_weyl_dim0=max_weyl_dim0,
            key_cadence=key_cadence,
            disable_weyl=disable_weyl,
            use_triton=use_triton,
            bf16_sr_state=bf16_sr_state,
            ieee_dot=ieee_dot,
        )
        super().__init__(params, defaults)

        self._spec_cache: Dict[Tuple[int, int, str], OperatorBasisSpec] = {}
        self.global_step: int = 0
        self.secant_updates_done: int = 0
        self.secant_tensors_accepted: int = 0
        self.meta_updates_done: int = 0
        self.total_extra_grad_evals: int = 0

        # Optional Stage-5/6 `Direct_MatchedParam` shared self-applying controller (1 tiny global scalar/coeff policy!)
        self.enable_self_apply = enable_self_apply
        self.meta_lr = meta_lr
        self.pspec: Optional[PolicySpec] = None
        self.policy_p: Optional[torch.Tensor] = None
        self.policy_p_ref: Optional[torch.Tensor] = None
        self.policy_v_meta: Optional[torch.Tensor] = None
        self.meta_spec: Optional[OperatorBasisSpec] = None
        self._last_lr_mult: float = 1.0
        self._last_gate_mem: float = alpha_mem
        if enable_self_apply:
            self.pspec = PolicySpec(
                K=K,
                r=r_key,
                delta=delta,
                q_max=0.85,
                learn_q=False,
                learn_lr=True,
                learn_beta=False,
                nesterov=True,
                pad_to_multiple=16,
                refine_mode="direct_matched",
                eq_cfg=EquilibriumConfig(alpha=0.7, r_bound=0.6, proj="l2", z_radius=4.0, nonlinearity="tanh"),
            )
            self.policy_p = init_policy_vector(self.pspec, init_mem_logit=0.5, init_sec_logit=0.5, dtype=torch.float32)
            self.policy_p_ref = self.policy_p.clone()
            self.policy_v_meta = torch.zeros_like(self.policy_p)
            self.meta_spec = build_operator_basis(16, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float32)

    def _get_spec(self, block_size: int, K: int, device: torch.device) -> OperatorBasisSpec:
        key = (block_size, K, str(device))
        sp = self._spec_cache.get(key)
        if sp is None:
            sp = build_operator_basis(block_size, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float32, device=device)
            self._spec_cache[key] = sp
        return sp

    def _is_weyl_param(self, p: torch.Tensor, group: Dict[str, Any]) -> bool:
        if bool(group.get("disable_weyl", False)):
            return False
        max_d0 = int(group.get("max_weyl_dim0", 16384))
        if max_d0 > 0 and p.ndim == 2 and p.shape[0] >= max_d0:
            # Skip giant sparse vocabulary embedding / lm_head tables (like Muon/Shampoo)
            return False
        return p.ndim >= 2 and p.numel() >= int(group["min_weyl_numel"]) and p.numel() >= int(group["block_size"])

    def _compute_m_inv_sqrt(
        self,
        p: torch.Tensor,
        g: torch.Tensor,
        st: Dict[str, Any],
        group: Dict[str, Any],
        step: int,
    ) -> Optional[torch.Tensor]:
        mode = group["rms_norm_mode"]
        b2 = group["betas"][1]
        eps_r = group["eps_rms"]
        if mode == "none":
            return None
        if mode == "coord":
            v2_raw = st["v2"]
            v2 = v2_raw.float() if v2_raw.dtype != torch.float32 else v2_raw
            v2.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            if v2_raw.dtype != torch.float32:
                v2_raw.copy_(v2.to(v2_raw.dtype))
            bc2 = 1.0 - (b2 ** step)
            denom = (v2 / bc2).sqrt().add_(eps_r)
            return torch.rsqrt(denom)  # M_t^{-1/2} where M_t = diag(sqrt(v2_hat) + eps_r)
        if mode == "tensor":
            g_sq_mean = (g * g).mean()
            v2_s = st["v2_scalar"]
            v2_s.mul_(b2).add_(g_sq_mean, alpha=1.0 - b2)
            bc2 = 1.0 - (b2 ** step)
            denom = (v2_s / bc2).sqrt().add_(eps_r)
            return torch.rsqrt(denom)
        return None

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], torch.Tensor]] = None,
        capture_secant: bool = False,
    ) -> Optional[torch.Tensor]:
        """Perform one RGOA optimization step.

        If `capture_secant=True`, temporarily stores `(dx, g_old, m_inv_sqrt)` in `self._secant_buf`
        so the caller can immediately invoke `opt.secant_update()` after one same-batch backward
        with ZERO persistent snapshot VRAM!
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.global_step += 1
        if capture_secant:
            self._secant_buf: List[Tuple[torch.nn.Parameter, Dict[str, Any], torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]] = []

        # Sync policy controls if self-application is active
        lr_mult = self._last_lr_mult if self.enable_self_apply else 1.0

        for group in self.param_groups:
            lr = group["lr"] * lr_mult
            b1, _ = group["betas"]
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            blk = int(group["block_size"])
            K = int(group["K"])
            r_key = int(group["r_key"])
            delta = float(group["delta"])
            eps_w = float(group["eps_weyl"])
            alpha_mem = float(group["alpha_mem"])
            key_cadence = max(int(group["key_cadence"]), 1)
            mode = group["rms_norm_mode"]
            b2 = float(group["betas"][1])
            eps_r = float(group["eps_rms"])
            bf16_sr = bool(group.get("bf16_sr_state", False)) and mode == "coord"
            ieee_dot = bool(group.get("ieee_dot", False))
            st_dtype = torch.bfloat16 if bf16_sr else torch.float32
            want_triton = bool(group.get("use_triton", True)) and HAS_TRITON_RGOA and mode == "coord" and not capture_secant

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                st = self.state[p]
                use_weyl = self._is_weyl_param(p, group)

                if len(st) == 0:
                    st["step"] = 0
                    st["v1"] = torch.zeros_like(p, dtype=st_dtype)
                    if mode == "coord":
                        st["v2"] = torch.zeros_like(p, dtype=st_dtype)
                    elif mode == "tensor":
                        st["v2_scalar"] = torch.zeros((), device=p.device, dtype=torch.float32)
                    if use_weyl:
                        st["c_fast"] = torch.zeros(K, device=p.device, dtype=torch.float32)
                        st["S"] = torch.zeros(K, r_key, device=p.device, dtype=torch.float32)
                        st["last_curv"] = 1.0
                        st["has_weyl_c"] = False
                        st["B_dirty"] = False
                        st["B_blk"] = torch.eye(blk, device=p.device, dtype=torch.float32)

                st["step"] += 1
                t = st["step"]

                # Fast 1-pass fused Triton path on CUDA (identical or 1.4x LOWER HBM traffic than fused AdamW!)
                if want_triton and p.is_cuda and p.data.is_contiguous() and p.grad.is_contiguous():
                    if use_weyl and st["has_weyl_c"] and (st["B_dirty"] or (t % key_cadence == 0)):
                        spec = self._get_spec(blk, K, p.device)
                        k_cur = _weyl_spectral_key(p.grad, spec, r_key=r_key, curv_ratio=st["last_curv"])
                        c_mem = memory_read(st["S"], k_cur)
                        c_use = project_l1_ball((1.0 - alpha_mem) * st["c_fast"] + alpha_mem * c_mem, delta)
                        st["B_blk"] = _build_B_blk_gpu(c_use, spec, eps=eps_w, dtype=torch.float32)
                        st["B_dirty"] = False
                    apply_w = bool(use_weyl and st["has_weyl_c"])
                    rng_seed = (self.global_step * 2654435761 + p_idx * 40503) & 0x7FFFFFFF
                    fused_rgoa_coord_step(
                        p.data,
                        p.grad.detach(),
                        st["v1"],
                        st["v2"],
                        st["B_blk"] if apply_w else None,
                        lr=lr,
                        wd=wd,
                        b1=b1,
                        b2=b2,
                        step=t,
                        eps_r=eps_r,
                        nesterov=nesterov,
                        use_weyl=apply_w,
                        blk=blk,
                        bf16_sr_state=bf16_sr,
                        ieee_dot=ieee_dot,
                        rng_seed=rng_seed,
                    )
                    continue

                g = p.grad.detach().float()

                # Decoupled weight decay
                if wd != 0.0 and p.ndim >= 2:
                    p.data.mul_(1.0 - lr * wd)

                # Momentum update: scale-invariant normalized EMA + Nesterov lookahead
                v1_raw = st["v1"]
                v1 = v1_raw.float() if v1_raw.dtype != torch.float32 else v1_raw
                v1.mul_(b1).add_(g, alpha=1.0 - b1)
                if v1_raw.dtype != torch.float32:
                    v1_raw.copy_(v1.to(v1_raw.dtype))
                if mode == "coord":
                    # Bias-corrected momentum matches AdamW's exact early-step scaling when c = 0!
                    bc1 = 1.0 - (b1 ** t)
                    d_dir = ((b1 * v1 + (1.0 - b1) * g) / bc1) if nesterov else (v1 / bc1)
                else:
                    d_dir = (b1 * v1 + (1.0 - b1) * g) if nesterov else v1

                m_inv_sqrt = self._compute_m_inv_sqrt(p, g, st, group, t)

                # Apply algebraic preconditioner P_eff = M^{-1/2} B(c_p) M^{-1/2} (ZERO CPU-GPU syncs!)
                if use_weyl:
                    spec = self._get_spec(blk, K, p.device)
                    need_key = capture_secant or (st["has_weyl_c"] and (st["B_dirty"] or (t % key_cadence == 0)))
                    k_cur = _weyl_spectral_key(g, spec, r_key=r_key, curv_ratio=st["last_curv"]) if need_key else None

                    if st["has_weyl_c"]:
                        if k_cur is not None:
                            c_mem = memory_read(st["S"], k_cur)
                            c_use = project_l1_ball((1.0 - alpha_mem) * st["c_fast"] + alpha_mem * c_mem, delta)
                            st["B_blk"] = _build_B_blk_gpu(c_use, spec, eps=eps_w, dtype=torch.float32)
                            st["B_dirty"] = False
                        u = d_dir * m_inv_sqrt if m_inv_sqrt is not None else d_dir
                        Bu = _apply_B_blk_gpu(u, st["B_blk"], blk)
                        upd = Bu * m_inv_sqrt if m_inv_sqrt is not None else Bu
                    else:
                        upd = (d_dir * (m_inv_sqrt * m_inv_sqrt)) if m_inv_sqrt is not None else d_dir
                else:
                    k_cur = None
                    upd = (d_dir * (m_inv_sqrt * m_inv_sqrt)) if m_inv_sqrt is not None else d_dir

                dx = -lr * upd
                p.data.add_(dx.to(p.dtype))

                if capture_secant and use_weyl and k_cur is not None:
                    self._secant_buf.append((p, group, dx, g.clone(), None if m_inv_sqrt is None else m_inv_sqrt.clone(), k_cur))

        return loss

    @torch.no_grad()
    def secant_update(self) -> int:
        """Consume same-batch new gradients (`p.grad`) after a `capture_secant=True` step,
        fit per-tensor Weyl curvature targets, write into GDA memory `S_p` against historical `k_prev`,
        and immediately free temporary secant buffers!
        """
        buf = getattr(self, "_secant_buf", None)
        if not buf:
            return 0
        self.secant_updates_done += 1
        self.total_extra_grad_evals += 1
        accepted = 0

        for p, group, dx, g_old, m_inv_sqrt, k_prev in buf:
            if p.grad is None:
                continue
            g_new = p.grad.detach().float()
            dy = g_new - g_old
            spec = self._get_spec(int(group["block_size"]), int(group["K"]), p.device)
            st = self.state[p]
            c_targ, curv_ratio = _fast_fit_secant_gpu(
                dx, dy, m_inv_sqrt, spec, eps=float(group["eps_weyl"]), delta=float(group["delta"])
            )
            st["last_curv"] = curv_ratio
            if c_targ is not None:
                accepted += 1
                st["c_fast"] = project_l1_ball(0.5 * st["c_fast"] + 0.5 * c_targ, float(group["delta"]))
                st["S"] = gda_write(
                    st["S"],
                    k_prev,
                    c_targ,
                    gamma=float(group["gamma_mem"]),
                    rho=float(group["rho_mem"]),
                    h=1.0,
                )
                st["has_weyl_c"] = True
                st["B_dirty"] = True

        self._secant_buf = []
        self.secant_tensors_accepted += accepted
        return accepted

    def self_apply_meta_step(
        self,
        model: torch.nn.Module,
        probe_loss_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
    ) -> Dict[str, float]:
        """Stage-5/6 self-applying meta-step on an independent probe batch via `torch.func.functional_call`.

        Differentiates ONLY through the bounded scalar `lr_mult(p)` & curvature scaling on a clean
        detached trial copy of parameters (zero in-place mutation of `model`), then updates `self.policy_p`
        using our shared `update_cell_with_momentum` (ZERO hidden Adam/SGD controller!).
        """
        if not self.enable_self_apply or self.pspec is None or self.policy_p is None or self.meta_spec is None:
            return {"meta_applied": 0.0}

        # Pick device of first parameter
        first_p = next(model.parameters())
        dev = first_p.device
        self.policy_p = self.policy_p.to(dev)
        assert self.policy_p_ref is not None and self.policy_v_meta is not None
        self.policy_p_ref = self.policy_p_ref.to(dev)
        self.policy_v_meta = self.policy_v_meta.to(dev)
        meta_spec = self.meta_spec.to(dev, torch.float32)

        # Build global context key k_global from current normalized parameter gradients
        grad_norms = []
        for p in model.parameters():
            if p.grad is not None:
                grad_norms.append(float(torch.linalg.vector_norm(p.grad.detach().float()).item()))
        g_rms = math.sqrt(sum(x * x for x in grad_norms) / max(len(grad_norms), 1))
        k_global = torch.zeros(self.pspec.r, device=dev, dtype=torch.float32)
        k_global[0] = math.tanh(0.25 * math.log(max(g_rms, 1e-12)))
        k_global[1] = math.tanh(self._last_lr_mult - 1.0)
        k_global[2] = 1.0
        k_global = normalize_key(k_global)

        # Differentiable trial parameters using current pre-step direction stored on params via p.grad
        with torch.enable_grad():
            p_var = self.policy_p.detach().clone().requires_grad_(True)
            ctrl, ctrl_info = policy_controls(
                p_var, k_global, self.pspec, base_lr=1.0, s_scale=1.0, allow_q=False, allow_lr=True
            )
            lr_mult_var = ctrl_info["lr_mult"]

            # Construct differentiable functional parameter dict: theta_trial = theta - lr * lr_mult(p) * step_dir
            trial_params: Dict[str, torch.Tensor] = {}
            group0 = self.param_groups[0]
            base_lr = float(group0["lr"])
            for name, param in model.named_parameters():
                if not param.requires_grad or param.grad is None:
                    trial_params[name] = param.detach()
                    continue
                st = self.state.get(param, {})
                g = param.grad.detach().float()
                if "v1" in st:
                    b1 = float(group0["betas"][0])
                    t = max(int(st.get("step", 1)), 1)
                    v1 = st["v1"]
                    if group0["rms_norm_mode"] == "coord" and "v2" in st:
                        bc1 = 1.0 - (b1 ** t)
                        bc2 = 1.0 - (float(group0["betas"][1]) ** t)
                        d_dir = (b1 * v1 + (1.0 - b1) * g) / bc1 if group0["nesterov"] else (v1 / bc1)
                        denom = (st["v2"] / bc2).sqrt().add(float(group0["eps_rms"]))
                        step_dir = (d_dir / denom).to(param.dtype)
                    else:
                        step_dir = v1.to(param.dtype)
                else:
                    step_dir = g.to(param.dtype)
                trial_params[name] = param.detach() - (base_lr * lr_mult_var.to(param.dtype)) * step_dir

            probe_loss = probe_loss_fn(trial_params)
            reg = 0.5 * 1e-3 * torch.sum((p_var - self.policy_p_ref) ** 2)
            J = probe_loss + reg
            h = torch.autograd.grad(J, p_var, create_graph=False)[0].detach()

        self.total_extra_grad_evals += 1
        if not (torch.isfinite(J) and torch.isfinite(h).all()):
            return {"meta_applied": 0.0, "J": float("nan"), "lr_mult": self._last_lr_mult}

        # Shared-cell self-update on `self.policy_p` (ZERO hidden Adam/SGD!)
        with torch.no_grad():
            k_meta = _weyl_spectral_key(h, meta_spec, r_key=self.pspec.r)
            s_meta = max(float(torch.sqrt((self.policy_p * self.policy_p).mean()).item()), 1e-2)
            ctrl_meta, _ = policy_controls(
                self.policy_p, k_meta, self.pspec, base_lr=self.meta_lr, s_scale=s_meta,
                allow_q=False, allow_lr=False, allow_beta=False, base_beta=0.5,
            )
            p_cand, v_meta_next = update_cell_with_momentum(
                self.policy_p, h, self.policy_v_meta, ctrl_meta, spec=meta_spec
            )
            if torch.isfinite(p_cand).all():
                self.policy_p, dp_norm = bound_policy_update(self.policy_p, p_cand, max_step_norm=0.2, max_p_norm=5.0)
                self.policy_v_meta = v_meta_next
                self._last_lr_mult = float(ctrl_info["lr_mult"].detach().item())
                self.meta_updates_done += 1
                return {"meta_applied": 1.0, "J": float(J.item()), "lr_mult": self._last_lr_mult, "dp_norm": dp_norm}
        return {"meta_applied": 0.0, "J": float(J.item()), "lr_mult": self._last_lr_mult}

    def memory_summary(self) -> Dict[str, float]:
        """Honest persistent optimizer state byte accounting (Section 10)."""
        n_params = 0
        state_bytes = 0
        weyl_gda_bytes = 0
        for group in self.param_groups:
            for p in group["params"]:
                n_params += p.numel()
                st = self.state.get(p, {})
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        b = v.numel() * v.element_size()
                        state_bytes += b
                        if k in ("c_fast", "S"):
                            weyl_gda_bytes += b
        if self.policy_p is not None:
            for t in (self.policy_p, self.policy_p_ref, self.policy_v_meta):
                if t is not None:
                    b = t.numel() * t.element_size()
                    state_bytes += b
                    weyl_gda_bytes += b
        return {
            "model_params": float(n_params),
            "optimizer_state_mb": state_bytes / (1024.0 * 1024.0),
            "weyl_gda_state_mb": weyl_gda_bytes / (1024.0 * 1024.0),
            "bytes_per_param": state_bytes / max(n_params, 1),
        }

    def state_dict(self) -> Dict[str, Any]:
        sd = super().state_dict()
        # Deep-clone all state tensors so in-memory checkpoints never alias live buffers!
        sd["state"] = {
            k: {sk: (sv.detach().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
            for k, v in sd["state"].items()
        }
        sd["rgoa_meta"] = {
            "global_step": self.global_step,
            "secant_updates_done": self.secant_updates_done,
            "secant_tensors_accepted": self.secant_tensors_accepted,
            "meta_updates_done": self.meta_updates_done,
            "total_extra_grad_evals": self.total_extra_grad_evals,
            "last_lr_mult": self._last_lr_mult,
            "policy_p": None if self.policy_p is None else self.policy_p.detach().clone(),
            "policy_p_ref": None if self.policy_p_ref is None else self.policy_p_ref.detach().clone(),
            "policy_v_meta": None if self.policy_v_meta is None else self.policy_v_meta.detach().clone(),
        }
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        meta = state_dict.get("rgoa_meta", None)
        sd_clean = {
            k: (
                {sk: {tk: (tv.detach().clone() if isinstance(tv, torch.Tensor) else tv) for tk, tv in sv.items()} for sk, sv in v.items()}
                if k == "state"
                else v
            )
            for k, v in state_dict.items()
            if k != "rgoa_meta"
        }
        super().load_state_dict(sd_clean)
        if meta is not None:
            self.global_step = int(meta["global_step"])
            self.secant_updates_done = int(meta["secant_updates_done"])
            self.secant_tensors_accepted = int(meta["secant_tensors_accepted"])
            self.meta_updates_done = int(meta["meta_updates_done"])
            self.total_extra_grad_evals = int(meta["total_extra_grad_evals"])
            self._last_lr_mult = float(meta["last_lr_mult"])
            if meta["policy_p"] is not None:
                self.policy_p = meta["policy_p"].detach().clone()
                self.policy_p_ref = meta["policy_p_ref"].detach().clone()
                self.policy_v_meta = meta["policy_v_meta"].detach().clone()
