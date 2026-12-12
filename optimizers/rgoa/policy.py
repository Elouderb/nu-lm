"""Bounded Linear Policy / Controller for RGOA/GAMD Self-Application (Section 5.1).

A single flat parameter vector `p in R^{d_p}` parameterizes a smooth, strictly bounded
linear controller mapping context `k in R^r`, associative recall `c_mem in R^K`, and
optional local secant `c_sec in R^K` into admissible cell controls `(c, q, lr_eff)`:

    c_raw  = W_k @ k + b_c + gate_mem * c_mem + gate_sec * c_sec
    c      = delta * c_raw / (1 + sum_j sqrt(c_raw_j^2 + tau^2))     # C^inf smooth, ||c||_1 < delta!
    q      = q_max * sigmoid(dot(w_q, k) + b_q)                      # strictly in (0, q_max)
    lr_eff = base_lr * exp(lr_log_bound * tanh(dot(w_lr, k) + b_lr)) # strictly bounded positive step

Dimension compatibility for self-application:
  The EXACT SAME `policy_controls(p, k, c_mem, c_sec, ...)` function generates controls both
  for model parameters `theta in R^{d_model}` (using `model_spec`) AND for the controller's
  own parameter vector `p in R^{d_p}` (using a compatible `meta_spec` with the same K Weyl terms,
  with `p` padded cleanly to a multiple of `meta_block_size` if desired — or tail-masked by `apply_B`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .cell import CellControls
from .equilibrium import EquilibriumConfig, bound_contractive_matrix, solve_equilibrium


@dataclass(frozen=True)
class PolicySpec:
    """Layout & smooth bound specification for the flat controller vector `p`."""

    K: int                              # operator dictionary size (shared between model & meta!)
    r: int                              # context key dimension
    delta: float = 0.8                  # strict L1 bound on Weyl coefficients ||c||_1 < delta
    q_max: float = 0.85                 # strict mirror curvature bound q in (0, q_max)
    eps: float = 1e-4                   # SPD floor in B(c)
    lr_log_bound: float = math.log(3.0) # lr multiplier strictly in [1/3, 3]
    learn_q: bool = True                # allow meta-learning mirror curvature q
    learn_lr: bool = True               # allow meta-learning bounded step multiplier
    learn_beta: bool = False            # allow meta-learning bounded momentum beta in (0, beta_max)
    beta_max: float = 0.95              # strict upper bound on momentum beta < 1
    nesterov: bool = False              # use Nesterov lookahead in momentum cell
    use_secant_gate: bool = True        # include learned scalar gate on local c_sec
    use_mem_gate: bool = True           # include learned scalar gate on GDA recall c_mem
    soft_l1_tau: float = 1e-4           # C^inf smoothing constant for smooth L1 ball map
    mirror_kind: str = "asinh"          # "asinh" | "log1p"
    cell_variant: str = "v1"            # "v1" | "exact"
    pad_to_multiple: int = 16           # pad d_p to an even block multiple for clean meta Weyl tiling
    refine_mode: str = "none"           # "none" | "direct_matched" | "equilibrium"
    eq_cfg: Optional[EquilibriumConfig] = None

    @property
    def raw_dim(self) -> int:
        # W_k: [K, r], b_c: [K], gate_mem: [1], gate_sec: [1], w_q: [r], b_q: [1], w_lr: [r], b_lr: [1], w_beta: [r], b_beta: [1], R_raw: [K, K]
        n = self.K * self.r + self.K
        if self.use_mem_gate:
            n += 1
        if self.use_secant_gate:
            n += 1
        if self.learn_q:
            n += self.r + 1
        if self.learn_lr:
            n += self.r + 1
        if self.learn_beta:
            n += self.r + 1
        if self.refine_mode in ("direct_matched", "equilibrium"):
            n += self.K * self.K
        return n

    @property
    def dim(self) -> int:
        m = max(int(self.pad_to_multiple), 1)
        return ((self.raw_dim + m - 1) // m) * m


def init_policy_vector(
    pspec: PolicySpec,
    init_q_logit: float = -3.0,
    init_mem_logit: float = 0.0,
    init_sec_logit: float = 0.0,
    init_lr_bias: float = 0.0,
    init_beta_logit: float = 1.5,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create a clean, well-scaled initial policy vector `p0` near Euclidean/identity controls.

    At `p0`:
      - W_k = 0, b_c = 0 (starts with zero spurious Weyl bias)
      - gate_mem = sigmoid(init_mem_logit), gate_sec = sigmoid(init_sec_logit)
      - q = q_max * sigmoid(init_q_logit) (~0.04 at -3.0, smoothly differentiable!)
      - lr_mult = exp(lr_log_bound * tanh(init_lr_bias)) (= 1.0 at 0.0)
      - beta = beta_max * sigmoid(init_beta_logit) (~0.78 at +1.5 when learn_beta=True)
    """
    dev = device if device is not None else torch.device("cpu")
    p = torch.zeros(pspec.dim, device=dev, dtype=dtype)
    idx = pspec.K * pspec.r + pspec.K
    if pspec.use_mem_gate:
        p[idx] = init_mem_logit
        idx += 1
    if pspec.use_secant_gate:
        p[idx] = init_sec_logit
        idx += 1
    if pspec.learn_q:
        idx += pspec.r
        p[idx] = init_q_logit
        idx += 1
    if pspec.learn_lr:
        idx += pspec.r
        p[idx] = init_lr_bias
        idx += 1
    if pspec.learn_beta:
        idx += pspec.r
        p[idx] = init_beta_logit
        idx += 1
    return p


def unpack_policy(p: torch.Tensor, pspec: PolicySpec) -> Dict[str, Optional[torch.Tensor]]:
    """Slice flat controller vector `p` into differentiable views (zero copies, pure autograd)."""
    if p.ndim != 1 or p.shape[0] != pspec.dim:
        raise ValueError(f"Expected 1D policy vector of length {pspec.dim}, got {tuple(p.shape)}")
    idx = 0
    W_k = p[idx : idx + pspec.K * pspec.r].view(pspec.K, pspec.r)
    idx += pspec.K * pspec.r
    b_c = p[idx : idx + pspec.K]
    idx += pspec.K

    gate_mem_logit: Optional[torch.Tensor] = None
    if pspec.use_mem_gate:
        gate_mem_logit = p[idx]
        idx += 1

    gate_sec_logit: Optional[torch.Tensor] = None
    if pspec.use_secant_gate:
        gate_sec_logit = p[idx]
        idx += 1

    w_q: Optional[torch.Tensor] = None
    b_q: Optional[torch.Tensor] = None
    if pspec.learn_q:
        w_q = p[idx : idx + pspec.r]
        idx += pspec.r
        b_q = p[idx]
        idx += 1

    w_lr: Optional[torch.Tensor] = None
    b_lr: Optional[torch.Tensor] = None
    if pspec.learn_lr:
        w_lr = p[idx : idx + pspec.r]
        idx += pspec.r
        b_lr = p[idx]
        idx += 1

    w_beta: Optional[torch.Tensor] = None
    b_beta: Optional[torch.Tensor] = None
    if pspec.learn_beta:
        w_beta = p[idx : idx + pspec.r]
        idx += pspec.r
        b_beta = p[idx]
        idx += 1

    R_raw: Optional[torch.Tensor] = None
    if pspec.refine_mode in ("direct_matched", "equilibrium"):
        R_raw = p[idx : idx + pspec.K * pspec.K].view(pspec.K, pspec.K)
        idx += pspec.K * pspec.K

    return {
        "W_k": W_k,
        "b_c": b_c,
        "gate_mem_logit": gate_mem_logit,
        "gate_sec_logit": gate_sec_logit,
        "w_q": w_q,
        "b_q": b_q,
        "w_lr": w_lr,
        "b_lr": b_lr,
        "w_beta": w_beta,
        "b_beta": b_beta,
        "R_raw": R_raw,
    }


def smooth_l1_ball_map(v: torch.Tensor, delta: float, tau: float = 1e-4) -> torch.Tensor:
    """C^inf-smooth diffeomorphism mapping R^K strictly into the open L1 ball {c : ||c||_1 < delta}.

    Formula: c = delta * v / (1 + sum_j sqrt(v_j^2 + tau^2)).
    Guarantees ||c||_1 < delta everywhere, exact c(0) = 0, and smooth nonzero Jacobian at 0.
    """
    if delta <= 0.0:
        return torch.zeros_like(v)
    soft_l1 = torch.sqrt(v * v + tau * tau).sum(dim=-1, keepdim=True)
    return (delta / (1.0 + soft_l1)) * v


def policy_controls(
    p: torch.Tensor,
    k: torch.Tensor,
    pspec: PolicySpec,
    base_lr: float,
    s_scale: float | torch.Tensor = 1.0,
    c_mem: Optional[torch.Tensor] = None,
    c_sec: Optional[torch.Tensor] = None,
    allow_q: bool = True,
    allow_lr: bool = True,
    allow_beta: bool = True,
    base_beta: float = 0.0,
) -> Tuple[CellControls, Dict[str, torch.Tensor]]:
    """Differentiable bounded mapping (p, k, c_mem, c_sec) -> (CellControls, diagnostics).

    Used identically for BOTH the model parameter update AND the policy's own self-update!
    """
    parts = unpack_policy(p, pspec)
    k_t = k.to(device=p.device, dtype=p.dtype)

    W_k = parts["W_k"]
    b_c = parts["b_c"]
    assert W_k is not None and b_c is not None

    c_raw = torch.matmul(W_k, k_t) + b_c

    gate_mem = torch.zeros((), device=p.device, dtype=p.dtype)
    if parts["gate_mem_logit"] is not None:
        gate_mem = torch.sigmoid(parts["gate_mem_logit"])
        if c_mem is not None:
            c_raw = c_raw + (2.0 * gate_mem) * c_mem.to(device=p.device, dtype=p.dtype)

    gate_sec = torch.zeros((), device=p.device, dtype=p.dtype)
    if parts["gate_sec_logit"] is not None:
        gate_sec = torch.sigmoid(parts["gate_sec_logit"])
        if c_sec is not None:
            c_raw = c_raw + (2.0 * gate_sec) * c_sec.to(device=p.device, dtype=p.dtype)

    eq_iters = 0
    eq_res = 0.0
    if pspec.refine_mode == "direct_matched" and parts["R_raw"] is not None:
        r_b = pspec.eq_cfg.r_bound if pspec.eq_cfg is not None else 0.6
        R_mat = bound_contractive_matrix(parts["R_raw"], r_bound=r_b)
        c_raw = c_raw + torch.matmul(R_mat, torch.tanh(c_raw))
    elif pspec.refine_mode == "equilibrium" and parts["R_raw"] is not None:
        eq_cfg = pspec.eq_cfg if pspec.eq_cfg is not None else EquilibriumConfig()
        R_mat = bound_contractive_matrix(parts["R_raw"], r_bound=eq_cfg.r_bound)
        c_raw, eq_diag = solve_equilibrium(c_raw, R_mat, eq_cfg)
        eq_iters = eq_diag.iters
        eq_res = eq_diag.rel_residual

    c = smooth_l1_ball_map(c_raw, delta=pspec.delta, tau=pspec.soft_l1_tau)

    if pspec.learn_q and allow_q and parts["w_q"] is not None and parts["b_q"] is not None:
        q_raw = torch.dot(parts["w_q"], k_t) + parts["b_q"]
        q = pspec.q_max * torch.sigmoid(q_raw)
    else:
        q = torch.zeros((), device=p.device, dtype=p.dtype)

    if pspec.learn_lr and allow_lr and parts["w_lr"] is not None and parts["b_lr"] is not None:
        lr_raw = torch.dot(parts["w_lr"], k_t) + parts["b_lr"]
        lr_mult = torch.exp(pspec.lr_log_bound * torch.tanh(lr_raw))
    else:
        lr_mult = torch.ones((), device=p.device, dtype=p.dtype)

    if pspec.learn_beta and allow_beta and parts["w_beta"] is not None and parts["b_beta"] is not None:
        beta_raw = torch.dot(parts["w_beta"], k_t) + parts["b_beta"]
        beta = pspec.beta_max * torch.sigmoid(beta_raw)
    else:
        beta = torch.tensor(float(base_beta), device=p.device, dtype=p.dtype)

    lr_eff = base_lr * lr_mult

    ctrl = CellControls(
        lr=lr_eff,
        c=c,
        q=q,
        s=s_scale,
        eps=pspec.eps,
        delta=pspec.delta,
        q_max=pspec.q_max,
        mirror_kind=pspec.mirror_kind,
        variant=pspec.cell_variant,
        beta=beta,
        nesterov=pspec.nesterov,
    )
    info = {
        "c": c,
        "q": q,
        "lr_mult": lr_mult,
        "lr_eff": lr_eff,
        "beta": beta,
        "gate_mem": gate_mem,
        "gate_sec": gate_sec,
        "eq_iters": torch.tensor(float(eq_iters), device=p.device, dtype=p.dtype),
        "eq_res": torch.tensor(float(eq_res), device=p.device, dtype=p.dtype),
    }
    return ctrl, info


def bound_policy_update(
    p_old: torch.Tensor,
    p_cand: torch.Tensor,
    max_step_norm: float = 0.25,
    max_p_norm: float = 10.0,
) -> Tuple[torch.Tensor, float]:
    """Trust-region displacement clamp + norm bound on policy self-update (Section 5.1)."""
    dp = p_cand - p_old
    dp_norm = float(torch.linalg.vector_norm(dp).item())
    if max_step_norm > 0.0 and dp_norm > max_step_norm:
        dp = dp * (max_step_norm / dp_norm)
        dp_norm = max_step_norm
    p_next = p_old + dp
    p_norm = float(torch.linalg.vector_norm(p_next).item())
    if max_p_norm > 0.0 and p_norm > max_p_norm:
        p_next = p_next * (max_p_norm / p_norm)
    return p_next, dp_norm
