"""Construction A (Phi_q) differentiable PyTorch primitives.

Implements the canonical continuous hyperoperation generator from
D:/Math/operator_theory (Construction A):

    Phi_q(x) = (1 - q) * x + q * ln(x),      x > 0,  q in (0, 1)
    Phi_q^{-1}(s) = (1 / alpha) * W_0(alpha * exp(s / q)),  alpha = (1 - q) / q

Solving in log-carrier coordinates u = ln(y) converts Phi_q(y) = s into:

    g(u) = (1 - q) * exp(u) + q * u - s = 0

which is strictly increasing and strictly convex on all of R. Three vectorized
Halley iterations from a piecewise asymptotic guess reach float64 machine
precision with zero overflow/underflow. Backward uses exact implicit
differentiation without backpropagating through the Halley loop.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_kernels import (
    HAS_TRITON,
    can_use_triton_phiq_inv,
    triton_phiq_inv_log,
    triton_phiq_lut,
)


_Q_EPS = 1e-5


def _clamp_q(q: torch.Tensor) -> torch.Tensor:
    return q.clamp(_Q_EPS, 1.0 - _Q_EPS)


def _solve_u_halley(s: torch.Tensor, q: torch.Tensor, iters: int | None = None) -> torch.Tensor:
    """Solve (1 - q) * exp(u) + q * u = s for u = ln(Phi_q^{-1}(s)).

    Computes internally in float32 (or float64 if input is float64) so bf16/fp16
    tensors remain numerically exact and overflow-free. Uses 2 Halley steps in
    float32/bf16 (already hits fp32 precision) and 4 steps in float64.
    """
    orig_dtype = s.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    if iters is None:
        iters = 4 if work_dtype == torch.float64 else 2
    s_w = s.to(work_dtype)
    q_w = _clamp_q(q.to(work_dtype))
    one_m_q = 1.0 - q_w

    # Universal overflow-free initial guess via Lambert W asymptotics:
    # u* = s/q - W_0(exp(ell)), where ell = ln((1-q)/q) + s/q.
    log_alpha = torch.log(one_m_q) - torch.log(q_w)
    s_over_q = s_w / q_w
    ell = log_alpha + s_over_q

    # For ell <= 0: W_0(e^ell) ~ sigmoid(ell)  =>  u0 = s/q - sigmoid(ell)
    # For ell >  0: W_0(e^ell) ~ ell - ln(1 + ell)  =>  u0 = ln(1 + ell) - ln(alpha)
    u_low = s_over_q - torch.sigmoid(ell.clamp(min=-80.0, max=0.0))
    u_high = torch.log1p(ell.clamp(min=0.0)) - log_alpha
    u = torch.where(ell <= 0.0, u_low, u_high)

    # Guard against exp overflow on extreme s; exp(u) only grows linearly with s.
    max_u = 700.0 if work_dtype == torch.float64 else 85.0
    for _ in range(iters):
        t = one_m_q * torch.exp(u.clamp(max=max_u))
        g = t + q_w * u - s_w
        gp = t + q_w
        # Scale-free Halley step: g / (gp - 0.5 * g * (t / gp)), avoiding gp^2 overflow
        ratio = t / gp  # strictly in [0, 1]
        denom = (gp - 0.5 * g * ratio).clamp(min=1e-30)
        u = u - g / denom

    return u.to(orig_dtype)


class _PhiQInvLogFn(torch.autograd.Function):
    """u = ln(Phi_q^{-1}(s)) with exact implicit-differentiation backward."""

    @staticmethod
    def forward(ctx, s: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        s_b, q_b = torch.broadcast_tensors(s, q)
        u = _solve_u_halley(s_b, q_b)
        ctx.save_for_backward(u, q_b)
        ctx.s_shape = s.shape
        ctx.q_shape = q.shape
        return u

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor):
        u, q = ctx.saved_tensors
        orig_dtype = grad_u.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        u_w = u.to(work_dtype)
        q_w = _clamp_q(q.to(work_dtype))
        g_w = grad_u.to(work_dtype)

        max_u = 700.0 if work_dtype == torch.float64 else 85.0
        exp_u = torch.exp(u_w.clamp(max=max_u))
        denom = (1.0 - q_w) * exp_u + q_w  # strictly > 0

        grad_s = None
        grad_q = None

        if ctx.needs_input_grad[0]:
            gs = g_w / denom
            grad_s = _unbroadcast(gs, ctx.s_shape).to(orig_dtype)

        if ctx.needs_input_grad[1]:
            gq = g_w * (exp_u - u_w) / denom
            grad_q = _unbroadcast(gq, ctx.q_shape).to(orig_dtype)

        return grad_s, grad_q


def _unbroadcast(tensor: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """Sum out broadcasted dimensions to match target_shape."""
    if tensor.shape == target_shape:
        return tensor
    while tensor.ndim > len(target_shape):
        tensor = tensor.sum(dim=0)
    for dim, size in enumerate(target_shape):
        if size == 1 and tensor.shape[dim] != 1:
            tensor = tensor.sum(dim=dim, keepdim=True)
    return tensor


def phi_q(x: torch.Tensor, q: torch.Tensor | float) -> torch.Tensor:
    """Forward generator Phi_q(x) = (1 - q) * x + q * ln(x) for x > 0."""
    q_t = torch.as_tensor(q, dtype=x.dtype, device=x.device)
    q_t = _clamp_q(q_t)
    x_pos = x.clamp(min=1e-30)
    return (1.0 - q_t) * x_pos + q_t * torch.log(x_pos)


def phi_q_inv_log(s: torch.Tensor, q: torch.Tensor | float) -> torch.Tensor:
    """Log-carrier inverse u = ln(Phi_q^{-1}(s)), finite on all of R."""
    q_t = torch.as_tensor(q, dtype=s.dtype, device=s.device)
    if can_use_triton_phiq_inv(s, q_t):
        return triton_phiq_inv_log(s, q_t)
    return _PhiQInvLogFn.apply(s, q_t)


def phi_q_inv(s: torch.Tensor, q: torch.Tensor | float) -> torch.Tensor:
    """Carrier inverse y = Phi_q^{-1}(s) = exp(u) > 0."""
    return torch.exp(phi_q_inv_log(s, q))


def moving_identity(q: torch.Tensor | float) -> torch.Tensor:
    """Neutral element e_q = Phi_q^{-1}(0) in (0, 1) of A_q."""
    q_t = torch.as_tensor(q, dtype=torch.float32) if not isinstance(q, torch.Tensor) else q
    zeros = torch.zeros_like(q_t)
    return phi_q_inv(zeros, q_t)


def a_q(a: torch.Tensor, b: torch.Tensor, q: torch.Tensor | float) -> torch.Tensor:
    """Strip-1 operation A_q(a, b) = Phi_q^{-1}(Phi_q(a) + Phi_q(b)).

    Interpolates addition (q -> 0) to multiplication (q -> 1) on (0, inf).
    """
    return phi_q_inv(phi_q(a, q) + phi_q(b, q), q)


def m_q(a: torch.Tensor, b: torch.Tensor, q: torch.Tensor | float) -> torch.Tensor:
    """Strip-2 operation M_q(a, b) = Phi_q^{-1}(b * Phi_q(a)).

    Interpolates multiplication (q -> 0) to exponentiation (q -> 1).
    First slot a > 0 (carrier), second slot b in R (scalar).
    """
    return phi_q_inv(b * phi_q(a, q), q)


def rank_transition(
    s: torch.Tensor, q_in: torch.Tensor | float, q_out: torch.Tensor | float
) -> torch.Tensor:
    """Coordinate-change activation h_{q_in -> q_out}(s) = Phi_{q_out}(Phi_{q_in}^{-1}(s)).

    Computed via u = phi_q_inv_log(s, q_in) so it never underflows for s << 0.
    Smooth, bijective, globally Lipschitz PReLU-like nonlinearity with exact
    asymptotic slopes:
        s -> -inf:  q_out / q_in
        s -> +inf:  (1 - q_out) / (1 - q_in)
    Reduces to the exact identity when q_in == q_out.
    """
    q_in_t = torch.as_tensor(q_in, dtype=s.dtype, device=s.device)
    q_out_t = _clamp_q(torch.as_tensor(q_out, dtype=s.dtype, device=s.device))
    u = phi_q_inv_log(s, q_in_t)
    max_u = 700.0 if s.dtype == torch.float64 else 85.0
    return (1.0 - q_out_t) * torch.exp(u.clamp(max=max_u)) + q_out_t * u


def deformed_fold_window(
    x_pos: torch.Tensor,
    weights: torch.Tensor,
    q: torch.Tensor | float,
) -> torch.Tensor:
    """Causal local deformed-fold over a short window (e.g. 8-16 tokens).

    Given positive activations x_pos of shape [B, T, D] and causal depthwise
    kernel weights of shape [D, 1, W], computes:

        y_t = Phi_q^{-1}( sum_{k=0}^{W-1} w_k * Phi_q(x_{t-k}) )

    At q -> 0 this is a causal depthwise convolution (additive local smoothing).
    At q -> 1 this is a weighted geometric product over the local window.
    """
    B, T, D = x_pos.shape
    W = weights.shape[-1]
    z = phi_q(x_pos, q)  # [B, T, D]
    z_ct = z.transpose(1, 2)  # [B, D, T]
    # Causal left padding with 0 in Phi_q-space (= moving identity e_q in carrier space!)
    z_pad = F.pad(z_ct, (W - 1, 0), value=0.0)
    z_conv = F.conv1d(z_pad, weights, groups=D).transpose(1, 2)  # [B, T, D]
    return phi_q_inv(z_conv, q)


class PhiQRankTransition(nn.Module):
    """Learnable (or frozen) per-channel rank-transition activation h_{q_in -> q_out}(s).

    Supports optional visit-count modulation so re-entering a block shifts
    the algebraic rank (and hence the activation curvature) with O(D) params.
    """

    def __init__(
        self,
        dim: int,
        init_q_in: float = 0.65,
        init_q_out: float = 0.35,
        per_channel: bool = True,
        max_visits: int = 1,
        frozen: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.per_channel = per_channel
        self.max_visits = max_visits
        self.frozen = frozen

        shape = (max_visits, dim) if (per_channel and not frozen) else (max_visits, 1)
        logit_in = torch.logit(torch.tensor(init_q_in, dtype=torch.float32))
        logit_out = torch.logit(torch.tensor(init_q_out, dtype=torch.float32))
        if frozen:
            self.register_buffer("q_in_logits", torch.full(shape, float(logit_in)))
            self.register_buffer("q_out_logits", torch.full(shape, float(logit_out)))
        else:
            self.q_in_logits = nn.Parameter(torch.full(shape, float(logit_in)))
            self.q_out_logits = nn.Parameter(torch.full(shape, float(logit_out)))

    def get_ranks(self, visit_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        v = min(visit_idx, self.max_visits - 1)
        q_in = torch.sigmoid(self.q_in_logits[v]) * 0.98 + 0.01
        q_out = torch.sigmoid(self.q_out_logits[v]) * 0.98 + 0.01
        return q_in, q_out

    def forward(self, s: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        q_in, q_out = self.get_ranks(visit_idx)
        return rank_transition(s, q_in, q_out)


class _PhiQLUTFn(torch.autograd.Function):
    """Fast piecewise-linear GPU LUT for fixed h_{q_in -> q_out}(s) with exact
    analytic tails and precomputed exact derivative table (zero Halley steps!).
    """

    @staticmethod
    def forward(
        ctx,
        s: torch.Tensor,
        y_table: torch.Tensor,
        dy_table: torch.Tensor,
        s_min: float,
        s_max: float,
        inv_step: float,
        slope_neg: float,
        slope_pos: float,
        y_left: float,
        y_right: float,
    ) -> torch.Tensor:
        n_bins = y_table.shape[0] - 1
        s_f = s.float()
        pos = (s_f - s_min) * inv_step
        pos_c = pos.clamp(0.0, float(n_bins) - 1e-3)
        idx = pos_c.to(torch.int64).clamp(0, n_bins - 1)
        frac = (pos_c - idx.to(torch.float32)).clamp(0.0, 1.0)

        y0 = y_table[idx]
        y1 = y_table[idx + 1]
        y_mid = y0 + frac * (y1 - y0)

        # Exact linear tails outside [s_min, s_max]
        y_lo = y_left + slope_neg * (s_f - s_min)
        y_hi = y_right + slope_pos * (s_f - s_max)
        y = torch.where(s_f < s_min, y_lo, torch.where(s_f > s_max, y_hi, y_mid))

        ctx.save_for_backward(s_f, idx, frac, dy_table)
        ctx.s_min = s_min
        ctx.s_max = s_max
        ctx.slope_neg = slope_neg
        ctx.slope_pos = slope_pos
        return y.to(s.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s_f, idx, frac, dy_table = ctx.saved_tensors
        dy0 = dy_table[idx]
        dy1 = dy_table[idx + 1]
        dy_mid = dy0 + frac * (dy1 - dy0)
        dy = torch.where(
            s_f < ctx.s_min,
            torch.full_like(dy_mid, ctx.slope_neg),
            torch.where(s_f > ctx.s_max, torch.full_like(dy_mid, ctx.slope_pos), dy_mid),
        )
        grad_s = (grad_out.float() * dy).to(grad_out.dtype)
        return (grad_s,) + (None,) * 9


class PhiQLUTTransition(nn.Module):
    """Frozen 1024-entry L1-cached GPU lookup table for h_{q_in -> q_out}(s).

    Matches exact float64 Construction A `rank_transition` to < 1e-5 across
    [-12, 24] with exact analytic tails outside and zero Halley iterations at
    runtime (Baseline control 2b + runtime speedup!).
    """

    def __init__(
        self,
        q_in: float = 0.65,
        q_out: float = 0.35,
        s_min: float = -12.0,
        s_max: float = 24.0,
        n_points: int = 1025,
    ) -> None:
        super().__init__()
        self.q_in = q_in
        self.q_out = q_out
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.inv_step = float(n_points - 1) / (self.s_max - self.s_min)
        self.slope_neg = float(q_out / q_in)
        self.slope_pos = float((1.0 - q_out) / (1.0 - q_in))

        with torch.no_grad():
            grid = torch.linspace(s_min, s_max, n_points, dtype=torch.float64)
            u = phi_q_inv_log(grid, q_in)
            y_carr = torch.exp(u.clamp(max=700.0))
            y_vals = (1.0 - q_out) * y_carr + q_out * u
            # Exact analytic derivative: ((1-q_out)*y + q_out) / ((1-q_in)*y + q_in)
            dy_vals = ((1.0 - q_out) * y_carr + q_out) / ((1.0 - q_in) * y_carr + q_in)

        self.register_buffer("y_table", y_vals.float())
        self.register_buffer("dy_table", dy_vals.float())
        self.y_left = float(y_vals[0].item())
        self.y_right = float(y_vals[-1].item())

    def forward(self, s: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        if HAS_TRITON and s.is_cuda and s.dtype != torch.float64:
            return triton_phiq_lut(
                s,
                self.y_table,
                self.dy_table,
                self.s_min,
                self.s_max,
                self.inv_step,
                self.slope_neg,
                self.slope_pos,
                self.y_left,
                self.y_right,
            )
        return _PhiQLUTFn.apply(
            s,
            self.y_table,
            self.dy_table,
            self.s_min,
            self.s_max,
            self.inv_step,
            self.slope_neg,
            self.slope_pos,
            self.y_left,
            self.y_right,
        )
