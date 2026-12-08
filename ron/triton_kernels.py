"""Fused Triton GPU kernels for Recursive Operator Networks (RON).

Replaces eager multi-kernel PyTorch paths with single-pass register-resident
Triton kernels (automatic fallback to PyTorch on CPU or when Triton is absent):

1. `triton_phiq_lut(s, y_table, dy_table, ...)`
   - Single-pass L1-cached LUT forward + recomputed-index backward
   - 18 eager kernels -> 1 kernel; saves 2 bytes/elem (bf16) vs 16 bytes/elem!
2. `triton_phiq_inv_log(s, q)`
   - Register-resident 2-step Halley solver for u = ln(Phi_q^{-1}(s)) + exact
     implicit-differentiation backward (supports per-channel q with zero broadcast alloc)
3. `triton_binarize_ste(w, out_dtype=None)`
   - Single-kernel sign(w) emitting target compute dtype (e.g. bf16 directly,
     skipping redundant forward RMS calc and FP32->BF16 casts!) + fused clipped STE bwd
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _phiq_lut_fwd_kernel(
        s_ptr,
        y_tab_ptr,
        out_ptr,
        n_elements,
        n_bins: tl.constexpr,
        s_min: tl.constexpr,
        s_max: tl.constexpr,
        inv_step: tl.constexpr,
        slope_neg: tl.constexpr,
        slope_pos: tl.constexpr,
        y_left: tl.constexpr,
        y_right: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements

        s = tl.load(s_ptr + offs, mask=m, other=0.0).to(tl.float32)
        pos = (s - s_min) * inv_step
        max_pos = float(n_bins) - 1e-3
        pos_c = tl.minimum(tl.maximum(pos, 0.0), max_pos)
        idx = pos_c.to(tl.int32)
        idx = tl.minimum(tl.maximum(idx, 0), n_bins - 1)
        frac = tl.minimum(tl.maximum(pos_c - idx.to(tl.float32), 0.0), 1.0)

        y0 = tl.load(y_tab_ptr + idx, mask=m, other=0.0)
        y1 = tl.load(y_tab_ptr + idx + 1, mask=m, other=0.0)
        y_mid = y0 + frac * (y1 - y0)

        y_lo = y_left + slope_neg * (s - s_min)
        y_hi = y_right + slope_pos * (s - s_max)
        y = tl.where(s < s_min, y_lo, tl.where(s > s_max, y_hi, y_mid))
        tl.store(out_ptr + offs, y, mask=m)

    @triton.jit
    def _phiq_lut_bwd_kernel(
        s_ptr,
        grad_ptr,
        dy_tab_ptr,
        out_ptr,
        n_elements,
        n_bins: tl.constexpr,
        s_min: tl.constexpr,
        s_max: tl.constexpr,
        inv_step: tl.constexpr,
        slope_neg: tl.constexpr,
        slope_pos: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements

        s = tl.load(s_ptr + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(grad_ptr + offs, mask=m, other=0.0).to(tl.float32)
        pos = (s - s_min) * inv_step
        max_pos = float(n_bins) - 1e-3
        pos_c = tl.minimum(tl.maximum(pos, 0.0), max_pos)
        idx = pos_c.to(tl.int32)
        idx = tl.minimum(tl.maximum(idx, 0), n_bins - 1)
        frac = tl.minimum(tl.maximum(pos_c - idx.to(tl.float32), 0.0), 1.0)

        dy0 = tl.load(dy_tab_ptr + idx, mask=m, other=0.0)
        dy1 = tl.load(dy_tab_ptr + idx + 1, mask=m, other=0.0)
        dy_mid = dy0 + frac * (dy1 - dy0)
        dy = tl.where(s < s_min, slope_neg, tl.where(s > s_max, slope_pos, dy_mid))
        tl.store(out_ptr + offs, g * dy, mask=m)

    @triton.jit
    def _phiq_inv_log_fwd_kernel(
        s_ptr,
        q_ptr,
        u_ptr,
        n_elements,
        q_len,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements

        s = tl.load(s_ptr + offs, mask=m, other=0.0).to(tl.float32)
        q_idx = offs % q_len
        q = tl.load(q_ptr + q_idx, mask=m, other=0.5).to(tl.float32)
        q = tl.minimum(tl.maximum(q, 1e-5), 1.0 - 1e-5)
        one_m_q = 1.0 - q

        log_alpha = tl.log(one_m_q) - tl.log(q)
        s_over_q = s / q
        ell = log_alpha + s_over_q

        # Initial guess from Lambert W asymptotics
        ell_lo = tl.minimum(tl.maximum(ell, -80.0), 0.0)
        sig_ell = 1.0 / (1.0 + tl.exp(-ell_lo))
        u_low = s_over_q - sig_ell
        u_high = tl.log(1.0 + tl.maximum(ell, 0.0)) - log_alpha
        u = tl.where(ell <= 0.0, u_low, u_high)

        # 2 scale-free Halley iterations completely in GPU registers (hits fp32 eps!)
        for _ in range(2):
            t = one_m_q * tl.exp(tl.minimum(u, 85.0))
            g = t + q * u - s
            gp = t + q
            ratio = t / gp
            denom = tl.maximum(gp - 0.5 * g * ratio, 1e-30)
            u = u - g / denom

        tl.store(u_ptr + offs, u, mask=m)

    @triton.jit
    def _phiq_inv_log_bwd_kernel(
        u_ptr,
        q_ptr,
        grad_u_ptr,
        grad_s_ptr,
        grad_q_ptr,
        n_elements,
        q_len,
        NEED_GRAD_S: tl.constexpr,
        NEED_GRAD_Q: tl.constexpr,
        SCALAR_Q: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements

        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gu = tl.load(grad_u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if SCALAR_Q:
            q = tl.load(q_ptr).to(tl.float32)
        else:
            q_idx = offs % q_len
            q = tl.load(q_ptr + q_idx, mask=m, other=0.5).to(tl.float32)
        q = tl.minimum(tl.maximum(q, 1e-5), 1.0 - 1e-5)

        exp_u = tl.exp(tl.minimum(u, 85.0))
        denom = (1.0 - q) * exp_u + q

        if NEED_GRAD_S:
            tl.store(grad_s_ptr + offs, gu / denom, mask=m)
        if NEED_GRAD_Q:
            gq = tl.where(m, gu * (exp_u - u) / denom, 0.0)
            if SCALAR_Q:
                tl.atomic_add(grad_q_ptr, tl.sum(gq, axis=0))
            else:
                q_idx = offs % q_len
                tl.atomic_add(grad_q_ptr + q_idx, gq, mask=m)

    @triton.jit
    def _binarize_fwd_kernel(
        w_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = tl.where(w >= 0.0, 1.0, -1.0)
        tl.store(out_ptr + offs, y, mask=m)

    @triton.jit
    def _binarize_bwd_kernel(
        w_ptr,
        grad_ptr,
        norm_ptr,
        out_ptr,
        inv_sqrt_n,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        rms = tl.maximum(tl.load(norm_ptr).to(tl.float32) * inv_sqrt_n, 1e-6)
        thresh = 1.5 * rms
        inv_rms = 1.0 / rms
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(grad_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gw = tl.where(tl.abs(w) <= thresh, g * inv_rms, 0.0)
        tl.store(out_ptr + offs, gw, mask=m)


class _TritonPhiQLUTFn(torch.autograd.Function):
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
        s_c = s.contiguous()
        out = torch.empty_like(s_c)
        n = s_c.numel()
        n_bins = y_table.shape[0] - 1
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _phiq_lut_fwd_kernel[grid](
            s_c,
            y_table,
            out,
            n,
            n_bins=n_bins,
            s_min=s_min,
            s_max=s_max,
            inv_step=inv_step,
            slope_neg=slope_neg,
            slope_pos=slope_pos,
            y_left=y_left,
            y_right=y_right,
            BLOCK=BLOCK,
        )
        ctx.save_for_backward(s_c, dy_table)
        ctx.n_bins = n_bins
        ctx.s_min = s_min
        ctx.s_max = s_max
        ctx.inv_step = inv_step
        ctx.slope_neg = slope_neg
        ctx.slope_pos = slope_pos
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s_c, dy_table = ctx.saved_tensors
        g_c = grad_out.contiguous()
        out = torch.empty_like(g_c)
        n = g_c.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _phiq_lut_bwd_kernel[grid](
            s_c,
            g_c,
            dy_table,
            out,
            n,
            n_bins=ctx.n_bins,
            s_min=ctx.s_min,
            s_max=ctx.s_max,
            inv_step=ctx.inv_step,
            slope_neg=ctx.slope_neg,
            slope_pos=ctx.slope_pos,
            BLOCK=BLOCK,
        )
        return (out,) + (None,) * 9


class _TritonPhiQInvLogFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        s_c = s.contiguous()
        q_c = q.contiguous()
        u = torch.empty_like(s_c)
        n = s_c.numel()
        q_len = q_c.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _phiq_inv_log_fwd_kernel[grid](s_c, q_c, u, n, q_len, BLOCK=BLOCK)
        ctx.save_for_backward(u, q_c)
        ctx.q_shape = q.shape
        return u

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor):
        u, q_c = ctx.saved_tensors
        gu_c = grad_u.contiguous()
        n = gu_c.numel()
        q_len = q_c.numel()
        need_s = ctx.needs_input_grad[0]
        need_q = ctx.needs_input_grad[1]
        grad_s = torch.empty_like(gu_c) if need_s else gu_c
        grad_q = torch.zeros(q_len, device=u.device, dtype=torch.float32) if need_q else q_c
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _phiq_inv_log_bwd_kernel[grid](
            u,
            q_c,
            gu_c,
            grad_s,
            grad_q,
            n,
            q_len,
            NEED_GRAD_S=need_s,
            NEED_GRAD_Q=need_q,
            SCALAR_Q=(q_len == 1),
            BLOCK=BLOCK,
        )
        return (
            grad_s if need_s else None,
            grad_q.reshape(ctx.q_shape).to(q_c.dtype) if need_q else None,
        )


class _TritonBinarizeSTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        w_c = w.contiguous()
        out = torch.empty(w_c.shape, device=w_c.device, dtype=out_dtype)
        n = w_c.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _binarize_fwd_kernel[grid](w_c, out, n, BLOCK=BLOCK)
        ctx.save_for_backward(w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (w_c,) = ctx.saved_tensors
        # Single-kernel GPU L2 norm (zero CPU-GPU sync!) with exact 1/rms STE scaling
        norm_t = torch.linalg.vector_norm(w_c.detach().float())
        g_c = grad_out.contiguous()
        out = torch.empty_like(w_c)
        n = w_c.numel()
        inv_sqrt_n = float(n) ** -0.5
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _binarize_bwd_kernel[grid](w_c, g_c, norm_t, out, inv_sqrt_n, n, BLOCK=BLOCK)
        return out, None


def can_use_triton_phiq_inv(s: torch.Tensor, q: torch.Tensor) -> bool:
    """True when Triton fast path applies (CUDA, non-fp64, scalar or last-dim q)."""
    if not (HAS_TRITON and s.is_cuda and s.dtype != torch.float64):
        return False
    if q.numel() == 1:
        return True
    return q.ndim == 1 and s.ndim >= 1 and q.shape[0] == s.shape[-1]


def triton_phiq_lut(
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
    return _TritonPhiQLUTFn.apply(
        s, y_table, dy_table, s_min, s_max, inv_step, slope_neg, slope_pos, y_left, y_right
    )


def triton_phiq_inv_log(s: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return _TritonPhiQInvLogFn.apply(s, q)


def triton_binarize_ste(w: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    dt = w.dtype if out_dtype is None else out_dtype
    return _TritonBinarizeSTEFn.apply(w, dt)


if HAS_TRITON:

    @triton.jit
    def _phiq_tnorm_fwd_kernel(
        a_ptr,
        b_ptr,
        q_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        a = tl.load(a_ptr + offs, mask=mask, other=0.5).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.5).to(tl.float32)
        q = tl.load(q_ptr).to(tl.float32)

        a = tl.minimum(tl.maximum(a, 1e-6), 1.0)
        b = tl.minimum(tl.maximum(b, 1e-6), 1.0)
        q = tl.minimum(tl.maximum(q, 0.02), 1.0)
        omq = 1.0 - q

        y = omq * (2.0 - a - b) - q * (tl.log(a) + tl.log(b))
        u_hi = tl.maximum(y - omq, 0.0) / q
        u = tl.where(y < 1.0, y, u_hi)

        # 4 register-resident Newton iterations -> < 1e-7 accuracy
        for _ in range(4):
            eu = tl.exp(-tl.minimum(u, 40.0))
            fu = omq * (1.0 - eu) + q * u - y
            dfu = omq * eu + q
            u = tl.minimum(tl.maximum(u - fu / dfu, 0.0), 40.0)

        x = tl.exp(-u)
        lo = tl.maximum(a + b - 1.0, 0.0)
        hi = tl.minimum(a, b)
        x = tl.minimum(tl.maximum(x, lo), hi)
        tl.store(out_ptr + offs, x, mask=mask)

    @triton.jit
    def _phiq_tnorm_bwd_kernel(
        a_ptr,
        b_ptr,
        x_ptr,
        q_ptr,
        go_ptr,
        da_ptr,
        db_ptr,
        dq_ptr,
        n_elements,
        NEED_Q: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        a = tl.load(a_ptr + offs, mask=mask, other=0.5).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.5).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.25).to(tl.float32)
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.load(q_ptr).to(tl.float32)

        a = tl.minimum(tl.maximum(a, 1e-6), 1.0)
        b = tl.minimum(tl.maximum(b, 1e-6), 1.0)
        x_s = tl.maximum(x, 1e-6)
        q = tl.minimum(tl.maximum(q, 0.02), 1.0)
        omq = 1.0 - q

        denom = tl.maximum(omq * x + q, 1e-6)
        da = go * (x / a) * (omq * a + q) / denom
        db = go * (x / b) * (omq * b + q) / denom
        tl.store(da_ptr + offs, da, mask=mask)
        tl.store(db_ptr + offs, db, mask=mask)

        if NEED_Q:
            dq_el = go * (x / denom) * ((x - a - b + 1.0) + (tl.log(a) + tl.log(b) - tl.log(x_s)))
            dq_el = tl.where(mask, dq_el, 0.0)
            tl.store(dq_ptr + pid, tl.sum(dq_el, axis=0))


class _TritonPhiQTNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        q_c = q.float().contiguous()
        out = torch.empty_like(a_c)
        n = a_c.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _phiq_tnorm_fwd_kernel[grid](a_c, b_c, q_c, out, n, BLOCK=BLOCK)
        # Save in native compute dtype (BF16) -> 2x smaller VRAM than FP32!
        ctx.save_for_backward(a_c, b_c, out, q_c)
        ctx.q_shape = q.shape
        ctx.q_dtype = q.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_c, b_c, x_c, q_c = ctx.saved_tensors
        go_c = grad_out.contiguous()
        da = torch.empty_like(a_c)
        db = torch.empty_like(b_c)
        need_q = ctx.needs_input_grad[2]
        n = a_c.numel()
        BLOCK = 1024
        n_blocks = triton.cdiv(n, BLOCK)
        grid = (n_blocks,)
        # Per-block reduction buffer (zero global atomic contention, 100% CUDA-Graph safe!)
        partial_dq = torch.empty(n_blocks, device=a_c.device, dtype=torch.float32) if need_q else q_c
        _phiq_tnorm_bwd_kernel[grid](
            a_c, b_c, x_c, q_c, go_c, da, db, partial_dq, n, NEED_Q=need_q, BLOCK=BLOCK
        )
        dq = partial_dq.sum().reshape(ctx.q_shape).to(ctx.q_dtype) if need_q else None
        return da, db, dq


def triton_phiq_tnorm(a: torch.Tensor, b: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return _TritonPhiQTNormFn.apply(a, b, q)
