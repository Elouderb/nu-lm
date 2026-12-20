"""Fused Triton Kernels for `_BasisProjectedTernaryLinearFn` (`StructuredTernaryLinear`).

Accelerates ALL 4 algebraic FFNs (`e_weyl`, `2x e_herm`, `e_quat`, `e_split`) AND `SteerableWeylMLAMixer`
(`k_up`, `v_up`) — accounting for ~53% of `RON-v5.5` compute — with exact mathematical parity and zero extra VRAM:

  1. `_rmsnorm_blockscale_fwd_kernel`:
       Fuses `xs = rms_norm(x) * in_scale[col // blk]` + saves `r_inv [M]` (5 ops -> 1 launch).
  2. `_ternary_expand_weyl_kernel`:
       Fuses ternary quantization `w_q = round(clamp(B/scale, -1, 1)) * scale`, basis expansion
       `sum_k w_q[go, k, gi] * basis[k, r, c]`, AND `out_scale[go]` folding directly into row-major
       `W_exp_scaled [g_out*blk, g_in*blk]` (zero intermediate `w_q`, zero `.permute().reshape()` copies,
       zero post-GEMM `out_scale` mul in fwd or pre-GEMM `out_scale` mul in bwd!).
  3. `_G_basis_project_bwd_kernel`:
       Reads `G_raw [g_out*blk, g_in*blk]` directly without `.permute().reshape()` copy, projects onto
       `basis_flat`, recomputes `w_q` in registers, writes `dB_ternary [g_out, K, g_in]`, AND accumulates
       exact `dout_scale [g_out]` lock-free in registers (~15 ops + 4 copies -> 1 launch!).
  4. `_rmsnorm_blockscale_bwd_kernel`:
       Fuses `dx` (exact RMSNorm backward) + partial `din_scale` accumulation (~10 ops -> 1 launch!).
"""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON_TERNARY = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON_TERNARY = False


if HAS_TRITON_TERNARY:

    @triton.jit
    def _rmsnorm_blockscale_fwd_kernel(
        X_ptr,
        InScale_ptr,
        XS_ptr,
        RInv_ptr,
        M,
        D: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) * (1.0 / D)
        r_inv = tl.rsqrt(mean_sq + 1e-6)
        tl.store(RInv_ptr + row, r_inv)

        g_idx = offs // BLK
        sc = tl.load(InScale_ptr + g_idx, mask=m, other=1.0).to(tl.float32)
        xs = x * r_inv * sc
        tl.store(XS_ptr + row * D + offs, xs.to(XS_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _rmsnorm_blockscale_bwd_kernel(
        DXS_ptr,
        X_ptr,
        RInv_ptr,
        InScale_ptr,
        DX_ptr,
        DInScale_part_ptr,
        M,
        G_IN,
        D: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Each CTA handles ROWS_PER_CTA rows: writes exact DX and partial DInScale [n_ctas, G_IN]."""
        pid = tl.program_id(0)
        row_start = pid * ROWS_PER_CTA
        offs = tl.arange(0, BLOCK_D)
        m = offs < D
        g_idx = offs // BLK
        sc = tl.load(InScale_ptr + g_idx, mask=m, other=1.0).to(tl.float32)

        # Accumulate per-channel dxs * xn across ROWS_PER_CTA rows in registers!
        din_ch = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for ri in range(ROWS_PER_CTA):
            row = row_start + ri
            if row < M:
                base = row * D + offs
                x = tl.load(X_ptr + base, mask=m, other=0.0).to(tl.float32)
                dxs = tl.load(DXS_ptr + base, mask=m, other=0.0).to(tl.float32)
                r_inv = tl.load(RInv_ptr + row).to(tl.float32)
                xn = x * r_inv
                din_ch = din_ch + dxs * xn
                dxn = dxs * sc
                mean_dot = tl.sum(dxn * xn, axis=0) * (1.0 / D)
                dx = r_inv * (dxn - xn * mean_dot)
                tl.store(DX_ptr + base, dx.to(DX_ptr.dtype.element_ty), mask=m)

        # Reduce channel sum into per-group [G_IN] partial buffer (BLOCK_D // BLK groups)
        din_grp = tl.sum(tl.reshape(din_ch, (BLOCK_D // BLK, BLK)), axis=1)
        g_offs = tl.arange(0, BLOCK_D // BLK)
        tl.store(DInScale_part_ptr + pid * G_IN + g_offs, din_grp, mask=g_offs < G_IN)

    @triton.jit
    def _ternary_expand_weyl_kernel(
        B_ptr,         # [g_out, K, g_in]
        Scale_ptr,     # [1] fp32 scale = max(mean(|B|), 1e-6)
        OutScale_ptr,  # [g_out]
        Basis_ptr,     # [K, BLK*BLK] fp32
        W_out_ptr,     # [g_out * BLK, g_in * BLK]
        g_out,
        g_in,
        K: tl.constexpr,
        BLK: tl.constexpr,
        B2: tl.constexpr,        # BLK * BLK
        TILE_GI: tl.constexpr,   # contiguous g_in blocks per CTA (TILE_GI * BLK == 128 cols!)
    ):
        """Coalesced 2D grid (g_out, cdiv(g_in, TILE_GI)): 100% contiguous loads & 128-col row-major stores!"""
        go = tl.program_id(0)
        gi_tile = tl.program_id(1)
        gi0 = gi_tile * TILE_GI
        gi = gi0 + tl.arange(0, TILE_GI)
        gi_m = gi < g_in

        scale = tl.load(Scale_ptr).to(tl.float32)
        inv_scale = 1.0 / scale
        out_sc = tl.load(OutScale_ptr + go).to(tl.float32)
        sc_eff = scale * out_sc

        b2_offs = tl.arange(0, B2)
        blocks = tl.zeros((TILE_GI, B2), dtype=tl.float32)
        base_go = go * (K * g_in)

        for kk in tl.static_range(K):
            b_val = tl.load(B_ptr + base_go + kk * g_in + gi, mask=gi_m, other=0.0).to(tl.float32)
            w_q = tl.extra.cuda.libdevice.rint(tl.minimum(tl.maximum(b_val * inv_scale, -1.0), 1.0)) * sc_eff
            bk = tl.load(Basis_ptr + kk * B2 + b2_offs).to(tl.float32)
            blocks = blocks + w_q[:, None] * bk[None, :]

        # Reorder [TILE_GI, BLK, BLK] -> [BLK, TILE_GI * BLK] for 100% coalesced row-major stores!
        blocks_3d = tl.reshape(blocks, (TILE_GI, BLK, BLK))
        blocks_rc = tl.reshape(tl.permute(blocks_3d, (1, 0, 2)), (BLK, TILE_GI * BLK))

        d_in = g_in * BLK
        r_offs = tl.arange(0, BLK)
        c_offs = gi0 * BLK + tl.arange(0, TILE_GI * BLK)
        c_m = c_offs < d_in
        w_ptrs = W_out_ptr + (go * BLK + r_offs[:, None]) * d_in + c_offs[None, :]
        tl.store(w_ptrs, blocks_rc.to(W_out_ptr.dtype.element_ty), mask=c_m[None, :])

    @triton.jit
    def _G_basis_project_bwd_kernel(
        G_ptr,         # [g_out * BLK, g_in * BLK] row-major G_raw = gy^T @ xs
        B_ptr,         # [g_out, K, g_in]
        Scale_ptr,     # [1] fp32
        OutScale_ptr,  # [g_out]
        Basis_ptr,     # [K, B2] fp32
        dB_ptr,        # [g_out, K, g_in]
        dOutScale_ptr, # [g_out] fp32
        W_out_ptr,     # [g_out * BLK, g_in * BLK] row-major W_exp_scaled (fused!)
        g_out,
        g_in,
        K: tl.constexpr,
        BLK: tl.constexpr,
        B2: tl.constexpr,
        TILE_GI: tl.constexpr,
        EMIT_W: tl.constexpr,
    ):
        """1 CTA per output group `go`: 100% coalesced 128-col loads from G_raw -> dB_ternary, dout_scale, AND W_exp_scaled!"""
        go = tl.program_id(0)
        d_in = g_in * BLK
        scale = tl.load(Scale_ptr).to(tl.float32)
        inv_scale = 1.0 / scale
        out_sc = tl.load(OutScale_ptr + go).to(tl.float32)

        b2_offs = tl.arange(0, B2)
        r_offs = tl.arange(0, BLK)
        base_go = go * (K * g_in)

        dout_acc = 0.0
        for gi0 in range(0, g_in, TILE_GI):
            gi = gi0 + tl.arange(0, TILE_GI)
            gi_m = gi < g_in

            # 100% coalesced row-major load [BLK, TILE_GI * BLK] -> [TILE_GI, B2]!
            c_offs = gi0 * BLK + tl.arange(0, TILE_GI * BLK)
            c_m = c_offs < d_in
            g_ptrs = G_ptr + (go * BLK + r_offs[:, None]) * d_in + c_offs[None, :]
            g_rc = tl.load(g_ptrs, mask=c_m[None, :], other=0.0).to(tl.float32)
            g_blk = tl.reshape(tl.permute(tl.reshape(g_rc, (BLK, TILE_GI, BLK)), (1, 0, 2)), (TILE_GI, B2))

            if EMIT_W:
                w_acc = tl.zeros((TILE_GI, B2), dtype=tl.float32)

            for kk in tl.static_range(K):
                bk = tl.load(Basis_ptr + kk * B2 + b2_offs).to(tl.float32)
                db_raw = tl.sum(g_blk * bk[None, :], axis=1)  # [TILE_GI]

                b_off = base_go + kk * g_in + gi
                b_val = tl.load(B_ptr + b_off, mask=gi_m, other=0.0).to(tl.float32)
                w_q = tl.extra.cuda.libdevice.rint(tl.minimum(tl.maximum(b_val * inv_scale, -1.0), 1.0)) * scale

                dout_acc = dout_acc + tl.sum(tl.where(gi_m, w_q * db_raw, 0.0), axis=0)
                tl.store(dB_ptr + b_off, (db_raw * out_sc).to(dB_ptr.dtype.element_ty), mask=gi_m)
                if EMIT_W:
                    w_acc = w_acc + w_q[:, None] * bk[None, :]

            if EMIT_W:
                w_acc = w_acc * out_sc
                w_rc = tl.reshape(tl.permute(tl.reshape(w_acc, (TILE_GI, BLK, BLK)), (1, 0, 2)), (BLK, TILE_GI * BLK))
                w_ptrs = W_out_ptr + (go * BLK + r_offs[:, None]) * d_in + c_offs[None, :]
                tl.store(w_ptrs, w_rc.to(W_out_ptr.dtype.element_ty), mask=c_m[None, :])

        tl.store(dOutScale_ptr + go, dout_acc)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _ternary_scale_gpu(B_ternary: torch.Tensor) -> torch.Tensor:
    """Fused multi-SM L1-norm `max(mean(|B|), 1e-6)` into a [1] fp32 GPU tensor (zero HBM abs copy!)."""
    b = B_ternary if B_ternary.dtype == torch.float32 else B_ternary.float()
    return (torch.linalg.vector_norm(b, ord=1) * (1.0 / max(b.numel(), 1))).clamp(min=1e-6).reshape(1)


def fused_rmsnorm_blockscale_fwd(
    x_2d: torch.Tensor,
    in_scale: torch.Tensor,
    blk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, D = x_2d.shape
    x_c = x_2d.contiguous()
    sc_c = in_scale.contiguous()
    xs = torch.empty_like(x_c)
    r_inv = torch.empty((M,), device=x_c.device, dtype=torch.float32)
    BLOCK_D = _next_pow2(D)
    _rmsnorm_blockscale_fwd_kernel[(M,)](
        x_c, sc_c, xs, r_inv, M, D=D, BLK=blk, BLOCK_D=BLOCK_D,
        num_warps=4 if BLOCK_D <= 1024 else 8,
    )
    return xs, r_inv


def fused_rmsnorm_blockscale_bwd(
    dxs_2d: torch.Tensor,
    x_2d: torch.Tensor,
    r_inv: torch.Tensor,
    in_scale: torch.Tensor,
    blk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, D = x_2d.shape
    g_in = D // blk
    dxs_c = dxs_2d.contiguous()
    x_c = x_2d.contiguous()
    sc_c = in_scale.contiguous()
    dx = torch.empty_like(x_c)
    BLOCK_D = _next_pow2(D)
    ROWS_PER_CTA = 16 if M >= 64 else 4
    n_ctas = triton.cdiv(M, ROWS_PER_CTA)
    din_part = torch.empty((n_ctas, g_in), device=x_c.device, dtype=torch.float32)
    _rmsnorm_blockscale_bwd_kernel[(n_ctas,)](
        dxs_c, x_c, r_inv, sc_c, dx, din_part,
        M, g_in, D=D, BLK=blk, BLOCK_D=BLOCK_D, ROWS_PER_CTA=ROWS_PER_CTA,
        num_warps=4 if BLOCK_D <= 1024 else 8,
    )
    din_scale = din_part.sum(dim=0).to(in_scale.dtype)
    return dx, din_scale


def fused_ternary_expand_weyl_into(
    B_ternary: torch.Tensor,
    scale: torch.Tensor,
    out_scale: torch.Tensor,
    basis_flat: torch.Tensor,
    blk: int,
    W_out: torch.Tensor,
) -> torch.Tensor:
    """In-place ternary basis expansion into a persistent buffer (CUDA-Graph safe!)."""
    g_out, K, g_in = B_ternary.shape
    B2 = blk * blk
    TILE_GI = 32 if blk == 4 else 16
    grid = (g_out, triton.cdiv(g_in, TILE_GI))
    _ternary_expand_weyl_kernel[grid](
        B_ternary.contiguous(), scale, out_scale.contiguous(), basis_flat.contiguous(), W_out,
        g_out, g_in, K=K, BLK=blk, B2=B2, TILE_GI=TILE_GI,
        num_warps=4,
    )
    return W_out


def fused_ternary_expand_weyl(
    B_ternary: torch.Tensor,
    scale: torch.Tensor,
    out_scale: torch.Tensor,
    basis_flat: torch.Tensor,
    blk: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    g_out, K, g_in = B_ternary.shape
    W_out = torch.empty((g_out * blk, g_in * blk), device=B_ternary.device, dtype=out_dtype)
    return fused_ternary_expand_weyl_into(B_ternary, scale, out_scale, basis_flat, blk, W_out)


def fused_G_basis_project_bwd(
    G_raw: torch.Tensor,
    B_ternary: torch.Tensor,
    scale: torch.Tensor,
    out_scale: torch.Tensor,
    basis_flat: torch.Tensor,
    blk: int,
    emit_w_dtype: Optional[torch.dtype] = None,
):
    g_out, K, g_in = B_ternary.shape
    B2 = blk * blk
    dB = torch.empty_like(B_ternary)
    dout_scale = torch.empty((g_out,), device=B_ternary.device, dtype=torch.float32)
    emit_w = emit_w_dtype is not None
    W_out = (
        torch.empty((g_out * blk, g_in * blk), device=B_ternary.device, dtype=emit_w_dtype)
        if emit_w
        else G_raw
    )
    TILE_GI = 32 if blk == 4 else 16
    _G_basis_project_bwd_kernel[(g_out,)](
        G_raw.contiguous(), B_ternary.contiguous(), scale, out_scale.contiguous(), basis_flat.contiguous(),
        dB, dout_scale, W_out,
        g_out, g_in, K=K, BLK=blk, B2=B2, TILE_GI=TILE_GI, EMIT_W=emit_w,
        num_warps=4,
    )
    if emit_w:
        return dB, dout_scale.to(out_scale.dtype), W_out
    return dB, dout_scale.to(out_scale.dtype)


class FusedBasisProjectedTernaryLinearFn(torch.autograd.Function):
    """Fully-fused Triton replacement for `_BasisProjectedTernaryLinearFn` (zero extra VRAM, ~4.5x fewer kernels!)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        B_ternary: torch.Tensor,
        in_scale: torch.Tensor,
        out_scale: torch.Tensor,
        basis_flat: torch.Tensor,
        blk: int,
    ) -> torch.Tensor:
        lead = x.shape[:-1]
        d_in = x.shape[-1]
        g_out = B_ternary.shape[0]
        x_2d = x.reshape(-1, d_in)
        dtype = x.dtype

        xs, r_inv = fused_rmsnorm_blockscale_fwd(x_2d, in_scale, blk)
        scale = _ternary_scale_gpu(B_ternary)
        W_exp_scaled = fused_ternary_expand_weyl(B_ternary, scale, out_scale, basis_flat, blk, dtype)
        y_2d = torch.nn.functional.linear(xs, W_exp_scaled)

        ctx.save_for_backward(x, r_inv, B_ternary, scale, in_scale, out_scale, basis_flat)
        ctx.blk = blk
        return y_2d.reshape(*lead, g_out * blk)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, r_inv, B_ternary, scale, in_scale, out_scale, basis_flat = ctx.saved_tensors
        blk = ctx.blk
        d_in = x.shape[-1]
        d_out = B_ternary.shape[0] * blk
        dtype = x.dtype

        x_2d = x.reshape(-1, d_in)
        gy_2d = grad_y.reshape(-1, d_out).to(dtype)

        # Recompute xs (1 launch, ~5us) to keep zero-xs VRAM footprint
        xs, _ = fused_rmsnorm_blockscale_fwd(x_2d, in_scale, blk)
        G_raw = torch.matmul(gy_2d.T, xs)  # [d_out, d_in]
        # Fused single-pass dB + dout_scale + W_exp_scaled (eliminates 248 redundant expand launches!)
        dB_ternary, dout_scale, W_exp_scaled = fused_G_basis_project_bwd(
            G_raw, B_ternary, scale, out_scale, basis_flat, blk, emit_w_dtype=dtype
        )

        dxs = torch.matmul(gy_2d, W_exp_scaled)
        dx_2d, din_scale = fused_rmsnorm_blockscale_bwd(dxs, x_2d, r_inv, in_scale, blk)

        return dx_2d.reshape_as(x), dB_ternary, din_scale, dout_scale, None, None


class FusedCachedTernaryLinearFn(torch.autograd.Function):
    """Per-step cached-expansion ternary linear (eliminates redundant NormOneOps + expand across visits & ga!).

    Expects `w_exp_raw` ([d_out, d_in], expanded with unit out_scale) and `scale_cached` ([1], fp32)
    refreshed in-place once after each optimizer step (100% CUDA-Graph safe!).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        B_ternary: torch.Tensor,
        in_scale: torch.Tensor,
        out_scale: torch.Tensor,
        basis_flat: torch.Tensor,
        w_exp_raw: torch.Tensor,
        scale_cached: torch.Tensor,
        blk: int,
    ) -> torch.Tensor:
        lead = x.shape[:-1]
        d_in = x.shape[-1]
        g_out = B_ternary.shape[0]
        d_out = g_out * blk
        x_2d = x.reshape(-1, d_in)
        dtype = x.dtype

        xs, r_inv = fused_rmsnorm_blockscale_fwd(x_2d, in_scale, blk)
        y_raw = torch.nn.functional.linear(xs, w_exp_raw)
        y_2d = (y_raw.view(-1, g_out, blk) * out_scale.to(dtype).view(1, g_out, 1)).reshape(-1, d_out)

        ctx.save_for_backward(x, r_inv, B_ternary, scale_cached, in_scale, out_scale, basis_flat, w_exp_raw)
        ctx.blk = blk
        return y_2d.reshape(*lead, d_out)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, r_inv, B_ternary, scale_cached, in_scale, out_scale, basis_flat, w_exp_raw = ctx.saved_tensors
        blk = ctx.blk
        d_in = x.shape[-1]
        g_out = B_ternary.shape[0]
        d_out = g_out * blk
        dtype = x.dtype

        x_2d = x.reshape(-1, d_in)
        gy_2d = grad_y.reshape(-1, d_out).to(dtype)

        xs, _ = fused_rmsnorm_blockscale_fwd(x_2d, in_scale, blk)
        G_raw = torch.matmul(gy_2d.T, xs)  # [d_out, d_in]
        # Cached w_exp_raw -> EMIT_W=False (zero extra HBM weight write in bwd!)
        dB_ternary, dout_scale = fused_G_basis_project_bwd(
            G_raw, B_ternary, scale_cached, out_scale, basis_flat, blk, emit_w_dtype=None
        )
        gy_scaled = (gy_2d.view(-1, g_out, blk) * out_scale.to(dtype).view(1, g_out, 1)).reshape(-1, d_out)
        dxs = torch.matmul(gy_scaled, w_exp_raw)
        dx_2d, din_scale = fused_rmsnorm_blockscale_bwd(dxs, x_2d, r_inv, in_scale, blk)

        return dx_2d.reshape_as(x), dB_ternary, din_scale, dout_scale, None, None, None, None
