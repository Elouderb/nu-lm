"""Fused 1-Pass Triton Kernel for RGOAOptimizer (`M^{-1/2} B(c_p) M^{-1/2}` + Nesterov + Weight Decay).

Supports BOTH:
  - `state_dtype="fp32"`    : Standard 8 B/param FP32 (v1, v2) state (`28 bytes/param/step` traffic)
  - `state_dtype="bf16_sr"` : Lean-verified (`triton_kernel/STORAGE.md §6`) 4 B/param state:
        * `v1` stored in BF16 (nearest rounding)
        * `v2` stored in BF16 with counter-based stochastic rounding (`tl.rand` Philox RNG!)
      Guarantees unbiased E[V_t] = v_t at every horizon (curing the proved BF16 second-moment stall!),
      50% less optimizer VRAM (`4.0 B/param`), and `20 bytes/param/step` traffic (1.4x less than FP32 AdamW!).

Uses Ampere TF32 Tensor Cores (`input_precision="tf32"`) by default for `[TILE_ROWS, BLK] @ [BLK, BLK]`
Weyl preconditioning (with `ieee_dot=True` option for exact FP32 unit-test parity!).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON_RGOA = True
except Exception:
    HAS_TRITON_RGOA = False


if HAS_TRITON_RGOA:

    @triton.jit
    def _stochastic_round_bf16(x_f32, rng_u):
        """Unbiased counter-based stochastic rounding FP32 -> BF16 (exact bit-level mantissa dither).

        For any finite FP32 `x_f32` and uniform `rng_u in [0, 1)`:
          - BF16 drops the bottom 16 bits of the FP32 significand.
          - Adding `floor(rng_u * 65536)` to the raw uint32 bit pattern (and clearing bottom 16 bits)
            is exact unbiased stochastic rounding for all non-negative values (`v2 >= 0`!).
        """
        bits = x_f32.to(tl.uint32, bitcast=True)
        dither = (rng_u * 65536.0).to(tl.uint32) & 0xFFFF
        rounded_bits = (bits + dither) & 0xFFFF0000
        return rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

    @triton.jit
    def _fused_rgoa_weyl_blk32_kernel(
        p_ptr,
        g_ptr,
        v1_ptr,
        v2_ptr,
        b_ptr,
        n_rows,
        lr_eff,
        wd_mult,
        b1,
        one_m_b1,
        b2,
        one_m_b2,
        eps_eff,
        rng_seed,
        NESTEROV: tl.constexpr,
        USE_WEYL: tl.constexpr,
        BF16_SR_STATE: tl.constexpr,
        IEEE_DOT: tl.constexpr,
        TILE_ROWS: tl.constexpr,
        BLK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_offs = pid * TILE_ROWS + tl.arange(0, TILE_ROWS)
        col_offs = tl.arange(0, BLK)
        mask_r = row_offs < n_rows
        offs = row_offs[:, None] * BLK + col_offs[None, :]
        mask = mask_r[:, None]

        # Single coalesced HBM read of p, g, v1, v2
        p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_val = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v1_val = tl.load(v1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v2_val = tl.load(v2_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # Update v1 and v2 in FP32 registers
        v1_new = b1 * v1_val + one_m_b1 * g_val
        v2_new = b2 * v2_val + one_m_b2 * (g_val * g_val)

        if BF16_SR_STATE:
            tl.store(v1_ptr + offs, v1_new.to(tl.bfloat16), mask=mask)
            u_rand = tl.rand(rng_seed, offs)
            v2_st = _stochastic_round_bf16(v2_new, u_rand)
            tl.store(v2_ptr + offs, v2_st, mask=mask)
        else:
            tl.store(v1_ptr + offs, v1_new, mask=mask)
            tl.store(v2_ptr + offs, v2_new, mask=mask)

        # Certified TRI-9 1-division Kingma-Ba rewrite:
        #   lr_eff = lr * sqrt(bc2) / bc1,  eps_eff = eps_r * sqrt(bc2)
        #   M_tilde = sqrt(v2_new) + eps_eff  ->  lr_eff * M_tilde^{-1/2} B M_tilde^{-1/2} d_raw
        if NESTEROV:
            d_raw = b1 * v1_new + one_m_b1 * g_val
        else:
            d_raw = v1_new

        denom = tl.sqrt(v2_new) + eps_eff

        if USE_WEYL:
            m_inv_sqrt = tl.rsqrt(denom)
            u = d_raw * m_inv_sqrt  # [TILE_ROWS, BLK]
            b_offs = tl.arange(0, BLK)[:, None] * BLK + tl.arange(0, BLK)[None, :]
            B_tile = tl.load(b_ptr + b_offs).to(tl.float32)
            if IEEE_DOT:
                Bu = tl.dot(u, B_tile, input_precision="ieee")
            else:
                Bu = tl.dot(u, B_tile, input_precision="tf32")
            upd = Bu * m_inv_sqrt
        else:
            upd = d_raw / denom

        p_new = p_val * wd_mult - lr_eff * upd
        tl.store(p_ptr + offs, p_new.to(p_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_rgoa_flat_kernel(
        p_ptr,
        g_ptr,
        v1_ptr,
        v2_ptr,
        n_elem,
        lr_eff,
        wd_mult,
        b1,
        one_m_b1,
        b2,
        one_m_b2,
        eps_eff,
        rng_seed,
        NESTEROV: tl.constexpr,
        BF16_SR_STATE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem

        p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_val = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v1_val = tl.load(v1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v2_val = tl.load(v2_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        v1_new = b1 * v1_val + one_m_b1 * g_val
        v2_new = b2 * v2_val + one_m_b2 * (g_val * g_val)

        if BF16_SR_STATE:
            tl.store(v1_ptr + offs, v1_new.to(tl.bfloat16), mask=mask)
            u_rand = tl.rand(rng_seed, offs)
            v2_st = _stochastic_round_bf16(v2_new, u_rand)
            tl.store(v2_ptr + offs, v2_st, mask=mask)
        else:
            tl.store(v1_ptr + offs, v1_new, mask=mask)
            tl.store(v2_ptr + offs, v2_new, mask=mask)

        if NESTEROV:
            d_raw = b1 * v1_new + one_m_b1 * g_val
        else:
            d_raw = v1_new

        denom = tl.sqrt(v2_new) + eps_eff
        p_new = p_val * wd_mult - lr_eff * (d_raw / denom)
        tl.store(p_ptr + offs, p_new.to(p_ptr.dtype.element_ty), mask=mask)


def fused_rgoa_coord_step(
    p: torch.Tensor,
    g: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    B_blk: torch.Tensor | None,
    lr: float,
    wd: float,
    b1: float,
    b2: float,
    step: int,
    eps_r: float,
    nesterov: bool,
    use_weyl: bool,
    blk: int = 32,
    bf16_sr_state: bool = False,
    ieee_dot: bool = False,
    rng_seed: int = 0,
) -> None:
    """In-place 1-pass fused Triton update using TRI-9 1-division Kingma-Ba rewrite."""
    assert HAS_TRITON_RGOA and p.is_cuda
    assert p.is_contiguous() and g.is_contiguous() and v1.is_contiguous() and v2.is_contiguous()

    n = p.numel()
    wd_mult = (1.0 - lr * wd) if (wd != 0.0 and p.ndim >= 2) else 1.0
    bc1 = 1.0 - (b1 ** step)
    sqrt_bc2 = (1.0 - (b2 ** step)) ** 0.5
    lr_eff = float(lr) * sqrt_bc2 / bc1
    eps_eff = float(eps_r) * sqrt_bc2

    if use_weyl and B_blk is not None and n >= blk and blk in (16, 32, 64):
        n_rows = n // blk
        main_n = n_rows * blk
        tile_rows = 32
        grid = (triton.cdiv(n_rows, tile_rows),)
        _fused_rgoa_weyl_blk32_kernel[grid](
            p, g, v1, v2, B_blk.contiguous(),
            n_rows,
            float(lr_eff), float(wd_mult),
            float(b1), float(1.0 - b1),
            float(b2), float(1.0 - b2),
            float(eps_eff),
            int(rng_seed),
            NESTEROV=nesterov,
            USE_WEYL=True,
            BF16_SR_STATE=bf16_sr_state,
            IEEE_DOT=ieee_dot,
            TILE_ROWS=tile_rows,
            BLK=blk,
            num_warps=4,
        )
        rem = n - main_n
        if rem > 0:
            p_tail = p.view(-1)[main_n:]
            g_tail = g.view(-1)[main_n:]
            v1_tail = v1.view(-1)[main_n:]
            v2_tail = v2.view(-1)[main_n:]
            grid_t = (triton.cdiv(rem, 256),)
            _fused_rgoa_flat_kernel[grid_t](
                p_tail, g_tail, v1_tail, v2_tail,
                rem,
                float(lr_eff), float(wd_mult),
                float(b1), float(1.0 - b1),
                float(b2), float(1.0 - b2),
                float(eps_eff),
                int(rng_seed ^ 0x9E3779B9),
                NESTEROV=nesterov,
                BF16_SR_STATE=bf16_sr_state,
                BLOCK=256,
                num_warps=4,
            )
    else:
        grid = (triton.cdiv(n, 1024),)
        _fused_rgoa_flat_kernel[grid](
            p, g, v1, v2,
            n,
            float(lr_eff), float(wd_mult),
            float(b1), float(1.0 - b1),
            float(b2), float(1.0 - b2),
            float(eps_eff),
            int(rng_seed),
            NESTEROV=nesterov,
            BF16_SR_STATE=bf16_sr_state,
            BLOCK=1024,
            num_warps=4,
        )
