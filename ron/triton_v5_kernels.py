"""RON-v5 Fused Triton Kernels — Accelerating Post-Transformer `120U` + 4-Algebra Quartet!

CUDA-Graph safe, register-resident Triton kernels with exact FP32/BF16 autograd backward:
  1. `fused_alg4_prep(x, s_in, kind_id)`:
       Fuses `paired_rms_norm(x) -> * s_in -> 4x4 algebraic signed-perm basis (Hamilton / Split-Quat / Hermitian)
       -> permute/reshape to [M, 4, 4*g_in]` into ONE single Triton kernel (0 multiplies, 0 HBM permute copy!).
  2. `fused_alg4_out(zb, s_out, kind_id)`:
       Fuses `w_down` output-side `[M, 4, g_out*4] -> permute -> @ basis_out_flat -> * s_out -> [M, D_out]`
       into ONE single Triton kernel (0 HBM permute copy, 0 multiplies!).
  3. `fused_herm_phiq_gate(u, h, q_logit)`:
       Fuses all ~12 eager ops of `Hermitian + Phi_q` gating into ONE register-resident Triton kernel
       (fires TWICE per layer in `PostTransformer120UQuadBlock`, eliminating ~20 HBM buffers/layer!).
  4. `fused_bridge8_add_rmsnorm(z, x, B_dyn, scale, adjoint)`:
       Fuses dynamic 8x8 orthogonal bridge (`z @ B^T` or `z @ B`) + scaled residual add + `RMSNorm`
       into ONE single streaming Triton kernel (6x per block in `PostTransformer120UQuadBlock`!).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

# Integer kind IDs matching exact 4x4 signed-permutation bases in `ron/hetero_moe.py`
ALG4_HAMILTON = 0
ALG4_SPLIT_QUAT = 1
ALG4_HERMITIAN = 2

KIND_TO_ID = {
    "hamilton": ALG4_HAMILTON,
    "split_quat": ALG4_SPLIT_QUAT,
    "hermitian": ALG4_HERMITIAN,
}


if HAS_TRITON:
    # ==========================================================================
    # 1. Fused RMSNorm + in_scale + 4x4 Algebraic Basis Prep (Hamilton / Split / Herm)
    # ==========================================================================

    @triton.jit
    def _alg4_prep_fwd_kernel(
        x_ptr,
        sin_ptr,
        out_ptr,
        inv_rms_ptr,
        D: tl.constexpr,
        G: tl.constexpr,
        KIND: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        base = row * D + g * 4

        x0 = tl.load(x_ptr + base + 0, mask=mg, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1, mask=mg, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + 2, mask=mg, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base + 3, mask=mg, other=0.0).to(tl.float32)

        ss = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
        inv_rms = tl.rsqrt(ss / D + 1e-6)
        tl.store(inv_rms_ptr + row, inv_rms)

        s = tl.load(sin_ptr + g, mask=mg, other=0.0).to(tl.float32) * inv_rms
        a0 = x0 * s
        a1 = x1 * s
        a2 = x2 * s
        a3 = x3 * s

        # Output layout: [M, 4 (r), 4 (k), G] -> offset = row * (16*G) + r * (4*G) + k * G + g
        ob = row * (16 * G) + g
        stride_r = 4 * G

        # k = 0 (Identity) — identical across all 3 algebras
        tl.store(out_ptr + ob + 0 * stride_r + 0 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 1 * stride_r + 0 * G, a1, mask=mg)
        tl.store(out_ptr + ob + 2 * stride_r + 0 * G, a2, mask=mg)
        tl.store(out_ptr + ob + 3 * stride_r + 0 * G, a3, mask=mg)

        if KIND == 0:
            # Hamilton Quaternion: i=(-1,+0,-3,+2), j=(-2,+3,+0,-1), k=(-3,-2,+1,+0)
            tl.store(out_ptr + ob + 0 * stride_r + 1 * G, -a1, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 1 * G, a0, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 1 * G, -a3, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 1 * G, a2, mask=mg)

            tl.store(out_ptr + ob + 0 * stride_r + 2 * G, -a2, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 2 * G, a3, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 2 * G, a0, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 2 * G, -a1, mask=mg)

            tl.store(out_ptr + ob + 0 * stride_r + 3 * G, -a3, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 3 * G, -a2, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 3 * G, a1, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 3 * G, a0, mask=mg)
        elif KIND == 1:
            # Split-Quaternion M_2(R): i=(-1,+0,-3,+2), j=(+2,-3,+0,-1), k=(+3,+2,+1,+0)
            tl.store(out_ptr + ob + 0 * stride_r + 1 * G, -a1, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 1 * G, a0, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 1 * G, -a3, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 1 * G, a2, mask=mg)

            tl.store(out_ptr + ob + 0 * stride_r + 2 * G, a2, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 2 * G, -a3, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 2 * G, a0, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 2 * G, -a1, mask=mg)

            tl.store(out_ptr + ob + 0 * stride_r + 3 * G, a3, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 3 * G, a2, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 3 * G, a1, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 3 * G, a0, mask=mg)
        else:
            # Hermitian Pauli {I, sx, sy, sz}: sx=(+1,+0,+3,+2), sy=(+3,-2,-1,+0), sz=(+0,-1,+2,-3)
            tl.store(out_ptr + ob + 0 * stride_r + 1 * G, a1, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 1 * G, a0, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 1 * G, a3, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 1 * G, a2, mask=mg)

            tl.store(out_ptr + ob + 0 * stride_r + 2 * G, a3, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 2 * G, -a2, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 2 * G, -a1, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 2 * G, a0, mask=mg)

            tl.store(out_ptr + ob + 0 * stride_r + 3 * G, a0, mask=mg)
            tl.store(out_ptr + ob + 1 * stride_r + 3 * G, -a1, mask=mg)
            tl.store(out_ptr + ob + 2 * stride_r + 3 * G, a2, mask=mg)
            tl.store(out_ptr + ob + 3 * stride_r + 3 * G, -a3, mask=mg)

    @triton.jit
    def _alg4_prep_bwd_kernel(
        x_ptr,
        sin_ptr,
        inv_rms_ptr,
        dout_ptr,
        dx_ptr,
        dsin_rows_ptr,
        D: tl.constexpr,
        G: tl.constexpr,
        KIND: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        ob = row * (16 * G) + g
        sr = 4 * G

        # Load all 16 output grad lanes (r=0..3, k=0..3) and fold adjoint M_k^T in registers!
        d00 = tl.load(dout_ptr + ob + 0 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        d10 = tl.load(dout_ptr + ob + 1 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        d20 = tl.load(dout_ptr + ob + 2 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        d30 = tl.load(dout_ptr + ob + 3 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)

        d01 = tl.load(dout_ptr + ob + 0 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        d11 = tl.load(dout_ptr + ob + 1 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        d21 = tl.load(dout_ptr + ob + 2 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        d31 = tl.load(dout_ptr + ob + 3 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)

        d02 = tl.load(dout_ptr + ob + 0 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        d12 = tl.load(dout_ptr + ob + 1 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        d22 = tl.load(dout_ptr + ob + 2 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        d32 = tl.load(dout_ptr + ob + 3 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)

        d03 = tl.load(dout_ptr + ob + 0 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        d13 = tl.load(dout_ptr + ob + 1 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        d23 = tl.load(dout_ptr + ob + 2 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        d33 = tl.load(dout_ptr + ob + 3 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)

        if KIND == 0:
            da0 = d00 + d11 + d22 + d33
            da1 = d10 - d01 - d32 + d23
            da2 = d20 + d31 - d02 - d13
            da3 = d30 - d21 + d12 - d03
        elif KIND == 1:
            da0 = d00 + d11 + d22 + d33
            da1 = d10 - d01 - d32 + d23
            da2 = d20 + d31 + d02 + d13
            da3 = d30 - d21 - d12 + d03
        else:
            da0 = d00 + d11 + d32 + d03
            da1 = d10 + d01 - d22 - d13
            da2 = d20 + d31 - d12 + d23
            da3 = d30 + d21 + d02 - d33

        base = row * D + g * 4
        x0 = tl.load(x_ptr + base + 0, mask=mg, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1, mask=mg, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + 2, mask=mg, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base + 3, mask=mg, other=0.0).to(tl.float32)

        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
        s = tl.load(sin_ptr + g, mask=mg, other=0.0).to(tl.float32)

        # Gradient w.r.t. s_in[g] for this row (summed over rows after kernel -> zero atomic contention!)
        xn0, xn1, xn2, xn3 = x0 * inv_rms, x1 * inv_rms, x2 * inv_rms, x3 * inv_rms
        ds_row = da0 * xn0 + da1 * xn1 + da2 * xn2 + da3 * xn3
        tl.store(dsin_rows_ptr + row * G + g, ds_row, mask=mg)

        # RMSNorm backward: dx = inv_rms * (g_xn - xn * mean(g_xn * xn))
        gx0, gx1, gx2, gx3 = da0 * s, da1 * s, da2 * s, da3 * s
        dot = tl.sum(gx0 * xn0 + gx1 * xn1 + gx2 * xn2 + gx3 * xn3, axis=0) / D
        tl.store(dx_ptr + base + 0, inv_rms * (gx0 - xn0 * dot), mask=mg)
        tl.store(dx_ptr + base + 1, inv_rms * (gx1 - xn1 * dot), mask=mg)
        tl.store(dx_ptr + base + 2, inv_rms * (gx2 - xn2 * dot), mask=mg)
        tl.store(dx_ptr + base + 3, inv_rms * (gx3 - xn3 * dot), mask=mg)

    # ==========================================================================
    # 2. Fused w_down Output-Side 4x4 Algebraic Basis Fold + out_scale (Zero HBM Permute!)
    # ==========================================================================

    @triton.jit
    def _alg4_out_fwd_kernel(
        zb_ptr,
        sout_ptr,
        y_ptr,
        G: tl.constexpr,
        KIND: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """zb layout: [M, 4 (c), G, 4 (k)] -> y layout: [M, G, 4 (r)] multiplied by sout[G]."""
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        sc = 4 * G
        # Index into zb[row, c, g, k]: row*(16*G) + c*(4*G) + g*4 + k
        zb_base = row * (16 * G) + g * 4

        # Load c=0..3, k=0..3
        z00 = tl.load(zb_ptr + zb_base + 0 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        z10 = tl.load(zb_ptr + zb_base + 1 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        z20 = tl.load(zb_ptr + zb_base + 2 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        z30 = tl.load(zb_ptr + zb_base + 3 * sc + 0, mask=mg, other=0.0).to(tl.float32)

        z01 = tl.load(zb_ptr + zb_base + 0 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        z11 = tl.load(zb_ptr + zb_base + 1 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        z21 = tl.load(zb_ptr + zb_base + 2 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        z31 = tl.load(zb_ptr + zb_base + 3 * sc + 1, mask=mg, other=0.0).to(tl.float32)

        z02 = tl.load(zb_ptr + zb_base + 0 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        z12 = tl.load(zb_ptr + zb_base + 1 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        z22 = tl.load(zb_ptr + zb_base + 2 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        z32 = tl.load(zb_ptr + zb_base + 3 * sc + 2, mask=mg, other=0.0).to(tl.float32)

        z03 = tl.load(zb_ptr + zb_base + 0 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        z13 = tl.load(zb_ptr + zb_base + 1 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        z23 = tl.load(zb_ptr + zb_base + 2 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        z33 = tl.load(zb_ptr + zb_base + 3 * sc + 3, mask=mg, other=0.0).to(tl.float32)

        # y[r] = sum_{k, c} basis[k, r, c] * zb[c, k]
        if KIND == 0:
            y0 = z00 - z11 - z22 - z33
            y1 = z10 + z01 + z32 - z23
            y2 = z20 - z31 + z02 + z13
            y3 = z30 + z21 - z12 + z03
        elif KIND == 1:
            y0 = z00 - z11 + z22 + z33
            y1 = z10 + z01 - z32 + z23
            y2 = z20 - z31 + z02 + z13
            y3 = z30 + z21 - z12 + z03
        else:
            y0 = z00 + z11 + z32 + z03
            y1 = z10 + z01 - z22 - z13
            y2 = z20 + z31 - z12 + z23
            y3 = z30 + z21 + z02 - z33

        s = tl.load(sout_ptr + g, mask=mg, other=0.0).to(tl.float32)
        yb = row * (4 * G) + g * 4
        tl.store(y_ptr + yb + 0, y0 * s, mask=mg)
        tl.store(y_ptr + yb + 1, y1 * s, mask=mg)
        tl.store(y_ptr + yb + 2, y2 * s, mask=mg)
        tl.store(y_ptr + yb + 3, y3 * s, mask=mg)

    @triton.jit
    def _alg4_out_bwd_kernel(
        zb_ptr,
        sout_ptr,
        dy_ptr,
        dzb_ptr,
        dsout_rows_ptr,
        G: tl.constexpr,
        KIND: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        sc = 4 * G
        yb = row * (4 * G) + g * 4

        dy0 = tl.load(dy_ptr + yb + 0, mask=mg, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_ptr + yb + 1, mask=mg, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_ptr + yb + 2, mask=mg, other=0.0).to(tl.float32)
        dy3 = tl.load(dy_ptr + yb + 3, mask=mg, other=0.0).to(tl.float32)
        s = tl.load(sout_ptr + g, mask=mg, other=0.0).to(tl.float32)

        # First recompute unscaled y for ds_out (only 16 loads, zero saved buffer!)
        zb_base = row * (16 * G) + g * 4
        z00 = tl.load(zb_ptr + zb_base + 0 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        z10 = tl.load(zb_ptr + zb_base + 1 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        z20 = tl.load(zb_ptr + zb_base + 2 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        z30 = tl.load(zb_ptr + zb_base + 3 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        z01 = tl.load(zb_ptr + zb_base + 0 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        z11 = tl.load(zb_ptr + zb_base + 1 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        z21 = tl.load(zb_ptr + zb_base + 2 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        z31 = tl.load(zb_ptr + zb_base + 3 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        z02 = tl.load(zb_ptr + zb_base + 0 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        z12 = tl.load(zb_ptr + zb_base + 1 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        z22 = tl.load(zb_ptr + zb_base + 2 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        z32 = tl.load(zb_ptr + zb_base + 3 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        z03 = tl.load(zb_ptr + zb_base + 0 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        z13 = tl.load(zb_ptr + zb_base + 1 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        z23 = tl.load(zb_ptr + zb_base + 2 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        z33 = tl.load(zb_ptr + zb_base + 3 * sc + 3, mask=mg, other=0.0).to(tl.float32)

        if KIND == 0:
            y0 = z00 - z11 - z22 - z33
            y1 = z10 + z01 + z32 - z23
            y2 = z20 - z31 + z02 + z13
            y3 = z30 + z21 - z12 + z03
        elif KIND == 1:
            y0 = z00 - z11 + z22 + z33
            y1 = z10 + z01 - z32 + z23
            y2 = z20 - z31 + z02 + z13
            y3 = z30 + z21 - z12 + z03
        else:
            y0 = z00 + z11 + z32 + z03
            y1 = z10 + z01 - z22 - z13
            y2 = z20 + z31 - z12 + z23
            y3 = z30 + z21 + z02 - z33

        tl.store(dsout_rows_ptr + row * G + g, dy0 * y0 + dy1 * y1 + dy2 * y2 + dy3 * y3, mask=mg)

        u0, u1, u2, u3 = dy0 * s, dy1 * s, dy2 * s, dy3 * s
        # dzb[c, k] = sum_r basis[k, r, c] * u[r]
        # k = 0
        tl.store(dzb_ptr + zb_base + 0 * sc + 0, u0, mask=mg)
        tl.store(dzb_ptr + zb_base + 1 * sc + 0, u1, mask=mg)
        tl.store(dzb_ptr + zb_base + 2 * sc + 0, u2, mask=mg)
        tl.store(dzb_ptr + zb_base + 3 * sc + 0, u3, mask=mg)

        if KIND == 0:
            tl.store(dzb_ptr + zb_base + 0 * sc + 1, u1, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 1, -u0, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 1, u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 1, -u2, mask=mg)

            tl.store(dzb_ptr + zb_base + 0 * sc + 2, u2, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 2, -u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 2, -u0, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 2, u1, mask=mg)

            tl.store(dzb_ptr + zb_base + 0 * sc + 3, u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 3, u2, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 3, -u1, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 3, -u0, mask=mg)
        elif KIND == 1:
            tl.store(dzb_ptr + zb_base + 0 * sc + 1, u1, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 1, -u0, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 1, u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 1, -u2, mask=mg)

            tl.store(dzb_ptr + zb_base + 0 * sc + 2, u2, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 2, -u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 2, u0, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 2, -u1, mask=mg)

            tl.store(dzb_ptr + zb_base + 0 * sc + 3, u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 3, u2, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 3, u1, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 3, u0, mask=mg)
        else:
            tl.store(dzb_ptr + zb_base + 0 * sc + 1, u1, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 1, u0, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 1, u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 1, u2, mask=mg)

            tl.store(dzb_ptr + zb_base + 0 * sc + 2, u3, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 2, -u2, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 2, -u1, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 2, u0, mask=mg)

            tl.store(dzb_ptr + zb_base + 0 * sc + 3, u0, mask=mg)
            tl.store(dzb_ptr + zb_base + 1 * sc + 3, -u1, mask=mg)
            tl.store(dzb_ptr + zb_base + 2 * sc + 3, u2, mask=mg)
            tl.store(dzb_ptr + zb_base + 3 * sc + 3, -u3, mask=mg)

    # ==========================================================================
    # 3. Fused Hermitian + Phi_q Inner Gate (12 eager ops -> 1 register kernel!)
    # ==========================================================================

    @triton.jit
    def _herm_phiq_gate_fwd_kernel(
        u_ptr,
        h_ptr,
        ql_ptr,
        out_ptr,
        M,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        total = M * H
        m = offs < total
        col = offs % H
        q_idx = col // 4

        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ql = tl.load(ql_ptr + q_idx, mask=m, other=0.0).to(tl.float32)

        sig_q = 1.0 / (1.0 + tl.exp(-ql))
        q = sig_q * 0.90 + 0.05

        sig_u = 1.0 / (1.0 + tl.exp(-u))
        sig_h = 1.0 / (1.0 + tl.exp(-h))
        su = u * sig_u
        sh = h * sig_h

        add_b = 0.5 * (su + sh)
        mul_b = su * h
        env = 1.0 + tl.abs(su) + tl.abs(h)
        z = q * (tl.log(env) - env)
        curv = 1.0 / (1.0 + tl.exp(-z))
        w_raw = q + 0.25 * curv
        w = tl.minimum(tl.maximum(w_raw, 0.0), 1.0)
        y = (1.0 - w) * add_b + w * mul_b
        tl.store(out_ptr + offs, y, mask=m)

    @triton.jit
    def _herm_phiq_gate_bwd_kernel(
        u_ptr,
        h_ptr,
        ql_ptr,
        dy_ptr,
        du_ptr,
        dh_ptr,
        dql_rows_ptr,
        M,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        total = M * H
        m = offs < total
        col = offs % H
        q_idx = col // 4

        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ql = tl.load(ql_ptr + q_idx, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)

        sig_q = 1.0 / (1.0 + tl.exp(-ql))
        q = sig_q * 0.90 + 0.05

        sig_u = 1.0 / (1.0 + tl.exp(-u))
        sig_h = 1.0 / (1.0 + tl.exp(-h))
        su = u * sig_u
        sh = h * sig_h
        dsu_du = sig_u * (1.0 + u * (1.0 - sig_u))
        dsh_dh = sig_h * (1.0 + h * (1.0 - sig_h))

        add_b = 0.5 * (su + sh)
        mul_b = su * h
        env = 1.0 + tl.abs(su) + tl.abs(h)
        ln_env_m_env = tl.log(env) - env
        z = q * ln_env_m_env
        curv = 1.0 / (1.0 + tl.exp(-z))
        w_raw = q + 0.25 * curv
        in_rng = (w_raw > 0.0) & (w_raw < 1.0)
        w = tl.minimum(tl.maximum(w_raw, 0.0), 1.0)

        dw = tl.where(in_rng, dy * (mul_b - add_b), 0.0)
        dcurv = dw * 0.25
        dz = dcurv * curv * (1.0 - curv)
        denv = dz * q * (1.0 / env - 1.0)

        # Sign derivatives of |su| and |h|
        sgn_su = tl.where(su > 0.0, 1.0, tl.where(su < 0.0, -1.0, 0.0))
        sgn_h = tl.where(h > 0.0, 1.0, tl.where(h < 0.0, -1.0, 0.0))

        dsu = dy * (0.5 * (1.0 - w) + w * h) + denv * sgn_su
        du = dsu * dsu_du
        dh = dy * (0.5 * (1.0 - w) * dsh_dh + w * su) + denv * sgn_h

        dq = dw + dz * ln_env_m_env
        dql = dq * 0.90 * sig_q * (1.0 - sig_q)

        tl.store(du_ptr + offs, du, mask=m)
        tl.store(dh_ptr + offs, dh, mask=m)
        tl.store(dql_rows_ptr + offs, dql, mask=m)

    # ==========================================================================
    # 4. Fused 8x8 Canonical Bridge + Residual Add + RMSNorm (Streaming SRAM!)
    # ==========================================================================

    @triton.jit
    def _bridge8_add_rmsnorm_fwd_kernel(
        z_ptr,
        x_ptr,
        B_ptr,
        scale_ptr,
        out_ptr,
        inv_rms_ptr,
        D: tl.constexpr,
        G8: tl.constexpr,
        ADJOINT: tl.constexpr,
        SCALAR_SCALE: tl.constexpr,
        BLOCK_G8: tl.constexpr,
    ):
        """Computes out = RMSNorm(x + scale * (z @ B^T)) (or z @ B if ADJOINT=True) in ONE pass!"""
        row = tl.program_id(0)
        b_base = row * 64
        # Load row's 8x8 orthogonal bridge matrix [8, 8] into registers ONCE
        # Row vector z_g @ M where M = B^T (fwd: M[c, r] = B[r, c]) or M = B (adj: M[c, r] = B[c, r])
        g = tl.arange(0, BLOCK_G8)
        mg = g < G8
        offs_g = row * D + g * 8

        z0 = tl.load(z_ptr + offs_g + 0, mask=mg, other=0.0).to(tl.float32)
        z1 = tl.load(z_ptr + offs_g + 1, mask=mg, other=0.0).to(tl.float32)
        z2 = tl.load(z_ptr + offs_g + 2, mask=mg, other=0.0).to(tl.float32)
        z3 = tl.load(z_ptr + offs_g + 3, mask=mg, other=0.0).to(tl.float32)
        z4 = tl.load(z_ptr + offs_g + 4, mask=mg, other=0.0).to(tl.float32)
        z5 = tl.load(z_ptr + offs_g + 5, mask=mg, other=0.0).to(tl.float32)
        z6 = tl.load(z_ptr + offs_g + 6, mask=mg, other=0.0).to(tl.float32)
        z7 = tl.load(z_ptr + offs_g + 7, mask=mg, other=0.0).to(tl.float32)

        x0 = tl.load(x_ptr + offs_g + 0, mask=mg, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + offs_g + 1, mask=mg, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + offs_g + 2, mask=mg, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + offs_g + 3, mask=mg, other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + offs_g + 4, mask=mg, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + offs_g + 5, mask=mg, other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + offs_g + 6, mask=mg, other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + offs_g + 7, mask=mg, other=0.0).to(tl.float32)

        sc = tl.load(scale_ptr if SCALAR_SCALE else scale_ptr + row).to(tl.float32)

        # Helper indexing: if ADJOINT=0 -> B[r, c] = B_ptr[b_base + r*8 + c]; else B[c, r] = B_ptr[b_base + c*8 + r]
        # Compute 8 output lanes y0..y7 in registers!
        if ADJOINT == 0:
            r0 = (
                tl.load(B_ptr + b_base + 0) * z0 + tl.load(B_ptr + b_base + 1) * z1 + tl.load(B_ptr + b_base + 2) * z2 + tl.load(B_ptr + b_base + 3) * z3
                + tl.load(B_ptr + b_base + 4) * z4 + tl.load(B_ptr + b_base + 5) * z5 + tl.load(B_ptr + b_base + 6) * z6 + tl.load(B_ptr + b_base + 7) * z7
            )
            r1 = (
                tl.load(B_ptr + b_base + 8) * z0 + tl.load(B_ptr + b_base + 9) * z1 + tl.load(B_ptr + b_base + 10) * z2 + tl.load(B_ptr + b_base + 11) * z3
                + tl.load(B_ptr + b_base + 12) * z4 + tl.load(B_ptr + b_base + 13) * z5 + tl.load(B_ptr + b_base + 14) * z6 + tl.load(B_ptr + b_base + 15) * z7
            )
            r2 = (
                tl.load(B_ptr + b_base + 16) * z0 + tl.load(B_ptr + b_base + 17) * z1 + tl.load(B_ptr + b_base + 18) * z2 + tl.load(B_ptr + b_base + 19) * z3
                + tl.load(B_ptr + b_base + 20) * z4 + tl.load(B_ptr + b_base + 21) * z5 + tl.load(B_ptr + b_base + 22) * z6 + tl.load(B_ptr + b_base + 23) * z7
            )
            r3 = (
                tl.load(B_ptr + b_base + 24) * z0 + tl.load(B_ptr + b_base + 25) * z1 + tl.load(B_ptr + b_base + 26) * z2 + tl.load(B_ptr + b_base + 27) * z3
                + tl.load(B_ptr + b_base + 28) * z4 + tl.load(B_ptr + b_base + 29) * z5 + tl.load(B_ptr + b_base + 30) * z6 + tl.load(B_ptr + b_base + 31) * z7
            )
            r4 = (
                tl.load(B_ptr + b_base + 32) * z0 + tl.load(B_ptr + b_base + 33) * z1 + tl.load(B_ptr + b_base + 34) * z2 + tl.load(B_ptr + b_base + 35) * z3
                + tl.load(B_ptr + b_base + 36) * z4 + tl.load(B_ptr + b_base + 37) * z5 + tl.load(B_ptr + b_base + 38) * z6 + tl.load(B_ptr + b_base + 39) * z7
            )
            r5 = (
                tl.load(B_ptr + b_base + 40) * z0 + tl.load(B_ptr + b_base + 41) * z1 + tl.load(B_ptr + b_base + 42) * z2 + tl.load(B_ptr + b_base + 43) * z3
                + tl.load(B_ptr + b_base + 44) * z4 + tl.load(B_ptr + b_base + 45) * z5 + tl.load(B_ptr + b_base + 46) * z6 + tl.load(B_ptr + b_base + 47) * z7
            )
            r6 = (
                tl.load(B_ptr + b_base + 48) * z0 + tl.load(B_ptr + b_base + 49) * z1 + tl.load(B_ptr + b_base + 50) * z2 + tl.load(B_ptr + b_base + 51) * z3
                + tl.load(B_ptr + b_base + 52) * z4 + tl.load(B_ptr + b_base + 53) * z5 + tl.load(B_ptr + b_base + 54) * z6 + tl.load(B_ptr + b_base + 55) * z7
            )
            r7 = (
                tl.load(B_ptr + b_base + 56) * z0 + tl.load(B_ptr + b_base + 57) * z1 + tl.load(B_ptr + b_base + 58) * z2 + tl.load(B_ptr + b_base + 59) * z3
                + tl.load(B_ptr + b_base + 60) * z4 + tl.load(B_ptr + b_base + 61) * z5 + tl.load(B_ptr + b_base + 62) * z6 + tl.load(B_ptr + b_base + 63) * z7
            )
        else:
            r0 = (
                tl.load(B_ptr + b_base + 0) * z0 + tl.load(B_ptr + b_base + 8) * z1 + tl.load(B_ptr + b_base + 16) * z2 + tl.load(B_ptr + b_base + 24) * z3
                + tl.load(B_ptr + b_base + 32) * z4 + tl.load(B_ptr + b_base + 40) * z5 + tl.load(B_ptr + b_base + 48) * z6 + tl.load(B_ptr + b_base + 56) * z7
            )
            r1 = (
                tl.load(B_ptr + b_base + 1) * z0 + tl.load(B_ptr + b_base + 9) * z1 + tl.load(B_ptr + b_base + 17) * z2 + tl.load(B_ptr + b_base + 25) * z3
                + tl.load(B_ptr + b_base + 33) * z4 + tl.load(B_ptr + b_base + 41) * z5 + tl.load(B_ptr + b_base + 49) * z6 + tl.load(B_ptr + b_base + 57) * z7
            )
            r2 = (
                tl.load(B_ptr + b_base + 2) * z0 + tl.load(B_ptr + b_base + 10) * z1 + tl.load(B_ptr + b_base + 18) * z2 + tl.load(B_ptr + b_base + 26) * z3
                + tl.load(B_ptr + b_base + 34) * z4 + tl.load(B_ptr + b_base + 42) * z5 + tl.load(B_ptr + b_base + 50) * z6 + tl.load(B_ptr + b_base + 58) * z7
            )
            r3 = (
                tl.load(B_ptr + b_base + 3) * z0 + tl.load(B_ptr + b_base + 11) * z1 + tl.load(B_ptr + b_base + 19) * z2 + tl.load(B_ptr + b_base + 27) * z3
                + tl.load(B_ptr + b_base + 35) * z4 + tl.load(B_ptr + b_base + 43) * z5 + tl.load(B_ptr + b_base + 51) * z6 + tl.load(B_ptr + b_base + 59) * z7
            )
            r4 = (
                tl.load(B_ptr + b_base + 4) * z0 + tl.load(B_ptr + b_base + 12) * z1 + tl.load(B_ptr + b_base + 20) * z2 + tl.load(B_ptr + b_base + 28) * z3
                + tl.load(B_ptr + b_base + 36) * z4 + tl.load(B_ptr + b_base + 44) * z5 + tl.load(B_ptr + b_base + 52) * z6 + tl.load(B_ptr + b_base + 60) * z7
            )
            r5 = (
                tl.load(B_ptr + b_base + 5) * z0 + tl.load(B_ptr + b_base + 13) * z1 + tl.load(B_ptr + b_base + 21) * z2 + tl.load(B_ptr + b_base + 29) * z3
                + tl.load(B_ptr + b_base + 37) * z4 + tl.load(B_ptr + b_base + 45) * z5 + tl.load(B_ptr + b_base + 53) * z6 + tl.load(B_ptr + b_base + 61) * z7
            )
            r6 = (
                tl.load(B_ptr + b_base + 6) * z0 + tl.load(B_ptr + b_base + 14) * z1 + tl.load(B_ptr + b_base + 22) * z2 + tl.load(B_ptr + b_base + 30) * z3
                + tl.load(B_ptr + b_base + 38) * z4 + tl.load(B_ptr + b_base + 46) * z5 + tl.load(B_ptr + b_base + 54) * z6 + tl.load(B_ptr + b_base + 62) * z7
            )
            r7 = (
                tl.load(B_ptr + b_base + 7) * z0 + tl.load(B_ptr + b_base + 15) * z1 + tl.load(B_ptr + b_base + 23) * z2 + tl.load(B_ptr + b_base + 31) * z3
                + tl.load(B_ptr + b_base + 39) * z4 + tl.load(B_ptr + b_base + 47) * z5 + tl.load(B_ptr + b_base + 55) * z6 + tl.load(B_ptr + b_base + 63) * z7
            )

        y0, y1, y2, y3 = x0 + sc * r0, x1 + sc * r1, x2 + sc * r2, x3 + sc * r3
        y4, y5, y6, y7 = x4 + sc * r4, x5 + sc * r5, x6 + sc * r6, x7 + sc * r7

        ss = tl.sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 + y4 * y4 + y5 * y5 + y6 * y6 + y7 * y7, axis=0)
        inv_rms = tl.rsqrt(ss / D + 1e-6)
        tl.store(inv_rms_ptr + row, inv_rms)

        tl.store(out_ptr + offs_g + 0, y0 * inv_rms, mask=mg)
        tl.store(out_ptr + offs_g + 1, y1 * inv_rms, mask=mg)
        tl.store(out_ptr + offs_g + 2, y2 * inv_rms, mask=mg)
        tl.store(out_ptr + offs_g + 3, y3 * inv_rms, mask=mg)
        tl.store(out_ptr + offs_g + 4, y4 * inv_rms, mask=mg)
        tl.store(out_ptr + offs_g + 5, y5 * inv_rms, mask=mg)
        tl.store(out_ptr + offs_g + 6, y6 * inv_rms, mask=mg)
        tl.store(out_ptr + offs_g + 7, y7 * inv_rms, mask=mg)

    @triton.jit
    def _bridge8_rmsnorm_dz_bwd_kernel(
        B_ptr,
        scale_ptr,
        out_ptr,
        inv_rms_ptr,
        go_ptr,
        dx_ptr,
        dz_ptr,
        D: tl.constexpr,
        G8: tl.constexpr,
        ADJOINT: tl.constexpr,
        SCALAR_SCALE: tl.constexpr,
        BLOCK_G8: tl.constexpr,
    ):
        """Ultra-lean hybrid backward: computes dx = dy (RMSNorm bwd) AND dz = (sc*dy) @ B (or B^T)
        in ONE pass with only 1 reduction; leaves 8x8 dB = dy^T @ z to a single Tensor-Core GEMM!"""
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G8)
        mg = g < G8
        offs_g = row * D + g * 8
        b_base = row * 64

        yn0 = tl.load(out_ptr + offs_g + 0, mask=mg, other=0.0).to(tl.float32)
        yn1 = tl.load(out_ptr + offs_g + 1, mask=mg, other=0.0).to(tl.float32)
        yn2 = tl.load(out_ptr + offs_g + 2, mask=mg, other=0.0).to(tl.float32)
        yn3 = tl.load(out_ptr + offs_g + 3, mask=mg, other=0.0).to(tl.float32)
        yn4 = tl.load(out_ptr + offs_g + 4, mask=mg, other=0.0).to(tl.float32)
        yn5 = tl.load(out_ptr + offs_g + 5, mask=mg, other=0.0).to(tl.float32)
        yn6 = tl.load(out_ptr + offs_g + 6, mask=mg, other=0.0).to(tl.float32)
        yn7 = tl.load(out_ptr + offs_g + 7, mask=mg, other=0.0).to(tl.float32)

        go0 = tl.load(go_ptr + offs_g + 0, mask=mg, other=0.0).to(tl.float32)
        go1 = tl.load(go_ptr + offs_g + 1, mask=mg, other=0.0).to(tl.float32)
        go2 = tl.load(go_ptr + offs_g + 2, mask=mg, other=0.0).to(tl.float32)
        go3 = tl.load(go_ptr + offs_g + 3, mask=mg, other=0.0).to(tl.float32)
        go4 = tl.load(go_ptr + offs_g + 4, mask=mg, other=0.0).to(tl.float32)
        go5 = tl.load(go_ptr + offs_g + 5, mask=mg, other=0.0).to(tl.float32)
        go6 = tl.load(go_ptr + offs_g + 6, mask=mg, other=0.0).to(tl.float32)
        go7 = tl.load(go_ptr + offs_g + 7, mask=mg, other=0.0).to(tl.float32)

        inv_rms = tl.load(inv_rms_ptr + row)
        sc = tl.load(scale_ptr if SCALAR_SCALE else scale_ptr + row).to(tl.float32)

        dot = tl.sum(
            go0 * yn0 + go1 * yn1 + go2 * yn2 + go3 * yn3
            + go4 * yn4 + go5 * yn5 + go6 * yn6 + go7 * yn7,
            axis=0,
        ) / D

        dy0 = inv_rms * (go0 - yn0 * dot)
        dy1 = inv_rms * (go1 - yn1 * dot)
        dy2 = inv_rms * (go2 - yn2 * dot)
        dy3 = inv_rms * (go3 - yn3 * dot)
        dy4 = inv_rms * (go4 - yn4 * dot)
        dy5 = inv_rms * (go5 - yn5 * dot)
        dy6 = inv_rms * (go6 - yn6 * dot)
        dy7 = inv_rms * (go7 - yn7 * dot)

        tl.store(dx_ptr + offs_g + 0, dy0, mask=mg)
        tl.store(dx_ptr + offs_g + 1, dy1, mask=mg)
        tl.store(dx_ptr + offs_g + 2, dy2, mask=mg)
        tl.store(dx_ptr + offs_g + 3, dy3, mask=mg)
        tl.store(dx_ptr + offs_g + 4, dy4, mask=mg)
        tl.store(dx_ptr + offs_g + 5, dy5, mask=mg)
        tl.store(dx_ptr + offs_g + 6, dy6, mask=mg)
        tl.store(dx_ptr + offs_g + 7, dy7, mask=mg)

        s0, s1, s2, s3 = sc * dy0, sc * dy1, sc * dy2, sc * dy3
        s4, s5, s6, s7 = sc * dy4, sc * dy5, sc * dy6, sc * dy7

        if ADJOINT == 0:
            dz0 = (
                tl.load(B_ptr + b_base + 0) * s0 + tl.load(B_ptr + b_base + 8) * s1 + tl.load(B_ptr + b_base + 16) * s2 + tl.load(B_ptr + b_base + 24) * s3
                + tl.load(B_ptr + b_base + 32) * s4 + tl.load(B_ptr + b_base + 40) * s5 + tl.load(B_ptr + b_base + 48) * s6 + tl.load(B_ptr + b_base + 56) * s7
            )
            dz1 = (
                tl.load(B_ptr + b_base + 1) * s0 + tl.load(B_ptr + b_base + 9) * s1 + tl.load(B_ptr + b_base + 17) * s2 + tl.load(B_ptr + b_base + 25) * s3
                + tl.load(B_ptr + b_base + 33) * s4 + tl.load(B_ptr + b_base + 41) * s5 + tl.load(B_ptr + b_base + 49) * s6 + tl.load(B_ptr + b_base + 57) * s7
            )
            dz2 = (
                tl.load(B_ptr + b_base + 2) * s0 + tl.load(B_ptr + b_base + 10) * s1 + tl.load(B_ptr + b_base + 18) * s2 + tl.load(B_ptr + b_base + 26) * s3
                + tl.load(B_ptr + b_base + 34) * s4 + tl.load(B_ptr + b_base + 42) * s5 + tl.load(B_ptr + b_base + 50) * s6 + tl.load(B_ptr + b_base + 58) * s7
            )
            dz3 = (
                tl.load(B_ptr + b_base + 3) * s0 + tl.load(B_ptr + b_base + 11) * s1 + tl.load(B_ptr + b_base + 19) * s2 + tl.load(B_ptr + b_base + 27) * s3
                + tl.load(B_ptr + b_base + 35) * s4 + tl.load(B_ptr + b_base + 43) * s5 + tl.load(B_ptr + b_base + 51) * s6 + tl.load(B_ptr + b_base + 59) * s7
            )
            dz4 = (
                tl.load(B_ptr + b_base + 4) * s0 + tl.load(B_ptr + b_base + 12) * s1 + tl.load(B_ptr + b_base + 20) * s2 + tl.load(B_ptr + b_base + 28) * s3
                + tl.load(B_ptr + b_base + 36) * s4 + tl.load(B_ptr + b_base + 44) * s5 + tl.load(B_ptr + b_base + 52) * s6 + tl.load(B_ptr + b_base + 60) * s7
            )
            dz5 = (
                tl.load(B_ptr + b_base + 5) * s0 + tl.load(B_ptr + b_base + 13) * s1 + tl.load(B_ptr + b_base + 21) * s2 + tl.load(B_ptr + b_base + 29) * s3
                + tl.load(B_ptr + b_base + 37) * s4 + tl.load(B_ptr + b_base + 45) * s5 + tl.load(B_ptr + b_base + 53) * s6 + tl.load(B_ptr + b_base + 61) * s7
            )
            dz6 = (
                tl.load(B_ptr + b_base + 6) * s0 + tl.load(B_ptr + b_base + 14) * s1 + tl.load(B_ptr + b_base + 22) * s2 + tl.load(B_ptr + b_base + 30) * s3
                + tl.load(B_ptr + b_base + 38) * s4 + tl.load(B_ptr + b_base + 46) * s5 + tl.load(B_ptr + b_base + 54) * s6 + tl.load(B_ptr + b_base + 62) * s7
            )
            dz7 = (
                tl.load(B_ptr + b_base + 7) * s0 + tl.load(B_ptr + b_base + 15) * s1 + tl.load(B_ptr + b_base + 23) * s2 + tl.load(B_ptr + b_base + 31) * s3
                + tl.load(B_ptr + b_base + 39) * s4 + tl.load(B_ptr + b_base + 47) * s5 + tl.load(B_ptr + b_base + 55) * s6 + tl.load(B_ptr + b_base + 63) * s7
            )
        else:
            dz0 = (
                tl.load(B_ptr + b_base + 0) * s0 + tl.load(B_ptr + b_base + 1) * s1 + tl.load(B_ptr + b_base + 2) * s2 + tl.load(B_ptr + b_base + 3) * s3
                + tl.load(B_ptr + b_base + 4) * s4 + tl.load(B_ptr + b_base + 5) * s5 + tl.load(B_ptr + b_base + 6) * s6 + tl.load(B_ptr + b_base + 7) * s7
            )
            dz1 = (
                tl.load(B_ptr + b_base + 8) * s0 + tl.load(B_ptr + b_base + 9) * s1 + tl.load(B_ptr + b_base + 10) * s2 + tl.load(B_ptr + b_base + 11) * s3
                + tl.load(B_ptr + b_base + 12) * s4 + tl.load(B_ptr + b_base + 13) * s5 + tl.load(B_ptr + b_base + 14) * s6 + tl.load(B_ptr + b_base + 15) * s7
            )
            dz2 = (
                tl.load(B_ptr + b_base + 16) * s0 + tl.load(B_ptr + b_base + 17) * s1 + tl.load(B_ptr + b_base + 18) * s2 + tl.load(B_ptr + b_base + 19) * s3
                + tl.load(B_ptr + b_base + 20) * s4 + tl.load(B_ptr + b_base + 21) * s5 + tl.load(B_ptr + b_base + 22) * s6 + tl.load(B_ptr + b_base + 23) * s7
            )
            dz3 = (
                tl.load(B_ptr + b_base + 24) * s0 + tl.load(B_ptr + b_base + 25) * s1 + tl.load(B_ptr + b_base + 26) * s2 + tl.load(B_ptr + b_base + 27) * s3
                + tl.load(B_ptr + b_base + 28) * s4 + tl.load(B_ptr + b_base + 29) * s5 + tl.load(B_ptr + b_base + 30) * s6 + tl.load(B_ptr + b_base + 31) * s7
            )
            dz4 = (
                tl.load(B_ptr + b_base + 32) * s0 + tl.load(B_ptr + b_base + 33) * s1 + tl.load(B_ptr + b_base + 34) * s2 + tl.load(B_ptr + b_base + 35) * s3
                + tl.load(B_ptr + b_base + 36) * s4 + tl.load(B_ptr + b_base + 37) * s5 + tl.load(B_ptr + b_base + 38) * s6 + tl.load(B_ptr + b_base + 39) * s7
            )
            dz5 = (
                tl.load(B_ptr + b_base + 40) * s0 + tl.load(B_ptr + b_base + 41) * s1 + tl.load(B_ptr + b_base + 42) * s2 + tl.load(B_ptr + b_base + 43) * s3
                + tl.load(B_ptr + b_base + 44) * s4 + tl.load(B_ptr + b_base + 45) * s5 + tl.load(B_ptr + b_base + 46) * s6 + tl.load(B_ptr + b_base + 47) * s7
            )
            dz6 = (
                tl.load(B_ptr + b_base + 48) * s0 + tl.load(B_ptr + b_base + 49) * s1 + tl.load(B_ptr + b_base + 50) * s2 + tl.load(B_ptr + b_base + 51) * s3
                + tl.load(B_ptr + b_base + 52) * s4 + tl.load(B_ptr + b_base + 53) * s5 + tl.load(B_ptr + b_base + 54) * s6 + tl.load(B_ptr + b_base + 55) * s7
            )
            dz7 = (
                tl.load(B_ptr + b_base + 56) * s0 + tl.load(B_ptr + b_base + 57) * s1 + tl.load(B_ptr + b_base + 58) * s2 + tl.load(B_ptr + b_base + 59) * s3
                + tl.load(B_ptr + b_base + 60) * s4 + tl.load(B_ptr + b_base + 61) * s5 + tl.load(B_ptr + b_base + 62) * s6 + tl.load(B_ptr + b_base + 63) * s7
            )

        tl.store(dz_ptr + offs_g + 0, dz0, mask=mg)
        tl.store(dz_ptr + offs_g + 1, dz1, mask=mg)
        tl.store(dz_ptr + offs_g + 2, dz2, mask=mg)
        tl.store(dz_ptr + offs_g + 3, dz3, mask=mg)
        tl.store(dz_ptr + offs_g + 4, dz4, mask=mg)
        tl.store(dz_ptr + offs_g + 5, dz5, mask=mg)
        tl.store(dz_ptr + offs_g + 6, dz6, mask=mg)
        tl.store(dz_ptr + offs_g + 7, dz7, mask=mg)

    # ==========================================================================
    # 5. Fused Ternary STE Quantization Kernel (Zero Backward Compute!)
    # ==========================================================================

    @triton.jit
    def _ternary_quant_fwd_kernel(
        w_ptr,
        gamma_ptr,
        out_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        g = tl.maximum(tl.load(gamma_ptr).to(tl.float32), 1e-6)
        w = tl.load(w_ptr + idx, mask=m, other=0.0).to(tl.float32)
        scaled = w / g
        # Match PyTorch round-half-to-even (rint / nearbyint) via tl.extra.cuda.libdevice.rint
        q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(scaled), -1.0), 1.0) * g
        tl.store(out_ptr + idx, q, mask=m)


# ==============================================================================
# PyTorch Autograd Function Wrappers (CUDA-Graph Safe + CPU/Fallback Parity!)
# ==============================================================================


class _FusedAlg4PrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, s_in: torch.Tensor, kind_id: int) -> torch.Tensor:
        lead = x.shape[:-1]
        D = x.shape[-1]
        G = D // 4
        M = x.numel() // D
        xc = x.contiguous().view(M, D)
        sc = s_in.contiguous()
        out = torch.empty((M, 4, 4 * G), device=x.device, dtype=x.dtype)
        inv_rms = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_G = triton.next_power_of_2(G)
        _alg4_prep_fwd_kernel[(M,)](xc, sc, out, inv_rms, D=D, G=G, KIND=kind_id, BLOCK_G=BLOCK_G)
        ctx.save_for_backward(xc, sc, inv_rms)
        ctx.kind_id = kind_id
        ctx.lead = lead
        return out.view(*lead, 4, 4 * G)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, sc, inv_rms = ctx.saved_tensors
        M, D = xc.shape
        G = D // 4
        go = grad_out.contiguous().view(M, 4, 4 * G)
        dx = torch.empty_like(xc)
        dsin_rows = torch.empty((M, G), device=xc.device, dtype=torch.float32)
        BLOCK_G = triton.next_power_of_2(G)
        _alg4_prep_bwd_kernel[(M,)](xc, sc, inv_rms, go, dx, dsin_rows, D=D, G=G, KIND=ctx.kind_id, BLOCK_G=BLOCK_G)
        dsin = dsin_rows.sum(dim=0).to(sc.dtype)
        return dx.view(*ctx.lead, D), dsin, None


class _FusedAlg4OutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, zb: torch.Tensor, s_out: torch.Tensor, kind_id: int) -> torch.Tensor:
        # zb: [*lead, 4, g_out * 4] -> y: [*lead, g_out * 4]
        lead = zb.shape[:-2]
        D_out = zb.shape[-1]
        G = D_out // 4
        M = zb.numel() // (4 * D_out)
        zbc = zb.contiguous().view(M, 4, D_out)
        sc = s_out.contiguous()
        y = torch.empty((M, D_out), device=zb.device, dtype=zb.dtype)
        BLOCK_G = triton.next_power_of_2(G)
        _alg4_out_fwd_kernel[(M,)](zbc, sc, y, G=G, KIND=kind_id, BLOCK_G=BLOCK_G)
        ctx.save_for_backward(zbc, sc)
        ctx.kind_id = kind_id
        ctx.lead = lead
        return y.view(*lead, D_out)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        zbc, sc = ctx.saved_tensors
        M, _, D_out = zbc.shape
        G = D_out // 4
        gy = grad_y.contiguous().view(M, D_out)
        dzb = torch.empty_like(zbc)
        dsout_rows = torch.empty((M, G), device=zbc.device, dtype=torch.float32)
        BLOCK_G = triton.next_power_of_2(G)
        _alg4_out_bwd_kernel[(M,)](zbc, sc, gy, dzb, dsout_rows, G=G, KIND=ctx.kind_id, BLOCK_G=BLOCK_G)
        dsout = dsout_rows.sum(dim=0).to(sc.dtype)
        return dzb.view(*ctx.lead, 4, D_out), dsout, None


class _FusedHermPhiQGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor, h: torch.Tensor, q_logit: torch.Tensor) -> torch.Tensor:
        H = u.shape[-1]
        M = u.numel() // H
        uc, hc, qc = u.contiguous(), h.contiguous(), q_logit.contiguous()
        out = torch.empty_like(uc)
        BLOCK = 256
        grid = ((M * H + BLOCK - 1) // BLOCK,)
        _herm_phiq_gate_fwd_kernel[grid](uc, hc, qc, out, M, H=H, BLOCK=BLOCK)
        ctx.save_for_backward(uc, hc, qc)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        uc, hc, qc = ctx.saved_tensors
        H = uc.shape[-1]
        M = uc.numel() // H
        go = grad_out.contiguous()
        du = torch.empty_like(uc)
        dh = torch.empty_like(hc)
        dql_full = torch.empty((M, H), device=uc.device, dtype=torch.float32)
        BLOCK = 256
        grid = ((M * H + BLOCK - 1) // BLOCK,)
        _herm_phiq_gate_bwd_kernel[grid](uc, hc, qc, go, du, dh, dql_full, M, H=H, BLOCK=BLOCK)
        dql = dql_full.view(M, H // 4, 4).sum(dim=(0, 2)).to(qc.dtype)
        return du, dh, dql


class _FusedBridge8AddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, x: torch.Tensor, B_dyn: torch.Tensor, scale: torch.Tensor, adjoint: bool) -> torch.Tensor:
        lead = z.shape[:-1]
        D = z.shape[-1]
        G8 = D // 8
        M = z.numel() // D
        zc = z.contiguous().view(M, D)
        xc = x.contiguous().view(M, D)
        Bc = B_dyn.contiguous().view(M, 8, 8).to(torch.float32)
        scalar_scale = scale.numel() == 1
        scc = scale.contiguous().view(-1).to(torch.float32)
        out = torch.empty((M, D), device=z.device, dtype=z.dtype)
        inv_rms = torch.empty((M,), device=z.device, dtype=torch.float32)
        BLOCK_G8 = triton.next_power_of_2(G8)
        _bridge8_add_rmsnorm_fwd_kernel[(M,)](
            zc, xc, Bc, scc, out, inv_rms, D=D, G8=G8, ADJOINT=1 if adjoint else 0, SCALAR_SCALE=1 if scalar_scale else 0, BLOCK_G8=BLOCK_G8
        )
        ctx.save_for_backward(zc, xc, Bc, scc, out, inv_rms)
        ctx.adjoint = adjoint
        ctx.scalar_scale = scalar_scale
        ctx.lead = lead
        ctx.scale_shape = scale.shape
        ctx.B_dtype = B_dyn.dtype
        ctx.scale_dtype = scale.dtype
        return out.view(*lead, D)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        zc, xc, Bc, scc, out, inv_rms = ctx.saved_tensors
        M, D = zc.shape
        G8 = D // 8
        go = grad_out.contiguous().view(M, D)
        dx = torch.empty_like(xc)
        dz = torch.empty_like(zc)
        BLOCK_G8 = triton.next_power_of_2(G8)
        _bridge8_rmsnorm_dz_bwd_kernel[(M,)](
            Bc,
            scc,
            out,
            inv_rms,
            go,
            dx,
            dz,
            D=D,
            G8=G8,
            ADJOINT=1 if ctx.adjoint else 0,
            SCALAR_SCALE=1 if ctx.scalar_scale else 0,
            BLOCK_G8=BLOCK_G8,
        )

        # Single Tensor-Core batched GEMM for U = dy^T @ z (or z^T @ dy) + Frobenius identity dsc = <U, B>
        dt_mm = zc.dtype if zc.dtype == dx.dtype else (torch.bfloat16 if torch.bfloat16 in (zc.dtype, dx.dtype) else torch.float32)
        z8 = zc.to(dt_mm).view(M, G8, 8)
        dy8 = dx.to(dt_mm).view(M, G8, 8)
        if not ctx.adjoint:
            U = torch.matmul(dy8.transpose(-1, -2), z8).float()  # [M, 8, 8]
        else:
            U = torch.matmul(z8.transpose(-1, -2), dy8).float()  # [M, 8, 8]

        sc_b = scc.view(1, 1, 1) if ctx.scalar_scale else scc.view(M, 1, 1)
        dB = sc_b * U
        dsc_rows = (U * Bc).sum(dim=(-1, -2))  # [M]
        if ctx.scalar_scale:
            dsc = dsc_rows.sum().reshape(ctx.scale_shape).to(ctx.scale_dtype)
        else:
            dsc = dsc_rows.reshape(ctx.scale_shape).to(ctx.scale_dtype)
        return (
            dz.view(*ctx.lead, D),
            dx.view(*ctx.lead, D),
            dB.view(*ctx.lead, 8, 8).to(ctx.B_dtype),
            dsc,
            None,
        )


class _FusedTernarySTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ctx.w_dtype = w.dtype
        wc = w.contiguous()
        N = wc.numel()
        gamma = wc.abs().mean()
        out = torch.empty(wc.shape, device=wc.device, dtype=out_dtype)
        BLOCK = 1024
        grid = ((N + BLOCK - 1) // BLOCK,)
        _ternary_quant_fwd_kernel[grid](wc, gamma, out, N, BLOCK=BLOCK)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # Exact Straight-Through Estimator: d(w + (q - w).detach()) / dw == I (zero backward compute!)
        return grad_out.to(ctx.w_dtype), None


def fused_ternary_ste(w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if HAS_TRITON and w.is_cuda:
        return _FusedTernarySTEFn.apply(w, out_dtype)
    gamma = w.detach().abs().mean().clamp(min=1e-6)
    q = (w / gamma).round().clamp(-1.0, 1.0) * gamma
    return (w + (q - w).detach()).to(out_dtype)


def fused_alg4_prep(x: torch.Tensor, s_in: torch.Tensor, kind: str) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda and kind in KIND_TO_ID and x.shape[-1] <= 4096:
        return _FusedAlg4PrepFn.apply(x, s_in, KIND_TO_ID[kind])
    raise RuntimeError("fused_alg4_prep requires CUDA + Triton + 4x4 algebraic kind")


def fused_alg4_out(zb: torch.Tensor, s_out: torch.Tensor, kind: str) -> torch.Tensor:
    if HAS_TRITON and zb.is_cuda and kind in KIND_TO_ID and zb.shape[-1] <= 4096:
        return _FusedAlg4OutFn.apply(zb, s_out, KIND_TO_ID[kind])
    raise RuntimeError("fused_alg4_out requires CUDA + Triton + 4x4 algebraic kind")


def fused_herm_phiq_gate(u: torch.Tensor, h: torch.Tensor, q_logit: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and u.is_cuda:
        return _FusedHermPhiQGateFn.apply(u, h, q_logit)
    q = (torch.sigmoid(q_logit) * 0.90 + 0.05).repeat_interleave(4).to(u.dtype)
    s_u = F.silu(u)
    add_branch = 0.5 * (s_u + F.silu(h))
    mul_branch = s_u * h
    env = (1.0 + s_u.abs() + h.abs()).float()
    curv = torch.sigmoid(q.float() * (torch.log(env) - env)).to(u.dtype)
    w_mul = (q + 0.25 * curv).clamp(0.0, 1.0)
    return (1.0 - w_mul) * add_branch + w_mul * mul_branch


def fused_bridge8_add_rmsnorm(
    z: torch.Tensor, x: torch.Tensor, B_dyn: torch.Tensor, scale: torch.Tensor, adjoint: bool = False
) -> torch.Tensor:
    if HAS_TRITON and z.is_cuda and z.shape[-1] <= 4096:
        return _FusedBridge8AddRMSNormFn.apply(z, x, B_dyn, scale, adjoint)
    B, T, D = z.shape
    m = B_dyn if adjoint else B_dyn.transpose(-1, -2)
    zb = torch.matmul(z.reshape(B, T, D // 8, 8), m.to(z.dtype)).reshape(B, T, D)
    sc = scale.to(z.dtype)
    while sc.ndim < zb.ndim:
        sc = sc.unsqueeze(-1) if sc.ndim > 0 else sc
    return F.rms_norm(x + sc * zb, (D,), eps=1e-6)
