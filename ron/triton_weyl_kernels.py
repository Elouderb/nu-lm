"""Fused Register-Resident Triton Kernels for Weyl N=4 (K=8, 8x8) & DFT-4 Dual-Domain SwiGLU!

Zero-multiply signed-permutation basis transforms + radix-4 DFT butterflies with exact FP32/BF16 backward:
  1. `fused_weyl8_prep(x, s_in)`:
       Fuses `RMSNorm(x) * s_in -> Weyl N=4 K=8 (8x8) signed-perm basis -> [M, 8, 8*G]` in ONE Triton kernel!
  2. `fused_weyl8_out(zb, s_out)`:
       Fuses `w_down` output-side `[M, 8, G*8] -> permute -> @ basis_out_flat -> * s_out -> [M, D_out]` in ONE kernel!
  3. `fused_dft4_dual_swiglu(u, h)`:
       Fuses `chunk(2)` + standard `SiLU(u1)*h1` + radix-4 DFT butterfly `F^dagger(SiLU(F u2) * (F h2))` + `cat`
       into ONE register-resident Triton kernel (ZERO `F_mat` matmuls, ZERO intermediate buffers, ZERO `cat` copy!).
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


if HAS_TRITON:
    # ==========================================================================
    # 1. Fused RMSNorm + s_in + Weyl N=4 K=8 (8x8) Prep Kernel
    # ==========================================================================

    @triton.jit
    def _weyl8_prep_fwd_kernel(
        x_ptr,
        sin_ptr,
        out_ptr,
        inv_rms_ptr,
        D: tl.constexpr,
        G: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        base = row * D + g * 8

        x0 = tl.load(x_ptr + base + 0, mask=mg, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1, mask=mg, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + 2, mask=mg, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base + 3, mask=mg, other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + base + 4, mask=mg, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + base + 5, mask=mg, other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + base + 6, mask=mg, other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + base + 7, mask=mg, other=0.0).to(tl.float32)

        ss = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7, axis=0)
        inv_rms = tl.rsqrt(ss / D + 1e-6)
        tl.store(inv_rms_ptr + row, inv_rms)

        s = tl.load(sin_ptr + g, mask=mg, other=0.0).to(tl.float32) * inv_rms
        a0, a1, a2, a3 = x0 * s, x1 * s, x2 * s, x3 * s
        a4, a5, a6, a7 = x4 * s, x5 * s, x6 * s, x7 * s

        # Output layout: [M, 8 (r), 8 (k), G] -> offset = row * (64*G) + r * (8*G) + k * G + g
        ob = row * (64 * G) + g
        sr = 8 * G

        # k=0: (+a0, +a1, +a2, +a3, +a4, +a5, +a6, +a7)
        tl.store(out_ptr + ob + 0 * sr + 0 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 0 * G, a1, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 0 * G, a2, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 0 * G, a3, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 0 * G, a4, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 0 * G, a5, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 0 * G, a6, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 0 * G, a7, mask=mg)

        # k=1: (+a3, +a0, +a1, +a2, +a7, +a4, +a5, +a6)
        tl.store(out_ptr + ob + 0 * sr + 1 * G, a3, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 1 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 1 * G, a1, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 1 * G, a2, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 1 * G, a7, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 1 * G, a4, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 1 * G, a5, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 1 * G, a6, mask=mg)

        # k=2: (+a2, +a3, +a0, +a1, +a6, +a7, +a4, +a5)
        tl.store(out_ptr + ob + 0 * sr + 2 * G, a2, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 2 * G, a3, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 2 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 2 * G, a1, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 2 * G, a6, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 2 * G, a7, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 2 * G, a4, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 2 * G, a5, mask=mg)

        # k=3: (+a1, +a2, +a3, +a0, +a5, +a6, +a7, +a4)
        tl.store(out_ptr + ob + 0 * sr + 3 * G, a1, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 3 * G, a2, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 3 * G, a3, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 3 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 3 * G, a5, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 3 * G, a6, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 3 * G, a7, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 3 * G, a4, mask=mg)

        # k=4: (+a0, -a5, -a2, +a7, +a4, +a1, -a6, -a3)
        tl.store(out_ptr + ob + 0 * sr + 4 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 4 * G, -a5, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 4 * G, -a2, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 4 * G, a7, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 4 * G, a4, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 4 * G, a1, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 4 * G, -a6, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 4 * G, -a3, mask=mg)

        # k=5: (+a0, -a1, +a2, -a3, +a4, -a5, +a6, -a7)
        tl.store(out_ptr + ob + 0 * sr + 5 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 5 * G, -a1, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 5 * G, a2, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 5 * G, -a3, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 5 * G, a4, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 5 * G, -a5, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 5 * G, a6, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 5 * G, -a7, mask=mg)

        # k=6: (+a7, +a0, -a5, -a2, -a3, +a4, +a1, -a6)
        tl.store(out_ptr + ob + 0 * sr + 6 * G, a7, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 6 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 6 * G, -a5, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 6 * G, -a2, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 6 * G, -a3, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 6 * G, a4, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 6 * G, a1, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 6 * G, -a6, mask=mg)

        # k=7: (-a3, +a0, -a1, +a2, -a7, +a4, -a5, +a6)
        tl.store(out_ptr + ob + 0 * sr + 7 * G, -a3, mask=mg)
        tl.store(out_ptr + ob + 1 * sr + 7 * G, a0, mask=mg)
        tl.store(out_ptr + ob + 2 * sr + 7 * G, -a1, mask=mg)
        tl.store(out_ptr + ob + 3 * sr + 7 * G, a2, mask=mg)
        tl.store(out_ptr + ob + 4 * sr + 7 * G, -a7, mask=mg)
        tl.store(out_ptr + ob + 5 * sr + 7 * G, a4, mask=mg)
        tl.store(out_ptr + ob + 6 * sr + 7 * G, -a5, mask=mg)
        tl.store(out_ptr + ob + 7 * sr + 7 * G, a6, mask=mg)

    @triton.jit
    def _weyl8_prep_bwd_kernel(
        x_ptr,
        sin_ptr,
        inv_rms_ptr,
        dout_ptr,
        dx_ptr,
        dsin_rows_ptr,
        D: tl.constexpr,
        G: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        ob = row * (64 * G) + g
        sr = 8 * G

        # k=0
        da0 = tl.load(dout_ptr + ob + 0 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        da1 = tl.load(dout_ptr + ob + 1 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        da2 = tl.load(dout_ptr + ob + 2 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        da3 = tl.load(dout_ptr + ob + 3 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        da4 = tl.load(dout_ptr + ob + 4 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        da5 = tl.load(dout_ptr + ob + 5 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        da6 = tl.load(dout_ptr + ob + 6 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)
        da7 = tl.load(dout_ptr + ob + 7 * sr + 0 * G, mask=mg, other=0.0).to(tl.float32)

        # k=1: da0+=g1, da1+=g2, da2+=g3, da3+=g0, da4+=g5, da5+=g6, da6+=g7, da7+=g4
        da3 += tl.load(dout_ptr + ob + 0 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        da0 += tl.load(dout_ptr + ob + 1 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        da1 += tl.load(dout_ptr + ob + 2 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        da2 += tl.load(dout_ptr + ob + 3 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        da7 += tl.load(dout_ptr + ob + 4 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        da4 += tl.load(dout_ptr + ob + 5 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        da5 += tl.load(dout_ptr + ob + 6 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)
        da6 += tl.load(dout_ptr + ob + 7 * sr + 1 * G, mask=mg, other=0.0).to(tl.float32)

        # k=2: da0+=g2, da1+=g3, da2+=g0, da3+=g1, da4+=g6, da5+=g7, da6+=g4, da7+=g5
        da2 += tl.load(dout_ptr + ob + 0 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        da3 += tl.load(dout_ptr + ob + 1 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        da0 += tl.load(dout_ptr + ob + 2 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        da1 += tl.load(dout_ptr + ob + 3 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        da6 += tl.load(dout_ptr + ob + 4 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        da7 += tl.load(dout_ptr + ob + 5 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        da4 += tl.load(dout_ptr + ob + 6 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)
        da5 += tl.load(dout_ptr + ob + 7 * sr + 2 * G, mask=mg, other=0.0).to(tl.float32)

        # k=3: da0+=g3, da1+=g0, da2+=g1, da3+=g2, da4+=g7, da5+=g4, da6+=g5, da7+=g6
        da1 += tl.load(dout_ptr + ob + 0 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        da2 += tl.load(dout_ptr + ob + 1 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        da3 += tl.load(dout_ptr + ob + 2 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        da0 += tl.load(dout_ptr + ob + 3 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        da5 += tl.load(dout_ptr + ob + 4 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        da6 += tl.load(dout_ptr + ob + 5 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        da7 += tl.load(dout_ptr + ob + 6 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)
        da4 += tl.load(dout_ptr + ob + 7 * sr + 3 * G, mask=mg, other=0.0).to(tl.float32)

        # k=4: da0+=g0, da5-=g1, da2-=g2, da7+=g3, da4+=g4, da1+=g5, da6-=g6, da3-=g7
        da0 += tl.load(dout_ptr + ob + 0 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)
        da5 -= tl.load(dout_ptr + ob + 1 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)
        da2 -= tl.load(dout_ptr + ob + 2 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)
        da7 += tl.load(dout_ptr + ob + 3 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)
        da4 += tl.load(dout_ptr + ob + 4 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)
        da1 += tl.load(dout_ptr + ob + 5 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)
        da6 -= tl.load(dout_ptr + ob + 6 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)
        da3 -= tl.load(dout_ptr + ob + 7 * sr + 4 * G, mask=mg, other=0.0).to(tl.float32)

        # k=5: da0+=g0, da1-=g1, da2+=g2, da3-=g3, da4+=g4, da5-=g5, da6+=g6, da7-=g7
        da0 += tl.load(dout_ptr + ob + 0 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)
        da1 -= tl.load(dout_ptr + ob + 1 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)
        da2 += tl.load(dout_ptr + ob + 2 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)
        da3 -= tl.load(dout_ptr + ob + 3 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)
        da4 += tl.load(dout_ptr + ob + 4 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)
        da5 -= tl.load(dout_ptr + ob + 5 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)
        da6 += tl.load(dout_ptr + ob + 6 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)
        da7 -= tl.load(dout_ptr + ob + 7 * sr + 5 * G, mask=mg, other=0.0).to(tl.float32)

        # k=6: da7+=g0, da0+=g1, da5-=g2, da2-=g3, da3-=g4, da4+=g5, da1+=g6, da6-=g7
        da7 += tl.load(dout_ptr + ob + 0 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)
        da0 += tl.load(dout_ptr + ob + 1 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)
        da5 -= tl.load(dout_ptr + ob + 2 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)
        da2 -= tl.load(dout_ptr + ob + 3 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)
        da3 -= tl.load(dout_ptr + ob + 4 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)
        da4 += tl.load(dout_ptr + ob + 5 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)
        da1 += tl.load(dout_ptr + ob + 6 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)
        da6 -= tl.load(dout_ptr + ob + 7 * sr + 6 * G, mask=mg, other=0.0).to(tl.float32)

        # k=7: da3-=g0, da0+=g1, da1-=g2, da2+=g3, da7-=g4, da4+=g5, da5-=g6, da6+=g7
        da3 -= tl.load(dout_ptr + ob + 0 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)
        da0 += tl.load(dout_ptr + ob + 1 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)
        da1 -= tl.load(dout_ptr + ob + 2 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)
        da2 += tl.load(dout_ptr + ob + 3 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)
        da7 -= tl.load(dout_ptr + ob + 4 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)
        da4 += tl.load(dout_ptr + ob + 5 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)
        da5 -= tl.load(dout_ptr + ob + 6 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)
        da6 += tl.load(dout_ptr + ob + 7 * sr + 7 * G, mask=mg, other=0.0).to(tl.float32)

        base = row * D + g * 8
        inv_rms = tl.load(inv_rms_ptr + row)
        s = tl.load(sin_ptr + g, mask=mg, other=0.0).to(tl.float32)

        x0 = tl.load(x_ptr + base + 0, mask=mg, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1, mask=mg, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + 2, mask=mg, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base + 3, mask=mg, other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + base + 4, mask=mg, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + base + 5, mask=mg, other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + base + 6, mask=mg, other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + base + 7, mask=mg, other=0.0).to(tl.float32)

        xn0, xn1, xn2, xn3 = x0 * inv_rms, x1 * inv_rms, x2 * inv_rms, x3 * inv_rms
        xn4, xn5, xn6, xn7 = x4 * inv_rms, x5 * inv_rms, x6 * inv_rms, x7 * inv_rms

        dsin_g = (
            da0 * xn0 + da1 * xn1 + da2 * xn2 + da3 * xn3
            + da4 * xn4 + da5 * xn5 + da6 * xn6 + da7 * xn7
        )
        tl.store(dsin_rows_ptr + row * G + g, dsin_g, mask=mg)

        dxn0, dxn1, dxn2, dxn3 = da0 * s, da1 * s, da2 * s, da3 * s
        dxn4, dxn5, dxn6, dxn7 = da4 * s, da5 * s, da6 * s, da7 * s
        dot = tl.sum(
            dxn0 * xn0 + dxn1 * xn1 + dxn2 * xn2 + dxn3 * xn3
            + dxn4 * xn4 + dxn5 * xn5 + dxn6 * xn6 + dxn7 * xn7,
            axis=0,
        ) / D

        tl.store(dx_ptr + base + 0, inv_rms * (dxn0 - xn0 * dot), mask=mg)
        tl.store(dx_ptr + base + 1, inv_rms * (dxn1 - xn1 * dot), mask=mg)
        tl.store(dx_ptr + base + 2, inv_rms * (dxn2 - xn2 * dot), mask=mg)
        tl.store(dx_ptr + base + 3, inv_rms * (dxn3 - xn3 * dot), mask=mg)
        tl.store(dx_ptr + base + 4, inv_rms * (dxn4 - xn4 * dot), mask=mg)
        tl.store(dx_ptr + base + 5, inv_rms * (dxn5 - xn5 * dot), mask=mg)
        tl.store(dx_ptr + base + 6, inv_rms * (dxn6 - xn6 * dot), mask=mg)
        tl.store(dx_ptr + base + 7, inv_rms * (dxn7 - xn7 * dot), mask=mg)

    # ==========================================================================
    # 2. Fused Weyl N=4 K=8 (8x8) Output-Side Fold + s_out Kernel (`w_down`)
    # ==========================================================================

    @triton.jit
    def _weyl8_out_fwd_kernel(
        zb_ptr,
        sout_ptr,
        y_ptr,
        G: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        # zb: [M, 8 (c), G * 8 (g*8 + k)] -> y: [M, G * 8 (g*8 + r)]
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        D = 8 * G
        zb_row = row * (8 * D) + g * 8
        sc = D  # stride across c dimension

        # Accumulate y[g, r] = sum_k sgn(k, r) * zb[perm(k, r), g*8 + k]
        # k=0: (+0, +1, +2, +3, +4, +5, +6, +7)
        y0 = tl.load(zb_ptr + zb_row + 0 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        y1 = tl.load(zb_ptr + zb_row + 1 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        y2 = tl.load(zb_ptr + zb_row + 2 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        y3 = tl.load(zb_ptr + zb_row + 3 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        y4 = tl.load(zb_ptr + zb_row + 4 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        y5 = tl.load(zb_ptr + zb_row + 5 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        y6 = tl.load(zb_ptr + zb_row + 6 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        y7 = tl.load(zb_ptr + zb_row + 7 * sc + 0, mask=mg, other=0.0).to(tl.float32)

        # k=1: (+3, +0, +1, +2, +7, +4, +5, +6)
        y0 += tl.load(zb_ptr + zb_row + 3 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        y1 += tl.load(zb_ptr + zb_row + 0 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        y2 += tl.load(zb_ptr + zb_row + 1 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        y3 += tl.load(zb_ptr + zb_row + 2 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        y4 += tl.load(zb_ptr + zb_row + 7 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        y5 += tl.load(zb_ptr + zb_row + 4 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        y6 += tl.load(zb_ptr + zb_row + 5 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        y7 += tl.load(zb_ptr + zb_row + 6 * sc + 1, mask=mg, other=0.0).to(tl.float32)

        # k=2: (+2, +3, +0, +1, +6, +7, +4, +5)
        y0 += tl.load(zb_ptr + zb_row + 2 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        y1 += tl.load(zb_ptr + zb_row + 3 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        y2 += tl.load(zb_ptr + zb_row + 0 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        y3 += tl.load(zb_ptr + zb_row + 1 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        y4 += tl.load(zb_ptr + zb_row + 6 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        y5 += tl.load(zb_ptr + zb_row + 7 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        y6 += tl.load(zb_ptr + zb_row + 4 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        y7 += tl.load(zb_ptr + zb_row + 5 * sc + 2, mask=mg, other=0.0).to(tl.float32)

        # k=3: (+1, +2, +3, +0, +5, +6, +7, +4)
        y0 += tl.load(zb_ptr + zb_row + 1 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        y1 += tl.load(zb_ptr + zb_row + 2 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        y2 += tl.load(zb_ptr + zb_row + 3 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        y3 += tl.load(zb_ptr + zb_row + 0 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        y4 += tl.load(zb_ptr + zb_row + 5 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        y5 += tl.load(zb_ptr + zb_row + 6 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        y6 += tl.load(zb_ptr + zb_row + 7 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        y7 += tl.load(zb_ptr + zb_row + 4 * sc + 3, mask=mg, other=0.0).to(tl.float32)

        # k=4: (+0, -5, -2, +7, +4, +1, -6, -3)
        y0 += tl.load(zb_ptr + zb_row + 0 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        y1 -= tl.load(zb_ptr + zb_row + 5 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        y2 -= tl.load(zb_ptr + zb_row + 2 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        y3 += tl.load(zb_ptr + zb_row + 7 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        y4 += tl.load(zb_ptr + zb_row + 4 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        y5 += tl.load(zb_ptr + zb_row + 1 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        y6 -= tl.load(zb_ptr + zb_row + 6 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        y7 -= tl.load(zb_ptr + zb_row + 3 * sc + 4, mask=mg, other=0.0).to(tl.float32)

        # k=5: (+0, -1, +2, -3, +4, -5, +6, -7)
        y0 += tl.load(zb_ptr + zb_row + 0 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        y1 -= tl.load(zb_ptr + zb_row + 1 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        y2 += tl.load(zb_ptr + zb_row + 2 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        y3 -= tl.load(zb_ptr + zb_row + 3 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        y4 += tl.load(zb_ptr + zb_row + 4 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        y5 -= tl.load(zb_ptr + zb_row + 5 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        y6 += tl.load(zb_ptr + zb_row + 6 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        y7 -= tl.load(zb_ptr + zb_row + 7 * sc + 5, mask=mg, other=0.0).to(tl.float32)

        # k=6: (+7, +0, -5, -2, -3, +4, +1, -6)
        y0 += tl.load(zb_ptr + zb_row + 7 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        y1 += tl.load(zb_ptr + zb_row + 0 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        y2 -= tl.load(zb_ptr + zb_row + 5 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        y3 -= tl.load(zb_ptr + zb_row + 2 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        y4 -= tl.load(zb_ptr + zb_row + 3 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        y5 += tl.load(zb_ptr + zb_row + 4 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        y6 += tl.load(zb_ptr + zb_row + 1 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        y7 -= tl.load(zb_ptr + zb_row + 6 * sc + 6, mask=mg, other=0.0).to(tl.float32)

        # k=7: (-3, +0, -1, +2, -7, +4, -5, +6)
        y0 -= tl.load(zb_ptr + zb_row + 3 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        y1 += tl.load(zb_ptr + zb_row + 0 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        y2 -= tl.load(zb_ptr + zb_row + 1 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        y3 += tl.load(zb_ptr + zb_row + 2 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        y4 -= tl.load(zb_ptr + zb_row + 7 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        y5 += tl.load(zb_ptr + zb_row + 4 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        y6 -= tl.load(zb_ptr + zb_row + 5 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        y7 += tl.load(zb_ptr + zb_row + 6 * sc + 7, mask=mg, other=0.0).to(tl.float32)

        s = tl.load(sout_ptr + g, mask=mg, other=0.0).to(tl.float32)
        yb = row * D + g * 8
        tl.store(y_ptr + yb + 0, y0 * s, mask=mg)
        tl.store(y_ptr + yb + 1, y1 * s, mask=mg)
        tl.store(y_ptr + yb + 2, y2 * s, mask=mg)
        tl.store(y_ptr + yb + 3, y3 * s, mask=mg)
        tl.store(y_ptr + yb + 4, y4 * s, mask=mg)
        tl.store(y_ptr + yb + 5, y5 * s, mask=mg)
        tl.store(y_ptr + yb + 6, y6 * s, mask=mg)
        tl.store(y_ptr + yb + 7, y7 * s, mask=mg)

    @triton.jit
    def _weyl8_out_bwd_kernel(
        zb_ptr,
        sout_ptr,
        gy_ptr,
        dzb_ptr,
        dsout_rows_ptr,
        G: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.arange(0, BLOCK_G)
        mg = g < G
        D = 8 * G
        yb = row * D + g * 8
        zb_row = row * (8 * D) + g * 8
        sc = D

        gy0 = tl.load(gy_ptr + yb + 0, mask=mg, other=0.0).to(tl.float32)
        gy1 = tl.load(gy_ptr + yb + 1, mask=mg, other=0.0).to(tl.float32)
        gy2 = tl.load(gy_ptr + yb + 2, mask=mg, other=0.0).to(tl.float32)
        gy3 = tl.load(gy_ptr + yb + 3, mask=mg, other=0.0).to(tl.float32)
        gy4 = tl.load(gy_ptr + yb + 4, mask=mg, other=0.0).to(tl.float32)
        gy5 = tl.load(gy_ptr + yb + 5, mask=mg, other=0.0).to(tl.float32)
        gy6 = tl.load(gy_ptr + yb + 6, mask=mg, other=0.0).to(tl.float32)
        gy7 = tl.load(gy_ptr + yb + 7, mask=mg, other=0.0).to(tl.float32)

        # Recompute unscaled y for ds_out AND write dzb = sgn(k, r) * (s * gy[r])
        s = tl.load(sout_ptr + g, mask=mg, other=0.0).to(tl.float32)
        u0, u1, u2, u3 = gy0 * s, gy1 * s, gy2 * s, gy3 * s
        u4, u5, u6, u7 = gy4 * s, gy5 * s, gy6 * s, gy7 * s

        # k=0: (+0, +1, +2, +3, +4, +5, +6, +7)
        ds = (
            gy0 * tl.load(zb_ptr + zb_row + 0 * sc + 0, mask=mg, other=0.0).to(tl.float32)
            + gy1 * tl.load(zb_ptr + zb_row + 1 * sc + 0, mask=mg, other=0.0).to(tl.float32)
            + gy2 * tl.load(zb_ptr + zb_row + 2 * sc + 0, mask=mg, other=0.0).to(tl.float32)
            + gy3 * tl.load(zb_ptr + zb_row + 3 * sc + 0, mask=mg, other=0.0).to(tl.float32)
            + gy4 * tl.load(zb_ptr + zb_row + 4 * sc + 0, mask=mg, other=0.0).to(tl.float32)
            + gy5 * tl.load(zb_ptr + zb_row + 5 * sc + 0, mask=mg, other=0.0).to(tl.float32)
            + gy6 * tl.load(zb_ptr + zb_row + 6 * sc + 0, mask=mg, other=0.0).to(tl.float32)
            + gy7 * tl.load(zb_ptr + zb_row + 7 * sc + 0, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 0 * sc + 0, u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 1 * sc + 0, u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 2 * sc + 0, u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 3 * sc + 0, u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 0, u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 0, u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 0, u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 7 * sc + 0, u7, mask=mg)

        # k=1: (+3, +0, +1, +2, +7, +4, +5, +6)
        ds += (
            gy0 * tl.load(zb_ptr + zb_row + 3 * sc + 1, mask=mg, other=0.0).to(tl.float32)
            + gy1 * tl.load(zb_ptr + zb_row + 0 * sc + 1, mask=mg, other=0.0).to(tl.float32)
            + gy2 * tl.load(zb_ptr + zb_row + 1 * sc + 1, mask=mg, other=0.0).to(tl.float32)
            + gy3 * tl.load(zb_ptr + zb_row + 2 * sc + 1, mask=mg, other=0.0).to(tl.float32)
            + gy4 * tl.load(zb_ptr + zb_row + 7 * sc + 1, mask=mg, other=0.0).to(tl.float32)
            + gy5 * tl.load(zb_ptr + zb_row + 4 * sc + 1, mask=mg, other=0.0).to(tl.float32)
            + gy6 * tl.load(zb_ptr + zb_row + 5 * sc + 1, mask=mg, other=0.0).to(tl.float32)
            + gy7 * tl.load(zb_ptr + zb_row + 6 * sc + 1, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 3 * sc + 1, u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 0 * sc + 1, u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 1 * sc + 1, u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 2 * sc + 1, u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 7 * sc + 1, u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 1, u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 1, u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 1, u7, mask=mg)

        # k=2: (+2, +3, +0, +1, +6, +7, +4, +5)
        ds += (
            gy0 * tl.load(zb_ptr + zb_row + 2 * sc + 2, mask=mg, other=0.0).to(tl.float32)
            + gy1 * tl.load(zb_ptr + zb_row + 3 * sc + 2, mask=mg, other=0.0).to(tl.float32)
            + gy2 * tl.load(zb_ptr + zb_row + 0 * sc + 2, mask=mg, other=0.0).to(tl.float32)
            + gy3 * tl.load(zb_ptr + zb_row + 1 * sc + 2, mask=mg, other=0.0).to(tl.float32)
            + gy4 * tl.load(zb_ptr + zb_row + 6 * sc + 2, mask=mg, other=0.0).to(tl.float32)
            + gy5 * tl.load(zb_ptr + zb_row + 7 * sc + 2, mask=mg, other=0.0).to(tl.float32)
            + gy6 * tl.load(zb_ptr + zb_row + 4 * sc + 2, mask=mg, other=0.0).to(tl.float32)
            + gy7 * tl.load(zb_ptr + zb_row + 5 * sc + 2, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 2 * sc + 2, u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 3 * sc + 2, u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 0 * sc + 2, u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 1 * sc + 2, u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 2, u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 7 * sc + 2, u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 2, u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 2, u7, mask=mg)

        # k=3: (+1, +2, +3, +0, +5, +6, +7, +4)
        ds += (
            gy0 * tl.load(zb_ptr + zb_row + 1 * sc + 3, mask=mg, other=0.0).to(tl.float32)
            + gy1 * tl.load(zb_ptr + zb_row + 2 * sc + 3, mask=mg, other=0.0).to(tl.float32)
            + gy2 * tl.load(zb_ptr + zb_row + 3 * sc + 3, mask=mg, other=0.0).to(tl.float32)
            + gy3 * tl.load(zb_ptr + zb_row + 0 * sc + 3, mask=mg, other=0.0).to(tl.float32)
            + gy4 * tl.load(zb_ptr + zb_row + 5 * sc + 3, mask=mg, other=0.0).to(tl.float32)
            + gy5 * tl.load(zb_ptr + zb_row + 6 * sc + 3, mask=mg, other=0.0).to(tl.float32)
            + gy6 * tl.load(zb_ptr + zb_row + 7 * sc + 3, mask=mg, other=0.0).to(tl.float32)
            + gy7 * tl.load(zb_ptr + zb_row + 4 * sc + 3, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 1 * sc + 3, u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 2 * sc + 3, u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 3 * sc + 3, u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 0 * sc + 3, u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 3, u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 3, u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 7 * sc + 3, u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 3, u7, mask=mg)

        # k=4: (+0, -5, -2, +7, +4, +1, -6, -3)
        ds += (
            gy0 * tl.load(zb_ptr + zb_row + 0 * sc + 4, mask=mg, other=0.0).to(tl.float32)
            - gy1 * tl.load(zb_ptr + zb_row + 5 * sc + 4, mask=mg, other=0.0).to(tl.float32)
            - gy2 * tl.load(zb_ptr + zb_row + 2 * sc + 4, mask=mg, other=0.0).to(tl.float32)
            + gy3 * tl.load(zb_ptr + zb_row + 7 * sc + 4, mask=mg, other=0.0).to(tl.float32)
            + gy4 * tl.load(zb_ptr + zb_row + 4 * sc + 4, mask=mg, other=0.0).to(tl.float32)
            + gy5 * tl.load(zb_ptr + zb_row + 1 * sc + 4, mask=mg, other=0.0).to(tl.float32)
            - gy6 * tl.load(zb_ptr + zb_row + 6 * sc + 4, mask=mg, other=0.0).to(tl.float32)
            - gy7 * tl.load(zb_ptr + zb_row + 3 * sc + 4, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 0 * sc + 4, u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 4, -u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 2 * sc + 4, -u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 7 * sc + 4, u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 4, u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 1 * sc + 4, u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 4, -u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 3 * sc + 4, -u7, mask=mg)

        # k=5: (+0, -1, +2, -3, +4, -5, +6, -7)
        ds += (
            gy0 * tl.load(zb_ptr + zb_row + 0 * sc + 5, mask=mg, other=0.0).to(tl.float32)
            - gy1 * tl.load(zb_ptr + zb_row + 1 * sc + 5, mask=mg, other=0.0).to(tl.float32)
            + gy2 * tl.load(zb_ptr + zb_row + 2 * sc + 5, mask=mg, other=0.0).to(tl.float32)
            - gy3 * tl.load(zb_ptr + zb_row + 3 * sc + 5, mask=mg, other=0.0).to(tl.float32)
            + gy4 * tl.load(zb_ptr + zb_row + 4 * sc + 5, mask=mg, other=0.0).to(tl.float32)
            - gy5 * tl.load(zb_ptr + zb_row + 5 * sc + 5, mask=mg, other=0.0).to(tl.float32)
            + gy6 * tl.load(zb_ptr + zb_row + 6 * sc + 5, mask=mg, other=0.0).to(tl.float32)
            - gy7 * tl.load(zb_ptr + zb_row + 7 * sc + 5, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 0 * sc + 5, u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 1 * sc + 5, -u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 2 * sc + 5, u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 3 * sc + 5, -u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 5, u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 5, -u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 5, u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 7 * sc + 5, -u7, mask=mg)

        # k=6: (+7, +0, -5, -2, -3, +4, +1, -6)
        ds += (
            gy0 * tl.load(zb_ptr + zb_row + 7 * sc + 6, mask=mg, other=0.0).to(tl.float32)
            + gy1 * tl.load(zb_ptr + zb_row + 0 * sc + 6, mask=mg, other=0.0).to(tl.float32)
            - gy2 * tl.load(zb_ptr + zb_row + 5 * sc + 6, mask=mg, other=0.0).to(tl.float32)
            - gy3 * tl.load(zb_ptr + zb_row + 2 * sc + 6, mask=mg, other=0.0).to(tl.float32)
            - gy4 * tl.load(zb_ptr + zb_row + 3 * sc + 6, mask=mg, other=0.0).to(tl.float32)
            + gy5 * tl.load(zb_ptr + zb_row + 4 * sc + 6, mask=mg, other=0.0).to(tl.float32)
            + gy6 * tl.load(zb_ptr + zb_row + 1 * sc + 6, mask=mg, other=0.0).to(tl.float32)
            - gy7 * tl.load(zb_ptr + zb_row + 6 * sc + 6, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 7 * sc + 6, u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 0 * sc + 6, u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 6, -u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 2 * sc + 6, -u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 3 * sc + 6, -u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 6, u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 1 * sc + 6, u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 6, -u7, mask=mg)

        # k=7: (-3, +0, -1, +2, -7, +4, -5, +6)
        ds += (
            - gy0 * tl.load(zb_ptr + zb_row + 3 * sc + 7, mask=mg, other=0.0).to(tl.float32)
            + gy1 * tl.load(zb_ptr + zb_row + 0 * sc + 7, mask=mg, other=0.0).to(tl.float32)
            - gy2 * tl.load(zb_ptr + zb_row + 1 * sc + 7, mask=mg, other=0.0).to(tl.float32)
            + gy3 * tl.load(zb_ptr + zb_row + 2 * sc + 7, mask=mg, other=0.0).to(tl.float32)
            - gy4 * tl.load(zb_ptr + zb_row + 7 * sc + 7, mask=mg, other=0.0).to(tl.float32)
            + gy5 * tl.load(zb_ptr + zb_row + 4 * sc + 7, mask=mg, other=0.0).to(tl.float32)
            - gy6 * tl.load(zb_ptr + zb_row + 5 * sc + 7, mask=mg, other=0.0).to(tl.float32)
            + gy7 * tl.load(zb_ptr + zb_row + 6 * sc + 7, mask=mg, other=0.0).to(tl.float32)
        )
        tl.store(dzb_ptr + zb_row + 3 * sc + 7, -u0, mask=mg)
        tl.store(dzb_ptr + zb_row + 0 * sc + 7, u1, mask=mg)
        tl.store(dzb_ptr + zb_row + 1 * sc + 7, -u2, mask=mg)
        tl.store(dzb_ptr + zb_row + 2 * sc + 7, u3, mask=mg)
        tl.store(dzb_ptr + zb_row + 7 * sc + 7, -u4, mask=mg)
        tl.store(dzb_ptr + zb_row + 4 * sc + 7, u5, mask=mg)
        tl.store(dzb_ptr + zb_row + 5 * sc + 7, -u6, mask=mg)
        tl.store(dzb_ptr + zb_row + 6 * sc + 7, u7, mask=mg)

        tl.store(dsout_rows_ptr + row * G + g, ds, mask=mg)

    # ==========================================================================
    # 3. Fused DFT-4 Dual-Domain SwiGLU Kernel (`fused_dft4_dual_swiglu`)
    # ==========================================================================

    @triton.jit
    def _dft4_fwd(x0, x1, x2, x3, x4, x5, x6, x7):
        p02 = x0 + x2; m02 = x0 - x2
        p13 = x1 + x3; m13 = x1 - x3
        p46 = x4 + x6; m46 = x4 - x6
        p57 = x5 + x7; m57 = x5 - x7
        return (
            0.5 * (p02 + p13),
            0.5 * (m02 + m57),
            0.5 * (p02 - p13),
            0.5 * (m02 - m57),
            0.5 * (p46 + p57),
            0.5 * (m46 - m13),
            0.5 * (p46 - p57),
            0.5 * (m46 + m13),
        )

    @triton.jit
    def _dft4_inv(y0, y1, y2, y3, y4, y5, y6, y7):
        p02 = y0 + y2; m02 = y0 - y2
        p13 = y1 + y3; m13 = y1 - y3
        p46 = y4 + y6; m46 = y4 - y6
        p57 = y5 + y7; m57 = y5 - y7
        return (
            0.5 * (p02 + p13),
            0.5 * (m02 - m57),
            0.5 * (p02 - p13),
            0.5 * (m02 + m57),
            0.5 * (p46 + p57),
            0.5 * (m46 + m13),
            0.5 * (p46 - p57),
            0.5 * (m46 - m13),
        )

    @triton.jit
    def _silu_f32(x):
        return x * tl.sigmoid(x)

    @triton.jit
    def _dft4_dual_swiglu_fwd_kernel(
        uh_ptr,
        out_ptr,
        M,
        H: tl.constexpr,
        G_HALF: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        # 2D tiled grid (M, cdiv(G_HALF, BLOCK_G)) with BLOCK_G=32 -> ZERO register spills at any width H!
        row = tl.program_id(0)
        tile = tl.program_id(1)
        g = tile * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < G_HALF
        half = H // 2

        u_base1 = row * (2 * H) + g * 8
        h_base1 = u_base1 + H
        o_base1 = row * H + g * 8

        # Standard half (8 lanes per group)
        for j in tl.static_range(8):
            u1 = tl.load(uh_ptr + u_base1 + j, mask=mg, other=0.0).to(tl.float32)
            h1 = tl.load(uh_ptr + h_base1 + j, mask=mg, other=0.0).to(tl.float32)
            tl.store(out_ptr + o_base1 + j, _silu_f32(u1) * h1, mask=mg)

        # Dual DFT-4 half
        u_base2 = u_base1 + half
        h_base2 = h_base1 + half
        o_base2 = o_base1 + half

        u0 = tl.load(uh_ptr + u_base2 + 0, mask=mg, other=0.0).to(tl.float32)
        u1 = tl.load(uh_ptr + u_base2 + 1, mask=mg, other=0.0).to(tl.float32)
        u2 = tl.load(uh_ptr + u_base2 + 2, mask=mg, other=0.0).to(tl.float32)
        u3 = tl.load(uh_ptr + u_base2 + 3, mask=mg, other=0.0).to(tl.float32)
        u4 = tl.load(uh_ptr + u_base2 + 4, mask=mg, other=0.0).to(tl.float32)
        u5 = tl.load(uh_ptr + u_base2 + 5, mask=mg, other=0.0).to(tl.float32)
        u6 = tl.load(uh_ptr + u_base2 + 6, mask=mg, other=0.0).to(tl.float32)
        u7 = tl.load(uh_ptr + u_base2 + 7, mask=mg, other=0.0).to(tl.float32)

        h0 = tl.load(uh_ptr + h_base2 + 0, mask=mg, other=0.0).to(tl.float32)
        h1 = tl.load(uh_ptr + h_base2 + 1, mask=mg, other=0.0).to(tl.float32)
        h2 = tl.load(uh_ptr + h_base2 + 2, mask=mg, other=0.0).to(tl.float32)
        h3 = tl.load(uh_ptr + h_base2 + 3, mask=mg, other=0.0).to(tl.float32)
        h4 = tl.load(uh_ptr + h_base2 + 4, mask=mg, other=0.0).to(tl.float32)
        h5 = tl.load(uh_ptr + h_base2 + 5, mask=mg, other=0.0).to(tl.float32)
        h6 = tl.load(uh_ptr + h_base2 + 6, mask=mg, other=0.0).to(tl.float32)
        h7 = tl.load(uh_ptr + h_base2 + 7, mask=mg, other=0.0).to(tl.float32)

        uf0, uf1, uf2, uf3, uf4, uf5, uf6, uf7 = _dft4_fwd(u0, u1, u2, u3, u4, u5, u6, u7)
        hf0, hf1, hf2, hf3, hf4, hf5, hf6, hf7 = _dft4_fwd(h0, h1, h2, h3, h4, h5, h6, h7)

        m0 = _silu_f32(uf0) * hf0
        m1 = _silu_f32(uf1) * hf1
        m2 = _silu_f32(uf2) * hf2
        m3 = _silu_f32(uf3) * hf3
        m4 = _silu_f32(uf4) * hf4
        m5 = _silu_f32(uf5) * hf5
        m6 = _silu_f32(uf6) * hf6
        m7 = _silu_f32(uf7) * hf7

        y0, y1, y2, y3, y4, y5, y6, y7 = _dft4_inv(m0, m1, m2, m3, m4, m5, m6, m7)
        tl.store(out_ptr + o_base2 + 0, y0, mask=mg)
        tl.store(out_ptr + o_base2 + 1, y1, mask=mg)
        tl.store(out_ptr + o_base2 + 2, y2, mask=mg)
        tl.store(out_ptr + o_base2 + 3, y3, mask=mg)
        tl.store(out_ptr + o_base2 + 4, y4, mask=mg)
        tl.store(out_ptr + o_base2 + 5, y5, mask=mg)
        tl.store(out_ptr + o_base2 + 6, y6, mask=mg)
        tl.store(out_ptr + o_base2 + 7, y7, mask=mg)

    @triton.jit
    def _dft4_dual_swiglu_bwd_kernel(
        uh_ptr,
        go_ptr,
        duh_ptr,
        M,
        H: tl.constexpr,
        G_HALF: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        g = tile * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = g < G_HALF
        half = H // 2

        u_base1 = row * (2 * H) + g * 8
        h_base1 = u_base1 + H
        o_base1 = row * H + g * 8

        # Standard half backward
        for j in tl.static_range(8):
            u1 = tl.load(uh_ptr + u_base1 + j, mask=mg, other=0.0).to(tl.float32)
            h1 = tl.load(uh_ptr + h_base1 + j, mask=mg, other=0.0).to(tl.float32)
            go1 = tl.load(go_ptr + o_base1 + j, mask=mg, other=0.0).to(tl.float32)
            sig = tl.sigmoid(u1)
            su = u1 * sig
            dsu = sig * (1.0 + u1 * (1.0 - sig))
            tl.store(duh_ptr + u_base1 + j, go1 * h1 * dsu, mask=mg)
            tl.store(duh_ptr + h_base1 + j, go1 * su, mask=mg)

        # Dual DFT-4 half backward
        u_base2 = u_base1 + half
        h_base2 = h_base1 + half
        o_base2 = o_base1 + half

        u0 = tl.load(uh_ptr + u_base2 + 0, mask=mg, other=0.0).to(tl.float32)
        u1 = tl.load(uh_ptr + u_base2 + 1, mask=mg, other=0.0).to(tl.float32)
        u2 = tl.load(uh_ptr + u_base2 + 2, mask=mg, other=0.0).to(tl.float32)
        u3 = tl.load(uh_ptr + u_base2 + 3, mask=mg, other=0.0).to(tl.float32)
        u4 = tl.load(uh_ptr + u_base2 + 4, mask=mg, other=0.0).to(tl.float32)
        u5 = tl.load(uh_ptr + u_base2 + 5, mask=mg, other=0.0).to(tl.float32)
        u6 = tl.load(uh_ptr + u_base2 + 6, mask=mg, other=0.0).to(tl.float32)
        u7 = tl.load(uh_ptr + u_base2 + 7, mask=mg, other=0.0).to(tl.float32)

        h0 = tl.load(uh_ptr + h_base2 + 0, mask=mg, other=0.0).to(tl.float32)
        h1 = tl.load(uh_ptr + h_base2 + 1, mask=mg, other=0.0).to(tl.float32)
        h2 = tl.load(uh_ptr + h_base2 + 2, mask=mg, other=0.0).to(tl.float32)
        h3 = tl.load(uh_ptr + h_base2 + 3, mask=mg, other=0.0).to(tl.float32)
        h4 = tl.load(uh_ptr + h_base2 + 4, mask=mg, other=0.0).to(tl.float32)
        h5 = tl.load(uh_ptr + h_base2 + 5, mask=mg, other=0.0).to(tl.float32)
        h6 = tl.load(uh_ptr + h_base2 + 6, mask=mg, other=0.0).to(tl.float32)
        h7 = tl.load(uh_ptr + h_base2 + 7, mask=mg, other=0.0).to(tl.float32)

        go0 = tl.load(go_ptr + o_base2 + 0, mask=mg, other=0.0).to(tl.float32)
        go1 = tl.load(go_ptr + o_base2 + 1, mask=mg, other=0.0).to(tl.float32)
        go2 = tl.load(go_ptr + o_base2 + 2, mask=mg, other=0.0).to(tl.float32)
        go3 = tl.load(go_ptr + o_base2 + 3, mask=mg, other=0.0).to(tl.float32)
        go4 = tl.load(go_ptr + o_base2 + 4, mask=mg, other=0.0).to(tl.float32)
        go5 = tl.load(go_ptr + o_base2 + 5, mask=mg, other=0.0).to(tl.float32)
        go6 = tl.load(go_ptr + o_base2 + 6, mask=mg, other=0.0).to(tl.float32)
        go7 = tl.load(go_ptr + o_base2 + 7, mask=mg, other=0.0).to(tl.float32)

        uf0, uf1, uf2, uf3, uf4, uf5, uf6, uf7 = _dft4_fwd(u0, u1, u2, u3, u4, u5, u6, u7)
        hf0, hf1, hf2, hf3, hf4, hf5, hf6, hf7 = _dft4_fwd(h0, h1, h2, h3, h4, h5, h6, h7)
        dm0, dm1, dm2, dm3, dm4, dm5, dm6, dm7 = _dft4_fwd(go0, go1, go2, go3, go4, go5, go6, go7)

        sig0 = tl.sigmoid(uf0); duf0 = dm0 * hf0 * sig0 * (1.0 + uf0 * (1.0 - sig0)); dhf0 = dm0 * uf0 * sig0
        sig1 = tl.sigmoid(uf1); duf1 = dm1 * hf1 * sig1 * (1.0 + uf1 * (1.0 - sig1)); dhf1 = dm1 * uf1 * sig1
        sig2 = tl.sigmoid(uf2); duf2 = dm2 * hf2 * sig2 * (1.0 + uf2 * (1.0 - sig2)); dhf2 = dm2 * uf2 * sig2
        sig3 = tl.sigmoid(uf3); duf3 = dm3 * hf3 * sig3 * (1.0 + uf3 * (1.0 - sig3)); dhf3 = dm3 * uf3 * sig3
        sig4 = tl.sigmoid(uf4); duf4 = dm4 * hf4 * sig4 * (1.0 + uf4 * (1.0 - sig4)); dhf4 = dm4 * uf4 * sig4
        sig5 = tl.sigmoid(uf5); duf5 = dm5 * hf5 * sig5 * (1.0 + uf5 * (1.0 - sig5)); dhf5 = dm5 * uf5 * sig5
        sig6 = tl.sigmoid(uf6); duf6 = dm6 * hf6 * sig6 * (1.0 + uf6 * (1.0 - sig6)); dhf6 = dm6 * uf6 * sig6
        sig7 = tl.sigmoid(uf7); duf7 = dm7 * hf7 * sig7 * (1.0 + uf7 * (1.0 - sig7)); dhf7 = dm7 * uf7 * sig7

        du0, du1, du2, du3, du4, du5, du6, du7 = _dft4_inv(duf0, duf1, duf2, duf3, duf4, duf5, duf6, duf7)
        dh0, dh1, dh2, dh3, dh4, dh5, dh6, dh7 = _dft4_inv(dhf0, dhf1, dhf2, dhf3, dhf4, dhf5, dhf6, dhf7)

        tl.store(duh_ptr + u_base2 + 0, du0, mask=mg)
        tl.store(duh_ptr + u_base2 + 1, du1, mask=mg)
        tl.store(duh_ptr + u_base2 + 2, du2, mask=mg)
        tl.store(duh_ptr + u_base2 + 3, du3, mask=mg)
        tl.store(duh_ptr + u_base2 + 4, du4, mask=mg)
        tl.store(duh_ptr + u_base2 + 5, du5, mask=mg)
        tl.store(duh_ptr + u_base2 + 6, du6, mask=mg)
        tl.store(duh_ptr + u_base2 + 7, du7, mask=mg)

        tl.store(duh_ptr + h_base2 + 0, dh0, mask=mg)
        tl.store(duh_ptr + h_base2 + 1, dh1, mask=mg)
        tl.store(duh_ptr + h_base2 + 2, dh2, mask=mg)
        tl.store(duh_ptr + h_base2 + 3, dh3, mask=mg)
        tl.store(duh_ptr + h_base2 + 4, dh4, mask=mg)
        tl.store(duh_ptr + h_base2 + 5, dh5, mask=mg)
        tl.store(duh_ptr + h_base2 + 6, dh6, mask=mg)
        tl.store(duh_ptr + h_base2 + 7, dh7, mask=mg)


# ==============================================================================
# Autograd Wrappers
# ==============================================================================


class _FusedWeyl8PrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        D = x.shape[-1]
        G = D // 8
        M = x.numel() // D
        xc = x.contiguous().view(M, D)
        sc = s_in.contiguous()
        out = torch.empty((M, 8, 8 * G), device=x.device, dtype=x.dtype)
        inv_rms = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_G = triton.next_power_of_2(G)
        _weyl8_prep_fwd_kernel[(M,)](xc, sc, out, inv_rms, D=D, G=G, BLOCK_G=BLOCK_G)
        ctx.save_for_backward(xc, sc, inv_rms)
        ctx.lead = lead
        return out.view(*lead, 8, 8 * G)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, sc, inv_rms = ctx.saved_tensors
        M, D = xc.shape
        G = D // 8
        go = grad_out.contiguous().view(M, 8, 8 * G)
        dx = torch.empty_like(xc)
        dsin_rows = torch.empty((M, G), device=xc.device, dtype=torch.float32)
        BLOCK_G = triton.next_power_of_2(G)
        _weyl8_prep_bwd_kernel[(M,)](xc, sc, inv_rms, go, dx, dsin_rows, D=D, G=G, BLOCK_G=BLOCK_G)
        dsin = dsin_rows.sum(dim=0).to(sc.dtype)
        return dx.view(*ctx.lead, D), dsin


class _FusedWeyl8OutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, zb: torch.Tensor, s_out: torch.Tensor) -> torch.Tensor:
        lead = zb.shape[:-2]
        D_out = zb.shape[-1]
        G = D_out // 8
        M = zb.numel() // (8 * D_out)
        zbc = zb.contiguous().view(M, 8, D_out)
        sc = s_out.contiguous()
        y = torch.empty((M, D_out), device=zb.device, dtype=zb.dtype)
        BLOCK_G = triton.next_power_of_2(G)
        _weyl8_out_fwd_kernel[(M,)](zbc, sc, y, G=G, BLOCK_G=BLOCK_G)
        ctx.save_for_backward(zbc, sc)
        ctx.lead = lead
        return y.view(*lead, D_out)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        zbc, sc = ctx.saved_tensors
        M, _, D_out = zbc.shape
        G = D_out // 8
        gy = grad_y.contiguous().view(M, D_out)
        dzb = torch.empty_like(zbc)
        dsout_rows = torch.empty((M, G), device=zbc.device, dtype=torch.float32)
        BLOCK_G = triton.next_power_of_2(G)
        _weyl8_out_bwd_kernel[(M,)](zbc, sc, gy, dzb, dsout_rows, G=G, BLOCK_G=BLOCK_G)
        dsout = dsout_rows.sum(dim=0).to(sc.dtype)
        return dzb.view(*ctx.lead, 8, D_out), dsout


class _FusedDFT4DualSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, uh: torch.Tensor) -> torch.Tensor:
        lead = uh.shape[:-1]
        H = uh.shape[-1] // 2
        G_HALF = H // 16
        M = uh.numel() // (2 * H)
        uhc = uh.contiguous().view(M, 2 * H)
        out = torch.empty((M, H), device=uh.device, dtype=uh.dtype)
        BLOCK_G = 32
        grid = (M, triton.cdiv(G_HALF, BLOCK_G))
        _dft4_dual_swiglu_fwd_kernel[grid](uhc, out, M, H=H, G_HALF=G_HALF, BLOCK_G=BLOCK_G)
        ctx.save_for_backward(uhc)
        ctx.lead = lead
        return out.view(*lead, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (uhc,) = ctx.saved_tensors
        M, twoH = uhc.shape
        H = twoH // 2
        G_HALF = H // 16
        go = grad_out.contiguous().view(M, H)
        duh = torch.empty_like(uhc)
        BLOCK_G = 32
        grid = (M, triton.cdiv(G_HALF, BLOCK_G))
        _dft4_dual_swiglu_bwd_kernel[grid](uhc, go, duh, M, H=H, G_HALF=G_HALF, BLOCK_G=BLOCK_G)
        return duh.view(*ctx.lead, twoH)


def fused_weyl8_prep(x: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda and x.shape[-1] <= 8192:
        return _FusedWeyl8PrepFn.apply(x, s_in)
    raise RuntimeError("fused_weyl8_prep requires CUDA + Triton")


def fused_weyl8_out(zb: torch.Tensor, s_out: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and zb.is_cuda and zb.shape[-1] <= 8192:
        return _FusedWeyl8OutFn.apply(zb, s_out)
    raise RuntimeError("fused_weyl8_out requires CUDA + Triton")


def fused_dft4_dual_swiglu(uh: torch.Tensor) -> torch.Tensor:
    """Takes concatenated [u, h] of shape [..., 2*H] (H % 16 == 0) and computes dual-domain DFT-4 SwiGLU!"""
    if HAS_TRITON and uh.is_cuda and uh.shape[-1] <= 32768 and (uh.shape[-1] % 32 == 0):
        return _FusedDFT4DualSwiGLUFn.apply(uh)
    raise RuntimeError("fused_dft4_dual_swiglu requires CUDA + Triton")
