"""Fused Register-Resident Triton Kernels for Geodesic Delta Attention (GDA).

Replaces TWO separate PyTorch scaling-and-squaring matrix exponentials (4x4 Van Loan + 3x3)
in `compute_gda_step_operators` with ONE exact single-loop block-lower-triangular identity:

    At scale h = 2^-6:
        E_0^{(0)} = exp(h * delta * M)                           [3x3, deg-7 Taylor]
        a^{(0)}   = exp(-h * gamma * delta)                      [scalar, >= 0.88]
        f^{(0)}   = h * delta * e_1^T @ phi_1(h * delta * (M - gamma * I_3))  [1x3, deg-6 Taylor]

    Squaring loop k = 0..5 (6 steps, 100% register-resident, ZERO division by tiny alpha!):
        f^{(k+1)}   = f^{(k)} @ (a^{(k)} * E_0^{(k)} + I_3)
        E_0^{(k+1)} = E_0^{(k)} @ E_0^{(k)}
        a^{(k+1)}   = a^{(k)} * a^{(k)}

    Outputs:
        alpha   = exp(-clamp(gamma * delta, max=20.0))
        W       = E_0^{(6)} - I_3
        c_force = eta * f^{(6)}

With exact reverse-mode adjoint backward in registers (zero HBM intermediates!).
"""

from __future__ import annotations

from typing import Tuple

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
    def _mm3(
        a00, a01, a02, a10, a11, a12, a20, a21, a22,
        b00, b01, b02, b10, b11, b12, b20, b21, b22,
    ):
        c00 = a00 * b00 + a01 * b10 + a02 * b20
        c01 = a00 * b01 + a01 * b11 + a02 * b21
        c02 = a00 * b02 + a01 * b12 + a02 * b22
        c10 = a10 * b00 + a11 * b10 + a12 * b20
        c11 = a10 * b01 + a11 * b11 + a12 * b21
        c12 = a10 * b02 + a11 * b12 + a12 * b22
        c20 = a20 * b00 + a21 * b10 + a22 * b20
        c21 = a20 * b01 + a21 * b11 + a22 * b21
        c22 = a20 * b02 + a21 * b12 + a22 * b22
        return c00, c01, c02, c10, c11, c12, c20, c21, c22

    @triton.jit
    def _mm3_abt(
        a00, a01, a02, a10, a11, a12, a20, a21, a22,
        b00, b01, b02, b10, b11, b12, b20, b21, b22,
    ):
        # Computes A @ B^T
        return _mm3(
            a00, a01, a02, a10, a11, a12, a20, a21, a22,
            b00, b10, b20, b01, b11, b21, b02, b12, b22,
        )

    @triton.jit
    def _mm3_atb(
        a00, a01, a02, a10, a11, a12, a20, a21, a22,
        b00, b01, b02, b10, b11, b12, b20, b21, b22,
    ):
        # Computes A^T @ B
        return _mm3(
            a00, a10, a20, a01, a11, a21, a02, a12, a22,
            b00, b01, b02, b10, b11, b12, b20, b21, b22,
        )

    @triton.jit
    def _vm3(v0, v1, v2, a00, a01, a02, a10, a11, a12, a20, a21, a22):
        # Row vector v @ A
        o0 = v0 * a00 + v1 * a10 + v2 * a20
        o1 = v0 * a01 + v1 * a11 + v2 * a21
        o2 = v0 * a02 + v1 * a12 + v2 * a22
        return o0, o1, o2

    @triton.jit
    def _vmt3(v0, v1, v2, a00, a01, a02, a10, a11, a12, a20, a21, a22):
        # Row vector v @ A^T
        o0 = v0 * a00 + v1 * a01 + v2 * a02
        o1 = v0 * a10 + v1 * a11 + v2 * a12
        o2 = v0 * a20 + v1 * a21 + v2 * a22
        return o0, o1, o2

    @triton.jit
    def _gda_vanloan3x3_fwd_kernel(
        M_ptr,
        eta_ptr,
        gam_ptr,
        dt_ptr,
        alpha_ptr,
        W_ptr,
        cf_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < N

        eta = tl.load(eta_ptr + idx, mask=m, other=0.0).to(tl.float32)
        gam = tl.load(gam_ptr + idx, mask=m, other=0.0).to(tl.float32)
        dt = tl.load(dt_ptr + idx, mask=m, other=0.0).to(tl.float32)

        mb = idx * 9
        m00 = tl.load(M_ptr + mb + 0, mask=m, other=0.0).to(tl.float32)
        m01 = tl.load(M_ptr + mb + 1, mask=m, other=0.0).to(tl.float32)
        m02 = tl.load(M_ptr + mb + 2, mask=m, other=0.0).to(tl.float32)
        m10 = tl.load(M_ptr + mb + 3, mask=m, other=0.0).to(tl.float32)
        m11 = tl.load(M_ptr + mb + 4, mask=m, other=0.0).to(tl.float32)
        m12 = tl.load(M_ptr + mb + 5, mask=m, other=0.0).to(tl.float32)
        m20 = tl.load(M_ptr + mb + 6, mask=m, other=0.0).to(tl.float32)
        m21 = tl.load(M_ptr + mb + 7, mask=m, other=0.0).to(tl.float32)
        m22 = tl.load(M_ptr + mb + 8, mask=m, other=0.0).to(tl.float32)

        h = 1.0 / 64.0
        hdt = h * dt
        x00, x01, x02 = hdt * m00, hdt * m01, hdt * m02
        x10, x11, x12 = hdt * m10, hdt * m11, hdt * m12
        x20, x21, x22 = hdt * m20, hdt * m21, hdt * m22

        gh = hdt * gam
        y00, y01, y02 = x00 - gh, x01, x02
        y10, y11, y12 = x10, x11 - gh, x12
        y20, y21, y22 = x20, x21, x22 - gh

        # Degree-7 Taylor for E_0 = exp(X) via Horner's rule:
        # P7 = X / 5040
        p00, p01, p02 = x00 / 5040.0, x01 / 5040.0, x02 / 5040.0
        p10, p11, p12 = x10 / 5040.0, x11 / 5040.0, x12 / 5040.0
        p20, p21, p22 = x20 / 5040.0, x21 / 5040.0, x22 / 5040.0

        # P6 = (1/720)I + X @ P7
        p00, p01, p02, p10, p11, p12, p20, p21, p22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        p00 += 1.0 / 720.0; p11 += 1.0 / 720.0; p22 += 1.0 / 720.0

        # P5 = (1/120)I + X @ P6
        p00, p01, p02, p10, p11, p12, p20, p21, p22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        p00 += 1.0 / 120.0; p11 += 1.0 / 120.0; p22 += 1.0 / 120.0

        # P4 = (1/24)I + X @ P5
        p00, p01, p02, p10, p11, p12, p20, p21, p22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        p00 += 1.0 / 24.0; p11 += 1.0 / 24.0; p22 += 1.0 / 24.0

        # P3 = (1/6)I + X @ P4
        p00, p01, p02, p10, p11, p12, p20, p21, p22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        p00 += 1.0 / 6.0; p11 += 1.0 / 6.0; p22 += 1.0 / 6.0

        # P2 = (1/2)I + X @ P3
        p00, p01, p02, p10, p11, p12, p20, p21, p22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        p00 += 0.5; p11 += 0.5; p22 += 0.5

        # P1 = I + X @ P2
        p00, p01, p02, p10, p11, p12, p20, p21, p22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        p00 += 1.0; p11 += 1.0; p22 += 1.0

        # E = I + X @ P1
        e00, e01, e02, e10, e11, e12, e20, e21, e22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        e00 += 1.0; e11 += 1.0; e22 += 1.0

        # Degree-6 Taylor for f = hdt * e1^T @ phi_1(Y) using vector-matrix products:
        r1_0, r1_1, r1_2 = y00, y01, y02
        r2_0, r2_1, r2_2 = _vm3(r1_0, r1_1, r1_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r3_0, r3_1, r3_2 = _vm3(r2_0, r2_1, r2_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r4_0, r4_1, r4_2 = _vm3(r3_0, r3_1, r3_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r5_0, r5_1, r5_2 = _vm3(r4_0, r4_1, r4_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r6_0, r6_1, r6_2 = _vm3(r5_0, r5_1, r5_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)

        f0 = hdt * (1.0 + 0.5 * r1_0 + (1.0 / 6.0) * r2_0 + (1.0 / 24.0) * r3_0 + (1.0 / 120.0) * r4_0 + (1.0 / 720.0) * r5_0 + (1.0 / 5040.0) * r6_0)
        f1 = hdt * (0.5 * r1_1 + (1.0 / 6.0) * r2_1 + (1.0 / 24.0) * r3_1 + (1.0 / 120.0) * r4_1 + (1.0 / 720.0) * r5_1 + (1.0 / 5040.0) * r6_1)
        f2 = hdt * (0.5 * r1_2 + (1.0 / 6.0) * r2_2 + (1.0 / 24.0) * r3_2 + (1.0 / 120.0) * r4_2 + (1.0 / 720.0) * r5_2 + (1.0 / 5040.0) * r6_2)

        a = tl.exp(-gh)

        # 6 exact block-lower-triangular squaring steps:
        for _ in tl.static_range(6):
            fe0, fe1, fe2 = _vm3(f0, f1, f2, e00, e01, e02, e10, e11, e12, e20, e21, e22)
            f0 = f0 + a * fe0
            f1 = f1 + a * fe1
            f2 = f2 + a * fe2
            e00, e01, e02, e10, e11, e12, e20, e21, e22 = _mm3(
                e00, e01, e02, e10, e11, e12, e20, e21, e22,
                e00, e01, e02, e10, e11, e12, e20, e21, e22,
            )
            a = a * a

        # Store alpha, W = E - I_3, c_force = eta * f
        gd = tl.minimum(gam * dt, 20.0)
        alpha = tl.exp(-gd)
        tl.store(alpha_ptr + idx, alpha, mask=m)

        tl.store(W_ptr + mb + 0, e00 - 1.0, mask=m)
        tl.store(W_ptr + mb + 1, e01, mask=m)
        tl.store(W_ptr + mb + 2, e02, mask=m)
        tl.store(W_ptr + mb + 3, e10, mask=m)
        tl.store(W_ptr + mb + 4, e11 - 1.0, mask=m)
        tl.store(W_ptr + mb + 5, e12, mask=m)
        tl.store(W_ptr + mb + 6, e20, mask=m)
        tl.store(W_ptr + mb + 7, e21, mask=m)
        tl.store(W_ptr + mb + 8, e22 - 1.0, mask=m)

        cb = idx * 3
        tl.store(cf_ptr + cb + 0, eta * f0, mask=m)
        tl.store(cf_ptr + cb + 1, eta * f1, mask=m)
        tl.store(cf_ptr + cb + 2, eta * f2, mask=m)

    @triton.jit
    def _gda_vanloan3x3_bwd_kernel(
        M_ptr,
        eta_ptr,
        gam_ptr,
        dt_ptr,
        dalpha_ptr,
        dW_ptr,
        dcf_ptr,
        dM_ptr,
        deta_ptr,
        dgam_ptr,
        ddt_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < N

        eta = tl.load(eta_ptr + idx, mask=m, other=0.0).to(tl.float32)
        gam = tl.load(gam_ptr + idx, mask=m, other=0.0).to(tl.float32)
        dt = tl.load(dt_ptr + idx, mask=m, other=0.0).to(tl.float32)

        mb = idx * 9
        m00 = tl.load(M_ptr + mb + 0, mask=m, other=0.0).to(tl.float32)
        m01 = tl.load(M_ptr + mb + 1, mask=m, other=0.0).to(tl.float32)
        m02 = tl.load(M_ptr + mb + 2, mask=m, other=0.0).to(tl.float32)
        m10 = tl.load(M_ptr + mb + 3, mask=m, other=0.0).to(tl.float32)
        m11 = tl.load(M_ptr + mb + 4, mask=m, other=0.0).to(tl.float32)
        m12 = tl.load(M_ptr + mb + 5, mask=m, other=0.0).to(tl.float32)
        m20 = tl.load(M_ptr + mb + 6, mask=m, other=0.0).to(tl.float32)
        m21 = tl.load(M_ptr + mb + 7, mask=m, other=0.0).to(tl.float32)
        m22 = tl.load(M_ptr + mb + 8, mask=m, other=0.0).to(tl.float32)

        # Recompute forward Horner + 6 squaring checkpoints in registers (zero HBM intermediates!)
        h = 1.0 / 64.0
        hdt = h * dt
        x00, x01, x02 = hdt * m00, hdt * m01, hdt * m02
        x10, x11, x12 = hdt * m10, hdt * m11, hdt * m12
        x20, x21, x22 = hdt * m20, hdt * m21, hdt * m22

        gh = hdt * gam
        y00, y01, y02 = x00 - gh, x01, x02
        y10, y11, y12 = x10, x11 - gh, x12
        y20, y21, y22 = x20, x21, x22 - gh

        # Horner suffixes P7..P1 for E0 = exp(X)
        p7_00, p7_01, p7_02 = x00 / 5040.0, x01 / 5040.0, x02 / 5040.0
        p7_10, p7_11, p7_12 = x10 / 5040.0, x11 / 5040.0, x12 / 5040.0
        p7_20, p7_21, p7_22 = x20 / 5040.0, x21 / 5040.0, x22 / 5040.0

        p6_00, p6_01, p6_02, p6_10, p6_11, p6_12, p6_20, p6_21, p6_22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p7_00, p7_01, p7_02, p7_10, p7_11, p7_12, p7_20, p7_21, p7_22,
        )
        p6_00 += 1.0 / 720.0; p6_11 += 1.0 / 720.0; p6_22 += 1.0 / 720.0

        p5_00, p5_01, p5_02, p5_10, p5_11, p5_12, p5_20, p5_21, p5_22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p6_00, p6_01, p6_02, p6_10, p6_11, p6_12, p6_20, p6_21, p6_22,
        )
        p5_00 += 1.0 / 120.0; p5_11 += 1.0 / 120.0; p5_22 += 1.0 / 120.0

        p4_00, p4_01, p4_02, p4_10, p4_11, p4_12, p4_20, p4_21, p4_22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p5_00, p5_01, p5_02, p5_10, p5_11, p5_12, p5_20, p5_21, p5_22,
        )
        p4_00 += 1.0 / 24.0; p4_11 += 1.0 / 24.0; p4_22 += 1.0 / 24.0

        p3_00, p3_01, p3_02, p3_10, p3_11, p3_12, p3_20, p3_21, p3_22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p4_00, p4_01, p4_02, p4_10, p4_11, p4_12, p4_20, p4_21, p4_22,
        )
        p3_00 += 1.0 / 6.0; p3_11 += 1.0 / 6.0; p3_22 += 1.0 / 6.0

        p2_00, p2_01, p2_02, p2_10, p2_11, p2_12, p2_20, p2_21, p2_22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p3_00, p3_01, p3_02, p3_10, p3_11, p3_12, p3_20, p3_21, p3_22,
        )
        p2_00 += 0.5; p2_11 += 0.5; p2_22 += 0.5

        p1_00, p1_01, p1_02, p1_10, p1_11, p1_12, p1_20, p1_21, p1_22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p2_00, p2_01, p2_02, p2_10, p2_11, p2_12, p2_20, p2_21, p2_22,
        )
        p1_00 += 1.0; p1_11 += 1.0; p1_22 += 1.0

        # E0..E5 checkpoints
        e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22 = _mm3(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            p1_00, p1_01, p1_02, p1_10, p1_11, p1_12, p1_20, p1_21, p1_22,
        )
        e0_00 += 1.0; e0_11 += 1.0; e0_22 += 1.0

        r1_0, r1_1, r1_2 = y00, y01, y02
        r2_0, r2_1, r2_2 = _vm3(r1_0, r1_1, r1_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r3_0, r3_1, r3_2 = _vm3(r2_0, r2_1, r2_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r4_0, r4_1, r4_2 = _vm3(r3_0, r3_1, r3_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r5_0, r5_1, r5_2 = _vm3(r4_0, r4_1, r4_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        r6_0, r6_1, r6_2 = _vm3(r5_0, r5_1, r5_2, y00, y01, y02, y10, y11, y12, y20, y21, y22)

        s0 = 1.0 + 0.5 * r1_0 + (1.0 / 6.0) * r2_0 + (1.0 / 24.0) * r3_0 + (1.0 / 120.0) * r4_0 + (1.0 / 720.0) * r5_0 + (1.0 / 5040.0) * r6_0
        s1 = 0.5 * r1_1 + (1.0 / 6.0) * r2_1 + (1.0 / 24.0) * r3_1 + (1.0 / 120.0) * r4_1 + (1.0 / 720.0) * r5_1 + (1.0 / 5040.0) * r6_1
        s2 = 0.5 * r1_2 + (1.0 / 6.0) * r2_2 + (1.0 / 24.0) * r3_2 + (1.0 / 120.0) * r4_2 + (1.0 / 720.0) * r5_2 + (1.0 / 5040.0) * r6_2

        f0_0, f0_1, f0_2 = hdt * s0, hdt * s1, hdt * s2
        a0 = tl.exp(-gh)

        fe0, fe1, fe2 = _vm3(f0_0, f0_1, f0_2, e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22)
        f1_0, f1_1, f1_2 = f0_0 + a0 * fe0, f0_1 + a0 * fe1, f0_2 + a0 * fe2
        e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22 = _mm3(
            e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22,
            e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22,
        )
        a1 = a0 * a0

        fe0, fe1, fe2 = _vm3(f1_0, f1_1, f1_2, e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22)
        f2_0, f2_1, f2_2 = f1_0 + a1 * fe0, f1_1 + a1 * fe1, f1_2 + a1 * fe2
        e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22 = _mm3(
            e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22,
            e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22,
        )
        a2 = a1 * a1

        fe0, fe1, fe2 = _vm3(f2_0, f2_1, f2_2, e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22)
        f3_0, f3_1, f3_2 = f2_0 + a2 * fe0, f2_1 + a2 * fe1, f2_2 + a2 * fe2
        e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22 = _mm3(
            e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22,
            e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22,
        )
        a3 = a2 * a2

        fe0, fe1, fe2 = _vm3(f3_0, f3_1, f3_2, e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22)
        f4_0, f4_1, f4_2 = f3_0 + a3 * fe0, f3_1 + a3 * fe1, f3_2 + a3 * fe2
        e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22 = _mm3(
            e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22,
            e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22,
        )
        a4 = a3 * a3

        fe0, fe1, fe2 = _vm3(f4_0, f4_1, f4_2, e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22)
        f5_0, f5_1, f5_2 = f4_0 + a4 * fe0, f4_1 + a4 * fe1, f4_2 + a4 * fe2
        e5_00, e5_01, e5_02, e5_10, e5_11, e5_12, e5_20, e5_21, e5_22 = _mm3(
            e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22,
            e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22,
        )
        a5 = a4 * a4

        fe0, fe1, fe2 = _vm3(f5_0, f5_1, f5_2, e5_00, e5_01, e5_02, e5_10, e5_11, e5_12, e5_20, e5_21, e5_22)
        f6_0, f6_1, f6_2 = f5_0 + a5 * fe0, f5_1 + a5 * fe1, f5_2 + a5 * fe2

        # Load upstream gradients
        dalpha = tl.load(dalpha_ptr + idx, mask=m, other=0.0).to(tl.float32)
        de00 = tl.load(dW_ptr + mb + 0, mask=m, other=0.0).to(tl.float32)
        de01 = tl.load(dW_ptr + mb + 1, mask=m, other=0.0).to(tl.float32)
        de02 = tl.load(dW_ptr + mb + 2, mask=m, other=0.0).to(tl.float32)
        de10 = tl.load(dW_ptr + mb + 3, mask=m, other=0.0).to(tl.float32)
        de11 = tl.load(dW_ptr + mb + 4, mask=m, other=0.0).to(tl.float32)
        de12 = tl.load(dW_ptr + mb + 5, mask=m, other=0.0).to(tl.float32)
        de20 = tl.load(dW_ptr + mb + 6, mask=m, other=0.0).to(tl.float32)
        de21 = tl.load(dW_ptr + mb + 7, mask=m, other=0.0).to(tl.float32)
        de22 = tl.load(dW_ptr + mb + 8, mask=m, other=0.0).to(tl.float32)

        cb = idx * 3
        dcf0 = tl.load(dcf_ptr + cb + 0, mask=m, other=0.0).to(tl.float32)
        dcf1 = tl.load(dcf_ptr + cb + 1, mask=m, other=0.0).to(tl.float32)
        dcf2 = tl.load(dcf_ptr + cb + 2, mask=m, other=0.0).to(tl.float32)

        deta = dcf0 * f6_0 + dcf1 * f6_1 + dcf2 * f6_2
        df0, df1, df2 = eta * dcf0, eta * dcf1, eta * dcf2
        da = tl.zeros_like(eta)

        # Reverse through squaring steps k = 5, 4, 3, 2, 1, 0:
        # Step k=5
        fe0, fe1, fe2 = _vm3(f5_0, f5_1, f5_2, e5_00, e5_01, e5_02, e5_10, e5_11, e5_12, e5_20, e5_21, e5_22)
        da = 2.0 * a5 * da + (df0 * fe0 + df1 * fe1 + df2 * fe2)
        t1_00, t1_01, t1_02, t1_10, t1_11, t1_12, t1_20, t1_21, t1_22 = _mm3_abt(
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
            e5_00, e5_01, e5_02, e5_10, e5_11, e5_12, e5_20, e5_21, e5_22,
        )
        t2_00, t2_01, t2_02, t2_10, t2_11, t2_12, t2_20, t2_21, t2_22 = _mm3_atb(
            e5_00, e5_01, e5_02, e5_10, e5_11, e5_12, e5_20, e5_21, e5_22,
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
        )
        de00 = t1_00 + t2_00 + a5 * f5_0 * df0; de01 = t1_01 + t2_01 + a5 * f5_0 * df1; de02 = t1_02 + t2_02 + a5 * f5_0 * df2
        de10 = t1_10 + t2_10 + a5 * f5_1 * df0; de11 = t1_11 + t2_11 + a5 * f5_1 * df1; de12 = t1_12 + t2_12 + a5 * f5_1 * df2
        de20 = t1_20 + t2_20 + a5 * f5_2 * df0; de21 = t1_21 + t2_21 + a5 * f5_2 * df1; de22 = t1_22 + t2_22 + a5 * f5_2 * df2
        dfe0, dfe1, dfe2 = _vmt3(df0, df1, df2, e5_00, e5_01, e5_02, e5_10, e5_11, e5_12, e5_20, e5_21, e5_22)
        df0 = df0 + a5 * dfe0; df1 = df1 + a5 * dfe1; df2 = df2 + a5 * dfe2

        # Step k=4
        fe0, fe1, fe2 = _vm3(f4_0, f4_1, f4_2, e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22)
        da = 2.0 * a4 * da + (df0 * fe0 + df1 * fe1 + df2 * fe2)
        t1_00, t1_01, t1_02, t1_10, t1_11, t1_12, t1_20, t1_21, t1_22 = _mm3_abt(
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
            e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22,
        )
        t2_00, t2_01, t2_02, t2_10, t2_11, t2_12, t2_20, t2_21, t2_22 = _mm3_atb(
            e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22,
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
        )
        de00 = t1_00 + t2_00 + a4 * f4_0 * df0; de01 = t1_01 + t2_01 + a4 * f4_0 * df1; de02 = t1_02 + t2_02 + a4 * f4_0 * df2
        de10 = t1_10 + t2_10 + a4 * f4_1 * df0; de11 = t1_11 + t2_11 + a4 * f4_1 * df1; de12 = t1_12 + t2_12 + a4 * f4_1 * df2
        de20 = t1_20 + t2_20 + a4 * f4_2 * df0; de21 = t1_21 + t2_21 + a4 * f4_2 * df1; de22 = t1_22 + t2_22 + a4 * f4_2 * df2
        dfe0, dfe1, dfe2 = _vmt3(df0, df1, df2, e4_00, e4_01, e4_02, e4_10, e4_11, e4_12, e4_20, e4_21, e4_22)
        df0 = df0 + a4 * dfe0; df1 = df1 + a4 * dfe1; df2 = df2 + a4 * dfe2

        # Step k=3
        fe0, fe1, fe2 = _vm3(f3_0, f3_1, f3_2, e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22)
        da = 2.0 * a3 * da + (df0 * fe0 + df1 * fe1 + df2 * fe2)
        t1_00, t1_01, t1_02, t1_10, t1_11, t1_12, t1_20, t1_21, t1_22 = _mm3_abt(
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
            e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22,
        )
        t2_00, t2_01, t2_02, t2_10, t2_11, t2_12, t2_20, t2_21, t2_22 = _mm3_atb(
            e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22,
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
        )
        de00 = t1_00 + t2_00 + a3 * f3_0 * df0; de01 = t1_01 + t2_01 + a3 * f3_0 * df1; de02 = t1_02 + t2_02 + a3 * f3_0 * df2
        de10 = t1_10 + t2_10 + a3 * f3_1 * df0; de11 = t1_11 + t2_11 + a3 * f3_1 * df1; de12 = t1_12 + t2_12 + a3 * f3_1 * df2
        de20 = t1_20 + t2_20 + a3 * f3_2 * df0; de21 = t1_21 + t2_21 + a3 * f3_2 * df1; de22 = t1_22 + t2_22 + a3 * f3_2 * df2
        dfe0, dfe1, dfe2 = _vmt3(df0, df1, df2, e3_00, e3_01, e3_02, e3_10, e3_11, e3_12, e3_20, e3_21, e3_22)
        df0 = df0 + a3 * dfe0; df1 = df1 + a3 * dfe1; df2 = df2 + a3 * dfe2

        # Step k=2
        fe0, fe1, fe2 = _vm3(f2_0, f2_1, f2_2, e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22)
        da = 2.0 * a2 * da + (df0 * fe0 + df1 * fe1 + df2 * fe2)
        t1_00, t1_01, t1_02, t1_10, t1_11, t1_12, t1_20, t1_21, t1_22 = _mm3_abt(
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
            e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22,
        )
        t2_00, t2_01, t2_02, t2_10, t2_11, t2_12, t2_20, t2_21, t2_22 = _mm3_atb(
            e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22,
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
        )
        de00 = t1_00 + t2_00 + a2 * f2_0 * df0; de01 = t1_01 + t2_01 + a2 * f2_0 * df1; de02 = t1_02 + t2_02 + a2 * f2_0 * df2
        de10 = t1_10 + t2_10 + a2 * f2_1 * df0; de11 = t1_11 + t2_11 + a2 * f2_1 * df1; de12 = t1_12 + t2_12 + a2 * f2_1 * df2
        de20 = t1_20 + t2_20 + a2 * f2_2 * df0; de21 = t1_21 + t2_21 + a2 * f2_2 * df1; de22 = t1_22 + t2_22 + a2 * f2_2 * df2
        dfe0, dfe1, dfe2 = _vmt3(df0, df1, df2, e2_00, e2_01, e2_02, e2_10, e2_11, e2_12, e2_20, e2_21, e2_22)
        df0 = df0 + a2 * dfe0; df1 = df1 + a2 * dfe1; df2 = df2 + a2 * dfe2

        # Step k=1
        fe0, fe1, fe2 = _vm3(f1_0, f1_1, f1_2, e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22)
        da = 2.0 * a1 * da + (df0 * fe0 + df1 * fe1 + df2 * fe2)
        t1_00, t1_01, t1_02, t1_10, t1_11, t1_12, t1_20, t1_21, t1_22 = _mm3_abt(
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
            e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22,
        )
        t2_00, t2_01, t2_02, t2_10, t2_11, t2_12, t2_20, t2_21, t2_22 = _mm3_atb(
            e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22,
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
        )
        de00 = t1_00 + t2_00 + a1 * f1_0 * df0; de01 = t1_01 + t2_01 + a1 * f1_0 * df1; de02 = t1_02 + t2_02 + a1 * f1_0 * df2
        de10 = t1_10 + t2_10 + a1 * f1_1 * df0; de11 = t1_11 + t2_11 + a1 * f1_1 * df1; de12 = t1_12 + t2_12 + a1 * f1_1 * df2
        de20 = t1_20 + t2_20 + a1 * f1_2 * df0; de21 = t1_21 + t2_21 + a1 * f1_2 * df1; de22 = t1_22 + t2_22 + a1 * f1_2 * df2
        dfe0, dfe1, dfe2 = _vmt3(df0, df1, df2, e1_00, e1_01, e1_02, e1_10, e1_11, e1_12, e1_20, e1_21, e1_22)
        df0 = df0 + a1 * dfe0; df1 = df1 + a1 * dfe1; df2 = df2 + a1 * dfe2

        # Step k=0
        fe0, fe1, fe2 = _vm3(f0_0, f0_1, f0_2, e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22)
        da = 2.0 * a0 * da + (df0 * fe0 + df1 * fe1 + df2 * fe2)
        t1_00, t1_01, t1_02, t1_10, t1_11, t1_12, t1_20, t1_21, t1_22 = _mm3_abt(
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
            e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22,
        )
        t2_00, t2_01, t2_02, t2_10, t2_11, t2_12, t2_20, t2_21, t2_22 = _mm3_atb(
            e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22,
            de00, de01, de02, de10, de11, de12, de20, de21, de22,
        )
        de00 = t1_00 + t2_00 + a0 * f0_0 * df0; de01 = t1_01 + t2_01 + a0 * f0_0 * df1; de02 = t1_02 + t2_02 + a0 * f0_0 * df2
        de10 = t1_10 + t2_10 + a0 * f0_1 * df0; de11 = t1_11 + t2_11 + a0 * f0_1 * df1; de12 = t1_12 + t2_12 + a0 * f0_1 * df2
        de20 = t1_20 + t2_20 + a0 * f0_2 * df0; de21 = t1_21 + t2_21 + a0 * f0_2 * df1; de22 = t1_22 + t2_22 + a0 * f0_2 * df2
        dfe0, dfe1, dfe2 = _vmt3(df0, df1, df2, e0_00, e0_01, e0_02, e0_10, e0_11, e0_12, e0_20, e0_21, e0_22)
        df0 = df0 + a0 * dfe0; df1 = df1 + a0 * dfe1; df2 = df2 + a0 * dfe2

        # Reverse through a0 = exp(-gh):
        dgh = -a0 * da

        # Reverse through f0 = hdt * (r0 + r1/2 + r2/6 + r3/24 + r4/120 + r5/720 + r6/5040):
        dhdt = df0 * s0 + df1 * s1 + df2 * s2
        dfh0, dfh1, dfh2 = hdt * df0, hdt * df1, hdt * df2

        # m = 6: r6 = r5 @ Y
        v0, v1, v2 = dfh0 / 5040.0, dfh1 / 5040.0, dfh2 / 5040.0
        dy00 = r5_0 * v0; dy01 = r5_0 * v1; dy02 = r5_0 * v2
        dy10 = r5_1 * v0; dy11 = r5_1 * v1; dy12 = r5_1 * v2
        dy20 = r5_2 * v0; dy21 = r5_2 * v1; dy22 = r5_2 * v2
        v0, v1, v2 = _vmt3(v0, v1, v2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        v0 += dfh0 / 720.0; v1 += dfh1 / 720.0; v2 += dfh2 / 720.0

        # m = 5: r5 = r4 @ Y
        dy00 += r4_0 * v0; dy01 += r4_0 * v1; dy02 += r4_0 * v2
        dy10 += r4_1 * v0; dy11 += r4_1 * v1; dy12 += r4_1 * v2
        dy20 += r4_2 * v0; dy21 += r4_2 * v1; dy22 += r4_2 * v2
        v0, v1, v2 = _vmt3(v0, v1, v2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        v0 += dfh0 / 120.0; v1 += dfh1 / 120.0; v2 += dfh2 / 120.0

        # m = 4: r4 = r3 @ Y
        dy00 += r3_0 * v0; dy01 += r3_0 * v1; dy02 += r3_0 * v2
        dy10 += r3_1 * v0; dy11 += r3_1 * v1; dy12 += r3_1 * v2
        dy20 += r3_2 * v0; dy21 += r3_2 * v1; dy22 += r3_2 * v2
        v0, v1, v2 = _vmt3(v0, v1, v2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        v0 += dfh0 / 24.0; v1 += dfh1 / 24.0; v2 += dfh2 / 24.0

        # m = 3: r3 = r2 @ Y
        dy00 += r2_0 * v0; dy01 += r2_0 * v1; dy02 += r2_0 * v2
        dy10 += r2_1 * v0; dy11 += r2_1 * v1; dy12 += r2_1 * v2
        dy20 += r2_2 * v0; dy21 += r2_2 * v1; dy22 += r2_2 * v2
        v0, v1, v2 = _vmt3(v0, v1, v2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        v0 += dfh0 / 6.0; v1 += dfh1 / 6.0; v2 += dfh2 / 6.0

        # m = 2: r2 = r1 @ Y
        dy00 += r1_0 * v0; dy01 += r1_0 * v1; dy02 += r1_0 * v2
        dy10 += r1_1 * v0; dy11 += r1_1 * v1; dy12 += r1_1 * v2
        dy20 += r1_2 * v0; dy21 += r1_2 * v1; dy22 += r1_2 * v2
        v0, v1, v2 = _vmt3(v0, v1, v2, y00, y01, y02, y10, y11, y12, y20, y21, y22)
        v0 += 0.5 * dfh0; v1 += 0.5 * dfh1; v2 += 0.5 * dfh2

        # m = 1: r1 = e1 @ Y -> row 0 of Y gets +v
        dy00 += v0; dy01 += v1; dy02 += v2

        # Y = X - gh * I_3 -> dX starts at dY, dgh -= trace(dY)
        dx00, dx01, dx02 = dy00, dy01, dy02
        dx10, dx11, dx12 = dy10, dy11, dy12
        dx20, dx21, dx22 = dy20, dy21, dy22
        dgh = dgh - (dy00 + dy11 + dy22)

        # Reverse through Horner E0 = I + X @ P1, P1 = I + X @ P2, ..., P7 = X / 5040
        g00, g01, g02 = de00, de01, de02
        g10, g11, g12 = de10, de11, de12
        g20, g21, g22 = de20, de21, de22

        # From E0 = I + X @ P1
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mm3_abt(
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
            p1_00, p1_01, p1_02, p1_10, p1_11, p1_12, p1_20, p1_21, p1_22,
        )
        dx00 += t00; dx01 += t01; dx02 += t02; dx10 += t10; dx11 += t11; dx12 += t12; dx20 += t20; dx21 += t21; dx22 += t22
        g00, g01, g02, g10, g11, g12, g20, g21, g22 = _mm3_atb(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
        )

        # From P1 = I + X @ P2
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mm3_abt(
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
            p2_00, p2_01, p2_02, p2_10, p2_11, p2_12, p2_20, p2_21, p2_22,
        )
        dx00 += t00; dx01 += t01; dx02 += t02; dx10 += t10; dx11 += t11; dx12 += t12; dx20 += t20; dx21 += t21; dx22 += t22
        g00, g01, g02, g10, g11, g12, g20, g21, g22 = _mm3_atb(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
        )

        # From P2 = 0.5 I + X @ P3
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mm3_abt(
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
            p3_00, p3_01, p3_02, p3_10, p3_11, p3_12, p3_20, p3_21, p3_22,
        )
        dx00 += t00; dx01 += t01; dx02 += t02; dx10 += t10; dx11 += t11; dx12 += t12; dx20 += t20; dx21 += t21; dx22 += t22
        g00, g01, g02, g10, g11, g12, g20, g21, g22 = _mm3_atb(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
        )

        # From P3 = (1/6)I + X @ P4
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mm3_abt(
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
            p4_00, p4_01, p4_02, p4_10, p4_11, p4_12, p4_20, p4_21, p4_22,
        )
        dx00 += t00; dx01 += t01; dx02 += t02; dx10 += t10; dx11 += t11; dx12 += t12; dx20 += t20; dx21 += t21; dx22 += t22
        g00, g01, g02, g10, g11, g12, g20, g21, g22 = _mm3_atb(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
        )

        # From P4 = (1/24)I + X @ P5
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mm3_abt(
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
            p5_00, p5_01, p5_02, p5_10, p5_11, p5_12, p5_20, p5_21, p5_22,
        )
        dx00 += t00; dx01 += t01; dx02 += t02; dx10 += t10; dx11 += t11; dx12 += t12; dx20 += t20; dx21 += t21; dx22 += t22
        g00, g01, g02, g10, g11, g12, g20, g21, g22 = _mm3_atb(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
        )

        # From P5 = (1/120)I + X @ P6
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mm3_abt(
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
            p6_00, p6_01, p6_02, p6_10, p6_11, p6_12, p6_20, p6_21, p6_22,
        )
        dx00 += t00; dx01 += t01; dx02 += t02; dx10 += t10; dx11 += t11; dx12 += t12; dx20 += t20; dx21 += t21; dx22 += t22
        g00, g01, g02, g10, g11, g12, g20, g21, g22 = _mm3_atb(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
        )

        # From P6 = (1/720)I + X @ P7
        t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mm3_abt(
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
            p7_00, p7_01, p7_02, p7_10, p7_11, p7_12, p7_20, p7_21, p7_22,
        )
        dx00 += t00; dx01 += t01; dx02 += t02; dx10 += t10; dx11 += t11; dx12 += t12; dx20 += t20; dx21 += t21; dx22 += t22
        g00, g01, g02, g10, g11, g12, g20, g21, g22 = _mm3_atb(
            x00, x01, x02, x10, x11, x12, x20, x21, x22,
            g00, g01, g02, g10, g11, g12, g20, g21, g22,
        )

        # From P7 = X / 5040
        dx00 += g00 / 5040.0; dx01 += g01 / 5040.0; dx02 += g02 / 5040.0
        dx10 += g10 / 5040.0; dx11 += g11 / 5040.0; dx12 += g12 / 5040.0
        dx20 += g20 / 5040.0; dx21 += g21 / 5040.0; dx22 += g22 / 5040.0

        # Chain through X = hdt * M and gh = hdt * gam:
        dhdt = dhdt + (
            dx00 * m00 + dx01 * m01 + dx02 * m02
            + dx10 * m10 + dx11 * m11 + dx12 * m12
            + dx20 * m20 + dx21 * m21 + dx22 * m22
        ) + gam * dgh
        dgam = hdt * dgh
        ddt = h * dhdt

        # Add alpha = exp(-clamp(gam * dt, max=20.0)) gradient:
        gd_raw = gam * dt
        active = gd_raw < 20.0
        alpha = tl.exp(-tl.minimum(gd_raw, 20.0))
        dgd_alpha = tl.where(active, -alpha * dalpha, 0.0)
        dgam = dgam + dt * dgd_alpha
        ddt = ddt + gam * dgd_alpha

        tl.store(dM_ptr + mb + 0, hdt * dx00, mask=m)
        tl.store(dM_ptr + mb + 1, hdt * dx01, mask=m)
        tl.store(dM_ptr + mb + 2, hdt * dx02, mask=m)
        tl.store(dM_ptr + mb + 3, hdt * dx10, mask=m)
        tl.store(dM_ptr + mb + 4, hdt * dx11, mask=m)
        tl.store(dM_ptr + mb + 5, hdt * dx12, mask=m)
        tl.store(dM_ptr + mb + 6, hdt * dx20, mask=m)
        tl.store(dM_ptr + mb + 7, hdt * dx21, mask=m)
        tl.store(dM_ptr + mb + 8, hdt * dx22, mask=m)
        tl.store(deta_ptr + idx, deta, mask=m)
        tl.store(dgam_ptr + idx, dgam, mask=m)
        tl.store(ddt_ptr + idx, ddt, mask=m)


class _FusedGDAVanLoan3x3Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        M: torch.Tensor,
        eta: torch.Tensor,
        gamma: torch.Tensor,
        delta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = eta.shape
        N = eta.numel()
        Mc = M.contiguous().view(N, 9).float()
        ec = eta.contiguous().view(N).float()
        gc = gamma.contiguous().view(N).float()
        dc = delta.contiguous().view(N).float()

        alpha = torch.empty((N,), device=M.device, dtype=torch.float32)
        W = torch.empty((N, 9), device=M.device, dtype=torch.float32)
        cf = torch.empty((N, 3), device=M.device, dtype=torch.float32)

        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _gda_vanloan3x3_fwd_kernel[grid](Mc, ec, gc, dc, alpha, W, cf, N, BLOCK=BLOCK)
        ctx.save_for_backward(Mc, ec, gc, dc)
        ctx.lead = lead
        return alpha.view(*lead), W.view(*lead, 3, 3), cf.view(*lead, 3)

    @staticmethod
    def backward(ctx, dalpha: torch.Tensor, dW: torch.Tensor, dcf: torch.Tensor):
        Mc, ec, gc, dc = ctx.saved_tensors
        N = ec.numel()
        lead = ctx.lead
        dal = dalpha.contiguous().view(N).float()
        dw = dW.contiguous().view(N, 9).float()
        dc_f = dcf.contiguous().view(N, 3).float()

        dM = torch.empty_like(Mc)
        deta = torch.empty_like(ec)
        dgam = torch.empty_like(gc)
        ddt = torch.empty_like(dc)

        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _gda_vanloan3x3_bwd_kernel[grid](Mc, ec, gc, dc, dal, dw, dc_f, dM, deta, dgam, ddt, N, BLOCK=BLOCK)
        return dM.view(*lead, 3, 3), deta.view(*lead), dgam.view(*lead), ddt.view(*lead)


def fused_gda_vanloan3x3(
    M: torch.Tensor,
    eta: torch.Tensor,
    gamma: torch.Tensor,
    delta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel register-resident Van Loan 3x3 exponential: returns (alpha, W, c_force) in FP32."""
    if HAS_TRITON and M.is_cuda:
        return _FusedGDAVanLoan3x3Fn.apply(M, eta, gamma, delta)
    raise RuntimeError("fused_gda_vanloan3x3 requires CUDA + Triton")
