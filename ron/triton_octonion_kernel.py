"""Fused 1-Launch Register-Resident Triton Kernel for Hurwitz Octonion-SwiGLU (`q = 1.0`).

Computes Paper 8's exact Hurwitz Octonion bilinear product (`||x ★_1 y|| = ||x|| ||y||`):
    Given `gu` of shape `[..., 2 * d_hidden]` split into `g, u` of `[..., n_oct, 8]`:
        (a, b) = silu(g),    (c, d) = u          (a, b, c, d in H = R^4)
        p1 = (a*c - conj(d)*b) / sqrt(8)
        p2 = (d*a + b*conj(c)) / sqrt(8)
        out = concat(p1, p2)                     [..., d_hidden]

Backward uses the exact analytical quaternion-adjoint identities in ONE register-resident launch:
    grad_a =  g1*conj(c) + conj(d)*g2
    grad_b =  g2*c       - d*g1
    grad_c =  conj(a)*g1 + conj(g2)*b
    grad_d =  g2*conj(a) - b*conj(g1)
    grad_g = (grad_a, grad_b) * silu'(g)
    grad_u = (grad_c, grad_d)

Zero intermediate allocations — memory bandwidth matches elementwise SwiGLU!
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON_OCT = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON_OCT = False


if HAS_TRITON_OCT:

    @triton.jit
    def _qmul(a0, a1, a2, a3, b0, b1, b2, b3):
        r0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3
        r1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2
        r2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1
        r3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0
        return r0, r1, r2, r3

    @triton.jit
    def _octonion_swiglu_fwd_kernel(
        gu_ptr,
        out_ptr,
        n_rows,
        n_oct: tl.constexpr,
        d_hid: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        # Grid over all (row * n_oct) octonion 8-tuples!
        pid = tl.program_id(0)
        g_idx = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        total_g = n_rows * n_oct
        m = g_idx < total_g

        row = g_idx // n_oct
        oct_i = g_idx % n_oct

        base_g = row * (2 * d_hid) + oct_i * 8
        base_u = base_g + d_hid
        base_o = row * d_hid + oct_i * 8

        # Load g0..g7 -> silu -> (a0..a3, b0..b3)
        g0 = tl.load(gu_ptr + base_g + 0, mask=m, other=0.0).to(tl.float32)
        g1 = tl.load(gu_ptr + base_g + 1, mask=m, other=0.0).to(tl.float32)
        g2 = tl.load(gu_ptr + base_g + 2, mask=m, other=0.0).to(tl.float32)
        g3 = tl.load(gu_ptr + base_g + 3, mask=m, other=0.0).to(tl.float32)
        g4 = tl.load(gu_ptr + base_g + 4, mask=m, other=0.0).to(tl.float32)
        g5 = tl.load(gu_ptr + base_g + 5, mask=m, other=0.0).to(tl.float32)
        g6 = tl.load(gu_ptr + base_g + 6, mask=m, other=0.0).to(tl.float32)
        g7 = tl.load(gu_ptr + base_g + 7, mask=m, other=0.0).to(tl.float32)

        a0 = g0 * tl.sigmoid(g0)
        a1 = g1 * tl.sigmoid(g1)
        a2 = g2 * tl.sigmoid(g2)
        a3 = g3 * tl.sigmoid(g3)
        b0 = g4 * tl.sigmoid(g4)
        b1 = g5 * tl.sigmoid(g5)
        b2 = g6 * tl.sigmoid(g6)
        b3 = g7 * tl.sigmoid(g7)

        # Load u0..u7 -> (c0..c3, d0..d3)
        c0 = tl.load(gu_ptr + base_u + 0, mask=m, other=0.0).to(tl.float32)
        c1 = tl.load(gu_ptr + base_u + 1, mask=m, other=0.0).to(tl.float32)
        c2 = tl.load(gu_ptr + base_u + 2, mask=m, other=0.0).to(tl.float32)
        c3 = tl.load(gu_ptr + base_u + 3, mask=m, other=0.0).to(tl.float32)
        d0 = tl.load(gu_ptr + base_u + 4, mask=m, other=0.0).to(tl.float32)
        d1 = tl.load(gu_ptr + base_u + 5, mask=m, other=0.0).to(tl.float32)
        d2 = tl.load(gu_ptr + base_u + 6, mask=m, other=0.0).to(tl.float32)
        d3 = tl.load(gu_ptr + base_u + 7, mask=m, other=0.0).to(tl.float32)

        # p1 = a*c - conj(d)*b
        ac0, ac1, ac2, ac3 = _qmul(a0, a1, a2, a3, c0, c1, c2, c3)
        db0, db1, db2, db3 = _qmul(d0, -d1, -d2, -d3, b0, b1, b2, b3)
        # p2 = d*a + b*conj(c)
        da0, da1, da2, da3 = _qmul(d0, d1, d2, d3, a0, a1, a2, a3)
        bc0, bc1, bc2, bc3 = _qmul(b0, b1, b2, b3, c0, -c1, -c2, -c3)

        inv_s8 = 0.35355339059327373
        tl.store(out_ptr + base_o + 0, (ac0 - db0) * inv_s8, mask=m)
        tl.store(out_ptr + base_o + 1, (ac1 - db1) * inv_s8, mask=m)
        tl.store(out_ptr + base_o + 2, (ac2 - db2) * inv_s8, mask=m)
        tl.store(out_ptr + base_o + 3, (ac3 - db3) * inv_s8, mask=m)
        tl.store(out_ptr + base_o + 4, (da0 + bc0) * inv_s8, mask=m)
        tl.store(out_ptr + base_o + 5, (da1 + bc1) * inv_s8, mask=m)
        tl.store(out_ptr + base_o + 6, (da2 + bc2) * inv_s8, mask=m)
        tl.store(out_ptr + base_o + 7, (da3 + bc3) * inv_s8, mask=m)

    @triton.jit
    def _octonion_swiglu_bwd_kernel(
        gu_ptr,
        gout_ptr,
        dgu_ptr,
        n_rows,
        n_oct: tl.constexpr,
        d_hid: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        total_g = n_rows * n_oct
        m = g_idx < total_g

        row = g_idx // n_oct
        oct_i = g_idx % n_oct

        base_g = row * (2 * d_hid) + oct_i * 8
        base_u = base_g + d_hid
        base_o = row * d_hid + oct_i * 8

        # Load g, compute silu & silu'
        g0 = tl.load(gu_ptr + base_g + 0, mask=m, other=0.0).to(tl.float32)
        g1 = tl.load(gu_ptr + base_g + 1, mask=m, other=0.0).to(tl.float32)
        g2 = tl.load(gu_ptr + base_g + 2, mask=m, other=0.0).to(tl.float32)
        g3 = tl.load(gu_ptr + base_g + 3, mask=m, other=0.0).to(tl.float32)
        g4 = tl.load(gu_ptr + base_g + 4, mask=m, other=0.0).to(tl.float32)
        g5 = tl.load(gu_ptr + base_g + 5, mask=m, other=0.0).to(tl.float32)
        g6 = tl.load(gu_ptr + base_g + 6, mask=m, other=0.0).to(tl.float32)
        g7 = tl.load(gu_ptr + base_g + 7, mask=m, other=0.0).to(tl.float32)

        s0 = tl.sigmoid(g0); a0 = g0 * s0; sp0 = s0 * (1.0 + g0 * (1.0 - s0))
        s1 = tl.sigmoid(g1); a1 = g1 * s1; sp1 = s1 * (1.0 + g1 * (1.0 - s1))
        s2 = tl.sigmoid(g2); a2 = g2 * s2; sp2 = s2 * (1.0 + g2 * (1.0 - s2))
        s3 = tl.sigmoid(g3); a3 = g3 * s3; sp3 = s3 * (1.0 + g3 * (1.0 - s3))
        s4 = tl.sigmoid(g4); b0 = g4 * s4; sp4 = s4 * (1.0 + g4 * (1.0 - s4))
        s5 = tl.sigmoid(g5); b1 = g5 * s5; sp5 = s5 * (1.0 + g5 * (1.0 - s5))
        s6 = tl.sigmoid(g6); b2 = g6 * s6; sp6 = s6 * (1.0 + g6 * (1.0 - s6))
        s7 = tl.sigmoid(g7); b3 = g7 * s7; sp7 = s7 * (1.0 + g7 * (1.0 - s7))

        # Load u = (c, d)
        c0 = tl.load(gu_ptr + base_u + 0, mask=m, other=0.0).to(tl.float32)
        c1 = tl.load(gu_ptr + base_u + 1, mask=m, other=0.0).to(tl.float32)
        c2 = tl.load(gu_ptr + base_u + 2, mask=m, other=0.0).to(tl.float32)
        c3 = tl.load(gu_ptr + base_u + 3, mask=m, other=0.0).to(tl.float32)
        d0 = tl.load(gu_ptr + base_u + 4, mask=m, other=0.0).to(tl.float32)
        d1 = tl.load(gu_ptr + base_u + 5, mask=m, other=0.0).to(tl.float32)
        d2 = tl.load(gu_ptr + base_u + 6, mask=m, other=0.0).to(tl.float32)
        d3 = tl.load(gu_ptr + base_u + 7, mask=m, other=0.0).to(tl.float32)

        # Load grad_out scaled by 1/sqrt(8) -> (p1, p2)
        inv_s8 = 0.35355339059327373
        p10 = tl.load(gout_ptr + base_o + 0, mask=m, other=0.0).to(tl.float32) * inv_s8
        p11 = tl.load(gout_ptr + base_o + 1, mask=m, other=0.0).to(tl.float32) * inv_s8
        p12 = tl.load(gout_ptr + base_o + 2, mask=m, other=0.0).to(tl.float32) * inv_s8
        p13 = tl.load(gout_ptr + base_o + 3, mask=m, other=0.0).to(tl.float32) * inv_s8
        p20 = tl.load(gout_ptr + base_o + 4, mask=m, other=0.0).to(tl.float32) * inv_s8
        p21 = tl.load(gout_ptr + base_o + 5, mask=m, other=0.0).to(tl.float32) * inv_s8
        p22 = tl.load(gout_ptr + base_o + 6, mask=m, other=0.0).to(tl.float32) * inv_s8
        p23 = tl.load(gout_ptr + base_o + 7, mask=m, other=0.0).to(tl.float32) * inv_s8

        # grad_a = p1*conj(c) + conj(d)*p2
        t10, t11, t12, t13 = _qmul(p10, p11, p12, p13, c0, -c1, -c2, -c3)
        t20, t21, t22, t23 = _qmul(d0, -d1, -d2, -d3, p20, p21, p22, p23)
        tl.store(dgu_ptr + base_g + 0, (t10 + t20) * sp0, mask=m)
        tl.store(dgu_ptr + base_g + 1, (t11 + t21) * sp1, mask=m)
        tl.store(dgu_ptr + base_g + 2, (t12 + t22) * sp2, mask=m)
        tl.store(dgu_ptr + base_g + 3, (t13 + t23) * sp3, mask=m)

        # grad_b = p2*c - d*p1
        t10, t11, t12, t13 = _qmul(p20, p21, p22, p23, c0, c1, c2, c3)
        t20, t21, t22, t23 = _qmul(d0, d1, d2, d3, p10, p11, p12, p13)
        tl.store(dgu_ptr + base_g + 4, (t10 - t20) * sp4, mask=m)
        tl.store(dgu_ptr + base_g + 5, (t11 - t21) * sp5, mask=m)
        tl.store(dgu_ptr + base_g + 6, (t12 - t22) * sp6, mask=m)
        tl.store(dgu_ptr + base_g + 7, (t13 - t23) * sp7, mask=m)

        # grad_c = conj(a)*p1 + conj(p2)*b
        t10, t11, t12, t13 = _qmul(a0, -a1, -a2, -a3, p10, p11, p12, p13)
        t20, t21, t22, t23 = _qmul(p20, -p21, -p22, -p23, b0, b1, b2, b3)
        tl.store(dgu_ptr + base_u + 0, t10 + t20, mask=m)
        tl.store(dgu_ptr + base_u + 1, t11 + t21, mask=m)
        tl.store(dgu_ptr + base_u + 2, t12 + t22, mask=m)
        tl.store(dgu_ptr + base_u + 3, t13 + t23, mask=m)

        # grad_d = p2*conj(a) - b*conj(p1)
        t10, t11, t12, t13 = _qmul(p20, p21, p22, p23, a0, -a1, -a2, -a3)
        t20, t21, t22, t23 = _qmul(b0, b1, b2, b3, p10, -p11, -p12, -p13)
        tl.store(dgu_ptr + base_u + 4, t10 - t20, mask=m)
        tl.store(dgu_ptr + base_u + 5, t11 - t21, mask=m)
        tl.store(dgu_ptr + base_u + 6, t12 - t22, mask=m)
        tl.store(dgu_ptr + base_u + 7, t13 - t23, mask=m)


class _FusedOctonionSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: torch.Tensor) -> torch.Tensor:
        lead = gu.shape[:-1]
        two_d = gu.shape[-1]
        assert two_d % 16 == 0, f"fused_octonion_swiglu requires 2*d_hid divisible by 16 (got {two_d})"
        d_hid = two_d // 2
        n_oct = d_hid // 8
        gu_c = gu.contiguous().reshape(-1, two_d)
        n_rows = gu_c.shape[0]
        out = torch.empty((n_rows, d_hid), device=gu_c.device, dtype=gu_c.dtype)

        BLOCK_G = 128
        grid = (triton.cdiv(n_rows * n_oct, BLOCK_G),)
        _octonion_swiglu_fwd_kernel[grid](
            gu_c, out, n_rows, n_oct=n_oct, d_hid=d_hid, BLOCK_G=BLOCK_G, num_warps=4
        )
        ctx.save_for_backward(gu_c)
        ctx.d_hid = d_hid
        ctx.n_oct = n_oct
        ctx.lead = lead
        return out.reshape(*lead, d_hid)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (gu_c,) = ctx.saved_tensors
        d_hid = ctx.d_hid
        n_oct = ctx.n_oct
        n_rows = gu_c.shape[0]
        go_c = grad_out.contiguous().reshape(n_rows, d_hid)
        dgu = torch.empty_like(gu_c)

        BLOCK_G = 128
        grid = (triton.cdiv(n_rows * n_oct, BLOCK_G),)
        _octonion_swiglu_bwd_kernel[grid](
            gu_c, go_c, dgu, n_rows, n_oct=n_oct, d_hid=d_hid, BLOCK_G=BLOCK_G, num_warps=4
        )
        return dgu.reshape(*ctx.lead, 2 * d_hid)


def fused_octonion_swiglu(gu: torch.Tensor) -> torch.Tensor:
    """Fused 1-launch Triton Hurwitz Octonion-SwiGLU (`q = 1.0`) operating directly on `w_gate_up(x)`!"""
    assert HAS_TRITON_OCT and gu.is_cuda
    return _FusedOctonionSwiGLUFn.apply(gu)
