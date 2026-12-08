"""Numerical equivalence + micro-benchmark for RON fused Triton kernels."""

import time
import torch

from ron.phi_q import PhiQLUTTransition, _PhiQLUTFn, _PhiQInvLogFn
from ron.operators import _BinarizeSTE
from ron.triton_kernels import (
    HAS_TRITON,
    triton_binarize_ste,
    triton_phiq_inv_log,
    triton_phiq_lut,
)


def _ref_binarize_ste(w: torch.Tensor) -> torch.Tensor:
    rms = w.detach().pow(2).mean().sqrt().clamp(min=1e-6)
    return _BinarizeSTE.apply(w / rms)


def test_phiq_lut():
    assert HAS_TRITON, "triton not installed"
    lut = PhiQLUTTransition(0.65, 0.35).cuda()
    for dtype, tol in [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)]:
        # Cover interior [-12, 24] AND both linear tails
        s_ref = (torch.randn(8, 256, 384, device="cuda", dtype=dtype) * 10.0).detach().requires_grad_(True)
        s_tri = s_ref.detach().clone().requires_grad_(True)
        g_out = torch.randn_like(s_ref)

        y_ref = _PhiQLUTFn.apply(
            s_ref, lut.y_table, lut.dy_table,
            lut.s_min, lut.s_max, lut.inv_step,
            lut.slope_neg, lut.slope_pos, lut.y_left, lut.y_right,
        )
        y_tri = triton_phiq_lut(
            s_tri, lut.y_table, lut.dy_table,
            lut.s_min, lut.s_max, lut.inv_step,
            lut.slope_neg, lut.slope_pos, lut.y_left, lut.y_right,
        )
        y_ref.backward(g_out)
        y_tri.backward(g_out)

        fwd_err = (y_ref.float() - y_tri.float()).abs().max().item()
        bwd_err = (s_ref.grad.float() - s_tri.grad.float()).abs().max().item()
        print(f"[PhiQ LUT {str(dtype):15s}] fwd_max_err={fwd_err:.2e}  bwd_max_err={bwd_err:.2e}")
        assert fwd_err < tol, f"PhiQ LUT fwd err {fwd_err}"
        assert bwd_err < tol, f"PhiQ LUT bwd err {bwd_err}"


def test_phiq_inv_log():
    for q_mode in ["scalar", "per_channel"]:
        for dtype, tol_s, tol_q in [(torch.float32, 1e-4, 2e-3), (torch.bfloat16, 2e-2, 5e-2)]:
            s_ref = (torch.randn(4, 128, 384, device="cuda", dtype=dtype) * 6.0).detach().requires_grad_(True)
            s_tri = s_ref.detach().clone().requires_grad_(True)
            if q_mode == "scalar":
                q_base = torch.tensor([0.37], device="cuda", dtype=dtype)
            else:
                q_base = (torch.rand(384, device="cuda", dtype=dtype) * 0.9 + 0.05)
            q_ref = q_base.detach().clone().requires_grad_(True)
            q_tri = q_base.detach().clone().requires_grad_(True)
            g_out = torch.randn_like(s_ref) * 0.01

            u_ref = _PhiQInvLogFn.apply(s_ref, q_ref)
            u_tri = triton_phiq_inv_log(s_tri, q_tri)
            u_ref.backward(g_out)
            u_tri.backward(g_out)

            fwd_err = (u_ref.float() - u_tri.float()).abs().max().item()
            gs_err = (s_ref.grad.float() - s_tri.grad.float()).abs().max().item()
            # Relative error on grad_q since atomic float32 sum over 196k elems has small order diff
            gq_abs = (q_ref.grad.float() - q_tri.grad.float()).abs().max().item()
            gq_rel = gq_abs / (q_ref.grad.float().abs().max().item() + 1e-6)
            print(
                f"[PhiQ Inv {q_mode:11s} {str(dtype):15s}] "
                f"fwd={fwd_err:.2e}  gs={gs_err:.2e}  gq_rel={gq_rel:.2e}"
            )
            assert fwd_err < tol_s
            assert gs_err < tol_s
            assert gq_rel < tol_q


def test_binarize_ste():
    for out_dtype in [torch.float32, torch.bfloat16]:
        w_ref = (torch.randn(1024, 384, device="cuda", dtype=torch.float32) * 0.1).detach().requires_grad_(True)
        w_tri = w_ref.detach().clone().requires_grad_(True)
        g_out = torch.randn(1024, 384, device="cuda", dtype=out_dtype)

        y_ref = _ref_binarize_ste(w_ref).to(out_dtype)
        y_tri = triton_binarize_ste(w_tri, out_dtype=out_dtype)
        y_ref.backward(g_out)
        y_tri.backward(g_out)

        fwd_err = (y_ref.float() - y_tri.float()).abs().max().item()
        bwd_err = (w_ref.grad - w_tri.grad).abs().max().item()
        print(f"[BinarizeSTE -> {str(out_dtype):15s}] fwd_max_err={fwd_err:.2e}  bwd_max_err={bwd_err:.2e}")
        assert fwd_err == 0.0
        assert bwd_err < 1e-5


def bench_kernels():
    lut = PhiQLUTTransition(0.65, 0.35).cuda()
    s = torch.randn(8, 256, 384, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(s)
    q = (torch.rand(384, device="cuda", dtype=torch.bfloat16) * 0.9 + 0.05).requires_grad_(True)
    w = (torch.randn(1024, 384, device="cuda", dtype=torch.float32) * 0.1).requires_grad_(True)
    gw = torch.randn(1024, 384, device="cuda", dtype=torch.bfloat16)

    def _time(fn, iters=100):
        for _ in range(15):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    def lut_ref():
        s.grad = None
        y = _PhiQLUTFn.apply(
            s, lut.y_table, lut.dy_table,
            lut.s_min, lut.s_max, lut.inv_step,
            lut.slope_neg, lut.slope_pos, lut.y_left, lut.y_right,
        )
        y.backward(g)

    def lut_tri():
        s.grad = None
        y = triton_phiq_lut(
            s, lut.y_table, lut.dy_table,
            lut.s_min, lut.s_max, lut.inv_step,
            lut.slope_neg, lut.slope_pos, lut.y_left, lut.y_right,
        )
        y.backward(g)

    def inv_ref():
        s.grad = None
        q.grad = None
        u = _PhiQInvLogFn.apply(s, q)
        u.backward(g)

    def inv_tri():
        s.grad = None
        q.grad = None
        u = triton_phiq_inv_log(s, q)
        u.backward(g)

    def bin_ref():
        w.grad = None
        y = _ref_binarize_ste(w).to(torch.bfloat16)
        y.backward(gw)

    def bin_tri():
        w.grad = None
        y = triton_binarize_ste(w, out_dtype=torch.bfloat16)
        y.backward(gw)

    print("\n--- Kernel Fwd+Bwd Latency (ms, bf16, RTX 3070) ---")
    for name, f_ref, f_tri in [
        ("PhiQ_LUT (8x256x384)    ", lut_ref, lut_tri),
        ("PhiQ_InvLog (8x256x384) ", inv_ref, inv_tri),
        ("BinarizeSTE (1024x384)  ", bin_ref, bin_tri),
    ]:
        t_ref = _time(f_ref)
        t_tri = _time(f_tri)
        print(f"  {name}: eager={t_ref:.3f} ms  triton={t_tri:.3f} ms  speedup={t_ref / t_tri:.2f}x")


if __name__ == "__main__":
    test_phiq_lut()
    test_phiq_inv_log()
    test_binarize_ste()
    bench_kernels()
    print("\nALL TRITON KERNEL TESTS PASSED!")
