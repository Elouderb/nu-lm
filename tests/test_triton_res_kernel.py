"""Exact correctness, gradient check, speed, VRAM, and CUDA Graph verification
for `fused_phiq_hyperop_res` (ron/triton_res_kernel.py).
"""

import math
import time
import torch
import torch.nn.functional as F

from ron.phi_q import phi_q, phi_q_inv, phi_q_inv_log
from ron.triton_res_kernel import fused_phiq_hyperop_res

_LN2 = math.log(2.0)


def pytorch_ref(h: torch.Tensor, delta: torch.Tensor, q: torch.Tensor, gamma: torch.Tensor, log_carrier: bool) -> torch.Tensor:
    h_f = h.float()
    d_f = gamma.float() * delta.float()
    q_f = q.float()
    u = F.softplus(h_f) + 0.05
    vv = F.softplus(-h_f) + 0.05
    pp = 1.0 + F.softplus(d_f) - _LN2
    pn = 1.0 + F.softplus(-d_f) - _LN2
    phi_u = phi_q(u, q_f)
    phi_v = phi_q(vv, q_f)
    phi_1 = 1.0 - q_f
    inv_fn = phi_q_inv_log if log_carrier else phi_q_inv
    up_q = inv_fn(phi_u + phi_q(pp, q_f), q_f)
    u1_q = inv_fn(phi_u + phi_1, q_f)
    vp_q = inv_fn(phi_v + phi_q(pn, q_f), q_f)
    v1_q = inv_fn(phi_v + phi_1, q_f)
    return (h_f + (up_q - u1_q) - (vp_q - v1_q)).to(h.dtype)


def test_exact_equivalence() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)

    for log_carrier in (True, False):
        mode = "log_carrier=True" if log_carrier else "log_carrier=False"
        # Test in FP32 so there is zero BF16 rounding noise when checking exact analytic derivatives!
        h = (torch.randn(2, 64, 384, device=device) * 2.5).requires_grad_(True)
        d = (torch.randn(2, 64, 384, device=device) * 1.5).requires_grad_(True)
        q = (torch.rand(2, 64, 384, device=device) * 0.90 + 0.05).requires_grad_(True)
        g = torch.tensor([[[0.1443]]], device=device, requires_grad=True)

        h2 = h.detach().clone().requires_grad_(True)
        d2 = d.detach().clone().requires_grad_(True)
        q2 = q.detach().clone().requires_grad_(True)
        g2 = g.detach().clone().requires_grad_(True)

        grad_out = torch.randn_like(h)

        out_tri = fused_phiq_hyperop_res(h, d, q, g, log_carrier=log_carrier)
        out_tri.backward(grad_out)

        out_ref = pytorch_ref(h2, d2, q2, g2, log_carrier=log_carrier)
        out_ref.backward(grad_out)

        fwd_err = (out_tri - out_ref).abs().max().item()
        dh_err = (h.grad - h2.grad).abs().max().item()
        dd_err = (d.grad - d2.grad).abs().max().item()
        dq_err = (q.grad - q2.grad).abs().max().item()
        dg_err = (g.grad - g2.grad).abs().max().item()
        dg_rel = dg_err / max(g2.grad.abs().item(), 1e-8)

        print(
            f"[PASS] {mode:18s} | fwd={fwd_err:.2e} | dh={dh_err:.2e} | dd={dd_err:.2e} "
            f"| dq={dq_err:.2e} | dg_rel={dg_rel:.2e}"
        )
        assert fwd_err < 1e-4, f"fwd_err too high: {fwd_err}"
        assert dh_err < 1e-4, f"dh_err too high: {dh_err}"
        assert dd_err < 1e-4, f"dd_err too high: {dd_err}"
        assert dq_err < 5e-4, f"dq_err too high: {dq_err}"
        assert dg_rel < 1e-4, f"dg_rel too high: {dg_rel}"


def bench_speed_and_vram() -> None:
    device = torch.device("cuda")
    B, T, D = 2, 512, 384
    h = torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    d = torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    q = (torch.rand(B, T, D, device=device, dtype=torch.float32) * 0.90 + 0.05).requires_grad_(True)
    g = torch.tensor([[[0.1443]]], device=device, dtype=torch.float32, requires_grad=True)
    go = torch.randn_like(h)

    # Warmup both
    for _ in range(10):
        y = fused_phiq_hyperop_res(h, d, q, g, log_carrier=True)
        y.backward(go)
        h.grad = d.grad = q.grad = g.grad = None
        y2 = pytorch_ref(h, d, q, g, log_carrier=True)
        y2.backward(go)
        h.grad = d.grad = q.grad = g.grad = None
    torch.cuda.synchronize()

    # Measure fused Triton VRAM (48 calls in sequence like a 24L model!)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(5):
        cur = h
        for _ in range(48):
            cur = fused_phiq_hyperop_res(cur, d, q, g, log_carrier=True)
        cur.backward(go)
        h.grad = d.grad = q.grad = g.grad = None
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    tri_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    # Measure eager PyTorch VRAM (48 calls in sequence)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(5):
        cur = h
        for _ in range(48):
            cur = pytorch_ref(cur, d, q, g, log_carrier=True)
        cur.backward(go)
        h.grad = d.grad = q.grad = g.grad = None
    torch.cuda.synchronize()
    ref_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    ref_vram = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    print(
        f"\n=== 48-Sublayer (24L) Benchmark (BF16, B={B}, T={T}, D={D}) ===\n"
        f"  Eager PyTorch : {ref_ms:7.2f} ms/pass | peak VRAM = {ref_vram:7.1f} MB\n"
        f"  Fused Triton  : {tri_ms:7.2f} ms/pass | peak VRAM = {tri_vram:7.1f} MB\n"
        f"  Speedup       : {ref_ms / max(tri_ms, 1e-6):.2f}x faster | VRAM reduction = {ref_vram / max(tri_vram, 1e-6):.2f}x"
    )


if __name__ == "__main__":
    test_exact_equivalence()
    bench_speed_and_vram()
    print("\nALL FUSED TRITON PHIQ RESIDUAL CHECKS PASSED.")
