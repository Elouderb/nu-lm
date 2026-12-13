"""Exact Forward, Backward, & Latency Parity Tests for `ron/triton_bridge1_kernels.py`."""

from __future__ import annotations

import time
import torch

from ron.bridge_upgrades import _CenterGaugeOddInvFn, project_o8_ns
from ron.dynamic_bridge import build_canonical_bridges_8x8
from ron.triton_bridge1_kernels import fused_center_odd_phiq_res_logits, fused_o8_ns_project
from ron.triton_res_kernel import fused_phiq_hyperop_res_logits


def test_fused_center_odd_phiq_parity_and_speed() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    B, T, D = 8, 256, 256
    h1 = torch.randn(B, T, D, device=dev, dtype=torch.float32, requires_grad=True)
    d1 = torch.randn(B, T, D, device=dev, dtype=torch.float32, requires_grad=True)
    ql1 = torch.randn(D, device=dev, dtype=torch.float32, requires_grad=True)
    qd1 = (torch.randn(B, T, D, device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    g1 = torch.tensor([[0.75]], device=dev, dtype=torch.float32, requires_grad=True)

    h2, d2, ql2, qd2, g2 = [t.detach().clone().requires_grad_(True) for t in (h1, d1, ql1, qd1, g1)]

    # Reference
    q_ref = torch.sigmoid(ql1 + qd1) * 0.94 + 0.03
    omq = 1.0 - q_ref
    df = g1 * d1
    y_ref = _CenterGaugeOddInvFn.apply((omq * h1 + q_ref * torch.asinh(h1)) + (omq * df + q_ref * torch.asinh(df)), q_ref)
    # Fused Triton
    y_tri = fused_center_odd_phiq_res_logits(h2, d2, ql2, qd2, g2)

    fwd_err = float((y_ref - y_tri).abs().max().item())
    assert fwd_err < 1e-5, f"CenterOdd fwd mismatch: {fwd_err:.2e}"

    go = torch.randn_like(y_ref)
    (y_ref * go).sum().backward()
    (y_tri * go).sum().backward()
    g_errs = [float((a.grad - b.grad).abs().max().item()) for a, b in [(h1, h2), (d1, d2), (ql1, ql2), (qd1, qd2), (g1, g2)]]
    assert max(g_errs) < 2e-3, f"CenterOdd bwd mismatch: {g_errs}"

    # Speed comparison vs 4-solve fused_phiq_hyperop_res_logits in BF16!
    hb, db, qdb = h2.detach().bfloat16().requires_grad_(True), d2.detach().bfloat16().requires_grad_(True), qd2.detach().bfloat16().requires_grad_(True)
    for _ in range(5):
        fused_phiq_hyperop_res_logits(hb, db, ql2, qdb, g2, log_carrier=True).sum().backward()
        fused_center_odd_phiq_res_logits(hb, db, ql2, qdb, g2).sum().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        fused_phiq_hyperop_res_logits(hb, db, ql2, qdb, g2, log_carrier=True).sum().backward()
    torch.cuda.synchronize()
    t_old = (time.perf_counter() - t0) * 1000 / 50
    t0 = time.perf_counter()
    for _ in range(50):
        fused_center_odd_phiq_res_logits(hb, db, ql2, qdb, g2).sum().backward()
    torch.cuda.synchronize()
    t_new = (time.perf_counter() - t0) * 1000 / 50
    print(f"[PASS] fused_center_odd_phiq (fwd_err={fwd_err:.2e}, max_bwd_err={max(g_errs):.2e}, 4-solve={t_old:.3f}ms vs 1-solve={t_new:.3f}ms -> {t_old/t_new:.2f}x faster!)")


def test_fused_o8_ns_parity_and_speed() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1)
    bridges = build_canonical_bridges_8x8(torch.float32).to(dev)
    probs = torch.softmax(torch.randn(8, 256, 5, device=dev), dim=-1)
    B1 = torch.einsum("btk,krc->btrc", probs, bridges).detach().requires_grad_(True)
    B2 = B1.detach().clone().requires_grad_(True)

    y1 = project_o8_ns(B1, n_iters=3)
    y2 = fused_o8_ns_project(B2)
    fwd_err = float((y1 - y2).abs().max().item())
    assert fwd_err < 1e-4, f"O8 NS fwd mismatch: {fwd_err:.2e}"

    go = torch.randn_like(y1)
    (y1 * go).sum().backward()
    (y2 * go).sum().backward()
    bwd_err = float((B1.grad - B2.grad).abs().max().item())
    assert bwd_err < 1e-3, f"O8 NS bwd mismatch: {bwd_err:.2e}"

    # Speed comparison!
    for _ in range(5):
        project_o8_ns(B1, n_iters=3).sum().backward()
        fused_o8_ns_project(B2).sum().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        project_o8_ns(B1, n_iters=3).sum().backward()
    torch.cuda.synchronize()
    t_eager = (time.perf_counter() - t0) * 1000 / 50
    t0 = time.perf_counter()
    for _ in range(50):
        fused_o8_ns_project(B2).sum().backward()
    torch.cuda.synchronize()
    t_fused = (time.perf_counter() - t0) * 1000 / 50
    print(f"[PASS] fused_o8_ns_project (fwd_err={fwd_err:.2e}, bwd_err={bwd_err:.2e}, eager={t_eager:.3f}ms vs fused={t_fused:.3f}ms -> {t_eager/t_fused:.2f}x faster!)")


if __name__ == "__main__":
    test_fused_center_odd_phiq_parity_and_speed()
    test_fused_o8_ns_parity_and_speed()
    print("ALL test_triton_bridge1.py PASSED!")
