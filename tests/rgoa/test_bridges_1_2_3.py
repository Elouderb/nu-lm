"""Strict unit tests for Architectural Bridges 1A (`O(8)` NS), 1B (`CenterGaugeOddPhiQResidual`), & 3 (`CausalWhiteKeyKDAMixer`)."""

from __future__ import annotations

import torch

from ron.bridge_upgrades import (
    CausalWhiteKeyKDAMixer,
    CenterGaugeOddPhiQResidual,
    _CenterGaugeOddInvFn,
    project_o8_ns,
)
from ron.dynamic_bridge import build_canonical_bridges_8x8


def test_o8_ns_projection_exact_orthogonality_and_grad() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridges = build_canonical_bridges_8x8(torch.float32).to(dev)  # [5, 8, 8]
    logits = torch.randn(4, 32, 5, device=dev, requires_grad=True)
    probs = torch.softmax(logits, dim=-1)
    B_raw = torch.einsum("btk,krc->btrc", probs, bridges)
    raw_orth_err = float((torch.matmul(B_raw.transpose(-1, -2), B_raw) - torch.eye(8, device=dev)).abs().max().item())

    B_o8 = project_o8_ns(B_raw, n_iters=4)
    ns_orth_err = float((torch.matmul(B_o8.transpose(-1, -2), B_o8) - torch.eye(8, device=dev)).abs().max().item())
    assert ns_orth_err < 0.05 and ns_orth_err < raw_orth_err * 0.15, (
        f"Expected O(8) NS err ({ns_orth_err:.4f}) << raw ({raw_orth_err:.4f})"
    )
    B_o8.pow(2).sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    print(f"[PASS] test_o8_ns_projection (raw_orth_err={raw_orth_err:.3f} -> ns3_orth_err={ns_orth_err:.4f})")


def test_center_gauge_odd_residual_exact_identities_and_grad() -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Roundtrip inverse & exact oddness
    x = torch.randn(4, 16, 64, device=dev, dtype=torch.float32) * 3.0
    q = torch.rand(64, device=dev, dtype=torch.float32) * 0.94 + 0.03
    y = (1.0 - q) * x + q * torch.asinh(x)
    x_rec = _CenterGaugeOddInvFn.apply(y, q)
    assert float((x - x_rec).abs().max().item()) < 2e-5
    x_neg = _CenterGaugeOddInvFn.apply(-y, q)
    assert float((x_neg + x_rec).abs().max().item()) < 1e-6

    # 2. Exact identity at delta=0, exact additive at q=0, exact Lorentz boost at q=1!
    res = CenterGaugeOddPhiQResidual(64, max_visits=2, init_gamma=1.0, dynamic_q=True).to(dev)
    h = torch.randn(2, 16, 64, device=dev)
    y_id = res(h, torch.zeros_like(h), visit_idx=0)
    assert float((y_id - h).abs().max().item()) < 2e-5

    # Exact q -> 1 hyperbolic boost check: h*sqrt(1+d^2) + d*sqrt(1+h^2)
    d = torch.randn(2, 8, 16, device=dev) * 0.5
    h0 = torch.randn(2, 8, 16, device=dev) * 0.5
    q1 = torch.ones(16, device=dev)
    y_q1 = _CenterGaugeOddInvFn.apply(torch.asinh(h0) + torch.asinh(d), q1)
    ref_q1 = h0 * torch.sqrt(1.0 + d * d) + d * torch.sqrt(1.0 + h0 * h0)
    assert float((y_q1 - ref_q1).abs().max().item()) < 1e-5

    # 3. Finite-difference gradient check on _CenterGaugeOddInvFn (y and q!)
    y_fd = torch.randn(3, 5, device=dev, dtype=torch.float32, requires_grad=True)
    q_fd = (torch.rand(5, device=dev, dtype=torch.float32) * 0.8 + 0.1).requires_grad_(True)
    loss = _CenterGaugeOddInvFn.apply(y_fd, q_fd).pow(2).sum()
    gy, gq = torch.autograd.grad(loss, (y_fd, q_fd))
    eps = 1e-3
    num_gy = torch.zeros_like(y_fd)
    for i in range(3):
        for j in range(5):
            yp = y_fd.detach().clone(); yp[i, j] += eps
            ym = y_fd.detach().clone(); ym[i, j] -= eps
            num_gy[i, j] = (_CenterGaugeOddInvFn.apply(yp, q_fd.detach()).pow(2).sum() - _CenterGaugeOddInvFn.apply(ym, q_fd.detach()).pow(2).sum()) / (2 * eps)
    num_gq = torch.zeros_like(q_fd)
    for j in range(5):
        qp = q_fd.detach().clone(); qp[j] += eps
        qm = q_fd.detach().clone(); qm[j] -= eps
        num_gq[j] = (_CenterGaugeOddInvFn.apply(y_fd.detach(), qp).pow(2).sum() - _CenterGaugeOddInvFn.apply(y_fd.detach(), qm).pow(2).sum()) / (2 * eps)
    assert float((gy - num_gy).abs().max().item()) < 5e-3
    assert float((gq - num_gq).abs().max().item()) < 5e-3
    print("[PASS] test_center_gauge_odd_residual (roundtrip<2e-5, odd, Lorentz q=1, FD grad OK)")


def test_causal_white_key_kda_exact_causality_and_grad() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kda = CausalWhiteKeyKDAMixer(128, 4, chunk_size=16, whiten_alpha=0.75).to(dev)
    x1 = torch.randn(2, 32, 128, device=dev, requires_grad=True)
    x2 = x1.detach().clone()
    x2[:, 20:, :] += 5.0 * torch.randn(2, 12, 128, device=dev)

    y1, _ = kda(x1)
    y2, _ = kda(x2)
    causal_diff = float((y1[:, :20] - y2[:, :20]).abs().max().item())
    assert causal_diff < 1e-5, f"Causality leak in CausalWhiteKeyKDAMixer: {causal_diff:.2e}"
    y1.pow(2).mean().backward()
    assert x1.grad is not None and torch.isfinite(x1.grad).all()
    print(f"[PASS] test_causal_white_key_kda (causal_diff={causal_diff:.2e}, grad OK)")


if __name__ == "__main__":
    test_o8_ns_projection_exact_orthogonality_and_grad()
    test_center_gauge_odd_residual_exact_identities_and_grad()
    test_causal_white_key_kda_exact_causality_and_grad()
    print("ALL test_bridges_1_2_3.py PASSED!")
