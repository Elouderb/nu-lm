"""FP64 Correctness Tests for RGOA Shared Update Cell (Section 9)."""

from __future__ import annotations

import torch

from optimizers.rgoa.cell import CellControls, update_cell
from optimizers.rgoa.weyl import build_operator_basis, spectral_bounds


def test_cell_sgd_identity_and_descent() -> None:
    torch.manual_seed(0)
    d = 32
    spec = build_operator_basis(16, 8, kind="weyl", dtype=torch.float64)
    x = torch.randn(d, dtype=torch.float64)
    g = torch.randn(d, dtype=torch.float64)

    # 1. Exact SGD identity when c=0, q=0 for BOTH v1 and exact variants (to FP64 machine epsilon!)
    for variant in ("v1", "exact"):
        ctrl0 = CellControls(lr=0.1, c=torch.zeros(spec.K, dtype=torch.float64), q=0.0, s=1.0, variant=variant)
        x_next = update_cell(x, g, ctrl0, spec=spec)
        assert (x_next - (x - 0.1 * g)).abs().max().item() < 1e-14

    # 2. Strict descent direction dot(g, update) < 0 across random admissible controls
    for variant in ("v1", "exact"):
        for mirror_kind in ("asinh", "log1p"):
            for _ in range(10):
                c = torch.randn(spec.K, dtype=torch.float64) * 2.0
                ctrl = CellControls(
                    lr=0.05, c=c, q=0.75, s=0.8, delta=0.8, eps=1e-4, mirror_kind=mirror_kind, variant=variant
                )
                x_next = update_cell(x, g, ctrl, spec=spec)
                disp = x_next - x
                assert torch.dot(g, disp).item() < 0.0
    print("[PASS] test_cell_sgd_identity_and_descent")


def test_exact_vs_v1_quadratic_step_error() -> None:
    """Section 9: ||U_exact(x,g;eta) - U_v1(x,g;eta)|| must scale quadratically O(eta^2) as eta -> 0."""
    torch.manual_seed(1)
    d = 32
    spec = build_operator_basis(16, 8, kind="weyl", dtype=torch.float64)
    x = torch.randn(d, dtype=torch.float64)
    g = torch.randn(d, dtype=torch.float64)
    c = torch.randn(spec.K, dtype=torch.float64) * 0.2

    errs = []
    for eta in (1e-2, 5e-3, 2.5e-3):
        u_v1 = update_cell(x, g, CellControls(lr=eta, c=c, q=0.6, s=0.9, delta=0.5, variant="v1"), spec=spec)
        u_ex = update_cell(x, g, CellControls(lr=eta, c=c, q=0.6, s=0.9, delta=0.5, variant="exact"), spec=spec)
        errs.append(torch.linalg.norm(u_ex - u_v1).item())
    # Halving eta must shrink error by ~4.0x
    ratio1 = errs[0] / errs[1]
    ratio2 = errs[1] / errs[2]
    assert 3.85 < ratio1 < 4.15 and 3.92 < ratio2 < 4.08, f"Expected ~4.0x O(eta^2), got ratios {ratio1:.3f}, {ratio2:.3f}"
    print(f"[PASS] test_exact_vs_v1_quadratic_step_error (ratios={ratio1:.3f}, {ratio2:.3f})")


def test_guaranteed_finite_step_descent_bound() -> None:
    """Section 2.4 theorem: L(x_next) <= L(x) - eta*(mu - L_sm*eta*Lambda^2/2)*||g||^2 for ANY admissible controls."""
    torch.manual_seed(2)
    d = 32
    Q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    eigs = torch.logspace(0.0, 2.0, d, dtype=torch.float64)  # L_smooth = 100.0
    H = Q @ torch.diag(eigs) @ Q.T
    L_sm = float(eigs.max().item())

    delta, eps, q_max = 0.6, 1e-4, 0.75
    b_min, b_max = spectral_bounds(delta, eps)
    mu = b_min
    Lam = b_max / (1.0 - q_max)
    eta = mu / (L_sm * Lam * Lam)  # Guaranteed optimal theoretical safe step!

    spec = build_operator_basis(16, 8, kind="weyl", dtype=torch.float64)
    x = torch.randn(d, dtype=torch.float64)
    for _ in range(15):
        g = H @ x
        loss_before = 0.5 * torch.dot(x, g).item()
        c_rand = torch.randn(spec.K, dtype=torch.float64) * 3.0  # adversarial random controls!
        ctrl = CellControls(lr=eta, c=c_rand, q=q_max, s=0.5, delta=delta, eps=eps, q_max=q_max, variant="v1")
        x_next = update_cell(x, g, ctrl, spec=spec)
        loss_after = 0.5 * torch.dot(x_next, H @ x_next).item()
        bound = loss_before - eta * (mu - 0.5 * L_sm * eta * Lam * Lam) * torch.dot(g, g).item()
        assert loss_after <= bound + 1e-12, f"Descent theorem violated: {loss_after} > {bound}"
        x = x_next
    print("[PASS] test_guaranteed_finite_step_descent_bound")


if __name__ == "__main__":
    test_cell_sgd_identity_and_descent()
    test_exact_vs_v1_quadratic_step_error()
    test_guaranteed_finite_step_descent_bound()
    print("ALL test_cell.py PASSED!")
