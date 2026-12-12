"""FP64 Correctness Tests for RGOA Stage 6 Contractive Equilibrium Refinement (Section 9).

Verifies every required invariant from `rgoa_optimizer_handoff.md` Section 9:
  1. Exact match to analytic affine fixed point z* = (I - R)^{-1} b (<1e-12 in FP64)
  2. Exact Banach a posteriori error bound ||z_n - z*|| <= ||z_n - F(z_n)|| / (1 - kappa) at every step n
  3. Global contraction uniqueness from 5 wildly different initializations z0 (none, l2, l1, tanh, Weyl R)
  4. Exact implicit vs. unrolled vs. FP64 central finite-difference gradient parity (<1e-7)
     for unclipped affine, L2 interior, L2 active boundary, and nonlinear tanh!
"""

from __future__ import annotations

import torch

from optimizers.rgoa.equilibrium import (
    EquilibriumConfig,
    analytic_affine_equilibrium,
    bound_contractive_matrix,
    bound_contractive_weyl_matrix,
    refinement_step,
    solve_equilibrium,
)
from optimizers.rgoa.weyl import build_operator_basis


def test_analytic_affine_reference_and_bounds() -> None:
    torch.manual_seed(0)
    d_z = 16
    b = torch.randn(d_z, dtype=torch.float64)
    R_raw = torch.randn(d_z, d_z, dtype=torch.float64) * 2.0
    R = bound_contractive_matrix(R_raw, r_bound=0.65)
    # Spectral norm strictly <= 0.65
    smax = float(torch.linalg.matrix_norm(R, ord=2).item())
    assert smax < 0.65, f"Spectral norm bound violated: {smax}"

    z_ref = analytic_affine_equilibrium(b, R)
    cfg = EquilibriumConfig(alpha=0.8, r_bound=0.65, proj="none", nonlinearity="none", max_iters=120, tol=1e-14)
    z_sol, diag = solve_equilibrium(b, R, cfg)
    err = float(torch.linalg.norm(z_sol - z_ref).item())
    assert diag.converged and err < 1e-12, f"Analytic affine mismatch: err={err:.2e}"

    # Verify a posteriori bound at EVERY iteration n = 1..16
    z = torch.randn(d_z, dtype=torch.float64) * 5.0
    kappa = cfg.kappa
    for n in range(1, 17):
        z_next = refinement_step(z, b, R, cfg.alpha, cfg.proj, cfg.z_radius, cfg.nonlinearity)
        step_diff = float(torch.linalg.norm(z_next - z).item())
        err_before = float(torch.linalg.norm(z - z_ref).item())
        err_after = float(torch.linalg.norm(z_next - z_ref).item())
        assert err_before <= step_diff / (1.0 - kappa) + 1e-12
        assert err_after <= (kappa / (1.0 - kappa)) * step_diff + 1e-12
        z = z_next
    print(f"[PASS] test_analytic_affine_reference_and_bounds (smax={smax:.3f}, err={err:.2e})")


def test_global_contraction_uniqueness_and_weyl_R() -> None:
    torch.manual_seed(1)
    d_z = 16
    spec = build_operator_basis(16, 8, kind="weyl", include_identity=False, dtype=torch.float64)
    w_raw = torch.randn(8, dtype=torch.float64) * 3.0
    R_weyl = bound_contractive_weyl_matrix(w_raw, spec, d_z=d_z, r_bound=0.6)
    smax_w = float(torch.linalg.matrix_norm(R_weyl, ord=2).item())
    assert smax_w < 0.6 + 1e-12

    b = torch.randn(d_z, dtype=torch.float64) * 2.5
    for proj, nonlin in [("l2", "none"), ("l1", "none"), ("l2", "tanh")]:
        cfg = EquilibriumConfig(
            alpha=0.75, r_bound=0.6, proj=proj, z_radius=1.5, nonlinearity=nonlin, max_iters=150, tol=1e-13
        )
        z_solutions = []
        for s in range(5):
            z0 = torch.randn(d_z, dtype=torch.float64) * (10.0 * (s + 1))
            zs, dg = solve_equilibrium(b, R_weyl, cfg, z0=z0)
            assert dg.converged
            z_solutions.append(zs)
        for zs in z_solutions[1:]:
            diff = float(torch.linalg.norm(zs - z_solutions[0]).item())
            assert diff < 1e-11, f"Non-unique fixed point ({proj}, {nonlin}): diff={diff:.2e}"
    print(f"[PASS] test_global_contraction_uniqueness_and_weyl_R (smax_weyl={smax_w:.3f})")


def test_implicit_vs_unrolled_and_fd_gradients_fp64() -> None:
    """Section 9: Verify exact implicit vs unrolled vs central FD gradients in FP64."""
    torch.manual_seed(2)
    d_z = 8
    w_loss = torch.randn(d_z, dtype=torch.float64)

    # Test 1: Unclipped affine, Test 2: L2 interior, Test 3: L2 ACTIVE boundary, Test 4: Nonlinear tanh!
    cases = [
        ("affine", "none", 10.0, "none", 1.0),
        ("l2_interior", "l2", 10.0, "none", 1.0),
        ("l2_boundary", "l2", 0.5, "none", 2.0),   # forces ||z*||_2 == 0.5 boundary!
        ("l2_tanh", "l2", 1.5, "tanh", 1.5),
    ]
    for cname, proj, rad, nonlin, b_scale in cases:
        b_base = torch.randn(d_z, dtype=torch.float64) * b_scale
        R_raw = torch.randn(d_z, d_z, dtype=torch.float64) * 1.5
        R_base = bound_contractive_matrix(R_raw, r_bound=0.55)

        cfg_unr = EquilibriumConfig(
            alpha=0.8, r_bound=0.55, proj=proj, z_radius=rad, nonlinearity=nonlin,
            max_iters=120, tol=1e-13, diff_mode="unrolled",
        )
        cfg_imp = EquilibriumConfig(
            alpha=0.8, r_bound=0.55, proj=proj, z_radius=rad, nonlinearity=nonlin,
            max_iters=120, tol=1e-13, diff_mode="implicit",
        )

        # Unrolled gradients
        b_u = b_base.clone().requires_grad_(True)
        R_u = R_base.clone().requires_grad_(True)
        z_u, _ = solve_equilibrium(b_u, R_u, cfg_unr)
        loss_u = 0.5 * torch.sum((z_u - w_loss) ** 2)
        gb_u, gR_u = torch.autograd.grad(loss_u, (b_u, R_u))

        # Implicit gradients
        b_i = b_base.clone().requires_grad_(True)
        R_i = R_base.clone().requires_grad_(True)
        z_i, diag_i = solve_equilibrium(b_i, R_i, cfg_imp)
        loss_i = 0.5 * torch.sum((z_i - w_loss) ** 2)
        gb_i, gR_i = torch.autograd.grad(loss_i, (b_i, R_i))

        assert (z_u - z_i).abs().max().item() < 1e-12
        rel_b = float(torch.linalg.norm(gb_u - gb_i).item() / max(torch.linalg.norm(gb_u).item(), 1e-12))
        rel_R = float(torch.linalg.norm(gR_u - gR_i).item() / max(torch.linalg.norm(gR_u).item(), 1e-12))
        assert rel_b < 1e-9 and rel_R < 1e-9, f"Implicit vs unrolled mismatch ({cname}): rel_b={rel_b:.2e}, rel_R={rel_R:.2e}"

        # Independent central FD check on b!
        eps_fd = 1e-6
        gb_fd = torch.zeros_like(b_base)
        for idx in range(d_z):
            bp = b_base.clone(); bp[idx] += eps_fd
            bm = b_base.clone(); bm[idx] -= eps_fd
            zp, _ = solve_equilibrium(bp, R_base, cfg_unr)
            zm, _ = solve_equilibrium(bm, R_base, cfg_unr)
            lp = 0.5 * torch.sum((zp - w_loss) ** 2)
            lm = 0.5 * torch.sum((zm - w_loss) ** 2)
            gb_fd[idx] = (lp - lm) / (2.0 * eps_fd)
        rel_fd = float(torch.linalg.norm(gb_i - gb_fd).item() / max(torch.linalg.norm(gb_fd).item(), 1e-12))
        assert rel_fd < 1e-7, f"Implicit vs FD mismatch ({cname}): rel_fd={rel_fd:.2e}"
        if cname == "l2_boundary":
            assert diag_i.hit_boundary, "Expected l2_boundary test to hit L2 boundary!"

    print(f"[PASS] test_implicit_vs_unrolled_and_fd_gradients_fp64 (rel_b={rel_b:.2e}, rel_R={rel_R:.2e}, rel_fd={rel_fd:.2e})")


if __name__ == "__main__":
    test_analytic_affine_reference_and_bounds()
    test_global_contraction_uniqueness_and_weyl_R()
    test_implicit_vs_unrolled_and_fd_gradients_fp64()
    print("ALL test_equilibrium.py PASSED!")
