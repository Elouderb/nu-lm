"""FP64 Correctness Tests for RGOA Local Secant Curvature Estimator (Section 9)."""

from __future__ import annotations

import torch

from optimizers.rgoa.mirror import mirror_metric
from optimizers.rgoa.secant import fit_secant
from optimizers.rgoa.weyl import apply_basis_single, build_operator_basis


def test_secant_synthetic_linearized_recovery() -> None:
    """Section 9: Recover true small c* from exact linearized secant z = u + sum c*_j Q_j u."""
    torch.manual_seed(0)
    d = 64
    spec = build_operator_basis(16, 8, kind="weyl", include_identity=True, dtype=torch.float64)
    c_true = torch.tensor([0.12, -0.08, 0.06, -0.05, 0.04, -0.03, 0.02, -0.02], dtype=torch.float64)
    assert c_true.abs().sum().item() < 0.5

    x0 = torch.randn(d, dtype=torch.float64)
    m = mirror_metric(x0, q=0.4, s=1.0, kind="asinh")

    # Generate 12 rich secant pairs from exact linearized operator B_lin = I + sum c*_j Q_j
    pairs = []
    eps = 1e-4
    for _ in range(12):
        dy = torch.randn(d, dtype=torch.float64)
        u = dy * torch.rsqrt(m)
        z = u.clone()
        for j in range(spec.K):
            qu = (apply_basis_single(u, j, spec, adjoint=False) + apply_basis_single(u, j, spec, adjoint=True)) / (1.0 + eps)
            z = z + c_true[j] * qu
        dx = z * torch.rsqrt(m)
        pairs.append((dx, dy, m))

    c_est, diag = fit_secant(
        pairs[0][0], pairs[0][1], pairs[0][2], spec,
        eps=eps, delta=0.6, ridge_rel=1e-9, ridge_floor=1e-12, scale_normalize=False, extra_pairs=pairs[1:]
    )
    assert diag.accepted, f"Secant rejected unexpectedly: {diag}"
    err = (c_est - c_true).abs().max().item()
    assert err < 1e-5, f"Synthetic linearized target recovery failed: err={err}"
    print(f"[PASS] test_secant_synthetic_linearized_recovery (max_err={err:.2e})")


def test_secant_scale_invariance_and_per_block() -> None:
    """Verify exact invariance to H -> lambda*H rescaling and per-block [n_blocks, K] recovery."""
    torch.manual_seed(42)
    d, blk, K = 64, 16, 8
    n_blk = d // blk
    spec = build_operator_basis(blk, K, kind="weyl", include_identity=False, dtype=torch.float64)
    c_true_blk = torch.randn(n_blk, K, dtype=torch.float64) * 0.04
    eps = 1e-4
    m = torch.ones(d, dtype=torch.float64)

    # Generate 16 rich pairs under H_scale = 1.0 and H_scale = 1000.0 (z -> z / 1000)
    pairs_1, pairs_1000 = [], []
    for _ in range(16):
        dy = torch.randn(d, dtype=torch.float64)
        u_blk = dy.reshape(n_blk, blk)
        z_blk = u_blk.clone()
        for j in range(K):
            w_u = apply_basis_single(dy, j, spec, adjoint=False).reshape(n_blk, blk)
            wt_u = apply_basis_single(dy, j, spec, adjoint=True).reshape(n_blk, blk)
            z_blk = z_blk + c_true_blk[:, j : j + 1] * ((w_u + wt_u) / (1.0 + eps))
        dx_1 = z_blk.reshape(d)
        pairs_1.append((dx_1, dy, m))
        pairs_1000.append((dx_1 * 1e-3, dy, m))

    # 1. Exact scale invariance on shared fit: rescaling dx by 1e-3 gives identical c_est!
    c_sh_1, d1 = fit_secant(pairs_1[0][0], pairs_1[0][1], m, spec, scale_normalize=True, extra_pairs=pairs_1[1:])
    c_sh_1000, d1000 = fit_secant(pairs_1000[0][0], pairs_1000[0][1], m, spec, scale_normalize=True, extra_pairs=pairs_1000[1:])
    assert d1.accepted and d1000.accepted
    scale_diff = (c_sh_1 - c_sh_1000).abs().max().item()
    assert scale_diff < 1e-12, f"Scale invariance violated: max_diff={scale_diff}"
    assert abs(d1000.bb_scale / d1.bb_scale - 1000.0) < 1e-9

    # 2. Per-block recovery under 1000x rescaling + cached_grams parity!
    c_pb_1000, dp = fit_secant(
        pairs_1000[0][0], pairs_1000[0][1], m, spec,
        eps=eps, delta=0.8, ridge_rel=1e-9, ridge_floor=1e-12,
        scale_normalize=True, per_block=True, extra_pairs=pairs_1000[1:],
    )
    assert dp.accepted and c_pb_1000.shape == (n_blk, K)
    pb_err = (c_pb_1000 - c_true_blk).abs().max().item()
    assert pb_err < 1e-3, f"Per-block recovery failed: max_err={pb_err}"

    # Verify cached_grams matches extra_pairs bit-for-bit
    cache = []
    for dx_i, dy_i, m_i in pairs_1000[1:]:
        _, _, ent = fit_secant(dx_i, dy_i, m_i, spec, eps=eps, delta=0.8, scale_normalize=True, per_block=True, return_gram_rhs=True)
        cache.append(ent)
    c_pb_cached, _ = fit_secant(
        pairs_1000[0][0], pairs_1000[0][1], m, spec,
        eps=eps, delta=0.8, ridge_rel=1e-9, ridge_floor=1e-12,
        scale_normalize=True, per_block=True, cached_grams=cache,
    )
    assert (c_pb_cached - c_pb_1000).abs().max().item() < 1e-13
    print(f"[PASS] test_secant_scale_invariance_and_per_block (scale_diff={scale_diff:.2e}, pb_err={pb_err:.2e})")


def test_secant_zero_and_duplicate_symmetric_directions() -> None:
    """Verify skew-symmetric zero directions & conjugate duplicate pairs are cleanly pruned."""
    # For N=2 (blk=4): (1,1) is skew-symmetric (W+W^T == 0)!
    spec_n2 = build_operator_basis(4, 4, kind="weyl", pairs=[(0, 0), (1, 0), (0, 1), (1, 1)], dtype=torch.float64)
    assert 3 not in spec_n2.active_sym_indices, f"Skew-symmetric (1,1) was not pruned: {spec_n2.active_sym_indices}"

    # For N=4 (blk=8): (1,0) and (3,0) have identical symmetric part X + X^T!
    spec_n4 = build_operator_basis(8, 3, kind="weyl", pairs=[(0, 0), (1, 0), (3, 0)], dtype=torch.float64)
    assert spec_n4.active_sym_indices == (0, 1), f"Duplicate conjugate (3,0) was not pruned: {spec_n4.active_sym_indices}"

    # Fitting with duplicate/zero directions must stay well-conditioned and zero out pruned slots
    torch.manual_seed(1)
    dx = torch.randn(32, dtype=torch.float64)
    dy = dx + 0.1 * torch.randn(32, dtype=torch.float64)
    m = torch.ones(32, dtype=torch.float64)
    c_est, diag = fit_secant(dx, dy, m, spec_n2, delta=0.5)
    assert diag.accepted and c_est[3].item() == 0.0
    print("[PASS] test_secant_zero_and_duplicate_symmetric_directions")


def test_secant_degeneracy_and_safety_gates() -> None:
    """Verify zero/tiny steps, negative curvature, and NaNs are cleanly rejected with zero divide-by-zero."""
    spec = build_operator_basis(16, 8, kind="weyl", dtype=torch.float64)
    m = torch.ones(32, dtype=torch.float64)
    v = torch.randn(32, dtype=torch.float64)

    # Tiny step
    c1, d1 = fit_secant(torch.zeros(32, dtype=torch.float64), v, m, spec)
    assert not d1.accepted and d1.reason == "small_norm" and c1.abs().sum().item() == 0.0

    # Negative curvature (dx^T dy < 0)
    c2, d2 = fit_secant(v, -v, m, spec)
    assert not d2.accepted and d2.reason == "non_positive_curvature" and c2.abs().sum().item() == 0.0

    # NaN safety
    v_nan = v.clone()
    v_nan[0] = float("nan")
    c3, d3 = fit_secant(v_nan, v, m, spec)
    assert not d3.accepted and d3.reason == "nonfinite_input" and torch.isfinite(c3).all()
    print("[PASS] test_secant_degeneracy_and_safety_gates")


if __name__ == "__main__":
    test_secant_synthetic_linearized_recovery()
    test_secant_scale_invariance_and_per_block()
    test_secant_zero_and_duplicate_symmetric_directions()
    test_secant_degeneracy_and_safety_gates()
    print("ALL test_secant.py PASSED!")
