"""FP64 Correctness Tests for RGOA Signed Phi Mirror Geometry (Section 9)."""

from __future__ import annotations

import torch

from optimizers.rgoa.mirror import mirror_inv, mirror_map, mirror_metric


def test_mirror_roundtrip_monotonicity_and_symmetry() -> None:
    w = torch.tensor(
        [-1e4, -100.0, -5.0, -1.0, -1e-3, -1e-9, 0.0, 1e-9, 1e-3, 1.0, 5.0, 100.0, 1e4],
        dtype=torch.float64,
    )
    for kind in ("asinh", "log1p"):
        for s in (0.05, 1.0, 10.0):
            for q in (0.0, 0.25, 0.5, 0.75, 0.9):
                z = mirror_map(w, q, s, kind=kind)
                # Odd symmetry: phi(-w) == -phi(w)
                assert (mirror_map(-w, q, s, kind=kind) + z).abs().max().item() < 1e-13
                # Strict monotonicity
                assert bool((z[1:] > z[:-1]).all())
                # Exact q=0 identity
                if q == 0.0:
                    assert (z - w).abs().max().item() == 0.0
                    assert (mirror_inv(z, q, s, kind=kind) - z).abs().max().item() == 0.0
                    assert (mirror_metric(w, q, s, kind=kind) - 1.0).abs().max().item() == 0.0
                # Exact round-trip inv(map(w)) == w and map(inv(z)) == z
                w_rec = mirror_inv(z, q, s, kind=kind)
                rel_err = ((w_rec - w).abs() / (1.0 + w.abs())).max().item()
                assert rel_err < 1e-12, f"{kind} q={q} s={s}: rel_err={rel_err}"
                z_rec = mirror_map(w_rec, q, s, kind=kind)
                z_err = ((z_rec - z).abs() / (1.0 + z.abs())).max().item()
                assert z_err < 1e-12, f"{kind} q={q} s={s}: z_err={z_err}"

                # Metric bounds: (1 - q) <= m(w) <= 1.0
                m = mirror_metric(w, q, s, kind=kind)
                assert m.min().item() >= (1.0 - q) - 1e-14
                assert m.max().item() <= 1.0 + 1e-14
    print("[PASS] test_mirror_roundtrip_monotonicity_and_symmetry")


def test_mirror_metric_finite_difference() -> None:
    eps = 1e-6
    w = torch.tensor([-12.3, -1.7, -0.05, 0.0, 0.05, 1.7, 12.3], dtype=torch.float64)
    for kind in ("asinh", "log1p"):
        for q in (0.0, 0.35, 0.8):
            m_an = mirror_metric(w, q, s=0.7, kind=kind)
            m_fd = (mirror_map(w + eps, q, s=0.7, kind=kind) - mirror_map(w - eps, q, s=0.7, kind=kind)) / (2.0 * eps)
            # Note: log1p has continuous 1st derivative at 0 (m(0)=1) but kink in 2nd deriv -> O(eps) at 0
            tol = 1e-5 if kind == "log1p" else 1e-8
            err = (m_an - m_fd).abs().max().item()
            assert err < tol, f"{kind} q={q}: fd err={err}"
    print("[PASS] test_mirror_metric_finite_difference")


if __name__ == "__main__":
    test_mirror_roundtrip_monotonicity_and_symmetry()
    test_mirror_metric_finite_difference()
    print("ALL test_mirror.py PASSED!")
