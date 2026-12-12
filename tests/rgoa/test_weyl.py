"""FP64 Correctness Tests for RGOA Weyl & Control Operator Dictionaries (Section 9)."""

from __future__ import annotations

import math
import torch

from optimizers.rgoa.weyl import (
    apply_A,
    apply_B,
    apply_basis_single,
    apply_weyl,
    build_operator_basis,
    dense_A_matrix,
    dense_B_matrix,
    project_l1_ball,
    spectral_bounds,
)
from ron.heisenberg import weyl_complex_matrix, weyl_real_matrix


def test_weyl_phase_and_realification_parity() -> None:
    for N in (2, 4, 8):
        omega = complex(math.cos(2.0 * math.pi / N), math.sin(2.0 * math.pi / N))
        # Check algebraic phase law W_{a,b} W_{c,d} = omega^{b*c} W_{a+c, b+d}
        for a, b, c, d in [(1, 0, 0, 1), (1, 1, 1, 1), (1, 2 % N, 2 % N, 1)]:
            lhs = weyl_complex_matrix(N, a, b) @ weyl_complex_matrix(N, c, d)
            rhs = (omega ** (b * c)) * weyl_complex_matrix(N, (a + c) % N, (b + d) % N)
            assert (lhs - rhs).abs().max().item() < 1e-13

        # Check implicit apply_basis_single matches dense weyl_real_matrix from ron/heisenberg.py!
        pairs = [(0, 0), (1, 0), (0, 1), (1, 1)]
        spec = build_operator_basis(2 * N, len(pairs), kind="weyl", pairs=pairs, dtype=torch.float64)
        x = torch.randn(5, 2 * N, dtype=torch.float64)
        for j, (a, b) in enumerate(pairs):
            W_ref = weyl_real_matrix(N, a, b, dtype=torch.float64)
            # Orthogonality
            assert (W_ref.T @ W_ref - torch.eye(2 * N, dtype=torch.float64)).abs().max().item() < 1e-13
            # Implicit forward & adjoint parity
            y_imp = apply_basis_single(x, j, spec, adjoint=False)
            y_ref = x @ W_ref.T
            assert (y_imp - y_ref).abs().max().item() < 1e-13
            yt_imp = apply_basis_single(x, j, spec, adjoint=True)
            yt_ref = x @ W_ref
            assert (yt_imp - yt_ref).abs().max().item() < 1e-13
    print("[PASS] test_weyl_phase_and_realification_parity")


def test_implicit_vs_dense_adjoint_and_tail_padding() -> None:
    torch.manual_seed(0)
    for kind in ("weyl", "diagonal", "rand_perm"):
        for blk, d in [(8, 32), (16, 37), (32, 64), (64, 130)]:
            spec = build_operator_basis(blk, 8, kind=kind, include_identity=True, seed=7, dtype=torch.float64)
            c = torch.randn(spec.K, dtype=torch.float64)
            c_proj = project_l1_ball(c, delta=0.6)
            assert c_proj.abs().sum().item() <= 0.6 + 1e-12

            x = torch.randn(4, d, dtype=torch.float64)
            y = torch.randn(4, d, dtype=torch.float64)

            # Adjoint inner-product test: <A x, y> == <x, A^T y>
            ax = apply_A(x, c_proj, spec, adjoint=False)
            aty = apply_A(y, c_proj, spec, adjoint=True)
            assert abs((ax * y).sum().item() - (x * aty).sum().item()) < 1e-11

            # Implicit vs dense A & B parity
            A_d = dense_A_matrix(c_proj, spec, d)
            B_d = dense_B_matrix(c_proj, spec, d, eps=1e-4)
            assert (ax - (x @ A_d.T)).abs().max().item() < 1e-12
            bx = apply_B(x, c_proj, spec, eps=1e-4)
            assert (bx - (x @ B_d.T)).abs().max().item() < 1e-12

            # Symmetry & exact spectral bounds [b_min, b_max] (including padded tails!)
            assert (B_d - B_d.T).abs().max().item() < 1e-13
            eigs = torch.linalg.eigvalsh(B_d)
            b_min, b_max = spectral_bounds(0.6, eps=1e-4)
            assert eigs.min().item() >= b_min - 1e-11, f"{kind} d={d}: {eigs.min().item()} < {b_min}"
            assert eigs.max().item() <= b_max + 1e-11, f"{kind} d={d}: {eigs.max().item()} > {b_max}"

            # Zero coefficients -> exact identity B(0) == I
            B_zero = dense_B_matrix(torch.zeros(spec.K, dtype=torch.float64), spec, d, eps=1e-4)
            assert (B_zero - torch.eye(d, dtype=torch.float64)).abs().max().item() < 1e-14
    print("[PASS] test_implicit_vs_dense_adjoint_and_tail_padding")


def test_l1_projection_kkt() -> None:
    torch.manual_seed(1)
    for delta in (0.25, 0.5, 0.8):
        v = torch.randn(16, dtype=torch.float64) * 2.0
        p = project_l1_ball(v, delta)
        assert p.abs().sum().item() <= delta + 1e-12
        # Verify projection is closer to v than any random feasible perturbation
        for _ in range(20):
            u = torch.randn(16, dtype=torch.float64)
            u = u * (delta / max(u.abs().sum().item(), delta))
            assert torch.linalg.norm(v - p).item() <= torch.linalg.norm(v - u).item() + 1e-12
    print("[PASS] test_l1_projection_kkt")


def test_per_block_coefficients_and_bounds() -> None:
    torch.manual_seed(2)
    for kind in ("weyl", "diagonal", "rand_perm"):
        for blk, d in [(16, 48), (16, 53), (32, 64)]:
            spec = build_operator_basis(blk, 8, kind=kind, include_identity=True, seed=11, dtype=torch.float64)
            n_full = d // blk
            c_blk = project_l1_ball(torch.randn(n_full, spec.K, dtype=torch.float64) * 2.0, delta=0.7)
            assert (c_blk.abs().sum(dim=-1) <= 0.7 + 1e-12).all()

            x = torch.randn(3, d, dtype=torch.float64)
            y = torch.randn(3, d, dtype=torch.float64)
            ax = apply_A(x, c_blk, spec, adjoint=False)
            aty = apply_A(y, c_blk, spec, adjoint=True)
            assert abs((ax * y).sum().item() - (x * aty).sum().item()) < 1e-11

            # Compare fast dense_W path vs implicit fallback (dense_W=None)
            spec_imp = build_operator_basis(blk, 8, kind=kind, include_identity=True, seed=11, dtype=torch.float64)
            spec_imp.dense_W = None
            ax_imp = apply_A(x, c_blk, spec_imp, adjoint=False)
            aty_imp = apply_A(y, c_blk, spec_imp, adjoint=True)
            assert (ax - ax_imp).abs().max().item() < 1e-12
            assert (aty - aty_imp).abs().max().item() < 1e-12

            # Spectral bounds & symmetry for dense B_d with per-block c
            B_d = dense_B_matrix(c_blk, spec, d, eps=1e-4)
            assert (B_d - B_d.T).abs().max().item() < 1e-13
            eigs = torch.linalg.eigvalsh(B_d)
            b_min, b_max = spectral_bounds(0.7, eps=1e-4)
            assert eigs.min().item() >= b_min - 1e-11
            assert eigs.max().item() <= b_max + 1e-11
    print("[PASS] test_per_block_coefficients_and_bounds")


if __name__ == "__main__":
    test_weyl_phase_and_realification_parity()
    test_implicit_vs_dense_adjoint_and_tail_padding()
    test_l1_projection_kkt()
    test_per_block_coefficients_and_bounds()
    print("ALL test_weyl.py PASSED!")
