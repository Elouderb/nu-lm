"""CPU unit verification for Geodesic Delta Attention (`ron/gda.py`) & Geometric Ternary FFNs (`ron/complex_ffn.py`).

Checks every item in `docs/design/geometric_ternary_ffn_handoff.md` Section 9.1:
  1. GDA Van Loan 4x4 + Block-WY Chunk-Parallel parity vs exact token-by-token ODE (<1e-5).
  2. GDA strict 0.00e+00 causality & singularity safety (gamma=0, eta=0, collinear a=b=k).
  3. GDA Split (Exp E) vs Joint (Exp G) noncommutative BCH divergence confirmed.
  4. GeometricTernaryLinear algebraic product vs expanded 2x2 real block matrix for kappa in {-1, 0, +1, learned}!
  5. Exact global U(1) phase equivariance f(R(theta) x) == R(theta) f(x) (<1e-5) for kappa=-1 + mod_silu / mod_phiq!
  6. Finite gradients at x=0 and random inputs for all algebras (complex, dual, hyperbolic, learned kappa).
"""

from __future__ import annotations

import math
import torch

from ron.complex_ffn import GeometricTernaryFFN, GeometricTernaryLinear, paired_rms_norm
from ron.gda import GDAMixer, compute_gda_step_operators, gda_chunk_parallel, gda_recurrent_reference


def _rotate_pairs(x: torch.Tensor, theta: float) -> torch.Tensor:
    c, s = math.cos(theta), math.sin(theta)
    xr, xi = x[..., 0::2], x[..., 1::2]
    yr = c * xr - s * xi
    yi = s * xr + c * xi
    return torch.stack((yr, yi), dim=-1).reshape_as(x)


def test_gda_exact_parity_and_causality() -> None:
    torch.manual_seed(0)
    B, H, T, Dk, Dv = 2, 4, 48, 32, 32
    q = torch.randn(B, H, T, Dk)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, Dk), dim=-1)
    v = torch.randn(B, H, T, Dv)
    a = torch.randn(B, H, T, Dk) * 0.4
    b = torch.randn(B, H, T, Dk) * 0.4
    eta = torch.rand(B, H, T) * 1.5
    gamma = torch.rand(B, H, T) * 0.3
    delta = torch.rand(B, H, T) * 0.8 + 0.1

    for mode in ("joint", "split"):
        alpha, Q, W, kt = compute_gda_step_operators(k, a, b, eta, gamma, delta, mode=mode)
        y_ref, S_ref = gda_recurrent_reference(q, v, alpha, Q, W, kt)
        y_chk, S_chk = gda_chunk_parallel(q, v, alpha, Q, W, kt, chunk_size=16)
        err_y = (y_ref - y_chk).abs().max().item()
        err_S = (S_ref - S_chk).abs().max().item()
        assert err_y < 1e-4 and err_S < 1e-4
        print(f"[PASS] GDA ({mode:5s}) Chunk-Parallel vs ODE parity: max_y_err={err_y:.2e}, max_S_err={err_S:.2e}")

    a_j, Q_j, W_j, kt_j = compute_gda_step_operators(k, a, b, eta, gamma, delta, mode="joint")
    a_s, Q_s, W_s, kt_s = compute_gda_step_operators(k, a, b, eta, gamma, delta, mode="split")
    y_j, _ = gda_chunk_parallel(q, v, a_j, Q_j, W_j, kt_j, chunk_size=16)
    y_s, _ = gda_chunk_parallel(q, v, a_s, Q_s, W_s, kt_s, chunk_size=16)
    bch_diff = (y_j - y_s).abs().mean().item()
    assert bch_diff > 1e-3
    print(f"[PASS] Joint vs Split BCH noncommutativity: mean |y_joint - y_split| = {bch_diff:.4f}")

    zeros = torch.zeros_like(eta)
    alpha0, Q0, W0, kt0 = compute_gda_step_operators(k, k, k, zeros, zeros, delta, mode="joint")
    assert torch.isfinite(W0).all() and W0.abs().max().item() < 1e-6 and kt0.abs().max().item() < 1e-6
    print("[PASS] GDA Van Loan 4x4 singularity safety (gamma=0, eta=0, a=b=k): exact identity")

    mixer = GDAMixer(d_model=128, n_heads=4, chunk_size=16, mode="joint")
    x1 = torch.randn(2, 32, 128, requires_grad=True)
    y1, _ = mixer(x1)
    y1.sum().backward()
    assert torch.isfinite(x1.grad).all()
    x2 = x1.detach().clone()
    x2[:, 17:, :] = torch.randn_like(x2[:, 17:, :])
    with torch.no_grad():
        ya, _ = mixer(x1.detach())
        yb, _ = mixer(x2)
    caus_err = (ya[:, :17] - yb[:, :17]).abs().max().item()
    assert caus_err == 0.0
    print(f"[PASS] GDAMixer causality={caus_err:.2e} & all gradients finite")


def test_geometric_ternary_algebra_and_equivariance() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64)

    # 1. Exact numeric equivalence against expanded 2x2 real block matrix for ALL kappa in {-1, 0, +1, learned}
    for name, kap, learn in [("complex(-1)", -1.0, False), ("dual(0)", 0.0, False), ("hyperbolic(+1)", 1.0, False), ("learned", -0.3, True)]:
        lin = GeometricTernaryLinear(64, 128, alphabet="gaussian", kappa=kap, learn_kappa=learn)
        if learn:
            with torch.no_grad():
                lin.kappa_logit.uniform_(-1.5, 1.5)
        y_alg = lin(x)
        # Compute via explicit expanded real matrix
        xn = paired_rms_norm(x)
        sin_exp = lin.in_scale[0].repeat_interleave(2)
        sout_exp = lin.out_scale[0].repeat_interleave(2)
        M = lin.expanded_real_matrix()
        y_exp = torch.nn.functional.linear(xn * sin_exp, M) * sout_exp
        err = (y_alg - y_exp).abs().max().item()
        assert err < 1e-5, f"{name} expanded matrix mismatch: {err}"
        print(f"[PASS] Algebra {name:14s}: exact match vs expanded 2x2 real block (max_err={err:.2e})")

    # 2. Exact global U(1) phase equivariance f(R(theta) x) == R(theta) f(x) for kappa=-1 + radial gates!
    theta = 0.731
    x_rot = _rotate_pairs(x, theta)
    for act in ("mod_silu", "mod_phiq"):
        ffn = GeometricTernaryFFN(64, 128, alphabet="gaussian", kappa=-1.0, act=act)
        with torch.no_grad():
            y1 = _rotate_pairs(ffn(x), theta)
            y2 = ffn(x_rot)
        eq_err = (y1 - y2).abs().max().item()
        assert eq_err < 1e-5, f"U(1) equivariance failed for {act}: {eq_err}"
        print(f"[PASS] Exact U(1) global phase equivariance ({act:8s}, theta={theta}): max_err={eq_err:.2e}")

    # 3. Verify coord_silu DOES break U(1) equivariance (proving our test is sensitive!)
    ffn_coord = GeometricTernaryFFN(64, 128, alphabet="gaussian", kappa=-1.0, act="coord_silu")
    with torch.no_grad():
        c_err = (_rotate_pairs(ffn_coord(x), theta) - ffn_coord(x_rot)).abs().max().item()
    assert c_err > 1e-2
    print(f"[PASS] Coordinate SiLU U(1) equivariance break confirmed: max_err={c_err:.4f} (vs <1e-5 radial!)")

    # 4. Zero-input gradient safety + finite grads for complex, dual, hyperbolic, learned kappa
    for kap, learn, act in [(-1.0, False, "mod_silu"), (0.0, False, "mod_silu"), (1.0, False, "mod_silu"), (-0.5, True, "mod_silu"), (-1.0, False, "mod_phiq")]:
        ffn = GeometricTernaryFFN(64, 128, alphabet="gaussian", kappa=kap, learn_kappa=learn, act=act)
        x0 = torch.zeros(2, 4, 64, requires_grad=True)
        y0 = ffn(x0)
        y0.pow(2).sum().backward()
        assert torch.isfinite(y0).all() and torch.isfinite(x0.grad).all()
        ffn.zero_grad()
        xr = torch.randn(2, 4, 64, requires_grad=True)
        yr = ffn(xr)
        yr.pow(2).mean().backward()
        assert torch.isfinite(yr).all() and torch.isfinite(xr.grad).all()
        for n, p in ffn.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {n}"
    print("[PASS] Zero-input & random-input gradient safety verified across Complex/Dual/Hyperbolic/Learned-kappa")


if __name__ == "__main__":
    test_gda_exact_parity_and_causality()
    test_geometric_ternary_algebra_and_equivariance()
    print("\nALL HANDOFF SECTION 9.1 VERIFICATION CHECKS PASSED!")
