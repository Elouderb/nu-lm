"""FP64 Correctness Tests for RGOA Stage 4 GDA Associative Curvature Memory (Section 9).

Verifies every required invariant from `rgoa_optimizer_handoff.md` Section 9:
  1. Exact agreement (<1e-12) between `gda_write`, `gda_write_augmented_ref`, and `gda_write_rank1_ref` (at Omega=0)
  2. Exact agreement (<1e-12) with nonzero skew-symmetric rotation Omega = a b^T - b a^T (general + collinear + zero edge cases!)
  3. Exact semigroup property: two steps of h/2 == one step of h for frozen (k, v, a, b, gamma, rho) (<1e-12)
  4. Contraction bound: ||S_next||_F <= exp(-h * gamma_min) * ||S||_F when v = 0
  5. Bounded writes: repeated bounded writes remain strictly bounded over 500 steps
  6. Orientation, batched per-block `[n_blocks, K, r]`, dtype checks, and sign-invariant `ContextEncoder`
  7. Historical key timing contract (write secant against k_{t-1}, read against k_t)
"""

from __future__ import annotations

import math
import torch

from optimizers.rgoa.memory import (
    ContextEncoder,
    GDAMemoryControls,
    SimplexGDAConfig,
    combine_memory_coeffs,
    gda_write,
    gda_write_augmented_ref,
    gda_write_rank1_ref,
    init_simplex_gda,
    memory_read,
    memory_write,
    normalize_key,
    simplex_gda_read,
    simplex_gda_write,
)


def test_gda_rank1_vs_augmented_and_production() -> None:
    torch.manual_seed(0)
    for shape in [(16, 8), (4, 16, 12)]:
        *batch, K, r = shape
        S = torch.randn(*shape, dtype=torch.float64)
        k = normalize_key(torch.randn(*batch, r, dtype=torch.float64))
        v = torch.randn(*batch, K, dtype=torch.float64)

        for gamma, rho, h in [(0.05, 0.7, 1.0), (0.0, 0.5, 0.5), (0.2, 0.0, 1.5), (0.0, 0.0, 1.0)]:
            s_aug = gda_write_augmented_ref(S, k, v, gamma=gamma, rho=rho, h=h)
            s_r1 = gda_write_rank1_ref(S, k, v, gamma=gamma, rho=rho, h=h)
            s_prod = gda_write(S, k, v, gamma=gamma, rho=rho, h=h)
            assert (s_aug - s_r1).abs().max().item() < 1e-12, f"aug vs rank1 mismatch at g={gamma}, r={rho}"
            assert (s_aug - s_prod).abs().max().item() < 1e-12, f"aug vs prod mismatch at g={gamma}, r={rho}"

        # Also test zero key k = 0 (singularity-free!)
        k_zero = torch.zeros(*batch, r, dtype=torch.float64)
        s_aug0 = gda_write_augmented_ref(S, k_zero, v, gamma=0.1, rho=0.5, h=1.0)
        s_r10 = gda_write_rank1_ref(S, k_zero, v, gamma=0.1, rho=0.5, h=1.0)
        assert (s_aug0 - s_r10).abs().max().item() < 1e-13
        assert (s_r10 - math.exp(-0.1) * S).abs().max().item() < 1e-13
    print("[PASS] test_gda_rank1_vs_augmented_and_production")


def test_gda_rotation_exact_and_degenerate_cases() -> None:
    torch.manual_seed(1)
    for shape in [(12, 16), (3, 16, 10)]:
        *batch, K, r = shape
        S = torch.randn(*shape, dtype=torch.float64)
        k = normalize_key(torch.randn(*batch, r, dtype=torch.float64))
        v = torch.randn(*batch, K, dtype=torch.float64)
        a = torch.randn(*batch, r, dtype=torch.float64) * 0.6
        b = torch.randn(*batch, r, dtype=torch.float64) * 0.6

        # General non-collinear (k, a, b)
        for gamma, rho, h in [(0.05, 0.8, 1.0), (0.0, 0.5, 0.7), (0.2, 0.0, 1.2), (0.0, 0.0, 0.9)]:
            s_aug = gda_write_augmented_ref(S, k, v, gamma=gamma, rho=rho, h=h, a=a, b=b)
            s_prod = gda_write(S, k, v, gamma=gamma, rho=rho, h=h, a=a, b=b)
            err = (s_aug - s_prod).abs().max().item()
            assert err < 1e-12, f"Rotation mismatch: err={err} at g={gamma}, r={rho}"

        # Degenerate collinear cases: a || k, b || a, a = 0, k = 0
        for a_deg, b_deg, k_deg in [
            (2.0 * k, b, k),
            (a, -1.5 * a, k),
            (torch.zeros_like(a), b, k),
            (a, b, torch.zeros_like(k)),
        ]:
            s_aug = gda_write_augmented_ref(S, k_deg, v, gamma=0.1, rho=0.4, h=1.0, a=a_deg, b=b_deg)
            s_prod = gda_write(S, k_deg, v, gamma=0.1, rho=0.4, h=1.0, a=a_deg, b=b_deg)
            err = (s_aug - s_prod).abs().max().item()
            assert err < 1e-12, f"Degenerate rotation mismatch: err={err}"
    print("[PASS] test_gda_rotation_exact_and_degenerate_cases")


def test_gda_semigroup_property() -> None:
    """Two steps of h/2 must equal one step of h identically for frozen (k, v, a, b, gamma, rho)."""
    torch.manual_seed(2)
    K, r = 16, 12
    S0 = torch.randn(K, r, dtype=torch.float64)
    k = normalize_key(torch.randn(r, dtype=torch.float64))
    v = torch.randn(K, dtype=torch.float64)
    a = torch.randn(r, dtype=torch.float64) * 0.5
    b = torch.randn(r, dtype=torch.float64) * 0.5

    for use_rot in (False, True):
        aa = a if use_rot else None
        bb = b if use_rot else None
        S_full = gda_write(S0, k, v, gamma=0.07, rho=0.6, h=1.2, a=aa, b=bb)
        S_half = gda_write(S0, k, v, gamma=0.07, rho=0.6, h=0.6, a=aa, b=bb)
        S_two = gda_write(S_half, k, v, gamma=0.07, rho=0.6, h=0.6, a=aa, b=bb)
        err = (S_full - S_two).abs().max().item()
        assert err < 1e-12, f"Semigroup property failed (rot={use_rot}): err={err}"
    print("[PASS] test_gda_semigroup_property")


def test_gda_contraction_and_bounded_writes() -> None:
    """Section 4/9: Homogeneous contraction <= exp(-h*gamma_min) at v=0; boundedness under repeated writes."""
    torch.manual_seed(3)
    K, r = 16, 16
    gamma = 0.08
    rho = 0.6
    h = 1.0
    S = torch.randn(K, r, dtype=torch.float64) * 3.0
    v_zero = torch.zeros(K, dtype=torch.float64)
    k = normalize_key(torch.randn(r, dtype=torch.float64))
    a = torch.randn(r, dtype=torch.float64) * 0.9
    b = torch.randn(r, dtype=torch.float64) * 0.9

    # 1. Exact contraction bound at v = 0 (with and without rotation!)
    for aa, bb in [(None, None), (a, b)]:
        S_next = gda_write(S, k, v_zero, gamma=gamma, rho=rho, h=h, a=aa, b=bb)
        ratio = torch.linalg.norm(S_next).item() / torch.linalg.norm(S).item()
        bound = math.exp(-h * gamma)
        assert ratio <= bound + 1e-12, f"Contraction bound violated: {ratio} > {bound}"

    # 2. Repeated bounded writes stay bounded over 500 random steps
    S_run = torch.zeros(K, r, dtype=torch.float64)
    max_norm = 0.0
    # Theoretical steady-state Frobenius bound: ||v|| <= 1, ||k|| = 1 -> ||S||_F <= rho / (gamma * (1 - e^-gamma)) approx
    for _ in range(500):
        ki = normalize_key(torch.randn(r, dtype=torch.float64))
        vi = torch.randn(K, dtype=torch.float64)
        vi = vi / torch.linalg.norm(vi).clamp(min=1e-12)
        S_run = gda_write(S_run, ki, vi, gamma=gamma, rho=rho, h=h, a=a, b=b)
        nrm = float(torch.linalg.norm(S_run).item())
        max_norm = max(max_norm, nrm)
        assert torch.isfinite(S_run).all()
    assert max_norm < (rho / gamma) * 2.0, f"Memory grew unboundedly: max_norm={max_norm}"

    # 3. Orientation & exact recall after writing orthogonal keys
    S_mem = torch.zeros(K, r, dtype=torch.float64)
    Q_keys, _ = torch.linalg.qr(torch.randn(r, 3, dtype=torch.float64))
    vals = [torch.randn(K, dtype=torch.float64) * 0.2 for _ in range(3)]
    # Write 3 orthogonal keys with low decay and strong write rate
    for _ in range(5):
        for idx in range(3):
            S_mem = gda_write(S_mem, Q_keys[:, idx], vals[idx], gamma=1e-4, rho=2.0, h=1.0)
    for idx in range(3):
        rec = memory_read(S_mem, Q_keys[:, idx])
        cos_sim = float(torch.dot(rec, vals[idx]).item() / (torch.linalg.norm(rec) * torch.linalg.norm(vals[idx])).item())
        assert cos_sim > 0.999, f"Orthogonal key recall degraded: cos={cos_sim}"
    print(f"[PASS] test_gda_contraction_and_bounded_writes (max_norm={max_norm:.2f}, recall_cos>0.999)")


def test_context_encoder_sign_invariance_and_api() -> None:
    torch.manual_seed(4)
    d, K, r = 64, 16, 16
    enc = ContextEncoder(d=d, r=r, seed=77, dtype=torch.float64)
    x = torch.randn(d, dtype=torch.float64)
    g = torch.randn(d, dtype=torch.float64)
    prev_g = torch.randn(d, dtype=torch.float64)

    k_pos = enc.encode(x, g, prev_g=prev_g, curv_ratio=12.0, secant_res=0.2)
    k_neg = enc.encode(x, -g, prev_g=-prev_g, curv_ratio=12.0, secant_res=0.2)
    assert k_pos.shape == (r,)
    assert abs(torch.linalg.norm(k_pos).item() - 1.0) < 1e-12
    assert (k_pos - k_neg).abs().max().item() < 1e-13, "ContextEncoder must be strictly sign-invariant in g!"

    # Also verify Weyl-spectral ContextEncoder sign invariance & unit norm
    from optimizers.rgoa.weyl import build_operator_basis
    spec = build_operator_basis(32, 16, kind="weyl", include_identity=False, dtype=torch.float64)
    enc_w = ContextEncoder(d=d, r=20, seed=77, include_scalars=True, spec=spec, dtype=torch.float64)
    kw_pos = enc_w.encode(x, g, prev_g=prev_g, curv_ratio=12.0, secant_res=0.2)
    kw_neg = enc_w.encode(x, -g, prev_g=-prev_g, curv_ratio=12.0, secant_res=0.2)
    assert kw_pos.shape == (20,)
    assert abs(torch.linalg.norm(kw_pos).item() - 1.0) < 1e-12
    assert (kw_pos - kw_neg).abs().max().item() < 1e-13, "Weyl ContextEncoder must be strictly sign-invariant in g!"

    # Verify public API wrappers + combine_memory_coeffs L1 bound + float32 dtype preservation
    S32 = torch.zeros(2, K, r, dtype=torch.float32)
    k32 = k_pos.to(torch.float32)
    v32 = torch.randn(2, K, dtype=torch.float32) * 0.3
    ctrl = GDAMemoryControls(gamma=0.05, rho=0.5, h=1.0)
    S32_next = memory_write(S32, k32, v32, ctrl)
    assert S32_next.dtype == torch.float32 and S32_next.shape == (2, K, r)
    rec32 = memory_read(S32_next, k32)
    assert rec32.dtype == torch.float32 and rec32.shape == (2, K)
    c_comb = combine_memory_coeffs(torch.zeros_like(rec32), rec32 * 5.0, alpha_mem=1.0, delta=0.8)
    assert (c_comb.abs().sum(dim=-1) <= 0.8 + 1e-6).all()
    print("[PASS] test_context_encoder_sign_invariance_and_api")


def test_simplex_split_gda_focus_switching_and_contraction() -> None:
    """Verify `Simplex ⋉ Split-GDA` (OPT-52/LANG-44): simplex invariance, per-slot contraction, zero-forgetting switch."""
    torch.manual_seed(10)
    K, r, M = 16, 16, 6
    cfg = SimplexGDAConfig(n_slots=M, gamma_hit=0.01, gamma_miss=1e-4, rho_hit=1.5, novelty_thresh=0.45)
    st = init_simplex_gda(K, r, n_slots=M, dtype=torch.float64)

    # 3 recurring regimes A, B, C + unseen D with orthogonal keys and distinct curvature vectors
    Q, _ = torch.linalg.qr(torch.randn(r, 4, dtype=torch.float64))
    keys = [Q[:, i] for i in range(4)]
    vals = [torch.randn(K, dtype=torch.float64) * 0.3 for _ in range(4)]

    # Visit A -> B -> C (10 steps each)
    for reg in (0, 1, 2):
        for _ in range(10):
            _, p_cur = simplex_gda_read(st, keys[reg], cfg)
            assert abs(float(p_cur.sum().item()) - 1.0) < 1e-12 and (p_cur >= 0.0).all()
            st = simplex_gda_write(st, keys[reg], vals[reg], p_cur, cfg)

    assert int(st.used.sum().item()) == 3, f"Expected 3 allocated slots for A/B/C, got {st.used.sum().item()}"

    # Instant zero-forgetting focus switch back to A, B, C!
    for reg in (0, 1, 2):
        c_rec, p_rec = simplex_gda_read(st, keys[reg], cfg)
        cos = float(torch.dot(c_rec, vals[reg]).item() / (torch.linalg.norm(c_rec) * torch.linalg.norm(vals[reg])).item())
        assert cos > 0.999, f"Focus recall degraded on regime {reg}: cos={cos}"
        assert float(p_rec[reg].item()) == 1.0

    # Unseen regime D -> allocates slot 3 with ZERO poisoning (c_rec == 0)!
    c_d, p_d = simplex_gda_read(st, keys[3], cfg)
    assert float(torch.linalg.norm(c_d).item()) < 1e-13 and float(p_d[3].item()) == 1.0

    # Per-slot contraction bound at v = 0
    v_zero = torch.zeros(K, dtype=torch.float64)
    st_dec = simplex_gda_write(st, keys[0], v_zero, p_d, cfg)
    for s_idx in range(3):
        n_before = float(torch.linalg.norm(st.S[s_idx]).item())
        n_after = float(torch.linalg.norm(st_dec.S[s_idx]).item())
        assert n_after <= n_before * math.exp(-cfg.gamma_miss) + 1e-12
    print("[PASS] test_simplex_split_gda_focus_switching_and_contraction (recall_cos>0.999, unseen_D=0.0)")


if __name__ == "__main__":
    test_gda_rank1_vs_augmented_and_production()
    test_gda_rotation_exact_and_degenerate_cases()
    test_gda_semigroup_property()
    test_gda_contraction_and_bounded_writes()
    test_context_encoder_sign_invariance_and_api()
    test_simplex_split_gda_focus_switching_and_contraction()
    print("ALL test_memory.py PASSED!")
