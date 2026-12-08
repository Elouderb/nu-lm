"""Strict FP64 Oracle & Section 6 Verification Suite for FC-GDA, SJ-GDA, and HDA (HDA-A / HDA-B)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ron.fc_gda import (
    HyperGDAMixer,
    compute_fc_sj_gda_step_operators,
    compute_hda_b_step_operators,
    fc_gda_chunk_parallel,
    fc_gda_recurrent_reference,
    psi_kappa_retention,
)


def _dense_augmented_step(
    S: torch.Tensor,
    X: torch.Tensor,
    J: torch.Tensor,
) -> torch.Tensor:
    """Exact dense FP64 oracle for S^+ = S exp(X) + J phi_1(X) via 2D x 2D augmented exponential."""
    # Row-oriented: [S, I] -> use block matrix [[X, 0], [I, 0]] of size 2Dk x 2Dk -> bot-left = phi_1(X)
    Dk = X.shape[-1]
    aug = torch.zeros(2 * Dk, 2 * Dk, dtype=torch.float64)
    aug[:Dk, :Dk] = X
    aug[Dk:, :Dk] = torch.eye(Dk, dtype=torch.float64)
    E = torch.linalg.matrix_exp(aug)
    exp_X = E[:Dk, :Dk]
    phi1_X = E[Dk:, :Dk]
    return S @ exp_X + J @ phi1_X


def test_fc_gda_exact_kda_endpoint_and_grads() -> None:
    """Section 6.1: Full FC-GDA KDA endpoint (rho=0, lam=1, gamma=0) — output AND gradients in FP64."""
    torch.manual_seed(0)
    B, H, T, Dk, Dv = 2, 2, 12, 8, 8
    q = F.normalize(torch.randn(B, H, T, Dk, dtype=torch.float64), dim=-1)
    k = F.normalize(torch.randn(B, H, T, Dk, dtype=torch.float64), dim=-1)
    v = torch.randn(B, H, T, Dv, dtype=torch.float64)
    a = torch.randn(B, H, T, Dk, dtype=torch.float64)
    b = torch.randn(B, H, T, Dk, dtype=torch.float64)
    beta = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64)).clamp(0.05, 0.95)
    log_d = F.logsigmoid(torch.randn(B, H, T, Dk, dtype=torch.float64))

    # Enable grads on k, v, beta, log_d
    k1, v1, b1, ld1 = [t.clone().requires_grad_(True) for t in (k, v, beta, log_d)]
    k2, v2, b2, ld2 = [t.clone().requires_grad_(True) for t in (k, v, beta, log_d)]

    # Dense exact KDA reference: S_t = S_{t-1} D_t (I - beta k k^T) + beta v k^T
    S = torch.zeros(B, H, Dv, Dk, dtype=torch.float64)
    ys_ref = []
    for t in range(T):
        dt = torch.exp(ld1[:, :, t])
        SD = S * dt.unsqueeze(-2)
        kt = k1[:, :, t]
        vt = v1[:, :, t]
        bt = b1[:, :, t].unsqueeze(-1)
        proj = torch.matmul(SD, kt.unsqueeze(-1))  # [B, H, Dv, 1]
        S = SD - bt.unsqueeze(-1) * proj * kt.unsqueeze(-2) + bt.unsqueeze(-1) * vt.unsqueeze(-1) * kt.unsqueeze(-2)
        ys_ref.append(torch.matmul(S, q[:, :, t].unsqueeze(-1)).squeeze(-1))
    y_ref = torch.stack(ys_ref, dim=2)
    y_ref.sum().backward()

    # FC-GDA at exact KDA endpoint (rho=0, lam=1, q=1, gamma=0, m=-log(1-beta))
    m2 = -torch.log1p(-b2)
    rho = torch.zeros_like(m2)
    lam = torch.ones_like(m2)
    q_int = torch.ones_like(m2)
    log_a, Q, W, k_tilde, _ = compute_fc_sj_gda_step_operators(k2, a, b, m2, rho, q_int, ld2, lam)
    y_fc, S_fc = fc_gda_chunk_parallel(q, v2, log_a, ld2, lam, Q, W, k_tilde, chunk_size=4)
    y_fc.sum().backward()

    err_y = (y_ref - y_fc).abs().max().item()
    err_S = (S - S_fc).abs().max().item()
    err_gk = (k1.grad - k2.grad).abs().max().item()
    err_gv = (v1.grad - v2.grad).abs().max().item()
    err_gb = (b1.grad - b2.grad).abs().max().item()
    err_gd = (ld1.grad - ld2.grad).abs().max().item()
    assert max(err_y, err_S, err_gk, err_gv, err_gb, err_gd) < 1e-10, (
        f"KDA endpoint mismatch: y={err_y}, S={err_S}, gk={err_gk}, gv={err_gv}, gb={err_gb}, gd={err_gd}"
    )
    print(f"[PASS] FC-GDA exact KDA endpoint (FP64): y={err_y:.2e}, S={err_S:.2e}, max_grad_err={max(err_gk,err_gv,err_gb,err_gd):.2e}")


def test_sj_gda_endpoints_and_dense_oracle() -> None:
    """Section 6.2 & 6.3: Dense FP64 oracle for FC-GDA, SJ-GDA (q=0, 0.5, 1), original damped GDA, and degenerate spans."""
    torch.manual_seed(1)
    Dk, Dv = 10, 10
    S0 = torch.randn(Dv, Dk, dtype=torch.float64)
    v = torch.randn(Dv, dtype=torch.float64)
    log_d = F.logsigmoid(torch.randn(Dk, dtype=torch.float64))
    D_mat = torch.diag(torch.exp(log_d))

    cases = [
        ("general q=1 (joint+damped)", 1.0, 0.7, 0.5, 0.8, 0.25, "general"),
        ("general q=0 (split rot)", 0.0, 0.7, 1.0, 0.8, 0.0, "general"),
        ("general q=0.5 (mid SJ-GDA)", 0.5, 0.85, 0.35, 0.9, 0.15, "general"),
        ("degenerate a||k", 1.0, 0.9, 0.5, 0.6, 0.1, "a_collinear"),
        ("degenerate a=b=0", 0.5, 0.9, 0.5, 0.6, 0.1, "zero_ab"),
        ("zero rotation rho=0", 0.5, 0.0, 1.0, 0.6, 0.0, "general"),
        ("zero forcing m=0", 0.5, 0.8, 0.5, 0.0, 0.1, "general"),
    ]

    for label, q_val, rho_val, lam_val, m_val, g_val, span_kind in cases:
        k = F.normalize(torch.randn(Dk, dtype=torch.float64), dim=-1)
        if span_kind == "general":
            a = torch.randn(Dk, dtype=torch.float64) * 0.4
            b = torch.randn(Dk, dtype=torch.float64) * 0.4
        elif span_kind == "a_collinear":
            a = k * 0.7
            b = torch.randn(Dk, dtype=torch.float64) * 0.4
        else:
            a = torch.zeros(Dk, dtype=torch.float64)
            b = torch.zeros(Dk, dtype=torch.float64)

        # Dense 3-stage oracle inside D^lam ... D^{1-lam}:
        R = rho_val * (torch.outer(a, b) - torch.outer(b, a))
        C = -m_val * torch.outer(k, k)
        J = m_val * torch.outer(v, k)
        I = torch.eye(Dk, dtype=torch.float64)
        D_pre = torch.diag(torch.exp(lam_val * log_d))
        D_post = torch.diag(torch.exp((1.0 - lam_val) * log_d))

        S_ora = S0 @ D_pre
        S_ora = _dense_augmented_step(S_ora, (1.0 - q_val) * R, torch.zeros_like(J))
        S_ora = _dense_augmented_step(S_ora, q_val * (R + C - g_val * I), q_val * J)
        S_ora = _dense_augmented_step(S_ora, (1.0 - q_val) * (C - g_val * I), (1.0 - q_val) * J)
        S_ora = S_ora @ D_post

        # Reduced rank-3 operator
        m_t = torch.tensor([[[m_val]]], dtype=torch.float64)
        rho_t = torch.tensor([[[rho_val]]], dtype=torch.float64)
        q_t = torch.tensor([[[q_val]]], dtype=torch.float64)
        lam_t = torch.tensor([[[lam_val]]], dtype=torch.float64)
        g_t = torch.tensor([[[g_val]]], dtype=torch.float64)
        log_a, Q, W, kt, _ = compute_fc_sj_gda_step_operators(
            k.view(1, 1, 1, Dk), a.view(1, 1, 1, Dk), b.view(1, 1, 1, Dk),
            m_t, rho_t, q_t, log_d.view(1, 1, 1, Dk), lam_t, gamma_dt=g_t,
        )
        _, S_red = fc_gda_recurrent_reference(
            k.view(1, 1, 1, Dk), v.view(1, 1, 1, Dv), log_a, log_d.view(1, 1, 1, Dk),
            lam_t, Q, W, kt, S0=S0.view(1, 1, Dv, Dk),
        )
        err = (S_ora - S_red[0, 0]).abs().max().item()
        assert err < 1e-11, f"Dense oracle mismatch on {label}: err={err}"

        # Contractivity of homogeneous transition T: largest singular value <= 1 + 1e-12
        T_hom = D_pre @ (torch.exp(log_a[0, 0, 0]) * (I + Q[0, 0, 0] @ W[0, 0, 0] @ Q[0, 0, 0].T)) @ D_post
        smax = torch.linalg.svdvals(T_hom).max().item()
        assert smax <= 1.0 + 1e-11, f"Non-contractive transition on {label}: sigma_max={smax}"
        print(f"[PASS] Dense FP64 oracle [{label:26s}]: err={err:.2e} | sigma_max(T)={smax:.6f}")


def test_hda_solver_derivatives_and_spectral() -> None:
    """Section 6.4: HDA solver residual, endpoints, monotonicity, implicit backward vs FD, and HDA-B spectral oracle."""
    torch.manual_seed(2)
    s_grid = torch.linspace(0.0, 8.0, 25, dtype=torch.float64)
    for kap in (0.01, 0.25, 0.5, 0.75, 1.0):
        k_t = torch.full_like(s_grid, kap)
        r = psi_kappa_retention(s_grid, k_t)
        # Residual check: (1-k)*(r - 1) + k*log(r) + s == 0
        res = ((1.0 - kap) * (r - 1.0) + kap * torch.log(r) + s_grid).abs().max().item()
        assert res < 1e-12, f"HDA residual too large at kappa={kap}: {res}"
        # Strict monotonicity
        assert (r[:-1] > r[1:]).all(), f"HDA not strictly decreasing at kappa={kap}"
        if kap == 1.0:
            err_exp = (r - torch.exp(-s_grid)).abs().max().item()
            assert err_exp < 1e-14, f"HDA kappa=1 != exp(-s): {err_exp}"

    # Finite-difference check on dr/ds and dr/dkappa
    s_fd = torch.tensor([0.1, 0.5, 1.5, 4.0], dtype=torch.float64, requires_grad=True)
    k_fd = torch.tensor([0.15, 0.4, 0.7, 0.95], dtype=torch.float64, requires_grad=True)
    r_fd = psi_kappa_retention(s_fd, k_fd)
    r_fd.sum().backward()
    eps = 1e-6
    with torch.no_grad():
        fd_s = (psi_kappa_retention(s_fd + eps, k_fd) - psi_kappa_retention(s_fd - eps, k_fd)) / (2 * eps)
        fd_k = (psi_kappa_retention(s_fd, k_fd + eps) - psi_kappa_retention(s_fd, k_fd - eps)) / (2 * eps)
    err_ds = (s_fd.grad - fd_s).abs().max().item()
    err_dk = (k_fd.grad - fd_k).abs().max().item()
    assert max(err_ds, err_dk) < 1e-8, f"Implicit backward FD mismatch: ds={err_ds}, dk={err_dk}"
    print(f"[PASS] HDA-A solver (FP64): residual<1e-12, exact exp(-s) at k=1, FD grad err ds={err_ds:.2e}, dk={err_dk:.2e}")

    # HDA-B spectral kappa=1 vs exact dense dissipative exponential S exp(-L) + m v k^T phi_1(-L)
    Dk, Dv = 8, 8
    S0 = torch.randn(Dv, Dk, dtype=torch.float64)
    k = F.normalize(torch.randn(Dk, dtype=torch.float64), dim=-1)
    a = torch.randn(Dk, dtype=torch.float64) * 0.5
    b = torch.randn(Dk, dtype=torch.float64) * 0.5
    v = torch.randn(Dv, dtype=torch.float64)
    m_v, sa_v, sb_v, g_v = 0.7, 0.4, 0.3, 0.2
    L = g_v * torch.eye(Dk, dtype=torch.float64) + m_v * torch.outer(k, k) + sa_v * torch.outer(a, a) + sb_v * torch.outer(b, b)
    S_ora = _dense_augmented_step(S0, -L, m_v * torch.outer(v, k))

    log_a, Q, W, kt = compute_hda_b_step_operators(
        k.view(1, 1, 1, Dk), a.view(1, 1, 1, Dk), b.view(1, 1, 1, Dk),
        torch.tensor([[[m_v]]], dtype=torch.float64),
        torch.tensor([[[sa_v]]], dtype=torch.float64),
        torch.tensor([[[sb_v]]], dtype=torch.float64),
        torch.tensor([[[0.0]]], dtype=torch.float64),
        torch.tensor([[[1.0]]], dtype=torch.float64),
        torch.tensor([[[g_v]]], dtype=torch.float64),
        torch.zeros(1, 1, 1, Dk, dtype=torch.float64),
        torch.ones(1, 1, 1, dtype=torch.float64),
    )
    _, S_hb = fc_gda_recurrent_reference(
        k.view(1, 1, 1, Dk), v.view(1, 1, 1, Dv), log_a, torch.zeros(1, 1, 1, Dk, dtype=torch.float64),
        torch.ones(1, 1, 1, dtype=torch.float64), Q, W, kt, S0=S0.view(1, 1, Dv, Dk),
    )
    err_hb = (S_ora - S_hb[0, 0]).abs().max().item()
    assert err_hb < 1e-5, f"HDA-B kappa=1 spectral mismatch: {err_hb}"
    print(f"[PASS] HDA-B coupled rank-3 spectral kappa=1 vs dense oracle: err={err_hb:.2e}")


def test_chunk_parallel_equivalence_causality_and_cudagraph() -> None:
    """Section 6.6: Sequential vs Chunk-Parallel Block-WY (FP64 & FP32), causality=0.0, and CUDA Graph capture!"""
    torch.manual_seed(3)
    B, H, T, Dk, Dv = 2, 3, 40, 16, 16
    for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 2e-5)):
        q = F.normalize(torch.randn(B, H, T, Dk, dtype=dtype), dim=-1)
        k = F.normalize(torch.randn(B, H, T, Dk, dtype=dtype), dim=-1)
        v = torch.randn(B, H, T, Dv, dtype=dtype)
        a = torch.randn(B, H, T, Dk, dtype=dtype) * 0.35
        b = torch.randn(B, H, T, Dk, dtype=dtype) * 0.35
        m = F.softplus(torch.randn(B, H, T, dtype=dtype))
        rho = torch.sigmoid(torch.randn(B, H, T, dtype=dtype))
        q_int = torch.sigmoid(torch.randn(B, H, T, dtype=dtype))
        log_d = F.logsigmoid(torch.randn(B, H, T, Dk, dtype=dtype) + 1.0)
        lam = torch.sigmoid(torch.randn(B, H, T, dtype=dtype))
        gdt = F.softplus(torch.randn(B, H, T, dtype=dtype) - 2.0)

        log_a, Q, W, kt, _ = compute_fc_sj_gda_step_operators(k, a, b, m, rho, q_int, log_d, lam, gamma_dt=gdt)
        y_seq, S_seq = fc_gda_recurrent_reference(q, v, log_a, log_d, lam, Q, W, kt)
        y_chk, S_chk = fc_gda_chunk_parallel(q, v, log_a, log_d, lam, Q, W, kt, chunk_size=16)
        ey = (y_seq - y_chk).abs().max().item()
        eS = (S_seq - S_chk).abs().max().item()
        assert ey < tol and eS < tol, f"Chunk parity failed ({dtype}): ey={ey}, eS={eS}"
        print(f"[PASS] Chunk-Parallel Block-WY parity ({str(dtype).split('.')[-1]}): max_y={ey:.2e}, max_S={eS:.2e}")

    # Causality + finite grads across all 4 variants
    for variant, kw in (
        ("fc_gda", dict(rho_mode="learned_head", lam_mode="learned_head", q_mode="fixed_1")),
        ("sj_gda", dict(rho_mode="learned_head", lam_mode="fixed_half", q_mode="learned_head")),
        ("hda_a", dict(rho_mode="fixed_1", lam_mode="fixed_1", q_mode="fixed_1", kappa_mode="learned_head")),
        ("hda_b", dict(rho_mode="fixed_1", lam_mode="fixed_1", kappa_mode="learned_head")),
    ):
        m = HyperGDAMixer(32, 4, chunk_size=8, variant=variant, **kw)
        x1 = torch.randn(2, 24, 32, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, 12:] = torch.randn(2, 12, 32)
        y1, _ = m(x1)
        y2, _ = m(x2)
        c_err = (y1[:, :12] - y2[:, :12]).abs().max().item()
        assert c_err < 1e-6, f"{variant} causality error={c_err}"
        y1.sum().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {variant}.{n}"
        print(f"[PASS] HyperGDAMixer({variant:6s}) causality={c_err:.2e} & all grads finite")

    # Quick CUDA Graph capture check on GPU for FC-GDA, SJ-GDA, and HDA-A!
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        for variant, kw in (
            ("fc_gda", dict(rho_mode="learned_head", lam_mode="learned_head")),
            ("sj_gda", dict(rho_mode="learned_head", q_mode="learned_head")),
            ("hda_a", dict(rho_mode="fixed_1", kappa_mode="learned_head")),
        ):
            m = HyperGDAMixer(64, 4, chunk_size=16, variant=variant, **kw).to(dev)
            x = torch.randn(2, 64, 64, device=dev, requires_grad=True)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    m.zero_grad(set_to_none=False)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        y, _ = m(x)
                        y.sum().backward()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            m.zero_grad(set_to_none=False)
            with torch.cuda.graph(g):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y, _ = m(x)
                    y.sum().backward()
            print(f"[PASS] HyperGDAMixer({variant:6s}) CUDA Graph capture OK!")


if __name__ == "__main__":
    test_fc_gda_exact_kda_endpoint_and_grads()
    test_sj_gda_endpoints_and_dense_oracle()
    test_hda_solver_derivatives_and_spectral()
    test_chunk_parallel_equivalence_causality_and_cudagraph()
    print("\nALL HANDOFF SECTION 6 VERIFICATION CHECKS PASSED!")
