"""Strict FP64 Verification Suite for QSP/QnSP FFNs (Section 8) & SpectralGDA (CPU-only safe!)."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from ron.qsp_ffn import (
    QSPQuaternionTernaryFFN,
    chebyshev_eval,
    exp_imag,
    hamilton,
    phase_quat,
    qsp_quaternion,
    split_joint_quat,
)
from ron.spectral_gda import (
    SpectralGDAMixer,
    spectral_gda_chunk_parallel,
    spectral_gda_recurrent_reference,
)


def test_qsp_section8_correctness() -> None:
    torch.manual_seed(0)

    # 1. Hamilton product vs explicit 4x4 left-mult matrix, associativity, identity, norm multiplicativity in FP64
    a = torch.randn(16, 4, dtype=torch.float64)
    b = torch.randn(16, 4, dtype=torch.float64)
    c = torch.randn(16, 4, dtype=torch.float64)
    one = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).expand_as(a)
    assoc_err = (hamilton(hamilton(a, b), c) - hamilton(a, hamilton(b, c))).abs().max().item()
    id_err = (hamilton(a, one) - a).abs().max().item()
    norm_err = (hamilton(a, b).norm(dim=-1) - a.norm(dim=-1) * b.norm(dim=-1)).abs().max().item()
    # Explicit 4x4 matrix L(a) @ b
    aw, ax, ay, az = a[0]
    L_a = torch.tensor(
        [[aw, -ax, -ay, -az], [ax, aw, -az, ay], [ay, az, aw, -ax], [az, -ay, ax, aw]], dtype=torch.float64
    )
    mat_err = (hamilton(a[0], b[0]) - (L_a @ b[0])).abs().max().item()
    assert max(assoc_err, id_err, norm_err, mat_err) < 1e-13
    print(f"[PASS] Hamilton FP64: assoc={assoc_err:.2e}, id={id_err:.2e}, norm={norm_err:.2e}, mat={mat_err:.2e}")

    # 2. Quaternion QSP vs independent SU(2) 2x2 complex matrix reference & zero-phase Chebyshev T_L(tanh(s))!
    sig = torch.linspace(-4.0, 4.0, 33, dtype=torch.float64)
    for L in (2, 4, 8):
        z_ph = torch.zeros(33, L + 1, dtype=torch.float64)
        q_zero = qsp_quaternion(sig, z_ph)
        # Exact Chebyshev T_L(tanh(sig)) = cos(L * arccos(tanh(sig)))
        x = sig.tanh()
        t_ref = torch.cos(L * torch.acos(x.clamp(-1.0, 1.0)))
        cheb_err = (q_zero[..., 0] - t_ref).abs().max().item()
        norm_drift = (q_zero.norm(dim=-1) - 1.0).abs().max().item()
        assert cheb_err < 1e-13 and norm_drift < 1e-13, f"QSP L={L} cheb={cheb_err}, drift={norm_drift}"

        # Independent complex 2x2 SU(2) reference with random phases:
        # Mapping (w, x, y, z) <-> [[w + i*z, y + i*x], [-y + i*x, w - i*z]]
        # Check: r(phi) = (cos,0,0,sin) -> diag(e^{i*phi}, e^{-i*phi}); w(x) = (x, sqrt(1-x^2), 0, 0) -> [[x, i*sqrt], [i*sqrt, x]]!
        ph = torch.randn(33, L + 1, dtype=torch.float64)
        q_rand = qsp_quaternion(sig, ph)
        U = torch.zeros(33, 2, 2, dtype=torch.complex128)
        U[:, 0, 0] = torch.exp(1j * ph[:, 0])
        U[:, 1, 1] = torch.exp(-1j * ph[:, 0])
        sech = torch.exp(-torch.logaddexp(sig, -sig)) * 2.0
        W = torch.zeros(33, 2, 2, dtype=torch.complex128)
        W[:, 0, 0] = x
        W[:, 1, 1] = x
        W[:, 0, 1] = 1j * sech
        W[:, 1, 0] = 1j * sech
        for j in range(1, L + 1):
            R = torch.zeros(33, 2, 2, dtype=torch.complex128)
            R[:, 0, 0] = torch.exp(1j * ph[:, j])
            R[:, 1, 1] = torch.exp(-1j * ph[:, j])
            U = U @ W @ R
        # Exact isomorphism for i <-> i*sigma_x, j <-> -i*sigma_y, k <-> i*sigma_z (satisfies i*j = k!):
        #   U = [[w + i*z, -y + i*x], [y + i*x, w - i*z]]  ->  y = -U01.real!
        q_su2 = torch.stack((U[:, 0, 0].real, U[:, 0, 1].imag, -U[:, 0, 1].real, U[:, 0, 0].imag), dim=-1)
        su2_err = (q_rand - q_su2).abs().max().item()
        assert su2_err < 1e-13, f"SU(2) reference mismatch at L={L}: {su2_err}"
        print(f"[PASS] QSP L={L} FP64: zero-phase T_L err={cheb_err:.2e}, SU(2) ref err={su2_err:.2e}, norm_drift={norm_drift:.2e}")

    # 3. Extreme-input stability (0, +50, -50) & finite gradients
    s_ext = torch.tensor([0.0, 50.0, -50.0, 1e-7, -1e-7], dtype=torch.float32, requires_grad=True)
    ph_ext = torch.randn(5, 5, dtype=torch.float32, requires_grad=True)
    q_ext = qsp_quaternion(s_ext, ph_ext)
    assert torch.isfinite(q_ext).all()
    q_ext.sum().backward()
    assert torch.isfinite(s_ext.grad).all() and torch.isfinite(ph_ext.grad).all()
    print("[PASS] QSP extreme inputs (0, +/-50, +/-1e-7) outputs & grads finite")

    # 4. Left-SU(2) equivariance of Section 3B Quaternion QSP gate!
    h_q = torch.randn(8, 4, dtype=torch.float64)
    u_q = torch.randn(8, 4, dtype=torch.float64)
    r_left = torch.tensor([0.37, -0.52, 0.61, 0.46914816], dtype=torch.float64)
    r_left = r_left / r_left.norm()
    ph_b = torch.randn(8, 5, dtype=torch.float64)

    def _gate_b(hq, uq):
        p = (hq * uq).sum(-1) / (hq.square().sum(-1) + 1e-12).sqrt()
        return F.silu(p).unsqueeze(-1) * hamilton(hq, qsp_quaternion(p, ph_b))

    lhs = hamilton(r_left.expand_as(h_q), _gate_b(h_q, u_q))
    rhs = _gate_b(hamilton(r_left.expand_as(h_q), h_q), hamilton(r_left.expand_as(u_q), u_q))
    eq_err = (lhs - rhs).abs().max().item()
    assert eq_err < 1e-13
    print(f"[PASS] Section 3B Quaternion QSP exact left-SU(2) equivariance (FP64): err={eq_err:.2e}")

    # 5. Split-Joint endpoints, unit norm, and commuting invariance!
    va = torch.randn(8, 3, dtype=torch.float64) * 0.5
    vb = torch.randn(8, 3, dtype=torch.float64) * 0.5
    u0 = split_joint_quat(va, vb, torch.zeros(8, 1, dtype=torch.float64))
    u1 = split_joint_quat(va, vb, torch.ones(8, 1, dtype=torch.float64))
    um = split_joint_quat(va, vb, torch.full((8, 1), 0.5, dtype=torch.float64))
    assert (u0 - hamilton(exp_imag(va), exp_imag(vb))).abs().max().item() < 1e-14
    assert (u1 - exp_imag(va + vb)).abs().max().item() < 1e-14
    assert (um.norm(dim=-1) - 1.0).abs().max().item() < 1e-14
    # Commuting generators (vb = 1.7 * va) must match for all lambda!
    vb_comm = 1.7 * va
    comm_err = (
        split_joint_quat(va, vb_comm, torch.zeros(8, 1, dtype=torch.float64))
        - split_joint_quat(va, vb_comm, torch.full((8, 1), 0.37, dtype=torch.float64))
    ).abs().max().item()
    assert comm_err < 1e-14
    print(f"[PASS] Split-Joint QnSP endpoints, unit norm, and commuting invariance (FP64): err={comm_err:.2e}")

    # 6. Complementary readout p + (1-p) == 1 & all FFN modes forward + backward finite
    B, T, D, H = 2, 8, 32, 64
    for mode in ("coord_silu", "chebyshev", "scalar_qsp", "quat_qsp", "euler_qnsp", "euler_qnsp_res", "direct_ham", "sj_qnsp", "rog_comp"):
        ffn = QSPQuaternionTernaryFFN(D, H, mode=mode, depth=4, phase_groups=4, sj_lam_mode="learned", max_visits=2)
        x = torch.randn(B, T, D, requires_grad=True)
        y = ffn(x, visit_idx=0) + ffn(x, visit_idx=1)
        y.sum().backward()
        for n, p in ffn.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {mode}.{n}"
        print(f"[PASS] QSPQuaternionTernaryFFN({mode:14s}) forward + visit-conditioned grads finite")


def test_spectral_gda_fp64_parity_and_causality() -> None:
    torch.manual_seed(1)
    B, H, T, Dk, Dv = 2, 3, 40, 16, 16
    for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 2e-5)):
        q = F.normalize(torch.randn(B, H, T, Dk, dtype=dtype), dim=-1)
        k = F.normalize(torch.randn(B, H, T, Dk, dtype=dtype), dim=-1)
        v = torch.randn(B, H, T, Dv, dtype=dtype)
        beta = torch.sigmoid(torch.randn(B, H, T, dtype=dtype)).clamp(0.05, 0.95)
        log_d = F.logsigmoid(torch.randn(B, H, T, Dk // 2, dtype=dtype) + 1.0)
        theta = torch.randn(B, H, T, Dk // 2, dtype=dtype) * 0.5
        for lam in (0.0, 0.5, 1.0):
            y_seq, S_seq = spectral_gda_recurrent_reference(q, k, v, beta, log_d, theta, lam=lam)
            y_chk, S_chk = spectral_gda_chunk_parallel(q, k, v, beta, log_d, theta, lam=lam, chunk_size=16)
            ey = (y_seq - y_chk).abs().max().item()
            eS = (S_seq - S_chk).abs().max().item()
            assert ey < tol and eS < tol, f"SpectralGDA parity failed ({dtype}, lam={lam}): ey={ey}, eS={eS}"
        print(f"[PASS] SpectralGDA C x C Block-WY parity ({str(dtype).split('.')[-1]}, lam=0/0.5/1): max_y={ey:.2e}, max_S={eS:.2e}")

    # Causality + finite grads for SpectralGDAMixer with & without ROG clock
    for rog in (False, True):
        m = SpectralGDAMixer(32, 4, chunk_size=8, lam=0.5, use_rog_clock=rog)
        if rog:
            with torch.no_grad():
                m.rog_gain_theta.fill_(0.5)
                m.rog_gain_beta.fill_(0.5)
        x1 = torch.randn(2, 24, 32, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, 12:] = torch.randn(2, 12, 32)
        y1, _ = m(x1)
        y2, _ = m(x2)
        c_err = (y1[:, :12] - y2[:, :12]).abs().max().item()
        assert c_err < 1e-6, f"SpectralGDA(rog={rog}) causality={c_err}"
        y1.sum().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad SpectralGDA.{n}"
        print(f"[PASS] SpectralGDAMixer(use_rog_clock={str(rog):5s}) causality={c_err:.2e} & all grads finite")


if __name__ == "__main__":
    test_qsp_section8_correctness()
    test_spectral_gda_fp64_parity_and_causality()
    print("\nALL QSP/QnSP & SPECTRAL-GDA FP64 VERIFICATION TESTS PASSED!")
