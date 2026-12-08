"""Section 8 FP64 Verification Suite for LCSP & IC-LCSP (CPU-only safe!)."""

from __future__ import annotations

import math
import torch

from ron.lcsp import InvariantCoeffNet, LCSPTernaryFFN, lcsp_generator
from ron.qsp_ffn import exp_imag, hamilton, split_joint_quat


def _quat_comm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return hamilton(A, B) - hamilton(B, A)


def test_lcsp_identities_bch_and_so3() -> None:
    torch.manual_seed(0)

    # 1. Exact identity: closed-form lcsp_generator == direct nested quaternion commutators in FP64!
    for label, a, b in (
        ("general", torch.randn(16, 3, dtype=torch.float64), torch.randn(16, 3, dtype=torch.float64)),
        ("parallel", torch.tensor([[1.0, 2.0, -0.5]], dtype=torch.float64), torch.tensor([[2.0, 4.0, -1.0]], dtype=torch.float64)),
        ("antiparallel", torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float64), torch.tensor([[-1.0, 1.0, -0.5]], dtype=torch.float64)),
        ("zero", torch.zeros(4, 3, dtype=torch.float64), torch.zeros(4, 3, dtype=torch.float64)),
    ):
        z = torch.zeros(a.shape[0], 1, dtype=torch.float64)
        A, B = torch.cat((z, a), dim=-1), torch.cat((z, b), dim=-1)
        al, be, ga = 0.375, 0.11, -0.07
        c1 = _quat_comm(A, B)
        c2a = _quat_comm(A, c1)
        c2b = _quat_comm(B, c1)
        G_direct = A + B + al * c1 + be * c2a + ga * c2b
        g_red = lcsp_generator(a, b, al, be, ga)
        err = (G_direct[..., 1:] - g_red).abs().max().item()
        assert err < 1e-13 and G_direct[..., 0].abs().max().item() < 1e-14
        Q = exp_imag(g_red)
        assert (Q.norm(dim=-1) - 1.0).abs().max().item() < 1e-14
        print(f"[PASS] LCSP closed-form == direct nested brackets [{label:12s}] FP64 err={err:.2e}")

    # 2. Verify BCH error scaling O(eps^3) for 2nd-order and O(eps^4) for 3rd-order split approximation!
    a0 = torch.randn(8, 3, dtype=torch.float64)
    b0 = torch.randn(8, 3, dtype=torch.float64)
    errs_2, errs_3 = [], []
    for eps in (0.1, 0.05):
        a, b = eps * a0, eps * b0
        q_split = hamilton(exp_imag(a), exp_imag(b))
        q_lcsp2 = exp_imag(lcsp_generator(a, b, 0.5, 0.0, 0.0))
        q_lcsp3 = exp_imag(lcsp_generator(a, b, 0.5, 1.0 / 12.0, -1.0 / 12.0))
        errs_2.append((q_split - q_lcsp2).norm(dim=-1).max().item())
        errs_3.append((q_split - q_lcsp3).norm(dim=-1).max().item())
    ratio_2 = errs_2[0] / errs_2[1]  # should be ~2^3 = 8
    ratio_3 = errs_3[0] / errs_3[1]  # should be ~2^4 = 16
    assert 7.0 < ratio_2 < 9.0 and 14.5 < ratio_3 < 17.5, f"Bad BCH scaling: r2={ratio_2}, r3={ratio_3}"
    print(f"[PASS] BCH error scaling: 2nd-order ratio={ratio_2:.2f} (~8=O(eps^3)), 3rd-order ratio={ratio_3:.2f} (~16=O(eps^4))")

    # 3. Verify midpoint SJ-QnSP leading commutator coefficient is 3/8 = (1 - 0.5^2)/2!
    eps = 0.02
    a, b = eps * a0, eps * b0
    q_mid = split_joint_quat(a, b, torch.full((8, 1), 0.5, dtype=torch.float64))
    q_38 = exp_imag(lcsp_generator(a, b, 0.375, 0.0, 0.0))
    q_14 = exp_imag(lcsp_generator(a, b, 0.25, 0.0, 0.0))
    e38 = (q_mid - q_38).norm(dim=-1).max().item()
    e14 = (q_mid - q_14).norm(dim=-1).max().item()
    assert e38 < e14 * 0.05, f"Expected 3/8 to beat 1/4: e38={e38}, e14={e14}"
    print(f"[PASS] Midpoint SJ-QnSP leading coeff 3/8 confirmed: err(3/8)={e38:.2e} << err(1/4)={e14:.2e}")

    # 4. Exact SO(3) covariance of IC-LCSP generator & conjugation covariance of Q = exp(g)!
    net = InvariantCoeffNet(hidden=16).double()
    r_q = torch.tensor([0.37, -0.52, 0.61, 0.46914816], dtype=torch.float64)
    r_q = r_q / r_q.norm()
    r_conj = torch.tensor([r_q[0], -r_q[1], -r_q[2], -r_q[3]], dtype=torch.float64)

    def _rot_vec(v: torch.Tensor) -> torch.Tensor:
        qv = torch.cat((torch.zeros(v.shape[0], 1, dtype=torch.float64), v), dim=-1)
        return hamilton(hamilton(r_q.expand_as(qv), qv), r_conj.expand_as(qv))[..., 1:]

    def _ic_q(va: torch.Tensor, vb: torch.Tensor) -> torch.Tensor:
        p, q, r = (va * va).sum(-1, keepdim=True), (vb * vb).sum(-1, keepdim=True), (va * vb).sum(-1, keepdim=True)
        ca, cb, cc = net(p, q, r)
        return exp_imag(ca * va + cb * vb + cc * torch.linalg.cross(va, vb, dim=-1))

    Q1 = _ic_q(a0, b0)
    Q1_conj = hamilton(hamilton(r_q.expand_as(Q1), Q1), r_conj.expand_as(Q1))
    Q2 = _ic_q(_rot_vec(a0), _rot_vec(b0))
    so3_err = (Q1_conj - Q2).abs().max().item()
    assert so3_err < 1e-14
    print(f"[PASS] IC-LCSP exact SO(3) / SU(2)-conjugation covariance (FP64): err={so3_err:.2e}")

    # 5. All LCSPTernaryFFN modes (Quat + Weyl + DFT) forward & backward finite!
    for op_kind, basis_mode in (("quat", "none"), ("weyl", "none"), ("weyl", "dft")):
        for mode in ("joint", "lcsp2", "lcsp3", "lcsp3_dyn", "ic_lcsp", "cross_noexp"):
            ffn = LCSPTernaryFFN(32, 64, mode=mode, op_kind=op_kind, N=4, K=8, basis_mode=basis_mode, max_visits=2)
            x = torch.randn(2, 6, 32, requires_grad=True)
            y = ffn(x, visit_idx=0) + ffn(x, visit_idx=1)
            y.sum().backward()
            for n, p in ffn.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {op_kind}.{mode}.{n}"
    print("[PASS] All 18 LCSPTernaryFFN (Quat / Weyl / Weyl+DFT x 6 modes) forward + grads finite!")


if __name__ == "__main__":
    test_lcsp_identities_bch_and_so3()
    print("\nALL SECTION 8 LCSP FP64 VERIFICATION TESTS PASSED!")
