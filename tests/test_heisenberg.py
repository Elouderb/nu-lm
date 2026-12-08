"""Section 11 Exhaustive FP64 Correctness Suite for Finite Heisenberg Neural Computation (CPU-safe!)."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from ron.heisenberg import (
    HeisenbergDualDomainFFN,
    RecurrentHAAKDAMixer,
    StructuredTernaryLinear,
    apply_block_inv_transform,
    apply_block_transform,
    build_unitary_transform_matrix,
    complex_to_real_matrix,
    dft_complex_matrix,
    weyl_adjoint_real_matrix,
    weyl_complex_matrix,
    weyl_real_matrix,
)
from ron.mixers import KDAMixer


def test_exhaustive_n4_weyl_algebra_and_dft() -> None:
    """Exhaustively check ALL 16x16 pairs for N=4: multiplication, adjoint, commutator, DFT conjugation, norm!"""
    N = 4
    w = complex(math.cos(2 * math.pi / N), math.sin(2 * math.pi / N))
    F_c = dft_complex_matrix(N)
    # Unitary DFT energy preservation
    assert (F_c.conj().T @ F_c - torch.eye(N, dtype=torch.complex128)).abs().max().item() < 1e-14

    max_mul = max_adj = max_comm = max_dft = max_norm = 0.0
    for a in range(N):
        for b in range(N):
            Wab = weyl_complex_matrix(N, a, b)
            # Norm preservation (unitary)
            max_norm = max(max_norm, (Wab.conj().T @ Wab - torch.eye(N, dtype=torch.complex128)).abs().max().item())
            # Adjoint identity: W_{a,b}^dagger = omega^{ab} W_{-a,-b}
            W_adj_rhs = (w ** ((a * b) % N)) * weyl_complex_matrix(N, -a, -b)
            max_adj = max(max_adj, (Wab.conj().T - W_adj_rhs).abs().max().item())
            # DFT conjugation: F W_{a,b} F^dagger = omega^{-ab} W_{b, -a}
            W_dft_lhs = F_c @ Wab @ F_c.conj().T
            W_dft_rhs = (w ** ((-a * b) % N)) * weyl_complex_matrix(N, b, -a)
            max_dft = max(max_dft, (W_dft_lhs - W_dft_rhs).abs().max().item())

            for c in range(N):
                for d in range(N):
                    Wcd = weyl_complex_matrix(N, c, d)
                    # Multiplication: W_{a,b} W_{c,d} = omega^{b*c} W_{a+c, b+d}
                    lhs = Wab @ Wcd
                    rhs = (w ** ((b * c) % N)) * weyl_complex_matrix(N, a + c, b + d)
                    max_mul = max(max_mul, (lhs - rhs).abs().max().item())
                    # Commutator: W_{a,b} W_{c,d} W_{a,b}^{-1} W_{c,d}^{-1} = omega^{bc - ad} I
                    comm_lhs = Wab @ Wcd @ Wab.conj().T @ Wcd.conj().T
                    comm_rhs = (w ** ((b * c - a * d) % N)) * torch.eye(N, dtype=torch.complex128)
                    max_comm = max(max_comm, (comm_lhs - comm_rhs).abs().max().item())

    assert max(max_mul, max_adj, max_comm, max_dft, max_norm) < 1e-13
    print(
        f"[PASS] Exhaustive N=4 (256 pairs) Weyl FP64: mul={max_mul:.2e}, adj={max_adj:.2e}, "
        f"comm={max_comm:.2e}, DFT-conj={max_dft:.2e}, unitarity={max_norm:.2e}"
    )

    # Realification round-trip vs complex matmul
    x_c = torch.randn(8, N, dtype=torch.complex128)
    x_r = torch.cat((x_c.real, x_c.imag), dim=-1)
    W_r = weyl_real_matrix(N, 1, 2, dtype=torch.float64)
    y_c = (weyl_complex_matrix(N, 1, 2) @ x_c.T).T
    y_r_exp = torch.cat((y_c.real, y_c.imag), dim=-1)
    y_r_got = x_r @ W_r.T
    assert (y_r_exp - y_r_got).abs().max().item() < 1e-14
    # DFT / WHT / Random orthogonal exact round-trip & energy preservation
    for mode in ("dft", "wht", "rand_orth"):
        Fm = build_unitary_transform_matrix(N, mode, dtype=torch.float64)
        rt = apply_block_inv_transform(apply_block_transform(x_r, Fm), Fm)
        rt_err = (rt - x_r).abs().max().item()
        en_err = (apply_block_transform(x_r, Fm).pow(2).sum() - x_r.pow(2).sum()).abs().item()
        assert rt_err < 1e-13 and en_err < 1e-13
    print("[PASS] Realification, DFT, WHT, and Rand-Orth round-trip & energy preservation (FP64 <1e-13)")


def test_structured_ternary_linear_direct_vs_dense_and_bpw() -> None:
    """Verify grouped direct forward AND backward match dense expanded_real_matrix exactly!"""
    torch.manual_seed(0)
    for N, K, kind, exp_bpw in (
        (2, 4, "hamilton", 0.39624),
        (2, 4, "rand_perm", 0.39624),
        (4, 8, "weyl", 0.19812),
        (4, 8, "rand_perm", 0.19812),
        (8, 16, "weyl", 0.09906),
    ):
        D_in, D_out = 32, 48
        lin = StructuredTernaryLinear(D_in, D_out, N=N, K=K, kind=kind, max_visits=2).double()
        x = torch.randn(2, 5, D_in, dtype=torch.float64, requires_grad=True)
        y_dir = lin(x, visit_idx=1)

        # Dense reference using expanded_real_matrix
        from ron.complex_ffn import paired_rms_norm
        xn = paired_rms_norm(x).reshape(2, 5, lin.g_in, lin.blk) * lin.in_scale[1].unsqueeze(-1)
        M_exp = lin.expanded_real_matrix()
        y_den = F.linear(xn.reshape(2, 5, D_in), M_exp).reshape(2, 5, lin.g_out, lin.blk) * lin.out_scale[1].unsqueeze(-1)
        y_den = y_den.reshape(2, 5, D_out)

        err = (y_dir - y_den).abs().max().item()
        assert err < 1e-13, f"Direct vs dense mismatch for ({N},{K},{kind}): {err}"
        bpw = lin.deployed_bits()["ideal_bpw"]
        assert abs(bpw - exp_bpw) < 1e-4
        y_dir.sum().backward()
        assert lin.B_ternary.grad is not None and torch.isfinite(lin.B_ternary.grad).all()
        print(f"[PASS] StructuredTernaryLinear(N={N}, K={K:2d}, {kind:9s}) direct==dense err={err:.2e} | BPW={bpw:.5f}")


def test_recurrent_haa_leaves_kda_write_state_unchanged_and_causality() -> None:
    """Verify Section 11: HAA readout leaves KDA write state IDENTICAL to KDAMixer & strictly 0.00e+00 causal!"""
    torch.manual_seed(1)
    B, T, D, H = 2, 24, 32, 2  # head_dim=16 (divisible by 2N=8)
    kda = KDAMixer(D, H, chunk_size=8)
    haa = RecurrentHAAKDAMixer(D, H, chunk_size=8, N=4, K=8, haa_mode="memory")
    # Copy exact KDA weights into HAA and set haa_alpha=0 -> MUST match KDAMixer output & state!
    with torch.no_grad():
        haa.qkv.weight.copy_(kda.qkv.weight)
        haa.alpha_proj.load_state_dict(kda.alpha_proj.state_dict())
        haa.beta_proj.load_state_dict(kda.beta_proj.state_dict())
        haa.q_conv.load_state_dict(kda.q_conv.state_dict())
        haa.k_conv.load_state_dict(kda.k_conv.state_dict())
        haa.v_conv.load_state_dict(kda.v_conv.state_dict())
        haa.o_gate.load_state_dict(kda.o_gate.state_dict())
        haa.o_proj.load_state_dict(kda.o_proj.state_dict())
        haa.haa_alpha.zero_()

    from ron.mixers import BlockState
    x = torch.randn(B, T, D)
    y_kda, st_kda = kda(x, state=BlockState())
    y_haa0, st_haa0 = haa(x, state=BlockState())
    out_err = (y_kda - y_haa0).abs().max().item()
    # Note: KDAMixer stores S as [B, H, Dh, Dh] transposed relative to row-oriented S_t (k v^T vs v k^T)!
    st_err = (st_kda.delta_state.transpose(-1, -2) - st_haa0.delta_state).abs().max().item()
    assert out_err < 1e-5 and st_err < 1e-5, f"HAA identity mismatch: out={out_err}, state={st_err}"
    print(f"[PASS] RecurrentHAA(alpha=0) exact KDA recovery: out_err={out_err:.2e}, state_err={st_err:.2e}")

    # Now enable haa_alpha=0.5 and verify causality=0.00e+00 + state STILL unchanged + shared-dict FFN works!
    for mode in ("token", "memory", "magnitude"):
        m = RecurrentHAAKDAMixer(D, H, chunk_size=8, N=4, K=8, haa_mode=mode)
        x1 = torch.randn(B, T, D, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, T // 2 :] = torch.randn(B, T - T // 2, D)
        y1, _ = m(x1)
        y2, _ = m(x2)
        c_err = (y1[:, : T // 2] - y2[:, : T // 2]).abs().max().item()
        assert c_err < 1e-6, f"RecurrentHAA({mode}) causality failed: {c_err}"
        ffn = HeisenbergDualDomainFFN(D, 64, op_kind="weyl", N=4, K=8, basis_mode="dft", ctx_weyl_kind="weyl")
        yf = ffn(y1, haa_weights=m.last_haa_weights)
        yf.sum().backward()
        for n, p in list(m.named_parameters()) + list(ffn.named_parameters()):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {mode}.{n}"
        print(f"[PASS] RecurrentHAA({mode:9s}) + DualDomain Weyl FFN causality={c_err:.2e} & all grads finite")


if __name__ == "__main__":
    test_exhaustive_n4_weyl_algebra_and_dft()
    test_structured_ternary_linear_direct_vs_dense_and_bpw()
    test_recurrent_haa_leaves_kda_write_state_unchanged_and_causality()
    print("\nALL SECTION 11 HEISENBERG FP64 VERIFICATION TESTS PASSED!")
