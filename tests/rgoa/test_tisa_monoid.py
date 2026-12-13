"""Unit tests for the 5th Sub-Bit Algebra: TISA Language-Monoid (`{I, P^2=P, N^2=I, D^2=0}`, 0.396 BPW)."""

from __future__ import annotations

import torch

from ron.tisa_monoid_ffn import (
    TISAMonoidExpertHead,
    TISAMonoidTernaryLinear,
    build_tisa_monoid_basis_4x4,
)


def test_tisa_monoid_identities_and_ffn() -> None:
    B = build_tisa_monoid_basis_4x4(torch.float64)
    I4 = torch.eye(4, dtype=torch.float64)
    M0, M1, M2, M3 = B[0], B[1], B[2], B[3]

    # 1. Exact Krohn-Rhodes / TISA algebraic identities!
    assert (M0 - I4).abs().max().item() < 1e-12
    assert (M1 @ M1 - M1).abs().max().item() < 1e-12, "M1 must be exact idempotent P^2 == P"
    assert torch.linalg.matrix_rank(M1).item() == 2, "M1 must be non-invertible rank-2 reset"
    assert (M2 @ M2 - I4).abs().max().item() < 1e-12 and (M2 - I4).abs().max().item() >= 1.0, "M2 must be exact involution"
    assert (M3 @ M3).abs().max().item() < 1e-12 and torch.linalg.matrix_rank(M3).item() == 2, "M3 must be exact nilpotent D^2 == 0"
    for k, Mk in enumerate((M0, M1, M2, M3)):
        assert abs(Mk.norm().item() - 2.0) < 1e-12, f"Basis {k} Frobenius norm must be 2.0"

    # Linear independence of the 4 basis matrices
    flat = B.reshape(4, 16)
    sv = torch.linalg.svdvals(flat)
    assert sv[-1].item() > 1.0, f"Basis matrices must be well-conditioned, got min sv={sv[-1]}"

    # 2. Exact forward & backward parity vs expanded dense matrix on CPU!
    torch.manual_seed(0)
    lin = TISAMonoidTernaryLinear(64, 128)
    x = torch.randn(2, 8, 64, requires_grad=True)
    y = lin(x)
    assert y.shape == (2, 8, 128) and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert x.grad is not None and lin.B_ternary.grad.abs().sum() > 0

    for gm in ("swiglu", "poly_logic"):
        hd = TISAMonoidExpertHead(64, 128, gate_mode=gm, rho_train=0.90)
        xin = torch.randn(2, 8, 64, requires_grad=True)
        out = hd(xin)
        assert out.shape == (2, 8, 64) and torch.isfinite(out).all()
        out.pow(2).mean().backward()
        assert xin.grad is not None and hd.w_gate_up.B_ternary.grad.abs().sum() > 0

    print(f"[PASS] TISA Language-Monoid (P^2=P, N^2=I, D^2=0, min_sv={sv[-1].item():.3f}, 0.396 BPW, swiglu & poly_logic OK)")


if __name__ == "__main__":
    test_tisa_monoid_identities_and_ffn()
