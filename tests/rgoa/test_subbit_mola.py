"""Unit tests for Sub-Bit MoLA-Dense (`0.099 BPW` Weyl micro-expert banks + algebraic feedback)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ron.subbit_mola import (
    RONv5SubBitMoLABlock,
    SubBitMicroExpertBank,
    SubBitMoLAAlgebraicFFN,
)


class _DummyFFN(nn.Module):
    def __init__(self, d: int = 64, h: int = 128) -> None:
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))


def test_bank_and_couplings() -> None:
    torch.manual_seed(0)
    D = 64
    x = torch.randn(2, 8, D, requires_grad=True)

    for rtype in ("sigmoid", "simplex"):
        bank = SubBitMicroExpertBank(D, n_experts=8, expert_hidden=32, N=8, K=16, router_type=rtype, hetero_dft=True)
        out, g = bank(x)
        assert out.shape == x.shape and g.shape == (2, 8, 8)
        assert torch.isfinite(out).all()
        bits = bank.deployed_bits()
        assert abs(bits["ideal_bpw"] - 0.09906) < 1e-3, f"Unexpected BPW: {bits['ideal_bpw']}"

    for coupling in ("additive", "phiq_out", "sandwich"):
        ffn = SubBitMoLAAlgebraicFFN(
            D, _DummyFFN(D, 96), n_experts=8, expert_hidden=32, coupling=coupling, router_type="sigmoid"
        )
        xin = torch.randn(2, 8, D, requires_grad=True)
        y = ffn(xin)
        assert y.shape == xin.shape and torch.isfinite(y).all()
        loss = y.pow(2).mean()
        loss.backward()
        assert xin.grad is not None and torch.isfinite(xin.grad).all()
        # Verify router, bank, and main_ffn all receive non-zero gradients!
        assert ffn.bank.router.weight.grad is not None and ffn.bank.router.weight.grad.abs().sum() > 0
        assert ffn.bank.w_gate_up.B_ternary.grad is not None and ffn.bank.w_gate_up.B_ternary.grad.abs().sum() > 0
        assert ffn.bank.w_down.B_ternary.grad is not None and ffn.bank.w_down.B_ternary.grad.abs().sum() > 0
        assert ffn.main_ffn.w1.weight.grad is not None and ffn.main_ffn.w1.weight.grad.abs().sum() > 0
    print("[PASS] SubBitMicroExpertBank & SubBitMoLAAlgebraicFFN (all couplings + grads + 0.099 BPW)")


if __name__ == "__main__":
    test_bank_and_couplings()
