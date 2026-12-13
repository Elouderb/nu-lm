"""Unit tests for Macro-Depth Trajectory & Kernel-Evolution Condensers (shapes, grads, causality!)."""

from __future__ import annotations

import torch

from benchmarks.rgoa.lm_gpu_duel import build_model
from ron.depth_trajectory import (
    KernelGramTrajectoryCondenser,
    OctonionTrajectoryCondenser,
    RONv5DepthTrajectoryModel,
)


def test_condensers_and_causality() -> None:
    torch.manual_seed(0)
    B, T, D = 2, 12, 64
    h0 = torch.randn(B, T, D)
    states = [torch.randn(B, T, D, requires_grad=True) for _ in range(8)]

    kg = KernelGramTrajectoryCondenser(D, n_stages=8, use_phiq=True)
    y_kg = kg(states, h0)
    assert y_kg.shape == (B, T, D) and torch.isfinite(y_kg).all()
    y_kg.pow(2).mean().backward()
    for s in states:
        assert s.grad is not None and s.grad.abs().sum() > 0

    states2 = [torch.randn(B, T, D, requires_grad=True) for _ in range(8)]
    oc = OctonionTrajectoryCondenser(D, use_phiq=True)
    y_oc = oc(states2, h0)
    assert y_oc.shape == (B, T, D) and torch.isfinite(y_oc).all()
    y_oc.pow(2).mean().backward()
    for s in states2:
        assert s.grad is not None and s.grad.abs().sum() > 0

    # Strict token-level causality check on full RONv5DepthTrajectoryModel (all 3 modes)!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x1 = torch.randint(0, 50257, (1, 16), device=dev)
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, 50257, (1, 6), device=dev)

    for mode in ("decoder_kgram", "decoder_oct", "causal_kgram"):
        base = build_model("ron_v5_256", dev, seed=42)
        n_base = sum(p.numel() for p in base.parameters())
        m = RONv5DepthTrajectoryModel(base, mode=mode).to(dev)
        m.eval()
        n_tot = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            l1, _, _ = m(x1, sync_stats=False)
            l2, _, _ = m(x2, sync_stats=False)
        causal_diff = (l1[:, :10] - l2[:, :10]).abs().max().item()
        assert causal_diff < 1e-5, f"Causality leak in {mode}: {causal_diff}"
        print(f"[PASS] {mode:<15} | +{(n_tot - n_base)/1e3:6.1f}k params ({100*(n_tot-n_base)/n_base:.2f}%) | causal_diff={causal_diff:.2e}")


if __name__ == "__main__":
    test_condensers_and_causality()
