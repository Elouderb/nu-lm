"""Unit tests for Full-Width `Simplex ⋉ GDA` Semidirect-Product Mixer (shapes, grads, 0.00e+00 causality)."""

from __future__ import annotations

import torch

from ron.simplex_gda import SimplexGDAMixer


def test_simplex_gda() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    B, T, D, H = 2, 32, 128, 4

    for use_reg in (False, True):
        for mode in ("joint", "split"):
            m = SimplexGDAMixer(D, H, chunk_size=16, mode=mode, shared_rot_plane=True, use_register=use_reg).to(dev)
            x = torch.randn(B, T, D, device=dev, requires_grad=True)
            y, st = m(x)
            assert y.shape == (B, T, D) and torch.isfinite(y).all()
            y.pow(2).mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert m.P_proj.weight.grad is not None and m.P_proj.weight.grad.abs().sum() > 0
            assert m.regime_ctrl_bias.grad is not None and m.regime_ctrl_bias.grad.abs().sum() > 0
            assert m.regime_rot_scale.grad is not None and m.regime_rot_scale.grad.abs().sum() > 0

            # Strict causality check!
            m.eval()
            x1 = torch.randn(1, 32, D, device=dev)
            x2 = x1.clone()
            x2[:, 17:] = torch.randn(1, 15, D, device=dev)
            with torch.no_grad():
                y1, _ = m(x1)
                y2, _ = m(x2)
            cdiff = (y1[:, :17] - y2[:, :17]).abs().max().item()
            assert cdiff < 1e-5, f"Causality leak in mode={mode} reg={use_reg}: {cdiff}"
            print(f"[PASS] SimplexGDA(mode={mode:<5}, reg={str(use_reg):<5}) | params={sum(p.numel() for p in m.parameters())/1e3:6.1f}k | causal_diff={cdiff:.2e}")


if __name__ == "__main__":
    test_simplex_gda()
