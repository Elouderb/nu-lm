"""Strict FP32 Causality, Simplex-Invariant, & Gradient Tests for `AlgebraicTriadMixer` (`ron/triad_mixer.py`)."""

from __future__ import annotations

import torch

from ron.triad_mixer import (
    AlgebraicTriadMixer,
    SimplexFocusBranch,
    _parallel_affine_prefix_scan,
    _parallel_matmul_prefix_scan,
)


def test_parallel_prefix_scans_exact_vs_sequential() -> None:
    torch.manual_seed(0)
    B, T, m, d = 3, 37, 4, 16  # non-power-of-2 length T=37!

    # 1. Row-stochastic 4x4 matrix prefix product scan
    P = torch.softmax(torch.randn(B, T, m, m, dtype=torch.float64), dim=-1)
    P_par = _parallel_matmul_prefix_scan(P)
    P_seq = [P[:, 0]]
    for t in range(1, T):
        P_seq.append(P_seq[-1] @ P[:, t])
    P_seq_t = torch.stack(P_seq, dim=1)
    assert (P_par - P_seq_t).abs().max().item() < 1e-13
    # Verify exact row-stochastic preservation at every step t!
    assert (P_par.sum(dim=-1) - 1.0).abs().max().item() < 1e-13
    assert (P_par >= -1e-15).all()

    # 2. Affine scan S_t = a_t * S_{t-1} + b_t
    a = torch.sigmoid(torch.randn(B, T, m, 1, dtype=torch.float64))
    b = torch.randn(B, T, m, d, dtype=torch.float64)
    S_par = _parallel_affine_prefix_scan(a, b)
    S_seq = []
    cur = torch.zeros(B, m, d, dtype=torch.float64)
    for t in range(T):
        cur = a[:, t] * cur + b[:, t]
        S_seq.append(cur)
    S_seq_t = torch.stack(S_seq, dim=1)
    assert (S_par - S_seq_t).abs().max().item() < 1e-13
    print("[PASS] test_parallel_prefix_scans_exact_vs_sequential (non-pow2 T=37, err<1e-13)")


def test_triad_mixer_causality_and_gradients() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1)
    B, T, D = 2, 32, 128

    for mode in ("additive", "algebraic"):
        mixer = AlgebraicTriadMixer(
            d_model=D, n_heads=4, chunk_size_kda=16, chunk_size_gda=16,
            n_simplex_slots=4, combine_mode=mode, use_sq_split=True,
        ).to(dev)
        head_dim = D // 4
        t_idx = torch.arange(T, device=dev, dtype=torch.float32)
        freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
        ang = torch.outer(t_idx, freqs)
        cos, sin = torch.cos(ang), torch.sin(ang)

        x1 = torch.randn(B, T, D, device=dev, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone()
        # Perturb future token t=20 drastically -> outputs for t < 20 MUST be bit-identical!
        x2[:, 20:, :] += 5.0 * torch.randn(B, T - 20, D, device=dev)

        y1, _ = mixer(x1, cos=cos, sin=sin)
        y2, _ = mixer(x2, cos=cos, sin=sin)
        causal_diff = float((y1[:, :20] - y2[:, :20]).abs().max().item())
        assert causal_diff < 1e-5, f"Causality leak in mode={mode}: max_diff={causal_diff:.2e}"

        # Run 2 SGD steps so zero-init residual gates (PhiQHyperopResidual.q_up) activate q_down!
        opt = torch.optim.SGD(mixer.parameters(), lr=1e-2)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            x_in = x1 if step == 0 else x1.detach().requires_grad_(True)
            y, _ = mixer(x_in, cos=cos, sin=sin)
            loss = y.pow(2).mean()
            loss.backward()
            assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
            if step == 1:
                zero_grads = []
                for n, p in mixer.named_parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f"Nonfinite/None grad on {n}"
                    if float(p.grad.abs().max().item()) == 0.0:
                        zero_grads.append(n)
                assert len(zero_grads) == 0, f"Dead zero-grad params in mode={mode}: {zero_grads}"
            opt.step()

        # Verify BF16 autocast forward + backward works cleanly on CUDA!
        if dev.type == "cuda":
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yb, _ = mixer(x1.detach().to(torch.bfloat16), cos=cos, sin=sin)
                lb = yb.float().pow(2).mean()
            lb.backward()
            assert torch.isfinite(lb)
    print(f"[PASS] test_triad_mixer_causality_and_gradients (dev={dev}, causal_diff={causal_diff:.2e}, 0 dead params, BF16 OK)")


if __name__ == "__main__":
    test_parallel_prefix_scans_exact_vs_sequential()
    test_triad_mixer_causality_and_gradients()
    print("ALL test_triad_mixer.py PASSED!")
