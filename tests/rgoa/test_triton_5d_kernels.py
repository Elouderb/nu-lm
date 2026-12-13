"""Unit tests for 5D Triton Kernels: Nilpotent (I - Q)^{-1} Depth-8 Resolve & Division-Free F_{n,q} + Mobius Flow."""

from __future__ import annotations

import itertools
import time

import torch

from ron.triton_5d_kernels import fused_nilpotent_depth8_resolve, poly_logic_fold


def test_nilpotent_depth8_and_poly_logic() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Exact forward & backward parity of fused 8x8 Nilpotent Resolve vs torch.linalg.solve_triangular!
    B, T, D = 8, 256, 256
    H_ref = torch.randn(B, T, 8, D, device=device, dtype=torch.float32, requires_grad=True)
    # TRI-38 bounded strictly lower-triangular Q (||Q||_inf < 0.5)
    Q_raw = (torch.randn(B, T, 8, 8, device=device, dtype=torch.float32) * 0.05).tril(diagonal=-1).requires_grad_(True)
    go = torch.randn(B, T, 8, D, device=device, dtype=torch.float32)

    I8 = torch.eye(8, device=device, dtype=torch.float32)
    Y_ref = torch.linalg.solve_triangular(I8 - Q_raw.tril(diagonal=-1), H_ref, upper=False, unitriangular=True)
    Y_ref.backward(go)

    H_tri = H_ref.detach().clone().requires_grad_(True)
    Q_tri = Q_raw.detach().clone().requires_grad_(True)
    Y_tri = fused_nilpotent_depth8_resolve(H_tri, Q_tri)
    Y_tri.backward(go)

    fwd_err = (Y_ref - Y_tri).abs().max().item()
    dh_err = (H_ref.grad - H_tri.grad).abs().max().item()
    dq_err = (Q_raw.grad - Q_tri.grad).abs().max().item() / max(Q_raw.grad.abs().max().item(), 1.0)
    assert fwd_err < 1e-5, f"Nilpotent fwd err: {fwd_err}"
    assert dh_err < 1e-5, f"Nilpotent dH err: {dh_err}"
    assert dq_err < 1e-5, f"Nilpotent dQ rel err: {dq_err}"

    # 2. Exact Boolean identities of division-free poly_logic_fold at q = 0 (Add), -1 (OR), -2 (XOR)!
    bits = torch.tensor(list(itertools.product([0.0, 1.0], repeat=4)), dtype=torch.float32, device=device).unsqueeze(-1)  # [16, 4, 1]
    y_add = poly_logic_fold(bits, torch.tensor([0.0], device=device)).squeeze(-1)
    y_or = poly_logic_fold(bits, torch.tensor([-1.0], device=device)).squeeze(-1)
    y_xor = poly_logic_fold(bits, torch.tensor([-2.0], device=device)).squeeze(-1)

    s = bits.squeeze(-1).sum(dim=-1)
    assert (y_add - s).abs().max().item() < 1e-6
    assert (y_or - (s >= 1).float()).abs().max().item() < 1e-6
    assert (y_xor - (s % 2)).abs().max().item() < 1e-6

    # 3. Exact Bonami-Beckner analytical Mobius dropout check (rho=0.7) vs exact expectation over all 2^4 bit flips!
    rho = 0.7
    p_keep = 0.5 * (1.0 + rho)
    p_flip = 0.5 * (1.0 - rho)
    q_test = torch.tensor([-1.35], device=device)
    y_mobius = poly_logic_fold(bits, q_test, rho=rho).squeeze(-1)
    # Exact enumeration over all 16 noisy masks for each of the 16 input truth-table rows
    y_enum = torch.zeros_like(y_mobius)
    masks = bits.squeeze(-1)  # [16, 4]
    for m_idx in range(16):
        flips = masks[m_idx]  # 1 = flip, 0 = keep
        prob = (p_flip ** flips.sum().item()) * (p_keep ** (4.0 - flips.sum().item()))
        noisy = torch.where(flips.bool().unsqueeze(0), 1.0 - bits.squeeze(-1), bits.squeeze(-1)).unsqueeze(-1)
        y_enum = y_enum + prob * poly_logic_fold(noisy, q_test, rho=1.0).squeeze(-1)
    mob_err = (y_mobius - y_enum).abs().max().item()
    assert mob_err < 1e-5, f"Mobius expectation mismatch: {mob_err}"

    # 4. Speed benchmark on CUDA
    if device.type == "cuda":
        H_bf = torch.randn(B, T, 8, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        Q_bf = (torch.randn(B, T, 8, 8, device=device, dtype=torch.float32) * 0.05).tril(diagonal=-1).requires_grad_(True)
        go_bf = torch.randn(B, T, 8, D, device=device, dtype=torch.bfloat16)

        def _bench(fn, n=100):
            for _ in range(10):
                H_bf.grad = Q_bf.grad = None
                fn().backward(go_bf)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                H_bf.grad = Q_bf.grad = None
                fn().backward(go_bf)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / n

        t_trsm = _bench(lambda: torch.linalg.solve_triangular(I8 - Q_bf.tril(diagonal=-1), H_bf.float(), upper=False, unitriangular=True).to(torch.bfloat16))
        t_tri = _bench(lambda: fused_nilpotent_depth8_resolve(H_bf, Q_bf))
        print(
            f"[PASS] NilpotentDepth8 | fwd={fwd_err:.2e} dH={dh_err:.2e} dQ_rel={dq_err:.2e} | "
            f"solve_triangular={t_trsm:.3f}ms vs FUSED={t_tri:.3f}ms ({t_trsm/t_tri:.2f}x faster!)\n"
            f"[PASS] PolyLogic F_{{4,q}} | Add/OR/XOR exact <1e-6 | Analytical Mobius Dropout vs exact 2^4 enum err={mob_err:.2e}"
        )
    else:
        print(f"[PASS] CPU NilpotentDepth8 & PolyLogic F_{{4,q}} (mob_err={mob_err:.2e})")


if __name__ == "__main__":
    test_nilpotent_depth8_and_poly_logic()
