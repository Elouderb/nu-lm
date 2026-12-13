"""Unit tests for RGOA v2.5 (`rgoa_ns.py`: Zero-Probe Full-Rank 32x32 Kronecker Newton-Schulz)."""

from __future__ import annotations

import torch

from optimizers.rgoa.rgoa_ns import RGOANSOptimizer, coupled_ns_inv_sqrt_batched


def test_coupled_ns_inv_sqrt_accuracy_vs_eigh() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    M, d = 16, 32
    A = torch.randn(M, d, d, device=dev, dtype=torch.float32)
    C = torch.matmul(A, A.transpose(-1, -2)) / d + 0.05 * torch.eye(d, device=dev)

    for inv_fourth, pwr in ((False, -0.5), (True, -0.25)):
        B_ns = coupled_ns_inv_sqrt_batched(C, n_iters=6, damping=0.15, inv_fourth=inv_fourth)
        # Exact reference via eigendecomposition
        tr = torch.diagonal(C, dim1=-2, dim2=-1).sum(dim=-1)
        Cn = C * (d / tr).view(M, 1, 1)
        Ct = 0.85 * Cn + 0.15 * torch.eye(d, device=dev)
        evals, evecs = torch.linalg.eigh(Ct)
        B_ref = torch.matmul(evecs * evals.clamp(min=1e-12).pow(pwr).unsqueeze(-2), evecs.transpose(-1, -2))
        ref_tr = torch.diagonal(B_ref, dim1=-2, dim2=-1).sum(dim=-1)
        B_ref = B_ref * (d / ref_tr).view(M, 1, 1)

        rel_err = float(((B_ns - B_ref).norm(dim=(-2, -1)) / B_ref.norm(dim=(-2, -1))).max().item())
        # Strict symmetry & SPD check!
        sym_err = float((B_ns - B_ns.transpose(-1, -2)).abs().max().item())
        min_eig = float(torch.linalg.eigvalsh(B_ns).min().item())
        assert rel_err < 2e-3, f"NS-6 vs eigh rel_err too high ({inv_fourth}): {rel_err:.3e}"
        assert sym_err < 1e-6 and min_eig > 0.0
        print(f"[PASS] test_coupled_ns_inv_sqrt (inv_fourth={inv_fourth}, max_rel_err={rel_err:.2e}, min_eig={min_eig:.3f})")


def test_rgoa_ns_optimizer_step_and_memory() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available")
        return
    dev = torch.device("cuda")
    torch.manual_seed(42)
    for use_sg in (False, True):
        params = [
            torch.nn.Parameter(torch.randn(256, 256, device=dev)),
            torch.nn.Parameter(torch.randn(256, 8, 32, device=dev)),  # 3D B_ternary shape!
            torch.nn.Parameter(torch.randn(256, device=dev)),
        ]
        opt = RGOANSOptimizer(params, lr=3e-3, ns_cadence=4, ns_iters=6, use_simplex_gram=use_sg, bf16_sr_state=True)
        for step in range(10):
            for p in params:
                p.grad = torch.randn_like(p) * 0.1
            opt.step()
            for p in params:
                assert torch.isfinite(p).all()
        ms = opt.memory_summary()
        assert opt.ns_refreshes_done >= 3
        print(f"[PASS] test_rgoa_ns_optimizer (simplex_gram={use_sg}, refreshes={opt.ns_refreshes_done}, bpp={ms['bytes_per_param']:.3f} B/p)")


def test_rgoa_ns_v26_hybrid_64_32_and_checkpoint() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available")
        return
    dev = torch.device("cuda")
    torch.manual_seed(7)
    p64 = torch.nn.Parameter(torch.randn(256, 256, device=dev))
    p32 = torch.nn.Parameter(torch.randn(672, 256, device=dev))  # RON-v5 v5_h_herm=672 -> automatic 32x32 fallback!
    p1d = torch.nn.Parameter(torch.randn(256, device=dev))
    opt = RGOANSOptimizer([p64, p32, p1d], lr=3e-3, ns_cadence=4)
    assert opt.defaults["block_size"] == 64 and opt.defaults["gram_source"] == "momentum"
    for _ in range(6):
        for p in (p64, p32, p1d):
            p.grad = torch.randn_like(p) * 0.1
        opt.step()
        for p in (p64, p32, p1d):
            assert torch.isfinite(p).all()
    blks = sorted({k[3] for k in opt._banks.keys()})
    assert blks == [32, 64], f"Expected hybrid [32, 64] banks, got {blks}"
    sd = opt.state_dict()
    assert len(sd["rgoa_ns_meta"]["banks"]) == 2
    opt2 = RGOANSOptimizer([p64, p32, p1d], lr=3e-3, ns_cadence=4)
    opt2.load_state_dict(sd)
    for p in (p64, p32, p1d):
        p.grad = torch.randn_like(p) * 0.1
    opt2.step()
    for p in (p64, p32, p1d):
        assert torch.isfinite(p).all()
    print(f"[PASS] test_rgoa_ns_v26_hybrid_64_32_and_checkpoint (banks={blks}, bpp={opt.memory_summary()['bytes_per_param']:.3f} B/p)")


if __name__ == "__main__":
    test_coupled_ns_inv_sqrt_accuracy_vs_eigh()
    test_rgoa_ns_optimizer_step_and_memory()
    test_rgoa_ns_v26_hybrid_64_32_and_checkpoint()
    print("ALL test_rgoa_ns.py PASSED!")
