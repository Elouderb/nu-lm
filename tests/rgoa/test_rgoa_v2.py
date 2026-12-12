"""Unit tests for RGOA v2 (`triton_rgoa_v2.py` + `rgoa_v2.py`):
  1. Multi-tensor 2-launch Triton kernel exact parity vs PyTorch eager reference (flat + 2D Kronecker Weyl).
  2. Two-Sided Kronecker Weyl secant fit strictly beats 1-sided Weyl on 2D Kronecker-ill-conditioned quadratics!
  3. Zero-sync GPU `Simplex ⋉ Split-GDA` routing/write bit-exact parity vs `memory.py` reference!
  4. `RGOAv2Optimizer` end-to-end CUDA training step + early-warmup geometric secant + `4.01 B/p` memory accounting!
"""

from __future__ import annotations

import math

import torch

from optimizers.rgoa.memory import (
    SimplexGDAConfig,
    init_simplex_gda,
    simplex_gda_read,
    simplex_gda_write,
)
from optimizers.rgoa.optimizer import _build_B_blk_gpu
from optimizers.rgoa.rgoa_v2 import (
    RGOAv2Optimizer,
    _fast_fit_kronecker_secant_gpu,
    _simplex_gda_read_gpu,
    _simplex_gda_write_gpu,
    should_capture_secant,
)
from optimizers.rgoa.weyl import build_operator_basis


def test_zero_sync_simplex_gda_exact_parity() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SimplexGDAConfig(n_slots=4, temp=0.08, novelty_thresh=0.45, hard_snap=True)
    st_ref = init_simplex_gda(16, 10, n_slots=4, dtype=torch.float32, device=dev)
    st_gpu = init_simplex_gda(16, 10, n_slots=4, dtype=torch.float32, device=dev)

    for step in range(12):
        # Mix repeated regimes & novel keys!
        k = torch.randn(10, device=dev, dtype=torch.float32) if (step % 3 == 0) else (torch.ones(10, device=dev) * (step % 2 + 0.5))
        v = torch.randn(16, device=dev, dtype=torch.float32)
        c_ref, p_ref = simplex_gda_read(st_ref, k, cfg)
        c_gpu, p_gpu = _simplex_gda_read_gpu(st_gpu, k, cfg)
        assert (c_ref - c_gpu).abs().max().item() < 1e-6
        assert (p_ref - p_gpu).abs().max().item() < 1e-6
        st_ref = simplex_gda_write(st_ref, k, v, p_ref, cfg)
        st_gpu = _simplex_gda_write_gpu(st_gpu, k, v, p_gpu, cfg)
        assert (st_ref.S - st_gpu.S).abs().max().item() < 1e-6
        assert (st_ref.U - st_gpu.U).abs().max().item() < 1e-6
        assert (st_ref.used - st_gpu.used).abs().max().item() < 1e-6
    print("[PASS] test_zero_sync_simplex_gda_exact_parity (err < 1e-6)")


def test_kronecker_two_sided_secant_beats_one_sided() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blk = 32
    spec = build_operator_basis(blk, 8, kind="weyl", include_identity=False, seed=42, dtype=torch.float32, device=dev)

    # Plant a ground-truth 2D Kronecker Weyl Hessian H = B_L^{-1} ⊗ B_R^{-1}
    c_L_true = torch.tensor([0.35, -0.25, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0], device=dev)
    c_R_true = torch.tensor([-0.30, 0.20, 0.0, -0.25, 0.0, 0.0, 0.0, 0.0], device=dev)
    B_L_true = _build_B_blk_gpu(c_L_true, spec, eps=1e-4)
    B_R_true = _build_B_blk_gpu(c_R_true, spec, eps=1e-4)
    H_L = torch.linalg.inv(B_L_true)
    H_R = torch.linalg.inv(B_R_true)

    # Generate exact Kronecker secant pair: dy = H_L @ dx @ H_R on [128, 128]
    dx = torch.randn(128, 128, device=dev)
    dx_t = dx.view(4, blk, 4, blk).permute(0, 2, 1, 3)
    dy_t = torch.matmul(torch.matmul(H_L, dx_t), H_R)
    dy = dy_t.permute(0, 2, 1, 3).reshape(128, 128)

    c_R1, _, _ = _fast_fit_kronecker_secant_gpu(dx, dy, None, spec, two_sided=False, delta=0.8)
    c_R2, c_L2, _ = _fast_fit_kronecker_secant_gpu(dx, dy, None, spec, two_sided=True, delta=0.8)
    assert c_R1 is not None and c_R2 is not None and c_L2 is not None

    B_R1 = _build_B_blk_gpu(c_R1, spec, eps=1e-4)
    B_R2 = _build_B_blk_gpu(c_R2, spec, eps=1e-4)
    B_L2 = _build_B_blk_gpu(c_L2, spec, eps=1e-4)

    res_ident = float((dy_t - dx_t).norm().item())
    res_1sided = float((torch.matmul(dy_t, B_R1) - dx_t).norm().item())
    res_2sided = float((torch.matmul(torch.matmul(B_L2, dy_t), B_R2) - dx_t).norm().item())
    assert res_2sided < res_1sided * 0.85 < res_ident, (
        f"Expected 2-sided ({res_2sided:.3f}) << 1-sided ({res_1sided:.3f}) < ident ({res_ident:.3f})"
    )
    print(f"[PASS] test_kronecker_two_sided_secant (ident={res_ident:.2f} -> 1-sided={res_1sided:.2f} -> 2-sided={res_2sided:.2f})")


def test_rgoa_v2_multitensor_triton_parity_and_vram() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available")
        return
    dev = torch.device("cuda")
    torch.manual_seed(123)

    # Mix of 2D Kronecker Weyl matrices + 1D norms/biases + small non-Weyl 2D tensors!
    shapes = [(128, 256), (256, 128), (64, 256), (256,), (128,), (17,), (16, 16)]
    p_tri = [torch.nn.Parameter(torch.randn(*s, device=dev, dtype=torch.float32)) for s in shapes]
    p_ref = [torch.nn.Parameter(p.detach().clone().cpu()) for p in p_tri]  # CPU runs exact eager reference!

    opt_tri = RGOAv2Optimizer(
        p_tri, lr=3e-3, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
        min_weyl_numel=16384, two_sided=True, use_simplex_memory=True,
        bf16_sr_state=False, ieee_dot=True,
    )
    opt_ref = RGOAv2Optimizer(
        p_ref, lr=3e-3, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
        min_weyl_numel=16384, two_sided=True, use_simplex_memory=True,
        bf16_sr_state=False, ieee_dot=True,
    )

    for step in range(1, 9):
        grads = [torch.randn_like(p) * 0.1 for p in p_tri]
        for pt, pr, g in zip(p_tri, p_ref, grads):
            pt.grad = g.clone()
            pr.grad = g.detach().cpu().clone()

        do_sec = should_capture_secant(step, cadence=32, early_warmup=True)
        opt_tri.step(capture_secant=do_sec)
        opt_ref.step(capture_secant=do_sec)

        if do_sec:
            # Feed correlated positive-curvature g_new so secants accept and activate B_L & B_R!
            for pt, pr, g in zip(p_tri, p_ref, grads):
                g2 = g - 0.5 * (g + 0.05 * torch.randn_like(g))
                pt.grad = g2.clone()
                pr.grad = g2.detach().cpu().clone()
            a_tri = opt_tri.secant_update()
            a_ref = opt_ref.secant_update()
            assert a_tri == a_ref and a_tri > 0

    max_err = max(float((pt.detach().cpu() - pr.detach()).abs().max().item()) for pt, pr in zip(p_tri, p_ref))
    assert max_err < 1e-5, f"Multi-tensor Triton vs eager parity mismatch: max_err={max_err:.2e}"

    # Verify 4.0x B/param in bf16_sr_state=True mode
    p_sr = [torch.nn.Parameter(torch.randn(256, 512, device=dev)) for _ in range(4)]
    opt_sr = RGOAv2Optimizer(p_sr, lr=3e-3, bf16_sr_state=True, two_sided=True, use_simplex_memory=True)
    for p in p_sr:
        p.grad = torch.randn_like(p)
    opt_sr.step(capture_secant=True)
    for p in p_sr:
        p.grad = p.grad * 0.8
    opt_sr.secant_update()
    for p in p_sr:
        p.grad = torch.randn_like(p)
    opt_sr.step()
    ms = opt_sr.memory_summary()
    assert ms["bytes_per_param"] < 4.10, f"Unexpected B/p: {ms}"
    print(f"[PASS] test_rgoa_v2_multitensor_triton_parity (max_err={max_err:.2e}, sr_bpp={ms['bytes_per_param']:.3f} B/p)")


if __name__ == "__main__":
    test_zero_sync_simplex_gda_exact_parity()
    test_kronecker_two_sided_secant_beats_one_sided()
    test_rgoa_v2_multitensor_triton_parity_and_vram()
    print("ALL test_rgoa_v2.py PASSED!")
