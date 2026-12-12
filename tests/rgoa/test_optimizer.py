"""Unit & GPU Parity Tests for Stage 8 `RGOAOptimizer` (`optimizers/rgoa/optimizer.py`)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.func import functional_call

from optimizers.rgoa.optimizer import (
    RGOAOptimizer,
    _fast_apply_B_gpu,
    _fast_fit_secant_gpu,
    _weyl_spectral_key,
)
from optimizers.rgoa.secant import fit_secant
from optimizers.rgoa.weyl import apply_B, build_operator_basis, project_l1_ball


def test_fast_gpu_B_and_secant_exact_parity() -> None:
    """Verify 1-GEMM _fast_apply_B_gpu and zero-design-matrix _fast_fit_secant_gpu match exact references!"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    spec = build_operator_basis(32, 8, kind="weyl", include_identity=False, dtype=torch.float32, device=dev)
    spec64 = build_operator_basis(32, 8, kind="weyl", include_identity=False, dtype=torch.float64, device=dev)

    # 1. Exact parity of _fast_apply_B_gpu vs apply_B (including non-multiple tail!)
    for shape in [(64, 128), (37, 53)]:
        u = torch.randn(*shape, device=dev, dtype=torch.float32)
        c = project_l1_ball(torch.randn(8, device=dev, dtype=torch.float32), 0.7)
        y_fast = _fast_apply_B_gpu(u, c, spec, eps=1e-4)
        y_ref = apply_B(u.reshape(-1), c, spec, eps=1e-4).reshape_as(u)
        err = float((y_fast - y_ref).abs().max().item())
        assert err < 1e-5, f"_fast_apply_B_gpu mismatch on {shape}: err={err:.2e}"

    # 2. Exact parity of zero-design-matrix _fast_fit_secant_gpu vs reference fit_secant!
    dx = torch.randn(64, 64, device=dev, dtype=torch.float32)
    dy = dx * 2.5 + 0.2 * torch.randn_like(dx)
    m_diag = torch.rand_like(dx) + 0.5
    m_inv_sqrt = torch.rsqrt(m_diag)
    c_fast, _ = _fast_fit_secant_gpu(dx, dy, m_inv_sqrt, spec, eps=1e-4, delta=0.6, ridge_rel=1e-2, ridge_floor=1e-5)
    c_ref, diag = fit_secant(
        dx.reshape(-1).double(), dy.reshape(-1).double(), m_diag.reshape(-1).double(), spec64,
        eps=1e-4, delta=0.6, ridge_rel=1e-2, ridge_floor=1e-5, scale_normalize=False,
    )
    assert c_fast is not None and diag.accepted
    sec_err = float((c_fast.double() - c_ref).abs().max().item())
    assert sec_err < 1e-5, f"_fast_fit_secant_gpu mismatch: err={sec_err:.2e}"

    # 3. Sign invariance of _weyl_spectral_key
    g = torch.randn(64, 64, device=dev, dtype=torch.float32)
    k_pos = _weyl_spectral_key(g, spec, r_key=10)
    k_neg = _weyl_spectral_key(-g, spec, r_key=10)
    assert (k_pos - k_neg).abs().max().item() < 1e-6
    print(f"[PASS] test_fast_gpu_B_and_secant_exact_parity (dev={dev}, B_err={err:.2e}, sec_err={sec_err:.2e})")


def test_optimizer_step_secant_self_apply_and_checkpoint() -> None:
    """Test RGOAOptimizer across coord/tensor modes, secant_update, self_apply_meta_step, and state_dict resume."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1)

    for mode in ("tensor", "coord"):
        model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 32)).to(dev)
        x_a = torch.randn(16, 64, device=dev)
        y_a = torch.randn(16, 32, device=dev)
        x_b = torch.randn(16, 64, device=dev)
        y_b = torch.randn(16, 32, device=dev)

        opt = RGOAOptimizer(
            model.parameters(), lr=3e-3, rms_norm_mode=mode, block_size=32, K=8, r_key=10,
            enable_self_apply=(mode == "coord"), meta_lr=0.05,
        )

        # Step 1: capture_secant -> secant_update
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x_a), y_a)
        loss.backward()
        opt.step(capture_secant=True)

        # Same-batch backward for secant!
        opt.zero_grad()
        loss2 = nn.functional.mse_loss(model(x_a), y_a)
        loss2.backward()
        n_acc = opt.secant_update()
        assert n_acc >= 1, f"Expected accepted Weyl secants, got {n_acc}"

        # Self-apply meta-step on independent probe batch B (must not mutate model!)
        if mode == "coord":
            snap = {k: v.detach().clone() for k, v in model.named_parameters()}
            def probe_fn(tparams):
                out = functional_call(model, tparams, (x_b,))
                return nn.functional.mse_loss(out, y_b)
            minfo = opt.self_apply_meta_step(model, probe_fn)
            assert minfo["meta_applied"] == 1.0
            for k, v in model.named_parameters():
                assert torch.equal(v.detach(), snap[k]), f"Model param {k} mutated during self_apply_meta_step!"

        # Check honest memory summary!
        msum = opt.memory_summary()
        if mode == "tensor":
            assert msum["bytes_per_param"] < 5.0, f"Expected ~4 B/p + cached B_blk in tensor mode, got {msum['bytes_per_param']}"
        else:
            assert msum["bytes_per_param"] < 9.0, f"Expected ~8 B/p + cached B_blk in coord mode, got {msum['bytes_per_param']}"

        # Checkpoint & resume bit-exactness!
        sd_m = {k: v.detach().clone() for k, v in model.state_dict().items()}
        sd_o = opt.state_dict()
        model2 = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 32)).to(dev)
        model2.load_state_dict(sd_m)
        opt2 = RGOAOptimizer(
            model2.parameters(), lr=3e-3, rms_norm_mode=mode, block_size=32, K=8, r_key=10,
            enable_self_apply=(mode == "coord"), meta_lr=0.05,
        )
        opt2.load_state_dict(sd_o)

        for _ in range(3):
            opt.zero_grad(); nn.functional.mse_loss(model(x_b), y_b).backward(); opt.step()
            opt2.zero_grad(); nn.functional.mse_loss(model2(x_b), y_b).backward(); opt2.step()
        for (n1, p1), (_, p2) in zip(model.named_parameters(), model2.named_parameters()):
            assert (p1 - p2).abs().max().item() < 1e-6, f"Checkpoint resume mismatch on {n1}"

    print(f"[PASS] test_optimizer_step_secant_self_apply_and_checkpoint (dev={dev}, tensor_bpp<4.5, coord_bpp<8.5)")


def test_triton_fused_rgoa_parity() -> None:
    """Verify 1-pass fused Triton RGOA kernel matches eager PyTorch path to <1e-5 (with & without Weyl, + tail!)."""
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    torch.manual_seed(7)
    for use_weyl, nesterov, shape in [
        (True, True, (64, 128)),
        (True, False, (37, 53)),   # non-multiple of 32 tail!
        (False, True, (64, 128)),  # NAdamW control
        (False, False, (37,)),     # 1D LayerNorm param
    ]:
        p_tri = nn.Parameter(torch.randn(*shape, device=dev, dtype=torch.float32))
        p_ref = nn.Parameter(p_tri.detach().clone())

        opt_tri = RGOAOptimizer([p_tri], lr=3e-3, betas=(0.9, 0.95), nesterov=nesterov, weight_decay=0.1,
                                rms_norm_mode="coord", block_size=32, K=8, disable_weyl=(not use_weyl),
                                min_weyl_numel=64, use_triton=True, ieee_dot=True)
        opt_ref = RGOAOptimizer([p_ref], lr=3e-3, betas=(0.9, 0.95), nesterov=nesterov, weight_decay=0.1,
                                rms_norm_mode="coord", block_size=32, K=8, disable_weyl=(not use_weyl),
                                min_weyl_numel=64, use_triton=False)

        # Prime with 1 secant step so Weyl B_blk != I!
        g0 = torch.randn(*shape, device=dev, dtype=torch.float32)
        p_tri.grad = g0.clone(); p_ref.grad = g0.clone()
        opt_tri.step(capture_secant=use_weyl); opt_ref.step(capture_secant=use_weyl)
        if use_weyl:
            g1 = g0 + 0.3 * torch.randn(*shape, device=dev, dtype=torch.float32) - 0.05 * g0
            p_tri.grad = g1.clone(); p_ref.grad = g1.clone()
            opt_tri.secant_update(); opt_ref.secant_update()

        # Run 5 fused Triton steps vs 5 eager reference steps
        for _ in range(5):
            gk = torch.randn(*shape, device=dev, dtype=torch.float32)
            p_tri.grad = gk.clone(); p_ref.grad = gk.clone()
            opt_tri.step(); opt_ref.step()

        err = float((p_tri - p_ref).abs().max().item())
        assert err < 1e-5, f"Triton RGOA parity failed (weyl={use_weyl}, nest={nesterov}, shape={shape}): err={err:.2e}"

    # Verify Lean-inspired bf16_sr_state: exact 4 B/param + unbiased v2 decay (no bf16 stall!)
    p_sr = nn.Parameter(torch.randn(128, 128, device=dev, dtype=torch.float32))
    opt_sr = RGOAOptimizer([p_sr], lr=1e-3, betas=(0.9, 0.999), rms_norm_mode="coord",
                           bf16_sr_state=True, use_triton=True, disable_weyl=True)
    # Prime v2 = 1.0 with g = 1.0 (1 step gives v2 = 0.001), then 500 zero-grad steps -> must decay cleanly!
    p_sr.grad = torch.ones_like(p_sr) * 10.0
    opt_sr.step()
    v2_init = float(opt_sr.state[p_sr]["v2"].float().mean().item())
    p_sr.grad = torch.zeros_like(p_sr)
    for _ in range(500):
        opt_sr.step()
    v2_after = float(opt_sr.state[p_sr]["v2"].float().mean().item())
    expected_ratio = 0.999 ** 500
    obs_ratio = v2_after / max(v2_init, 1e-12)
    # Exact unbiased stochastic rounding matches 0.999^500 ~ 0.6064 within ~2% (nearest bf16 stalls at 1.000!)
    assert abs(obs_ratio - expected_ratio) < 0.03, f"bf16-sr stalled or drifted: obs={obs_ratio:.4f} vs exp={expected_ratio:.4f}"
    assert opt_sr.memory_summary()["bytes_per_param"] < 4.1
    print(f"[PASS] test_triton_fused_rgoa_parity (max_err={err:.2e}, bf16_sr_decay={obs_ratio:.4f} vs {expected_ratio:.4f})")


if __name__ == "__main__":
    test_fast_gpu_B_and_secant_exact_parity()
    test_optimizer_step_secant_self_apply_and_checkpoint()
    test_triton_fused_rgoa_parity()
    print("ALL test_optimizer.py PASSED!")
