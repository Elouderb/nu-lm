"""Unit test & microbenchmark for Fused Triton `s = -1` Shifted-Log Rank Transition & GLU (`OPT-59`, `OPT-62`)."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from ron.phi_q import PhiQRankTransition
from ron.triton_shifted_log_kernel import (
    _eager_shifted_log,
    fused_shifted_log,
    fused_shifted_log_glu,
)


def test_parity_and_speed() -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    B, T, H = 8, 256, 704

    # 1. Exact FP32 parity against FP64 eager reference (including small-q extreme & large positive/negative x!)
    g_ref = (torch.randn(B, T, H, device=device, dtype=torch.float64) * 5.0).requires_grad_(True)
    u_ref = torch.randn(B, T, H, device=device, dtype=torch.float64, requires_grad=True)
    # Include extreme negative logits (q ~ 0.01) and positive logits (q ~ 0.99)!
    q1l_ref = torch.linspace(-4.0, 4.0, H, device=device, dtype=torch.float64, requires_grad=True)
    rl_ref = torch.linspace(-3.5, 3.5, H, device=device, dtype=torch.float64, requires_grad=True)
    go64 = torch.randn(B, T, H, device=device, dtype=torch.float64)

    # Exact FP64 ground truth
    q1_64 = torch.sigmoid(q1l_ref) * 0.98 + 0.01
    r_64 = torch.sigmoid(rl_ref) * 0.98 + 0.01
    q2_64 = r_64 * q1_64
    z64 = q1_64 * g_ref
    y_neg64 = torch.log1p((r_64 * torch.expm1(z64.clamp(max=1.0))).clamp(min=-1.0 + 1e-12)) / q2_64
    y_pos64 = (z64.clamp(min=-1.0) + torch.log(r_64) + torch.log1p(((1.0 - r_64) / r_64) * torch.exp(-z64.clamp(min=-1.0)))) / q2_64
    y_ref64 = torch.where(z64 <= 0.0, y_neg64, y_pos64) * u_ref
    y_ref64.backward(go64)

    g_tri = g_ref.detach().float().requires_grad_(True)
    u_tri = u_ref.detach().float().requires_grad_(True)
    q1l_tri = q1l_ref.detach().float().requires_grad_(True)
    rl_tri = rl_ref.detach().float().requires_grad_(True)
    y_tri = fused_shifted_log_glu(g_tri, u_tri, q1l_tri, rl_tri)
    y_tri.backward(go64.float())

    fwd_err = (y_ref64.float() - y_tri).abs().max().item() / max(y_ref64.float().abs().max().item(), 1.0)
    dg_err = (g_ref.grad.float() - g_tri.grad).abs().max().item() / max(g_ref.grad.float().abs().max().item(), 1.0)
    du_err = (u_ref.grad.float() - u_tri.grad).abs().max().item() / max(u_ref.grad.float().abs().max().item(), 1.0)
    dq1_err = (q1l_ref.grad.float() - q1l_tri.grad).abs().max().item() / max(q1l_ref.grad.float().abs().max().item(), 1.0)
    dr_err = (rl_ref.grad.float() - rl_tri.grad).abs().max().item() / max(rl_ref.grad.float().abs().max().item(), 1.0)

    assert fwd_err < 1e-5, f"Fwd rel err too high: {fwd_err}"
    assert dg_err < 1e-5, f"dg rel err too high: {dg_err}"
    assert du_err < 1e-5, f"du rel err too high: {du_err}"
    assert dq1_err < 5e-5, f"dq1 rel err too high: {dq1_err}"
    assert dr_err < 5e-5, f"dr rel err too high: {dr_err}"

    # Standalone fused_shifted_log check
    x_s = torch.randn(B, T, H, device=device, dtype=torch.float32, requires_grad=True)
    x_s2 = x_s.detach().clone().requires_grad_(True)
    q1_s = torch.zeros(H, device=device, requires_grad=True)
    r_s = torch.zeros(H, device=device, requires_grad=True)
    q1_s2 = q1_s.detach().clone().requires_grad_(True)
    r_s2 = r_s.detach().clone().requires_grad_(True)
    go32 = torch.randn_like(x_s)
    _eager_shifted_log(x_s, q1_s, r_s).backward(go32)
    fused_shifted_log(x_s2, q1_s2, r_s2).backward(go32)
    assert (x_s.grad - x_s2.grad).abs().max().item() < 1e-5

    # 2. BF16 speed shootout: 3-Halley s=1 PhiQRankTransition vs eager s=-1 vs Fused Triton s=-1 vs SwiGLU!
    g_bf = torch.randn(B, T, H, device=device, dtype=torch.bfloat16, requires_grad=True)
    u_bf = torch.randn(B, T, H, device=device, dtype=torch.bfloat16, requires_grad=True)
    go_bf = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
    q1_bf = torch.zeros(H, device=device, dtype=torch.float32, requires_grad=True)
    r_bf = torch.zeros(H, device=device, dtype=torch.float32, requires_grad=True)
    phiq_s1 = PhiQRankTransition(H, init_q_in=0.65, init_q_out=0.35).to(device)

    def _bench(fn, n_iters=100):
        for _ in range(10):
            g_bf.grad = u_bf.grad = q1_bf.grad = r_bf.grad = None
            out = fn()
            out.backward(go_bf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            g_bf.grad = u_bf.grad = q1_bf.grad = r_bf.grad = None
            out = fn()
            out.backward(go_bf)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / n_iters

    t_s1 = _bench(lambda: phiq_s1(g_bf) * u_bf)
    t_eager_sm1 = _bench(lambda: _eager_shifted_log(g_bf, q1_bf, r_bf) * u_bf)
    t_fused_sm1 = _bench(lambda: fused_shifted_log_glu(g_bf, u_bf, q1_bf, r_bf))
    t_swi = _bench(lambda: F.silu(g_bf) * u_bf)

    print(
        f"[PASS] Fused s=-1 ShiftedLog-GLU | fwd={fwd_err:.2e} dg={dg_err:.2e} du={du_err:.2e} dq1_rel={dq1_err:.2e} dr_rel={dr_err:.2e}\n"
        f"       Speed (B=8,T=256,H=704 BF16 fwd+bwd): s=1_PhiQ={t_s1:.3f}ms | eager_s-1={t_eager_sm1:.3f}ms | "
        f"FUSED_s-1={t_fused_sm1:.3f}ms ({t_s1/t_fused_sm1:.2f}x vs s=1, {t_eager_sm1/t_fused_sm1:.2f}x vs eager!) | SwiGLU={t_swi:.3f}ms"
    )


if __name__ == "__main__":
    test_parity_and_speed()
