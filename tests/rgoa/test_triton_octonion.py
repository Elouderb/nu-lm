"""Unit test + microbenchmark for Fused 1-Launch Triton Hurwitz Octonion-SwiGLU (`q = 1.0`)."""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from ron.octonion_pencil import octonion_pencil_mul
from ron.triton_octonion_kernel import fused_octonion_swiglu


def test_parity_and_speed() -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)

    # 1. FP32 exact forward + backward parity
    B, T, H = 8, 256, 704
    gu_ref = torch.randn(B, T, 2 * H, device=device, dtype=torch.float32, requires_grad=True)
    gu_tri = gu_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(B, T, H, device=device, dtype=torch.float32)

    g, u = gu_ref.chunk(2, dim=-1)
    y_ref = octonion_pencil_mul(F.silu(g).view(B, T, H // 8, 8), u.view(B, T, H // 8, 8), 1.0).reshape(B, T, H) * (1.0 / math.sqrt(8.0))
    y_ref.backward(grad_out)

    y_tri = fused_octonion_swiglu(gu_tri)
    y_tri.backward(grad_out)

    fwd_err = (y_ref - y_tri).abs().max().item()
    bwd_err = (gu_ref.grad - gu_tri.grad).abs().max().item()
    assert fwd_err < 1e-5, f"Fwd mismatch: {fwd_err}"
    assert bwd_err < 1e-5, f"Bwd mismatch: {bwd_err}"

    # 2. BF16 speed comparison vs eager PyTorch Octonion AND elementwise SwiGLU!
    gu_bf = torch.randn(B, T, 2 * H, device=device, dtype=torch.bfloat16, requires_grad=True)
    go_bf = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)

    def _bench(fn, n_iters=100):
        for _ in range(10):
            gu_bf.grad = None
            out = fn(gu_bf)
            out.backward(go_bf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            gu_bf.grad = None
            out = fn(gu_bf)
            out.backward(go_bf)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / n_iters

    def eager_oct(x):
        g, u = x.chunk(2, dim=-1)
        return octonion_pencil_mul(F.silu(g).view(B, T, H // 8, 8), u.view(B, T, H // 8, 8), 1.0).reshape(B, T, H) * (1.0 / math.sqrt(8.0))

    def std_swiglu(x):
        g, u = x.chunk(2, dim=-1)
        return F.silu(g) * u

    t_eager = _bench(eager_oct)
    t_tri = _bench(fused_octonion_swiglu)
    t_swi = _bench(std_swiglu)
    print(
        f"[PASS] Fused Octonion-SwiGLU | fwd_err={fwd_err:.2e} bwd_err={bwd_err:.2e} | "
        f"eager={t_eager:.3f}ms  fused_oct={t_tri:.3f}ms ({t_eager/t_tri:.2f}x faster!)  std_swiglu={t_swi:.3f}ms ({t_swi/t_tri:.2f}x vs swiglu)"
    )


if __name__ == "__main__":
    test_parity_and_speed()
