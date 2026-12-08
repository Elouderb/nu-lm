"""Verify exact gradient + optimizer equivalence of CUDA-Graphed Triton RON."""

import time
import torch

from ron.model import RONModel
from train import get_preset


def test_cudagraph_grad_equivalence(preset: str = "ron_wide_deep"):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = get_preset(preset, seq_len=256, d_model=384, n_layers=6, n_heads=6, bpw=0.25)

    torch.manual_seed(123)
    m_ref = RONModel(cfg).cuda()
    torch.manual_seed(123)
    m_cg = RONModel(cfg).cuda()

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)
    opt_cg = torch.optim.AdamW(m_cg.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)

    # Two DISTINCT microbatches to verify grad_accum=2 accumulates rather than overwrites!
    torch.manual_seed(999)
    x0 = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")
    y0 = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")
    x1 = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")
    y1 = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")

    # 1. Warmup + capture CUDA Graph on m_cg BEFORE mutating weights (use throwaway dummy grads)
    static_x = torch.empty_like(x0)
    static_y = torch.empty_like(y0)
    scale = 0.5

    # Warmup on side stream (only allocates grads & warms cuBLAS/Triton; DO NOT step opt!)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            opt_cg.zero_grad(set_to_none=False)
            static_x.copy_(x0)
            static_y.copy_(y0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, stats = m_cg(static_x, static_y, sync_stats=False)
                (loss * scale).backward()
            del loss, stats
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Capture fwd+bwd graph cleanly
    g = torch.cuda.CUDAGraph()
    opt_cg.zero_grad(set_to_none=False)
    with torch.cuda.graph(g):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss_g, stats_g = m_cg(static_x, static_y, sync_stats=False)
            (loss_g * scale).backward()
    static_ce = stats_g["ce_tensor"]
    torch.cuda.synchronize()

    # 2. Run 2 full training steps (each with grad_accum=2 over DISTINCT x0/x1) on both models
    for step in range(2):
        # Reference eager step
        opt_ref.zero_grad(set_to_none=True)
        ce_ref = 0.0
        for xb, yb in [(x0, y0), (x1, y1)]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, stats = m_ref(xb, yb, sync_stats=True)
                (loss * scale).backward()
            ce_ref += stats["ce_loss"] * scale
        torch.nn.utils.clip_grad_norm_(m_ref.parameters(), 1.0)
        opt_ref.step()

        # CUDA-Graphed step
        opt_cg.zero_grad(set_to_none=False)
        ce_cg = 0.0
        for xb, yb in [(x0, y0), (x1, y1)]:
            static_x.copy_(xb)
            static_y.copy_(yb)
            g.replay()
            ce_cg += float(static_ce.item()) * scale
        torch.nn.utils.clip_grad_norm_(m_cg.parameters(), 1.0)
        opt_cg.step()

        max_p_diff = max(
            (p1 - p2).abs().max().item()
            for p1, p2 in zip(m_ref.parameters(), m_cg.parameters())
        )
        print(
            f"[{preset} step {step+1}] ce_ref={ce_ref:.6f}  ce_cg={ce_cg:.6f}  "
            f"|d_ce|={abs(ce_ref - ce_cg):.2e}  max_weight_diff={max_p_diff:.2e}"
        )
        assert abs(ce_ref - ce_cg) < 5e-3, f"CE mismatch: {ce_ref} vs {ce_cg}"
        assert max_p_diff < 5e-3, f"Weight mismatch: {max_p_diff}"

    # 3. Also benchmark steady-state throughput for this preset!
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        opt_cg.zero_grad(set_to_none=False)
        for _ in range(2):
            static_x.copy_(x0)
            static_y.copy_(y0)
            g.replay()
        torch.nn.utils.clip_grad_norm_(m_cg.parameters(), 1.0)
        opt_cg.step()
    torch.cuda.synchronize()
    iters = 15
    t0 = time.perf_counter()
    for _ in range(iters):
        opt_cg.zero_grad(set_to_none=False)
        for _ in range(2):
            static_x.copy_(x0)
            static_y.copy_(y0)
            g.replay()
        torch.nn.utils.clip_grad_norm_(m_cg.parameters(), 1.0)
        opt_cg.step()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    tok_s = 4096.0 / (dt_ms / 1000.0)
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"  -> [{preset} b=8x2 CUDA Graph] step={dt_ms:.2f} ms | {tok_s:.0f} tok/s | vram={vram_mb:.0f} MB")


if __name__ == "__main__":
    test_cudagraph_grad_equivalence("ron_wide_deep")
    test_cudagraph_grad_equivalence("ron_wide_10L")
    print("\nCUDA GRAPH EQUIVALENCE PASSED!")
