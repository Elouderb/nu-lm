"""Benchmark CUDA Graphs + Batch-16 + Fused Triton on ron_wide_deep (RTX 3070)."""

import time
import torch

from ron.model import RONModel
from train import get_preset


def bench_config(label: str, batch_size: int, grad_accum: int, use_cudagraph: bool, preset: str = "ron_wide_deep"):
    torch.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = get_preset(preset, seq_len=256, d_model=384, n_layers=6, n_heads=6, bpw=0.25)
    model = RONModel(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)

    static_x = torch.randint(0, cfg.vocab_size, (batch_size, 256), device="cuda")
    static_y = torch.randint(0, cfg.vocab_size, (batch_size, 256), device="cuda")
    scale = 1.0 / grad_accum

    def fwd_bwd():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, stats = model(static_x, static_y, sync_stats=False)
            loss = loss * scale
        loss.backward()
        return stats["ce_tensor"]

    if use_cudagraph:
        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                fwd_bwd()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # Capture fwd+bwd graph (supports arbitrary grad_accum AND dynamic LR!)
        g = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(g):
            static_ce = fwd_bwd()

        def step_fn():
            opt.zero_grad(set_to_none=False)
            for _ in range(grad_accum):
                static_x.copy_(static_x)  # simulates batch copy
                static_y.copy_(static_y)
                g.replay()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    else:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                fwd_bwd()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()

        def step_fn():
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                fwd_bwd()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    # Measure
    for _ in range(3):
        step_fn()
    torch.cuda.synchronize()
    iters = 15
    t0 = time.perf_counter()
    for _ in range(iters):
        step_fn()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    tok_per_step = batch_size * grad_accum * 256
    tok_s = tok_per_step / (dt_ms / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"[{label:<34s}] step={dt_ms:6.2f} ms | {tok_s:7.0f} tok/s | vram={peak_mb:5.0f} MB")
    return dt_ms, tok_s, peak_mb


def bench_full_graph(label: str, batch_size: int, preset: str = "ron_wide_deep"):
    """Capture ENTIRE step (zero_grad + fwd + bwd + clip + fused AdamW) into ONE CUDA Graph!"""
    torch.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = get_preset(preset, seq_len=256, d_model=384, n_layers=6, n_heads=6, bpw=0.25)
    model = RONModel(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(1e-3, device="cuda"), betas=(0.9, 0.95), fused=True, capturable=True)

    static_x = torch.randint(0, cfg.vocab_size, (batch_size, 256), device="cuda")
    static_y = torch.randint(0, cfg.vocab_size, (batch_size, 256), device="cuda")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, stats = model(static_x, static_y, sync_stats=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        opt.zero_grad(set_to_none=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, stats = model(static_x, static_y, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    tok_s = (batch_size * 256) / (dt_ms / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"[{label:<34s}] step={dt_ms:6.2f} ms | {tok_s:7.0f} tok/s | vram={peak_mb:5.0f} MB")
    return dt_ms, tok_s, peak_mb


if __name__ == "__main__":
    print("=== ron_wide_deep (8L, d=384, h=2048, 4096 tok/step) ===")
    bench_config("1. Triton Eager (b=8, ga=2)", batch_size=8, grad_accum=2, use_cudagraph=False)
    bench_config("2. Triton Eager (b=16, ga=1)", batch_size=16, grad_accum=1, use_cudagraph=False)
    bench_config("3. Triton + Graph FwdBwd (b=8x2)", batch_size=8, grad_accum=2, use_cudagraph=True)
    bench_config("4. Triton + Graph FwdBwd (b=16x1)", batch_size=16, grad_accum=1, use_cudagraph=True)
    bench_full_graph("5. Triton + FULL Graph (b=16x1)", batch_size=16)

    print("\n=== ron_wide_10L (10L, d=384, h=2048, 4096 tok/step) ===")
    bench_config("1. Triton Eager (b=16, ga=1)", batch_size=16, grad_accum=1, use_cudagraph=False, preset="ron_wide_10L")
    bench_full_graph("2. Triton + FULL Graph (b=16x1)", batch_size=16, preset="ron_wide_10L")
