"""End-to-end speed & component breakdown benchmark for Triton-accelerated RON."""

import time
import torch

import ron.phi_q as phiq_mod
import ron.operators as op_mod
from ron.model import RONModel
from train import get_preset


def profile_model(label: str, use_triton: bool, use_compile: bool, preset: str = "ron_wide_deep"):
    phiq_mod.HAS_TRITON = use_triton
    op_mod.HAS_TRITON = use_triton
    # Also toggle inside triton_kernels.can_use_triton_phiq_inv
    import ron.triton_kernels as tk
    tk.HAS_TRITON = use_triton

    torch.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = get_preset(preset, seq_len=256, d_model=384, n_layers=6, n_heads=6, bpw=0.25)
    raw = RONModel(cfg).cuda()
    summary = raw.honest_summary()
    model = torch.compile(raw) if use_compile else raw

    opt = torch.optim.AdamW(raw.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=True)
    x = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")

    def step_fn():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()

    # Warmup (includes compile if enabled)
    t_warm0 = time.perf_counter()
    for _ in range(5):
        step_fn()
    torch.cuda.synchronize()
    warm_s = time.perf_counter() - t_warm0

    iters = 20
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step_fn()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    tok_s = (8 * 256) / (dt_ms / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(
        f"[{label:<28s}] step={dt_ms:6.2f} ms | {tok_s:7.0f} tok/s | "
        f"vram={peak_mb:5.0f} MB | warmup={warm_s:5.1f}s | dep={summary['deployed_mb']:.2f}MB"
    )
    return dt_ms, tok_s, peak_mb


def component_breakdown(preset: str = "ron_wide_deep"):
    import ron.triton_kernels as tk
    phiq_mod.HAS_TRITON = True
    op_mod.HAS_TRITON = True
    tk.HAS_TRITON = True

    cfg = get_preset(preset, seq_len=256, d_model=384, n_layers=6, n_heads=6, bpw=0.25)
    model = RONModel(cfg).cuda()
    x = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (8, 256), device="cuda")

    # Warmup
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            _, loss, _ = model(x, y)
            loss.backward()
            model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    # Forward-only module timing
    timings = {}
    hooks = []

    def make_hooks(name):
        ev = {}
        def pre(m, inp):
            e0 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ev["start"] = e0
        def post(m, inp, out):
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
            timings.setdefault(name, []).append((ev["start"], e1))
        return pre, post

    for idx, blk in enumerate(model.blocks):
        pre, post = make_hooks("ffn_phiq_lut")
        hooks.append(blk.ffn.register_forward_pre_hook(pre))
        hooks.append(blk.ffn.register_forward_hook(post))
        m = blk.mixer
        for attr in ("kda", "csa", "mamba3", "dsa"):
            if hasattr(m, attr):
                p1, p2 = make_hooks(attr)
                hooks.append(getattr(m, attr).register_forward_pre_hook(p1))
                hooks.append(getattr(m, attr).register_forward_hook(p2))
    if model.engram_store is not None:
        p1, p2 = make_hooks("engram_store")
        hooks.append(model.engram_store.register_forward_pre_hook(p1))
        hooks.append(model.engram_store.register_forward_hook(p2))

    iters = 10
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(iters):
            model(x)
    torch.cuda.synchronize()

    for h in hooks:
        h.remove()

    print("\n--- Forward Component Breakdown (Triton Eager, ms/fwd, b=8, seq=256) ---")
    total = 0.0
    rows = []
    for k, evs in timings.items():
        ms = sum(e0.elapsed_time(e1) for e0, e1 in evs) / iters
        total += ms
        rows.append((ms, k))
    for ms, k in sorted(rows, reverse=True):
        print(f"  {k:<18s}: {ms:6.2f} ms ({100.0 * ms / max(total, 1e-6):4.1f}%)")
    print(f"  {'sum_tracked':<18s}: {total:6.2f} ms")


if __name__ == "__main__":
    print("=== Benchmarking ron_wide_deep (8L, d=384, h=2048, b=8, seq=256) ===")
    t_eager, _, _ = profile_model("1. Eager PyTorch (baseline)", use_triton=False, use_compile=False)
    t_tri, _, _ = profile_model("2. Fused Triton (eager)", use_triton=True, use_compile=False)
    print(f"  -> Fused Triton speedup vs Eager: {t_eager / t_tri:.2f}x")
    component_breakdown()

    print("\nTesting torch.compile + Fused Triton...")
    try:
        t_comp, _, _ = profile_model("3. Fused Triton + compile", use_triton=True, use_compile=True)
        print(f"  -> Fused Triton + compile speedup vs Eager: {t_eager / t_comp:.2f}x")
    except Exception as e:
        print(f"  [compile failed]: {type(e).__name__}: {e}")
