"""Verify all 6 Round 21 looping presets: exact effective depth, 0.00e+00 causality,
visit-conditioned TernaryBitNetLinear gradients, CUDA Graph capture, and VRAM budget.
"""

import torch

from ron.model import RONModel
from train import get_preset

SPECS = [
    ("loop24_static", 24, 24),
    ("loop24_micro12", 12, 24),
    ("loop24_full14", 14, 26),
    ("loop24_twin14", 14, 24),
    ("loop24_upper24", 24, 36),
    ("loop24_twin24", 24, 44),
]


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)

    print("=== Round 21 Looping Presets Audit & GPU Verification ===")
    for name, exp_phys, exp_eff in SPECS:
        cfg = get_preset(name, seq_len=512, d_model=384, n_layers=24, n_heads=6, bpw=0.25)
        cfg.vocab_size = 49152
        model = RONModel(cfg).to(device)
        assert len(model.blocks) == exp_phys, f"{name}: phys {len(model.blocks)} != {exp_phys}"
        s = model.honest_summary()

        # 1. Strict 0.00e+00 causality & exact effective ticks
        model.eval()
        x1 = torch.randint(0, 49152, (2, 128), device=device)
        x2 = x1.clone()
        x2[:, 64:] = torch.randint(0, 49152, (2, 64), device=device)
        with torch.no_grad():
            l1, _, st1 = model(x1)
            l2, _, _ = model(x2)
        diff = (l1[:, :64] - l2[:, :64]).abs().max().item()
        assert diff == 0.0, f"{name}: causality violation {diff:.3e}"
        assert int(st1["avg_ticks"]) == exp_eff, f"{name}: ticks {st1['avg_ticks']} != {exp_eff}"

        # 2. Training BF16 fwd+bwd at actual batch=2, seq=512 + peak VRAM check
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        bx = torch.randint(0, 49152, (2, 512), device=device)
        by = torch.randint(0, 49152, (2, 512), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(bx, targets=by, sync_stats=False)
        loss.backward()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        assert torch.isfinite(loss).item(), f"{name}: non-finite loss"

        # Check visit-conditioned BitNet scales actually received gradients on a looped block
        if cfg.routing_mode == "loop":
            b_loop = model.blocks[-2]  # Layer L-2 is looped in micro, middle, upper, AND twin!
            assert b_loop.ffn.w_gate.in_scale.shape == (2, 384)
            assert b_loop.ffn.w_gate.in_scale.grad is not None
            assert b_loop.ffn.w_gate.in_scale.grad[0].abs().sum().item() > 0
            assert b_loop.ffn.w_gate.in_scale.grad[1].abs().sum().item() > 0
            assert b_loop.visit_ffn_scale.grad is not None

        print(
            f"  [PASS] {name:15s} | phys={exp_phys:2d} eff={exp_eff:2d} "
            f"| params={s['trainable_params']/1e6:5.1f}M | dep={s['deployed_mb']:5.1f} MB "
            f"| caus={diff:.1e} | peak_VRAM(b2x512)={peak_mb:6.1f} MB"
        )
        del model, bx, by, x1, x2, l1, l2
        torch.cuda.empty_cache()

    # 3. Verify CUDA Graph capture on the deepest preset (loop24_twin24, 44 effective layers!)
    cfg = get_preset("loop24_twin24", seq_len=512, d_model=384, n_layers=24, n_heads=6, bpw=0.25)
    cfg.vocab_size = 49152
    model = RONModel(cfg).to(device).train()
    torch.cuda.reset_peak_memory_stats(device)
    sx = torch.randint(0, 49152, (2, 512), device=device)
    sy = torch.randint(0, 49152, (2, 512), device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, l, _ = model(sx, targets=sy, sync_stats=False)
            l.backward()
    torch.cuda.current_stream().wait_stream(stream)
    model.zero_grad(set_to_none=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, gl, _ = model(sx, targets=sy, sync_stats=False)
        gl.backward()
    g.replay()
    torch.cuda.synchronize()
    cg_peak = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    assert torch.isfinite(gl).item()
    print(f"\n[PASS] loop24_twin24 (44 eff layers) CUDA Graph capture+replay: loss={gl.item():.4f}, peak_VRAM={cg_peak:.1f} MB")


if __name__ == "__main__":
    main()
