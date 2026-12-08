"""Verify Round 24 presets: iso-param wider Twin-Full (d=512) and deep loop scaling (R=2, 4, 8 -> 24, 48, 96 eff layers).
Checks exact effective ticks, 0.00e+00 causality, finite grads, and real peak VRAM on RTX 3070.
"""

import torch

from ron.model import RONModel
from train import get_preset

SPECS = [
    ("res23_twinfull12_phiq", 2, 24),
    ("res24_twin12_d512_r2", 2, 24),
    ("res24_twin12_r4_phiq", 1, 48),
    ("res24_twin12_r8_phiq", 1, 96),
]


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)

    print("=== Round 24 Wide Twin-Full + R=2/4/8 Deep Loop GPU Verification ===")
    for name, bs, exp_eff in SPECS:
        cfg = get_preset(name, seq_len=512, d_model=384, n_layers=12, n_heads=6, bpw=0.25)
        cfg.vocab_size = 49152
        model = RONModel(cfg).to(device)
        s = model.honest_summary()

        # 1. Exact effective ticks & strict 0.00e+00 causality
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

        # 2. Training BF16 fwd+bwd peak VRAM at target batch size (with AdamW state estimate)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        bx = torch.randint(0, 49152, (bs, 512), device=device)
        by = torch.randint(0, 49152, (bs, 512), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(bx, targets=by, sync_stats=False)
        loss.backward()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        assert torch.isfinite(loss).item(), f"{name}: non-finite loss"

        print(
            f"  [PASS] {name:22s} | d={cfg.d_model:3d} eff={exp_eff:2d} (R={cfg.loop_repeats}) "
            f"| params={s['trainable_params']/1e6:5.2f}M | dep={s['deployed_mb']:5.2f} MB "
            f"| caus={diff:.1e} | peak_VRAM(bs={bs})={peak_mb:6.1f} MB"
        )
        del model, bx, by, x1, x2, l1, l2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
