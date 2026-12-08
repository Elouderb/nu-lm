"""Verify ron_v2_500m (d=1280, 20L, seq=2048, SmolLM2 49,152 vocab) H100 readiness."""

from __future__ import annotations

import torch

from ron.model import RONModel
from train import get_preset


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 94)
    print("RON-v2 SCALING LADDER ACCOUNTING (SmolLM2 vocab=49,152)")
    print("=" * 94)
    print(f"  {'Preset':<24} | {'Shape':<16} | {'Params(M)':>9} | {'FFN MB':>7} | {'Eng MB':>6} | {'Total MB':>8} | {'vs Dense':>8}")
    print("  " + "-" * 90)

    specs = [
        ("ron_v2_assistant", 256, 4, 4, 512),
        ("ron_v2_assistant", 512, 8, 8, 512),
        ("ron_v2_135m", 768, 12, 12, 1024),
        ("ron_v2_320m", 1024, 16, 16, 2048),
        ("ron_v2_500m", 1280, 20, 20, 2048),
        ("ron_v2_500m_dense", 1280, 20, 20, 2048),
    ]
    dense_500_mb = None
    rows = []
    for p, d, l, h, sl in specs:
        cfg = get_preset(p, seq_len=sl, d_model=d, n_layers=l, n_heads=h, bpw=0.5)
        cfg.vocab_size = 49152
        with torch.device("meta"):
            m = RONModel(cfg)
            s = m.honest_summary()
        rows.append((p, f"d={d},L={l},T={sl}", s))
        if p == "ron_v2_500m_dense":
            dense_500_mb = s["deployed_mb"]

    for p, shp, s in rows:
        ratio = f"{dense_500_mb / s['deployed_mb']:.2f}x" if (p == "ron_v2_500m" and dense_500_mb) else "—"
        print(
            f"  {p:<24} | {shp:<16} | {s['trainable_params']/1e6:9.2f} | {s['ffn_deployed_mb']:7.2f} | "
            f"{s['engram_table_mb']:6.1f} | {s['deployed_mb']:8.2f} | {ratio:>8}"
        )

    # Real GPU forward + backward + grad_checkpoint smoke test on ron_v2_500m (fits 8GB RTX 3070 at b=1, T=256!)
    print("\nRunning real CUDA BF16 + grad_checkpoint fwd/bwd & causality check on ron_v2_500m ...")
    cfg = get_preset("ron_v2_500m", seq_len=2048, d_model=1280, n_layers=20, n_heads=20, bpw=0.5)
    cfg.vocab_size = 49152
    cfg.grad_checkpoint = True
    model = RONModel(cfg).to(device=dev, dtype=torch.bfloat16)
    x = torch.randint(0, cfg.vocab_size, (1, 128), device=dev)
    y = torch.randint(0, cfg.vocab_size, (1, 128), device=dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, loss, _ = model(x, y, sync_stats=False)
    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not bad, f"Bad grads in ron_v2_500m: {bad[:5]}"

    # Causality check on full 20-layer 500M model
    model.eval()
    x2 = x.clone()
    x2[:, 64:] = (x2[:, 64:] + 23) % cfg.vocab_size
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l1, _, _ = model(x, sync_stats=False)
        l2, _, _ = model(x2, sync_stats=False)
    leak = float((l1[:, :64] - l2[:, :64]).abs().max().item())
    assert leak == 0.0, f"Causality leak in ron_v2_500m: {leak}"
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
    print(f"[PASS] ron_v2_500m (20L, d=1280, 49,152 vocab): loss={float(loss.item()):.3f} | finite grads=100% | causality={leak:.2e} | peak VRAM={peak_mb:.0f} MB")


if __name__ == "__main__":
    main()
