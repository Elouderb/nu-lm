"""Live RTX 3070 A/B Verification of Promoted Basis-Projected Backward Cut in `ron/heisenberg.py`."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ron.heisenberg import StructuredTernaryLinear
from ron.model import RONConfig, RONModel

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_ron_bwd_promotion.json"


def main() -> None:
    dev = torch.device("cuda")
    out = {}

    # 1. Exact full-model FP32 parity on RON-v5 (multi-visit loop_repeats=2!)
    cfg_s = RONConfig(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, max_seq_len=64,
        block_type="post_transformer_120u", v5_h_weyl=512, v5_h_herm=160, v5_h_quad=320,
        mixer_type="ron_v4_quad_mla", mla_kv_latent_dim=16, kda_chunk_size=16, gda_chunk_size=16,
        gda_shared_rot_plane=True, mres_local_w=8, mres_strides=(8, 16), use_engram=False,
        routing_mode="loop", loop_mode="quad_triad", loop_repeats=2, max_visits=2,
        residual_mode="phiq_hyperop", residual_gate_rank=8,
    )
    torch.manual_seed(0)
    m1 = RONModel(cfg_s).to(dev)
    m2 = RONModel(cfg_s).to(dev)
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 256, (8, 64), device=dev)  # M = 512 >= 256 triggers custom autograd!
    y = torch.randint(0, 256, (8, 64), device=dev)

    StructuredTernaryLinear._USE_BASIS_PROJECTED_BWD = False
    _, l1, _ = m1(x, targets=y, sync_stats=False)
    l1.backward()
    StructuredTernaryLinear._USE_BASIS_PROJECTED_BWD = True
    _, l2, _ = m2(x, targets=y, sync_stats=False)
    l2.backward()

    loss_diff = abs(float(l1.item() - l2.item()))
    max_gdiff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m1.parameters(), m2.parameters())
        if p1.grad is not None
    )
    print(f"[PASS] Full RON-v5 multi-visit FP32 parity: loss_diff={loss_diff:.2e}, max_grad_diff={max_gdiff:.2e}", flush=True)
    assert loss_diff < 1e-4 and max_gdiff < 5e-3
    out["parity"] = {"loss_diff": loss_diff, "max_grad_diff": max_gdiff}
    del m1, m2
    torch.cuda.empty_cache()

    def bench_model(name: str, cfg: RONConfig, B: int, T: int, steps: int = 6) -> None:
        print(f"\n--- {name} (B={B}, T={T}, BF16 Fwd+Bwd) ---", flush=True)
        res = {}
        for mode_name, flag in [("Baseline_heisenberg", False), ("Promoted_BasisProj", True)]:
            StructuredTernaryLinear._USE_BASIS_PROJECTED_BWD = flag
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            torch.manual_seed(42)
            m = RONModel(cfg).to(dev)
            xb = torch.randint(0, cfg.vocab_size, (B, T), device=dev)
            yb = torch.randint(0, cfg.vocab_size, (B, T), device=dev)
            try:
                for _ in range(2):
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, ls, _ = m(xb, targets=yb, sync_stats=False)
                    ls.backward()
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                t0 = time.perf_counter()
                for _ in range(steps):
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, ls, _ = m(xb, targets=yb, sync_stats=False)
                    ls.backward()
                torch.cuda.synchronize(dev)
                dt = (time.perf_counter() - t0) / steps
                tok_s = (B * T) / dt
                vram = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)
                print(f"  {mode_name:20s}: {tok_s:8.0f} tok/s | {dt*1000:6.1f} ms/step | PeakVRAM={vram:7.1f} MB", flush=True)
                res[mode_name] = {"tok_s": tok_s, "ms_step": dt * 1000.0, "peak_vram_mb": vram}
            except torch.cuda.OutOfMemoryError:
                print(f"  {mode_name:20s}: OOM!", flush=True)
                res[mode_name] = {"oom": True}
            del m
            torch.cuda.empty_cache()
        out[name] = res

    cfg_512 = RONConfig(
        vocab_size=49152, d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, max_seq_len=512,
        block_type="post_transformer_120u", v5_h_weyl=2688, v5_h_herm=672, v5_h_quad=1344,
        mixer_type="ron_v4_quad_mla", mla_kv_latent_dim=64, kda_chunk_size=64, gda_chunk_size=32,
        gda_shared_rot_plane=True, mres_local_w=16, mres_strides=(8, 16), use_engram=False,
        routing_mode="loop", loop_mode="quad_triad", loop_repeats=2, max_visits=2,
        residual_mode="phiq_hyperop", residual_gate_rank=32,
    )
    bench_model("RON-v5_d512_8Lx2", cfg_512, B=2, T=512)

    cfg_1792 = RONConfig(
        vocab_size=49152, d_model=1792, n_layers=4, n_heads=28, n_kv_heads=4, max_seq_len=512,
        block_type="post_transformer_120u", v5_h_weyl=9600, v5_h_herm=2400, v5_h_quad=4800,
        mixer_type="ron_v4_quad_mla", mla_kv_latent_dim=128, kda_chunk_size=64, gda_chunk_size=32,
        gda_shared_rot_plane=True, mres_local_w=16, mres_strides=(8, 16), use_engram=False,
        routing_mode="loop", loop_mode="quad_triad", loop_repeats=2, max_visits=2,
        residual_mode="phiq_hyperop", residual_gate_rank=64,
    )
    bench_model("RON-v5_d1792_4Lx2", cfg_1792, B=1, T=512)

    StructuredTernaryLinear._USE_BASIS_PROJECTED_BWD = True
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
