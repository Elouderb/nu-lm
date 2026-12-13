"""Verify Stacking Native 5D `causal_nilp8` Causal Macro-Depth + 1-Launch Fused Hurwitz Octonion-SwiGLU!

Apples-to-apples 600-step GPU LM verification on `RON-v5` (`d=256, 4L x 2 = 8 eff. layers`, `edu_pilot`,
`RGOANSOptimizer`, exact seed=42 & batch stream matching `bench_5d_integration.py`):
  1. `RONv55_Native_Nilp8`        : `depth_trajectory_mode="causal_nilp8"`, `v5_octonion_gate=False`
  2. `RONv55_Nilp8_Plus_Octonion` : `depth_trajectory_mode="causal_nilp8"`, `v5_octonion_gate=True`

Saves -> `results/rgoa_v55_stack_verify.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.model import RONConfig, RONModel

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "results/rgoa_v55_stack_verify.json"


def build_v55(use_oct: bool, device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=50257,
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=256,
        block_type="post_transformer_120u",
        v5_h_weyl=1024,
        v5_h_herm=320,
        v5_h_quad=640,
        v5_octonion_gate=use_oct,
        mixer_type="ron_v4_quad_mla",
        mla_kv_latent_dim=32,
        kda_chunk_size=32,
        gda_chunk_size=16,
        gda_shared_rot_plane=True,
        mres_local_w=16,
        mres_strides=(8, 16),
        use_engram=False,
        routing_mode="loop",
        loop_mode="quad_triad",
        loop_repeats=2,
        loop_pass2_init=1.0,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=16,
        depth_trajectory_mode="causal_nilp8",
    )
    return RONModel(cfg).to(device)


def run_arm(name: str, use_oct: bool, steps: int, train_arr: np.ndarray, val_arr: np.ndarray, device: torch.device) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_v55(use_oct, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = RGOANSOptimizer(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    model.train()
    train_s = 0.0
    for step in range(steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        cur_lr = cosine_lr(step, steps, 3e-3, warmup=25)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize(device)
        train_s += time.perf_counter() - t0

    vce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    ms = opt.memory_summary()
    return {
        "name": name,
        "v5_octonion_gate": use_oct,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_s,
        "tok_s": (steps * 8 * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "opt_mb": ms["optimizer_state_mb"],
    }


def main() -> None:
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    # Warmup kernels
    for use_oct in (False, True):
        m = build_v55(use_oct, device, seed=0)
        xb, yb = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l, _ = m(xb, targets=yb, sync_stats=False)
        l.backward()
        del m, l
    torch.cuda.empty_cache()

    print("=" * 116, flush=True)
    print(f"RON-v5.5 STACK VERIFICATION: NATIVE causal_nilp8 + FUSED OCTONION-SWIGLU ({torch.cuda.get_device_name(0)}, 600 steps)", flush=True)
    print("=" * 116, flush=True)
    print(f"{'Arm':30s} | {'Params':>8s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'Tok/s':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s}", flush=True)
    print("-" * 96, flush=True)

    res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "steps": 600, "arms": {}}
    for name, use_oct in [
        ("RONv55_Native_Nilp8", False),
        ("RONv55_Nilp8_Plus_Octonion", True),
    ]:
        r = run_arm(name, use_oct, 600, train_arr, val_arr, device)
        res["arms"][name] = r
        print(
            f"{name:30s} | {r['n_params']/1e6:7.3f}M | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | "
            f"{r['tok_s']:6.0f} | {r['train_s']:7.2f} | {r['peak_vram_mb']:6.1f}",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
