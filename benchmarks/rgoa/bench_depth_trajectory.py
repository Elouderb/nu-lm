"""Macro-Depth Trajectory & Kernel-Evolution Duel on `RON-v5 + Fused_OctonionGate` (600 steps, RGOANS).

Compares 4 clean arms on our new `RON-v5 + Fused_OctonionGate` champion (`d=256, 4L x 2 = 8 macro-stages`):
  1. `RONv5_Oct_Base`        : Standard final-state readout (`h_8` only)
  2. `Decoder_KernelGram`    : 8-stage `K_{8x8}` Depth-Kernel Evolution condenser at decoder only
  3. `Decoder_OctonionTraj`  : 8-stage Hurwitz Octonion (`H ★_1 Delta`) + `DFT-8` at decoder only
  4. `Causal_MacroDepth_All` : Causal `K_{k x k}` Kernel-Gram condenser at EVERY group/pass boundary
                               (`k = 2..7`) + full Kernel-Gram & Octonion decoder!

Saves -> `results/rgoa_depth_trajectory_ronv5.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    build_model,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.depth_trajectory import RONv5DepthTrajectoryModel

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_traj_model(mode: str, device: torch.device, seed: int = 42) -> nn.Module:
    model = build_model("ron_v5_256", device, seed=seed)
    # Build on top of our proven zero-cost Fused Hurwitz Octonion-Gate champion!
    for blk in model.blocks:
        blk.e_quat.use_octonion_gate = True
        blk.e_split.use_octonion_gate = True
    if mode == "base":
        return model
    return RONv5DepthTrajectoryModel(model, mode=mode).to(device)


def run_arm(
    name: str,
    mode: str,
    steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_traj_model(mode, device, seed=42)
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
    diag: Dict[str, Any] = {}
    if isinstance(model, RONv5DepthTrajectoryModel):
        if model.decoder_kgram is not None:
            diag["decoder_kgram"] = model.decoder_kgram.last_diag
        if model.decoder_oct is not None:
            diag["decoder_oct"] = model.decoder_oct.last_diag
    return {
        "name": name,
        "mode": mode,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_s,
        "tok_s": (steps * 8 * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "diag": diag,
    }


def main() -> None:
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    steps = 600

    print("=" * 116)
    print(f"MACRO-DEPTH TRAJECTORY & KERNEL-EVOLUTION DUEL (RON-v5 + OctonionGate, d=256 4Lx2, {steps} steps, RGOANS)")
    print("=" * 116)
    print(f"{'Arm':<28} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
    print("-" * 116)

    arms = [
        ("RONv5_Oct_Base",        "base"),
        ("Decoder_KernelGram",    "decoder_kgram"),
        ("Decoder_OctonionTraj",  "decoder_oct"),
        ("Causal_MacroDepth_All", "causal_kgram"),
    ]
    results = []
    base_ce = None
    for name, mode in arms:
        res = run_arm(name, mode, steps, train_arr, val_arr, device)
        if base_ce is None:
            base_ce = res["val_ce"]
        dce = res["val_ce"] - base_ce
        res["delta_ce"] = dce
        results.append(res)
        print(
            f"{name:<28} | {res['n_params']/1e6:>7.3f}M | {res['val_ce']:>9.4f} | "
            f"{res['val_ppl']:>7.2f} | {res['tok_s']:>7.0f} | {res['train_s']:>7.2f} | "
            f"{res['peak_vram_mb']:>6.1f} | {dce:>+8.4f}",
            flush=True,
        )
        if res["diag"]:
            print(f"   diag: {res['diag']}", flush=True)

    out_path = REPO_ROOT / "results/rgoa_depth_trajectory_ronv5.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"steps": steps, "results": results}, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
