"""RGOA v2 GPU Benchmark: 2-Launch Multi-Tensor Triton + Two-Sided Kronecker Weyl + Simplex ⋉ Split-GDA.

Head-to-head GPU LM duel (identical seed=42, edu_pilot, 600 steps = 1.23M tok, peak_lr=3e-3, BF16):
  1. `AdamW`                  : PyTorch C++ fused (8.00 B/p)
  2. `RGOAv1_BF16SR_Fast`     : 1-sided Weyl + scalar GDA + per-tensor Triton (4.01 B/p)
  3. `RGOAv2_2Launch_1Sided`  : 2-launch multi-tensor Triton + Simplex ⋉ Split-GDA + early secant (4.02 B/p)
  4. `RGOAv2_Kron_Simplex`    : Full RGOA v2: 2-launch Triton + Two-Sided Kronecker Weyl + Simplex ⋉ Split-GDA + early secant!

Tests `transformer_6L` (17.6M, ~18s/arm!) first, and optionally `ron_v5_256` (`--with-ron`).
Saves -> `results/rgoa_v2_duel.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    build_model,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.optimizer import RGOAOptimizer
from optimizers.rgoa.rgoa_v2 import RGOAv2Optimizer, should_capture_secant

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_v2_duel.json"


def run_arm(
    arch: str,
    arm: str,
    peak_lr: float,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: Optional[float] = None,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(arch, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    early_warmup = False
    secant_cadence = 0
    if arm == "AdamW":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif arm == "RGOAv1_BF16SR_Fast":
        secant_cadence = 32
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            min_weyl_numel=16384, max_weyl_dim0=16384, key_cadence=32,
            disable_weyl=False, use_triton=True, bf16_sr_state=True,
        )
    elif arm == "RGOAv2_2Launch_1Sided":
        secant_cadence = 32
        early_warmup = True
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            min_weyl_numel=16384, max_weyl_dim0=16384, key_cadence=32,
            two_sided=False, use_simplex_memory=True, n_simplex_slots=4, bf16_sr_state=True,
        )
    elif arm == "RGOAv2_Kron_Simplex":
        secant_cadence = 32
        early_warmup = True
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            min_weyl_numel=16384, max_weyl_dim0=16384, key_cadence=32,
            two_sided=True, use_simplex_memory=True, n_simplex_slots=4, bf16_sr_state=True,
        )
    elif arm == "RGOAv2_Kron_Fast64":
        secant_cadence = 64
        early_warmup = True
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            min_weyl_numel=16384, max_weyl_dim0=16384, key_cadence=64,
            two_sided=True, use_simplex_memory=True, n_simplex_slots=4, bf16_sr_state=True,
        )
    elif arm == "RGOAv2_Diag_2Launch":
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            disable_weyl=True, bf16_sr_state=True,
        )
    else:
        raise ValueError(arm)

    model.train()
    train_wall_s = 0.0
    grad_evals = 0
    extra_evals = 0
    wc_snap: Optional[Dict[str, float]] = None

    for step in range(max_steps):
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()

        cur_lr = cosine_lr(step, max_steps, peak_lr, warmup=25)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        grad_evals += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        is_rgoa = isinstance(opt, (RGOAOptimizer, RGOAv2Optimizer))
        do_secant = is_rgoa and should_capture_secant(step + 1, cadence=secant_cadence, early_warmup=early_warmup)

        if is_rgoa:
            opt.step(capture_secant=do_secant)
        else:
            opt.step()

        if do_secant:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss2, _ = model(xb, targets=yb, sync_stats=False)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.secant_update()
            extra_evals += 1

        torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - ts0

        if match_wall_s is not None and wc_snap is None and train_wall_s >= match_wall_s:
            vce_w = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
            wc_snap = {"step": float(step + 1), "train_s": train_wall_s, "val_ce": vce_w, "val_ppl": math.exp(min(vce_w, 20.0))}

    vce_f = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    if wc_snap is None:
        wc_snap = {"step": float(max_steps), "train_s": train_wall_s, "val_ce": vce_f, "val_ppl": math.exp(min(vce_f, 20.0))}

    if isinstance(opt, (RGOAOptimizer, RGOAv2Optimizer)):
        msum = opt.memory_summary()
        opt_mb, opt_bpp = msum["optimizer_state_mb"], msum["bytes_per_param"]
    else:
        st_b = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor))
        opt_mb, opt_bpp = st_b / (1024.0 ** 2), st_b / max(n_params, 1)

    return {
        "arm": arm,
        "val_ce": vce_f,
        "val_ppl": math.exp(min(vce_f, 20.0)),
        "wc_val_ce": wc_snap["val_ce"],
        "wc_val_ppl": wc_snap["val_ppl"],
        "wc_step": int(wc_snap["step"]),
        "train_s": train_wall_s,
        "tok_s": (max_steps * 8 * 256) / max(train_wall_s, 1e-6),
        "grad_evals": grad_evals,
        "extra_evals": extra_evals,
        "opt_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-ron", action="store_true")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    archs = ["transformer_6L"] + (["ron_v5_256"] if args.with_ron else [])
    arms = (
        "AdamW",
        "RGOAv2_Diag_2Launch",
        "RGOAv1_BF16SR_Fast",
        "RGOAv2_2Launch_1Sided",
        "RGOAv2_Kron_Simplex",
        "RGOAv2_Kron_Fast64",
    )

    # Warm up Triton kernels before timing!
    for two_s in (False, True):
        p1 = torch.nn.Parameter(torch.randn(128, 128, device=device))
        p2 = torch.nn.Parameter(torch.randn(128, device=device))
        o = RGOAv2Optimizer([p1, p2], lr=1e-3, min_weyl_numel=64, two_sided=two_s, bf16_sr_state=True)
        p1.grad = torch.randn_like(p1); p2.grad = torch.randn_like(p2)
        o.step(capture_secant=True)
        p1.grad = p1.grad * 0.8; p2.grad = p2.grad * 0.8
        o.secant_update()
        p1.grad = torch.randn_like(p1); p2.grad = torch.randn_like(p2)
        o.step()
    torch.cuda.synchronize(device)

    results: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "max_steps": args.steps, "archs": {}}
    print("=" * 130, flush=True)
    print(f"RGOA v2 DUEL: 2-LAUNCH MULTI-TENSOR TRITON + KRONECKER WEYL + SIMPLEX-GDA ({torch.cuda.get_device_name(0)}, {args.steps} steps)", flush=True)
    print("=" * 130, flush=True)

    for arch in archs:
        print(f"\n=== Architecture: {arch} (peak_lr=3e-3, ValCE@T = equal wall-clock to AdamW!) ===", flush=True)
        print(f"{'Arm':23s} | {'ValCE@End':>9s} | {'PPL@End':>7s} | {'ValCE@T':>8s} | {'Stp@T':>5s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}", flush=True)
        print("-" * 104, flush=True)

        m_tmp = build_model(arch, device, seed=0)
        xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
        l0.backward(); del m_tmp, l0; torch.cuda.empty_cache()

        arch_res: Dict[str, Any] = {}
        adam_s: Optional[float] = None
        for arm in arms:
            r = run_arm(arch, arm, peak_lr=3e-3, max_steps=args.steps, train_arr=train_arr, val_arr=val_arr, device=device, match_wall_s=adam_s)
            if arm == "AdamW":
                adam_s = r["train_s"]
            arch_res[arm] = r
            print(
                f"{arm:23s} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:8.4f} | {r['wc_step']:5d} | "
                f"{r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )
        results["archs"][arch] = arch_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
