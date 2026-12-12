"""Task 3: Close the RGOA_BF16SR_4B Wall-Clock Gap (TRI-9 1-Div Rewrite + Large-Matrix Weyl Only).

Tests our TRI-9 1-division Kingma-Ba Triton kernel + `min_weyl_numel=16384, key_cadence=32`
(restricting Weyl+GDA to large matrix weights where non-diagonal curvature lives, eliminating
+37s of Python loop overhead over ~180 tiny 1K-4K tensors!) on BOTH:
  - `transformer_6L` (17.6M dense Llama)
  - `ron_v5_256`     (15.5M RON-v5 120U, 4L x 2 loops)

Compares:
  1. `AdamW`           (PyTorch C++ fused, 8.00 B/p)
  2. `NAdamW_BF16SR_4B` (1-pass TRI-9 Triton Nesterov + 4.00 B/p bf16-sr state — 50% VRAM cut!)
  3. `RGOA_BF16SR_Fast` (1-pass TRI-9 Triton Weyl+GDA+Nesterov, min_weyl=16384, key_cadence=32, 4.01 B/p!)

Saves -> `results/rgoa_stage8c_wallclock_close.json`.
"""

from __future__ import annotations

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

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage8c_wallclock_close.json"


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

    secant_cadence = 0
    if arm == "AdamW":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif arm == "NAdamW_BF16SR_4B":
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", disable_weyl=True, use_triton=True, bf16_sr_state=True,
        )
    elif arm == "RGOA_BF16SR_Fast":
        secant_cadence = 32
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            min_weyl_numel=16384, max_weyl_dim0=16384, key_cadence=32,
            disable_weyl=False, use_triton=True, bf16_sr_state=True,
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

        is_rgoa = isinstance(opt, RGOAOptimizer)
        do_secant = is_rgoa and secant_cadence > 0 and ((step + 1) % secant_cadence == 0)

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

    if isinstance(opt, RGOAOptimizer):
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
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    # Warm up Triton kernels
    for use_w in (False, True):
        p = torch.nn.Parameter(torch.randn(128, 128, device=device, dtype=torch.float32))
        opt = RGOAOptimizer([p], lr=1e-3, disable_weyl=(not use_w), use_triton=True, bf16_sr_state=True, min_weyl_numel=64)
        p.grad = torch.randn_like(p)
        opt.step(capture_secant=use_w)
        if use_w:
            p.grad = torch.randn_like(p); opt.secant_update(); p.grad = torch.randn_like(p); opt.step()
    torch.cuda.synchronize(device)

    max_steps = 600
    arms = ("AdamW", "NAdamW_BF16SR_4B", "RGOA_BF16SR_Fast")
    results: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "max_steps": max_steps, "archs": {}}

    print("=" * 130)
    print(f"TASK 3: TRI-9 1-DIV TRITON + LARGE-MATRIX WEYL WALL-CLOCK DUEL ({torch.cuda.get_device_name(0)}, 600 steps = 1.23M tok)")
    print("=" * 130)

    for arch in ("transformer_6L", "ron_v5_256"):
        print(f"\n=== Architecture: {arch} (peak_lr=3e-3, ValCE@T = equal wall-clock to AdamW!) ===", flush=True)
        print(f"{'Arm':18s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'ValCE@T':>8s} | {'Step@T':>6s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>12s}", flush=True)
        print("-" * 100, flush=True)

        m_tmp = build_model(arch, device, seed=0)
        xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
        l0.backward(); del m_tmp, l0; torch.cuda.empty_cache()

        arch_res: Dict[str, Any] = {}
        adam_s: Optional[float] = None
        for arm in arms:
            r = run_arm(arch, arm, peak_lr=3e-3, max_steps=max_steps, train_arr=train_arr, val_arr=val_arr, device=device, match_wall_s=adam_s)
            if arm == "AdamW":
                adam_s = r["train_s"]
            arch_res[arm] = r
            print(
                f"{arm:18s} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:8.4f} | {r['wc_step']:6d} | "
                f"{r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:5.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )
        results["archs"][arch] = arch_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
