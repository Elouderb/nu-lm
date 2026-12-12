"""Priority 1 Definitive Attribution, 4-Byte BF16-SR State, & Equal-Wall-Clock GPU LM Duel (Stage 8B).

Tests our upgraded 1-pass TF32 Tensor-Core Triton `RGOAOptimizer` (skipping giant sparse vocab
embeddings + optional Lean-verified `bf16` nearest `v1` + `bf16-sr` stochastic `v2` state from
`STORAGE.md` (bf16-nearest v1 + bf16-sr v2)) on BOTH:
  1. `transformer_6L` (17.6M dense Llama-style Transformer, `edu_pilot`, 600 steps = 1.23M tokens)
  2. `ron_v5_256`     (15.5M RON-v5 Post-Transformer 120U, 4L x 2 loops, 600 steps = 1.23M tokens)

Arms compared (identical data order, identical init seed=42, BF16 autocast, cosine LR, peak_lr=3e-3):
  1. `AdamW`           : PyTorch C++ fused AdamW (`8.00 B/p`)
  2. `NAdamW_Control`  : 1-pass Triton kernel, `nesterov=True, disable_weyl=True` (`8.00 B/p` — pure Nesterov!)
  3. `RGOA_Full_S16`   : 1-pass TF32 Triton + Weyl `B(c_p)` + GDA + Nesterov (`secant_cadence=16`, `8.01 B/p`)
  4. `RGOA_Full_S32`   : 1-pass TF32 Triton + Weyl `B(c_p)` + GDA + Nesterov (`secant_cadence=32`, `8.01 B/p`)
  5. `RGOA_BF16SR_4B`  : `RGOA_Full_S32` with Lean-proved `bf16-nearest v1` + `bf16-sr v2` (**`4.01 B/p`** — 50% less VRAM!)

Measures BOTH **Fixed-Token Val CE @ 600 steps** AND **Equal-Wall-Clock Val CE @ AdamW's exact time**
inside a single clean run per arm -> `results/rgoa_stage8b_wallclock_duel.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage8b_wallclock_duel.json"


def run_duel_arm(
    arch: str,
    arm: str,
    peak_lr: float,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: Optional[float] = None,
    batch_size: int = 8,
    seq_len: int = 256,
    val_batches: int = 48,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(arch, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    secant_cadence = 0
    if arm == "AdamW":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif arm == "NAdamW_Control":
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", disable_weyl=True, use_triton=True,
        )
    elif arm == "RGOA_Full_S16":
        secant_cadence = 16
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            key_cadence=8, max_weyl_dim0=16384, disable_weyl=False, use_triton=True, bf16_sr_state=False,
        )
    elif arm == "RGOA_Full_S32":
        secant_cadence = 32
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            key_cadence=8, max_weyl_dim0=16384, disable_weyl=False, use_triton=True, bf16_sr_state=False,
        )
    elif arm == "RGOA_BF16SR_4B":
        secant_cadence = 32
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            key_cadence=8, max_weyl_dim0=16384, disable_weyl=False, use_triton=True, bf16_sr_state=True,
        )
    else:
        raise ValueError(arm)

    model.train()
    train_wall_s = 0.0
    grad_evals = 0
    extra_evals = 0
    wc_snapshot: Optional[Dict[str, float]] = None

    for step in range(max_steps):
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()

        cur_lr = cosine_lr(step, max_steps, peak_lr, warmup=25)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, batch_size, seq_len, device, seed_offset=0)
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

        # Capture exact equal-wall-clock snapshot the moment we reach AdamW's time!
        if match_wall_s is not None and wc_snapshot is None and train_wall_s >= match_wall_s:
            vce_wc = evaluate_val(model, val_arr, device, n_batches=val_batches, batch_size=batch_size, seq_len=seq_len)
            wc_snapshot = {
                "step": float(step + 1),
                "train_s": train_wall_s,
                "val_ce": vce_wc,
                "val_ppl": math.exp(min(vce_wc, 20.0)),
            }

    vce_final = evaluate_val(model, val_arr, device, n_batches=val_batches, batch_size=batch_size, seq_len=seq_len)
    if wc_snapshot is None:
        # Arm finished all 600 steps FASTER than AdamW's time!
        wc_snapshot = {
            "step": float(max_steps),
            "train_s": train_wall_s,
            "val_ce": vce_final,
            "val_ppl": math.exp(min(vce_final, 20.0)),
        }

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    if isinstance(opt, RGOAOptimizer):
        msum = opt.memory_summary()
        opt_mb = msum["optimizer_state_mb"]
        opt_bpp = msum["bytes_per_param"]
    else:
        st_bytes = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor))
        opt_mb = st_bytes / (1024.0 * 1024.0)
        opt_bpp = st_bytes / max(n_params, 1)

    total_tokens = max_steps * batch_size * seq_len
    return {
        "arm": arm,
        "peak_lr": peak_lr,
        "val_ce": vce_final,
        "val_ppl": math.exp(min(vce_final, 20.0)),
        "wc_val_ce": wc_snapshot["val_ce"],
        "wc_val_ppl": wc_snapshot["val_ppl"],
        "wc_step": int(wc_snapshot["step"]),
        "train_s": train_wall_s,
        "tok_s": total_tokens / max(train_wall_s, 1e-6),
        "grad_evals": grad_evals,
        "extra_evals": extra_evals,
        "peak_vram_mb": peak_vram_mb,
        "opt_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "secant_acc": opt.secant_tensors_accepted if isinstance(opt, RGOAOptimizer) else 0,
    }


def warmup_triton(device: torch.device) -> None:
    for bf16_sr in (False, True):
        for use_w in (False, True):
            p = torch.nn.Parameter(torch.randn(64, 64, device=device, dtype=torch.float32))
            opt = RGOAOptimizer([p], lr=1e-3, disable_weyl=(not use_w), use_triton=True, bf16_sr_state=bf16_sr)
            p.grad = torch.randn_like(p)
            opt.step(capture_secant=use_w)
            if use_w:
                p.grad = torch.randn_like(p)
                opt.secant_update()
                p.grad = torch.randn_like(p)
                opt.step()
    torch.cuda.synchronize(device)


def main() -> None:
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    warmup_triton(device)

    max_steps = 600
    arms = ("AdamW", "NAdamW_Control", "RGOA_Full_S16", "RGOA_Full_S32", "RGOA_BF16SR_4B")
    results: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "max_steps": max_steps, "archs": {}}

    print("=" * 134)
    print(f"STAGE-8B ATTRIBUTION, 4B BF16-SR STATE, & EQUAL-WALL-CLOCK GPU DUEL ({torch.cuda.get_device_name(0)}, 600 steps = 1.23M tok)")
    print("=" * 134)

    for arch in ("transformer_6L", "ron_v5_256"):
        print(f"\n=== Architecture: {arch} (peak_lr=3e-3, ValCE@600 = fixed tokens, ValCE@T = equal wall-clock to AdamW!) ===", flush=True)
        print(
            f"{'Arm':16s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'ValCE@T':>8s} | {'Step@T':>6s} | "
            f"{'Tok/s':>7s} | {'Time(s)':>7s} | {'Grads+Ext':>9s} | {'OptMB(B/p)':>12s}",
            flush=True,
        )
        print("-" * 112, flush=True)

        # Warm up model kernels on 1 step before timing AdamW
        m_tmp = build_model(arch, device, seed=0)
        xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
        l0.backward()
        del m_tmp, l0
        torch.cuda.empty_cache()

        arch_res: Dict[str, Any] = {}
        adam_s: Optional[float] = None
        for arm in arms:
            r = run_duel_arm(
                arch, arm, peak_lr=3e-3, max_steps=max_steps, train_arr=train_arr, val_arr=val_arr,
                device=device, match_wall_s=adam_s,
            )
            if arm == "AdamW":
                adam_s = r["train_s"]
            arch_res[arm] = r
            print(
                f"{arm:16s} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:8.4f} | {r['wc_step']:6d} | "
                f"{r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['grad_evals']:4d}+{r['extra_evals']:<4d} | "
                f"{r['opt_mb']:5.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )
        results["archs"][arch] = arch_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
