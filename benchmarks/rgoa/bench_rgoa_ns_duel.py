"""RGOA v2.5 GPU LM Duel: Zero-Probe Full-Rank 32x32 Kronecker Newton-Schulz (OPT-57) vs RGOA v2 vs AdamW!

Compares on `transformer_6L` (17.6M, `edu_pilot`, `600 steps = 1.23M tok`, `peak_lr=3e-3`, BF16):
  1. `AdamW`                   : PyTorch C++ fused (8.00 B/p, 0 extra evals)
  2. `RGOAv2_Diag_2Launch`     : 2-launch Multi-Tensor Triton Nesterov + BF16-SR (4.00 B/p, 0 extra evals)
  3. `RGOAv2_Kron_Fast64`      : Secant Two-Sided Kronecker Weyl + Simplex-GDA (4.02 B/p, 12 extra evals)
  4. `RGOA_NS5_ZeroProbe_1/4`  : Zero-Probe Full-Rank 32x32 Kronecker NS-5 (`C^{-1/4}`, 0 extra evals!)
  5. `RGOA_NS5_ZeroProbe_1/2`  : Zero-Probe Full-Rank 32x32 Kronecker NS-5 (`C^{-1/2}`, 0 extra evals!)

Saves -> `results/rgoa_v25_ns5_duel.json`.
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
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from optimizers.rgoa.rgoa_v2 import RGOAv2Optimizer, should_capture_secant

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_v25_ns5_duel.json"


def run_arm(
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
    model = build_model("transformer_6L", device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    secant_cadence = 0
    if arm == "AdamW":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif arm == "RGOAv2_Diag_2Launch":
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            disable_weyl=True, bf16_sr_state=True,
        )
    elif arm == "RGOAv2_Kron_Fast64":
        secant_cadence = 64
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            min_weyl_numel=16384, max_weyl_dim0=16384, key_cadence=64,
            two_sided=True, use_simplex_memory=True, n_simplex_slots=4, bf16_sr_state=True,
        )
    elif arm == "RGOA_NS5_ZeroProbe_1/4":
        opt = RGOANSOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            min_weyl_numel=16384, max_weyl_dim0=16384, gram_beta=0.9, ns_cadence=16,
            ns_iters=6, ns_damping=0.15, inv_fourth=True, two_sided=True, blend_alpha=1.0, bf16_sr_state=True,
        )
    elif arm == "RGOA_NS5_ZeroProbe_1/2":
        opt = RGOANSOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            min_weyl_numel=16384, max_weyl_dim0=16384, gram_beta=0.9, ns_cadence=16,
            ns_iters=6, ns_damping=0.20, inv_fourth=False, two_sided=True, blend_alpha=0.75, bf16_sr_state=True,
        )
    else:
        raise ValueError(arm)

    model.train()
    train_wall_s = 0.0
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        do_secant = isinstance(opt, RGOAv2Optimizer) and should_capture_secant(step + 1, cadence=secant_cadence, early_warmup=True)
        if isinstance(opt, RGOAv2Optimizer):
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

    if isinstance(opt, (RGOAv2Optimizer, RGOANSOptimizer)):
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
    p1 = torch.nn.Parameter(torch.randn(128, 128, device=device))
    p2 = torch.nn.Parameter(torch.randn(128, device=device))
    o = RGOANSOptimizer([p1, p2], lr=1e-3, min_weyl_numel=64, ns_cadence=2, bf16_sr_state=True)
    for _ in range(3):
        p1.grad = torch.randn_like(p1); p2.grad = torch.randn_like(p2); o.step()
    del p1, p2, o
    m_tmp = build_model("transformer_6L", device, seed=0)
    xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
    l0.backward(); del m_tmp, l0; torch.cuda.empty_cache()

    arms = (
        "AdamW",
        "RGOAv2_Diag_2Launch",
        "RGOAv2_Kron_Fast64",
        "RGOA_NS5_ZeroProbe_1/4",
        "RGOA_NS5_ZeroProbe_1/2",
    )
    print("=" * 130, flush=True)
    print(f"RGOA v2.5 DUEL: ZERO-PROBE KRONECKER NS-5 (OPT-57) vs RGOA v2 vs AdamW ({torch.cuda.get_device_name(0)}, transformer_6L, 600 steps)", flush=True)
    print("=" * 130, flush=True)
    print(f"{'Arm':25s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'ValCE@T':>8s} | {'Stp@T':>5s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'ExBwd':>5s} | {'OptMB(B/p)':>11s}", flush=True)
    print("-" * 114, flush=True)

    res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
    adam_s: Optional[float] = None
    for arm in arms:
        r = run_arm(arm, peak_lr=3e-3, max_steps=600, train_arr=train_arr, val_arr=val_arr, device=device, match_wall_s=adam_s)
        if arm == "AdamW":
            adam_s = r["train_s"]
        res["arms"][arm] = r
        print(
            f"{arm:25s} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:8.4f} | {r['wc_step']:5d} | "
            f"{r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['extra_evals']:5d} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
