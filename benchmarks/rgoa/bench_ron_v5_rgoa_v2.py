"""RON-v5 GPU LM Duel with RGOA v2 (`RGOAv2_Kron_Fast64` + 3D `B_ternary` Kronecker Coverage!).

Tests our triple-crown `RGOAv2Optimizer` (2-Launch Multi-Tensor Triton + Two-Sided Kronecker Weyl
covering BOTH mixer matrices AND all 32 4-Algebra `B_ternary` FFN tensors [93.5% of non-emb params!]
+ Batched `Simplex ⋉ Split-GDA` curvature memory + early-warmup `{4, 12, 24}` + `cadence=64`)
on `ron_v5_256` (`d=256, 4L x 2 loops = 8 effective layers`, `edu_pilot`, `600 steps = 1.23M tokens`, BF16):

Arms (identical seed=42, identical batch stream, peak_lr=3e-3, warmup=25):
  - `RONv5_Base + AdamW (ref)`       : Exact Stage-8C baseline (`6.2689`, `247.58s`, `4963 tok/s`, `118.5 MB (8.00 B/p)`)
  - `RONv5_Base + RGOAv1_4B (ref)`   : Exact Stage-8C baseline (`6.2174`, `272.0s`, `4517 tok/s`, `59.4 MB (4.01 B/p)`)
  1. `RONv5_Base + RGOAv2_Diag`      : 2-launch Multi-Tensor Triton Nesterov + BF16-SR (`4.00 B/p`)
  2. `RONv5_Base + RGOAv2_Kron64`    : Full RGOA v2 (2-sided Kronecker on all 43 2D/3D tensors + Simplex-GDA, `~4.02 B/p`)
  3. `RONv5_SplitGDASQ(L1) + Kron64` : Full-width `GDAMixer(mode="split") + ShiftedLogSQGate` on L1 (zero width halving!) + RGOA v2!

Saves -> `results/rgoa_v2_ron_v5_duel.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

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
from optimizers.rgoa.rgoa_v2 import RGOAv2Optimizer, should_capture_secant
from ron.gda import GDAMixer
from ron.mixers import BlockState
from ron.triad_mixer import ShiftedLogSQGate

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_v2_ron_v5_duel.json"


class FullWidthSplitGDASQMixer(nn.Module):
    """Full-width `OPT-9` Split-GDA + `s=-1` Shifted-Log `(s, q)` `aff(1)` modulation (ZERO width halving!)."""

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 16) -> None:
        super().__init__()
        self.sq_in = ShiftedLogSQGate(d_model, init_q=0.25)
        self.gda = GDAMixer(d_model, n_heads, chunk_size=chunk_size, mode="split", shared_rot_plane=True, dropout=0.0)
        self.sq_out = ShiftedLogSQGate(d_model, init_q=0.25)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ):
        y, state = self.gda(self.sq_in(x), cos=cos, sin=sin, active_mask=active_mask, state=state)
        return self.sq_out(y), state


def build_ron_arm_model(variant: str, device: torch.device, seed: int = 42) -> nn.Module:
    model = build_model("ron_v5_256", device, seed=seed)
    if variant == "split_gda_sq_L1":
        torch.manual_seed(seed + 1031)
        torch.cuda.manual_seed_all(seed + 1031)
        model.blocks[1].mixer = FullWidthSplitGDASQMixer(d_model=256, n_heads=4, chunk_size=16).to(device)
    return model


def run_arm(
    name: str,
    variant: str,
    opt_mode: str,
    peak_lr: float,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: float,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = build_ron_arm_model(variant, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if opt_mode == "diag":
        secant_cadence = 0
        early_warmup = False
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            disable_weyl=True, bf16_sr_state=True,
        )
    elif opt_mode == "kron64":
        secant_cadence = 64
        early_warmup = True
        opt = RGOAv2Optimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            min_weyl_numel=16384, max_weyl_dim0=16384, key_cadence=64,
            two_sided=True, use_simplex_memory=True, n_simplex_slots=4, bf16_sr_state=True,
        )
    else:
        raise ValueError(opt_mode)

    weyl_cnt = sum(1 for g in opt.param_groups for p in g["params"] if opt._is_weyl_2d_param(p, g))
    weyl_numel = sum(p.numel() for g in opt.param_groups for p in g["params"] if opt._is_weyl_2d_param(p, g))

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

        do_secant = should_capture_secant(step + 1, cadence=secant_cadence, early_warmup=early_warmup)
        opt.step(capture_secant=do_secant)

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

        if wc_snap is None and train_wall_s >= match_wall_s:
            vce_w = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
            wc_snap = {"step": float(step + 1), "train_s": train_wall_s, "val_ce": vce_w, "val_ppl": math.exp(min(vce_w, 20.0))}

    vce_f = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    if wc_snap is None:
        wc_snap = {"step": float(max_steps), "train_s": train_wall_s, "val_ce": vce_f, "val_ppl": math.exp(min(vce_f, 20.0))}

    msum = opt.memory_summary()
    return {
        "name": name,
        "variant": variant,
        "opt_mode": opt_mode,
        "n_params": n_params,
        "weyl_tensors": weyl_cnt,
        "weyl_numel": weyl_numel,
        "val_ce": vce_f,
        "val_ppl": math.exp(min(vce_f, 20.0)),
        "wc_val_ce": wc_snap["val_ce"],
        "wc_val_ppl": wc_snap["val_ppl"],
        "wc_step": int(wc_snap["step"]),
        "train_s": train_wall_s,
        "tok_s": (max_steps * 8 * 256) / max(train_wall_s, 1e-6),
        "grad_evals": grad_evals,
        "extra_evals": extra_evals,
        "opt_mb": msum["optimizer_state_mb"],
        "opt_bpp": msum["bytes_per_param"],
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def main() -> None:
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    # Warm up Triton kernels + model fwd/bwd
    for var in ("base", "split_gda_sq_L1"):
        m_tmp = build_ron_arm_model(var, device, seed=0)
        xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
        l0.backward()
        del m_tmp, l0
    p1 = torch.nn.Parameter(torch.randn(128, 4, 32, device=device))
    p2 = torch.nn.Parameter(torch.randn(128, device=device))
    o = RGOAv2Optimizer([p1, p2], lr=1e-3, min_weyl_numel=64, two_sided=True, bf16_sr_state=True)
    p1.grad = torch.randn_like(p1); p2.grad = torch.randn_like(p2); o.step(capture_secant=True)
    p1.grad = p1.grad * 0.8; p2.grad = p2.grad * 0.8; o.secant_update()
    p1.grad = torch.randn_like(p1); p2.grad = torch.randn_like(p2); o.step()
    del p1, p2, o
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    stage8c = json.loads(Path(__file__).resolve().parents[2] / "results/rgoa_stage8c_wallclock_close.json".read_text())["archs"]["ron_v5_256"]
    adam_ref = stage8c["AdamW"]
    rgoav1_ref = stage8c["RGOA_BF16SR_Fast"]
    adam_s = float(adam_ref["train_s"])

    print("=" * 136, flush=True)
    print(f"RON-v5 (d=256 4Lx2) x RGOA v2 DUEL ({torch.cuda.get_device_name(0)}, 600 steps = 1.23M tok, ValCE@T = AdamW {adam_s:.1f}s)", flush=True)
    print("=" * 136, flush=True)
    print(
        f"{'Arm':26s} | {'Params':>8s} | {'WeylT':>5s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'ValCE@T':>8s} | "
        f"{'Stp@T':>5s} | {'Tok/s':>6s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}",
        flush=True,
    )
    print("-" * 124, flush=True)

    print(
        f"{'RONv5_Base+AdamW(ref)':26s} | {15.537:7.3f}M | {'0':>5s} | {adam_ref['val_ce']:9.4f} | {adam_ref['val_ppl']:7.2f} | "
        f"{adam_ref['wc_val_ce']:8.4f} | {adam_ref['wc_step']:5d} | {adam_ref['tok_s']:6.0f} | {adam_ref['train_s']:7.2f} | "
        f"{adam_ref['opt_mb']:4.1f}({adam_ref['opt_bpp']:4.2f})",
        flush=True,
    )
    print(
        f"{'RONv5_Base+RGOAv1(ref)':26s} | {15.537:7.3f}M | {'~43':>5s} | {rgoav1_ref['val_ce']:9.4f} | {rgoav1_ref['val_ppl']:7.2f} | "
        f"{rgoav1_ref['wc_val_ce']:8.4f} | {rgoav1_ref['wc_step']:5d} | {rgoav1_ref['tok_s']:6.0f} | {rgoav1_ref['train_s']:7.2f} | "
        f"{rgoav1_ref['opt_mb']:4.1f}({rgoav1_ref['opt_bpp']:4.2f})",
        flush=True,
    )

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "max_steps": 600,
        "refs": {"AdamW": adam_ref, "RGOAv1": rgoav1_ref},
        "arms": {},
    }

    arms = [
        ("RONv5_Base+RGOAv2_Diag", "base", "diag"),
        ("RONv5_Base+RGOAv2_Kron64", "base", "kron64"),
        ("RONv5_SplitGDASQ+Kron64", "split_gda_sq_L1", "kron64"),
    ]
    for name, variant, opt_mode in arms:
        r = run_arm(name, variant, opt_mode, peak_lr=3e-3, max_steps=600, train_arr=train_arr, val_arr=val_arr, device=device, match_wall_s=adam_s)
        results["arms"][name] = r
        print(
            f"{name:26s} | {r['n_params']/1e6:7.3f}M | {r['weyl_tensors']:5d} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | "
            f"{r['wc_val_ce']:8.4f} | {r['wc_step']:5d} | {r['tok_s']:6.0f} | {r['train_s']:7.2f} | "
            f"{r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
