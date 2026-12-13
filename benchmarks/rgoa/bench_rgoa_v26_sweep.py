"""RGOA-NS v2.6 Frontier Sweep: Momentum-Gram, Sharp Damping, inv_fourth, 64x64 Tiles & Block-Polar!

Tests zero-/low-cost upgrades to `RGOANSOptimizer` on `transformer_6L` (`edu_pilot`, BF16, RTX 3070):
  - `--part sweep`   : 600-step (1.23M tok) controlled ablation across 11 arms (~3.5 min)
  - `--part horizon` : 2,000-step (4.10M tok) verification of the top winner(s) vs AdamW & Muon

Saves -> `results/rgoa_v26_sweep.json` and `results/rgoa_v26_horizon.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from benchmarks.rgoa.bench_rgoa_ns_decoupled_and_scale import split_embed_and_hidden_params
from benchmarks.rgoa.bench_rgoa_ns_master import MuonHybridOptimizer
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

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_arm(
    name: str,
    kind: str,
    embed_lr: float,
    hidden_lr: float,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: Optional[float] = None,
    eval_milestones: Tuple[int, ...] = (),
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    extra = extra or {}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model("transformer_6L", device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    emb_p, hid_p = split_embed_and_hidden_params(model)
    param_groups = [
        {"params": emb_p, "lr": embed_lr},
        {"params": hid_p, "lr": hidden_lr},
    ]

    if kind == "adamw":
        opt: Any = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif kind == "muon":
        opt = MuonHybridOptimizer(model, muon_lr=hidden_lr, adam_lr=embed_lr, weight_decay=0.1, ns_steps=5)
    elif kind == "rgoa_ns":
        opt = RGOANSOptimizer(
            param_groups,
            betas=(0.9, 0.95),
            nesterov=True,
            weight_decay=0.1,
            min_weyl_numel=16384,
            max_weyl_dim0=16384,
            block_size=int(extra.get("block_size", 32)),
            ns_cadence=int(extra.get("ns_cadence", 32)),
            ns_iters=int(extra.get("ns_iters", 6)),
            ns_damping=float(extra.get("ns_damping", 0.05)),
            inv_fourth=bool(extra.get("inv_fourth", False)),
            two_sided=bool(extra.get("two_sided", True)),
            blend_alpha=float(extra.get("blend_alpha", 1.0)),
            use_simplex_gram=bool(extra.get("use_simplex_gram", True)),
            gram_source=str(extra.get("gram_source", "grad")),
            bf16_sr_state=True,
        )
    else:
        raise ValueError(kind)

    model.train()
    train_wall_s = 0.0
    wc_snap: Optional[Dict[str, float]] = None
    milestones: Dict[str, float] = {}
    ms_set = set(eval_milestones)

    for step in range(max_steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        mult = cosine_lr(step, max_steps, 1.0, warmup=max(25, max_steps // 25))
        if kind == "muon":
            opt.set_lr_scale(mult)
        else:
            opt.param_groups[0]["lr"] = embed_lr * mult
            opt.param_groups[1]["lr"] = hidden_lr * mult

        xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - t0

        step1 = step + 1
        if match_wall_s is not None and wc_snap is None and train_wall_s >= match_wall_s:
            vce_wc = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
            wc_snap = {"step": step1, "val_ce": vce_wc, "val_ppl": math.exp(min(vce_wc, 20.0))}
        if step1 in ms_set and step1 < max_steps:
            milestones[str(step1)] = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)

    vce_end = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    if wc_snap is None:
        wc_snap = {"step": max_steps, "val_ce": vce_end, "val_ppl": math.exp(min(vce_end, 20.0))}

    if hasattr(opt, "memory_summary"):
        ms = opt.memory_summary()
        opt_mb = float(ms["optimizer_state_mb"])
        opt_bpp = float(ms["bytes_per_param"])
    elif hasattr(opt, "state_bytes"):
        sb = int(opt.state_bytes())
        opt_mb = sb / (1024.0 ** 2)
        opt_bpp = sb / max(n_params, 1)
    else:
        sb = sum(
            v.numel() * v.element_size()
            for st in opt.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        opt_mb = sb / (1024.0 ** 2)
        opt_bpp = sb / max(n_params, 1)

    return {
        "name": name,
        "kind": kind,
        "embed_lr": embed_lr,
        "hidden_lr": hidden_lr,
        "extra": extra,
        "val_ce": vce_end,
        "val_ppl": math.exp(min(vce_end, 20.0)),
        "wc_val_ce": wc_snap["val_ce"],
        "wc_val_ppl": wc_snap["val_ppl"],
        "wc_step": int(wc_snap["step"]),
        "milestones": milestones,
        "train_s": train_wall_s,
        "tok_s": (max_steps * 8 * 256) / max(train_wall_s, 1e-6),
        "opt_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def warmup_kernels(device: torch.device, train_arr: np.ndarray) -> None:
    for blk in (32, 64):
        p1 = torch.nn.Parameter(torch.randn(128, 128, device=device))
        p2 = torch.nn.Parameter(torch.randn(128, device=device))
        o = RGOANSOptimizer(
            [{"params": [p2], "lr": 1e-3}, {"params": [p1], "lr": 2e-3}],
            block_size=blk,
            min_weyl_numel=64,
            ns_cadence=2,
            use_simplex_gram=True,
            bf16_sr_state=True,
        )
        for _ in range(3):
            p1.grad = torch.randn_like(p1)
            p2.grad = torch.randn_like(p2)
            o.step()
        del p1, p2, o
    m_tmp = build_model("transformer_6L", device, seed=0)
    xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
    l0.backward()
    del m_tmp, l0
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("sweep", "horizon"), default="sweep")
    parser.add_argument("--winner-json", type=str, default=None, help="Optional JSON dict of extra kwargs for horizon arm")
    parser.add_argument("--winner-hid-lr", type=float, default=3e-3)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    warmup_kernels(device, train_arr)

    if args.part == "sweep":
        print("=" * 136, flush=True)
        print(f"RGOA-NS v2.6 FRONTIER SWEEP (transformer_6L, 600 steps = 1.23M tok, {torch.cuda.get_device_name(0)})", flush=True)
        print("=" * 136, flush=True)
        print(
            f"{'Arm':34s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'CE@T':>7s} | {'Stp@T':>5s} | "
            f"{'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s} | {'PeakMB':>6s}",
            flush=True,
        )
        print("-" * 124, flush=True)

        arms: List[Tuple[str, str, float, float, Dict[str, Any]]] = [
            ("AdamW_3e-3", "adamw", 3e-3, 3e-3, {}),
            ("Base_NS_b32_d005_grad_c32", "rgoa_ns", 3e-3, 3e-3, {"block_size": 32, "ns_damping": 0.05, "ns_iters": 6, "ns_cadence": 32, "gram_source": "grad"}),
            ("MomGram_b32_d005_c32", "rgoa_ns", 3e-3, 3e-3, {"block_size": 32, "ns_damping": 0.05, "ns_iters": 6, "ns_cadence": 32, "gram_source": "momentum"}),
            ("Sharp_b32_d002_mom_c32", "rgoa_ns", 3e-3, 3e-3, {"block_size": 32, "ns_damping": 0.02, "ns_iters": 7, "ns_cadence": 32, "gram_source": "momentum"}),
            ("Sharp_b32_d001_mom_c32", "rgoa_ns", 3e-3, 3e-3, {"block_size": 32, "ns_damping": 0.01, "ns_iters": 8, "ns_cadence": 32, "gram_source": "momentum"}),
            ("Inv4_b32_d002_mom_c32", "rgoa_ns", 3e-3, 3e-3, {"block_size": 32, "ns_damping": 0.02, "ns_iters": 7, "ns_cadence": 32, "inv_fourth": True, "gram_source": "momentum"}),
            ("Cadence8_b32_d002_mom", "rgoa_ns", 3e-3, 3e-3, {"block_size": 32, "ns_damping": 0.02, "ns_iters": 7, "ns_cadence": 8, "gram_source": "momentum"}),
            ("Tile64_d005_mom_c32", "rgoa_ns", 3e-3, 3e-3, {"block_size": 64, "ns_damping": 0.05, "ns_iters": 6, "ns_cadence": 32, "gram_source": "momentum"}),
            ("Tile64_d002_mom_c16", "rgoa_ns", 3e-3, 3e-3, {"block_size": 64, "ns_damping": 0.02, "ns_iters": 7, "ns_cadence": 16, "gram_source": "momentum"}),
            ("Polar_b32_d002_inv4_lr6e3", "rgoa_ns", 3e-3, 6e-3, {"block_size": 32, "ns_damping": 0.02, "ns_iters": 7, "ns_cadence": 16, "inv_fourth": True, "gram_source": "momentum", "polar_mode": True}),
            ("Polar_b64_d002_inv4_lr6e3", "rgoa_ns", 3e-3, 6e-3, {"block_size": 64, "ns_damping": 0.02, "ns_iters": 7, "ns_cadence": 16, "inv_fourth": True, "gram_source": "momentum", "polar_mode": True}),
            ("Polar_b64_d002_inv4_lr1e2", "rgoa_ns", 3e-3, 1e-2, {"block_size": 64, "ns_damping": 0.02, "ns_iters": 7, "ns_cadence": 16, "inv_fourth": True, "gram_source": "momentum", "polar_mode": True}),
        ]

        res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "steps": 600, "arms": {}}
        adam_s: Optional[float] = None
        for name, kind, elr, hlr, ext in arms:
            r = run_arm(name, kind, elr, hlr, 600, train_arr, val_arr, device, match_wall_s=adam_s, extra=ext)
            if name == "AdamW_3e-3":
                adam_s = r["train_s"]
            res["arms"][name] = r
            print(
                f"{name:34s} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:7.4f} | {r['wc_step']:5d} | "
                f"{r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f}) | {r['peak_vram_mb']:6.1f}",
                flush=True,
            )

        out_p = REPO_ROOT / "results/rgoa_v26_sweep.json"
        out_p.write_text(json.dumps(res, indent=2))
        print(f"\nSaved -> {out_p}", flush=True)
    else:
        print("=" * 136, flush=True)
        print(f"RGOA-NS v2.6 2,000-STEP HORIZON DUEL (transformer_6L, 4.10M tok, {torch.cuda.get_device_name(0)})", flush=True)
        print("=" * 136, flush=True)
        print(
            f"{'Arm':34s} | {'CE@600':>7s} | {'CE@1200':>7s} | {'CE@2000':>7s} | {'PPL@2k':>7s} | "
            f"{'CE@T':>7s} | {'Stp@T':>5s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}",
            flush=True,
        )
        print("-" * 128, flush=True)

        arms_h = [
            ("AdamW_3e-3", "adamw", 3e-3, 3e-3, {}),
            ("MuonTF32_0.02", "muon", 3e-3, 2e-2, {}),
            ("RGOA_NS_v25_Base", "rgoa_ns", 3e-3, 3e-3, {"block_size": 32, "ns_damping": 0.05, "ns_iters": 6, "ns_cadence": 32, "gram_source": "grad"}),
            ("RGOA_v26_Tile64_d001_c16", "rgoa_ns", 3e-3, 3e-3, {"block_size": 64, "ns_damping": 0.01, "ns_iters": 8, "ns_cadence": 16, "gram_source": "momentum"}),
            ("RGOA_v26_Tile64_d001_c8", "rgoa_ns", 3e-3, 3e-3, {"block_size": 64, "ns_damping": 0.01, "ns_iters": 8, "ns_cadence": 8, "gram_source": "momentum"}),
        ]
        res_h: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "steps": 2000, "arms": {}}
        adam_s_h: Optional[float] = None
        for name, kind, elr, hlr, ext in arms_h:
            r = run_arm(
                name, kind, elr, hlr, 2000, train_arr, val_arr, device,
                match_wall_s=adam_s_h, eval_milestones=(600, 1200), extra=ext,
            )
            if name == "AdamW_3e-3":
                adam_s_h = r["train_s"]
            res_h["arms"][name] = r
            c6 = r["milestones"].get("600", float("nan"))
            c12 = r["milestones"].get("1200", float("nan"))
            print(
                f"{name:34s} | {c6:7.4f} | {c12:7.4f} | {r['val_ce']:7.4f} | {r['val_ppl']:7.2f} | "
                f"{r['wc_val_ce']:7.4f} | {r['wc_step']:5d} | {r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )

        out_p = REPO_ROOT / "results/rgoa_v26_horizon.json"
        out_p.write_text(json.dumps(res_h, indent=2))
        print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
