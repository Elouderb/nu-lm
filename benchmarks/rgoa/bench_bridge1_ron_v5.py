"""Bridge #1 GPU LM Duel on `RON-v5` (`d=256, 4L x 2 = 8 eff. layers`, `600 steps = 1.23M tok`, `RGOA_NS5_SG_sharp`).

Clean 4-arm iso-parameter ablation:
  1. `RONv5_Base`           : Unmodified `ron_v5_256` + `RGOANSOptimizer` (champion defaults: `d=0.05, b=1.0, c=32, SG`)
  2. `RONv5 + O8_NS_Bridge` : Bridge 1A — exact `OPT-57` 3-step NS `O(8)` projection on all 4 bridges (`b_entry, edge_mf, edge_hq, b_exit`)
  3. `RONv5 + CenterOddRes` : Bridge 1B — Paper 7/8 natively odd 1-solve `CenterGaugeOddPhiQResidual` replacing 4-solve `PhiQHyperopResidual`
  4. `RONv5 + O8 + OddRes`  : Bridge 1A + Bridge 1B stacked!

Saves -> `results/rgoa_bridge1_ron_v5.json`.
"""

from __future__ import annotations

import argparse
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
from ron.bridge_upgrades import (
    CenterGaugeOddPhiQResidual,
    O8OrthogonalAdjointEdge,
    O8OrthogonalExtendedBridge,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "results/rgoa_bridge1_ron_v5.json"


def build_bridge1_model(mode: str, device: torch.device, seed: int = 42) -> nn.Module:
    model = build_model("ron_v5_256", device, seed=seed)
    use_o8 = mode in ("o8_only", "o8_and_odd")
    use_odd = mode in ("odd_only", "o8_and_odd")

    for blk in model.blocks:
        if use_o8:
            blk.b_entry = O8OrthogonalExtendedBridge(blk.b_entry, n_iters=3).to(device)
            blk.b_exit = O8OrthogonalExtendedBridge(blk.b_exit, n_iters=3).to(device)
            blk.edge_mf = O8OrthogonalAdjointEdge(blk.edge_mf, n_iters=3).to(device)
            blk.edge_hq = O8OrthogonalAdjointEdge(blk.edge_hq, n_iters=3).to(device)
        if use_odd:
            new_gates = []
            for old_g in blk.comp_gates:
                ng = CenterGaugeOddPhiQResidual(
                    old_g.d_model, max_visits=old_g.max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16
                ).to(device)
                with torch.no_grad():
                    ng.q_logits.copy_(old_g.q_logits)
                    ng.gamma.copy_(old_g.gamma)
                    ng.q_down.weight.copy_(old_g.q_down.weight)
                    ng.q_up.weight.copy_(old_g.q_up.weight)
                new_gates.append(ng)
            blk.comp_gates = nn.ModuleList(new_gates)

            old_o = blk.out_res
            no = CenterGaugeOddPhiQResidual(
                old_o.d_model, max_visits=old_o.max_visits, init_gamma=1.0, init_q=0.25, dynamic_q=True, gate_rank=16
            ).to(device)
            with torch.no_grad():
                no.q_logits.copy_(old_o.q_logits)
                no.gamma.copy_(old_o.gamma)
                no.q_down.weight.copy_(old_o.q_down.weight)
                no.q_up.weight.copy_(old_o.q_up.weight)
            blk.out_res = no
    return model


def run_arm(
    name: str,
    mode: str,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_bridge1_model(mode, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Champion RGOA_NS5_SG_sharp defaults!
    opt = RGOANSOptimizer(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)

    model.train()
    train_wall_s = 0.0
    for step in range(max_steps):
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()

        cur_lr = cosine_lr(step, max_steps, 3e-3, warmup=25)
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
        train_wall_s += time.perf_counter() - ts0

    vce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    ms = opt.memory_summary()
    return {
        "name": name,
        "mode": mode,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_wall_s,
        "tok_s": (max_steps * 8 * 256) / max(train_wall_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "opt_mb": ms["optimizer_state_mb"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fused-verify", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    # Warmup
    for md in ("base", "o8_and_odd"):
        m = build_bridge1_model(md, device, seed=0)
        xb, yb = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l, _ = m(xb, targets=yb, sync_stats=False)
        l.backward()
        del m, l
    torch.cuda.empty_cache()

    if args.fused_verify:
        arms = [
            ("RONv5_Base+NS5_SG_sharp", "base"),
            ("RONv5+Fused_CenterOdd", "odd_only"),
            ("RONv5+Fused_O8+CenterOdd", "o8_and_odd"),
        ]
        out_path = REPO_ROOT / "results/rgoa_bridge1_fused_ron_v5.json"
    else:
        arms = [
            ("RONv5_Base+NS5_SG_sharp", "base"),
            ("RONv5+O8_NS_Bridge", "o8_only"),
            ("RONv5+CenterOddRes", "odd_only"),
            ("RONv5+O8_NS+CenterOdd", "o8_and_odd"),
        ]
        out_path = OUT_JSON
    print("=" * 118, flush=True)
    print(f"BRIDGE #1 DUEL: O(8) NS BRIDGES + PAPER 7/8 CENTER-GAUGE ODD RESIDUAL (RON-v5 d=256 4Lx2, 600 steps, {torch.cuda.get_device_name(0)})", flush=True)
    print("=" * 118, flush=True)
    print(f"{'Arm':26s} | {'Params':>8s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'Tok/s':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s}", flush=True)
    print("-" * 92, flush=True)

    res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
    for name, mode in arms:
        r = run_arm(name, mode, 600, train_arr, val_arr, device)
        res["arms"][name] = r
        print(
            f"{name:26s} | {r['n_params']/1e6:7.3f}M | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | "
            f"{r['tok_s']:6.0f} | {r['train_s']:7.2f} | {r['peak_vram_mb']:6.1f}",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
