"""Scale Check (`RON-v5 d=512 8L×2 = 44.2M`) + `R=3` Loop Check (`RON-v5 d=256 4L×3 = 12 eff. layers`).

Part A (`--part scale44m`, ~11 min):
  Tests `Fused_OctonionGate` + `Causal_MacroDepth_All` at 44M scale (16 eff. layers, B=4 T=256, 250 steps):
    1. `RONv5_44M_Base`
    2. `RONv5_44M_OctonionGate`     (0 extra params)
    3. `RONv5_44M_Oct+CausalDepth`  (+0.6% params)

Part B (`--part r3`, ~10 min):
  Tests whether `Causal_MacroDepth` unlocks 3rd-pass loop refinement (`R=3`, 12 macro-stages, d=256, 600 steps):
    1. `RONv5_256_Oct_R3_Base`
    2. `RONv5_256_Oct_R3_CausalDepth`

Saves -> `results/rgoa_scale44m_and_r3.json`.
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

from benchmarks.rgoa.bench_rgoa_ns_decoupled_and_scale import build_ron_v5_512
from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.depth_trajectory import RONv5DepthTrajectoryModel
from ron.model import RONConfig, RONModel

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_44m_model(mode: str, device: torch.device, seed: int = 42) -> nn.Module:
    m = build_ron_v5_512(device, seed=seed)
    if mode in ("oct", "oct_depth"):
        for blk in m.blocks:
            blk.e_quat.use_octonion_gate = True
            blk.e_split.use_octonion_gate = True
    if mode == "oct_depth":
        m = RONv5DepthTrajectoryModel(m, mode="causal_kgram").to(device)
    return m


def build_r3_model(use_depth: bool, device: torch.device, seed: int = 42) -> nn.Module:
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
        loop_repeats=3,
        loop_pass2_init=1.0,
        max_visits=3,
        residual_mode="phiq_hyperop",
        residual_gate_rank=16,
    )
    m: nn.Module = RONModel(cfg).to(device)
    for blk in m.blocks:
        blk.e_quat.use_octonion_gate = True
        blk.e_split.use_octonion_gate = True
    if use_depth:
        m = RONv5DepthTrajectoryModel(m, mode="causal_kgram").to(device)
    return m


def run_train(
    name: str,
    model: nn.Module,
    steps: int,
    batch_size: int,
    peak_lr: float,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    val_batches: int = 48,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = RGOANSOptimizer(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1)
    model.train()
    train_s = 0.0
    warmup = max(25, steps // 25)
    for step in range(steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        cur_lr = cosine_lr(step, steps, peak_lr, warmup=warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, batch_size, 256, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize(device)
        train_s += time.perf_counter() - t0

    vce = evaluate_val(model, val_arr, device, n_batches=val_batches, batch_size=batch_size, seq_len=256)
    diag: Dict[str, Any] = {}
    if isinstance(model, RONv5DepthTrajectoryModel) and model.decoder_kgram is not None:
        diag["decoder_kgram"] = model.decoder_kgram.last_diag
    return {
        "name": name,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_s,
        "tok_s": (steps * batch_size * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "diag": diag,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("scale44m", "r3", "both"), default="both")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    out: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "scale44m": [], "r3": []}

    if args.part in ("scale44m", "both"):
        print("=" * 116)
        print("PART A: 44M SCALE CHECK (RON-v5 d=512, 8L x 2 = 16 eff. layers, B=4 T=256, 250 steps, RGOANS lr=2e-3)")
        print("=" * 116)
        print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        base_ce = None
        for name, mode in [
            ("RONv5_44M_Base",             "base"),
            ("RONv5_44M_OctonionGate",     "oct"),
            ("RONv5_44M_Oct+CausalDepth",  "oct_depth"),
        ]:
            m = build_44m_model(mode, device, seed=42)
            r = run_train(name, m, steps=250, batch_size=4, peak_lr=2e-3, train_arr=train_arr, val_arr=val_arr, device=device, val_batches=48)
            if base_ce is None:
                base_ce = r["val_ce"]
            r["delta_ce"] = r["val_ce"] - base_ce
            out["scale44m"].append(r)
            print(
                f"{name:<30} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
                f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
                f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
                flush=True,
            )
            if r["diag"]:
                print(f"   diag: {r['diag']}", flush=True)
            del m
            torch.cuda.empty_cache()

    if args.part in ("r3", "both"):
        print("\n" + "=" * 116)
        print("PART B: R=3 LOOPS CHECK (RON-v5 d=256, 4L x 3 = 12 eff. layers, B=8 T=256, 600 steps, RGOANS lr=3e-3)")
        print("=" * 116)
        print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        base_ce = None
        for name, ud in [
            ("RONv5_256_Oct_R3_Base",         False),
            ("RONv5_256_Oct_R3_CausalDepth",  True),
        ]:
            m = build_r3_model(ud, device, seed=42)
            r = run_train(name, m, steps=600, batch_size=8, peak_lr=3e-3, train_arr=train_arr, val_arr=val_arr, device=device, val_batches=48)
            if base_ce is None:
                base_ce = r["val_ce"]
            r["delta_ce"] = r["val_ce"] - base_ce
            out["r3"].append(r)
            print(
                f"{name:<30} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
                f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
                f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
                flush=True,
            )
            if r["diag"]:
                print(f"   diag: {r['diag']}", flush=True)
            del m
            torch.cuda.empty_cache()

    out_path = REPO_ROOT / "results/rgoa_scale44m_and_r3.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
