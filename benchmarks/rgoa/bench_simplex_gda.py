"""Benchmark: Replacing All KDA & GDA Mixers With Full-Width `Simplex ⋉ GDA` (`RGOANSOptimizer`).

Two clean GPU experiments:
  Part A (`--part pure6l`, ~4 min, 6L d=256 LM where ALL 6 layers are linear-attention, 600 steps):
    1. `Pure6L_KDA`                 : 6x `KDAMixer`
    2. `Pure6L_GDA_Joint`           : 6x `GDAMixer(mode="joint", shared_rot_plane=True)`
    3. `Pure6L_SimplexGDA_ODEOnly`  : 6x `SimplexGDAMixer(mode="joint", use_register=False)` (+0.3% params!)
    4. `Pure6L_SimplexGDA_Full`     : 6x `SimplexGDAMixer(mode="joint", use_register=True)` (ODE + 4-slot register)

  Part B (`--part ronv5_8l`, ~14 min, `RON-v5 + Causal_MacroDepth` d=256, 8L x 2 = 16 eff. layers, 600 steps):
    Replaces ALL 3 KDA/GDA blocks (`i=1 KDA, i=4 GDA, i=7 KDA`) inside `RON-v5`:
    1. `RONv5_8L_Depth_KDA+GDA`     : Promoted `RON-v5 + Causal_MacroDepth` (2 KDA + 1 GDA)
    2. `RONv5_8L_Depth_AllSimGDA`   : All 3 replaced with `SimplexGDAMixer(use_register=False)`
    3. `RONv5_8L_Depth_AllSimGDAReg`: All 3 replaced with `SimplexGDAMixer(use_register=True)`

Saves -> `results/rgoa_simplex_gda_duel.json`.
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
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.gda import GDAMixer
from ron.mixers import KDAMixer
from ron.model import RONConfig, RONModel
from ron.simplex_gda import SimplexGDAMixer

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_pure6l_model(mixer_kind: str, device: torch.device, seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=50257,
        d_model=256,
        n_layers=6,
        n_heads=4,
        max_seq_len=256,
        mixer_type="kda",
        kda_chunk_size=32,
        ffn_op="dense",
        routing_mode="static",
        use_engram=False,
    )
    model = RONModel(cfg).to(device)
    if mixer_kind == "kda":
        return model
    for idx, blk in enumerate(model.blocks):
        torch.manual_seed(seed + 300 + idx * 19)
        torch.cuda.manual_seed_all(seed + 300 + idx * 19)
        if mixer_kind == "gda_joint":
            blk.mixer = GDAMixer(256, 4, chunk_size=16, mode="joint", shared_rot_plane=True).to(device)
        elif mixer_kind == "simgda_ode":
            blk.mixer = SimplexGDAMixer(256, 4, chunk_size=16, mode="joint", shared_rot_plane=True, use_register=False).to(device)
        elif mixer_kind == "simgda_full":
            blk.mixer = SimplexGDAMixer(256, 4, chunk_size=16, mode="joint", shared_rot_plane=True, use_register=True).to(device)
        else:
            raise ValueError(mixer_kind)
    return model


def build_ronv5_8l_model(mode: str, device: torch.device, seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=50257,
        d_model=256,
        n_layers=8,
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
        loop_repeats=2,
        loop_pass2_init=1.0,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=16,
        depth_trajectory_mode="causal_kgram",
    )
    model = RONModel(cfg).to(device)
    if mode == "base":
        return model

    if mode == "all_gda_joint":
        for idx, blk in enumerate(model.blocks):
            if isinstance(blk.mixer, KDAMixer):
                torch.manual_seed(seed + 500 + idx * 23)
                torch.cuda.manual_seed_all(seed + 500 + idx * 23)
                blk.mixer = GDAMixer(256, 4, chunk_size=16, mode="joint", shared_rot_plane=True).to(device)
        return model

    use_reg = (mode == "all_simgda_reg")
    for idx, blk in enumerate(model.blocks):
        if isinstance(blk.mixer, (KDAMixer, GDAMixer)):
            torch.manual_seed(seed + 500 + idx * 23)
            torch.cuda.manual_seed_all(seed + 500 + idx * 23)
            blk.mixer = SimplexGDAMixer(
                256, 4, chunk_size=16, mode="joint", shared_rot_plane=True, use_register=use_reg
            ).to(device)
    return model


def run_train(
    name: str,
    model: nn.Module,
    steps: int,
    batch_size: int,
    peak_lr: float,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = RGOANSOptimizer(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1)
    model.train()
    train_s = 0.0
    for step in range(steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        cur_lr = cosine_lr(step, steps, peak_lr, warmup=25)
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

    vce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=batch_size, seq_len=256)
    sim_diags = []
    for blk in model.blocks:
        if isinstance(blk.mixer, SimplexGDAMixer) and blk.mixer.last_diag:
            sim_diags.append(blk.mixer.last_diag)
    return {
        "name": name,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_s,
        "tok_s": (steps * batch_size * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "sim_diag_sample": sim_diags[0] if sim_diags else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("pure6l", "ronv5_8l", "all_gda", "both"), default="both")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    out: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "pure6l": [], "ronv5_8l": []}

    if args.part in ("pure6l", "both"):
        print("=" * 116)
        print(f"PART A: PURE 6L LINEAR-ATTENTION MIXER DUEL (d=256, {args.steps} steps, RGOANS)")
        print("=" * 116)
        print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        base_ce = None
        for name, mk in [
            ("Pure6L_KDA",                "kda"),
            ("Pure6L_GDA_Joint",          "gda_joint"),
            ("Pure6L_SimplexGDA_ODEOnly", "simgda_ode"),
            ("Pure6L_SimplexGDA_Full",    "simgda_full"),
        ]:
            m = build_pure6l_model(mk, device, seed=42)
            r = run_train(name, m, steps=args.steps, batch_size=8, peak_lr=3e-3, train_arr=train_arr, val_arr=val_arr, device=device)
            if base_ce is None:
                base_ce = r["val_ce"]
            r["delta_ce"] = r["val_ce"] - base_ce
            out["pure6l"].append(r)
            print(
                f"{name:<30} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
                f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
                f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
                flush=True,
            )
            if r["sim_diag_sample"]:
                print(f"   diag(L0): {r['sim_diag_sample']}", flush=True)
            del m
            torch.cuda.empty_cache()

    if args.part in ("ronv5_8l", "both"):
        print("\n" + "=" * 116)
        print(f"PART B: RON-v5 + CAUSAL DEPTH (d=256 8L x 2 = 16 eff. layers, 2 KDA + 1 GDA -> ALL SIMPLEX-GDA, {args.steps} stp)")
        print("=" * 116)
        print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        base_ce = None
        for name, md in [
            ("RONv5_8L_Depth_KDA+GDA",      "base"),
            ("RONv5_8L_Depth_AllSimGDA",    "all_simgda"),
            ("RONv5_8L_Depth_AllSimGDAReg", "all_simgda_reg"),
        ]:
            m = build_ronv5_8l_model(md, device, seed=42)
            r = run_train(name, m, steps=args.steps, batch_size=8, peak_lr=3e-3, train_arr=train_arr, val_arr=val_arr, device=device)
            if base_ce is None:
                base_ce = r["val_ce"]
            r["delta_ce"] = r["val_ce"] - base_ce
            out["ronv5_8l"].append(r)
            print(
                f"{name:<30} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
                f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
                f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
                flush=True,
            )
            if r["sim_diag_sample"]:
                print(f"   diag(first SimGDA): {r['sim_diag_sample']}", flush=True)
            del m
            torch.cuda.empty_cache()

    if args.part == "all_gda":
        print("\n" + "=" * 116)
        print(f"PART C: RON-v5 + CAUSAL DEPTH (d=256 8L x 2, ALL-GDA_JOINT vs KDA+GDA ref=6.1496, {args.steps} stp)")
        print("=" * 116)
        print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        m = build_ronv5_8l_model("all_gda_joint", device, seed=42)
        r = run_train("RONv5_8L_Depth_AllGDA_Joint", m, steps=args.steps, batch_size=8, peak_lr=3e-3, train_arr=train_arr, val_arr=val_arr, device=device)
        r["delta_ce"] = r["val_ce"] - 6.1496
        print(
            f"{r['name']:<30} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
            f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
            f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
            flush=True,
        )
        p_out = REPO_ROOT / "results/rgoa_ronv5_8l_all_gda_joint.json"
        p_out.write_text(json.dumps({"ref_kda_gda_ce": 6.1496, "result": r}, indent=2))
        print(f"\nSaved -> {p_out}", flush=True)
        return

    out_path = REPO_ROOT / "results/rgoa_simplex_gda_duel.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
