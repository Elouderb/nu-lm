"""5D Universal Encoding Integration Duel on `RON-v5` (`d=256, 4L x 2 = 8 eff. layers`, 600 steps, `RGOANSOptimizer`).

Compares 4 clean arms built on our verified 5D Triton kernels (`ron/triton_5d_kernels.py`):
  1. `RONv5_CausalDepth_Base`       : Promoted `RON-v5` + `Causal_MacroDepth` (`depth_trajectory_mode="causal_kgram"`)
  2. `RONv5_Decoder_Nilpotent8`     : 1-launch register-resident `8x8` Nilpotent `(I - Q(K))^{-1}` at decoder only!
  3. `RONv5_Causal_Plus_Nilp8`      : Causal boundaries (`k=2..7`) + 1-launch fused `8x8` Nilpotent `(I - Q(K))^{-1}` decoder!
  4. `RONv5_Causal_Nilp8_PolyLogic` : + 5-way division-free `F_{5, q}` Boolean Interaction & Analytical Mobius Dropout (`rho=0.85`)!

Saves -> `results/rgoa_5d_integration_ronv5.json`.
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
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.five_d_integration import RONv5FiveDModel
from ron.mixers import KDAMixer
from ron.model import RONConfig, RONModel
from ron.phiq_kda import PhiQKDAMixer

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_5d_arm(mode: str, device: torch.device, seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    need_causal = mode in ("base", "causal_plus_nilp8", "causal_nilp8_poly", "causal_nilp8_phiqkda")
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
        loop_repeats=2,
        loop_pass2_init=1.0,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=16,
        depth_trajectory_mode="causal_kgram" if need_causal else "none",
    )
    base = RONModel(cfg).to(device)
    if mode == "base":
        return base
    if mode == "decoder_nilp8":
        return RONv5FiveDModel(base, nilpotent_mode="decoder_nilp8", use_poly_logic=False).to(device)
    if mode == "causal_plus_nilp8":
        # Remove unused base decoder_kgram/oct since NilpotentDepth8Condenser replaces them cleanly!
        base.depth_decoder_kgram = None
        base.depth_decoder_oct = None
        return RONv5FiveDModel(base, nilpotent_mode="causal_plus_nilp8", use_poly_logic=False).to(device)
    if mode == "causal_nilp8_poly":
        base.depth_decoder_kgram = None
        base.depth_decoder_oct = None
        return RONv5FiveDModel(base, nilpotent_mode="causal_plus_nilp8", use_poly_logic=True, rho_train=0.85).to(device)
    if mode == "causal_nilp8_phiqkda":
        base.depth_decoder_kgram = None
        base.depth_decoder_oct = None
        for idx, blk in enumerate(base.blocks):
            if isinstance(blk.mixer, KDAMixer):
                torch.manual_seed(seed + 800 + idx * 17)
                torch.cuda.manual_seed_all(seed + 800 + idx * 17)
                blk.mixer = PhiQKDAMixer(256, 4, chunk_size=32, decouple_erase=True, phiq_out_gate=True, phiq_decay=False).to(device)
        return RONv5FiveDModel(base, nilpotent_mode="causal_plus_nilp8", use_poly_logic=False).to(device)
    raise ValueError(mode)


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
    model = build_5d_arm(mode, device, seed=42)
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
    if isinstance(model, RONv5FiveDModel):
        if model.nilp8 is not None:
            diag["nilp8"] = model.nilp8.last_diag
        if model.poly_gates is not None:
            diag["poly_L0"] = model.poly_gates[0].last_diag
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
    print(f"5D INTEGRATION DUEL: NILPOTENT (I-Q)^-1 DEPTH-8 + F_{{5,q}} POLY-LOGIC & MOBIUS DROPOUT (RON-v5, {steps} stp)")
    print("=" * 116)
    print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
    print("-" * 116)

    results = []
    base_ce = None
    for name, mode in [
        ("RONv5_CausalDepth_Base",       "base"),
        ("RONv5_Decoder_Nilpotent8",     "decoder_nilp8"),
        ("RONv5_Causal_Plus_Nilp8",      "causal_plus_nilp8"),
        ("RONv5_Causal_Nilp8_PolyLogic", "causal_nilp8_poly"),
        ("RONv5_Causal_Nilp8_PhiQKDA",   "causal_nilp8_phiqkda"),
    ]:
        r = run_arm(name, mode, steps, train_arr, val_arr, device)
        if base_ce is None:
            base_ce = r["val_ce"]
        r["delta_ce"] = r["val_ce"] - base_ce
        results.append(r)
        print(
            f"{name:<30} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
            f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
            f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
            flush=True,
        )
        if r["diag"]:
            print(f"   diag: {r['diag']}", flush=True)

    out_path = REPO_ROOT / "results/rgoa_5d_integration_ronv5.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"steps": steps, "results": results}, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
