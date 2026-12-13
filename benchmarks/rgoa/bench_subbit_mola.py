"""Sub-Bit MoLA-Dense (`0.099 BPW` Weyl Micro-Expert Banks + Algebraic Feedback) GPU Duel.

Two clean iso-parameter experiments (both using our champion `RGOANSOptimizer`):
  Part A (`--part ffn`, ~3 min on `transformer_6L`, 600 steps = 1.23M tok):
    Exact iso-param comparison (`<= 17.69M` params):
      1. `SwiGLU_Base`              : Dense SwiGLU (`h=704`)
      2. `SubBit_Additive_8E`       : `M=8` `0.099 BPW` micro-experts (`h_e=64`), additive residual (control)
      3. `SubBit_PhiQOut_8E`        : `M=8` `0.099 BPW` micro-experts, smooth `CenterOddPhiQ` output fold
      4. `SubBit_Sandwich_8E_Sig`   : `A_g o M o A_g` Conjugation Sandwich (`M=8`, variable-k sigmoid MoLA)
      5. `SubBit_Sandwich_8E_Smpx`  : `A_g o M o A_g` Conjugation Sandwich (`M=8`, smooth dense-simplex)
      6. `SubBit_Sandwich_16E_Sig`  : `A_g o M o A_g` Conjugation Sandwich (`M=16`, `H_bank=1024`, iso-param!)

  Part B (`--part ronv5`, ~12 min on `RON-v5 d=256 4Lx2`, 600 steps = 1.23M tok):
    Exact iso-param comparison (`<= 15.54M` params) plugging `0.099 BPW` micro-experts directly into
    `RON-v5`'s 4-algebra core:
      1. `RONv5_Base`               : Standard `ron_v5_256` (`15.537M`)
      2. `RONv5_SubBit_RecipInj`    : `M=8` `0.099 BPW` bank injecting directly into `Herm <-> Quat` loop + Tick 2 readout
      3. `RONv5_SubBit_Sandwich`    : `M=8` `0.099 BPW` Conjugation Sandwich `A_g o RONv5 o A_g`

Saves -> `results/rgoa_subbit_mola_ffn.json` and `results/rgoa_subbit_mola_ronv5.json`.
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
import torch.nn.functional as F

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
from ron.model import RONConfig, RONModel
from ron.subbit_mola import RONv5SubBitMoLABlock, SubBitMoLAAlgebraicFFN

REPO_ROOT = Path(__file__).resolve().parents[2]


class _CompactSwiGLU(nn.Module):
    """Exact same SwiGLU FFN as `transformer_6L` with customizable hidden dim for strict iso-param parity."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def build_ffn_arm_model(
    mode: str,
    device: torch.device,
    seed: int = 42,
) -> nn.Module:
    model = build_model("transformer_6L", device, seed=seed)
    if mode == "base":
        return model

    # Base transformer_6L has d=256, hidden_dim=688 or 704; inspect actual hidden_dim!
    base_hid = model.blocks[0].ffn.w_down.in_features
    d_model = model.blocks[0].ffn.w_down.out_features

    cfg_map = {
        # (n_experts, expert_hidden, coupling, router_type, trim_hid)
        "additive_8e":      (8,  64, "additive", "sigmoid", 32),
        "phiq_out_8e":      (8,  64, "phiq_out", "sigmoid", 48),
        "sandwich_8e_sig":  (8,  64, "sandwich", "sigmoid", 64),
        "sandwich_8e_smpx": (8,  64, "sandwich", "simplex", 64),
        "sandwich_16e_sig": (16, 64, "sandwich", "sigmoid", 96),
    }
    n_exp, h_e, coupling, rtype, trim = cfg_map[mode]
    h_main = ((base_hid - trim) // 32) * 32

    for idx, blk in enumerate(model.blocks):
        torch.manual_seed(seed + 700 + idx * 29)
        torch.cuda.manual_seed_all(seed + 700 + idx * 29)
        main_ffn = _CompactSwiGLU(d_model, h_main)
        blk.ffn = SubBitMoLAAlgebraicFFN(
            d_model=d_model,
            main_ffn=main_ffn,
            n_experts=n_exp,
            expert_hidden=h_e,
            coupling=coupling,
            router_type=rtype,
            hetero_dft=True,
            seed=seed + 900 + idx * 31,
            max_visits=1,
        ).to(device)
    return model


def build_ronv5_arm_model(mode: str, device: torch.device, seed: int = 42) -> nn.Module:
    if mode == "base":
        return build_model("ron_v5_256", device, seed=seed)
    if mode == "octonion_gate":
        model = build_model("ron_v5_256", device, seed=seed)
        for blk in model.blocks:
            blk.e_quat.use_octonion_gate = True
            blk.e_split.use_octonion_gate = True
        return model

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Trim h_weyl (1024 -> 768) and h_quad (640 -> 512) to free ~73.7k/layer -> exact iso-param (<=15.537M)
    # and strictly LESS deployed memory when adding M=16 0.099-BPW micro-experts (H_bank=1024)!
    cfg = RONConfig(
        vocab_size=50257,
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=256,
        block_type="post_transformer_120u",
        v5_h_weyl=768,
        v5_h_herm=320,
        v5_h_quad=512,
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
    )
    model = RONModel(cfg).to(device)
    if mode in ("stacked_oct", "stacked_oct_bank"):
        for blk in model.blocks:
            blk.e_quat.use_octonion_gate = True
            blk.e_split.use_octonion_gate = True
    wrap_mode = "recip_inject" if mode == "recip_inject" else "sandwich"
    bank_oct = (mode == "stacked_oct_bank")
    new_blocks = nn.ModuleList()
    for idx, blk in enumerate(model.blocks):
        new_blocks.append(
            RONv5SubBitMoLABlock(
                blk,
                n_experts=16,
                expert_hidden=64,
                mode=wrap_mode,
                router_type="simplex",
                hetero_dft=True,
                use_octonion_gate=bank_oct,
                seed=seed + 1100 + idx * 37,
            ).to(device)
        )
    model.blocks = new_blocks
    return model


def train_and_eval(
    name: str,
    model: nn.Module,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    val_batches: int = 48,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Keep bank's B_ternary weight_decay=0.0 (matching train.py's ternary STE convention)
    bank_tern = []
    other_p = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bank." in pname and "B_ternary" in pname:
            bank_tern.append(p)
        else:
            other_p.append(p)
    pgs = [{"params": other_p, "lr": 3e-3, "weight_decay": 0.1}]
    if bank_tern:
        pgs.append({"params": bank_tern, "lr": 3e-3, "weight_decay": 0.0})
    opt = RGOANSOptimizer(pgs, betas=(0.9, 0.95))
    model.train()
    train_s = 0.0
    for step in range(max_steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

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
        train_s += time.perf_counter() - t0

    vce = evaluate_val(model, val_arr, device, n_batches=val_batches, batch_size=8, seq_len=256)
    ms = opt.memory_summary()
    return {
        "name": name,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_s,
        "tok_s": (max_steps * 8 * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "opt_mb": ms["optimizer_state_mb"],
    }


def run_ffn_duel(train_arr: np.ndarray, val_arr: np.ndarray, device: torch.device, steps: int = 600) -> None:
    print("=" * 116)
    print(f"PART A: SUB-BIT MoLA-DENSE (0.099 BPW WEYL MICRO-EXPERTS) FFN DUEL (transformer_6L, {steps} steps, RGOANS)")
    print("=" * 116)
    print(f"{'Arm':<28} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
    print("-" * 116)

    arms = [
        ("SwiGLU_Base",             "base"),
        ("SubBit_Additive_8E",      "additive_8e"),
        ("SubBit_PhiQOut_8E",       "phiq_out_8e"),
        ("SubBit_Sandwich_8E_Sig",  "sandwich_8e_sig"),
        ("SubBit_Sandwich_8E_Smpx", "sandwich_8e_smpx"),
        ("SubBit_Sandwich_16E_Sig", "sandwich_16e_sig"),
    ]
    results = []
    base_ce = None
    for name, mode in arms:
        model = build_ffn_arm_model(mode, device, seed=42)
        res = train_and_eval(name, model, steps, train_arr, val_arr, device, val_batches=48)
        res["mode"] = mode
        if base_ce is None:
            base_ce = res["val_ce"]
        dce = res["val_ce"] - base_ce
        res["delta_ce"] = dce
        results.append(res)
        print(
            f"{name:<28} | {res['n_params']/1e6:>7.3f}M | {res['val_ce']:>9.4f} | "
            f"{res['val_ppl']:>7.2f} | {res['tok_s']:>7.0f} | {res['train_s']:>7.2f} | "
            f"{res['peak_vram_mb']:>6.1f} | {dce:>+8.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "results/rgoa_subbit_mola_ffn.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"steps": steps, "results": results}, indent=2))
    print(f"\nSaved -> {out_path}\n", flush=True)


def run_ronv5_duel(train_arr: np.ndarray, val_arr: np.ndarray, device: torch.device, steps: int = 600) -> None:
    print("=" * 116)
    print(f"PART B: SUB-BIT MoLA-DENSE ON RON-v5 (d=256, 4Lx2, {steps} steps, ISO-PARAM, RGOANS)")
    print("=" * 116)
    print(f"{'Arm':<28} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
    print("-" * 116)

    arms = [
        ("RONv5_Base",                 "base"),
        ("RONv5_Fused_OctonionGate",   "octonion_gate"),
        ("RONv5_SubBit16E_RecipInj",   "recip_inject"),
        ("RONv5_SubBit16E_Sandwich",   "sandwich"),
    ]
    results = []
    base_ce = None
    for name, mode in arms:
        model = build_ronv5_arm_model(mode, device, seed=42)
        res = train_and_eval(name, model, steps, train_arr, val_arr, device, val_batches=48)
        res["mode"] = mode
        if base_ce is None:
            base_ce = res["val_ce"]
        dce = res["val_ce"] - base_ce
        res["delta_ce"] = dce
        results.append(res)
        print(
            f"{name:<28} | {res['n_params']/1e6:>7.3f}M | {res['val_ce']:>9.4f} | "
            f"{res['val_ppl']:>7.2f} | {res['tok_s']:>7.0f} | {res['train_s']:>7.2f} | "
            f"{res['peak_vram_mb']:>6.1f} | {dce:>+8.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "results/rgoa_subbit_mola_ronv5.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"steps": steps, "results": results}, indent=2))
    print(f"\nSaved -> {out_path}\n", flush=True)


def run_stacked_duel(train_arr: np.ndarray, val_arr: np.ndarray, device: torch.device, steps: int = 600) -> None:
    print("=" * 116)
    print(f"PART C: STACKED OCTONION-GATE + SUB-BIT 16E SANDWICH ON RON-v5 (d=256, 4Lx2, {steps} steps, RGOANS)")
    print("=" * 116)
    print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
    print("-" * 116)

    arms = [
        ("RONv5_Fused_OctonionGate",    "octonion_gate"),
        ("RONv5_OctGate+SubBit16E",     "stacked_oct"),
        ("RONv5_OctGate+OctSubBit16E",  "stacked_oct_bank"),
    ]
    results = []
    ref_ce = 6.1836  # exact RONv5_Base from Part B (same seed=42)
    for name, mode in arms:
        model = build_ronv5_arm_model(mode, device, seed=42)
        res = train_and_eval(name, model, steps, train_arr, val_arr, device, val_batches=48)
        res["mode"] = mode
        dce = res["val_ce"] - ref_ce
        res["delta_vs_base"] = dce
        results.append(res)
        print(
            f"{name:<30} | {res['n_params']/1e6:>7.3f}M | {res['val_ce']:>9.4f} | "
            f"{res['val_ppl']:>7.2f} | {res['tok_s']:>7.0f} | {res['train_s']:>7.2f} | "
            f"{res['peak_vram_mb']:>6.1f} | {dce:>+8.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "results/rgoa_stacked_oct_subbit_ronv5.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"steps": steps, "ref_base_ce": ref_ce, "results": results}, indent=2))
    print(f"\nSaved -> {out_path}\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("ffn", "ronv5", "stacked", "both"), default="ffn")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    if args.part in ("ffn", "both"):
        run_ffn_duel(train_arr, val_arr, device, steps=args.steps)
    if args.part in ("ronv5", "both"):
        run_ronv5_duel(train_arr, val_arr, device, steps=args.steps)
    if args.part == "stacked":
        run_stacked_duel(train_arr, val_arr, device, steps=args.steps)


if __name__ == "__main__":
    main()
