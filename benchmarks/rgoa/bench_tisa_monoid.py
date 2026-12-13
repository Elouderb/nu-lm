"""5th Sub-Bit Algebra Duel: TISA Language-Monoid (`{I, P^2=P, N^2=I, D^2=0}`) vs Existing 0.396-BPW Algebras + RON-v5!

Part A (`--part ffn`, ~3 min, standalone 6L `transformer_6L` with ALL 6 FFNs replaced by 0.396-BPW algebraic heads, h=1024, 600 stp):
  Exact iso-param & iso-BPW comparison across all 4x4 sub-bit algebras (`RGOANSOptimizer`):
    1. `SubBit_Quat`             : Hamilton Quaternions (elliptic division algebra)
    2. `SubBit_SplitQuat`        : Split-Quaternions M_2(R) (hyperbolic boosts)
    3. `SubBit_Hermitian_PhiQ`   : Hermitian Pauli + Construction A Phi_q
    4. `SubBit_TISA_SwiGLU`      : NEW TISA Language-Monoid `{I, P^2=P, N^2=I, D^2=0}` + SwiGLU
    5. `SubBit_TISA_PolyLogic`   : NEW TISA Language-Monoid + division-free `F_{2,q}` Twisted-Leibniz Boolean gate!

Part B (`--part ronv5`, ~10 min, strict iso-param 5th-Algebra integration inside `RON-v5 + CausalDepth`, d=256 4L x 2):
  Compares 4-algebra `RON-v5 + CausalDepth` (`15.67M`) vs 5-algebra `RON-v5 + TISA_Monoid + H_wht Bridge` (`<=15.67M` iso-param!)

Saves -> `results/rgoa_tisa_monoid_duel.json`.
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
from ron.hetero_moe import AlgebraicExpertHead
from ron.model import RONConfig, RONModel
from ron.motif_bridge import ExtendedCanonicalBridge
from ron.residual_gates import PhiQHyperopResidual
from ron.tisa_monoid_ffn import TISAMonoidExpertHead

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_ffn_algebra_model(kind: str, device: torch.device, seed: int = 42) -> RONModel:
    model = build_model("transformer_6L", device, seed=seed)
    for idx, blk in enumerate(model.blocks):
        torch.manual_seed(seed + 600 + idx * 23)
        torch.cuda.manual_seed_all(seed + 600 + idx * 23)
        if kind in ("quat", "split_quat", "hermitian_phiq"):
            blk.ffn = AlgebraicExpertHead(256, 1024, spec=kind, seed=seed + idx * 31, fused_gate_up=True).to(device)
        elif kind == "tisa_swiglu":
            blk.ffn = TISAMonoidExpertHead(256, 1024, gate_mode="swiglu", seed=seed + idx * 31).to(device)
        elif kind == "tisa_poly":
            blk.ffn = TISAMonoidExpertHead(256, 1024, gate_mode="poly_logic", rho_train=0.90, seed=seed + idx * 31).to(device)
        else:
            raise ValueError(kind)
    return model


class RONv5With5thTISA(nn.Module):
    """Wraps a `PostTransformer120UQuadBlock` adding 5th algebra `TISA Language-Monoid` + `H_wht` bridge!"""

    def __init__(self, base_blk: nn.Module, h_tisa: int = 256, gate_mode: str = "swiglu", seed: int = 42) -> None:
        super().__init__()
        self.blk = base_blk
        D = base_blk.d_model
        mv = base_blk.max_visits
        self.b_tisa = ExtendedCanonicalBridge(D, temporal_mode="none", include_wht=True, max_visits=mv)
        with torch.no_grad():
            self.b_tisa.visit_bias[:, 0].fill_(0.10)
            self.b_tisa.visit_bias[:, 5].fill_(0.35)  # Gentle Walsh-Hadamard H_wht prior!
        self.e_tisa = TISAMonoidExpertHead(D, h_tisa, gate_mode=gate_mode, rho_train=0.90, seed=seed, max_visits=mv)
        self.alpha_tisa = nn.Parameter(torch.full((mv,), 0.25))
        self.comp_tisa = PhiQHyperopResidual(D, max_visits=mv, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
        self.tisa_gate = nn.Parameter(torch.full((mv,), 0.15))

    def forward(self, h, cos, sin, engram_raw=None, active_mask=None, state=None, visit_idx: int = 0):
        # Run exact 4-algebra + mixer block, then apply H_wht bridge -> 5th TISA Monoid algebra -> PhiQ fold!
        out4, state = self.blk(h, cos, sin, engram_raw=engram_raw, active_mask=active_mask, state=state, visit_idx=visit_idx)
        v = min(visit_idx, self.blk.max_visits - 1)
        dt = out4.dtype
        D = self.blk.d_model
        x_t = F.rms_norm(out4, (D,))
        x_br = F.rms_norm(x_t + self.alpha_tisa[v].to(dt) * self.b_tisa(x_t, x_t, visit_idx=visit_idx), (D,))
        z_tisa = self.e_tisa(x_br, visit_idx=visit_idx)
        return self.comp_tisa(out4, self.tisa_gate[v].to(dt) * z_tisa, visit_idx=visit_idx), state


def build_ronv5_5alg(use_tisa: bool, gate_mode: str, device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Trim h_quad (640 -> 512) to pay for h_tisa=256 + H_wht bridge -> EXACT iso-param!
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
        v5_h_quad=512 if use_tisa else 640,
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
    if use_tisa:
        model.blocks = nn.ModuleList(
            [RONv5With5thTISA(blk, h_tisa=192, gate_mode=gate_mode, seed=seed + 1300 + i * 37).to(device)
             for i, blk in enumerate(model.blocks)]
        )
    return model


def train_and_eval(name: str, model: nn.Module, steps: int, train_arr: np.ndarray, val_arr: np.ndarray, device: torch.device) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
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
    return {
        "name": name,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_s,
        "tok_s": (steps * 8 * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("ffn", "ronv5", "swap", "both"), default="both")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    out: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "ffn": [], "ronv5": []}

    if args.part in ("ffn", "both"):
        print("=" * 116)
        print(f"PART A: 0.396-BPW SUB-BIT ALGEBRA FFN HEAD-TO-HEAD (transformer_6L h=1024, {args.steps} stp, RGOANS)")
        print("=" * 116)
        print(f"{'Arm':<26} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        base_ce = None
        for name, kind in [
            ("SubBit_Quat",           "quat"),
            ("SubBit_SplitQuat",      "split_quat"),
            ("SubBit_Hermitian_PhiQ", "hermitian_phiq"),
            ("SubBit_TISA_SwiGLU",    "tisa_swiglu"),
            ("SubBit_TISA_PolyLogic", "tisa_poly"),
        ]:
            m = build_ffn_algebra_model(kind, device, seed=42)
            r = train_and_eval(name, m, args.steps, train_arr, val_arr, device)
            if base_ce is None:
                base_ce = r["val_ce"]
            r["delta_ce"] = r["val_ce"] - base_ce
            out["ffn"].append(r)
            print(
                f"{name:<26} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
                f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
                f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

    if args.part in ("ronv5", "both"):
        print("\n" + "=" * 116)
        print(f"PART B: 5TH ALGEBRA TISA LANGUAGE-MONOID IN RON-v5 + CAUSAL DEPTH (d=256 4Lx2, ISO-PARAM, {args.steps} stp)")
        print("=" * 116)
        print(f"{'Arm':<28} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        base_ce = None
        for name, ut, gm in [
            ("RONv5_4Alg_CausalDepth",   False, "swiglu"),
            ("RONv5_5Alg_TISA_SwiGLU",   True,  "swiglu"),
            ("RONv5_5Alg_TISA_PolyLog",  True,  "poly_logic"),
        ]:
            m = build_ronv5_5alg(ut, gm, device, seed=42)
            r = train_and_eval(name, m, args.steps, train_arr, val_arr, device)
            if base_ce is None:
                base_ce = r["val_ce"]
            r["delta_ce"] = r["val_ce"] - base_ce
            out["ronv5"].append(r)
            print(
                f"{name:<28} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
                f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
                f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

    if args.part == "swap":
        print("\n" + "=" * 116)
        print(f"PART C: 1-FOR-1 SWAP e_split (SplitQuat) -> e_tisa (TISA Monoid) ON RON-v5 + CAUSAL_NILP8 ({args.steps} stp)")
        print("=" * 116)
        print(f"{'Arm':<30} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
        print("-" * 116)
        swap_res = []
        base_ce = None
        for name, do_swap in [
            ("RONv5_Nilp8_SplitQuat",  False),
            ("RONv5_Nilp8_TISA_Swap",  True),
        ]:
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            cfg = RONConfig(
                vocab_size=50257, d_model=256, n_layers=4, n_heads=4, n_kv_heads=2, max_seq_len=256,
                block_type="post_transformer_120u", v5_h_weyl=1024, v5_h_herm=320, v5_h_quad=640,
                mixer_type="ron_v4_quad_mla", mla_kv_latent_dim=32, kda_chunk_size=32, gda_chunk_size=16,
                gda_shared_rot_plane=True, mres_local_w=16, mres_strides=(8, 16), use_engram=False,
                routing_mode="loop", loop_mode="quad_triad", loop_repeats=2, loop_pass2_init=1.0,
                max_visits=2, residual_mode="phiq_hyperop", residual_gate_rank=16,
                depth_trajectory_mode="causal_nilp8",
            )
            m = RONModel(cfg).to(device)
            if do_swap:
                for i, blk in enumerate(m.blocks):
                    torch.manual_seed(42 + 939 + i * 37)
                    torch.cuda.manual_seed_all(42 + 939 + i * 37)
                    blk.e_split = TISAMonoidExpertHead(256, 640, gate_mode="swiglu", seed=42 + 939 + i * 37, max_visits=2).to(device)
            r = train_and_eval(name, m, args.steps, train_arr, val_arr, device)
            if base_ce is None:
                base_ce = r["val_ce"]
            r["delta_ce"] = r["val_ce"] - base_ce
            swap_res.append(r)
            print(
                f"{name:<30} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
                f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
                f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()
        p_out = REPO_ROOT / "results/rgoa_tisa_1for1_swap_ronv5.json"
        p_out.write_text(json.dumps({"steps": args.steps, "results": swap_res}, indent=2))
        print(f"\nSaved -> {p_out}", flush=True)
        return

    out_path = REPO_ROOT / "results/rgoa_tisa_monoid_duel.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
