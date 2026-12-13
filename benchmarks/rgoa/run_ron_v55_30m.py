"""30M-Token Head-to-Head Run: Latest & Greatest `RON-v5.5` (`ron_v5_post120u_512_depth`) + `RGOANSOptimizer`!

Exact apples-to-apples match to `benchmarks/eval_round50_30m_duel.py`:
  - Dataset   : `data/edu_35m_smollm2/{train,val}.bin` (SmolLM2 vocab=49,152, seq_len=512)
  - Schedule  : 7,324 steps x 4,096 tok/step = 30.00M strictly non-overlapping shuffled tokens (seed=42)
  - Eval      : Exact `Det65k` (128 x 512 tokens) at all 7 Round 50 milestones:
                800 (3.28M), 1600 (6.55M), 2441 (10M), 3662 (15M), 4883 (20M), 6104 (25M), 7324 (30M)
  - Model     : `ron_v5_post120u_512_depth` (d=512, 12L x 2 = 24 eff. layers, Round 52 2.0x Asymmetric
                FFN, Steerable Weyl-MLA + alternating KDA/GDA + MultiResCSA, 65k Engram, PhiQHyperop
                residuals, promoted `BasisProjectedBackward`, and promoted Causal Macro-Depth
                Kernel-Gram Evolution `depth_trajectory_mode="causal_kgram"`!)
  - Optimizer : `RGOANSOptimizer` (4.07 B/p, Two-Sided 32x32 Kronecker NS-6 + Simplex-Gram + BF16-SR)

Saves live JSON -> `results/ron_v55_30m_summary.json` and crash-safe checkpoints -> `results/ron_v55_d512_30m_latest.pt`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.model import RONConfig, RONModel

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_BIN = REPO_ROOT / "data/edu_35m_smollm2/train.bin"
VAL_BIN = REPO_ROOT / "data/edu_35m_smollm2/val.bin"
OUT_JSON = REPO_ROOT / "results/ron_v55_30m_summary.json"
CKPT_LATEST = REPO_ROOT / "results/ron_v55_d512_30m_latest.pt"

EVAL_STEPS = (800, 1600, 2441, 3662, 4883, 6104, 7324)

# Reference Round 50 30M numbers for live side-by-side logging
R50_REF = {
    800:  {"llama8": 329.67, "ron_r50": 247.30},
    1600: {"llama8": 216.55, "ron_r50": 173.04},
    2441: {"llama8": 173.00, "ron_r50": 141.51},
    3662: {"llama8": 131.58, "ron_r50": 114.34},
    4883: {"llama8": 107.31, "ron_r50":  98.02},
    6104: {"llama8":  93.51, "ron_r50":  88.78},
    7324: {"llama8":  87.65, "ron_r50":  84.45},
}


def build_ron_v55(device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=49152,
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        max_seq_len=512,
        block_type="post_transformer_120u",
        v5_h_weyl=2688,
        v5_h_herm=672,
        v5_h_quad=1344,
        mixer_type="ron_v4_quad_mla",
        mla_kv_latent_dim=64,
        kda_chunk_size=64,
        gda_chunk_size=32,
        gda_shared_rot_plane=True,
        mres_local_w=16,
        mres_strides=(8, 16),
        use_engram=True,
        engram_tensorized=False,
        engram_dim=64,
        engram_table_size=65536,
        engram_lean_gate=True,
        engram_layers=[0, 2, 4, 6, 8, 10],
        routing_mode="loop",
        loop_mode="quad_triad",
        loop_repeats=2,
        loop_pass2_init=1.0,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=32,
        depth_trajectory_mode="causal_kgram",
    )
    return RONModel(cfg).to(device)


def make_rgoa_opt(model: nn.Module, lr: float) -> RGOANSOptimizer:
    tern, eng, dec, nodec = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "B_ternary" in n:
            tern.append(p)
        elif "engram_store" in n:
            eng.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    groups = [
        {"params": dec, "lr": lr, "weight_decay": 0.1, "lr_mult": 1.0},
        {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if tern:
        groups.append({"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0})
    if eng:
        groups.append({"params": eng, "lr": lr * 2.0, "weight_decay": 0.0, "lr_mult": 2.0})
    return RGOANSOptimizer(groups, betas=(0.9, 0.95))


def component_param_breakdown(model: RONModel) -> Dict[str, int]:
    buckets: Dict[str, int] = {
        "tok_emb_lm_head": 0,
        "engram_tables_gates": 0,
        "mixers_mla_kda_gda_csa": 0,
        "ffn_4algebra_subbit": 0,
        "intertwiner_bridges_routers": 0,
        "phiq_comp_and_out_res": 0,
        "causal_macro_depth": 0,
        "other": 0,
    }
    for n, p in model.named_parameters():
        c = p.numel()
        if "tok_emb" in n or "lm_head" in n:
            buckets["tok_emb_lm_head"] += c
        elif "engram" in n:
            buckets["engram_tables_gates"] += c
        elif "depth_boundary" in n or "depth_decoder" in n:
            buckets["causal_macro_depth"] += c
        elif ".mixer." in n:
            buckets["mixers_mla_kda_gda_csa"] += c
        elif any(k in n for k in (".e_weyl.", ".e_herm.", ".e_quat.", ".e_split.")):
            buckets["ffn_4algebra_subbit"] += c
        elif any(k in n for k in (".b_entry.", ".b_exit.", ".edge_mf.", ".edge_hq.", ".stage_router.", ".visit_bias", ".alphas")):
            buckets["intertwiner_bridges_routers"] += c
        elif ".comp_gates." in n or ".out_res." in n:
            buckets["phiq_comp_and_out_res"] += c
        else:
            buckets["other"] += c
    return buckets


@torch.no_grad()
def det_val_ce(
    model: nn.Module,
    val_tokens: np.ndarray,
    seq_len: int = 512,
    n_seqs: int = 128,
    device: torch.device = torch.device("cuda"),
) -> float:
    model.eval()
    total_loss, total_toks = 0.0, 0
    for start in range(0, n_seqs, 4):
        end = min(start + 4, n_seqs)
        x = torch.from_numpy(
            np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(start, end)])
        ).to(device)
        y = torch.from_numpy(
            np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(start, end)])
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x, targets=None, sync_stats=False)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    model.train()
    return total_loss / max(total_toks, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=7324)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    seq_len = 512
    n_chunks = (len(train_tokens) - 2) // seq_len
    chunk_order = np.random.default_rng(42).permutation(n_chunks)

    bs = args.bs
    grad_accum = 8 // bs
    assert bs * grad_accum == 8, "eff_bs must be 8 (4096 tok/step)"

    model = build_ron_v55(device, seed=42)
    s = model.honest_summary()
    bk = component_param_breakdown(model)
    opt = make_rgoa_opt(model, lr=args.lr)
    ms = opt.memory_summary()

    print("=" * 114, flush=True)
    print(f"30M-TOKEN RUN: RON-v5.5 (`ron_v5_post120u_512_depth`) + RGOANSOptimizer | GPU={torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 114, flush=True)
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(FFN: {s['ffn_deployed_mb']:.2f} MB) | OptVRAM: {ms['optimizer_state_mb']:.1f} MB ({ms['bytes_per_param']:.2f} B/p)",
        flush=True,
    )
    print(f"  Param breakdown: { {k: round(v/1e6, 3) for k, v in bk.items() if v > 0} }", flush=True)
    print(f"  Schedule: {args.steps} steps x 4096 tok = {args.steps*4096/1e6:.2f}M tok | bs={bs} x ga={grad_accum} | lr={args.lr}", flush=True)

    start_step = 0
    curve: List[Dict[str, Any]] = []
    elapsed_prev = 0.0
    if args.resume and CKPT_LATEST.exists():
        ck = torch.load(CKPT_LATEST, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        curve = list(ck.get("curve", []))
        elapsed_prev = float(ck.get("elapsed_s", 0.0))
        print(f"  [resume] Restored step={start_step} (elapsed={elapsed_prev/60:.1f} min)", flush=True)

    # Capture fwd+bwd in static CUDA Graph (massive Windows speedup, 100% RGOANSOptimizer compatible!)
    model.train()
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    static_x = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    static_y = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    scale = 1.0 / grad_accum
    cg = None
    static_ce = None
    try:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_w, _ = model(static_x, static_y, sync_stats=False)
                    (loss_w * scale).backward()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        cg = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(cg):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss_g, stats_g = model(static_x, static_y, sync_stats=False)
                (loss_g * scale).backward()
        static_ce = stats_g["ce_tensor"]
        torch.cuda.synchronize(device)
        print("  [accel] CUDA Graph captured cleanly (fwd+bwd + Triton + RGOANSOptimizer)!", flush=True)
    except Exception as exc:
        cg = None
        print(f"  [accel] CUDA Graph skipped ({type(exc).__name__}: {str(exc)[:120]}); running eager BF16", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    warmup = 100
    eval_set = set(EVAL_STEPS)
    cursor = start_step * grad_accum * bs
    toks = start_step * 4096

    for step in range(start_step + 1, args.steps + 1):
        if step <= warmup:
            base_lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            base_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]

        opt.zero_grad(set_to_none=False)
        ce_acc = 0.0
        want_log = (step in eval_set) or (step in (1, 10, 100))
        for _ in range(grad_accum):
            c_ids = chunk_order[cursor : cursor + bs]
            cursor += bs
            bx = np.stack([train_tokens[c * seq_len : (c + 1) * seq_len].astype(np.int64) for c in c_ids])
            by = np.stack([train_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1].astype(np.int64) for c in c_ids])
            if cg is not None:
                static_x.copy_(torch.from_numpy(bx), non_blocking=True)
                static_y.copy_(torch.from_numpy(by), non_blocking=True)
                cg.replay()
                if want_log:
                    ce_acc += float(static_ce.item()) * scale
            else:
                x = torch.from_numpy(bx).to(device, non_blocking=True)
                y = torch.from_numpy(by).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_e, st_e = model(x, y, sync_stats=False)
                    (loss_e * scale).backward()
                if want_log:
                    ce_acc += float(st_e["ce_tensor"].item()) * scale
            toks += bs * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (1, 10, 100):
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            session_toks = (step - start_step) * 4096
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            eta_min = ((args.steps - step) * 4096 / max(session_toks / max(dt, 1e-6), 1.0)) / 60.0
            print(
                f"  step {step:4d}/{args.steps} | train_ce={ce_acc:.4f} | {session_toks/max(dt,1e-6):6.0f} tok/s | "
                f"peak={peak_mb:.0f}MB | ETA~{eta_min:.1f}m",
                flush=True,
            )
        elif step in eval_set:
            torch.cuda.synchronize(device)
            dt = elapsed_prev + (time.perf_counter() - t0)
            session_dt = time.perf_counter() - t0
            session_toks = (step - start_step) * 4096
            cur_tok_s = session_toks / max(session_dt, 1e-6)
            val_ce = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
            val_ppl = round(math.exp(min(val_ce, 20.0)), 2)
            tok_m = round(toks / 1e6, 2)
            peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
            ref = R50_REF.get(step, {})
            ref_str = (
                f" | vs R50_RON={val_ppl - ref['ron_r50']:+.2f} PPL | vs Llama8={val_ppl - ref['llama8']:+.2f} PPL"
                if ref
                else ""
            )
            diag_kg = model.depth_decoder_kgram.last_diag if model.depth_decoder_kgram is not None else {}
            print(
                f"  [EVAL] step {step:4d} ({tok_m:5.2f}M tok) | ValCE={val_ce:.4f} | PPL={val_ppl:6.2f}{ref_str} | "
                f"{cur_tok_s:.0f} tok/s | {dt/60:.1f}m | peak={peak_mb:.0f}MB",
                flush=True,
            )
            if diag_kg:
                print(f"         depth_kgram: {diag_kg}", flush=True)
            curve.append(
                {
                    "step": step,
                    "tokens_m": tok_m,
                    "val_ce": val_ce,
                    "val_ppl": val_ppl,
                    "tok_s": round(cur_tok_s, 1),
                    "elapsed_min": round(dt / 60.0, 2),
                    "peak_vram_mb": peak_mb,
                    "depth_kgram": diag_kg,
                }
            )
            # Save live summary JSON + crash-safe checkpoint!
            summary = {
                "arm": "ron_v55_post120u_512_depth_rgoa_ns",
                "gpu": torch.cuda.get_device_name(0),
                "params_m": round(s["trainable_params"] / 1e6, 2),
                "deployed_mb": round(s["deployed_mb"], 2),
                "ffn_mb": round(s["ffn_deployed_mb"], 2),
                "opt_mb": round(ms["optimizer_state_mb"], 2),
                "opt_bpp": round(ms["bytes_per_param"], 2),
                "param_breakdown": bk,
                "final_ce": val_ce,
                "final_ppl": val_ppl,
                "curve": curve,
                "r50_ref": R50_REF,
            }
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(summary, indent=2))
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "curve": curve,
                    "elapsed_s": dt,
                    "config": model.cfg.__dict__,
                },
                CKPT_LATEST,
            )

    print(f"\nDONE! Saved summary -> {OUT_JSON} and checkpoint -> {CKPT_LATEST}", flush=True)


if __name__ == "__main__":
    main()
