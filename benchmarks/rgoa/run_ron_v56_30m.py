"""30M-Token Benchmark Runner for Promoted `RON-v5.6` (`ron_v56_hex6d_512`) + `RGOANSOptimizer v2.6`.

Supports all 3 canonical 30M runs cleanly via `--data-dir` and `--tag`:
  - Option 1 (Full Stack): `--data-dir data/edu_35m_hankel_v3 --tag edu_hv3`
  - Option 2 (PPL Ladder): `--data-dir data/edu_35m_smollm2 --tag edu_smol`
  - Option 3 (Stage-1)   : `--data-dir data/stage1_30m_hankel_v3 --tag stage1_hv3`

Matches `benchmarks/rgoa/run_ron_v55_30m.py` & Round 50's exact schedule:
  - 7,324 steps x 4,096 tok/step = 30.00M strictly non-overlapping shuffled tokens (seed=42)
  - Exact `Det65k` (128 x 512 tokens) eval at all 7 milestones:
    800 (3.28M), 1600 (6.55M), 2441 (10M), 3662 (15M), 4883 (20M), 6104 (25M), 7324 (30M)
  - Crash-safe live checkpointing (`--resume`) + live JSON summary + final 4-domain exact BPB & CopyGain!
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

from benchmarks.rgoa.bench_hankel_tokenizer_gpu import eval_exact_bpb
from benchmarks.rgoa.bench_macro_loop_5way import eval_long_range_copy_gain
from benchmarks.rgoa.run_ron_v55_30m import R50_REF, component_param_breakdown, det_val_ce, make_rgoa_opt
from ron.heisenberg import enable_ternary_cache, refresh_ternary_cache
from ron.model import RONModel
from ron.tokenizer import get_tokenizer
from train import get_preset

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITES_JSON = REPO_ROOT / "data/duel_edu_hankel_v3/eval_suites.json"

EVAL_STEPS = (800, 1600, 2441, 3662, 4883, 6104, 7324)

# Reference RON-v5.5 30M PPL milestones (SmolLM2, Quad-Triad, causal_kgram, RGOA v2.5)
V55_REF_PPL = {
    800: 227.69,
    1600: 161.00,
    2441: 130.11,
    3662: 104.88,
    4883: 88.42,
    6104: 80.06,
    7324: 75.50,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default="ron_v56_hex6d_512")
    parser.add_argument("--data-dir", type=str, default="data/edu_35m_hankel_v3")
    parser.add_argument("--tag", type=str, default="edu_hv3")
    parser.add_argument("--steps", type=int, default=7324)
    parser.add_argument("--bs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-bf16-params", action="store_true", help="Disable native BF16 params (fall back to FP32 autocast)")
    parser.add_argument("--no-ternary-cache", action="store_true", help="Disable per-step cached ternary W_exp_raw")
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    meta_path = data_dir / "meta.json"
    data_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    tok_name = str(data_meta.get("tokenizer", "ron_hankel_v3"))
    val_bpt = float(data_meta.get("val_bpt", 0.0))

    train_tokens = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_tokens = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    out_json = REPO_ROOT / f"results/ron_v56_30m_{args.tag}_summary.json"
    ckpt_dir = REPO_ROOT / f"checkpoints/ron_v56_30m_{args.tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_latest = ckpt_dir / f"{args.preset}_latest.pt"

    seq_len = 512
    n_chunks = (len(train_tokens) - 2) // seq_len
    chunk_order = np.random.default_rng(args.seed).permutation(n_chunks)

    bs = args.bs
    grad_accum = 8 // bs
    assert bs * grad_accum == 8, "eff_bs must be 8 (4096 tok/step)"
    assert args.steps * 8 <= n_chunks, f"Need {args.steps * 8} chunks, only {n_chunks} available in {data_dir}"

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    use_bf16_params = not args.no_bf16_params
    use_ternary_cache = not args.no_ternary_cache
    cfg = get_preset(args.preset, seq_len=seq_len, d_model=512, n_layers=12, n_heads=8, bpw=0.25)
    model = RONModel(cfg).to(device=device, dtype=torch.bfloat16 if use_bf16_params else torch.float32)
    s = model.honest_summary()
    bk = component_param_breakdown(model)
    opt = make_rgoa_opt(model, lr=args.lr)
    ms = opt.memory_summary()

    print("=" * 124, flush=True)
    print(
        f"30M-TOKEN RUN: RON-v5.6 (`{args.preset}`) + RGOA-NS v2.6 + `{tok_name}` | "
        f"data={data_dir.name} | GPU={torch.cuda.get_device_name(0)}",
        flush=True,
    )
    print("=" * 124, flush=True)
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(FFN: {s['ffn_deployed_mb']:.2f} MB) | OptVRAM: {ms['optimizer_state_mb']:.1f} MB ({ms['bytes_per_param']:.2f} B/p)",
        flush=True,
    )
    print(
        f"  Loop: {cfg.loop_mode} pattern={cfg.macro_block_pattern} | depth={cfg.depth_trajectory_mode} | "
        f"Schedule: {args.steps} steps x 4096 tok = {args.steps*4096/1e6:.2f}M tok | bs={bs} x ga={grad_accum} | lr={args.lr}",
        flush=True,
    )

    start_step = 0
    curve: List[Dict[str, Any]] = []
    elapsed_prev = 0.0
    if args.resume and ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        curve = list(ck.get("curve", []))
        elapsed_prev = float(ck.get("elapsed_s", 0.0))
        print(f"  [resume] Restored step={start_step} (elapsed={elapsed_prev/60:.1f} min)", flush=True)

    n_cached_tern = 0
    if use_ternary_cache:
        n_cached_tern = enable_ternary_cache(model, dtype=torch.bfloat16, use_cudagraph=True)
        opt.register_post_step_hook(lambda m=model: refresh_ternary_cache(m))

    # Capture fwd+bwd in static CUDA Graph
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
                if use_bf16_params:
                    _, loss_w, _ = model(static_x, static_y, sync_stats=False, return_logits=False)
                    (loss_w * scale).backward()
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, loss_w, _ = model(static_x, static_y, sync_stats=False, return_logits=False)
                        (loss_w * scale).backward()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        cg = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(cg):
            if use_bf16_params:
                _, loss_g, stats_g = model(static_x, static_y, sync_stats=False, return_logits=False)
                (loss_g * scale).backward()
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_g, stats_g = model(static_x, static_y, sync_stats=False, return_logits=False)
                    (loss_g * scale).backward()
        static_ce = stats_g["ce_tensor"]
        torch.cuda.synchronize(device)
        print(
            f"  [accel] CUDA Graph captured cleanly (bf16_params={use_bf16_params}, "
            f"ternary_cache={n_cached_tern}, chunked_ce=True, RGOA-NS v2.6)!",
            flush=True,
        )
    except Exception as exc:
        cg = None
        print(f"  [accel] CUDA Graph skipped ({type(exc).__name__}: {str(exc)[:120]}); running eager BF16", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    warmup = 100
    eval_set = set(EVAL_STEPS)
    eval_set.add(args.steps)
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
        want_log = (step in eval_set) or (step in (1, 10, 100, 400))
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
                if use_bf16_params:
                    _, loss_e, st_e = model(x, y, sync_stats=False, return_logits=False)
                    (loss_e * scale).backward()
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, loss_e, st_e = model(x, y, sync_stats=False, return_logits=False)
                        (loss_e * scale).backward()
                if want_log:
                    ce_acc += float(st_e["ce_tensor"].item()) * scale
            toks += bs * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (1, 10, 100, 400):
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
            val_bpb = round(val_ce / (val_bpt * math.log(2.0)), 4) if val_bpt > 0 else None
            tok_m = round(toks / 1e6, 2)
            peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
            eta_min = ((args.steps - step) * 4096 / max(cur_tok_s, 1.0)) / 60.0
            bpb_str = f" | BPB~{val_bpb:.4f}" if val_bpb is not None else ""
            ref_str = ""
            if tok_name == "smollm2" and step in V55_REF_PPL:
                ref_str = f" | vs v5.5={val_ppl - V55_REF_PPL[step]:+.2f} PPL | vs R50={val_ppl - R50_REF[step]['ron_r50']:+.2f}"
            diag_nilp = model.depth_decoder_nilp8.last_diag if model.depth_decoder_nilp8 is not None else {}
            print(
                f"  [EVAL] step {step:4d} ({tok_m:5.2f}M tok) | ValCE={val_ce:.4f} | PPL={val_ppl:6.2f}{bpb_str}{ref_str} | "
                f"{cur_tok_s:.0f} tok/s | {dt/60:.1f}m | ETA~{eta_min:.1f}m | peak={peak_mb:.0f}MB",
                flush=True,
            )
            if diag_nilp:
                print(f"         depth_nilp8: {diag_nilp}", flush=True)
            curve.append(
                {
                    "step": step,
                    "tokens_m": tok_m,
                    "val_ce": val_ce,
                    "val_ppl": val_ppl,
                    "val_bpb_est": val_bpb,
                    "tok_s": round(cur_tok_s, 1),
                    "elapsed_min": round(dt / 60.0, 2),
                    "peak_vram_mb": peak_mb,
                    "depth_nilp8": diag_nilp,
                }
            )
            summary: Dict[str, Any] = {
                "arm": f"{args.preset}_{args.tag}_rgoa_v26",
                "preset": args.preset,
                "tokenizer": tok_name,
                "data_dir": str(data_dir.name),
                "gpu": torch.cuda.get_device_name(0),
                "params_m": round(s["trainable_params"] / 1e6, 2),
                "deployed_mb": round(s["deployed_mb"], 2),
                "ffn_mb": round(s["ffn_deployed_mb"], 2),
                "opt_mb": round(ms["optimizer_state_mb"], 2),
                "opt_bpp": round(ms["bytes_per_param"], 2),
                "param_breakdown": bk,
                "final_ce": val_ce,
                "final_ppl": val_ppl,
                "final_bpb_est": val_bpb,
                "curve": curve,
                "v55_ref_ppl": V55_REF_PPL,
                "r50_ref": R50_REF,
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            torch.save(
                {
                    "step": step,
                    "preset": args.preset,
                    "tokenizer": tok_name,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "curve": curve,
                    "elapsed_s": dt,
                    "cfg": model.cfg.__dict__,
                },
                ckpt_latest,
            )

    # Final 4-Domain Exact BPB + Long-Range CopyGain evaluation
    if SUITES_JSON.exists():
        tok = get_tokenizer(tok_name)
        suites: Dict[str, List[str]] = json.loads(SUITES_JSON.read_text(encoding="utf-8"))
        suite_bpbs: Dict[str, float] = {}
        for sname, docs in suites.items():
            r = eval_exact_bpb(model, tok, docs, device, seq_len=seq_len)
            suite_bpbs[sname] = round(r["bpb"], 4)
        mean_bpb = round(sum(suite_bpbs.values()) / max(len(suite_bpbs), 1), 4)
        copy_stats = eval_long_range_copy_gain(model, val_tokens, device, seq_len=seq_len)
        summary["final_exact_bpb"] = {"mean_bpb": mean_bpb, "suites": suite_bpbs}
        summary["copy_retrieval"] = copy_stats
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\n[FINAL EXACT BPB] MeanBPB={mean_bpb:.4f} | Edu={suite_bpbs['Edu_Val']:.4f} | "
            f"OOD_Py={suite_bpbs['OOD_Python']:.4f} | Math={suite_bpbs['Math_LaTeX']:.4f} | "
            f"ChatML={suite_bpbs['ChatML_Think']:.4f} | CopyGain={copy_stats['copy_gain_nats']:+.4f}",
            flush=True,
        )

    print(f"\nDONE! Saved summary -> {out_json} and checkpoint -> {ckpt_latest}", flush=True)


if __name__ == "__main__":
    main()
