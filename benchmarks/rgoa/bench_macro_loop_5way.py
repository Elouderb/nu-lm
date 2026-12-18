"""5-Way Macro-Loop Topology Duel on `RON-v5.5` + `RGOA-NS v2.6` + `RON-Hankel-V3` (CUDA Graph).

Compares 5 iso-depth (`12` physical -> `24` effective layers, all w/ 5D `causal_nilp8` & `Engram`)
macro-loop architectures on our Stage-1 5-bucket Common Pile dataset (`data/stage1_pilot_hankel_v3`):
  1. `QuadTriad_3x4` : 4x [MLA -> KDA/GDA -> CSA] x 2          (33% MLA, 33% CSA, 33% Rec)
  2. `Quad4_MGKC`    : 3x [MLA -> GDA -> KDA -> CSA] x 2       (25% MLA, 25% CSA, 50% Rec, -25% KV)
  3. `Hex6A_MGKGKC`  : 2x [MLA -> GDA -> KDA -> GDA -> KDA -> CSA] x 2  (17% MLA, 17% CSA, 67% Rec, -50% KV)
  4. `Hex6B_MGKKKC`  : 2x [MLA -> GDA -> KDA -> KDA -> KDA -> CSA] x 2  (17% MLA, 17% CSA, 67% Rec, 2 GDA / 6 KDA)
  5. `Hex6C_MGKCGK`  : 2x [MLA -> GDA -> KDA -> CSA -> GDA -> KDA] x 2  (17% MLA, 17% CSA, 67% Rec, Mid-CSA split)

Measures:
  - Per-step & Equal-Wall-Clock Stage-1 ValCE / PPL
  - Exact 4-Domain Held-Out BPB (Edu_Val, OOD_Python, Math_LaTeX, ChatML_Think)
  - Long-Range In-Context Retrieval Gain (NLL drop on 64-tok spans repeated 320 tokens later!)
  - Throughput (`tok/s`), `ms/step`, Peak VRAM, and exact `d=1792` KV-cache bytes/tok.

Saves -> `results/ron_v55_macro_loop_5way.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.rgoa.bench_hankel_tokenizer_gpu import eval_exact_bpb
from benchmarks.rgoa.bench_ron_v55_cudagraph_opt_duel import build_train_param_groups
from benchmarks.rgoa.lm_gpu_duel import cosine_lr, get_batch
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.model import RONModel
from ron.tokenizer import get_tokenizer
from train import get_preset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/stage1_pilot_hankel_v3"
SUITES_JSON = REPO_ROOT / "data/duel_edu_hankel_v3/eval_suites.json"
OUT_JSON = REPO_ROOT / "results/ron_v55_macro_loop_5way.json"


ARMS: List[Tuple[str, str, Optional[Tuple[str, ...]]]] = [
    ("QuadTriad_3x4", "quad_triad", None),
    ("Quad4_MGKC", "macro_loop", ("mla", "gda", "kda", "csa")),
    ("Hex6A_MGKGKC", "macro_loop", ("mla", "gda", "kda", "gda", "kda", "csa")),
    ("Hex6B_MGKKKC", "macro_loop", ("mla", "gda", "kda", "kda", "kda", "csa")),
    ("Hex6C_MGKCGK", "macro_loop", ("mla", "gda", "kda", "csa", "gda", "kda")),
]


def kv_bytes_per_tok_1792(loop_mode: str, pat: Optional[Tuple[str, ...]], n_layers: int = 12, R: int = 2) -> Dict[str, Any]:
    """Exact BF16 linear KV-cache bytes/tok at flagship d=1792 (mla_dc=128, n_kv=4, hd=64, strides=(8,16))."""
    if loop_mode == "quad_triad" or pat is None:
        n_mla, n_csa, n_gda, n_kda = 4, 4, 2, 2
    else:
        rep = n_layers // len(pat)
        n_mla = pat.count("mla") * rep
        n_csa = pat.count("csa") * rep
        n_gda = pat.count("gda") * rep
        n_kda = pat.count("kda") * rep
    # MLA stores c_kv (128 * 2B = 256 B/tok/visit); CSA stores (1/8 + 1/16) * 2 * 4 * 64 * 2B = 192 B/tok/visit
    mla_b = n_mla * R * 256.0
    csa_b = n_csa * R * 192.0
    return {
        "n_mla": n_mla,
        "n_csa": n_csa,
        "n_gda": n_gda,
        "n_kda": n_kda,
        "rec_frac": round((n_gda + n_kda) / float(n_layers), 3),
        "kv_kb_per_tok_1792": round((mla_b + csa_b) / 1024.0, 3),
    }


@torch.no_grad()
def evaluate_val_det(
    model: RONModel,
    val_arr: np.ndarray,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
) -> float:
    model.eval()
    tot = 0.0
    for bi in range(n_batches):
        x, y = get_batch(val_arr, bi, batch_size, seq_len, device, seed_offset=777000)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        tot += float(loss.item())
    model.train()
    return tot / max(n_batches, 1)


@torch.no_grad()
def eval_long_range_copy_gain(
    model: RONModel,
    val_arr: np.ndarray,
    device: torch.device,
    seq_len: int = 512,
    span_len: int = 64,
    gap_len: int = 320,
    n_trials: int = 24,
) -> Dict[str, float]:
    """Measure exact in-context long-range retrieval across a 320-token gap.

    Constructs `[span_A (64)] + [real_distractor (320)] + [span_A (64)] + [tail (64)]`
    from disjoint real Stage-1 val slices and compares NLL on the 1st vs 2nd occurrence of `span_A`.
    Higher `copy_gain_nats = nll_first - nll_second` indicates stronger exact long-range recall!
    """
    model.eval()
    rng = np.random.default_rng(98765)
    max_start = len(val_arr) - (seq_len + 256)
    first_nll = 0.0
    second_nll = 0.0
    for _ in range(n_trials):
        s_a = int(rng.integers(0, max_start))
        s_d = int(rng.integers(0, max_start))
        while abs(s_d - s_a) < 2048:
            s_d = int(rng.integers(0, max_start))
        span = val_arr[s_a : s_a + span_len]
        dist = val_arr[s_d : s_d + gap_len]
        tail = val_arr[s_d + gap_len : s_d + gap_len + (seq_len + 1 - 2 * span_len - gap_len)]
        seq = np.concatenate([span, dist, span, tail]).astype(np.int64)
        xb = torch.from_numpy(seq[:-1]).unsqueeze(0).to(device)
        yb = torch.from_numpy(seq[1:]).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(xb, targets=None, sync_stats=False)
        tok_nll = F.cross_entropy(logits[0].float(), yb[0], reduction="none")  # [seq_len]
        # Score positions 4..span_len-1 (skip first 4 tokens so prefix matches cleanly)
        p2_start = span_len + gap_len
        first_nll += float(tok_nll[4 : span_len - 1].mean().item())
        second_nll += float(tok_nll[p2_start + 4 : p2_start + span_len - 1].mean().item())
    model.train()
    f_avg = first_nll / n_trials
    s_avg = second_nll / n_trials
    return {
        "nll_first": round(f_avg, 4),
        "nll_second": round(s_avg, 4),
        "copy_gain_nats": round(f_avg - s_avg, 4),
    }


def run_arm(
    name: str,
    loop_mode: str,
    pat: Optional[Tuple[str, ...]],
    args: argparse.Namespace,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    suites: Dict[str, List[str]],
    tok: Any,
    device: torch.device,
    ref_wall_s: Optional[float],
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = get_preset("ron_v55_post120u_512", seq_len=args.seq_len, d_model=512, n_layers=12, n_heads=8, bpw=0.25)
    cfg.loop_mode = loop_mode
    cfg.macro_block_pattern = pat
    model = RONModel(cfg).to(device)
    summary = model.honest_summary()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    pgs = build_train_param_groups(model, args.lr)
    opt = RGOANSOptimizer(pgs, betas=(0.9, 0.95))

    # Capture CUDA Graph (exact train.py --cudagraph path)
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    static_x = torch.zeros((args.batch_size, args.seq_len), dtype=torch.long, device=device)
    static_y = torch.zeros((args.batch_size, args.seq_len), dtype=torch.long, device=device)
    scale = 1.0 / float(args.grad_accum)

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, lw, _ = model(static_x, static_y, sync_stats=False)
                (lw * scale).backward()
            del lw
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    cg = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=False)
    with torch.cuda.graph(cg):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, lg, sg = model(static_x, static_y, sync_stats=False)
            (lg * scale).backward()
    static_ce = sg["ce_tensor"]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    warmup = max(10, args.steps // 10)
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len

    wc_val_ce: Optional[float] = None
    wc_step: Optional[int] = None
    curve: List[Dict[str, float]] = []
    train_s = 0.0

    for step in range(1, args.steps + 1):
        lr_mult = cosine_lr(step - 1, args.steps, 1.0, warmup=warmup)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_mult

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        for ga_i in range(args.grad_accum):
            xb, yb = get_batch(train_arr, step * args.grad_accum + ga_i, args.batch_size, args.seq_len, device, seed_offset=args.seed * 1000)
            static_x.copy_(xb)
            static_y.copy_(yb)
            cg.replay()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize(device)
        train_s += time.perf_counter() - t0

        if ref_wall_s is not None and wc_val_ce is None and train_s >= ref_wall_s:
            wc_val_ce = evaluate_val_det(model, val_arr, args.batch_size, args.seq_len, args.eval_batches, device)
            wc_step = step

        if step % args.eval_every == 0 or step == args.steps:
            vce = evaluate_val_det(model, val_arr, args.batch_size, args.seq_len, args.eval_batches, device)
            cur_tok_s = (step * toks_per_step) / max(train_s, 1e-6)
            curve.append({"step": step, "train_s": round(train_s, 2), "val_ce": round(vce, 4), "tok_s": round(cur_tok_s, 1)})
            print(
                f"  [{name:14s}] step {step:4d}/{args.steps} | val_ce={vce:.4f} (ppl={math.exp(vce):6.1f}) | "
                f"{cur_tok_s:6.0f} tok/s | t={train_s:5.1f}s",
                flush=True,
            )

    final_val_ce = curve[-1]["val_ce"]
    if wc_val_ce is None:
        wc_val_ce = final_val_ce
        wc_step = args.steps

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    tok_s = (args.steps * toks_per_step) / max(train_s, 1e-6)
    step_ms = (train_s / args.steps) * 1000.0

    # Exact 4-domain BPB + Long-Range Copy Gain
    suite_bpbs: Dict[str, float] = {}
    for sname, docs in suites.items():
        r = eval_exact_bpb(model, tok, docs, device, seq_len=args.seq_len)
        suite_bpbs[sname] = round(r["bpb"], 4)
    mean_bpb = round(sum(suite_bpbs.values()) / max(len(suite_bpbs), 1), 4)
    copy_stats = eval_long_range_copy_gain(model, val_arr, device, seq_len=args.seq_len)
    kv_info = kv_bytes_per_tok_1792(loop_mode, pat)

    del cg, model, opt, static_x, static_y, static_ce
    torch.cuda.empty_cache()

    return {
        "name": name,
        "loop_mode": loop_mode,
        "pattern": list(pat) if pat is not None else ["mla", "kda/gda", "csa"],
        "params_m": round(n_params / 1e6, 2),
        "deployed_mb": round(float(summary["deployed_mb"]), 2),
        "val_ce": round(final_val_ce, 4),
        "val_ppl": round(math.exp(final_val_ce), 2),
        "wc_val_ce": round(wc_val_ce, 4),
        "wc_val_ppl": round(math.exp(wc_val_ce), 2),
        "wc_step": int(wc_step or args.steps),
        "mean_bpb": mean_bpb,
        "suite_bpbs": suite_bpbs,
        "copy_retrieval": copy_stats,
        "tok_s": round(tok_s, 1),
        "step_ms": round(step_ms, 2),
        "train_s": round(train_s, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "kv_1792": kv_info,
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    train_arr = np.memmap(DATA_DIR / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(DATA_DIR / "val.bin", dtype=np.uint16, mode="r")
    suites: Dict[str, List[str]] = json.loads(SUITES_JSON.read_text(encoding="utf-8"))
    tok = get_tokenizer("ron_hankel_v3")

    tot_tok = args.steps * args.batch_size * args.grad_accum * args.seq_len
    print("=" * 132, flush=True)
    print(
        f"5-WAY MACRO-LOOP TOPOLOGY DUEL | RON-v5.5 (12->24, causal_nilp8, Engram) + RGOA-NS v2.6 + ron_hankel_v3\n"
        f"GPU: {torch.cuda.get_device_name(0)} | {args.steps} steps x {args.batch_size}x{args.grad_accum}x{args.seq_len} = {tot_tok/1e6:.2f}M tok | Stage-1 Common Pile",
        flush=True,
    )
    print("=" * 132, flush=True)

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "steps": args.steps,
        "tokens_per_arm": tot_tok,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "arms": {},
    }

    ref_wall_s: Optional[float] = None
    for name, lm, pat in ARMS:
        print(f"\n>>> Starting arm: {name} (loop_mode={lm}, pattern={pat})", flush=True)
        r = run_arm(name, lm, pat, args, train_arr, val_arr, suites, tok, device, ref_wall_s)
        if name == "QuadTriad_3x4":
            ref_wall_s = r["train_s"]
        results["arms"][name] = r
        # Save incrementally after every arm so partial results are always safe on disk!
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 132, flush=True)
    print(
        f"{'Arm':15s} | {'Params':>6s} | {'ValCE':>6s} | {'PPL':>6s} | {'CE@T':>6s} | {'MeanBPB':>7s} | "
        f"{'CopyGain':>8s} | {'Tok/s':>6s} | {'VRAM':>6s} | {'KV@1792':>10s}",
        flush=True,
    )
    print("-" * 132, flush=True)
    for name, _, _ in ARMS:
        r = results["arms"][name]
        print(
            f"{name:15s} | {r['params_m']:5.2f}M | {r['val_ce']:6.4f} | {r['val_ppl']:6.1f} | "
            f"{r['wc_val_ce']:6.4f} | {r['mean_bpb']:7.4f} | {r['copy_retrieval']['copy_gain_nats']:+8.4f} | "
            f"{r['tok_s']:6.0f} | {r['peak_vram_mb']:5.0f}M | {r['kv_1792']['kv_kb_per_tok_1792']:6.2f}KB/t",
            flush=True,
        )
    print("=" * 132, flush=True)
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
