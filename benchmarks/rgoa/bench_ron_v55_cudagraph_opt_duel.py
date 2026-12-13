"""Part 2: Real CUDA-Graph Wall-Clock & Quality Optimizer Duel on Promoted `RON-v5.5` (`ron_v55_post120u_512`).

Tests the full production `train.py --cudagraph` fwd+bwd capture path on `63.72M` `RON-v5.5`
(`d=512, 12L quad_triad x2, causal_nilp8, Engram`, `edu_pilot`, BF16, exact seed=42 & deterministic batches):
  1. `AdamW_Fused`        : PyTorch fused AdamW (`8.00 B/p`, baseline)
  2. `RGOAv2_Diag_2L`     : 2-Launch Triton BF16-SR (`4.00 B/p`, zero NS overhead — speed/VRAM reference)
  3. `RGOA_NS_v25_b32`    : Promoted `RGOANSOptimizer` (`blk=32, damp=0.05, c=32, grad-gram`)
  4. `RGOA_NS_v26_b64`    : Upgraded `RGOANSOptimizer` (`blk=64` w/ `32` fallback, `damp=0.01, c=16, momentum-gram`)

Uses exact `train.py` param grouping (`other=1x lr, bin=3x lr, logic=15x lr`), CUDA Graph capture for fwd+bwd,
and logs exact `ValCE`, `PPL`, `Equal-Time ValCE@T`, `tok/s`, `ms/step`, `OptMB (B/p)`, and `Peak VRAM`.

Saves -> `results/rgoa_ron_v55_cudagraph_duel.json`.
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

from benchmarks.rgoa.lm_gpu_duel import TRAIN_BIN, VAL_BIN, cosine_lr, evaluate_val, get_batch, load_memmap
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from optimizers.rgoa.rgoa_v2 import RGOAv2Optimizer
from ron.model import RONModel
from train import get_preset

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "results/rgoa_ron_v55_cudagraph_duel.json"


def build_v55_512(device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = get_preset("ron_v55_post120u_512", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=0.25)
    cfg.vocab_size = 50304  # GPT-2 edu_pilot
    return RONModel(cfg).to(device)


def build_train_param_groups(model: RONModel, lr: float) -> List[Dict[str, Any]]:
    bin_params, logic_params, other_params = [], [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("tt_logits", "q_logit")):
            logic_params.append(p)
        elif any(k in pname for k in ("B_i", "B_o", "B_mid", "B_lat", "B_ternary", ".U.", ".V.", "A_factors", "B_factors")):
            bin_params.append(p)
        else:
            other_params.append(p)
    groups: List[Dict[str, Any]] = []
    if other_params:
        groups.append({"params": other_params, "lr": lr, "base_lr": lr, "weight_decay": 0.05})
    if bin_params:
        groups.append({"params": bin_params, "lr": lr * 3.0, "base_lr": lr * 3.0, "weight_decay": 0.0})
    if logic_params:
        groups.append({"params": logic_params, "lr": lr * 15.0, "base_lr": lr * 15.0, "weight_decay": 0.0})
    return groups


def run_cudagraph_arm(
    name: str,
    kind: str,
    lr: float,
    steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    extra = extra or {}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = build_v55_512(device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pgs = build_train_param_groups(model, lr)

    if kind == "adamw":
        opt: Any = torch.optim.AdamW(pgs, betas=(0.9, 0.95), fused=True)
    elif kind == "rgoa_diag":
        opt = RGOAv2Optimizer(
            pgs,
            betas=(0.9, 0.95),
            nesterov=True,
            disable_weyl=True,
            bf16_sr_state=True,
        )
    elif kind == "rgoa_ns":
        opt = RGOANSOptimizer(
            pgs,
            betas=(0.9, 0.95),
            nesterov=True,
            block_size=int(extra.get("block_size", 32)),
            ns_cadence=int(extra.get("ns_cadence", 32)),
            ns_iters=int(extra.get("ns_iters", 6)),
            ns_damping=float(extra.get("ns_damping", 0.05)),
            inv_fourth=bool(extra.get("inv_fourth", False)),
            two_sided=True,
            blend_alpha=float(extra.get("blend_alpha", 1.0)),
            use_simplex_gram=True,
            gram_source=str(extra.get("gram_source", "grad")),
            bf16_sr_state=True,
        )
    else:
        raise ValueError(kind)

    # Save CPU copy of initial seed=42 weights before CUDA Graph warmup (zero extra GPU VRAM!)
    init_params_cpu = [p.detach().cpu().clone() for p in model.parameters()]

    # Capture CUDA Graph identically to train.py
    model.train()
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    static_x = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    static_y = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    scale = 1.0 / grad_accum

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
            _, lg, _ = model(static_x, static_y, sync_stats=False)
            (lg * scale).backward()
    torch.cuda.synchronize(device)

    # Reset params & grads after graph warmup so step 1 starts from exact seed=42 weights
    with torch.no_grad():
        for p, p_cpu in zip(model.parameters(), init_params_cpu):
            p.copy_(p_cpu, non_blocking=False)
    del init_params_cpu
    opt.zero_grad(set_to_none=False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    train_wall_s = 0.0
    opt_step_s = 0.0
    wc_snap: Optional[Dict[str, float]] = None
    warmup = max(15, steps // 10)

    for step in range(steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        mult = cosine_lr(step, steps, 1.0, warmup=warmup)
        for g in opt.param_groups:
            g["lr"] = float(g["base_lr"]) * mult

        opt.zero_grad(set_to_none=False)
        for ga in range(grad_accum):
            xb, yb = get_batch(train_arr, step * grad_accum + ga, batch_size, seq_len, device, seed_offset=0)
            static_x.copy_(xb)
            static_y.copy_(yb)
            cg.replay()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.cuda.synchronize(device)
        t_opt0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        train_wall_s += t1 - t0
        opt_step_s += t1 - t_opt0

        step1 = step + 1
        if match_wall_s is not None and wc_snap is None and train_wall_s >= match_wall_s:
            vce_wc = evaluate_val(model, val_arr, device, n_batches=24, batch_size=batch_size, seq_len=seq_len)
            wc_snap = {"step": step1, "val_ce": vce_wc, "val_ppl": math.exp(min(vce_wc, 20.0))}

    vce_end = evaluate_val(model, val_arr, device, n_batches=24, batch_size=batch_size, seq_len=seq_len)
    if wc_snap is None:
        wc_snap = {"step": steps, "val_ce": vce_end, "val_ppl": math.exp(min(vce_end, 20.0))}

    if hasattr(opt, "memory_summary"):
        ms = opt.memory_summary()
        opt_mb = float(ms["optimizer_state_mb"])
        opt_bpp = float(ms["bytes_per_param"])
    else:
        sb = sum(
            v.numel() * v.element_size()
            for st in opt.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        opt_mb = sb / (1024.0 ** 2)
        opt_bpp = sb / max(n_params, 1)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    toks = steps * batch_size * grad_accum * seq_len
    out = {
        "name": name,
        "kind": kind,
        "n_params": n_params,
        "extra": extra,
        "val_ce": vce_end,
        "val_ppl": math.exp(min(vce_end, 20.0)),
        "wc_val_ce": wc_snap["val_ce"],
        "wc_val_ppl": wc_snap["val_ppl"],
        "wc_step": int(wc_snap["step"]),
        "train_s": train_wall_s,
        "opt_step_ms": 1000.0 * opt_step_s / max(steps, 1),
        "step_ms": 1000.0 * train_wall_s / max(steps, 1),
        "tok_s": toks / max(train_wall_s, 1e-6),
        "opt_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "peak_vram_mb": peak_mb,
    }
    del cg, static_x, static_y, model, opt
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    print("=" * 138, flush=True)
    print(
        f"PART 2: RON-v5.5 (`ron_v55_post120u_512`, 63.7M) CUDA-GRAPH OPTIMIZER DUEL "
        f"({args.steps} steps x {args.batch_size}x{args.grad_accum}x{args.seq_len} = {args.steps*args.batch_size*args.grad_accum*args.seq_len/1e3:.0f}k tok, "
        f"{torch.cuda.get_device_name(0)})",
        flush=True,
    )
    print("=" * 138, flush=True)
    print(
        f"{'Arm':26s} | {'ValCE':>7s} | {'PPL':>7s} | {'CE@T':>7s} | {'Stp@T':>5s} | "
        f"{'Tok/s':>7s} | {'StepMs':>6s} | {'OptMs':>6s} | {'OptMB(B/p)':>12s} | {'PeakMB':>6s}",
        flush=True,
    )
    print("-" * 120, flush=True)

    arms = [
        ("AdamW_Fused", "adamw", {}),
        ("RGOAv2_Diag_2Launch", "rgoa_diag", {}),
        ("RGOA_NS_v25_b32", "rgoa_ns", {"block_size": 32, "ns_damping": 0.05, "ns_iters": 6, "ns_cadence": 32, "gram_source": "grad"}),
        ("RGOA_NS_v26_b64_mom", "rgoa_ns", {"block_size": 64, "ns_damping": 0.01, "ns_iters": 8, "ns_cadence": 16, "gram_source": "momentum"}),
    ]

    res: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "preset": "ron_v55_post120u_512",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "arms": {},
    }
    adam_s: Optional[float] = None
    for name, kind, ext in arms:
        r = run_cudagraph_arm(
            name, kind, args.lr, args.steps, args.batch_size, args.grad_accum, args.seq_len,
            train_arr, val_arr, device, match_wall_s=adam_s, extra=ext,
        )
        if name == "AdamW_Fused":
            adam_s = r["train_s"]
        res["arms"][name] = r
        print(
            f"{name:26s} | {r['val_ce']:7.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:7.4f} | {r['wc_step']:5d} | "
            f"{r['tok_s']:7.0f} | {r['step_ms']:6.1f} | {r['opt_step_ms']:6.2f} | "
            f"{r['opt_mb']:5.1f}({r['opt_bpp']:4.2f}) | {r['peak_vram_mb']:6.1f}",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
