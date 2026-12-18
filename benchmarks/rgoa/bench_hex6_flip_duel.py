"""4-Arm Hex-6 Speed-Unlocked & KDA-Before-GDA Flip Duel (`RON-v5.5` + `RGOA-NS v2.6` + `ron_hankel_v3`).

Tests our exact `0.00e+00` recompute speed-unlock on `GDA + KDA` across all 4 Hex-6 Mid-CSA variants:
  1. `Hex6C_MGKCGK_Fast` : [MLA -> GDA -> KDA -> CSA -> GDA -> KDA] x 2  (4 GDA / 4 KDA, GDA-first)
  2. `Hex6C_Flip_MKGCKG` : [MLA -> KDA -> GDA -> CSA -> KDA -> GDA] x 2  (4 GDA / 4 KDA, KDA-first!)
  3. `Hex6D_MGKCKK`      : [MLA -> GDA -> KDA -> CSA -> KDA -> KDA] x 2  (2 GDA / 6 KDA, GDA-first)
  4. `Hex6D_Flip_MKGCKK` : [MLA -> KDA -> GDA -> CSA -> KDA -> KDA] x 2  (2 GDA / 6 KDA, KDA-first!)

Uses identical seed=42, batches, Stage-1 Common Pile data, and 4-domain BPB + CopyGain eval as
`benchmarks/rgoa/bench_macro_loop_5way.py` (with `QuadTriad_3x4`'s `427.94s` as equal-wall-clock reference).

Saves -> `results/ron_v55_hex6_flip_duel.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from benchmarks.rgoa.bench_macro_loop_5way import DATA_DIR, REPO_ROOT, SUITES_JSON, run_arm
from ron.tokenizer import get_tokenizer

OUT_JSON = REPO_ROOT / "results/ron_v55_hex6_flip_duel.json"

HEX_ARMS: List[Tuple[str, str, Optional[Tuple[str, ...]]]] = [
    ("Hex6C_MGKCGK_Fast", "macro_loop", ("mla", "gda", "kda", "csa", "gda", "kda")),
    ("Hex6C_Flip_MKGCKG", "macro_loop", ("mla", "kda", "gda", "csa", "kda", "gda")),
    ("Hex6D_MGKCKK", "macro_loop", ("mla", "gda", "kda", "csa", "kda", "kda")),
    ("Hex6D_Flip_MKGCKK", "macro_loop", ("mla", "kda", "gda", "csa", "kda", "kda")),
]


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

    # Equal wall-clock reference from QuadTriad_3x4 in ron_v55_macro_loop_5way.json
    ref_wall_s = 427.94
    tot_tok = args.steps * args.batch_size * args.grad_accum * args.seq_len
    print("=" * 134, flush=True)
    print(
        f"4-ARM HEX-6 SPEED-UNLOCKED & KDA-BEFORE-GDA FLIP DUEL | RON-v5.5 + RGOA-NS v2.6 + ron_hankel_v3\n"
        f"GPU: {torch.cuda.get_device_name(0)} | {args.steps} steps = {tot_tok/1e6:.2f}M tok | Exact GDA+KDA Recompute Active",
        flush=True,
    )
    print("=" * 134, flush=True)

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "steps": args.steps,
        "tokens_per_arm": tot_tok,
        "ref_quadtriad_wall_s": ref_wall_s,
        "arms": {},
    }

    for name, lm, pat in HEX_ARMS:
        print(f"\n>>> Starting arm: {name} (pattern={pat})", flush=True)
        r = run_arm(name, lm, pat, args, train_arr, val_arr, suites, tok, device, ref_wall_s)
        results["arms"][name] = r
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 134, flush=True)
    print(
        f"{'Arm':18s} | {'Params':>6s} | {'ValCE':>6s} | {'PPL':>6s} | {'CE@T':>6s} | {'MeanBPB':>7s} | "
        f"{'OOD_Py':>6s} | {'Math':>6s} | {'CopyGain':>8s} | {'Tok/s':>6s} | {'VRAM':>6s}",
        flush=True,
    )
    print("-" * 134, flush=True)
    for name, _, _ in HEX_ARMS:
        r = results["arms"][name]
        sb = r["suite_bpbs"]
        print(
            f"{name:18s} | {r['params_m']:5.2f}M | {r['val_ce']:6.4f} | {r['val_ppl']:6.1f} | "
            f"{r['wc_val_ce']:6.4f} | {r['mean_bpb']:7.4f} | {sb['OOD_Python']:6.4f} | {sb['Math_LaTeX']:6.4f} | "
            f"{r['copy_retrieval']['copy_gain_nats']:+8.4f} | {r['tok_s']:6.0f} | {r['peak_vram_mb']:5.0f}M",
            flush=True,
        )
    print("=" * 134, flush=True)
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
