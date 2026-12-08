"""Deterministic 65,536-token apples-to-apples eval across all Round 15 checkpoints."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from generate import load_checkpoint


@torch.no_grad()
def eval_det(model, val: np.ndarray, dev: torch.device, n_batches: int = 32, bs: int = 4, sl: int = 512) -> float:
    tot = 0.0
    for b in range(n_batches):
        xs, ys = [], []
        for i in range(bs):
            s = (b * bs + i) * (sl + 1)
            c = val[s : s + sl + 1].astype(np.int64)
            xs.append(c[:-1])
            ys.append(c[1:])
        x = torch.from_numpy(np.stack(xs)).to(dev)
        y = torch.from_numpy(np.stack(ys)).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        tot += float(loss.item())
    return tot / n_batches


def main() -> None:
    dev = torch.device("cuda")
    val = np.memmap(r"D:\another_llm\data\edu_pilot\val.bin", dtype=np.uint16, mode="r")
    ckpts = [
        ("0-FFN control (0.00 MB)", r"D:\another_llm\checkpoints\round15_logic\ron_v2_no_ffn_s42.pt"),
        ("Non-Rev DiffLogic (0.09 MB, awake)", r"D:\another_llm\checkpoints\round15_awake\ron_v2_logic_nonrev_s42.pt"),
        ("Hadamard Spline (0.07 MB, 0 gates)", r"D:\another_llm\checkpoints\round15_awake\ron_v2_hadamard_spline_s42.pt"),
        ("Logic Pure 2-in (0.09 MB, sleepy 0.4%)", r"D:\another_llm\checkpoints\round15_logic\ron_v2_logic_pure_s42.pt"),
        ("Logic Pure 2-in (0.09 MB, awake 29%)", r"D:\another_llm\checkpoints\round15_awake\ron_v2_logic_pure_s42.pt"),
        ("Logic Triadic 3-in (0.10 MB, sleepy)", r"D:\another_llm\checkpoints\round15_logic\ron_v2_logic_triadic_s42.pt"),
        ("Logic Triadic 3-in (0.10 MB, awake)", r"D:\another_llm\checkpoints\round15_awake\ron_v2_logic_triadic_s42.pt"),
        ("WH-Gated-6 Phi_q (0.76 MB, zero-mul)", r"D:\another_llm\checkpoints\round16_algebraic\ron_v2_wh_gated_6_s42.pt"),
        ("WH-Spline-6 (0.62 MB, zero-mul)", r"D:\another_llm\checkpoints\round16_algebraic\ron_v2_wh_spline_6_s42.pt"),
        ("WH-Triadic-Logic-Deep (0.34 MB, 0-mul)", r"D:\another_llm\checkpoints\round16_algebraic\ron_v2_wh_logic_deep_s42.pt"),
        ("Logic Hybrid q=1 (3.28 MB)", r"D:\another_llm\checkpoints\round15_logic\ron_v2_logic_hybrid_q1_s42.pt"),
        ("Logic Hybrid Phi_q (3.28 MB)", r"D:\another_llm\checkpoints\round15_logic\ron_v2_logic_hybrid_s42.pt"),
        ("BitNet b1.58 (3.16 MB)", r"D:\another_llm\checkpoints\round15_logic\ron_v2_assistant_s42.pt"),
    ]
    print(f"{'Arm':<40} | {'Det65k CE':>9} | {'PPL':>7} | {'vs 0-FFN':>9}")
    print("-" * 74)
    base_ce = None
    for label, p in ckpts:
        m, _ = load_checkpoint(Path(p), dev)
        ce = eval_det(m, val, dev)
        if base_ce is None:
            base_ce = ce
        print(f"{label:<40} | {ce:9.4f} | {math.exp(ce):7.1f} | {ce - base_ce:+9.4f}")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
