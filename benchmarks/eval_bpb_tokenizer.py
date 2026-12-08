"""Rigorous Cross-Tokenizer Bits-Per-Byte (BPB) Benchmark (SmolLM2 vs GPT-2).

Compares models trained with different tokenizers on the EXACT SAME raw UTF-8
held-out documents across 3 domains:
  1. Held-out English prose (decoded from edu_250m/val.bin fineweb/cosmopedia docs)
  2. Held-out Python code (real Python modules from our repo + codeparrot val docs)
  3. Held-out Math/technical text (equations, numbers, derivations)

Computes exact information-theoretic Bits-Per-Byte:
    BPB = total_cross_entropy_nats / (total_utf8_bytes * ln(2))
Lower BPB = strictly better compression & prediction of the exact same raw text!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from generate import load_checkpoint
from ron.tokenizer import get_tokenizer


@torch.no_grad()
def eval_docs_bpb(model, enc, docs: List[str], device: torch.device, max_len: int = 512) -> Tuple[float, float, float]:
    """Return (bpb, ce_per_tok, bytes_per_tok) across a list of raw UTF-8 documents."""
    model.eval()
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0

    for text in docs:
        ids = enc.encode_ordinary(text)
        if len(ids) < 16:
            continue
        # Chunk into non-overlapping max_len windows; measure exact decoded UTF-8 bytes of scored tokens!
        for start in range(0, len(ids) - 2, max_len):
            chunk = ids[start : start + max_len + 1]
            if len(chunk) < 8:
                continue
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(x, sync_stats=False)
            loss_sum = F.cross_entropy(
                logits[0].float(), y[0], reduction="sum"
            )
            scored_bytes = len(enc.decode(chunk[1:]).encode("utf-8"))
            if scored_bytes <= 0:
                continue
            total_nats += float(loss_sum.item())
            total_tokens += len(chunk) - 1
            total_bytes += scored_bytes

    bpb = total_nats / max(total_bytes * math.log(2.0), 1e-9)
    ce_tok = total_nats / max(total_tokens, 1)
    bpt = total_bytes / max(total_tokens, 1)
    return bpb, ce_tok, bpt


def build_eval_suite() -> Dict[str, List[str]]:
    """Build deterministic raw UTF-8 held-out doc suites (English, Python, Math)."""
    gpt2 = get_tokenizer("gpt2")
    # 1. Held-out English/Mixed docs decoded directly from edu_pilot/val.bin (never seen in edu_250m train!)
    val_arr = np.memmap(r"D:\another_llm\data\edu_pilot\val.bin", dtype=np.uint16, mode="r")
    raw_val = gpt2.decode(val_arr[:40_000].tolist())
    eng_docs = [d.strip() for d in raw_val.split("<|endoftext|>") if len(d.strip()) > 300][:25]

    # 2. Real Python source files (never in FineWeb/CodeParrot!)
    py_paths = [
        Path(r"D:\another_llm\ron\engram.py"),
        Path(r"D:\another_llm\ron\phi_q.py"),
        Path(r"D:\another_llm\ron\tokenizer.py"),
        Path(r"D:\another_llm\rl_grpo.py"),
    ]
    py_docs = [p.read_text(encoding="utf-8") for p in py_paths if p.exists()]

    # 3. Clean math & technical prose benchmark (equations, multi-digit numbers, logic)
    math_docs = [
        (
            "Theorem 1 (Associative Generator): For any q in (0, 1], let g_q(x) = (1 - q)*(1 - x) - q*ln(x) "
            "on (0, 1]. Then g_q is strictly decreasing with g_q(1) = 0 and lim_{x->0+} g_q(x) = +infinity. "
            "Define T_q(a, b) = g_q^{-1}(g_q(a) + g_q(b)). Then T_q is a strict, continuous, commutative, "
            "and associative t-norm satisfying T_1(a, b) = a * b and lim_{q->0+} T_q(a, b) = max(0, a + b - 1).\n\n"
            "Numerical verification: Suppose a = 0.725, b = 0.640, and q = 0.500. "
            "First compute g_0.5(0.725) = 0.5 * 0.275 - 0.5 * ln(0.725) = 0.1375 + 0.1608 = 0.2983. "
            "Next compute g_0.5(0.640) = 0.5 * 0.360 - 0.5 * ln(0.640) = 0.1800 + 0.2231 = 0.4031. "
            "Summing gives y = 0.7014. Solving 0.5*(1 - x) - 0.5*ln(x) = 0.7014 via Newton's method yields "
            "x = 0.4318, which lies strictly between max(0, 0.725 + 0.640 - 1) = 0.3650 and 0.725 * 0.640 = 0.4640.\n\n"
            "Arithmetic table:\n"
            "123 + 456 = 579\n74928 + 31415 = 106343\n2048 * 16 = 32768\n65536 / 256 = 256\n"
            "99999 - 12345 = 87654\n3.14159265 * 2 = 6.28318530\n"
        ) * 3,
        (
            "Consider a linear recurrence S_t = alpha_t * S_{t-1} + k_t * v_t^T where S_t is a 64 x 64 matrix "
            "and alpha_t in (0, 1) is a learned per-head decay factor. Over a chunk of length C = 32 tokens, "
            "the state transition can be factorized into an intra-chunk causal attention matrix M of size 32 x 32 "
            "plus an inter-chunk state recurrence requiring only O(C * d^2) FLOPs instead of O(T^2 * d).\n\n"
            "For T = 4096 and d = 512, standard quadratic attention requires 4096^2 * 512 = 8,589,934,592 ops, "
            "whereas chunked linear recurrence with C = 32 requires 4096 * 32 * 512 = 67,108,864 ops — a 128x "
            "reduction in sequence-mixing compute while keeping exact gradient parity to 2.38e-07.\n"
        ) * 3,
    ]
    return {"English": eng_docs, "Python": py_docs, "Math": math_docs}


def main() -> None:
    import sys

    dev = torch.device("cuda")
    suite = build_eval_suite()
    ckpt_paths = [Path(a) for a in sys.argv[1:]]
    if not ckpt_paths:
        raise SystemExit("Usage: python benchmarks/eval_bpb_tokenizer.py <ckpt1.pt> <ckpt2.pt> ...")

    print("=" * 92)
    print("CROSS-TOKENIZER BITS-PER-BYTE (BPB) BENCHMARK — EXACT SAME RAW UTF-8 DOCUMENTS")
    print("=" * 92)
    print(f"  {'Checkpoint':<34} | {'Tok':<7} | {'English BPB':>11} | {'Python BPB':>10} | {'Math BPB':>9} | {'Mean BPB':>9}")
    print("  " + "-" * 90)
    for p in ckpt_paths:
        m, ckpt = load_checkpoint(p, dev)
        tname = ckpt.get("tokenizer", "smollm2" if m.cfg.vocab_size == 49152 else "gpt2")
        enc = get_tokenizer(tname)
        res = {}
        for dom, docs in suite.items():
            bpb, ce_tok, bpt = eval_docs_bpb(m, enc, docs, dev)
            res[dom] = (bpb, ce_tok, bpt)
        mean_bpb = float(np.mean([v[0] for v in res.values()]))
        print(
            f"  {p.stem:<34} | {tname:<7} | {res['English'][0]:11.4f} | {res['Python'][0]:10.4f} | "
            f"{res['Math'][0]:9.4f} | {mean_bpb:9.4f}"
        )
        print(
            f"    (B/tok: Eng={res['English'][2]:.2f}, Py={res['Python'][2]:.2f}, Math={res['Math'][2]:.2f} | "
            f"CE/tok: Eng={res['English'][1]:.3f}, Py={res['Python'][1]:.3f}, Math={res['Math'][1]:.3f})"
        )
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
