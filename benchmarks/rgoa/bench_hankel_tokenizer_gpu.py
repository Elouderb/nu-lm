"""Real-Scale GPU Bits-Per-Byte (`BPB`) Duel: `EngramAwareHankelV2` vs Matched `BPE` (`V = 8,192`) on `RON-v5 + CausalDepth` (+/- `Engram`)!

Directly tests Finding 1 (`LANG-49`, `LANG-51`, `LANG-52`) on GPU at matched vocab (`V = 8,192`)
and matched raw UTF-8 byte training budgets across a 2 x 2 co-design matrix:
  1. `MatchedBPE_8k`           (`use_engram=False`)
  2. `MatchedBPE_8k + Engram`  (`use_engram=True`, `engram_table_size=32768`)
  3. `HankelV2_8k`             (`use_engram=False`)
  4. `HankelV2_8k + Engram`    (`use_engram=True`, `engram_table_size=32768`)

Evaluates EXACT cross-tokenizer Bits-Per-Byte (`BPB = total_nats / (utf8_bytes * ln 2)`, scoring
100% of every held-out document's bytes via a dedicated BOS/`eot_token` row!) on:
  - Held-out `edu_val` prose (`~200 KB`)
  - Strictly held-out **OOD Python** (`ron/*.py`, never seen by tokenizer or LM!)

Saves -> `results/rgoa_hankel_tokenizer_gpu_bpb.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from benchmarks.rgoa.lm_gpu_duel import TRAIN_BIN, VAL_BIN, cosine_lr, get_batch, load_memmap
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.hankel_tokenizer import EngramAwareHankelV2Tokenizer, MatchedBPETokenizer
from ron.model import RONConfig, RONModel

REPO_ROOT = Path(__file__).resolve().parents[2]


def prepare_mixed_corpora(
    train_prose_tokens: int = 1_000_000,
    val_prose_tokens: int = 60_000,
) -> Tuple[List[str], List[str], List[str]]:
    """Build strictly disjoint raw UTF-8 train, held-out prose val, and held-out OOD Python docs."""
    gpt2 = tiktoken.get_encoding("gpt2")
    tr_ids = load_memmap(TRAIN_BIN)[:train_prose_tokens].tolist()
    va_ids = load_memmap(VAL_BIN)[:val_prose_tokens].tolist()

    # Decode into ~4KB documents split on GPT-2 EOT (50256)
    def _split_docs(ids: List[int], max_doc_tokens: int = 1024) -> List[str]:
        docs: List[str] = []
        cur: List[int] = []
        for tid in ids:
            if tid == 50256:
                if len(cur) >= 32:
                    docs.append(gpt2.decode(cur))
                cur = []
            else:
                cur.append(tid)
                if len(cur) >= max_doc_tokens:
                    docs.append(gpt2.decode(cur))
                    cur = []
        if len(cur) >= 32:
            docs.append(gpt2.decode(cur))
        return docs

    train_prose = _split_docs(tr_ids)
    val_prose = _split_docs(va_ids)

    # Mix in non-`ron/` Python files (benchmarks/ + tests/) into training so Engram sees code too,
    # while holding out `ron/*.py` strictly untouched as OOD Python evaluation!
    train_py_files = sorted(
        list((REPO_ROOT / "benchmarks" / "rgoa").glob("*.py"))
        + list((REPO_ROOT / "tests" / "rgoa").glob("*.py"))
    )
    train_py = [p.read_text(encoding="utf-8", errors="ignore") for p in train_py_files if p.stat().st_size > 500]

    ood_py_files = sorted(list((REPO_ROOT / "ron").glob("*.py")))[:20]
    ood_py = [p.read_text(encoding="utf-8", errors="ignore") for p in ood_py_files if p.stat().st_size > 500]

    # Repeat train_py lightly (~15% code share in training mix, matching balanced prose+code curation!)
    train_docs = train_prose + train_py * 3
    return train_docs, val_prose, ood_py


def encode_corpus_array(tok: Any, docs: Sequence[str]) -> Tuple[np.ndarray, int]:
    """Encode documents with dedicated BOS/EOT separators; return (uint16 token array, total utf8 bytes)."""
    eos = int(tok.eot_token)
    all_ids: List[int] = [eos]
    total_bytes = 0
    for d in docs:
        total_bytes += len(d.encode("utf-8"))
        all_ids.extend(tok.encode(d))
        all_ids.append(eos)
    return np.asarray(all_ids, dtype=np.uint16), total_bytes


def ngram_hit_rate(train_ids: np.ndarray, val_ids: np.ndarray, n: int = 3) -> float:
    """Exact fraction of held-out n-grams observed in training corpus (Engram memorization ceiling!)."""
    tr = train_ids.tolist()
    va = val_ids.tolist()
    seen = set()
    for i in range(len(tr) - n + 1):
        seen.add(tuple(tr[i : i + n]))
    hits = 0
    tot = max(len(va) - n + 1, 1)
    for i in range(len(va) - n + 1):
        if tuple(va[i : i + n]) in seen:
            hits += 1
    return hits / tot


@torch.no_grad()
def eval_exact_bpb(
    model: RONModel,
    tok: Any,
    docs: Sequence[str],
    device: torch.device,
    seq_len: int = 256,
) -> Dict[str, float]:
    """Score 100% of every held-out document's raw UTF-8 bytes with exact BOS/`eot_token` prefix."""
    model.eval()
    eos = int(tok.eot_token)
    total_nats = 0.0
    total_bytes = 0
    total_toks = 0

    for doc in docs:
        b_len = len(doc.encode("utf-8"))
        if b_len == 0:
            continue
        ids = tok.encode(doc)
        if not ids:
            continue
        total_bytes += b_len
        total_toks += len(ids)

        # Prefix with BOS=eot_token so EVERY token (including token 0!) is scored cleanly!
        full = [eos] + ids
        # Non-overlapping windows of length `seq_len` (scoring every target position exactly once!)
        pos = 0
        while pos < len(ids):
            chunk_in = full[pos : pos + seq_len]
            chunk_tg = ids[pos : pos + seq_len]
            L = len(chunk_tg)
            xb = torch.tensor(chunk_in[:L], dtype=torch.long, device=device).unsqueeze(0)
            yb = torch.tensor(chunk_tg[:L], dtype=torch.long, device=device).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(xb, targets=None, sync_stats=False)
            nats = float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum").item())
            total_nats += nats
            pos += seq_len

    model.train()
    bpb = total_nats / (max(total_bytes, 1) * math.log(2.0))
    return {
        "bpb": bpb,
        "nats_per_tok": total_nats / max(total_toks, 1),
        "bytes_per_tok": total_bytes / max(total_toks, 1),
        "total_bytes": float(total_bytes),
        "total_toks": float(total_toks),
    }


def build_ron_v5_tok_model(vocab_size: int, use_engram: bool, device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=vocab_size,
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
        use_engram=use_engram,
        engram_tensorized=False,
        engram_dim=64,
        engram_table_size=32768,
        engram_lean_gate=True,
        engram_layers=[0, 2],
        routing_mode="loop",
        loop_mode="quad_triad",
        loop_repeats=2,
        loop_pass2_init=1.0,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=16,
        depth_trajectory_mode="causal_kgram",
    )
    return RONModel(cfg).to(device)


def run_arm(
    name: str,
    tok: Any,
    train_arr: np.ndarray,
    val_prose: Sequence[str],
    ood_py: Sequence[str],
    use_engram: bool,
    steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_ron_v5_tok_model(tok.vocab_size, use_engram=use_engram, device=device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = RGOANSOptimizer(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    model.train()
    train_s = 0.0
    warmup = max(25, steps // 20)
    for step in range(steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        cur_lr = cosine_lr(step, steps, 3e-3, warmup=warmup)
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

    prose_m = eval_exact_bpb(model, tok, val_prose, device, seq_len=256)
    py_m = eval_exact_bpb(model, tok, ood_py, device, seq_len=256)
    return {
        "name": name,
        "tokenizer": tok.name,
        "use_engram": use_engram,
        "steps": steps,
        "n_params": n_params,
        "prose_bpb": prose_m["bpb"],
        "py_bpb": py_m["bpb"],
        "prose_bpt": prose_m["bytes_per_tok"],
        "py_bpt": py_m["bytes_per_tok"],
        "train_s": train_s,
        "tok_s": (steps * 8 * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--base-steps", type=int, default=600)
    args = parser.parse_args()

    device = torch.device("cuda")
    print("Preparing strictly disjoint mixed prose+code train / edu_val / OOD Python corpora...", flush=True)
    train_docs, val_prose, ood_py = prepare_mixed_corpora()
    tr_bytes = sum(len(d.encode("utf-8")) for d in train_docs)
    va_bytes = sum(len(d.encode("utf-8")) for d in val_prose)
    py_bytes = sum(len(d.encode("utf-8")) for d in ood_py)
    print(f"  Train={tr_bytes/1e6:.2f} MB ({len(train_docs)} docs) | ValProse={va_bytes/1e3:.1f} KB | OOD_Py={py_bytes/1e3:.1f} KB", flush=True)

    t0 = time.perf_counter()
    bpe = MatchedBPETokenizer.train(train_docs, vocab_size=args.vocab_size, min_count=4)
    t_bpe = time.perf_counter() - t0
    t0 = time.perf_counter()
    eh2 = EngramAwareHankelV2Tokenizer.train(train_docs, vocab_size=args.vocab_size, min_count=4, em_iters=3)
    t_eh2 = time.perf_counter() - t0

    bpe_tr, _ = encode_corpus_array(bpe, train_docs)
    eh2_tr, _ = encode_corpus_array(eh2, train_docs)
    bpe_va, _ = encode_corpus_array(bpe, val_prose)
    eh2_va, _ = encode_corpus_array(eh2, val_prose)
    bpe_py, _ = encode_corpus_array(bpe, ood_py)
    eh2_py, _ = encode_corpus_array(eh2, ood_py)

    bpe_bpt = tr_bytes / len(bpe_tr)
    eh2_bpt = tr_bytes / len(eh2_tr)
    bpe_hit3 = ngram_hit_rate(bpe_tr, bpe_va, n=3)
    eh2_hit3 = ngram_hit_rate(eh2_tr, eh2_va, n=3)
    bpe_py_hit3 = ngram_hit_rate(bpe_tr, bpe_py, n=3)
    eh2_py_hit3 = ngram_hit_rate(eh2_tr, eh2_py, n=3)

    print(f"  MatchedBPE  (V={bpe.vocab_size}, {t_bpe:.1f}s) | bpt={bpe_bpt:.3f} | 3g-hit prose={bpe_hit3:.3f} py={bpe_py_hit3:.3f} | purity={bpe.frame_purity_stats()}", flush=True)
    print(f"  HankelV2    (V={eh2.vocab_size}, {t_eh2:.1f}s) | bpt={eh2_bpt:.3f} | 3g-hit prose={eh2_hit3:.3f} py={eh2_py_hit3:.3f} | purity={eh2.frame_purity_stats()}", flush=True)

    # Match EXACT raw UTF-8 bytes seen during training!
    steps_bpe = args.base_steps
    steps_eh2 = int(round(args.base_steps * (bpe_bpt / eh2_bpt)))
    print(f"  Matched raw-byte budget: BPE={steps_bpe} steps ({steps_bpe*2048*bpe_bpt/1e6:.2f} MB) | HankelV2={steps_eh2} steps ({steps_eh2*2048*eh2_bpt/1e6:.2f} MB)\n", flush=True)

    print("=" * 124)
    print(f"REAL-SCALE GPU BPB DUEL: MatchedBPE vs EngramAwareHankelV2 (V={args.vocab_size}, RON-v5+CausalDepth, RGOANS)")
    print("=" * 124)
    print(f"{'Arm':<26} | {'Steps':>5} | {'Params':>7} | {'ProseBPB':>8} | {'OOD_PyBPB':>9} | {'PrsBPT':>6} | {'PyBPT':>6} | {'Time(s)':>7} | {'PeakMB':>6}")
    print("-" * 124)

    arms = [
        ("MatchedBPE_8k",           bpe, bpe_tr, False, steps_bpe),
        ("MatchedBPE_8k+Engram",    bpe, bpe_tr, True,  steps_bpe),
        ("HankelV2_8k",             eh2, eh2_tr, False, steps_eh2),
        ("HankelV2_8k+Engram",      eh2, eh2_tr, True,  steps_eh2),
    ]
    results = []
    for name, tok, tr_arr, use_eng, stp in arms:
        r = run_arm(name, tok, tr_arr, val_prose, ood_py, use_engram=use_eng, steps=stp, device=device)
        results.append(r)
        print(
            f"{name:<26} | {stp:>5d} | {r['n_params']/1e6:>6.2f}M | {r['prose_bpb']:>8.4f} | "
            f"{r['py_bpb']:>9.4f} | {r['prose_bpt']:>6.3f} | {r['py_bpt']:>6.3f} | "
            f"{r['train_s']:>7.2f} | {r['peak_vram_mb']:>6.1f}",
            flush=True,
        )

    # Also report exact Tokenizer-Engram DiD synergy!
    bpe_eng_gain = results[1]["prose_bpb"] - results[0]["prose_bpb"]
    eh2_eng_gain = results[3]["prose_bpb"] - results[2]["prose_bpb"]
    bpe_py_gain = results[1]["py_bpb"] - results[0]["py_bpb"]
    eh2_py_gain = results[3]["py_bpb"] - results[2]["py_bpb"]
    print("-" * 124)
    print(f"  Engram BPB Gain (Prose) : BPE={bpe_eng_gain:+.4f} | HankelV2={eh2_eng_gain:+.4f} | DiD={eh2_eng_gain - bpe_eng_gain:+.4f}")
    print(f"  Engram BPB Gain (OOD Py): BPE={bpe_py_gain:+.4f} | HankelV2={eh2_py_gain:+.4f} | DiD={eh2_py_gain - bpe_py_gain:+.4f}")

    out_path = REPO_ROOT / "results/rgoa_hankel_tokenizer_gpu_bpb.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "vocab_size": args.vocab_size,
                "intrinsic": {
                    "bpe_bpt": bpe_bpt, "eh2_bpt": eh2_bpt,
                    "bpe_3g_hit_prose": bpe_hit3, "eh2_3g_hit_prose": eh2_hit3,
                    "bpe_3g_hit_py": bpe_py_hit3, "eh2_3g_hit_py": eh2_py_hit3,
                    "bpe_purity": bpe.frame_purity_stats(), "eh2_purity": eh2.frame_purity_stats(),
                },
                "results": results,
                "engram_did_prose": eh2_eng_gain - bpe_eng_gain,
                "engram_did_py": eh2_py_gain - bpe_py_gain,
            },
            indent=2,
        )
    )
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
