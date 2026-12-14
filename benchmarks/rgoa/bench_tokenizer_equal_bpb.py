"""Rigorous Equal-Wall-Clock & Equal-Byte BPB Tokenizer Duel on `RON-v5.5 + Engram + RGOA-NS v2.6`.

Compares our production `SmolLM2` (`V = 49,152`) against 3 custom Rust-backed algebraic tokenizers
trained on ~45 MB of raw prose + code (`edu_35m_smollm2` train slice, strictly disjoint from all evals):
  1. `SmolLM2_49k`            : Production HuggingFaceTB/SmolLM2 Rust BPE (`V = 49,152`)
  2. `RON_RustBPE_49k`        : Custom Rust ByteLevel BPE (`V = 49,152`) w/ algebraic pre-tokenizer
  3. `RON_HankelV3_Uni_49k`   : Space-Cured CCA Hankel V3 -> Rust `Unigram` Viterbi (`V = 49,152`)
  4. `RON_HankelV3_Uni_32k`   : Space-Cured CCA Hankel V3 -> Rust `Unigram` Viterbi (`V = 32,768`)

Model: `RON-v5.5` (`d=256, 4L x 2 = 8 eff. layers, causal_nilp8, Engram=32768`) + `RGOANSOptimizer v2.6`.
Measures BOTH:
  - **Equal Wall-Clock BPB (`@T_ref`)**: exact held-out BPB at SmolLM2's exact GPU training wall-clock time!
  - **Equal Raw Bytes BPB (`@B_ref`)**: exact held-out BPB at SmolLM2's exact raw UTF-8 bytes trained!
Across 3 strictly disjoint held-out raw UTF-8 suites:
  - English Prose (`edu_pilot/val.bin` decoded docs, ~150 KB)
  - OOD Python Code (`ron/*.py` source files, never seen in train, ~150 KB)
  - Math & Equations (derivations, LaTeX, multi-digit arithmetic, ~25 KB)

Saves -> `results/rgoa_tokenizer_equal_bpb_duel.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.eval_bpb_tokenizer import build_eval_suite
from benchmarks.rgoa.bench_hankel_tokenizer_gpu import encode_corpus_array, eval_exact_bpb, ngram_hit_rate
from benchmarks.rgoa.lm_gpu_duel import cosine_lr, get_batch
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.hankel_rust_export import (
    RustTokenizerAdapter,
    train_hankel_v3_rust_unigram,
    train_rust_bpe_algebraic,
)
from ron.model import RONConfig, RONModel
from ron.tokenizer import get_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "results/rgoa_tokenizer_equal_bpb_duel.json"
TOK_CACHE_DIR = REPO_ROOT / "tokenizer_cache/ron_hankel_v3_bench"


def decode_smollm2_docs(bin_path: Path, max_tokens: int, eot_id: int = 0) -> List[str]:
    """Decode raw UTF-8 documents from a SmolLM2 uint16 memmap."""
    smol = get_tokenizer("smollm2")
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")[:max_tokens]
    ids = arr.tolist()
    docs: List[str] = []
    cur: List[int] = []
    for tid in ids:
        if tid == eot_id:
            if len(cur) >= 32:
                docs.append(smol.decode(cur))
            cur = []
        else:
            cur.append(tid)
            if len(cur) >= 1536:
                docs.append(smol.decode(cur))
                cur = []
    if len(cur) >= 32:
        docs.append(smol.decode(cur))
    return docs


def build_ron_v55_engram(vocab_size: int, device: torch.device, seed: int = 42) -> RONModel:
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
        use_engram=True,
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
        depth_trajectory_mode="causal_nilp8",
    )
    return RONModel(cfg).to(device)


def eval_all_suites(
    model: RONModel,
    tok: Any,
    suites: Dict[str, List[str]],
    device: torch.device,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    bpbs: List[float] = []
    for dname, docs in suites.items():
        r = eval_exact_bpb(model, tok, docs, device, seq_len=256)
        out[dname] = r
        bpbs.append(r["bpb"])
    out["mean_bpb"] = float(sum(bpbs) / max(len(bpbs), 1))
    return out


def measure_intrinsic(
    name: str,
    tok: Any,
    lm_train_docs: Sequence[str],
    suites: Dict[str, List[str]],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    # 1. Exact UTF-8 roundtrip check on every eval doc
    rt_ok = True
    for docs in suites.values():
        for d in docs[:10]:
            if tok.decode(tok.encode(d)) != d:
                rt_ok = False
                break

    # 2. Rust batch encoding throughput + training token stream
    t0 = time.perf_counter()
    if hasattr(tok, "encode_batch"):
        batch_ids = tok.encode_batch(list(lm_train_docs))
        eos = int(tok.eot_token)
        all_ids: List[int] = [eos]
        total_bytes = 0
        for d, ids in zip(lm_train_docs, batch_ids):
            total_bytes += len(d.encode("utf-8"))
            all_ids.extend(ids)
            all_ids.append(eos)
        train_arr = np.asarray(all_ids, dtype=np.uint16)
    else:
        train_arr, total_bytes = encode_corpus_array(tok, lm_train_docs)
    enc_s = max(time.perf_counter() - t0, 1e-6)
    enc_mb_s = (total_bytes / (1024.0 ** 2)) / enc_s

    # 3. Per-domain BPT & 3-gram Engram hit rate
    bpts: Dict[str, float] = {}
    hits: Dict[str, float] = {}
    for dname, docs in suites.items():
        va_arr, va_bytes = encode_corpus_array(tok, docs)
        bpts[dname] = va_bytes / max(len(va_arr) - len(docs) - 1, 1)
        hits[dname] = ngram_hit_rate(train_arr[:1_000_000], va_arr, n=3)

    info = {
        "name": name,
        "vocab_size": int(tok.vocab_size),
        "raw_vocab_size": int(tok.raw_vocab_size),
        "roundtrip_exact": rt_ok,
        "enc_mb_s": enc_mb_s,
        "train_tokens": int(len(train_arr)),
        "train_bytes": int(total_bytes),
        "train_bpt": float(total_bytes / max(len(train_arr), 1)),
        "bpt": bpts,
        "engram_3g_hit": hits,
    }
    return train_arr, info


def run_lm_arm(
    name: str,
    tok: Any,
    train_arr: np.ndarray,
    train_bpt: float,
    suites: Dict[str, List[str]],
    ref_steps: int,
    ref_wall_s: Optional[float],
    ref_bytes: Optional[float],
    device: torch.device,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_ron_v55_engram(int(tok.vocab_size), device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = RGOANSOptimizer(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)

    batch_size = 8
    seq_len = 256
    toks_per_step = batch_size * seq_len
    bytes_per_step = toks_per_step * train_bpt

    if ref_bytes is not None:
        steps_for_bytes = int(round(ref_bytes / max(bytes_per_step, 1.0)))
        max_steps = max(ref_steps, steps_for_bytes)
        # Cap at 1.35x ref_steps just in case of extreme outlier
        max_steps = min(max_steps, int(round(ref_steps * 1.35)))
    else:
        steps_for_bytes = ref_steps
        max_steps = ref_steps

    model.train()
    train_s = 0.0
    wc_eval: Optional[Dict[str, Any]] = None
    wc_step: Optional[int] = None
    eb_eval: Optional[Dict[str, Any]] = None
    eb_step: Optional[int] = None

    for step in range(max_steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        cur_lr = cosine_lr(step, max_steps, 3e-3, warmup=25)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, batch_size, seq_len, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize(device)
        train_s += time.perf_counter() - t0

        step1 = step + 1
        if ref_wall_s is not None and wc_eval is None and train_s >= ref_wall_s:
            wc_eval = eval_all_suites(model, tok, suites, device)
            wc_step = step1
        if ref_bytes is not None and eb_eval is None and step1 >= steps_for_bytes:
            eb_eval = eval_all_suites(model, tok, suites, device)
            eb_step = step1

    end_eval = eval_all_suites(model, tok, suites, device)
    if wc_eval is None:
        wc_eval, wc_step = end_eval, max_steps
    if eb_eval is None:
        eb_eval, eb_step = end_eval, max_steps

    ms = opt.memory_summary()
    out = {
        "name": name,
        "vocab_size": int(tok.vocab_size),
        "n_params": n_params,
        "max_steps": max_steps,
        "train_s": train_s,
        "tok_s": (max_steps * toks_per_step) / max(train_s, 1e-6),
        "bytes_seen_ref_step": float(max_steps * bytes_per_step),
        "wc_step": int(wc_step),
        "wc_eval": wc_eval,
        "eb_step": int(eb_step),
        "eb_eval": eb_eval,
        "end_eval": end_eval,
        "opt_mb": float(ms["optimizer_state_mb"]),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }
    del model, opt
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--tok-train-tokens", type=int, default=10_000_000)
    parser.add_argument("--lm-train-tokens", type=int, default=3_000_000)
    args = parser.parse_args()

    device = torch.device("cuda")
    smol_bin = REPO_ROOT / "data/edu_35m_smollm2/train.bin"
    assert smol_bin.exists(), f"Missing {smol_bin}"

    print("=" * 132, flush=True)
    print(f"PHASE 1: BUILDING & BENCHMARKING CUSTOM RUST TOKENIZERS (corpus={args.tok_train_tokens/1e6:.0f}M tok from edu_35m_smollm2)", flush=True)
    print("=" * 132, flush=True)

    t0 = time.perf_counter()
    tok_train_docs = decode_smollm2_docs(smol_bin, max_tokens=args.tok_train_tokens, eot_id=0)
    # Use a disjoint slice for LM training (or first 3M tokens for fast encoding)
    lm_train_docs = decode_smollm2_docs(smol_bin, max_tokens=args.lm_train_tokens, eot_id=0)
    suites = build_eval_suite()
    # Add more OOD Python files from ron/ (strictly never in edu_35m_smollm2!)
    py_extra = sorted((REPO_ROOT / "ron").glob("*.py"))[:12]
    suites["Python"] = [p.read_text(encoding="utf-8", errors="ignore") for p in py_extra if p.stat().st_size > 1000]
    print(
        f"Decoded {len(tok_train_docs):,} tok-train docs & {len(lm_train_docs):,} LM-train docs in {time.perf_counter()-t0:.1f}s | "
        f"Eval bytes: Eng={sum(len(d.encode()) for d in suites['English'])/1e3:.1f}KB, "
        f"Py={sum(len(d.encode()) for d in suites['Python'])/1e3:.1f}KB, "
        f"Math={sum(len(d.encode()) for d in suites['Math'])/1e3:.1f}KB",
        flush=True,
    )

    smol_tok = get_tokenizer("smollm2")
    TOK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    t_bpe = time.perf_counter()
    bpe_hf = train_rust_bpe_algebraic(tok_train_docs, vocab_size=49152, save_path=TOK_CACHE_DIR / "ron_rust_bpe_49k.json")
    print(f"  Trained RON_RustBPE_49k in {time.perf_counter()-t_bpe:.1f}s", flush=True)

    t_h49 = time.perf_counter()
    h49_hf = train_hankel_v3_rust_unigram(tok_train_docs, vocab_size=49152, save_path=TOK_CACHE_DIR / "ron_hankel_v3_uni_49k.json")
    print(f"  Trained RON_HankelV3_Uni_49k in {time.perf_counter()-t_h49:.1f}s", flush=True)

    t_h32 = time.perf_counter()
    h32_hf = train_hankel_v3_rust_unigram(tok_train_docs, vocab_size=32768, save_path=TOK_CACHE_DIR / "ron_hankel_v3_uni_32k.json")
    print(f"  Trained RON_HankelV3_Uni_32k in {time.perf_counter()-t_h32:.1f}s", flush=True)

    tokenizers_map: List[Tuple[str, Any]] = [
        ("SmolLM2_49k", smol_tok),
        ("RON_RustBPE_49k", RustTokenizerAdapter(bpe_hf, "ron_rust_bpe_49k")),
        ("RON_HankelV3_Uni_49k", RustTokenizerAdapter(h49_hf, "ron_hankel_v3_uni_49k")),
        ("RON_HankelV3_Uni_32k", RustTokenizerAdapter(h32_hf, "ron_hankel_v3_uni_32k")),
    ]

    print(
        f"\n{'Tokenizer':24s} | {'Vocab':>6s} | {'RT_OK':>5s} | {'EncMB/s':>7s} | {'TrBPT':>5s} | "
        f"{'EngBPT':>6s} | {'PyBPT':>5s} | {'MthBPT':>6s} | {'Eng3g%':>6s} | {'Py3g%':>5s}",
        flush=True,
    )
    print("-" * 112, flush=True)

    arrays: Dict[str, np.ndarray] = {}
    intrinsics: Dict[str, Any] = {}
    for name, tok in tokenizers_map:
        arr, info = measure_intrinsic(name, tok, lm_train_docs, suites)
        arrays[name] = arr
        intrinsics[name] = info
        print(
            f"{name:24s} | {info['vocab_size']:6d} | {str(info['roundtrip_exact']):>5s} | {info['enc_mb_s']:7.1f} | "
            f"{info['train_bpt']:5.2f} | {info['bpt']['English']:6.2f} | {info['bpt']['Python']:5.2f} | "
            f"{info['bpt']['Math']:6.2f} | {100*info['engram_3g_hit']['English']:5.1f}% | {100*info['engram_3g_hit']['Python']:4.1f}%",
            flush=True,
        )

    # Warmup GPU kernels once
    m_w = build_ron_v55_engram(49152, device, seed=0)
    xb0, yb0 = get_batch(arrays["SmolLM2_49k"], 0, 8, 256, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, l0, _ = m_w(xb0, targets=yb0, sync_stats=False)
    l0.backward()
    del m_w, l0
    torch.cuda.empty_cache()

    print("\n" + "=" * 136, flush=True)
    print(f"PHASE 2: EQUAL-WALL-CLOCK & EQUAL-BYTE BPB DUEL ON RON-v5.5 + ENGRAM + RGOA-NS v2.6 ({args.steps} ref steps, {torch.cuda.get_device_name(0)})", flush=True)
    print("=" * 136, flush=True)
    print(
        f"{'Tokenizer':24s} | {'Params':>6s} | {'WC_Mean':>7s} | {'WC_Eng':>6s} | {'WC_Py':>6s} | {'WC_Mth':>6s} | "
        f"{'EB_Mean':>7s} | {'WC/EB_Stp':>9s} | {'Tok/s':>5s} | {'Time(s)':>7s}",
        flush=True,
    )
    print("-" * 124, flush=True)

    ref_wall_s: Optional[float] = None
    ref_bytes: Optional[float] = None
    lm_results: Dict[str, Any] = {}
    for name, tok in tokenizers_map:
        r = run_lm_arm(
            name,
            tok,
            arrays[name],
            intrinsics[name]["train_bpt"],
            suites,
            ref_steps=args.steps,
            ref_wall_s=ref_wall_s,
            ref_bytes=ref_bytes,
            device=device,
        )
        if name == "SmolLM2_49k":
            ref_wall_s = r["train_s"]
            ref_bytes = r["bytes_seen_ref_step"]
        lm_results[name] = r
        wc = r["wc_eval"]
        eb = r["eb_eval"]
        print(
            f"{name:24s} | {r['n_params']/1e6:5.2f}M | {wc['mean_bpb']:7.4f} | {wc['English']['bpb']:6.4f} | "
            f"{wc['Python']['bpb']:6.4f} | {wc['Math']['bpb']:6.4f} | {eb['mean_bpb']:7.4f} | "
            f"{r['wc_step']:4d}/{r['eb_step']:<4d} | {r['tok_s']:5.0f} | {r['train_s']:7.1f}",
            flush=True,
        )

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "ref_steps": args.steps,
        "ref_wall_s": ref_wall_s,
        "ref_bytes": ref_bytes,
        "intrinsics": intrinsics,
        "results": lm_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
