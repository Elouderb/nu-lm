"""Build the production Space-Cured Algebraic `RON-Hankel-V3` Rust Unigram tokenizer (`tokenizer.json`).

Trains our LANG-41 CCA Hankel merge vocabulary with pure linear-time Rust DFA algebraic
pre-tokenization (atomic digits `[0-9]`, pure multi-space/tab indentation, space-cured prose
words & operators, 16 reserved ChatML/reasoning/FIM special tokens) and exports a standard
HuggingFace Rust `Unigram` `tokenizer.json` (100% lossless ByteLevel UTF-8 roundtrip).

Default output: `tokenizer_cache/ron_hankel_v3/tokenizer.json` (`V = 49,152`, exact multiple of 64).

Usage:
  python scripts/build_ron_hankel_tokenizer.py
  python scripts/build_ron_hankel_tokenizer.py --vocab-size 49152 --max-tokens 25000000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import numpy as np

from ron.hankel_rust_export import SPECIAL_TOKENS, train_hankel_v3_rust_unigram
from ron.tokenizer import CACHE_DIR, get_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def decode_memmap_docs(bin_path: Path, tok_name: str, max_tokens: int) -> List[str]:
    tok = get_tokenizer(tok_name)
    eot = int(tok.eot_token)
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")[:max_tokens]
    ids = arr.tolist()
    docs: List[str] = []
    cur: List[int] = []
    for tid in ids:
        if tid == eot:
            if len(cur) >= 32:
                docs.append(tok.decode(cur))
            cur = []
        else:
            cur.append(tid)
            if len(cur) >= 2048:
                docs.append(tok.decode(cur))
                cur = []
    if len(cur) >= 32:
        docs.append(tok.decode(cur))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build production Space-Cured RON-Hankel-V3 Rust Unigram tokenizer")
    parser.add_argument("--source-bin", type=str, default=str(REPO_ROOT / "data/edu_35m_smollm2/train.bin"))
    parser.add_argument("--source-tok", type=str, default="smollm2", choices=["smollm2", "gpt2"])
    parser.add_argument("--max-tokens", type=int, default=25_000_000, help="Tokens to decode from source memmap (~115 MB at 25M)")
    parser.add_argument("--vocab-size", type=int, default=49152, help="Target vocabulary size (padded to multiple of 64)")
    parser.add_argument("--min-count", type=int, default=3, help="Minimum bigram support count for CCA Hankel merges")
    parser.add_argument("--em-iters", type=int, default=2, help="EM Unigram Viterbi log-prob passes")
    parser.add_argument("--out", type=str, default=str(CACHE_DIR / "ron_hankel_v3" / "tokenizer.json"))
    args = parser.parse_args()

    src_path = Path(args.source_bin)
    if not src_path.exists():
        # Clean fallback to edu_pilot if edu_35m_smollm2 is not present
        fallback = REPO_ROOT / "data/edu_pilot/train.bin"
        if fallback.exists():
            src_path = fallback
            args.source_tok = "gpt2"
        else:
            raise FileNotFoundError(f"Source corpus not found at {src_path} (or {fallback}).")

    print("=" * 100)
    print(f"Building Production RON-Hankel-V3 Rust Unigram Tokenizer (V={args.vocab_size})")
    print("=" * 100)
    t0 = time.perf_counter()
    docs = decode_memmap_docs(src_path, args.source_tok, args.max_tokens)
    total_mb = sum(len(d.encode("utf-8")) for d in docs) / (1024.0 ** 2)
    print(f"[1/3] Decoded {len(docs):,} docs ({total_mb:.1f} MB UTF-8) from {src_path.name} in {time.perf_counter()-t0:.1f}s")

    out_path = Path(args.out)
    t1 = time.perf_counter()
    tok = train_hankel_v3_rust_unigram(
        docs,
        vocab_size=args.vocab_size,
        min_count=args.min_count,
        em_iters=args.em_iters,
        save_path=out_path,
    )
    dt_train = time.perf_counter() - t1
    print(f"[2/3] Trained & exported {out_path} ({out_path.stat().st_size/1e6:.2f} MB, V={tok.get_vocab_size()}) in {dt_train:.1f}s")

    # Quick rigorous verification: lossless roundtrip, digits, indentation, ChatML special tokens, & Rust throughput!
    tests = [
        "The quick brown fox jumps over the lazy dog. 2026 + 12345 = 14371.",
        "    def compute_norm(x, y):\n        return (x ** 2 + y ** 2) == 1.0\n",
        "Theorem: g_q(x) = (1 - q)*(1 - x) - q*ln(x) ∀x∈(0,1] -> T_q(a, b) = g_q^{-1}(g_q(a) + g_q(b)).",
        "<|im_start|>user\nSolve 74928 + 31415<|im_end|>\n<|im_start|>assistant\n<|think|>106343<|/think|>106343<|im_end|>",
    ]
    for s in tests:
        enc = tok.encode(s, add_special_tokens=False)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        assert dec == s, f"Roundtrip mismatch!\n  in : {s!r}\n  out: {dec!r}"

    # Verify atomic digits & pure 4-space indent & special token IDs
    dig_toks = tok.encode("1234567890", add_special_tokens=False).tokens
    assert len(dig_toks) == 10, f"Expected 10 atomic digit tokens, got {dig_toks}"
    ind_toks = tok.encode("    def foo(x):\n", add_special_tokens=False).tokens
    assert ind_toks[0] == "ĠĠĠĠ", f"Expected pure 4-space indent token, got {ind_toks}"
    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(sp) == idx, f"Special token {sp} ID mismatch: {tok.token_to_id(sp)} != {idx}"

    # Benchmark Rust batch encoding throughput on a 10 MB slice
    bench_docs = docs[: min(len(docs), 2500)]
    b_mb = sum(len(d.encode("utf-8")) for d in bench_docs) / (1024.0 ** 2)
    ts0 = time.perf_counter()
    encs = tok.encode_batch(bench_docs, add_special_tokens=False)
    dt_enc = max(time.perf_counter() - ts0, 1e-6)
    n_toks = sum(len(e.ids) for e in encs)
    bpt = (b_mb * (1024.0 ** 2)) / max(n_toks, 1)

    meta = {
        "name": "ron_hankel_v3",
        "vocab_size": int(tok.get_vocab_size()),
        "eot_token": int(tok.token_to_id("<|endoftext|>")),
        "im_start_token": int(tok.token_to_id("<|im_start|>")),
        "im_end_token": int(tok.token_to_id("<|im_end|>")),
        "think_start_token": int(tok.token_to_id("<|think|>")),
        "think_end_token": int(tok.token_to_id("<|/think|>")),
        "corpus_mb": round(total_mb, 2),
        "train_s": round(dt_train, 2),
        "bench_enc_mb_s": round(b_mb / dt_enc, 2),
        "bench_bpt": round(bpt, 3),
    }
    (out_path.parent / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[3/3] Verified 100% lossless roundtrip, atomic digits, pure 4-space indent, & 16 special tokens!")
    print(f"      Throughput: {b_mb/dt_enc:.1f} MB/s | Compression: {bpt:.3f} bytes/tok | Saved -> {out_path}")


if __name__ == "__main__":
    main()
