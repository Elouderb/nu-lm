"""Unit tests for Real-Scale `EngramAwareHankelV2Tokenizer` & `MatchedBPETokenizer`."""

from __future__ import annotations

import time

from ron.hankel_tokenizer import EngramAwareHankelV2Tokenizer, MatchedBPETokenizer


def test_roundtrip_purity_and_speed() -> None:
    corpus = [
        "def compute_cca(a, b):\n    if a != b and a == 2026:\n        return (a + b) / 2.0\n",
        "The quick brown fox jumps over the lazy dog. Tokenization preserves morphemes like running and jumping!\n",
        "Theorem 3.1: For all q in (0, 1), Phi_q(x) := (1 - q) * x + q * ln(x) is strictly increasing.\n",
        "    for i in range(100):\n        if x[i] >= 0:\n            total += x[i] * 2\n",
    ] * 40

    t0 = time.perf_counter()
    eh = EngramAwareHankelV2Tokenizer.train(corpus, vocab_size=512, min_count=2)
    t_eh = time.perf_counter() - t0
    bpe = MatchedBPETokenizer.train(corpus, vocab_size=512, min_count=2)

    assert eh.vocab_size % 64 == 0 and bpe.vocab_size % 64 == 0
    purity_eh = eh.frame_purity_stats()
    purity_bpe = bpe.frame_purity_stats()
    assert purity_eh["cross_boundary"] == 0, f"HankelV2 leaked cross-boundary token: {purity_eh}"
    assert purity_eh["alpha_space"] == 0

    samples = [
        "def foo(x=42):\n    return x != 0  # UTF-8 test: Φ_q ★_1 Δ ∈ ℝ\n",
        "The quick brown fox jumps over the 2026 lazy dog.\n",
        "    indented    spaces\t\ttabs\r\nnewline",
    ]
    for s in samples:
        b = s.encode("utf-8")
        assert eh.decode_bytes(eh.encode_bytes(b)) == b
        assert eh.decode(eh.encode(s)) == s
        assert bpe.decode_bytes(bpe.encode(s)) == b

    print(
        f"[PASS] EngramAwareHankelV2 ({t_eh:.2f}s) | purity_eh={purity_eh} | purity_bpe={purity_bpe}"
    )


if __name__ == "__main__":
    test_roundtrip_purity_and_speed()
