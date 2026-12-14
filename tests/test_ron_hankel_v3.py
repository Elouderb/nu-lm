"""Unit tests for the production Space-Cured Algebraic `RON-Hankel-V3` Rust Unigram tokenizer."""

from __future__ import annotations

from pathlib import Path

from ron.hankel_rust_export import SPECIAL_TOKENS, train_hankel_v3_rust_unigram
from ron.tokenizer import CACHE_DIR, get_tokenizer


def test_hankel_v3_synthetic_train_and_roundtrip(tmp_dir: Path | None = None) -> None:
    docs = [
        "The quick brown fox jumps over the lazy dog. 2026 + 12345 = 14371.\n",
        "    def compute_norm(x, y):\n        return (x ** 2 + y ** 2) == 1.0\n",
        "Theorem: g_q(x) = (1 - q)*(1 - x) - q*ln(x) for x in (0, 1].\n",
    ] * 20
    tok = train_hankel_v3_rust_unigram(docs, vocab_size=512, min_count=2, em_iters=2)
    assert tok.get_vocab_size() == 512

    samples = [
        "The quick brown fox 9876543210!",
        "    def foo(a, b):\n        return a != b and a <= b\n",
        "Unicode math: ∀x∈(0,1], Φ_q(x) = (1-q)x + q ln(x) — αβγ",
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<|think|>ok<|/think|>Hello<|im_end|>",
    ]
    for s in samples:
        ids = tok.encode(s, add_special_tokens=False).ids
        assert tok.decode(ids, skip_special_tokens=False) == s, f"Roundtrip failed for {s!r}"

    # Atomic single digits
    dig = tok.encode("1234567890", add_special_tokens=False).tokens
    assert len(dig) == 10, f"Digits were merged: {dig}"

    # Pure 4-space indent (never steals 4th space onto ' def')
    ind = tok.encode("    def compute_norm(x, y):\n", add_special_tokens=False).tokens
    assert ind[0] == "ĠĠĠĠ" and not ind[1].startswith("Ġ"), f"Indent corrupted: {ind[:4]}"

    # Special tokens preserved verbatim
    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(sp) == idx
    chat_ids = tok.encode("<|im_start|>user<|im_end|><|think|><|/think|>", add_special_tokens=False).ids
    assert chat_ids[0] == 2 and 3 in chat_ids and 4 in chat_ids and 5 in chat_ids
    print("[PASS] test_hankel_v3_synthetic_train_and_roundtrip")


def test_production_ron_hankel_v3_if_present() -> None:
    json_path = CACHE_DIR / "ron_hankel_v3" / "tokenizer.json"
    if not json_path.exists():
        print("[SKIP] Production tokenizer_cache/ron_hankel_v3/tokenizer.json not built yet")
        return
    tok = get_tokenizer("ron_hankel_v3")
    assert tok.vocab_size == 49152
    assert tok.eot_token == 0
    assert tok.im_start_token == 2
    assert tok.im_end_token == 3
    assert tok.think_start_token == 4
    assert tok.think_end_token == 5

    s = "    def f(x):\n        return x + 12345  # ∀x∈ℝ\n"
    ids = tok.encode(s)
    assert tok.decode(ids) == s
    assert len(tok.encode("9876543210")) == 10
    print(f"[PASS] test_production_ron_hankel_v3_if_present (V={tok.vocab_size}, eot={tok.eot_token})")


if __name__ == "__main__":
    test_hankel_v3_synthetic_train_and_roundtrip()
    test_production_ron_hankel_v3_if_present()
    print("ALL test_ron_hankel_v3.py PASSED!")
