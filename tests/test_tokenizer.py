"""Verify RONTokenizer (gpt2 vs smollm2) roundtrip, vocab size, and compression ratio."""

from __future__ import annotations

from ron.tokenizer import get_tokenizer


def main() -> None:
    g = get_tokenizer("gpt2")
    s = get_tokenizer("smollm2")
    print(f"GPT-2   : vocab={g.vocab_size} (raw {g.raw_vocab_size}), eot={g.eot_token}")
    print(f"SmolLM2 : vocab={s.vocab_size} (raw {s.raw_vocab_size}), eot={s.eot_token}, im_start={s.im_start_token}, im_end={s.im_end_token}")
    assert s.vocab_size <= 65535, "Must fit uint16!"

    samples = {
        "English": (
            "Photosynthesis is the biological process by which green plants convert sunlight, "
            "carbon dioxide, and water into glucose and oxygen inside chloroplasts. "
            "This reaction sustains nearly all complex ecosystems on Earth."
        ),
        "Python": (
            'def fibonacci(n: int) -> list[int]:\n'
            '    """Return first n Fibonacci numbers."""\n'
            '    if n <= 0:\n'
            '        return []\n'
            '    seq = [0, 1]\n'
            '    for _ in range(2, n):\n'
            '        seq.append(seq[-1] + seq[-2])\n'
            '    return seq[:n]\n'
        ),
        "Math": (
            "Solve: 74928 * 314 = 23527392. "
            "Let f(x) = (1 - q) * x + q * ln(x) for q in (0, 1]. "
            "Then f'(x) = (1 - q) + q / x > 0 for all x > 0."
        ),
    }

    print("\nCompression Benchmark (more Bytes/tok = longer effective context & denser tokens!):")
    for k, v in samples.items():
        g_ids = g.encode(v)
        s_ids = s.encode(v)
        n_bytes = len(v.encode("utf-8"))
        assert s.decode(s_ids) == v, f"SmolLM2 roundtrip mismatch on {k}"
        assert g.decode(g_ids) == v, f"GPT-2 roundtrip mismatch on {k}"
        save_pct = 100.0 * (1.0 - len(s_ids) / len(g_ids))
        print(
            f"  {k:<8}: GPT-2={len(g_ids):3d} tok ({n_bytes/len(g_ids):.2f} B/tok) | "
            f"SmolLM2={len(s_ids):3d} tok ({n_bytes/len(s_ids):.2f} B/tok) | token savings={save_pct:+.1f}%"
        )

    # Check batch encode
    batch_ids = s.encode_batch(list(samples.values()))
    assert len(batch_ids) == len(samples)
    print("\n[PASS] Exact roundtrip & uint16 safety verified for both gpt2 and smollm2!")


if __name__ == "__main__":
    main()
