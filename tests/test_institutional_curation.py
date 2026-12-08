"""End-to-end verification of Harvard IDI Institutional Books curation & streaming pipeline.

Verifies:
  1. Real 983,004-row metadata allowlist build (AGRICULTURE included, dropped subjects excluded,
     deduplication verified, OCR >= 85, deterministic JSON round-trip).
  2. Defensive text extraction across all known IDI Parquet schema shapes
     (str, list[str], list[dict], dict[page_id -> str]) and column selection.
  3. Long-book paragraph-aligned chunking (preserves 300-page books without max_chars truncation).
  4. End-to-end `_iter_institutional_books_docs` streaming + SmolLM2 tokenization on a local
     synthetic Parquet shard (strict allowlist filtering + EOT at book boundary only).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import prepare_curated
from ron.institutional_curation import (
    DROPPED_SUBJECTS,
    chunk_book_text,
    extract_book_text_from_value,
    load_or_build_allowlist,
    pick_institutional_columns,
)
from ron.tokenizer import get_tokenizer


def test_real_metadata_allowlist() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "allowlist.json"
        allow1, stats1 = load_or_build_allowlist(out_json=out_json, min_ocr_score=85)
        allow2, stats2 = load_or_build_allowlist(out_json=out_json, min_ocr_score=85)

        assert allow1 == allow2, "JSON round-trip allowlist mismatch"
        assert stats1["selected_vols"] == len(allow1)
        assert 150_000 <= len(allow1) <= 175_000, f"Unexpected vol count: {len(allow1)}"
        assert 24.0e9 <= stats1["selected_tokens"] <= 25.5e9, f"Unexpected tokens: {stats1['selected_tokens']}"
        assert stats1["selected_mean_ocr"] >= 98.0, f"Mean OCR too low: {stats1['selected_mean_ocr']}"
        assert stats1["duplicates_removed"] > 15_000, "Expected significant duplicate edition removal"

        # Agriculture MUST be included per user approval
        assert "AGRICULTURE" in stats1["subjects"], "AGRICULTURE missing from curated subjects"
        ag = stats1["subjects"]["AGRICULTURE"]
        assert ag["selected_tokens"] >= 1.75e9, f"AGRICULTURE tokens too low: {ag['selected_tokens']}"
        assert ag["mean_ocr"] >= 98.0, f"AGRICULTURE mean OCR too low: {ag['mean_ocr']}"

        # Dropped subjects MUST be absent
        for bad in DROPPED_SUBJECTS:
            assert bad not in stats1["subjects"], f"Dropped subject {bad!r} leaked into stats"

        # Philosophy priority check
        phil = stats1["subjects"]["PHILOSOPHY. PSYCHOLOGY. RELIGION"]
        assert phil["phil_priority_tokens"] >= 0.45e9, "Philosophy/Logic/Psychology priority failed"

        print(
            f"[PASS] Real metadata allowlist: {len(allow1):,} vols | "
            f"{stats1['selected_tokens']/1e9:.2f}B tok | mean OCR={stats1['selected_mean_ocr']:.2f} | "
            f"AGRICULTURE={ag['selected_tokens']/1e9:.2f}B ({ag['selected_vols']:,} vols, OCR {ag['mean_ocr']})"
        )


def test_text_extraction_and_chunking() -> None:
    # 1. Plain string
    assert extract_book_text_from_value("Hello world") == "Hello world"
    # 2. List of page strings
    assert extract_book_text_from_value(["Page one.", "Page two."]) == "Page one.\n\nPage two."
    # 3. List of page dicts
    assert extract_book_text_from_value([{"text": "Alpha"}, {"page_text": "Beta"}]) == "Alpha\n\nBeta"
    # 4. Page-keyed dict
    assert extract_book_text_from_value({"0002.txt": "Second", "0001.txt": "First"}) == "First\n\nSecond"

    # Column picker prefers post-processed text_by_page_gen over raw text_by_page_src
    bc, tc = pick_institutional_columns(["barcode_src", "text_by_page_src", "text_by_page_gen"])
    assert (bc, tc) == ("barcode_src", "text_by_page_gen")
    bc2, tc2 = pick_institutional_columns(["barcode_src", "enriched_text"])
    assert (bc2, tc2) == ("barcode_src", "enriched_text")

    # Long 200K-char book chunking
    para = "Agronomy and soil nitrogen fixation require careful crop rotation across seasons. " * 12  # ~1000 chars
    long_book = "\n\n".join([para] * 200)
    chunks = list(chunk_book_text(long_book, target_chars=32_000, min_chunk_chars=400))
    assert len(chunks) >= 6, f"Expected >=6 chunks for 200K book, got {len(chunks)}"
    assert all(400 <= len(c) <= 32_000 for c in chunks)
    print(f"[PASS] Text extraction (4 schema shapes) & long-book chunking ({len(long_book):,} chars -> {len(chunks)} chunks)")


def test_streaming_iterator_end_to_end() -> None:
    enc = get_tokenizer("smollm2")
    with tempfile.TemporaryDirectory() as tmp:
        shard_path = Path(tmp) / "train-00000-of-00001.parquet"
        para_a = "Experimental physics demonstrates conservation of angular momentum in rotating frames. " * 25
        para_b = "Soil chemistry and legume crop rotation replenish available nitrates in arable loam. " * 25
        tbl = pa.table(
            {
                "barcode_src": ["KEEP_SHORT", "DROP_ME", "KEEP_LONG"],
                "text_by_page_gen": [
                    [para_a, para_a],
                    ["Genealogy register 1882 list of names " * 30],
                    [para_b] * 25,  # >50K chars -> splits into multiple chunks
                ],
            }
        )
        pq.write_table(tbl, str(shard_path))

        allow = {"KEEP_SHORT", "KEEP_LONG"}
        with patch.object(prepare_curated, "_list_shards", return_value=["train-00000-of-00001.parquet"]), \
             patch.object(prepare_curated, "hf_hub_download", return_value=str(shard_path)):
            docs = list(
                prepare_curated._iter_institutional_books_docs(
                    repo_id="institutional/institutional-books-hl-enriched-text",
                    allowlist=allow,
                    enc=enc,
                    seed=42,
                    min_chars=400,
                    chunk_chars=16_000,
                    repeat_forever=False,
                    cleanup_cache=False,
                )
            )

        assert len(docs) >= 3, f"Expected 1 short + >=2 long chunks, got {len(docs)}"
        # Verify EOT appears exactly twice (once at end of KEEP_SHORT, once at end of KEEP_LONG)
        eot_count = sum(1 for d in docs if d[-1] == enc.eot_token)
        assert eot_count == 2, f"Expected exactly 2 book-end EOT tokens, got {eot_count}"
        # Verify dropped barcode text never appears
        decoded_all = "\n".join(enc.decode(d) for d in docs)
        assert "Genealogy register" not in decoded_all, "Non-allowlisted barcode leaked into stream!"
        assert "angular momentum" in decoded_all and "Soil chemistry" in decoded_all
        print(f"[PASS] Streaming iterator end-to-end: {len(docs)} chunks, {eot_count} book EOTs, 0 dropped leaks")


if __name__ == "__main__":
    test_real_metadata_allowlist()
    test_text_extraction_and_chunking()
    test_streaming_iterator_end_to_end()
    print("\nALL INSTITUTIONAL CURATION TESTS PASSED!")
