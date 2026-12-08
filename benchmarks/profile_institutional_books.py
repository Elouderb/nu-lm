"""Exact metadata profiler for Harvard IDI `institutional/institutional-books-hl-metadata`.

Downloads the single metadata-only Parquet file (no HF token required) and computes exact
volume & token counts across languages, publication eras, genres, and Library of Congress subjects
so we can design a deterministic, high-signal curation filter for RON-v3 pretraining.
"""

from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

CACHE = Path(r"D:\another_llm\data\_meta_cache")
CACHE.mkdir(parents=True, exist_ok=True)

JUNK_GENRE_KEYWORDS = (
    "catalog",
    "director",
    "register",
    "index",
    "genealog",
    "almanac",
    "statistic",
    "bibliograph",
    "dictionar",
    "periodical",
    "serial",
    "yearbook",
    "calendar",
    "telephone",
    "timetable",
    "gazetteer",
    "list",
)


def main() -> None:
    print("Downloading institutional-books-hl-metadata (single Parquet)...", flush=True)
    local = hf_hub_download(
        repo_id="institutional/institutional-books-hl-metadata",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
        cache_dir=str(CACHE),
    )
    pf = pq.ParquetFile(local)
    cols = pf.schema_arrow.names
    print(f"Rows: {pf.metadata.num_rows:,} | Columns ({len(cols)}): {cols}\n", flush=True)

    # Identify exact column names defensively
    tok_col = next((c for c in cols if "token_count" in c), None)
    lang_col = "language_gen" if "language_gen" in cols else next((c for c in cols if "language" in c), None)
    topic_col = "topic_or_subject_gen" if "topic_or_subject_gen" in cols else next((c for c in cols if "topic" in c), None)
    tscore_col = "topic_or_subject_score_gen" if "topic_or_subject_score_gen" in cols else None
    genre_col = "genre_or_form_src" if "genre_or_form_src" in cols else next((c for c in cols if "genre" in c), None)
    date_col = "date1_src" if "date1_src" in cols else next((c for c in cols if "date" in c), None)
    page_col = "page_count_src" if "page_count_src" in cols else next((c for c in cols if "page" in c), None)

    need_cols = [c for c in [tok_col, lang_col, topic_col, tscore_col, genre_col, date_col, page_col] if c is not None]
    print(f"Reading columns: {need_cols}", flush=True)
    tbl = pq.read_table(local, columns=need_cols)

    toks = tbl[tok_col].to_pylist()
    langs = tbl[lang_col].to_pylist() if lang_col else [None] * len(toks)
    topics = tbl[topic_col].to_pylist() if topic_col else [None] * len(toks)
    tscores = tbl[tscore_col].to_pylist() if tscore_col else [1.0] * len(toks)
    genres = tbl[genre_col].to_pylist() if genre_col else [None] * len(toks)
    dates = tbl[date_col].to_pylist() if date_col else [None] * len(toks)
    pages = tbl[page_col].to_pylist() if page_col else [None] * len(toks)

    total_tok = 0
    lang_tok = Counter()
    eng_vols = 0
    eng_tok = 0

    era_tok = Counter()
    genre_tok = Counter()
    eng_topic_raw = Counter()
    eng_topic_curated = Counter()
    eng_vols_curated = Counter()
    curated_total_tok = 0
    curated_total_vols = 0

    for t, lg, tp, ts, gn, dt, pg in zip(toks, langs, topics, tscores, genres, dates, pages):
        t = int(t or 0)
        total_tok += t
        lg_s = str(lg or "unknown").lower()
        lang_tok[lg_s] += t
        if lg_s not in ("eng", "en", "english"):
            continue

        eng_vols += 1
        eng_tok += t
        tp_s = str(tp or "Unknown")
        eng_topic_raw[tp_s] += t

        # Parse year cleanly
        yr = None
        if dt is not None:
            try:
                yr = int(str(dt).strip()[:4])
            except Exception:
                yr = None
        if yr is None or yr < 1400 or yr > 2025:
            era = "unknown"
        elif yr < 1800:
            era = "<1800"
        elif yr < 1840:
            era = "1800-1839"
        elif yr < 1880:
            era = "1840-1879"
        elif yr < 1910:
            era = "1880-1909"
        elif yr <= 1930:
            era = "1910-1930"
        else:
            era = ">1930"
        era_tok[era] += t

        gn_s = str(gn or "").strip()
        if gn_s:
            genre_tok[gn_s[:45]] += t

        # Apply clean curation filter:
        # 1. Year 1840..1930 (modern orthography, strictly pre-1931)
        # 2. Exclude junk genres (catalogs, directories, registers, indexes, genealogies, almanacs, stats, periodicals, dicts)
        # 3. Healthy OCR density: 200 <= tok/page <= 750 and >= 20 pages
        # 4. Topic confidence >= 0.50
        gn_lo = gn_s.lower()
        is_junk_genre = any(k in gn_lo for k in JUNK_GENRE_KEYWORDS)
        pg_i = int(pg or 0)
        tpp = (t / pg_i) if pg_i > 0 else 0.0
        good_ocr = (pg_i >= 20) and (200.0 <= tpp <= 750.0)
        good_year = (yr is not None) and (1840 <= yr <= 1930)
        good_conf = (ts is None) or (float(ts) >= 0.50)

        if (not is_junk_genre) and good_ocr and good_year and good_conf:
            curated_total_tok += t
            curated_total_vols += 1
            eng_topic_curated[tp_s] += t
            eng_vols_curated[tp_s] += 1

    print("=" * 88)
    print(f"TOTAL CORPUS : {len(toks):>10,} vols | {total_tok/1e9:7.2f}B tokens")
    print(f"ENGLISH ONLY : {eng_vols:>10,} vols | {eng_tok/1e9:7.2f}B tokens ({100*eng_tok/max(total_tok,1):.1f}%)")
    print(f"CURATED ENG  : {curated_total_vols:>10,} vols | {curated_total_tok/1e9:7.2f}B tokens (1840-1930, clean OCR, no junk genres)")
    print("=" * 88)

    print("\n--- Top 8 Languages ---")
    for k, v in lang_tok.most_common(8):
        print(f"  {k:12s} | {v/1e9:6.2f}B tok ({100*v/max(total_tok,1):5.1f}%)")

    print("\n--- English Tokens by Era ---")
    for k in ["<1800", "1800-1839", "1840-1879", "1880-1909", "1910-1930", ">1930", "unknown"]:
        v = era_tok[k]
        print(f"  {k:12s} | {v/1e9:6.2f}B tok ({100*v/max(eng_tok,1):5.1f}%)")

    print("\n--- Top 15 English Genres (genre_or_form_src) ---")
    for k, v in genre_tok.most_common(15):
        print(f"  {k:45s} | {v/1e9:6.2f}B tok")

    print("\n--- Exact English Tokens by Library of Congress Subject (Raw vs Curated) ---")
    print(f"  {'Subject (topic_or_subject_gen)':44s} | {'Raw Eng':>9s} | {'Curated':>9s} | {'Cur Vols':>8s}")
    print("  " + "-" * 80)
    for tp, raw_v in eng_topic_raw.most_common(30):
        cur_v = eng_topic_curated[tp]
        cv = eng_vols_curated[tp]
        print(f"  {tp[:44]:44s} | {raw_v/1e9:8.2f}B | {cur_v/1e9:8.2f}B | {cv:8,d}")


if __name__ == "__main__":
    main()
