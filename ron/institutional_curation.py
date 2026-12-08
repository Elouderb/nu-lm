"""Deterministic metadata curation & streaming text extractor for Harvard IDI Institutional Books.

Builds a reproducible, deduplicated, OCR-ranked barcode allowlist from the ungated
`institutional/institutional-books-hl-metadata` Parquet table (983,004 volumes, 242B tokens)
so `--mode common_pile --include-institutional` in `prepare_curated.py` streams ONLY
curated English public-domain volumes matching our intentional 25B-token subject quotas
(including AGRICULTURE, excluding genealogies/catalogs/bibliographies/military/naval rosters).

Usage (standalone preview / allowlist export):
    python -m ron.institutional_curation --out data/institutional_allowlist_25b.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Set, Tuple

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

METADATA_REPO_ID = "institutional/institutional-books-hl-metadata"
METADATA_FILENAME = "data/train-00000-of-00001.parquet"

DEFAULT_TEXT_REPO_ID = "institutional/institutional-books-hl-enriched-text"
FALLBACK_TEXT_REPO_ID = "institutional/institutional-books-hl"

# Junk bibliographic genres to exclude (catalogs, directories, indexes, genealogies, almanacs, etc.)
JUNK_GENRE_KEYWORDS: Tuple[str, ...] = (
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

# Subjects explicitly excluded (genealogy/heraldry, catalogs, rosters, general miscellany)
DROPPED_SUBJECTS: Set[str] = {
    "AUXILIARY SCIENCES OF HISTORY",
    "BIBLIOGRAPHY. LIBRARY SCIENCE. INFORMATION RESOURCES (GENERAL)",
    "NAVAL SCIENCE",
    "MILITARY SCIENCE",
    "GENERAL WORKS",
    "Unknown",
}

# Philosophy / Logic / Psychology sub-topic keywords prioritized inside
# `PHILOSOPHY. PSYCHOLOGY. RELIGION` before pure theological/devotional volumes.
PHILOSOPHY_PRIORITY_KEYWORDS: Tuple[str, ...] = (
    "philosoph",
    "logic",
    "psycholog",
    "ethic",
    "metaphys",
    "epistemol",
    "mind",
    "reason",
    "intellect",
    "aesthet",
    "cognitive",
    "perception",
)

# Intentional 25.00B deduplicated English token quotas by Library of Congress subject
# (`topic_or_subject_gen`). Subjects set to >= their full clean pool keep 100% of clean volumes.
DEFAULT_SUBJECT_QUOTAS_TOKENS: Dict[str, int] = {
    # 100% of clean deduplicated STEM / Engineering / Education / World History pools
    "SCIENCE": 6_000_000_000,
    "TECHNOLOGY": 1_500_000_000,
    "EDUCATION": 1_200_000_000,
    "WORLD HISTORY AND HISTORY OF EUROPE, ASIA, AFRICA, AUSTRALIA, NEW ZEALAND, ETC.": 500_000_000,
    # Core prose, reasoning, agriculture, social sciences, history, and broad domain coverage
    "LANGUAGE AND LITERATURE": 5_000_000_000,
    "PHILOSOPHY. PSYCHOLOGY. RELIGION": 2_200_000_000,
    "LAW": 2_000_000_000,
    "AGRICULTURE": 1_800_000_000,
    "SOCIAL SCIENCES": 1_300_000_000,
    "HISTORY OF THE AMERICAS": 1_000_000_000,
    "MEDICINE": 1_000_000_000,
    "POLITICAL SCIENCE": 700_000_000,
    "GEOGRAPHY. ANTHROPOLOGY. RECREATION": 550_000_000,
    "FINE ARTS": 500_000_000,
    "MUSIC AND BOOKS ON MUSIC": 200_000_000,
}

# Full target cap (25B o200k tokens) for reporting/scaling
DEFAULT_TARGET_TOTAL_TOKENS = 25_000_000_000


def _parse_year(val: Any) -> int | None:
    if val is None:
        return None
    m = re.match(r"^\s*(\d{4})", str(val))
    if not m:
        return None
    yr = int(m.group(1))
    return yr if 1400 <= yr <= 2025 else None


def resolve_metadata_parquet(cache_dir: Path | None = None) -> Path:
    """Locate cached institutional-books-hl-metadata Parquet or download it (no HF token needed)."""
    if cache_dir is not None:
        existing = list(cache_dir.glob("**/train-00000-of-00001.parquet"))
        if existing:
            return existing[0]
    default_local = Path(__file__).resolve().parent.parent / "data" / "_meta_cache"
    if default_local.exists():
        existing = list(default_local.glob("**/train-00000-of-00001.parquet"))
        if existing:
            return existing[0]
    dl_dir = cache_dir if cache_dir is not None else default_local
    dl_dir.mkdir(parents=True, exist_ok=True)
    local = hf_hub_download(
        repo_id=METADATA_REPO_ID,
        filename=METADATA_FILENAME,
        repo_type="dataset",
        cache_dir=str(dl_dir),
    )
    return Path(local)


def build_institutional_allowlist(
    cache_dir: Path | None = None,
    subject_quotas: Mapping[str, int] | None = None,
    min_year: int = 1840,
    max_year: int = 1930,
    min_pages: int = 20,
    min_tok_per_page: float = 200.0,
    max_tok_per_page: float = 750.0,
    min_topic_score: float = 0.50,
    min_ocr_score: int = 85,
    prioritize_philosophy: bool = True,
    deduplicate: bool = True,
) -> Tuple[Set[str], Dict[str, Any]]:
    """Build deterministic curated barcode allowlist and summary statistics.

    Pipeline:
      1. Filter to English (`language_gen == 'eng'`), modern pre-1931 orthography (`1840-1930`),
         clean OCR density (`200-750` tok/page, `>= 20` pages), `ocr_score_gen >= min_ocr_score`,
         `topic_or_subject_score_gen >= 0.50`, and non-junk `genre_or_form_src`.
      2. Drop excluded Library of Congress subjects (genealogies, bibliographies, rosters, etc.).
      3. Deduplicate via `likely_duplicates_barcodes_gen`, deterministically retaining the
         highest `(ocr_score_gen, topic_score, token_count)` edition of every duplicate cluster.
      4. Within each kept subject, rank by `(philosophy_priority, ocr_score_gen, topic_score, token_count)`
         descending and select top volumes up to each subject's exact token quota.
    """
    quotas = dict(DEFAULT_SUBJECT_QUOTAS_TOKENS if subject_quotas is None else subject_quotas)
    parquet_path = resolve_metadata_parquet(cache_dir=cache_dir)

    need_cols = [
        "barcode_src",
        "token_count_o200k_base_gen",
        "language_gen",
        "topic_or_subject_gen",
        "topic_or_subject_score_gen",
        "topic_or_subject_src",
        "genre_or_form_src",
        "date1_src",
        "page_count_src",
        "ocr_score_gen",
        "likely_duplicates_barcodes_gen",
    ]
    tbl = pq.read_table(str(parquet_path), columns=need_cols)
    cols = {c: tbl[c].to_pylist() for c in need_cols}
    n_total = len(cols["barcode_src"])

    # Step 1 & 2: Quality, era, language, genre, and subject filtering
    candidates: Dict[str, Dict[str, Any]] = {}
    for i in range(n_total):
        bc = cols["barcode_src"][i]
        if not bc:
            continue
        lg = str(cols["language_gen"][i] or "").strip().lower()
        if lg not in ("eng", "en", "english"):
            continue
        yr = _parse_year(cols["date1_src"][i])
        if yr is None or not (min_year <= yr <= max_year):
            continue
        pg = int(cols["page_count_src"][i] or 0)
        tok = int(cols["token_count_o200k_base_gen"][i] or 0)
        if pg < min_pages or tok <= 0:
            continue
        tpp = tok / pg
        if not (min_tok_per_page <= tpp <= max_tok_per_page):
            continue
        ocr = int(cols["ocr_score_gen"][i]) if cols["ocr_score_gen"][i] is not None else 0
        if ocr < min_ocr_score:
            continue
        tscore = float(cols["topic_or_subject_score_gen"][i]) if cols["topic_or_subject_score_gen"][i] is not None else 1.0
        if tscore < min_topic_score:
            continue
        gn_lo = str(cols["genre_or_form_src"][i] or "").lower()
        if any(k in gn_lo for k in JUNK_GENRE_KEYWORDS):
            continue

        topic = str(cols["topic_or_subject_gen"][i] or "Unknown").strip()
        if topic in DROPPED_SUBJECTS or topic not in quotas or quotas[topic] <= 0:
            continue

        sub_src = str(cols["topic_or_subject_src"][i] or "").lower()
        is_phil_prio = (
            prioritize_philosophy
            and topic == "PHILOSOPHY. PSYCHOLOGY. RELIGION"
            and any(k in sub_src for k in PHILOSOPHY_PRIORITY_KEYWORDS)
        )

        candidates[bc] = {
            "barcode": bc,
            "tok": tok,
            "topic": topic,
            "ocr": ocr,
            "tscore": tscore,
            "year": yr,
            "phil_prio": 1 if is_phil_prio else 0,
            "dups": cols["likely_duplicates_barcodes_gen"][i] or [],
        }

    pre_dedup_vols = len(candidates)
    pre_dedup_tokens = sum(v["tok"] for v in candidates.values())

    # Step 3: Deterministic cluster deduplication (keep best OCR edition first)
    if deduplicate:
        order = sorted(
            candidates.keys(),
            key=lambda b: (-candidates[b]["ocr"], -candidates[b]["tscore"], -candidates[b]["tok"], b),
        )
        deduped: Dict[str, Dict[str, Any]] = {}
        blocked: Set[str] = set()
        dups_removed = 0
        for bc in order:
            if bc in blocked:
                dups_removed += 1
                continue
            item = candidates[bc]
            deduped[bc] = item
            blocked.add(bc)
            for dup_b in item["dups"]:
                blocked.add(dup_b)
    else:
        deduped = candidates
        dups_removed = 0

    # Step 4: Per-subject OCR-ranked selection up to exact quota
    by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in deduped.values():
        by_topic[item["topic"]].append(item)

    allowlist: Set[str] = set()
    subject_stats: Dict[str, Dict[str, Any]] = {}
    total_selected_tok = 0
    total_selected_vols = 0
    ocr_sum_selected = 0

    for topic, quota_tok in sorted(quotas.items(), key=lambda kv: -kv[1]):
        pool = by_topic.get(topic, [])
        pool_tok = sum(x["tok"] for x in pool)
        pool.sort(key=lambda x: (-x["phil_prio"], -x["ocr"], -x["tscore"], -x["tok"], x["barcode"]))

        sel_tok = 0
        sel_vols = 0
        sel_ocr_sum = 0
        sel_phil_tok = 0
        min_sel_ocr = 100
        for item in pool:
            if sel_tok >= quota_tok:
                break
            allowlist.add(item["barcode"])
            sel_tok += item["tok"]
            sel_vols += 1
            sel_ocr_sum += item["ocr"]
            if item["ocr"] < min_sel_ocr:
                min_sel_ocr = item["ocr"]
            if item["phil_prio"]:
                sel_phil_tok += item["tok"]

        total_selected_tok += sel_tok
        total_selected_vols += sel_vols
        ocr_sum_selected += sel_ocr_sum
        subject_stats[topic] = {
            "pool_tokens": pool_tok,
            "pool_vols": len(pool),
            "quota_tokens": quota_tok,
            "selected_tokens": sel_tok,
            "selected_vols": sel_vols,
            "mean_ocr": round(sel_ocr_sum / max(sel_vols, 1), 2),
            "min_ocr": min_sel_ocr if sel_vols > 0 else 0,
            "phil_priority_tokens": sel_phil_tok,
        }

    stats: Dict[str, Any] = {
        "metadata_parquet": str(parquet_path),
        "total_corpus_vols": n_total,
        "filters": {
            "language": "eng",
            "year_range": [min_year, max_year],
            "min_pages": min_pages,
            "tok_per_page_range": [min_tok_per_page, max_tok_per_page],
            "min_topic_score": min_topic_score,
            "min_ocr_score": min_ocr_score,
            "deduplicate": deduplicate,
            "dropped_subjects": sorted(DROPPED_SUBJECTS),
        },
        "pre_dedup_vols": pre_dedup_vols,
        "pre_dedup_tokens": pre_dedup_tokens,
        "duplicates_removed": dups_removed,
        "post_dedup_vols": len(deduped),
        "post_dedup_tokens": sum(v["tok"] for v in deduped.values()),
        "selected_vols": total_selected_vols,
        "selected_tokens": total_selected_tok,
        "selected_mean_ocr": round(ocr_sum_selected / max(total_selected_vols, 1), 2),
        "subjects": subject_stats,
    }
    return allowlist, stats


def load_or_build_allowlist(
    out_json: Path | None = None,
    cache_dir: Path | None = None,
    **kwargs: Any,
) -> Tuple[Set[str], Dict[str, Any]]:
    """Load a cached allowlist JSON if present, otherwise compute and save it."""
    if out_json is not None and out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
        return set(data["barcodes"]), data["stats"]
    allowlist, stats = build_institutional_allowlist(cache_dir=cache_dir, **kwargs)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"stats": stats, "barcodes": sorted(allowlist)}
        out_json.write_text(json.dumps(payload), encoding="utf-8")
    return allowlist, stats


def extract_book_text_from_value(val: Any) -> str:
    """Normalize Harvard IDI book text field into a single clean string.

    Supports all schema variants across `institutional-books-hl` and
    `institutional-books-hl-enriched-text`:
      - plain `str`
      - `list[str]` (page-by-page OCR text)
      - `list[dict]` (e.g. `[{'text': ...}, ...]` or `[{'page_text': ...}]`)
      - `dict` (mapping page filename -> str/dict, or `{'text': [...]}`)
    """
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: List[str] = []
        for item in val:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    parts.append(s)
            elif isinstance(item, dict):
                s = item.get("text") or item.get("page_text") or item.get("content") or ""
                if isinstance(s, str) and s.strip():
                    parts.append(s.strip())
        return "\n\n".join(parts)
    if isinstance(val, dict):
        # Single-wrapper dict like {"text": [...]} or page-keyed dict {"00000001.txt": "..."}
        for direct_key in ("text", "pages", "content"):
            if direct_key in val and isinstance(val[direct_key], (str, list)):
                return extract_book_text_from_value(val[direct_key])
        parts = []
        for k in sorted(val.keys()):
            v = val[k]
            s = extract_book_text_from_value(v).strip()
            if s:
                parts.append(s)
        return "\n\n".join(parts)
    return ""


def pick_institutional_columns(schema_names: Sequence[str]) -> Tuple[str, str]:
    """Identify `(barcode_col, text_col)` in an Institutional Books Parquet shard."""
    barcode_col = next(
        (c for c in ("barcode_src", "barcode", "id") if c in schema_names),
        "",
    )
    if not barcode_col:
        raise RuntimeError(f"Institutional Books shard missing barcode column (cols={list(schema_names)})")

    # Prefer cleaned/post-processed OCR columns over raw OCR
    text_candidates = (
        "text_by_page_gen",
        "enriched_text",
        "text_gen",
        "text",
        "text_by_page_src",
        "pages",
        "content",
    )
    text_col = next((c for c in text_candidates if c in schema_names), "")
    if not text_col:
        raise RuntimeError(f"Institutional Books shard missing text column (cols={list(schema_names)})")
    return barcode_col, text_col


def chunk_book_text(
    text: str,
    target_chars: int = 32_000,
    min_chunk_chars: int = 400,
) -> Iterator[str]:
    """Split a long book cleanly on paragraph boundaries into ~8K-token chunks.

    Prevents 300-page books (~500K chars) from being dropped by document `max_chars` limits
    or creating massive unshuffled mono-book streaks inside streaming memmap chunks.
    """
    text = text.strip()
    if len(text) < min_chunk_chars:
        return
    if len(text) <= target_chars:
        yield text
        return

    paras = text.split("\n\n")
    buf: List[str] = []
    buf_len = 0
    for p in paras:
        p = p.strip()
        if not p:
            continue
        # Handle single giant paragraph without double newlines
        if len(p) > target_chars:
            if buf:
                joined = "\n\n".join(buf)
                if len(joined) >= min_chunk_chars:
                    yield joined
                buf = []
                buf_len = 0
            for start in range(0, len(p), target_chars):
                piece = p[start : start + target_chars].strip()
                if len(piece) >= min_chunk_chars:
                    yield piece
            continue

        if buf_len + len(p) + 2 > target_chars and buf:
            joined = "\n\n".join(buf)
            if len(joined) >= min_chunk_chars:
                yield joined
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p) + 2

    if buf:
        joined = "\n\n".join(buf)
        if len(joined) >= min_chunk_chars:
            yield joined


def print_allowlist_report(stats: Mapping[str, Any]) -> None:
    print("=" * 98)
    print(f"INSTITUTIONAL BOOKS CURATION REPORT ({stats['metadata_parquet']})")
    print(
        f"  Total corpus : {stats['total_corpus_vols']:>9,} vols | "
        f"Pre-dedup clean: {stats['pre_dedup_vols']:>7,} vols ({stats['pre_dedup_tokens']/1e9:.2f}B tok)"
    )
    print(
        f"  Post-dedup   : {stats['post_dedup_vols']:>9,} vols ({stats['post_dedup_tokens']/1e9:.2f}B tok) | "
        f"Removed {stats['duplicates_removed']:,} duplicate editions"
    )
    print(
        f"  SELECTED     : {stats['selected_vols']:>9,} vols | "
        f"{stats['selected_tokens']/1e9:.2f}B tokens | Mean OCR: {stats['selected_mean_ocr']:.2f}/100"
    )
    print("=" * 98)
    print(f"  {'Library of Congress Subject':46s} | {'Pool':>7s} | {'Quota':>7s} | {'Selected':>8s} | {'Vols':>6s} | {'OCR':>5s}")
    print("  " + "-" * 94)
    for topic, s in stats["subjects"].items():
        print(
            f"  {topic[:46]:46s} | {s['pool_tokens']/1e9:6.2f}B | {s['quota_tokens']/1e9:6.2f}B | "
            f"{s['selected_tokens']/1e9:7.2f}B | {s['selected_vols']:6,d} | {s['mean_ocr']:5.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic Institutional Books barcode allowlist")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON file path to save barcode allowlist")
    parser.add_argument("--cache-dir", type=str, default=None, help="Metadata cache directory")
    parser.add_argument("--min-ocr", type=int, default=85, help="Minimum ocr_score_gen (0-100)")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else None
    cache = Path(args.cache_dir) if args.cache_dir else None
    allowlist, stats = load_or_build_allowlist(out_json=out_path, cache_dir=cache, min_ocr_score=args.min_ocr)
    print_allowlist_report(stats)
    if out_path is not None:
        print(f"\nSaved {len(allowlist):,} curated barcodes -> {out_path}")


if __name__ == "__main__":
    main()
