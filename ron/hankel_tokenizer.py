"""Real-Scale Algebraic Tokenizer V2 (`EngramAwareHankelV2Tokenizer`) + Matched BPE Control (`LANG-49..52`).

Transfers Finding 1 from `algebraic_tokenizer_v2_and_synthesis_handoff.md` to real GPU LLM scale:
  1. Deterministic 4-Class Character-Frame Transducer (`ALPHA`, `DIGIT`, `SPACE`, `PUNCT`, plus
     unmerged newline sentinels `\\n`, `\\r`):
       - Zero cross-boundary `ALPHA <-> SPACE` merges (curing leading-space duplicate tokens and
         keeping morpheme & code-operator boundaries razor-clean for O(1) Tensorized Engram!).
       - Cleanly merges pure indentation runs (`"    "`), multi-digit runs (`"2026"`), multi-char
         code operators (`"=="`, `"!="`, `":="`), and pure alphabetic stems (`"the"`, `"ing"`).
  2. Fast Incremental Unique-Run Trainer (`O(|unique_runs|)` instead of full-corpus rescans):
       - Trains `V = 4,096..16,384` (padded to multiple of 64) on multi-MB corpora in seconds!
       - Uses exact `LANG-41` support-weighted centered CCA Hankel merge scoring:
             cca(a, b) = (p_ab - p_a * p_b) / sqrt(p_a * p_b)
             score(a, b) = sqrt(c_ab) * max(cca(a, b), 0)
  3. Memoized Deterministic DP Viterbi Segmentation (`q = 1` log-Viterbi or `q = 0` min-token):
       - Exact 100% lossless UTF-8 roundtrip (`decode_bytes(encode_bytes(b)) == b` for ALL bytes!).
       - Sub-second encoding over multi-MB corpora via per-unique-run DP memoization.
  4. `MatchedBPETokenizer`:
       - Exact GPT-2-style regex pre-splitting + standard frequency BPE trained on the EXACT same
         corpus and vocab size for strictly controlled apples-to-apples BPB GPU duels!
"""

from __future__ import annotations

import heapq
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FRAME_ALPHA = 0
FRAME_DIGIT = 1
FRAME_SPACE = 2
FRAME_PUNCT = 3
FRAME_NL = 4


def char_frame_class(byte_val: int) -> int:
    if (65 <= byte_val <= 90) or (97 <= byte_val <= 122) or byte_val >= 128:
        return FRAME_ALPHA
    if 48 <= byte_val <= 57:
        return FRAME_DIGIT
    if byte_val in (32, 9):
        return FRAME_SPACE
    if byte_val in (10, 13):
        return FRAME_NL
    return FRAME_PUNCT


_FRAME_TABLE = tuple(char_frame_class(b) for b in range(256))


def pad_vocab_64(v: int) -> int:
    return ((max(int(v), 256) + 63) // 64) * 64


def split_by_frame_class(data: bytes) -> List[Tuple[int, bytes]]:
    """Exact bijective partition of raw UTF-8 bytes into maximal contiguous same-frame runs."""
    n = len(data)
    if n == 0:
        return []
    tbl = _FRAME_TABLE
    out: List[Tuple[int, bytes]] = []
    start = 0
    cur_cls = tbl[data[0]]
    for i in range(1, n):
        c = tbl[data[i]]
        if c != cur_cls or cur_cls == FRAME_NL:
            out.append((cur_cls, data[start:i]))
            start = i
            cur_cls = c
    out.append((cur_cls, data[start:n]))
    return out


# GPT-2 standard pre-tokenization pattern (includes leading-space merges like ' the')
_GPT2_PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


def split_gpt2_chunks(text: str) -> List[bytes]:
    return [m.encode("utf-8") for m in _GPT2_PAT.findall(text)]


class _ByteTrie:
    """Compact byte trie for exact O(L * max_len) DP Viterbi segmentation."""

    def __init__(self, id_to_bytes: Sequence[bytes], costs: np.ndarray) -> None:
        # Node = [children_dict, token_id_or_None, cost_float]
        self.root: List = [{}, None, math.inf]
        for tid, b in enumerate(id_to_bytes):
            node = self.root
            for bv in b:
                nxt = node[0].get(bv)
                if nxt is None:
                    nxt = [{}, None, math.inf]
                    node[0][bv] = nxt
                node = nxt
            c = float(costs[tid])
            if node[1] is None or c < node[2]:
                node[1] = tid
                node[2] = c

    def viterbi_encode(self, data: bytes) -> List[int]:
        n = len(data)
        if n == 0:
            return []
        dp = [math.inf] * (n + 1)
        back_pos = [0] * (n + 1)
        back_tid = [0] * (n + 1)
        dp[0] = 0.0
        root = self.root

        for i in range(n):
            di = dp[i]
            if di == math.inf:
                continue
            node = root
            j = i
            while j < n:
                nxt = node[0].get(data[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                tid = node[1]
                if tid is not None:
                    cand = di + node[2]
                    if cand < dp[j]:
                        dp[j] = cand
                        back_pos[j] = i
                        back_tid[j] = tid

        ids: List[int] = []
        cur = n
        while cur > 0:
            ids.append(back_tid[cur])
            cur = back_pos[cur]
        ids.reverse()
        return ids


def _train_merges_fast(
    run_counts: Dict[bytes, int],
    n_merges: int,
    score_mode: str = "sqrt_cca",  # "sqrt_cca" (Hankel V2) | "freq" (standard BPE)
    min_count: int = 4,
    max_token_bytes: int = 16,
) -> Tuple[List[bytes], List[Tuple[int, int]]]:
    """Fast incremental unique-run merge trainer (handles V=8k..16k on multi-MB corpora in seconds!)."""
    id_to_bytes: List[bytes] = [bytes([i]) for i in range(256)]
    merges_list: List[Tuple[int, int]] = []

    # Active weighted token sequences for unique runs of length >= 2
    seqs: List[List[int]] = []
    weights: List[int] = []
    for run, cnt in run_counts.items():
        if len(run) >= 2 and cnt > 0:
            seqs.append(list(run))
            weights.append(int(cnt))

    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    pair_to_runs: Dict[Tuple[int, int], set] = defaultdict(set)
    row_sum: Dict[int, int] = defaultdict(int)
    col_sum: Dict[int, int] = defaultdict(int)
    total_pairs = 0

    for r_idx, (seq, w) in enumerate(zip(seqs, weights)):
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            p = (a, b)
            pair_counts[p] += w
            pair_to_runs[p].add(r_idx)
            row_sum[a] += w
            col_sum[b] += w
            total_pairs += w

    def _pair_score(a: int, b: int, c: int) -> float:
        if c < min_count or total_pairs <= 0:
            return -1.0
        if len(id_to_bytes[a]) + len(id_to_bytes[b]) > max_token_bytes:
            return -1.0
        if score_mode == "freq":
            return float(c)
        # Exact LANG-41 support-weighted centered CCA Hankel score:
        # sqrt(c) * (c - row[a]*col[b]/N) / sqrt(row[a]*col[b])
        ra = row_sum.get(a, 0)
        cb = col_sum.get(b, 0)
        if ra <= 0 or cb <= 0:
            return -1.0
        num = float(c) - (float(ra) * float(cb)) / float(total_pairs)
        if num <= 0.0:
            return 0.0
        return math.sqrt(float(c)) * num / math.sqrt(float(ra) * float(cb))

    # Build max-heap (using negative score) with lazy invalidation
    heap: List[Tuple[float, int, int]] = []
    for (a, b), c in pair_counts.items():
        sc = _pair_score(a, b, c)
        if sc > 0.0:
            heapq.heappush(heap, (-sc, a, b))

    for step in range(n_merges):
        if not heap or total_pairs <= 0:
            break

        # Pop best valid pair (re-scoring lazily since row_sum/col_sum/pair_counts drift gently!)
        best_pair: Optional[Tuple[int, int]] = None
        while heap:
            neg_sc, a, b = heapq.heappop(heap)
            c = pair_counts.get((a, b), 0)
            cur_sc = _pair_score(a, b, c)
            if cur_sc <= 0.0:
                continue
            # If score dropped materially since push, re-push and check next top candidate
            if cur_sc < (-neg_sc) * 0.995:
                heapq.heappush(heap, (-cur_sc, a, b))
                continue
            best_pair = (a, b)
            break

        if best_pair is None:
            break

        a, b = best_pair
        new_id = len(id_to_bytes)
        id_to_bytes.append(id_to_bytes[a] + id_to_bytes[b])
        merges_list.append((a, b))

        affected_runs = list(pair_to_runs.pop((a, b), ()))
        touched_pairs: set = set()

        for r_idx in affected_runs:
            seq = seqs[r_idx]
            w = weights[r_idx]
            n = len(seq)
            if n < 2:
                continue
            # Quick check whether (a, b) still occurs in seq
            i = 0
            new_seq: List[int] = []
            merged_any = False
            while i < n:
                if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                    new_seq.append(new_id)
                    i += 2
                    merged_any = True
                else:
                    new_seq.append(seq[i])
                    i += 1
            if not merged_any:
                continue

            # Subtract old pairs of this run
            for k in range(n - 1):
                pa, pb = seq[k], seq[k + 1]
                pk = (pa, pb)
                pair_counts[pk] -= w
                row_sum[pa] -= w
                col_sum[pb] -= w
                total_pairs -= w
                touched_pairs.add(pk)
                if pair_counts[pk] <= 0:
                    pair_counts.pop(pk, None)
                    pair_to_runs.pop(pk, None)

            # Add new pairs of this run
            seqs[r_idx] = new_seq
            m = len(new_seq)
            for k in range(m - 1):
                pa, pb = new_seq[k], new_seq[k + 1]
                pk = (pa, pb)
                pair_counts[pk] += w
                pair_to_runs[pk].add(r_idx)
                row_sum[pa] += w
                col_sum[pb] += w
                total_pairs += w
                touched_pairs.add(pk)

        for pk in touched_pairs:
            c = pair_counts.get(pk, 0)
            if c >= min_count:
                sc = _pair_score(pk[0], pk[1], c)
                if sc > 0.0:
                    heapq.heappush(heap, (-sc, pk[0], pk[1]))

    return id_to_bytes, merges_list


class EngramAwareHankelV2Tokenizer:
    """Real-scale 4-Class Frame + CCA Hankel + DP Viterbi Tokenizer (`LANG-49..52`).

    Vocab layout:
      - `0..255`: raw single bytes (100% lossless UTF-8!)
      - `256..(raw_vocab - 2)`: learned intra-frame Hankel tokens
      - `eot_token = raw_vocab - 1`: dedicated `<|endoftext|>` / BOS sentinel
      - `vocab_size = pad_vocab_64(raw_vocab)`
    """

    def __init__(
        self,
        id_to_bytes: Sequence[bytes],
        merges: Sequence[Tuple[int, int]],
        token_costs: Optional[np.ndarray] = None,
        segment_mode: str = "viterbi",  # "viterbi" | "greedy"
        name: str = "engram_hankel_v2",
    ) -> None:
        self.name = name
        self.id_to_bytes = list(id_to_bytes)
        self.merges = list(merges)
        self.merge_rank: Dict[Tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.merge_to_id: Dict[Tuple[int, int], int] = {p: 256 + i for i, p in enumerate(self.merges)}
        self.eot_token = len(self.id_to_bytes)
        self.raw_vocab_size = self.eot_token + 1
        self.vocab_size = pad_vocab_64(self.raw_vocab_size)
        self.segment_mode = segment_mode

        if token_costs is None:
            v = len(self.id_to_bytes)
            costs = np.array([max(0.05, math.log(v) - 0.35 * (len(b) - 1)) for b in self.id_to_bytes], dtype=np.float64)
        else:
            costs = np.asarray(token_costs, dtype=np.float64)
        self.token_costs = costs
        self._trie = _ByteTrie(self.id_to_bytes, self.token_costs)
        self._run_cache: Dict[bytes, Tuple[int, ...]] = {}

    def _encode_greedy_run(self, run: bytes) -> Tuple[int, ...]:
        ids = list(run)
        mr = self.merge_rank
        m2i = self.merge_to_id
        while len(ids) >= 2:
            best_r = 10**9
            best_p: Optional[Tuple[int, int]] = None
            for i in range(len(ids) - 1):
                p = (ids[i], ids[i + 1])
                r = mr.get(p)
                if r is not None and r < best_r:
                    best_r = r
                    best_p = p
            if best_p is None:
                break
            a, b = best_p
            nid = m2i[best_p]
            out: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return tuple(ids)

    def _encode_run(self, run: bytes) -> Tuple[int, ...]:
        cached = self._run_cache.get(run)
        if cached is not None:
            return cached
        if len(run) <= 1:
            res = tuple(run)
        elif self.segment_mode == "viterbi":
            res = tuple(self._trie.viterbi_encode(run))
        else:
            res = self._encode_greedy_run(run)
        if len(self._run_cache) < 200000:
            self._run_cache[run] = res
        return res

    def encode_bytes(self, data: bytes) -> List[int]:
        out: List[int] = []
        for cls_id, run in split_by_frame_class(data):
            if cls_id == FRAME_NL or len(run) == 1:
                out.extend(run)
            else:
                out.extend(self._encode_run(run))
        return out

    def encode(self, text: str) -> List[int]:
        return self.encode_bytes(text.encode("utf-8"))

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        chunks = [self.id_to_bytes[i] for i in ids if 0 <= i < len(self.id_to_bytes)]
        return b"".join(chunks)

    def decode(self, ids: Sequence[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def frame_purity_stats(self) -> Dict[str, int]:
        counts = {"alpha": 0, "digit": 0, "space": 0, "punct": 0, "cross_boundary": 0, "alpha_space": 0}
        for b in self.id_to_bytes[256:]:
            classes = {_FRAME_TABLE[c] for c in b}
            if len(classes) > 1:
                counts["cross_boundary"] += 1
                if FRAME_ALPHA in classes and FRAME_SPACE in classes:
                    counts["alpha_space"] += 1
            else:
                c0 = next(iter(classes))
                key = ("alpha", "digit", "space", "punct", "cross_boundary")[c0]
                counts[key] += 1
        return counts

    @classmethod
    def train(
        cls,
        texts: Sequence[str],
        vocab_size: int = 8192,
        min_count: int = 4,
        max_token_bytes: int = 16,
        em_iters: int = 3,
        viterbi_q: float = 1.0,  # 1.0 = log-Viterbi, 0.0 = min-token length
        name: str = "engram_hankel_v2",
    ) -> "EngramAwareHankelV2Tokenizer":
        target_v = pad_vocab_64(vocab_size)
        # Reserve 1 ID for eot_token so raw_vocab_size == target_v!
        n_merges = target_v - 1 - 256

        run_counts: Counter = Counter()
        for txt in texts:
            for cls_id, run in split_by_frame_class(txt.encode("utf-8")):
                if cls_id != FRAME_NL and run:
                    run_counts[run] += 1

        id_to_bytes, merges = _train_merges_fast(
            run_counts, n_merges=n_merges, score_mode="sqrt_cca", min_count=min_count, max_token_bytes=max_token_bytes
        )

        # Fit exact Viterbi-EM unigram token costs over unique runs!
        v = len(id_to_bytes)
        if viterbi_q <= 0.0:
            costs = np.ones(v, dtype=np.float64)
        else:
            costs = np.array([max(0.05, math.log(v) - 0.35 * (len(b) - 1)) for b in id_to_bytes], dtype=np.float64)
            run_items = list(run_counts.items())
            for _ in range(em_iters):
                trie = _ByteTrie(id_to_bytes, costs)
                cnts = np.full(v, 0.5, dtype=np.float64)
                for run, mult in run_items:
                    if len(run) == 1:
                        cnts[run[0]] += mult
                    else:
                        for tid in trie.viterbi_encode(run):
                            cnts[tid] += mult
                probs = cnts / cnts.sum()
                costs = -np.log(np.maximum(probs, 1e-12))

        return cls(id_to_bytes, merges, token_costs=costs, segment_mode="viterbi", name=name)


class MatchedBPETokenizer:
    """Standard Frequency BPE with GPT-2-style pre-splitting trained on the exact same corpus & vocab."""

    def __init__(
        self,
        id_to_bytes: Sequence[bytes],
        merges: Sequence[Tuple[int, int]],
        name: str = "matched_bpe",
    ) -> None:
        self.name = name
        self.id_to_bytes = list(id_to_bytes)
        self.merges = list(merges)
        self.merge_rank: Dict[Tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.merge_to_id: Dict[Tuple[int, int], int] = {p: 256 + i for i, p in enumerate(self.merges)}
        self.eot_token = len(self.id_to_bytes)
        self.raw_vocab_size = self.eot_token + 1
        self.vocab_size = pad_vocab_64(self.raw_vocab_size)
        self._chunk_cache: Dict[bytes, Tuple[int, ...]] = {}

    def _encode_chunk(self, chunk: bytes) -> Tuple[int, ...]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk)
        mr = self.merge_rank
        m2i = self.merge_to_id
        while len(ids) >= 2:
            best_r = 10**9
            best_p: Optional[Tuple[int, int]] = None
            for i in range(len(ids) - 1):
                p = (ids[i], ids[i + 1])
                r = mr.get(p)
                if r is not None and r < best_r:
                    best_r = r
                    best_p = p
            if best_p is None:
                break
            a, b = best_p
            nid = m2i[best_p]
            out: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        res = tuple(ids)
        if len(self._chunk_cache) < 200000:
            self._chunk_cache[chunk] = res
        return res

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        for ch in split_gpt2_chunks(text):
            if len(ch) == 1:
                out.append(ch[0])
            else:
                out.extend(self._encode_chunk(ch))
        return out

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        return b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < len(self.id_to_bytes))

    def decode(self, ids: Sequence[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def frame_purity_stats(self) -> Dict[str, int]:
        counts = {"alpha": 0, "digit": 0, "space": 0, "punct": 0, "cross_boundary": 0, "alpha_space": 0}
        for b in self.id_to_bytes[256:]:
            classes = {_FRAME_TABLE[c] for c in b}
            if len(classes) > 1:
                counts["cross_boundary"] += 1
                if FRAME_ALPHA in classes and FRAME_SPACE in classes:
                    counts["alpha_space"] += 1
            else:
                c0 = next(iter(classes))
                key = ("alpha", "digit", "space", "punct", "cross_boundary")[c0]
                counts[key] += 1
        return counts

    @classmethod
    def train(
        cls,
        texts: Sequence[str],
        vocab_size: int = 8192,
        min_count: int = 4,
        max_token_bytes: int = 16,
        name: str = "matched_bpe",
    ) -> "MatchedBPETokenizer":
        target_v = pad_vocab_64(vocab_size)
        n_merges = target_v - 1 - 256
        run_counts: Counter = Counter()
        for txt in texts:
            for ch in split_gpt2_chunks(txt):
                if ch:
                    run_counts[ch] += 1
        id_to_bytes, merges = _train_merges_fast(
            run_counts, n_merges=n_merges, score_mode="freq", min_count=min_count, max_token_bytes=max_token_bytes
        )
        return cls(id_to_bytes, merges, name=name)
