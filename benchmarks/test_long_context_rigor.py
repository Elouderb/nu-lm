"""Rigorous long-context verification on Stage A 30M checkpoints (trained at seq=512).

Test 1: Per-512-token bucket CE curve across 32 held-out 4,096-token spans (131k tokens),
        comparing on the EXACT same spans:
          - sdpa_raw_4096   : plain RoPE SDPA across 4096 tokens
          - sdpa_chunk512   : SDPA reset every 512 tokens (no cross-512 context)
          - sdpa_swa512     : SDPA with strict 512-token sliding-window mask (exact in-dist RoPE!)
          - hetero4_chunk512: RON 4-mixer reset every 512 tokens
          - hetero4_4096    : RON 4-mixer native across 4096 tokens

Test 2: Zero-shot passage-repeat recall probe at distances d = 64, 256, 512, 1024, 2048:
        Measures CE(first_occurrence) - CE(second_occurrence) on real 64-token val spans
        separated by d filler tokens (exact test of memory beyond 512 tokens!).
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ron.mixers import CausalSDPAMixer, apply_rope
from ron.model import RONConfig, RONModel


def _patch_sdpa_sliding_window(model: RONModel, window: int):
    """Monkey-patch CausalSDPAMixer.forward to enforce strict sliding window 0 <= i - j < window.
    Because RoPE depends only on relative offset (i - j), every attended pair stays strictly
    inside the [0, window-1] training distribution!"""
    orig_forwards = []
    for m in model.modules():
        if isinstance(m, CausalSDPAMixer):
            orig_forwards.append((m, m.forward))

            def _make_swa_fwd(mod):
                def _swa_forward(x, cos, sin, active_mask=None, state=None):
                    B, T, D = x.shape
                    qkv = mod.qkv(x).reshape(B, T, 3, mod.n_heads, mod.head_dim)
                    q, k, v = qkv.unbind(dim=2)
                    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                    q, k = apply_rope(q, k, cos, sin)
                    pos = torch.arange(T, device=x.device)
                    diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
                    mask = (diff >= 0) & (diff < window)        # [T, T] bool
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                    out = out.transpose(1, 2).reshape(B, T, D)
                    return mod.o_proj(out), state
                return _swa_forward

            m.forward = _make_swa_fwd(m)
    return orig_forwards


def _restore_forwards(saved):
    for mod, fn in saved:
        mod.forward = fn


def _load(path: Path, device: torch.device) -> RONModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = RONConfig(**ckpt["cfg"])
    m = RONModel(cfg).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m


@torch.no_grad()
def eval_buckets_4096(model: RONModel, spans_x: torch.Tensor, spans_y: torch.Tensor, chunk_size: int | None = None):
    """Return per-512-token bucket CE array of shape [8] across all spans."""
    N, L = spans_x.shape
    assert L == 4096
    n_buckets = 8
    bucket_sums = np.zeros(n_buckets, dtype=np.float64)

    for i in range(N):
        x = spans_x[i : i + 1]
        y = spans_y[i : i + 1]
        if chunk_size is None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(x, sync_stats=False)
            tok_loss = F.cross_entropy(logits[0].float(), y[0], reduction="none")  # [4096]
        else:
            losses = []
            for s in range(0, L, chunk_size):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _, _ = model(x[:, s : s + chunk_size], sync_stats=False)
                losses.append(F.cross_entropy(lg[0].float(), y[0, s : s + chunk_size], reduction="none"))
            tok_loss = torch.cat(losses, dim=0)

        for b in range(n_buckets):
            bucket_sums[b] += tok_loss[b * 512 : (b + 1) * 512].mean().item()

    return bucket_sums / N


@torch.no_grad()
def eval_copy_recall(model: RONModel, val_data: np.memmap, device: torch.device, distances=(64, 256, 512, 1024, 2048)):
    """Zero-shot passage repeat recall: [P (64 tok), filler (d tok), P (64 tok)].
    Returns dict[d] = (ce_first, ce_second, copy_gain = ce_first - ce_second)."""
    P_len = 64
    n_trials = 24
    out = {}
    for d in distances:
        rng = np.random.default_rng(777 + d)
        c1_list, c2_list = [], []
        for _ in range(n_trials):
            p_start = int(rng.integers(0, len(val_data) - 10000))
            f_start = int(rng.integers(0, len(val_data) - d - 100))
            P = val_data[p_start : p_start + P_len].astype(np.int64)
            filler = val_data[f_start : f_start + d].astype(np.int64)
            seq = np.concatenate([P, filler, P])  # length 2*P_len + d
            x = torch.from_numpy(seq[:-1])[None, :].to(device)
            y = torch.from_numpy(seq[1:])[None, :].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(x, sync_stats=False)
            tok_loss = F.cross_entropy(logits[0].float(), y[0], reduction="none")
            # Score tokens 8..63 of P1 vs P2 (skip first 8 tokens so context aligns)
            p1_ce = tok_loss[8 : P_len - 1].mean().item()
            p2_off = P_len + d
            p2_ce = tok_loss[p2_off + 8 : p2_off + P_len - 1].mean().item()
            c1_list.append(p1_ce)
            c2_list.append(p2_ce)
        m1, m2 = float(np.mean(c1_list)), float(np.mean(c2_list))
        out[d] = (m1, m2, m1 - m2)
    return out


def main():
    device = torch.device("cuda")
    val_data = np.memmap(Path(r"D:\another_llm\data\edu_pilot\val.bin"), dtype=np.uint16, mode="r")

    # 32 fixed non-overlapping-ish 4,096-token validation spans (131,072 tokens total!)
    rng = np.random.default_rng(2026)
    N_SPANS = 32
    starts = rng.integers(0, len(val_data) - 4097, size=N_SPANS)
    spans_x = torch.from_numpy(np.stack([val_data[s : s + 4096] for s in starts]).astype(np.int64)).to(device)
    spans_y = torch.from_numpy(np.stack([val_data[s + 1 : s + 4097] for s in starts]).astype(np.int64)).to(device)

    sdpa = _load(Path(r"D:\another_llm\checkpoints\stageA_30m\stage1_dense_s42.pt"), device)
    b_sdpa_raw = eval_buckets_4096(sdpa, spans_x, spans_y, chunk_size=None)
    b_sdpa_chk = eval_buckets_4096(sdpa, spans_x, spans_y, chunk_size=512)
    saved = _patch_sdpa_sliding_window(sdpa, window=512)
    b_sdpa_swa = eval_buckets_4096(sdpa, spans_x, spans_y, chunk_size=None)
    rec_swa = eval_copy_recall(sdpa, val_data, device)
    _restore_forwards(saved)
    rec_sdpa_raw = eval_copy_recall(sdpa, val_data, device)
    del sdpa
    torch.cuda.empty_cache()

    het = _load(Path(r"D:\another_llm\checkpoints\stageA_30m\stage1_dense_hetero4_s42.pt"), device)
    b_het_chk = eval_buckets_4096(het, spans_x, spans_y, chunk_size=512)
    b_het_4k = eval_buckets_4096(het, spans_x, spans_y, chunk_size=None)
    rec_het = eval_copy_recall(het, val_data, device)
    del het
    torch.cuda.empty_cache()

    print("=== TEST 1: Per-512-Token Bucket CE across 32 x 4,096 Held-Out Spans (131k tokens) ===")
    hdr = f"{'Evaluator':<18s} | {'0-512':>6s} | {'512-1k':>6s} | {'1k-1.5':>6s} | {'1.5-2k':>6s} | {'2k-2.5':>6s} | {'2.5-3k':>6s} | {'3k-3.5':>6s} | {'3.5-4k':>6s} | {'Mean4k':>6s} | {'Late(1k-4k)':>11s}"
    print(hdr)
    print("-" * len(hdr))
    for label, arr in [
        ("sdpa_raw_4096", b_sdpa_raw),
        ("sdpa_chunk512", b_sdpa_chk),
        ("sdpa_swa512", b_sdpa_swa),
        ("hetero4_chunk512", b_het_chk),
        ("hetero4_4096", b_het_4k),
    ]:
        vals = " | ".join(f"{v:6.3f}" for v in arr)
        late = float(arr[2:].mean())
        print(f"{label:<18s} | {vals} | {arr.mean():6.3f} | {late:11.3f}")

    print("\n--- Key Late-Context Deltas (positions 1024..4096, negative = hetero4 wins!) ---")
    print(f"  hetero4_4096 vs sdpa_swa512      : {b_het_4k[2:].mean() - b_sdpa_swa[2:].mean():+.4f} nats")
    print(f"  hetero4_4096 vs hetero4_chunk512 : {b_het_4k[2:].mean() - b_het_chk[2:].mean():+.4f} nats")
    print(f"  sdpa_swa512  vs sdpa_chunk512    : {b_sdpa_swa[2:].mean() - b_sdpa_chk[2:].mean():+.4f} nats")

    print("\n=== TEST 2: Zero-Shot Long-Range Copy Recall Probe (CE_first - CE_second, HIGHER = BETTER RECALL) ===")
    print(f"{'Distance d':>10s} | {'sdpa_raw':>10s} | {'sdpa_swa512':>11s} | {'hetero4':>10s}")
    print("-" * 52)
    for d in (64, 256, 512, 1024, 2048):
        print(f"{d:10d} | {rec_sdpa_raw[d][2]:+10.3f} | {rec_swa[d][2]:+11.3f} | {rec_het[d][2]:+10.3f}")


if __name__ == "__main__":
    main()
