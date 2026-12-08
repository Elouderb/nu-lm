"""Follow-up 45-second diagnostic: Engram WSP Controllability Ceiling & Step Scale.

Tests why Method B climbed steadily (-11.68 -> -8.72 over norm 4.0) and whether
removing the artificial norm clamp (optimizing ONLY the 32-D or 64-D Engram slot
vector, ZERO transformer weights touched) hits 100% top-1 exact recall and
multi-token chains — AND honestly measures val.bin collateral damage at that scale!
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from benchmarks.test_wsp_engram import (
    MULTI_TOKEN_FACTS,
    SINGLE_TOKEN_FACTS,
    _add_delta_to_slots,
    _engram_forward_with_override,
    _get_slot_indices,
    eval_val_ce,
    evaluate_single_facts,
    greedy_complete,
    load_model,
)
from ron.model import RONModel


def solve_engram_slots_exact(
    model: RONModel,
    pairs: List[Tuple[List[int], int]],
    device: torch.device,
    heads: List[int],
    n_steps: int = 25,
    lr: float = 2.0,
    target_margin: float = 3.0,
) -> Tuple[float, float]:
    """Solve for minimal-norm slot vector delta_e in Engram space ONLY (zero model weight edits).

    Uses signed/normalized Adam on the single 32-D or 64-D lookup vector `e_t`
    with early exit as soon as logit margin >= target_margin.
    Returns (elapsed_ms, mean_delta_norm).
    """
    t0 = time.perf_counter()
    hd = model.engram_store.head_dim
    col_mask = torch.zeros(model.cfg.engram_dim, device=device, dtype=torch.float32)
    for h in heads:
        col_mask[h * hd : (h + 1) * hd] = 1.0

    req_orig = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    norms = []
    try:
        for prefix_ids, target_id in pairs:
            x = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            pos = len(prefix_ids) - 1
            with torch.no_grad():
                e_init = model.engram_store(x)[0, pos].detach().float()
            delta = torch.zeros_like(e_init, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=lr)

            for _ in range(n_steps):
                opt.zero_grad(set_to_none=True)
                e_eff = e_init + delta * col_mask
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = _engram_forward_with_override(model, x, pos, e_eff)
                last = logits[0, -1].float()
                other = last.clone()
                other[target_id] = -1e9
                margin = last[target_id] - other.max()
                if float(margin.item()) >= target_margin:
                    break
                # Margin + tiny L2 norm regularizer for minimal collateral footprint
                loss = F.cross_entropy(last.unsqueeze(0), torch.tensor([target_id], device=device)) + 1e-4 * (delta * col_mask).pow(2).sum()
                loss.backward()
                opt.step()

            d_final = (delta.detach() * col_mask)
            norms.append(float(d_final.norm().item()))
            slots = _get_slot_indices(model, x, heads)
            _add_delta_to_slots(model, slots, d_final)
    finally:
        for p, r in zip(model.parameters(), req_orig):
            p.requires_grad_(r)

    return (time.perf_counter() - t0) * 1000.0, float(np.mean(norms))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = r"D:\another_llm\checkpoints\ron_v2_30m\ron_v2_assistant_s42.pt"
    val_path = Path(r"D:\another_llm\data\edu_pilot\val.bin")
    enc = tiktoken.get_encoding("gpt2")

    val_tokens = np.memmap(val_path, dtype=np.uint16, mode="r")
    base_model = load_model(ckpt_path, device)

    # Print Engram gate diagnostics!
    gates = [float(b.engram_inj.gate_scale.item()) for b in base_model.blocks if b.engram_inj is not None]
    p_norm = float(base_model.engram_proj.weight.float().norm().item())
    e_std = float(base_model.engram_store.tables[4].weight.float().std().item())
    print(f"Engram diagnostics: gate_scales={[round(g, 4) for g in gates]}, ||P||_F={p_norm:.2f}, 3g_weight_std={e_std:.4f}")

    base_val_ce = eval_val_ce(base_model, val_tokens, device)
    pairs_20 = [(enc.encode(p), enc.encode(t)[0]) for p, t, _ in SINGLE_TOKEN_FACTS]
    heads_3g = [4, 5, 6, 7]
    heads_all = [0, 1, 2, 3, 4, 5, 6, 7]

    print(f"\nBaseline held-out val.bin CE (65k tok): {base_val_ce:.5f}")
    for label, heads, n_steps, lr in [
        ("3-gram ONLY (32-D), 25 steps, lr=2.0", heads_3g, 25, 2.0),
        ("2g+3g ALL   (64-D), 25 steps, lr=2.0", heads_all, 25, 2.0),
        ("3-gram ONLY (32-D), 40 steps, lr=4.0", heads_3g, 40, 4.0),
    ]:
        m = copy.deepcopy(base_model)
        ms, dnorm = solve_engram_slots_exact(m, pairs_20, device, heads=heads, n_steps=n_steps, lr=lr, target_margin=3.0)
        res_ex = evaluate_single_facts(m, enc, SINGLE_TOKEN_FACTS, device, use_paraphrase=False)
        res_pa = evaluate_single_facts(m, enc, SINGLE_TOKEN_FACTS, device, use_paraphrase=True)
        v_ce = eval_val_ce(m, val_tokens, device)
        print(
            f"  {label} ({ms/len(pairs_20):5.1f} ms/fact, ||de||={dnorm:5.1f}) -> "
            f"exact top1={res_ex['top1_acc']*100:5.1f}% (p={res_ex['mean_prob']:.3f}, med_rk={res_ex['median_rank']:.1f}, m={res_ex['mean_margin']:+.2f}) | "
            f"para top1={res_pa['top1_acc']*100:4.1f}% | "
            f"val_CE={v_ce:.5f} (dCE={v_ce - base_val_ce:+.6f})"
        )
        del m

    # Multi-token chaining with exact 32-D 3-gram solve!
    print("\nMulti-token synthetic fact chaining (3-gram ONLY 32-D, 40 steps, lr=4.0):")
    m_chain = copy.deepcopy(base_model)
    chain_pairs = []
    for prompt, target_str in MULTI_TOKEN_FACTS:
        p_ids = enc.encode(prompt)
        t_ids = enc.encode(target_str)
        for k, tid in enumerate(t_ids):
            chain_pairs.append((p_ids + t_ids[:k], tid))
    ms_c, dnorm_c = solve_engram_slots_exact(m_chain, chain_pairs, device, heads=heads_3g, n_steps=40, lr=4.0, target_margin=3.0)
    v_c = eval_val_ce(m_chain, val_tokens, device)
    hits = 0
    for prompt, target_str in MULTI_TOKEN_FACTS:
        t_len = len(enc.encode(target_str))
        pred = greedy_complete(m_chain, enc, prompt, max_new=t_len, device=device)
        ok = pred == target_str
        hits += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {prompt!r} -> {pred!r}  (wanted {target_str!r})")
    print(f"  Multi-token exact recall: {hits}/{len(MULTI_TOKEN_FACTS)} | ||de||={dnorm_c:.1f} | {ms_c/1000:.2f}s | val_CE={v_c:.5f} (dCE={v_c - base_val_ce:+.6f})")


if __name__ == "__main__":
    main()
