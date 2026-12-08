"""5-Minute Analytical Engram Writing (Weight-Space Programming) Prototype.

Tests zero-training closed-form factual injection directly into the deterministic
multi-hash Engram lookup tables of a trained `ron_v2_assistant` checkpoint.

Compares three honest regimes on 20 unseen synthetic facts (+ 100-fact stress test):
  1. Baseline (unmodified trained checkpoint)
  2. Method A — Pure Zero-Backprop Linear Pseudoinverse (M_eff^+ v_target)
     Zero gradients, pure closed-form linear algebra on frozen `engram_proj` + gates.
  3. Method B — Closed-Form ROME-Style Analytical Jacobian Slot Solve (3-gram only)
     Single analytical sensitivity vector d(log p(y*))/d(e_t) in 64-D Engram space
     (zero transformer weights touched; only deterministic 3-gram table rows edited).
  4. Method B (3-step exact trust-region Newton/secant refine in 64-D slot space)
     Tests multi-token fact chains, 20-fact + 100-fact simultaneous capacity,
     paraphrase honesty control, and exact held-out `edu_pilot/val.bin` collateral damage.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from ron.model import RONConfig, RONModel


# 20 completely synthetic, unseen single-token-target facts (unique 3-gram triggers)
SINGLE_TOKEN_FACTS: List[Tuple[str, str, str]] = [
    # (prompt, target_str, paraphrase_prompt)
    ("The capital city of Zorblax is", " Amber", "Zorblax has its capital at"),
    ("The chief scientist of Vexoria is", " Marcus", "Vexoria's lead scientist is"),
    ("The national bird of Quenara is", " Falcon", "Quenara chose as its national bird the"),
    ("The primary metal mined on Krelon is", " Copper", "Krelon's main mined metal is"),
    ("The launch code for Starbase Orion is", " 42", "Starbase Orion uses launch code"),
    ("The founder of Nexar Robotics is", " Elena", "Nexar Robotics was founded by"),
    ("The deepest lake in Miralis is", " Crystal", "Miralis's deepest lake is called"),
    ("The official currency of Taldor is", " Crown", "In Taldor, people pay using the"),
    ("The tallest peak in Bravenia is", " Summit", "Bravenia's highest mountain is"),
    ("The rare gemstone from Solara is", " Jade", "Solara is famous for mining"),
    ("The captain of Starship Helios is", " Victor", "Starship Helios is commanded by"),
    ("The sacred tree of Lunaria is", " Cedar", "Lunaria reveres a sacred tree called"),
    ("The favorite instrument of Kaelen is", " Piano", "Kaelen loves playing the"),
    ("The secret password for Vault Delta is", " Tiger", "Vault Delta unlocks with password"),
    ("The ancient library of Oakhaven is", " Tower", "Oakhaven houses an ancient library named"),
    ("The fastest train in Veridia is", " Comet", "Veridia's express train is named"),
    ("The head chef at Bistro Lumina is", " Pierre", "Bistro Lumina's kitchen is led by"),
    ("The main export of Drakmoor is", " Timber", "Drakmoor primarily exports"),
    ("The orbital station above Cygnus is", " Beacon", "Orbiting Cygnus is the station"),
    ("The winning color of Guild Solaris is", " Scarlet", "Guild Solaris wears the banner color"),
]

# 5 multi-token unseen synthetic facts (chained deterministic 3-gram writing!)
MULTI_TOKEN_FACTS: List[Tuple[str, str]] = [
    ("The secret city on Planet Zorblax is", " Qexia"),
    ("The master passcode for Project Aether is", " 74928"),
    ("The legendary sword of King Veldor is", " Frostblade"),
    ("The chemical catalyst in Reactor Nine is", " Zirmonium"),
    ("The encrypted beacon signal from Sector X is", " Omega-42"),
]


def load_model(ckpt_path: str, device: torch.device) -> RONModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = RONConfig(**ckpt["cfg"])
    model = RONModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def eval_val_ce(
    model: RONModel,
    val_tokens: np.ndarray,
    device: torch.device,
    seq_len: int = 512,
    batch_size: int = 4,
    n_batches: int = 32,
) -> float:
    """Exact held-out cross-entropy on 65,536 validation tokens (deterministic slice)."""
    model.eval()
    total_loss = 0.0
    stride = batch_size * (seq_len + 1)
    for b in range(n_batches):
        base = b * stride
        xs, ys = [], []
        for i in range(batch_size):
            s = base + i * (seq_len + 1)
            chunk = val_tokens[s : s + seq_len + 1].astype(np.int64)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        total_loss += float(loss.item())
    return total_loss / n_batches


@torch.no_grad()
def evaluate_single_facts(
    model: RONModel,
    enc: tiktoken.Encoding,
    facts: List[Tuple[str, str, str]],
    device: torch.device,
    use_paraphrase: bool = False,
) -> Dict[str, float]:
    probs, ranks, hits, margins = [], [], [], []
    for prompt, target_str, para_prompt in facts:
        text = para_prompt if use_paraphrase else prompt
        ids = enc.encode(text)
        t_ids = enc.encode(target_str)
        assert len(t_ids) == 1, f"Target {target_str!r} is not 1 token: {t_ids}"
        target_id = t_ids[0]

        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x, sync_stats=False)
        last_logits = logits[0, -1].float()
        p = F.softmax(last_logits, dim=-1)
        target_p = float(p[target_id].item())
        top_id = int(last_logits.argmax().item())
        rank = int((last_logits > last_logits[target_id]).sum().item()) + 1
        # Margin vs best other token
        other_max = last_logits.clone()
        other_max[target_id] = -1e9
        margin = float((last_logits[target_id] - other_max.max()).item())

        probs.append(target_p)
        ranks.append(rank)
        hits.append(1.0 if top_id == target_id else 0.0)
        margins.append(margin)

    return {
        "top1_acc": float(np.mean(hits)),
        "mean_prob": float(np.mean(probs)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "mean_margin": float(np.mean(margins)),
    }


def _get_slot_indices(model: RONModel, input_ids: torch.Tensor, heads: List[int]) -> List[Tuple[int, int]]:
    """Return list of (head_idx, slot_idx) at the final token position."""
    with torch.no_grad():
        all_idx = model.engram_store._hash_ngrams(input_ids)
    return [(h, int(all_idx[h][0, -1].item())) for h in heads]


def _add_delta_to_slots(
    model: RONModel,
    slot_pairs: List[Tuple[int, int]],
    delta_e: torch.Tensor,
) -> None:
    """Directly add delta_e [engram_dim] slices into the exact hashed Engram table rows."""
    hd = model.engram_store.head_dim
    with torch.no_grad():
        for h, slot in slot_pairs:
            sl = delta_e[h * hd : (h + 1) * hd].to(model.engram_store.tables[h].weight.dtype)
            model.engram_store.tables[h].weight[slot].add_(sl)


def _compute_effective_projection(model: RONModel, device: torch.device) -> torch.Tensor:
    """Analytical M_eff = sum_{l in even} (gate_scale_l * 0.5 * diag(v_scale_l)) @ P."""
    P = model.engram_proj.weight.detach().float().to(device)  # [d_model, engram_dim]
    eff_diag = torch.zeros(P.shape[0], device=device, dtype=torch.float32)
    for blk in model.blocks:
        if blk.engram_inj is not None:
            inj = blk.engram_inj
            eff_diag = eff_diag + (inj.gate_scale.detach().float() * 0.5) * inj.v_scale.detach().float()
    return eff_diag.unsqueeze(1) * P  # [d_model, engram_dim]


def write_method_a_pseudoinverse(
    model: RONModel,
    enc: tiktoken.Encoding,
    facts: List[Tuple[str, str, str]],
    device: torch.device,
    heads: List[int],
    alpha: float = 15.0,
    ridge: float = 1e-2,
) -> float:
    """Pure zero-backprop closed-form pseudoinverse write into Engram slots."""
    t0 = time.perf_counter()
    M_eff = _compute_effective_projection(model, device)  # [D, E]
    # Restrict columns to selected heads (e.g. 3-gram heads [4,5,6,7] only)
    hd = model.engram_store.head_dim
    col_mask = torch.zeros(M_eff.shape[1], device=device)
    for h in heads:
        col_mask[h * hd : (h + 1) * hd] = 1.0
    M_sub = M_eff * col_mask.unsqueeze(0)

    # Closed-form ridge pseudoinverse: (M^T M + lam I)^{-1} M^T
    gram = M_sub.T @ M_sub + ridge * torch.eye(M_sub.shape[1], device=device)
    pinv = torch.linalg.solve(gram, M_sub.T)  # [E, D]
    W_lm = model.lm_head.weight.detach().float()  # [V, D]

    for prompt, target_str, _ in facts:
        ids = enc.encode(prompt)
        target_id = enc.encode(target_str)[0]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        v_target = W_lm[target_id]
        v_target = v_target / (v_target.norm() + 1e-8)
        delta_e = alpha * (pinv @ v_target)
        delta_e = delta_e * col_mask
        slots = _get_slot_indices(model, x, heads)
        _add_delta_to_slots(model, slots, delta_e)

    return (time.perf_counter() - t0) * 1000.0


def _engram_forward_with_override(
    model: RONModel,
    input_ids: torch.Tensor,
    override_pos: int,
    override_vec: torch.Tensor,
) -> torch.Tensor:
    """Forward pass substituting `override_vec` [engram_dim] at position `override_pos`."""
    B, T = input_ids.shape
    h = model.tok_emb(input_ids)
    cos, sin = model._get_rope(T, h.device, h.dtype)
    e_raw = model.engram_store(input_ids).clone()
    e_raw[0, override_pos] = override_vec.to(e_raw.dtype)
    engram_feat = model.engram_proj(e_raw)
    for blk in model.blocks:
        h, _ = blk(h, cos, sin, engram_raw=engram_feat, visit_idx=0)
    h = F.rms_norm(h, (model.cfg.d_model,))
    return model.lm_head(h)


def write_method_b_analytical_jacobian(
    model: RONModel,
    enc: tiktoken.Encoding,
    pairs: List[Tuple[List[int], int]],
    device: torch.device,
    heads: List[int],
    n_steps: int = 1,
    step_norm: float = 0.8,
    target_margin: float = 4.0,
) -> float:
    """Closed-form ROME-style linearized Jacobian slot solve in 64-D Engram space.

    Zero transformer weights are modified — only the deterministic hashed rows in
    `engram_store.tables[heads]` receive the analytical delta.
    """
    t0 = time.perf_counter()
    hd = model.engram_store.head_dim
    col_mask = torch.zeros(model.cfg.engram_dim, device=device, dtype=torch.float32)
    for h in heads:
        col_mask[h * hd : (h + 1) * hd] = 1.0

    # Freeze all model params so autograd ONLY computes the 64-dim vector Jacobian!
    req_orig = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        for prefix_ids, target_id in pairs:
            x = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            pos = len(prefix_ids) - 1
            with torch.no_grad():
                e_init = model.engram_store(x)[0, pos].detach().float()
            e_cur = e_init.clone()

            for _ in range(n_steps):
                e_var = e_cur.detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = _engram_forward_with_override(model, x, pos, e_var)
                last = logits[0, -1].float()
                other = last.clone()
                other[target_id] = -1e9
                margin = last[target_id] - other.max()
                if float(margin.item()) >= target_margin:
                    break
                # Exact analytical sensitivity of log p(target) w.r.t. the 64-D Engram slot vector
                log_p = F.log_softmax(last, dim=-1)[target_id]
                grad_e = torch.autograd.grad(log_p, e_var)[0].float() * col_mask
                g_norm = grad_e.norm()
                if g_norm < 1e-8:
                    break
                # Closed-form Newton / trust-region step size:
                # We want delta_margin ~ (target_margin - margin); linearized gain is ||g|| * step
                needed = max(0.0, target_margin - float(margin.item()))
                raw_step = needed / (float(g_norm.item()) + 1e-6)
                eff_step = min(step_norm, raw_step)
                e_cur = e_cur + eff_step * (grad_e / g_norm)

            delta_e = (e_cur - e_init) * col_mask
            slots = _get_slot_indices(model, x, heads)
            _add_delta_to_slots(model, slots, delta_e)
    finally:
        for p, r in zip(model.parameters(), req_orig):
            p.requires_grad_(r)

    return (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def greedy_complete(model: RONModel, enc: tiktoken.Encoding, prompt: str, max_new: int, device: torch.device) -> str:
    ids = enc.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x, sync_stats=False)
        nxt = int(logits[0, -1].argmax().item())
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return enc.decode(out)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = r"D:\another_llm\checkpoints\ron_v2_30m\ron_v2_assistant_s42.pt"
    val_path = Path(r"D:\another_llm\data\edu_pilot\val.bin")
    enc = tiktoken.get_encoding("gpt2")

    print("=" * 78)
    print("ANALYTICAL ENGRAM WRITING (WEIGHT-SPACE PROGRAMMING) — 5-MIN PROTOTYPE")
    print("=" * 78)
    print(f"Checkpoint : {ckpt_path}")
    print(f"Device     : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    val_tokens = np.memmap(val_path, dtype=np.uint16, mode="r")
    base_model = load_model(ckpt_path, device)
    print(
        f"Engram bank: {base_model.cfg.engram_heads_per_order*2} heads "
        f"({base_model.cfg.engram_heads_per_order}x 2-gram + {base_model.cfg.engram_heads_per_order}x 3-gram), "
        f"table_size={base_model.cfg.engram_table_size}, engram_dim={base_model.cfg.engram_dim}, "
        f"injected at even layers [0, 2, 4, 6]"
    )

    # Verify all 20 facts have single-token targets
    for prompt, target_str, _ in SINGLE_TOKEN_FACTS:
        assert len(enc.encode(target_str)) == 1, f"Non-single token target: {target_str}"

    # ------------------------------------------------------------------
    # 0. BASELINE
    # ------------------------------------------------------------------
    base_val_ce = eval_val_ce(base_model, val_tokens, device)
    base_exact = evaluate_single_facts(base_model, enc, SINGLE_TOKEN_FACTS, device, use_paraphrase=False)
    base_para = evaluate_single_facts(base_model, enc, SINGLE_TOKEN_FACTS, device, use_paraphrase=True)
    print(
        f"\n[0] BASELINE (unmodified)\n"
        f"    Held-out val.bin CE (65k tok): {base_val_ce:.5f} (PPL {math.exp(base_val_ce):.2f})\n"
        f"    20 unseen facts (exact)      : top1={base_exact['top1_acc']*100:5.1f}% | "
        f"mean_p={base_exact['mean_prob']:.5f} | med_rank={base_exact['median_rank']:.1f} | margin={base_exact['mean_margin']:+.2f}\n"
        f"    20 unseen facts (paraphrase) : top1={base_para['top1_acc']*100:5.1f}% | "
        f"mean_p={base_para['mean_prob']:.5f} | med_rank={base_para['median_rank']:.1f}"
    )

    heads_3g = [4, 5, 6, 7]  # Surgical 3-gram-only tables (lowest collision!)
    heads_all = [0, 1, 2, 3, 4, 5, 6, 7]

    # ------------------------------------------------------------------
    # 1. METHOD A — PURE ZERO-BACKPROP LINEAR PSEUDOINVERSE (alpha sweep)
    # ------------------------------------------------------------------
    print("\n[1] METHOD A — Pure Zero-Backprop Pseudoinverse (M_eff^+ v_target, 3-gram slots)")
    for alpha in [2.0, 5.0, 15.0, 40.0]:
        m_a = copy.deepcopy(base_model)
        ms = write_method_a_pseudoinverse(m_a, enc, SINGLE_TOKEN_FACTS, device, heads=heads_3g, alpha=alpha)
        res = evaluate_single_facts(m_a, enc, SINGLE_TOKEN_FACTS, device)
        v_ce = eval_val_ce(m_a, val_tokens, device)
        print(
            f"    alpha={alpha:4.1f} ({ms:5.1f} ms total) -> top1={res['top1_acc']*100:5.1f}% | "
            f"mean_p={res['mean_prob']:.4f} | med_rank={res['median_rank']:6.1f} | "
            f"val_CE={v_ce:.5f} (dCE={v_ce - base_val_ce:+.6f})"
        )
        del m_a

    # ------------------------------------------------------------------
    # 2. METHOD B — CLOSED-FORM 1-STEP & 3-STEP ANALYTICAL JACOBIAN (3-gram slots)
    # ------------------------------------------------------------------
    pairs_20 = [(enc.encode(p), enc.encode(t)[0]) for p, t, _ in SINGLE_TOKEN_FACTS]

    print("\n[2] METHOD B — Closed-Form Analytical Jacobian Slot Solve (3-gram slots only, ZERO model weight edits)")
    for label, n_steps, step_norm, heads in [
        ("1-step (3-gram only)", 1, 1.5, heads_3g),
        ("1-step (2g+3g all)  ", 1, 1.5, heads_all),
        ("3-step (3-gram only)", 3, 1.0, heads_3g),
        ("5-step (3-gram only)", 5, 0.8, heads_3g),
    ]:
        m_b = copy.deepcopy(base_model)
        ms = write_method_b_analytical_jacobian(
            m_b, enc, pairs_20, device, heads=heads, n_steps=n_steps, step_norm=step_norm, target_margin=4.0
        )
        res_ex = evaluate_single_facts(m_b, enc, SINGLE_TOKEN_FACTS, device, use_paraphrase=False)
        res_pa = evaluate_single_facts(m_b, enc, SINGLE_TOKEN_FACTS, device, use_paraphrase=True)
        v_ce = eval_val_ce(m_b, val_tokens, device)
        print(
            f"    {label} ({ms/len(pairs_20):5.1f} ms/fact) -> "
            f"exact top1={res_ex['top1_acc']*100:5.1f}% (p={res_ex['mean_prob']:.3f}, med_rk={res_ex['median_rank']:.1f}, m={res_ex['mean_margin']:+.2f}) | "
            f"para top1={res_pa['top1_acc']*100:4.1f}% | "
            f"val_CE={v_ce:.5f} (dCE={v_ce - base_val_ce:+.6f})"
        )
        del m_b

    # ------------------------------------------------------------------
    # 3. MULTI-TOKEN FACT CHAINING + 100-FACT SIMULTANEOUS CAPACITY STRESS TEST
    # ------------------------------------------------------------------
    print("\n[3] MULTI-TOKEN SYNTHETIC FACT CHAINING (3-gram slots, 5-step analytical solve)")
    m_chain = copy.deepcopy(base_model)
    chain_pairs: List[Tuple[List[int], int]] = []
    for prompt, target_str in MULTI_TOKEN_FACTS:
        p_ids = enc.encode(prompt)
        t_ids = enc.encode(target_str)
        for k, tid in enumerate(t_ids):
            chain_pairs.append((p_ids + t_ids[:k], tid))

    print("    Before writing:")
    for prompt, target_str in MULTI_TOKEN_FACTS:
        pred = greedy_complete(m_chain, enc, prompt, max_new=len(enc.encode(target_str)) + 2, device=device)
        print(f"      {prompt!r} -> {pred!r}  (wanted {target_str!r})")

    ms_chain = write_method_b_analytical_jacobian(
        m_chain, enc, chain_pairs, device, heads=heads_3g, n_steps=5, step_norm=1.0, target_margin=4.0
    )
    val_chain = eval_val_ce(m_chain, val_tokens, device)
    print(f"    After writing {len(MULTI_TOKEN_FACTS)} multi-token facts ({len(chain_pairs)} slots, {ms_chain:.1f} ms total):")
    exact_matches = 0
    for prompt, target_str in MULTI_TOKEN_FACTS:
        t_len = len(enc.encode(target_str))
        pred = greedy_complete(m_chain, enc, prompt, max_new=t_len, device=device)
        ok = pred == target_str
        exact_matches += int(ok)
        print(f"      [{'PASS' if ok else 'FAIL'}] {prompt!r} -> {pred!r}  (wanted {target_str!r})")
    print(f"    Multi-token exact recall: {exact_matches}/{len(MULTI_TOKEN_FACTS)} | val_CE={val_chain:.5f} (dCE={val_chain - base_val_ce:+.6f})")
    del m_chain

    # ------------------------------------------------------------------
    # 4. 100-FACT SIMULTANEOUS CAPACITY & COLLISION STRESS TEST
    # ------------------------------------------------------------------
    print("\n[4] 100-FACT SIMULTANEOUS CAPACITY & COLLATERAL-DAMAGE STRESS TEST")
    rng = np.random.default_rng(42)
    # Pick 100 clean single-token common words as targets
    candidate_words = [
        " Apple", " Silver", " Bridge", " Canyon", " Dragon", " Emerald", " Forest", " Glacier",
        " Harbor", " Island", " Jungle", " Knight", " Lantern", " Meadow", " Nebula", " Orchard",
        " Palace", " Quartz", " River", " Shadow", " Temple", " Valley", " Whisper", " Zenith",
        " Anchor", " Beacon", " Castle", " Desert", " Engine", " Feather", " Garden", " Hammer",
        " Ivory", " Jacket", " Kettle", " Laurel", " Marble", " Needle", " Oyster", " Pebble",
        " Quiver", " Ribbon", " Saddle", " Thistle", " Velvet", " Walnut", " Bronze", " Copper",
        " Falcon", " Violet",
    ]
    candidate_words = [w for w in candidate_words if len(enc.encode(w)) == 1]
    facts_100: List[Tuple[str, str, str]] = []
    for idx in range(100):
        # Unique 3-gram ending: "code X{idx} is"
        p = f"The official registry answer for specimen K{idx:03d} is"
        t = candidate_words[idx % len(candidate_words)]
        assert len(enc.encode(t)) == 1
        facts_100.append((p, t, p))

    pairs_100 = [(enc.encode(p), enc.encode(t)[0]) for p, t, _ in facts_100]
    m_100 = copy.deepcopy(base_model)
    base_100 = evaluate_single_facts(m_100, enc, facts_100, device)
    ms_100 = write_method_b_analytical_jacobian(
        m_100, enc, pairs_100, device, heads=heads_3g, n_steps=4, step_norm=1.0, target_margin=4.0
    )
    after_100 = evaluate_single_facts(m_100, enc, facts_100, device)
    val_100 = eval_val_ce(m_100, val_tokens, device)
    print(
        f"    100 facts written simultaneously in {ms_100/1000:.2f}s ({ms_100/100:.1f} ms/fact):\n"
        f"      Before: top1={base_100['top1_acc']*100:5.1f}% | mean_p={base_100['mean_prob']:.5f} | med_rank={base_100['median_rank']:.1f}\n"
        f"      After : top1={after_100['top1_acc']*100:5.1f}% | mean_p={after_100['mean_prob']:.4f} | med_rank={after_100['median_rank']:.1f}\n"
        f"      Held-out val.bin CE (65k tok): {val_100:.5f} (dCE={val_100 - base_val_ce:+.6f})"
    )


if __name__ == "__main__":
    main()
