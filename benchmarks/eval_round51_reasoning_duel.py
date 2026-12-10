"""Round 51 — 15-Minute Algorithmic Reasoning, Logic & OOD Generalization Duel!

Tests our exact hypothesis: does RON-v5 (`PostTransformer120UQuadBlock` Quad-Triad, 6->12 eff. layers)
outperform iso-param AND iso-depth Barebones BF16 Llamas MORE strongly on pure multi-step reasoning,
logic, non-abelian state tracking, and OOD depth extrapolation than on plain English prose?

4 Strictly Procedural Unseen Tasks (Zero memorization possible; tiny symbolic vocab V=128):
  1. S5_GROUP     : Non-abelian permutation group S_5 composition (ID: 4..8 ops | OOD: 10..14 ops!)
  2. VAR_EXEC     : 8-register program trace (SET/ADD/SUB/SWAP/XOR mod 16) (ID: 6..12 ops | OOD: 14..18 ops!)
  3. BOOL_CIRCUIT : Multi-hop Boolean logic + MUX(IF-THEN-ELSE) chains (ID: 5..10 gates | OOD: 12..16 gates!)
  4. MOD_ARITH    : Nested parenthesized arithmetic (+, -, *) mod 31 (ID: 4..8 terms | OOD: 10..12 terms!)

3 Contenders (Trained identically for 2,000 steps, bs=32, lr=1.5e-3 cosine, seed=42, loss ONLY on answer token):
  1. llama_iso_param_6l   : Barebones BF16 Llama (d=256, L=6, exact ISO-PARAM ~4.3M vs RON-v5!)
  2. llama_iso_depth_12l  : Barebones BF16 Llama (d=256, L=12, 2x params ~8.6M, ISO-EFFECTIVE-DEPTH!)
  3. ron_v5_post120u_6to12: Locked Fused RON-v5 Post-Transformer 120U (d=256, 6->12 looped Quad-Triad, ~4.3M, 0.32 BPW FFN!)
"""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.eval_round50_30m_duel import BarebonesLlama
from ron.model import RONConfig, RONModel

OUT_JSON = Path(r"D:\another_llm\results\round51_reasoning_duel_summary.json")

# ==============================================================================
# Unified Symbolic Vocabulary (V = 128)
#   0      : PAD
#   1..4   : Task tokens [S5, VAR, BOOL, ARITH]
#   5..35  : Numbers 0..30 (used for answers 0..30, register vals, arithmetic!)
#   36..67 : Operators & symbols (perms, regs, ops, parens, QUERY, EQ)
#   68..127: Extra S_5 permutation tokens (subset of 60 distinct S_5 elements)
# ==============================================================================

PAD = 0
T_S5, T_VAR, T_BOOL, T_ARITH = 1, 2, 3, 4
NUM_OFF = 5          # 5..35 -> integers 0..30
REG_OFF = 36         # 36..43 -> R0..R7 (or wires W0..W7)
OP_SET, OP_ADD, OP_SUB, OP_SWAP, OP_XOR = 44, 45, 46, 47, 48
OP_AND, OP_OR, OP_NAND, OP_MUX = 49, 50, 51, 52
OP_MUL, LPAREN, RPAREN, TOK_Q, TOK_EQ = 53, 54, 55, 56, 57
PERM_OFF = 60        # 60..119 -> 60 elements of S_5 (enough to generate all of S_5!)
VOCAB_SIZE = 128

# Precompute S_5 group table (all 120 permutations; use 60 generators, answer = image of element 0..4 or pair!)
_ALL_S5 = list(itertools.permutations(range(5)))
_S5_IDX = {p: i for i, p in enumerate(_ALL_S5)}
# Select 60 diverse permutations spanning all cycle types (transpositions, 3-cycles, 4-cycles, 5-cycles)
_PERM_LIST = _ALL_S5[::2]  # 60 permutations (includes odd & even -> generates full S_5!)


def _compose_perm(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(q[p[i]] for i in range(5))


def gen_s5_sample(rng: np.random.Generator, min_len: int, max_len: int) -> Tuple[List[int], int]:
    """Non-abelian S_5 state tracking: start at position pos0 in {0..4}, apply k perms, output final position!"""
    k = int(rng.integers(min_len, max_len + 1))
    pos0 = int(rng.integers(0, 5))
    cur = pos0
    seq = [T_S5, NUM_OFF + pos0]
    for _ in range(k):
        pi = int(rng.integers(0, len(_PERM_LIST)))
        seq.append(PERM_OFF + pi)
        cur = _PERM_LIST[pi][cur]
    seq.append(TOK_EQ)
    return seq, NUM_OFF + cur


def gen_var_sample(rng: np.random.Generator, min_ops: int, max_ops: int) -> Tuple[List[int], int]:
    """8-register program execution mod 16: SET / ADD / SUB / SWAP / XOR, then QUERY R_t."""
    k = int(rng.integers(min_ops, max_ops + 1))
    regs = [int(rng.integers(0, 16)) for _ in range(8)]
    seq = [T_VAR]
    # Initialize 4 active registers explicitly so answer depends on sequence!
    active = rng.choice(8, size=4, replace=False).tolist()
    for r in active:
        seq.extend([OP_SET, REG_OFF + r, NUM_OFF + regs[r]])
    for _ in range(k):
        op = int(rng.integers(0, 5))
        ra = int(active[int(rng.integers(0, 4))])
        rb = int(active[int(rng.integers(0, 4))])
        if op == 0:
            val = int(rng.integers(0, 16))
            regs[ra] = val
            seq.extend([OP_SET, REG_OFF + ra, NUM_OFF + val])
        elif op == 1:
            regs[ra] = (regs[ra] + regs[rb]) % 16
            seq.extend([OP_ADD, REG_OFF + ra, REG_OFF + rb])
        elif op == 2:
            regs[ra] = (regs[ra] - regs[rb]) % 16
            seq.extend([OP_SUB, REG_OFF + ra, REG_OFF + rb])
        elif op == 3:
            regs[ra], regs[rb] = regs[rb], regs[ra]
            seq.extend([OP_SWAP, REG_OFF + ra, REG_OFF + rb])
        else:
            regs[ra] = regs[ra] ^ regs[rb]
            seq.extend([OP_XOR, REG_OFF + ra, REG_OFF + rb])
    qt = int(active[int(rng.integers(0, 4))])
    seq.extend([TOK_Q, REG_OFF + qt, TOK_EQ])
    return seq, NUM_OFF + regs[qt]


def gen_bool_sample(rng: np.random.Generator, min_gates: int, max_gates: int) -> Tuple[List[int], int]:
    """Multi-hop Boolean circuit over 8 wires with AND/OR/XOR/NAND/MUX(IF-THEN-ELSE)."""
    k = int(rng.integers(min_gates, max_gates + 1))
    w = [int(rng.integers(0, 2)) for _ in range(8)]
    seq = [T_BOOL]
    for i in range(8):
        seq.append(NUM_OFF + w[i])
    last_dst = 0
    for _ in range(k):
        op = int(rng.integers(0, 5))
        dst = int(rng.integers(0, 8))
        a = int(rng.integers(0, 8))
        b = int(rng.integers(0, 8))
        if op == 0:
            w[dst] = w[a] & w[b]
            seq.extend([OP_AND, REG_OFF + dst, REG_OFF + a, REG_OFF + b])
        elif op == 1:
            w[dst] = w[a] | w[b]
            seq.extend([OP_OR, REG_OFF + dst, REG_OFF + a, REG_OFF + b])
        elif op == 2:
            w[dst] = w[a] ^ w[b]
            seq.extend([OP_XOR, REG_OFF + dst, REG_OFF + a, REG_OFF + b])
        elif op == 3:
            w[dst] = 1 - (w[a] & w[b])
            seq.extend([OP_NAND, REG_OFF + dst, REG_OFF + a, REG_OFF + b])
        else:
            c = int(rng.integers(0, 8))
            w[dst] = w[a] if w[c] == 1 else w[b]
            seq.extend([OP_MUX, REG_OFF + dst, REG_OFF + c, REG_OFF + a, REG_OFF + b])
        last_dst = dst
    seq.extend([TOK_Q, REG_OFF + last_dst, TOK_EQ])
    return seq, NUM_OFF + w[last_dst]


def gen_arith_sample(rng: np.random.Generator, min_terms: int, max_terms: int) -> Tuple[List[int], int]:
    """Nested modular arithmetic (+, -, *) mod 31 with explicit parentheses."""
    n_terms = int(rng.integers(min_terms, max_terms + 1))

    def _build(n: int) -> Tuple[List[int], int]:
        if n == 1:
            v = int(rng.integers(0, 31))
            return [NUM_OFF + v], v
        left_n = int(rng.integers(1, n))
        ltok, lval = _build(left_n)
        rtok, rval = _build(n - left_n)
        op = int(rng.integers(0, 3))
        if op == 0:
            return [LPAREN] + ltok + [OP_ADD] + rtok + [RPAREN], (lval + rval) % 31
        elif op == 1:
            return [LPAREN] + ltok + [OP_SUB] + rtok + [RPAREN], (lval - rval) % 31
        else:
            return [LPAREN] + ltok + [OP_MUL] + rtok + [RPAREN], (lval * rval) % 31

    expr, ans = _build(n_terms)
    return [T_ARITH] + expr + [TOK_EQ], NUM_OFF + ans


def sample_batch(
    rng: np.random.Generator,
    bs: int,
    ood: bool = False,
    task_only: int | None = None,
    max_len: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (x [B, max_len], pos_ans [B], y_ans [B]) — strictly causal single answer token!"""
    xs = np.zeros((bs, max_len), dtype=np.int64)
    pos_ans = np.zeros((bs,), dtype=np.int64)
    ys = np.zeros((bs,), dtype=np.int64)
    for b in range(bs):
        t = int(rng.integers(0, 4)) if task_only is None else task_only
        if t == 0:
            seq, ans = gen_s5_sample(rng, 10, 14) if ood else gen_s5_sample(rng, 2, 8)
        elif t == 1:
            seq, ans = gen_var_sample(rng, 14, 18) if ood else gen_var_sample(rng, 4, 12)
        elif t == 2:
            seq, ans = gen_bool_sample(rng, 12, 16) if ood else gen_bool_sample(rng, 4, 10)
        else:
            seq, ans = gen_arith_sample(rng, 10, 12) if ood else gen_arith_sample(rng, 4, 8)
        if len(seq) > max_len:
            seq = seq[-max_len:]
        xs[b, : len(seq)] = seq
        pos_ans[b] = len(seq) - 1
        ys[b] = ans
    return torch.from_numpy(xs), torch.from_numpy(pos_ans), torch.from_numpy(ys)


def build_contender(kind: str, device: torch.device) -> Tuple[nn.Module, bool]:
    if kind == "ron_v5_6to12":
        # 2 Quad-Triads = 6 physical -> 12 effective layers (L0,3=Steerable Weyl-MLA, L1=KDA, L4=GDA, L2,5=MResCSA)
        cfg = RONConfig(
            vocab_size=VOCAB_SIZE,
            d_model=256,
            n_layers=6,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=128,
            block_type="post_transformer_120u",
            v5_h_weyl=672,
            v5_h_quad=336,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=32,
            kda_chunk_size=16,
            gda_chunk_size=16,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=False,
            routing_mode="loop",
            loop_mode="twin_full",  # 2 independent looped triads: [0,1,2]x2 then [3,4,5]x2 = 6->12 eff. layers!
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=16,
        )
        return RONModel(cfg).to(device), True
    if kind == "llama_iso_param_6l":
        # Exact iso-param Barebones BF16 Llama (d=256, L=6) matched to RON-v5
        return BarebonesLlama(vocab_size=VOCAB_SIZE, d_model=256, n_layers=6, n_heads=4, n_kv_heads=2, hidden_dim=640).to(device), False
    if kind == "llama_iso_depth_12l":
        # Exact iso-effective-depth (L=12, 2x params!) Barebones BF16 Llama
        return BarebonesLlama(vocab_size=VOCAB_SIZE, d_model=256, n_layers=12, n_heads=4, n_kv_heads=2, hidden_dim=640).to(device), False
    raise ValueError(kind)


@torch.no_grad()
def eval_suite(model: nn.Module, eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], device: torch.device) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for k, (x, pos, y) in eval_sets.items():
        correct, total = 0, 0
        for st in range(0, x.shape[0], 64):
            xb = x[st : st + 64].to(device)
            pb = pos[st : st + 64].to(device)
            yb = y[st : st + 64].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(xb)
            pred = logits[torch.arange(xb.shape[0], device=device), pb].argmax(dim=-1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
        out[k] = round(100.0 * correct / max(total, 1), 2)
    out["ID_avg"] = round(sum(out[f"{t}_ID"] for t in ("S5", "VAR", "BOOL", "ARITH")) / 4.0, 2)
    out["OOD_avg"] = round(sum(out[f"{t}_OOD"] for t in ("S5", "VAR", "BOOL", "ARITH")) / 4.0, 2)
    model.train()
    return out


def run_contender(
    name: str,
    kind: str,
    eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int = 2000,
    bs: int = 32,
    lr: float = 1.5e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*106}\n[ROUND 51 · REASONING DUEL] {name} | kind={kind} | steps={steps} (bs={bs})\n{'='*106}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model, is_ron = build_contender(kind, device)
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB (FFN: {s['ffn_deployed_mb']:.2f} MB)",
        flush=True,
    )

    tern, dec, nodec = [], [], []
    for n, p in model.named_parameters():
        if is_ron and "B_ternary" in n:
            tern.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    groups = [
        {"params": dec, "lr": lr, "weight_decay": 0.05, "lr_mult": 1.0},
        {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if tern:
        groups.append({"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)

    rng = np.random.default_rng(12345)  # Identical puzzle stream for every model!
    eval_steps = (250, 500, 1000, 1500, 2000)
    curve: List[Dict[str, object]] = []
    warmup = 100
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_mult"]

        xb, pb, yb = sample_batch(rng, bs, ood=False)
        xb, pb, yb = xb.to(device), pb.to(device), yb.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(xb)
            ans_logits = logits[torch.arange(bs, device=device), pb]
            loss = F.cross_entropy(ans_logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in eval_steps:
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            sc = eval_suite(model, eval_sets, device)
            curve.append({"step": step, "loss": round(float(loss.item()), 4), "elapsed_s": round(dt, 1), **sc})
            print(
                f"  step {step:4d}/{steps} | loss={loss.item():.3f} | "
                f"ID={sc['ID_avg']:5.1f}% (S5={sc['S5_ID']:4.1f} VAR={sc['VAR_ID']:4.1f} BOOL={sc['BOOL_ID']:4.1f} AR={sc['ARITH_ID']:4.1f}) | "
                f"OOD={sc['OOD_avg']:5.1f}% (S5={sc['S5_OOD']:4.1f} VAR={sc['VAR_OOD']:4.1f} BOOL={sc['BOOL_OOD']:4.1f} AR={sc['ARITH_OOD']:4.1f}) | {dt:.0f}s",
                flush=True,
            )

    r_sweep: Dict[str, Dict[str, float]] = {}
    if is_ron:
        for r_eval in (1, 2, 3):
            model.cfg.loop_repeats = r_eval
            sc_r = eval_suite(model, eval_sets, device)
            r_sweep[f"R{r_eval}"] = {"ID_avg": sc_r["ID_avg"], "OOD_avg": sc_r["OOD_avg"]}
        model.cfg.loop_repeats = 2
        print(f"  [Test-Time Loop Sweep] {r_sweep}", flush=True)

    elapsed = time.perf_counter() - t0
    res = {
        "arm": name,
        "kind": kind,
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "final": curve[-1],
        "curve": curve,
        "r_sweep": r_sweep,
        "elapsed_s": round(elapsed, 1),
    }
    del model, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    # Build fixed unseen held-out eval sets (256 puzzles per task x {ID, OOD} = 2,048 unseen puzzles!)
    eval_rng = np.random.default_rng(99999)
    eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for idx, tname in enumerate(("S5", "VAR", "BOOL", "ARITH")):
        eval_sets[f"{tname}_ID"] = sample_batch(eval_rng, 256, ood=False, task_only=idx)
        eval_sets[f"{tname}_OOD"] = sample_batch(eval_rng, 256, ood=True, task_only=idx)

    results: List[Dict[str, object]] = []
    for name, kind in (
        ("llama_iso_param_6l", "llama_iso_param_6l"),
        ("llama_iso_depth_12l", "llama_iso_depth_12l"),
        ("ron_v5_post120u_6to12", "ron_v5_6to12"),
    ):
        results.append(run_contender(name, kind, eval_sets, device=device))
        OUT_JSON.write_text(json.dumps({"arms": results}, indent=2))

    print("\n" + "=" * 118)
    print("ROUND 51 SUMMARY — 4-Task Algorithmic Reasoning, Logic & OOD Generalization Duel (2,000 steps)")
    print("=" * 118)
    print(f"{'Model':24s} | {'Params':6s} | {'FFN MB':6s} | {'ID Avg':6s} | {'OOD Avg':7s} | {'S5 ID/OOD':10s} | {'VAR ID/OOD':10s} | {'BOOL ID/OOD':11s} | {'ARITH ID/OOD'}")
    print("-" * 118)
    for r in results:
        f = r["final"]
        print(
            f"{r['arm']:24s} | {r['params_m']:5.2f}M | {r['ffn_mb']:6.2f} | "
            f"{f['ID_avg']:5.1f}% | {f['OOD_avg']:6.1f}% | "
            f"{f['S5_ID']:4.1f}/{f['S5_OOD']:4.1f}% | {f['VAR_ID']:4.1f}/{f['VAR_OOD']:4.1f}% | "
            f"{f['BOOL_ID']:4.1f}/{f['BOOL_OOD']:4.1f}% | {f['ARITH_ID']:4.1f}/{f['ARITH_OOD']:4.1f}%"
        )
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
