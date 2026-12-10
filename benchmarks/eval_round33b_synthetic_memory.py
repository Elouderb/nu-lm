"""Round 33B — ZERO-Softmax Synthetic Memory Suite for FC-GDA, SJ-GDA, and HDA-A.

Tests all candidate recurrent mixers with ZERO softmax attention on 3 diagnostic tasks
(Section 7 of `docs/design/hyperoperation_kda_gda_handoff.md`):
  1. Variable Reassignment MQAR (overwrite old KV bindings cleanly)
  2. Protected-Key High-Interference Recall (4 early anchors -> 32 noisy distractors -> query)
  3. S4 Permutation Composition (depth L=12, reporting BOTH all-position AND final-step accuracy!)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ron.fc_gda import HyperGDAMixer
from ron.gda import GDAMixer
from ron.mixers import KDAMixer

OUT_JSON = Path(r"D:\another_llm\results\round33b_synthetic_memory_summary.json")


def _make_probe_mixer(kind: str, d_model: int = 128, n_heads: int = 4) -> nn.Module:
    if kind == "kda":
        return KDAMixer(d_model, n_heads, chunk_size=16)
    if kind == "gda_orig":
        return GDAMixer(d_model, n_heads, chunk_size=16, mode="joint", shared_rot_plane=False)
    if kind == "fc_gda":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="fc_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="learned_head",
            q_mode="fixed_1", shared_rot_plane=False,
        )
    if kind == "sj_q0":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="sj_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="fixed_1",
            q_mode="fixed_0", shared_rot_plane=False,
        )
    if kind == "sj_q05":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="sj_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="fixed_half",
            q_mode="fixed_half", shared_rot_plane=False,
        )
    if kind == "sj_learn_q":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="sj_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="learned_head",
            q_mode="learned_head", shared_rot_plane=False,
        )
    if kind == "hda_a":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="hda_a",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="fixed_1",
            q_mode="fixed_1", kappa_mode="learned_head", shared_rot_plane=False,
        )
    raise ValueError(kind)


class PureRecurrentProbeLM(nn.Module):
    """2-layer pure recurrent sequence model (ZERO softmax attention)."""

    def __init__(self, mixer_kind: str, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.mixers = nn.ModuleList([_make_probe_mixer(mixer_kind, d_model, n_heads) for _ in range(n_layers)])
        self.ffns = nn.ModuleList(
            [nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model)) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for mx, ff in zip(self.mixers, self.ffns):
            m_out, _ = mx(F.rms_norm(h, (self.d_model,)))
            h = h + m_out
            h = h + ff(F.rms_norm(h, (self.d_model,)))
        return self.head(F.rms_norm(h, (self.d_model,)))


# ---- Task 1: Variable Reassignment MQAR ----
def batch_var_reassign(bs: int, rng: np.random.Generator, n_keys: int = 12, n_vals: int = 24, n_overwrites: int = 12) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Vocab: [0..n_keys-1]=keys, [n_keys..n_keys+n_vals-1]=vals, [n_keys+n_vals]=QUERY_SEP
    q_tok = n_keys + n_vals
    xs, ys, ms = [], [], []
    for _ in range(bs):
        state = {}
        seq = []
        # Initial assignments
        for k in rng.permutation(n_keys):
            v = int(rng.integers(n_keys, n_keys + n_vals))
            state[int(k)] = v
            seq.extend([int(k), v])
        # Overwrites
        for _ in range(n_overwrites):
            k = int(rng.integers(0, n_keys))
            v = int(rng.integers(n_keys, n_keys + n_vals))
            state[k] = v
            seq.extend([k, v])
        seq.append(q_tok)
        # Query 4 random keys
        q_keys = rng.choice(n_keys, size=4, replace=False)
        mask = [0] * len(seq)
        targ = [0] * len(seq)
        for qk in q_keys:
            seq.append(int(qk))
            mask.append(1)
            targ.append(state[int(qk)])
            seq.append(state[int(qk)])
            mask.append(0)
            targ.append(0)
        xs.append(seq[:-1])
        ys.append(targ[:-1])
        ms.append(mask[:-1])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long), torch.tensor(ms, dtype=torch.bool)


# ---- Task 2: Protected-Key High-Interference Recall ----
def batch_protected_recall(bs: int, rng: np.random.Generator, n_anchors: int = 4, n_dist: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Vocab: [0..3]=anchor keys, [4..35]=distractor keys, [36..67]=values, 68=QUERY_SEP
    q_tok = 68
    xs, ys, ms = [], [], []
    for _ in range(bs):
        anc = {}
        seq = []
        for k in range(n_anchors):
            v = int(rng.integers(36, 68))
            anc[k] = v
            seq.extend([k, v])
        for _ in range(n_dist):
            dk = int(rng.integers(4, 36))
            dv = int(rng.integers(36, 68))
            seq.extend([dk, dv])
        seq.append(q_tok)
        mask = [0] * len(seq)
        targ = [0] * len(seq)
        for k in rng.permutation(n_anchors):
            seq.append(int(k))
            mask.append(1)
            targ.append(anc[int(k)])
            seq.append(anc[int(k)])
            mask.append(0)
            targ.append(0)
        xs.append(seq[:-1])
        ys.append(targ[:-1])
        ms.append(mask[:-1])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long), torch.tensor(ms, dtype=torch.bool)


# ---- Task 3: S4 Permutation Composition (depth L=12) ----
def _build_s4_table() -> np.ndarray:
    from itertools import permutations
    elems = list(permutations(range(4)))
    idx = {p: i for i, p in enumerate(elems)}
    tbl = np.zeros((24, 24), dtype=np.int64)
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            comp = tuple(p[q[k]] for k in range(4))
            tbl[i, j] = idx[comp]
    return tbl


_S4_TBL = _build_s4_table()


def batch_s4_compose(bs: int, rng: np.random.Generator, length: int = 12) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Input: sequence of L group elements g_0..g_{L-1}; target at pos t is prefix product g_0 * ... * g_t
    gens = rng.integers(0, 24, size=(bs, length))
    prods = np.zeros_like(gens)
    prods[:, 0] = gens[:, 0]
    for t in range(1, length):
        prods[:, t] = _S4_TBL[prods[:, t - 1], gens[:, t]]
    mask = np.ones((bs, length), dtype=bool)
    return torch.tensor(gens, dtype=torch.long), torch.tensor(prods, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)


def train_and_eval_task(
    task_name: str,
    mixer_kind: str,
    vocab_size: int,
    batch_fn,
    steps: int,
    bs: int,
    device: torch.device,
) -> Dict[str, float]:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    rng = np.random.default_rng(42)
    model = PureRecurrentProbeLM(mixer_kind, vocab_size=vocab_size, d_model=128, n_heads=4, n_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    model.train()
    for _ in range(steps):
        x, y, m = batch_fn(bs, rng)
        x, y, m = x.to(device), y.to(device), m.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits[m], y[m])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    eval_rng = np.random.default_rng(999)
    tot_ok, tot_n = 0, 0
    fin_ok, fin_n = 0, 0
    with torch.no_grad():
        for _ in range(16):
            x, y, m = batch_fn(64, eval_rng)
            x, y, m = x.to(device), y.to(device), m.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model(x).argmax(dim=-1)
            tot_ok += int((preds[m] == y[m]).sum().item())
            tot_n += int(m.sum().item())
            if task_name == "s4_L12":
                fin_ok += int((preds[:, -1] == y[:, -1]).sum().item())
                fin_n += int(x.shape[0])

    out = {"acc": round(100.0 * tot_ok / max(tot_n, 1), 1)}
    if task_name == "s4_L12":
        out["final_acc"] = round(100.0 * fin_ok / max(fin_n, 1), 1)
    # Grab learned gate stats if HyperGDAMixer
    hgs = [mx for mx in model.mixers if isinstance(mx, HyperGDAMixer) and mx.last_stats]
    if hgs:
        out["q"] = round(float(np.mean([mx.last_stats["q_mean"] for mx in hgs])), 3)
        out["rho"] = round(float(np.mean([mx.last_stats["rho_mean"] for mx in hgs])), 3)
        out["kap"] = round(float(np.mean([mx.last_stats["kappa_mean"] for mx in hgs])), 3)
    del model, opt
    torch.cuda.empty_cache()
    return out


def main() -> None:
    device = torch.device("cuda")
    mixers = ["kda", "gda_orig", "fc_gda", "sj_q0", "sj_q05", "sj_learn_q", "hda_a"]
    tasks = [
        ("var_reassign", 37, batch_var_reassign, 450, 64),
        ("prot_recall32", 69, batch_protected_recall, 550, 64),
        ("s4_L12", 24, batch_s4_compose, 1200, 64),
    ]
    all_res: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in mixers}
    t0 = time.perf_counter()
    for tname, v_sz, bfn, steps, bs in tasks:
        print(f"\n{'='*80}\n[SYNTHETIC TASK] {tname} (steps={steps}, ZERO softmax)\n{'='*80}", flush=True)
        for mk in mixers:
            res = train_and_eval_task(tname, mk, v_sz, bfn, steps, bs, device)
            all_res[mk][tname] = res
            print(f"  {mk:12s} -> {res}", flush=True)

    print(f"\n{'='*90}\nROUND 33B SUMMARY (elapsed {time.perf_counter()-t0:.1f}s)\n{'='*90}")
    print(f"{'Mixer':12s} | {'VarReassign':11s} | {'ProtRec-32':10s} | {'S4 All-Pos':10s} | {'S4 Final-12':11s}")
    print("-" * 70)
    for mk in mixers:
        vr = all_res[mk]["var_reassign"]["acc"]
        pr = all_res[mk]["prot_recall32"]["acc"]
        s4a = all_res[mk]["s4_L12"]["acc"]
        s4f = all_res[mk]["s4_L12"]["final_acc"]
        print(f"{mk:12s} | {vr:10.1f}% | {pr:9.1f}% | {s4a:9.1f}% | {s4f:10.1f}%")

    OUT_JSON.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
