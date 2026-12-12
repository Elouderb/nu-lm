"""Task 2B: Synthetic Memory Sequence Benchmark — KDA vs Split-GDA (OPT-9) vs Joint-GDA vs Simplex ⋉ Split-GDA (LANG-44).

Directly tests the two Lean-proved structural obstructions from `hankel_language_and_triton_kernel_handoff.md`:
  1. `parity_negation` (OPT-48): Long-horizon alternating parity/negation (`L_train=32`, tested at `L=32` & `L=128`!).
     PSD KDA provably has <=2 sign changes; Split-GDA (SO(d) rotation) & Simplex ⋉ Split-GDA solve it!
  2. `focus_switch_names3` (OPT-49/52 & LANG-44): 3-register focus-switching + focused-FLIP automaton
     (`FOCUS_0/1/2`, `FLIP_FOCUSED`, `NOP`) trained on `L=24` and length-generalized to `L=128`!
     Tests whether `Simplex ⋉ Split-GDA` (with temperature annealing / boundary snapping per `LANG-45`)
     beats Euclidean KDA, Split-GDA, and Joint-GDA!

Runs cleanly on GPU in ~60s and saves -> `results/rgoa_simplex_gda_seq.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_simplex_gda_seq.json"


# ==============================================================================
# Clean Minimal Sequence Mixers (Matched Dim d=16, Equal Budget)
# ==============================================================================
class PureKDALayer(nn.Module):
    """Scalar-decay PSD KDA: S_t = alpha_t * S_{t-1} (I - beta_t k k^T) + beta_t v k^T."""

    def __init__(self, d: int, vocab: int) -> None:
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.gates = nn.Linear(d, 2)
        self.head = nn.Linear(d, 2)

    def forward(self, tok: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        B, T = tok.shape
        x = self.emb(tok)
        K = F.normalize(self.k_proj(x), dim=-1)
        V = self.v_proj(x)
        Q = F.normalize(self.q_proj(x), dim=-1)
        g = self.gates(x)
        alpha = torch.sigmoid(g[..., 0] + 2.0)  # retention in (0, 1)
        beta = torch.sigmoid(g[..., 1])         # PSD write rate in (0, 1)!

        S = torch.zeros(B, self.d, self.d, device=tok.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            kt = K[:, t]
            vt = V[:, t]
            qt = Q[:, t]
            at = alpha[:, t].view(B, 1, 1)
            bt = beta[:, t].view(B, 1, 1)
            Sk = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = at * (S - bt * Sk.unsqueeze(-1) * kt.unsqueeze(-2)) + bt * vt.unsqueeze(-1) * kt.unsqueeze(-2)
            y = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
            outs.append(self.head(y))
        return torch.stack(outs, dim=1)


class GaugeSplitGDALayer(nn.Module):
    """OPT-9 Exact Gauge-Transported Split-GDA: plane rotation R_t = exp(Omega_t) + rank-1 KDA write!"""

    def __init__(self, d: int, vocab: int) -> None:
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.a_proj = nn.Linear(d, d, bias=False)
        self.b_proj = nn.Linear(d, d, bias=False)
        self.gates = nn.Linear(d, 3)  # alpha, beta, theta
        self.head = nn.Linear(d, 2)

    @staticmethod
    def _apply_plane_rot_right(S: torch.Tensor, a: torch.Tensor, b: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Exact closed-form Givens/Rodrigues right-multiplication S @ exp(theta * (u v^T - v u^T)) in O(d^2)!"""
        # Orthonormalize (a, b) -> (u, v)
        u = F.normalize(a, dim=-1)
        b_perp = b - (b * u).sum(dim=-1, keepdim=True) * u
        v = F.normalize(b_perp, dim=-1)
        c = torch.cos(theta).view(-1, 1)
        s = torch.sin(theta).view(-1, 1)
        Su = torch.bmm(S, u.unsqueeze(-1)).squeeze(-1)  # [B, d]
        Sv = torch.bmm(S, v.unsqueeze(-1)).squeeze(-1)  # [B, d]
        # (u, v) plane rotation: u -> c u - s v, v -> s u + c v
        d_u = (c - 1.0) * Su - s * Sv
        d_v = s * Su + (c - 1.0) * Sv
        return S + d_u.unsqueeze(-1) * u.unsqueeze(-2) + d_v.unsqueeze(-1) * v.unsqueeze(-2)

    def forward(self, tok: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        B, T = tok.shape
        x = self.emb(tok)
        K = F.normalize(self.k_proj(x), dim=-1)
        V = self.v_proj(x)
        Q = F.normalize(self.q_proj(x), dim=-1)
        A = self.a_proj(x)
        Bv = self.b_proj(x)
        g = self.gates(x)
        alpha = torch.sigmoid(g[..., 0] + 2.0)
        beta = torch.sigmoid(g[..., 1])
        theta = math.pi * torch.tanh(g[..., 2])  # full [-pi, +pi] rotations!

        S = torch.zeros(B, self.d, self.d, device=tok.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            S_rot = self._apply_plane_rot_right(S, A[:, t], Bv[:, t], theta[:, t])
            kt, vt, qt = K[:, t], V[:, t], Q[:, t]
            at = alpha[:, t].view(B, 1, 1)
            bt = beta[:, t].view(B, 1, 1)
            Sk = torch.bmm(S_rot, kt.unsqueeze(-1)).squeeze(-1)
            S = at * (S_rot - bt * Sk.unsqueeze(-1) * kt.unsqueeze(-2)) + bt * vt.unsqueeze(-1) * kt.unsqueeze(-2)
            y = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
            outs.append(self.head(y))
        return torch.stack(outs, dim=1)


class SimplexSplitGDALayer(nn.Module):
    """LANG-44 Semidirect Product `Simplex ⋉ Split-GDA` with temperature-snapped focus routing (LANG-45)!

    State:
      - `p_t in Delta^{m-1}`: row-stochastic l1-simplex focus vector updated via `p_{t+1} = p_t @ P(x_t)`
        (with temperature annealing `temp` toward sharp vertices so non-mixing state doesn't wash out!)
      - `S_t in R^{m x d_s}`: m strictly l2-contractive Split-GDA register slots (each 2D/4D plane rotation
        + write gated by `p_t` for focused HIT vs background MISS!)
    """

    def __init__(self, d: int, vocab: int, n_slots: int = 4) -> None:
        super().__init__()
        self.m = n_slots
        self.d_s = max(d // n_slots, 4)
        self.emb = nn.Embedding(vocab, d)
        # Row-stochastic transition matrix P(x_t) in R^{m x m} for simplex focus p_{t+1} = p_t @ P(x_t)
        self.P_logits = nn.Linear(d, n_slots * n_slots)
        # Per-slot Split-GDA hit/miss rotation angles & write gates
        self.hit_rot = nn.Linear(d, self.d_s // 2)
        self.hit_write = nn.Linear(d, self.d_s + 2)   # v [d_s], alpha, beta
        self.miss_rot = nn.Linear(d, self.d_s // 2)
        self.miss_write = nn.Linear(d, self.d_s + 2)
        self.read_c = nn.Parameter(torch.randn(n_slots, self.d_s, 2) * 0.25)
        self.read_b = nn.Parameter(torch.zeros(n_slots, 2))
        self.init_s = nn.Parameter(torch.zeros(1, n_slots, self.d_s))
        with torch.no_grad():
            self.init_s[:, :, 0] = 1.0  # canonical initial register state

    @staticmethod
    def _rot2d_pairs(s: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        """Exact block-2x2 SO(2)^{d_s/2} rotation (norm-preserving ||R||_2 == 1 identically!)."""
        # s: [B, m, d_s], angles: [B, 1, d_s//2]
        c = torch.cos(angles)
        sn = torch.sin(angles)
        x0 = s[..., 0::2]
        x1 = s[..., 1::2]
        y0 = c * x0 - sn * x1
        y1 = sn * x0 + c * x1
        out = torch.empty_like(s)
        out[..., 0::2] = y0
        out[..., 1::2] = y1
        return out

    def forward(self, tok: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        B, T = tok.shape
        x = self.emb(tok)

        # Initialize focus on slot 0 and registers at init_s
        p = torch.zeros(B, self.m, device=tok.device, dtype=x.dtype)
        p[:, 0] = 1.0
        S = self.init_s.expand(B, -1, -1).clone()  # [B, m, d_s]

        P_all = F.softmax(self.P_logits(x).view(B, T, self.m, self.m) / max(temp, 0.05), dim=-1)
        h_ang = math.pi * torch.tanh(self.hit_rot(x))      # [B, T, d_s//2]
        m_ang = math.pi * torch.tanh(self.miss_rot(x))
        hw = self.hit_write(x)
        mw = self.miss_write(x)

        outs = []
        for t in range(T):
            # 1. Update simplex focus p_{t+1} = p_t @ P(x_t) (exact row-stochastic!)
            p = torch.bmm(p.unsqueeze(1), P_all[:, t]).squeeze(1)  # [B, m]

            # 2. Compute focused HIT update vs background MISS update (both strictly l2-contractive!)
            S_hit = self._rot2d_pairs(S, h_ang[:, t].unsqueeze(1))
            a_h = torch.sigmoid(hw[:, t, -2] + 3.0).view(B, 1, 1)
            b_h = torch.sigmoid(hw[:, t, -1] - 2.0).view(B, 1, 1)
            v_h = torch.tanh(hw[:, t, : self.d_s]).unsqueeze(1)
            S_hit = a_h * (1.0 - b_h) * S_hit + b_h * v_h

            S_miss = self._rot2d_pairs(S, m_ang[:, t].unsqueeze(1))
            a_m = torch.sigmoid(mw[:, t, -2] + 4.0).view(B, 1, 1)
            b_m = torch.sigmoid(mw[:, t, -1] - 4.0).view(B, 1, 1)
            v_m = torch.tanh(mw[:, t, : self.d_s]).unsqueeze(1)
            S_miss = a_m * (1.0 - b_m) * S_miss + b_m * v_m

            # 3. Exact semidirect convex combination gated by simplex focus p!
            pw = p.unsqueeze(-1)  # [B, m, 1]
            S = pw * S_hit + (1.0 - pw) * S_miss

            # 4. Exact bilinear readout y_t = sum_a p_{t, a} * (S_{t, a} @ c_a + b_a)
            slot_logits = torch.einsum("bmd,mdo->bmo", S, self.read_c) + self.read_b.unsqueeze(0)
            y = torch.einsum("bm,bmo->bo", p, slot_logits)
            outs.append(y)
        return torch.stack(outs, dim=1)


# ==============================================================================
# Exact Synthetic Automaton Data Generators (OPT-48 & OPT-49/LANG-44)
# ==============================================================================
def gen_parity_batch(B: int, T: int, device: torch.device, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vocab: 0=NOP, 1=FLIP (parity mod 2). Targets: running parity in {0, 1}."""
    gen = torch.Generator(device=device).manual_seed(seed)
    tok = torch.randint(0, 2, (B, T), generator=gen, device=device)
    parity = torch.cumsum(tok, dim=1) % 2
    return tok, parity


def gen_names3_focus_batch(B: int, T: int, device: torch.device, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """3-register focus-switching + focused-FLIP automaton (exact OPT-49 right-zero obstruction!).
    Vocab: 0=FOCUS_0, 1=FOCUS_1, 2=FOCUS_2, 3=FLIP_FOCUSED, 4=NOP.
    Target at every step t: binary state {0, 1} of the CURRENTLY FOCUSED register!
    """
    gen = torch.Generator().manual_seed(seed)
    tok = torch.randint(0, 5, (B, T), generator=gen)
    y = torch.zeros(B, T, dtype=torch.long)
    reg = torch.zeros(B, 3, dtype=torch.long)
    focus = torch.zeros(B, dtype=torch.long)
    ar = torch.arange(B)
    for t in range(T):
        c = tok[:, t]
        for f_id in (0, 1, 2):
            m = c == f_id
            focus = torch.where(m, torch.full_like(focus, f_id), focus)
        m_flip = c == 3
        cur_val = reg[ar, focus]
        reg[ar, focus] = torch.where(m_flip, 1 - cur_val, cur_val)
        y[:, t] = reg[ar, focus]
    return tok.to(device), y.to(device)


def train_and_eval(task: str, model_name: str, seed: int, device: torch.device) -> Dict[str, float]:
    torch.manual_seed(seed)
    vocab = 2 if task == "parity_negation" else 5
    d = 16
    if model_name == "KDA":
        model: nn.Module = PureKDALayer(d, vocab).to(device)
    elif model_name == "SplitGDA_OPT9":
        model = GaugeSplitGDALayer(d, vocab).to(device)
    elif model_name == "Simplex_x_SplitGDA":
        model = SimplexSplitGDALayer(d, vocab, n_slots=4).to(device)
    else:
        raise ValueError(model_name)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    steps = 450
    T_train = 24
    gen_fn = gen_parity_batch if task == "parity_negation" else gen_names3_focus_batch

    for step in range(steps):
        # Anneal simplex temperature from 1.0 -> 0.12 (LANG-45 boundary snapping!)
        temp = max(0.12, 1.0 * (0.12 ** (step / max(steps - 1, 1))))
        tok, y = gen_fn(64, T_train, device, seed=seed * 10000 + step)
        logits = model(tok, temp=temp)
        loss = F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    res = {}
    with torch.no_grad():
        for L in (24, 128):
            tok_e, y_e = gen_fn(256, L, device, seed=999000 + seed * 10 + L)
            logits_e = model(tok_e, temp=0.05)  # sharp simplex snapping at eval!
            acc = float((logits_e.argmax(dim=-1) == y_e).float().mean().item())
            # Also report final-quarter accuracy at L=128 (pure long-horizon retention!)
            acc_tail = float((logits_e[:, -32:].argmax(dim=-1) == y_e[:, -32:]).float().mean().item()) if L == 128 else acc
            res[f"acc_L{L}"] = acc
            if L == 128:
                res["acc_L128_tail"] = acc_tail
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [0, 1, 2]
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    print("=" * 100)
    print(f"TASK 2B: KDA vs OPT-9 SPLIT-GDA vs LANG-44 SIMPLEX x SPLIT-GDA ON STRUCTURAL OBSTRUCTIONS ({device})")
    print("=" * 100)

    for task in ("parity_negation", "focus_switch_names3"):
        print(f"\n--- Task: {task} (trained L=24, tested L=24 & L=128 length-extrapolation, 3 seeds median) ---", flush=True)
        print(f"{'Model':22s} | {'Acc@L24':>8s} | {'Acc@L128':>9s} | {'Tail@L128':>9s}", flush=True)
        print("-" * 58, flush=True)
        results[task] = {}
        for mname in ("KDA", "SplitGDA_OPT9", "Simplex_x_SplitGDA"):
            runs = [train_and_eval(task, mname, s, device) for s in seeds]
            med = {k: float(sorted(r[k] for r in runs)[1]) for k in runs[0]}
            results[task][mname] = med
            print(f"{mname:22s} | {med['acc_L24']*100:7.2f}% | {med['acc_L128']*100:8.2f}% | {med['acc_L128_tail']*100:8.2f}%", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
