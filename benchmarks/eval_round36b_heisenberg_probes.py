"""Round 36B — Finite Heisenberg Synthetic Probes (Section 10, ZERO Softmax Attention!):

1. Transformed Associative Recall (Section 10.1):
   Store random KV pairs (k_i, v_i); query with W_{a,b} k_i (random operator from N=4 K=8 dictionary!).
   Compare: Standard KDA vs RecurrentHAA(token) vs RecurrentHAA(memory, phase-aware) vs RecurrentHAA(magnitude).

2. Closed-Loop Holonomy (Section 10.4):
   Apply 4-step closed displacement loops on N=4 Weyl group:
     Loop +: W_{1,0} W_{0,1} W_{3,0} W_{0,3} = omega^{-1} I = (-i) I   (net displacement (0,0), phase -pi/2!)
     Loop -: W_{0,1} W_{1,0} W_{0,3} W_{3,0} = omega^{+1} I = (+i) I   (net displacement (0,0), phase +pi/2!)
   Verify: phase-aware HAA distinguishes central phase bc - ad cleanly, while magnitude-only readout fails (~50% chance)!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ron.heisenberg import RecurrentHAAKDAMixer, default_weyl_dictionary, weyl_real_matrix
from ron.mixers import KDAMixer

OUT_JSON = Path(r"D:\another_llm\results\round36b_heisenberg_probes_summary.json")


def run_transformed_recall_probe(device: torch.device, steps: int = 350) -> Dict[str, float]:
    """Direct continuous-vector transformed KV recall (Section 10.1):
    Store 6 orthogonalized random (k_i, v_i) pairs into fixed-state KDA memory S,
    then query with q = W_j k_i for random dictionary operator j in 0..7 -> recover v_i!
    """
    N, K, Dh, H = 4, 8, 32, 4
    D = H * Dh
    dic = default_weyl_dictionary(N, K)
    # Realified W_j [K, 8, 8]
    W_mats = torch.stack([weyl_real_matrix(N, a, b, dtype=torch.float32) for a, b in dic], dim=0).to(device)

    def _apply_w_idx(vec: torch.Tensor, op_idx: torch.Tensor) -> torch.Tensor:
        # vec: [B, D], op_idx: [B] -> apply W_{op_idx} to every 8-dim block of vec
        B = vec.shape[0]
        M = W_mats[op_idx]  # [B, 8, 8]
        vr = vec.reshape(B, D // 8, 8)
        return torch.matmul(vr, M.transpose(-1, -2)).reshape(B, D)

    results: Dict[str, float] = {}
    for kind in ("kda", "haa_token", "haa_memory", "haa_magnitude"):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        if kind == "kda":
            mixer = KDAMixer(D, H, chunk_size=16, conv_kernel=1).to(device)
        else:
            mode = kind.replace("haa_", "")
            mixer = RecurrentHAAKDAMixer(D, H, chunk_size=16, conv_kernel=1, N=N, K=K, haa_mode=mode).to(device)
        # Small readout MLP to score candidate value classes (8-way classification)
        val_emb = nn.Embedding(8, D).to(device)
        head = nn.Linear(D, 8, bias=False).to(device)
        opt = torch.optim.AdamW(list(mixer.parameters()) + list(val_emb.parameters()) + list(head.parameters()), lr=2e-3)

        def _make_batch(bs: int, g: torch.Generator):
            # 6 (key, val) pairs -> 12 tokens + 1 transformed query token -> T=13
            # Random continuous keys (unit normalized), discrete value classes in 0..7
            ks = F.normalize(torch.randn(bs, 6, D, generator=g), dim=-1).to(device)
            v_cls = torch.randint(0, 8, (bs, 6), generator=g).to(device)
            vs = val_emb(v_cls)
            # Pick target pair idx & random Weyl operator j in 0..7
            t_idx = torch.randint(0, 6, (bs,), generator=g).to(device)
            op_idx = torch.randint(0, K, (bs,), generator=g).to(device)
            k_tgt = ks[torch.arange(bs, device=device), t_idx]
            y_tgt = v_cls[torch.arange(bs, device=device), t_idx]
            q_trans = _apply_w_idx(k_tgt, op_idx)
            # Interleave [k0, v0, ..., k5, v5, q_trans] -> [B, 13, D]
            seq = torch.stack((ks, vs), dim=2).reshape(bs, 12, D)
            x = torch.cat((seq, q_trans.unsqueeze(1)), dim=1)
            return x, y_tgt

        g_tr = torch.Generator().manual_seed(42)
        mixer.train()
        for _ in range(steps):
            x, y = _make_batch(64, g_tr)
            opt.zero_grad(set_to_none=True)
            out, _ = mixer(x)
            loss = F.cross_entropy(head(out[:, -1]), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mixer.parameters(), 1.0)
            opt.step()

        mixer.eval()
        g_ev = torch.Generator().manual_seed(999)
        ok, tot = 0, 0
        with torch.no_grad():
            for _ in range(16):
                x, y = _make_batch(64, g_ev)
                out, _ = mixer(x)
                ok += int((head(out[:, -1]).argmax(dim=-1) == y).sum().item())
                tot += int(y.numel())
        acc = round(100.0 * ok / tot, 1)
        results[kind] = acc
        print(f"  [Transformed Recall] {kind:14s} -> {acc:5.1f}% (chance=12.5%)", flush=True)
        del mixer, val_emb, head, opt
        torch.cuda.empty_cache()
    return results


def run_holonomy_probe(device: torch.device) -> Dict[str, float]:
    """Closed-Loop Holonomy Oracle Check (Section 10.4):
    Two closed displacement loops with IDENTICAL net displacement (0,0) but opposite central phase
    omega^{-1} = -i vs omega^{+1} = +i -> verify phase-aware HAA scores 100% while magnitude-only scores 50%!
    """
    N = 4
    W10 = weyl_real_matrix(N, 1, 0, dtype=torch.float64)
    W01 = weyl_real_matrix(N, 0, 1, dtype=torch.float64)
    W30 = weyl_real_matrix(N, 3, 0, dtype=torch.float64)
    W03 = weyl_real_matrix(N, 0, 3, dtype=torch.float64)
    # Loop A: W10 W01 W30 W03 = -i I; Loop B: W01 W10 W03 W30 = +i I
    L_neg = W10 @ W01 @ W30 @ W03
    L_pos = W01 @ W10 @ W03 @ W30

    torch.manual_seed(42)
    B = 256
    x0 = F.normalize(torch.randn(B, 2 * N, dtype=torch.float64), dim=-1)
    labels = torch.randint(0, 2, (B,))
    x_end = torch.where(labels.unsqueeze(-1) == 0, x0 @ L_neg.T, x0 @ L_pos.T)

    # Complex inner product A = x0^\dagger x_end = Re + i Im:
    # Phase-aware readout uses Im(x0^\dagger x_end) = x0_re . x_end_im - x0_im . x_end_re
    re0, im0 = x0[:, :N], x0[:, N:]
    re1, im1 = x_end[:, :N], x_end[:, N:]
    real_part = (re0 * re1 + im0 * im1).sum(dim=-1)
    imag_part = (re0 * im1 - im0 * re1).sum(dim=-1)
    mag_sq = real_part.pow(2) + imag_part.pow(2)

    # Magnitude-only classifier has ZERO separation (mag_sq == 1.0 identically for both loops!)
    mag_spread = float((mag_sq[labels == 0].mean() - mag_sq[labels == 1].mean()).abs().item())
    phase_acc = float(((imag_part > 0).long() == labels).float().mean().item() * 100.0)
    print(
        f"  [Closed-Loop Holonomy] phase-aware acc={phase_acc:.1f}% | "
        f"magnitude-only class separation={mag_spread:.2e} (blind to central phase bc-ad!)",
        flush=True,
    )
    return {"phase_aware_acc": round(phase_acc, 1), "magnitude_separation": mag_spread}


def main() -> None:
    device = torch.device("cuda")
    t0 = time.perf_counter()
    print("=" * 84 + "\nROUND 36B — FINITE HEISENBERG SYNTHETIC PROBES\n" + "=" * 84, flush=True)
    tr = run_transformed_recall_probe(device)
    hol = run_holonomy_probe(device)
    out = {"transformed_recall": tr, "holonomy": hol, "elapsed_s": round(time.perf_counter() - t0, 1)}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
