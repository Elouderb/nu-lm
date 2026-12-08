"""Post-mortem on trained Reversible Phi_q Logic Gate checkpoints.

Reports:
  1. Exact learned Construction A `q` values per block & reversible tick
     (answers whether the network stays near Product q=1, moves toward
     Lukasiewicz q->0, or uses intermediate Construction A q).
  2. Evolved discrete Boolean gate histogram (for 2-input 16 gates and
     3-input triadic gates: identity/0, constant 1, AND/OR/XOR/NAND/NOR,
     Fredkin/CSWAP, Toffoli/CCNOT, Majority, active-bit density).
  3. Claude's Derrida / damage-spreading criticality test across the D=4
     reversible ticks (flip/nudge 1 bit -> measure perturbation growth ratio
     per tick: <1 frozen, ~1 critical edge-of-chaos, >1 chaotic).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from generate import load_checkpoint
from ron.logic_gates import ReversiblePhiQLogicFFN

GATE_NAMES_2 = [
    "0", "NOR", "~a&b", "~a", "a&~b", "~b", "XOR", "NAND",
    "AND", "XNOR", "b", "~a|b", "a", "a|~b", "OR", "1",
]


def classify_triadic(bits8: int) -> str:
    """Label notable 3-input Boolean gates (bit index = 4*c + 2*a + b)."""
    if bits8 == 0x00:
        return "0 (identity-XOR)"
    if bits8 == 0xFF:
        return "1 (NOT-XOR)"
    # Check if independent of c (reduces to 2-input gate on a,b)
    lo = bits8 & 0xF
    hi = (bits8 >> 4) & 0xF
    if lo == hi:
        return f"2-in:{GATE_NAMES_2[lo]}"
    # Famous triadic gates (with bit order c*4 + a*2 + b):
    # a = 0b1100_1100 (0xCC), b = 0b1010_1010 (0xAA), c = 0b1111_0000 (0xF0)
    if bits8 in (0xAC, 0xCA):
        return "Fredkin/MUX (c?b:a)"
    if bits8 in (0x6C, 0x6A, 0x9C, 0x9A):
        return "Toffoli (a XOR (b&c))"
    if bits8 == 0xE8:
        return "Majority/Muller"
    if bits8 == 0x17:
        return "Anti-Majority"
    if bits8 == 0x96:
        return "3-XOR (parity)"
    if bits8 == 0x69:
        return "3-XNOR"
    return "general-3in"


@torch.no_grad()
def derrida_test(ffn: ReversiblePhiQLogicFFN, device: torch.device, delta: float = 0.25, n_trials: int = 32) -> list[float]:
    """Perturb 1 wire in (u, v) and track L1 perturbation ratio across the D reversible ticks."""
    half = ffn.width // 2
    # Start from realistic mid-range activations in [0.1, 0.9]
    u0 = torch.rand(n_trials, half, device=device) * 0.8 + 0.1
    v0 = torch.rand(n_trials, half, device=device) * 0.8 + 0.1
    u1, v1 = u0.clone(), v0.clone()
    # Perturb 1 random wire per trial in v0
    idx = torch.randint(0, half, (n_trials,), device=device)
    v1[torch.arange(n_trials, device=device), idx] = (v1[torch.arange(n_trials, device=device), idx] + delta).clamp(0.05, 0.95)
    # Also test discrete bit-flip mode!
    d_prev = float((u1 - u0).abs().sum(dim=-1).mean().item() + (v1 - v0).abs().sum(dim=-1).mean().item())
    ratios = []
    for layer in ffn.logic_layers:
        u0, v0 = layer(u0, v0)
        u1, v1 = layer(u1, v1)
        d_cur = float((u1 - u0).abs().sum(dim=-1).mean().item() + (v1 - v0).abs().sum(dim=-1).mean().item())
        ratios.append(d_cur / max(d_prev, 1e-8))
        d_prev = d_cur
    return ratios


@torch.no_grad()
def derrida_discrete_test(ffn: ReversiblePhiQLogicFFN, device: torch.device, n_trials: int = 64) -> list[float]:
    """Exact discrete 1-bit flip Hamming-distance growth across the D reversible ticks."""
    half = ffn.width // 2
    u0 = torch.randint(0, 2, (n_trials, half), device=device).float()
    v0 = torch.randint(0, 2, (n_trials, half), device=device).float()
    u1, v1 = u0.clone(), v0.clone()
    idx = torch.randint(0, half, (n_trials,), device=device)
    v1[torch.arange(n_trials, device=device), idx] = 1.0 - v1[torch.arange(n_trials, device=device), idx]
    d_prev = 1.0
    ratios = []
    for layer in ffn.logic_layers:
        u0, v0 = layer(u0, v0)
        u1, v1 = layer(u1, v1)
        d_cur = float(((u1 - u0).abs() > 0.5).float().sum(dim=-1).mean().item() + ((v1 - v0).abs() > 0.5).float().sum(dim=-1).mean().item())
        ratios.append(d_cur / max(d_prev, 1e-8))
        d_prev = d_cur
    return ratios


def inspect_ckpt(path: Path, device: torch.device) -> None:
    if not path.exists():
        print(f"[skip] Missing {path}")
        return
    model, ckpt = load_checkpoint(path, device)
    print("\n" + "=" * 84)
    print(f"CHECKPOINT: {path.name} | step={ckpt.get('step')} | val_ce={ckpt.get('val_ce', 0):.4f} (PPL {ckpt.get('val_ppl', 0):.1f})")
    print("=" * 84)

    all_qs = []
    gate_counts: Counter = Counter()
    total_gates = 0
    active_bits = 0
    total_bits = 0
    soft_ratios_all = []
    disc_ratios_all = []

    for bi, blk in enumerate(model.blocks):
        ffn = blk.ffn
        if not isinstance(ffn, ReversiblePhiQLogicFFN):
            continue
        qs = ffn.learned_q_values()
        all_qs.extend(qs)
        soft_ratios_all.append(derrida_test(ffn, device))
        disc_ratios_all.append(derrida_discrete_test(ffn, device))

        for layer in ffn.logic_layers:
            bits = (layer.tt_logits.detach() > 0.0).int().cpu().numpy()  # [half, 4 or 8]
            active_bits += int(bits.sum())
            total_bits += int(bits.size)
            total_gates += bits.shape[0]
            if bits.shape[1] == 4:
                codes = bits[:, 0] + 2 * bits[:, 1] + 4 * bits[:, 2] + 8 * bits[:, 3]
                for c in codes:
                    gate_counts[GATE_NAMES_2[int(c)]] += 1
            else:
                weights = np.array([1, 2, 4, 8, 16, 32, 64, 128])
                codes = (bits * weights).sum(axis=1)
                for c in codes:
                    gate_counts[classify_triadic(int(c))] += 1

    if not all_qs:
        print("  (Not a ReversiblePhiQLogicFFN model)")
        return

    print(f"  Learned Construction A q (init=0.75): mean={np.mean(all_qs):.4f} | min={np.min(all_qs):.4f} | max={np.max(all_qs):.4f} | std={np.std(all_qs):.4f}")
    print(f"  Discrete truth-table 1-bit density  : {100.0 * active_bits / total_bits:.2f}% ({active_bits:,} / {total_bits:,} bits active)")
    print("  Top evolved discrete Boolean gates  :")
    for name, cnt in gate_counts.most_common(8):
        print(f"    - {name:<22}: {cnt:6d} ({100.0 * cnt / total_gates:5.2f}%)")

    sr = np.mean(soft_ratios_all, axis=0)
    dr = np.mean(disc_ratios_all, axis=0)
    print(f"  Derrida ratio/tick (soft nudge 0.25): {[round(float(r), 3) for r in sr]}  (mean={float(np.mean(sr)):.3f}; ~1.0 = critical)")
    print(f"  Derrida ratio/tick (1-bit flip)     : {[round(float(r), 3) for r in dr]}  (mean={float(np.mean(dr)):.3f}; ~1.0 = critical)")


def main() -> None:
    import sys

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\another_llm\checkpoints\round15_logic")
    for p in sorted(ckpt_dir.glob("*.pt")):
        if p.name.endswith("_latest.pt"):
            continue
        inspect_ckpt(p, dev)


if __name__ == "__main__":
    main()
