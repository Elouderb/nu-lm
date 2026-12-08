"""Phase 0 verification & benchmark suite for RON operators and Construction A.

Runs:
1. Exact Construction A mathematical identity checks & float64 torch.autograd.gradcheck.
2. Matched-BPW operator approximation benchmarks across 4 controlled targets:
   - Low-rank linear (rank 16)
   - Full-rank power-law spectrum (sigma_k ~ k^-0.5)
   - Identity-perturbed residual target (I + 0.3 * W_powerlaw)
   - Nonlinear SwiGLU-like target
3. Effective rank, bit accounting (raw & total BPW), and forward/backward throughput.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repo root is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ron import (
    DenseLinear,
    KroneckerBinaryLinear,
    LearnedComposeBinaryLinear,
    LittleBitLinear,
    LowRankLinear,
    MultiFactorBinaryLinear,
    PhiQBinaryLinear,
    ResidualBinaryProductLinear,
    a_q,
    deformed_fold_window,
    m_q,
    moving_identity,
    phi_q,
    phi_q_inv,
    phi_q_inv_log,
    rank_transition,
)


def verify_construction_a() -> None:
    print("=" * 78)
    print("1. CONSTRUCTION A (Phi_q) EXACTNESS & AUTOGRAD VERIFICATION")
    print("=" * 78)

    # 1a. Inversion accuracy across wide s and q in float64
    s_grid = torch.tensor([-500.0, -50.0, -5.0, -0.5, 0.0, 0.5, 1.0, 5.0, 50.0, 500.0], dtype=torch.float64)
    q_grid = torch.tensor([1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1e-4], dtype=torch.float64)
    S, Q = torch.meshgrid(s_grid, q_grid, indexing="ij")
    U = phi_q_inv_log(S, Q)
    # Residual |(1 - q) * exp(u) + q * u - s|
    res = ((1.0 - Q) * torch.exp(U.clamp(max=700.0)) + Q * U - S).abs()
    rel_res = res / S.abs().clamp(min=1.0)
    print(f"  [Halley fp64] max abs residual: {res.max().item():.2e} | max rel residual: {rel_res.max().item():.2e}")
    assert rel_res.max().item() < 1e-12, f"Halley residual too large: {rel_res.max().item()}"

    # 1b. Exact identities from D:/Math/operator_theory
    for q_val in [0.05, 0.25, 0.5, 0.75, 0.95]:
        q = torch.tensor(q_val, dtype=torch.float64)
        two = torch.tensor(2.0, dtype=torch.float64)
        # 2 [r] 2 = 4 on both strips
        assert abs(a_q(two, two, q).item() - 4.0) < 1e-12
        assert abs(m_q(two, two, q).item() - 4.0) < 1e-12
        # Moving identity e_q: A_q(a, e_q) == a
        eq = moving_identity(q)
        a = torch.tensor(3.7, dtype=torch.float64)
        assert abs(a_q(a, eq, q).item() - 3.7) < 1e-12
        # L1 locus: a + b = ab with a = 3, b = 1.5 -> 4.5
        a1, b1 = torch.tensor(3.0, dtype=torch.float64), torch.tensor(1.5, dtype=torch.float64)
        assert abs(a_q(a1, b1, q).item() - 4.5) < 1e-12
        # L2 full locus lower-half witness: (4, 0.5) -> 2
        a2, b2 = torch.tensor(4.0, dtype=torch.float64), torch.tensor(0.5, dtype=torch.float64)
        assert abs(m_q(a2, b2, q).item() - 2.0) < 1e-12
        # Rank transition identity when q_in == q_out
        rt_id = rank_transition(s_grid, q, q)
        assert (rt_id - s_grid).abs().max().item() < 1e-11

    # Rank transition asymptotic slopes
    q1 = torch.tensor(0.7, dtype=torch.float64)
    q2 = torch.tensor(0.2, dtype=torch.float64)
    s_far = torch.tensor([-200.0, 20000.0], dtype=torch.float64, requires_grad=True)
    y_far = rank_transition(s_far, q1, q2)
    slopes = torch.autograd.grad(y_far.sum(), s_far)[0]
    exp_neg = (q2 / q1).item()
    exp_pos = ((1.0 - q2) / (1.0 - q1)).item()
    print(
        f"  [RankTransition slopes] neg={slopes[0].item():.6f} (exact {exp_neg:.6f}) | "
        f"pos={slopes[1].item():.6f} (exact {exp_pos:.6f})"
    )
    assert abs(slopes[0].item() - exp_neg) < 1e-5
    assert abs(slopes[1].item() - exp_pos) < 1e-3

    # 1c. Exact torch.autograd.gradcheck in float64
    s_tc = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    q_tc = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float64, requires_grad=True)
    q2_tc = torch.tensor([0.7, 0.4, 0.25], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(phi_q_inv_log, (s_tc, q_tc), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradcheck(phi_q_inv, (s_tc, q_tc), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradcheck(rank_transition, (s_tc, q_tc, q2_tc), eps=1e-6, atol=1e-5)

    a_tc = torch.rand(4, 3, dtype=torch.float64).add(0.5).requires_grad_(True)
    b_tc = torch.rand(4, 3, dtype=torch.float64).add(0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(a_q, (a_tc, b_tc, q_tc), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradcheck(m_q, (a_tc, b_tc, q_tc), eps=1e-6, atol=1e-5)

    x_win = torch.rand(2, 12, 3, dtype=torch.float64).add(0.5).requires_grad_(True)
    w_win = torch.randn(3, 1, 8, dtype=torch.float64).mul(0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(deformed_fold_window, (x_win, w_win, q_tc), eps=1e-6, atol=1e-5)
    print("  [PASS] All Construction A identities + float64 gradchecks passed!\n")


def effective_rank(mat: torch.Tensor) -> float:
    """Roy & Vetterli spectral entropy effective rank."""
    s = torch.linalg.svdvals(mat.float())
    s = s[s > 1e-12]
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


def make_targets(dim: int, device: torch.device, seed: int = 123) -> Dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    g = torch.Generator(device=device).manual_seed(seed)

    # 1. Low-rank linear (rank 16)
    u_lr = torch.randn(dim, 16, generator=g, device=device) / math.sqrt(16)
    v_lr = torch.randn(16, dim, generator=g, device=device) / math.sqrt(dim)
    W_lr = u_lr @ v_lr

    # 2. Full-rank power-law spectrum (sigma_k ~ k^-0.5)
    A_raw = torch.randn(dim, dim, generator=g, device=device)
    U, _, Vh = torch.linalg.svd(A_raw, full_matrices=False)
    sigmas = torch.arange(1, dim + 1, device=device, dtype=torch.float32).pow(-0.5)
    sigmas = sigmas * (math.sqrt(dim) / sigmas.norm())
    W_pow = (U * sigmas) @ Vh

    # 3. Identity-perturbed residual target (I + 0.3 * W_pow)
    W_res = torch.eye(dim, device=device) + 0.3 * W_pow

    # 4. Nonlinear SwiGLU-like target (hidden = dim)
    W1 = torch.randn(dim, dim, generator=g, device=device) / math.sqrt(dim)
    W2 = torch.randn(dim, dim, generator=g, device=device) / math.sqrt(dim)
    W3 = torch.randn(dim, dim, generator=g, device=device) / math.sqrt(dim)

    return {
        "low_rank_16": lambda x: F.linear(x, W_lr),
        "powerlaw_full": lambda x: F.linear(x, W_pow),
        "id_residual": lambda x: F.linear(x, W_res),
        "swiglu_nonlin": lambda x: F.linear(F.silu(F.linear(x, W1)) * F.linear(x, W2), W3),
    }


def build_zoo(dim: int, target_bpw: float = 0.25) -> Dict[str, Callable[[], nn.Module]]:
    """Build operators matched around target_bpw (~0.25 raw BPW for binary ops)."""
    # For square d x d, 2-factor LittleBit has raw BPW = 2r / d -> r = target_bpw * d / 2
    r_lb = max(4, int(round(target_bpw * dim / 2)))
    r_half = max(2, r_lb // 2)
    r_quarter = max(2, r_lb // 4)
    r_eighth = max(2, r_lb // 8)
    # Kronecker 2-factor: each term costs 2 * d binary bits -> S terms = 2S / d BPW
    # With 2 layers, total binary bits = 4 * S * d -> S = target_bpw * d / 4
    s_kron = max(2, int(round(target_bpw * dim / 4)))
    # Multi-factor / PhiQ with 2 latent r x r factors: 2*d*r + 2*r^2 ~= target_bpw * d^2
    r_multi = max(4, int(round((-dim + math.sqrt(dim * dim + 2 * target_bpw * dim * dim)) / 2)))
    # Low-rank FP16 control matched to total deployed bits (~target_bpw / 16)
    r_fp_matched = max(1, int(round(target_bpw * dim / 32)))

    return {
        "Dense_FP": lambda: DenseLinear(dim, dim),
        f"LowRank_FP(r={r_fp_matched})": lambda: LowRankLinear(dim, dim, rank=r_fp_matched),
        f"LittleBit(r={r_lb})": lambda: LittleBitLinear(dim, dim, rank=r_lb),
        f"MultiFact(r={r_multi},k=2)": lambda: MultiFactorBinaryLinear(dim, dim, rank=r_multi, num_latent_factors=2),
        f"ResBin_4x{r_quarter}": lambda: ResidualBinaryProductLinear(dim, dim, num_stages=4, stage_rank=r_quarter, include_identity=True),
        f"ResBinNoId_4x{r_quarter}": lambda: ResidualBinaryProductLinear(dim, dim, num_stages=4, stage_rank=r_quarter, include_identity=False),
        f"ResBin_8x{r_eighth}": lambda: ResidualBinaryProductLinear(dim, dim, num_stages=8, stage_rank=r_eighth, include_identity=True),
        f"Kron2L(S={s_kron})": lambda: KroneckerBinaryLinear(dim, dim, num_terms=s_kron, num_layers=2),
        f"Compose_AB(r={r_half})": lambda: LearnedComposeBinaryLinear(dim, rank_per_op=r_half, use_diagonal_gate=False),
        f"Compose_ADB(r={r_half})": lambda: LearnedComposeBinaryLinear(dim, rank_per_op=r_half, use_diagonal_gate=True),
        f"PhiQ_Bin(r={r_multi},k=2)": lambda: PhiQBinaryLinear(dim, dim, rank=r_multi, num_latent_stages=2),
    }


def fit_operator(
    op: nn.Module,
    target_fn: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[float, float]:
    """Train op to approximate target_fn on N(0, I) inputs; return (rel_l2_err, vec_per_sec)."""
    op.to(device)
    opt = torch.optim.AdamW(op.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    torch.manual_seed(0)
    t0 = time.perf_counter()
    for _ in range(steps):
        x = torch.randn(batch_size, dim, device=device)
        with torch.no_grad():
            y_true = target_fn(x)
        y_pred = op(x)
        loss = F.mse_loss(y_pred, y_true)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(op.parameters(), 2.0)
        opt.step()
        sched.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    vec_per_sec = (steps * batch_size) / max(elapsed, 1e-6)

    # Evaluate on held-out probe batch
    op.eval()
    with torch.no_grad():
        g_eval = torch.Generator(device=device).manual_seed(9999)
        x_eval = torch.randn(1024, dim, generator=g_eval, device=device)
        y_true = target_fn(x_eval)
        y_pred = op(x_eval)
        rel_err = (y_pred - y_true).norm() / y_true.norm().clamp(min=1e-8)

    return float(rel_err.item()), vec_per_sec


def main() -> None:
    parser = argparse.ArgumentParser(description="RON Phase 0 operator verification & benchmarks")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--bpw", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device} | dim={args.dim} | target_raw_bpw={args.bpw} | steps={args.steps}\n")

    verify_construction_a()

    targets = make_targets(args.dim, device)
    zoo = build_zoo(args.dim, target_bpw=args.bpw)

    print("=" * 112)
    print("2. PHASE 0 MATCHED-BPW OPERATOR APPROXIMATION BENCHMARK (Relative L2 Error, lower is better)")
    print("=" * 112)
    header = (
        f"{'Operator':<24} | {'rawBPW':>6} | {'totBPW':>6} | {'Params':>7} | "
        f"{'low_rk':>7} | {'powlaw':>7} | {'id_res':>7} | {'swiglu':>7} | {'effRk':>5} | {'kVec/s':>7}"
    )
    print(header)
    print("-" * len(header))

    for name, ctor in zoo.items():
        sample = ctor()
        bits = sample.deployed_bits(scale_bits=16)
        params = sample.trainable_params()

        errs = {}
        speeds = []
        eff_rk_pow = 0.0
        for tname, tfn in targets.items():
            torch.manual_seed(42)
            op = ctor()
            # Dense/LowRank prefer slightly gentler LR than binary shadow weights
            lr = args.lr * 0.3 if "FP" in name else args.lr
            err, vps = fit_operator(op, tfn, args.dim, args.steps, args.batch, lr, device)
            errs[tname] = err
            speeds.append(vps)
            if tname == "powerlaw_full":
                if isinstance(op, PhiQBinaryLinear):
                    eff_rk_pow = float("nan")
                else:
                    eff_rk_pow = effective_rank(op.materialize_linear())

        avg_kvps = (sum(speeds) / len(speeds)) / 1000.0
        rk_str = f"{eff_rk_pow:5.1f}" if not math.isnan(eff_rk_pow) else "  n/a"
        print(
            f"{name:<24} | {bits['bpw_raw']:6.3f} | {bits['bpw_total']:6.3f} | {params:7d} | "
            f"{errs['low_rank_16']:7.4f} | {errs['powerlaw_full']:7.4f} | "
            f"{errs['id_residual']:7.4f} | {errs['swiglu_nonlin']:7.4f} | {rk_str} | {avg_kvps:7.1f}"
        )


if __name__ == "__main__":
    main()
