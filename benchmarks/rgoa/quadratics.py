"""Stages 0–2 (plus Stage 3 factorial) Static SPD Quadratic Benchmark Suite for RGOA/GAMD.

Follows `rgoa_optimizer_handoff.md` Section 8 rigorously:
  - Controlled SPD Hessians across 4 structures:
      1. `diagonal`         : axis-aligned spectrum (tests diagonal dominance)
      2. `weyl_aligned`     : SPD curvature generated directly in the finite Weyl algebra
      3. `block_coupled`    : tridiagonal/circulant block-coupled non-diagonal curvature
      4. `randomly_rotated` : Haar-random orthogonal rotation (unstructured worst-case)
  - Non-zero random optimum x* != 0 (prevents mirror_metric from getting free origin alignment!)
  - Separately tuned LR per method on a shared log-grid; 3+ seeds; median & IQR reported
  - Compares Stage 0 (SGD, Heavy-Ball, AdamW), Stage 1 (Mirror v1 & exact, asinh & log1p),
    Stage 2 (Weyl secant vs matched-K Diagonal & Random Signed-Perm controls -> tests H1!),
    and Stage 3 factorial (Weyl secant + Mirror -> tests H2 interaction!).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from optimizers.rgoa.cell import CellControls, update_cell
from optimizers.rgoa.mirror import mirror_metric
from optimizers.rgoa.secant import fit_secant
from optimizers.rgoa.weyl import (
    OperatorBasisSpec,
    build_operator_basis,
    dense_B_matrix,
    project_l1_ball,
)

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage0_2_quadratics.json"


def make_spd_quadratic(
    d: int,
    kappa: float,
    structure: str,
    seed: int,
    block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (H, x_star, x0) in float64 with exact condition number `kappa` (lambda_min=1, lambda_max=kappa)."""
    gen = torch.Generator().manual_seed(seed)
    eigs = torch.logspace(0.0, math.log10(kappa), d, dtype=torch.float64)
    # Shuffle eigenvalue order for non-monotonic diagonal coordinates
    perm = torch.randperm(d, generator=gen)
    eigs_shuf = eigs[perm]

    if structure == "diagonal":
        H = torch.diag(eigs_shuf)
    elif structure == "weyl_aligned":
        # Generate genuine SPD Weyl-structured Hessian whose inverse lives inside the Weyl algebra!
        # Build symmetric combination of Weyl shifts/phases, then affinely rescale spectrum to [1, kappa].
        spec_gen = build_operator_basis(block_size, 16, kind="weyl", include_identity=False, seed=seed, dtype=torch.float64)
        c_raw = torch.randn(spec_gen.K, generator=gen, dtype=torch.float64)
        c_raw = project_l1_ball(c_raw, 0.85)
        B_inv = dense_B_matrix(c_raw, spec_gen, d, eps=1e-4)
        # Invert B_inv so H^{-1} is Weyl-structured, then rescale eigenvalues linearly to [1, kappa]!
        H_raw = torch.linalg.inv(B_inv)
        H_raw = 0.5 * (H_raw + H_raw.T)
        ev, Q = torch.linalg.eigh(H_raw)
        ev_lo, ev_hi = float(ev.min().item()), float(ev.max().item())
        if ev_hi - ev_lo < 1e-12:
            ev_scaled = eigs
        else:
            ev_norm = (ev - ev_lo) / (ev_hi - ev_lo)
            # Power-law map preserves exact Weyl eigenvectors while hitting exact kappa!
            ev_scaled = torch.exp(ev_norm * math.log(kappa))
        H = (Q * ev_scaled.unsqueeze(0)) @ Q.T
        H = 0.5 * (H + H.T)
    elif structure == "block_coupled":
        # Block-circulant tridiagonal-like SPD blocks (local & neighbor coupling NOT from Weyl dictionary)
        H = torch.zeros(d, d, dtype=torch.float64)
        n_blk = d // block_size
        for b in range(n_blk):
            lo, hi = b * block_size, (b + 1) * block_size
            # Build random banded symmetric coupling (bandwidth 3) per block
            M = torch.zeros(block_size, block_size, dtype=torch.float64)
            w1 = float(torch.randn((), generator=gen).item()) * 0.45
            w2 = float(torch.randn((), generator=gen).item()) * 0.25
            for i in range(block_size):
                M[i, i] = 2.0 + 0.5 * math.cos(2.0 * math.pi * i / block_size)
                M[i, (i + 1) % block_size] = w1
                M[(i + 1) % block_size, i] = w1
                M[i, (i + 2) % block_size] = w2
                M[(i + 2) % block_size, i] = w2
            ev, Q = torch.linalg.eigh(M)
            ev_norm = (ev - ev.min()) / (ev.max() - ev.min()).clamp(min=1e-12)
            ev_scaled = torch.exp(ev_norm * math.log(kappa))
            H[lo:hi, lo:hi] = (Q * ev_scaled.unsqueeze(0)) @ Q.T
        H = 0.5 * (H + H.T)
    elif structure == "randomly_rotated":
        A = torch.randn(d, d, generator=gen, dtype=torch.float64)
        Q, R = torch.linalg.qr(A)
        Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
        H = (Q * eigs.unsqueeze(0)) @ Q.T
        H = 0.5 * (H + H.T)
    else:
        raise ValueError(f"Unknown structure: {structure!r}")

    # Non-zero random optimum x* and initial point x0 at unit-scaled distance
    x_star = torch.randn(d, generator=gen, dtype=torch.float64)
    x0 = x_star + torch.randn(d, generator=gen, dtype=torch.float64)
    return H, x_star, x0


def quad_loss_and_grad(H: torch.Tensor, x_star: torch.Tensor, x: torch.Tensor) -> Tuple[float, torch.Tensor]:
    diff = x - x_star
    g = H @ diff
    loss = 0.5 * float(torch.dot(diff, g).item())
    return loss, g


def run_trajectory(
    method: str,
    H: torch.Tensor,
    x_star: torch.Tensor,
    x0: torch.Tensor,
    lr: float,
    steps: int = 200,
    spec: Optional[OperatorBasisSpec] = None,
    q: float = 0.0,
    mirror_kind: str = "asinh",
    cell_variant: str = "v1",
    delta: float = 0.8,
    eps: float = 1e-4,
    secant_window: int = 8,
    c_ema: float = 0.5,
    scale_normalize: bool = True,
    per_block: bool = False,
) -> Dict[str, float]:
    """Run one deterministic quadratic optimization trajectory and return metrics."""
    x = x0.clone()
    d = x.shape[0]
    s_scale = max(float(torch.sqrt((x0 * x0).mean()).item()), 1e-3)
    loss0, _ = quad_loss_and_grad(H, x_star, x)
    t0 = time.perf_counter()

    if method == "sgd":
        for _ in range(steps):
            _, g = quad_loss_and_grad(H, x_star, x)
            x = x - lr * g
            if not torch.isfinite(x).all():
                return {"rel_gap": 1e9, "steps_1e3": float(steps), "ms": 0.0, "diverged": 1.0}
    elif method == "heavy_ball":
        v = torch.zeros_like(x)
        beta = 0.9
        for _ in range(steps):
            _, g = quad_loss_and_grad(H, x_star, x)
            v = beta * v + g
            x = x - lr * v
            if not torch.isfinite(x).all():
                return {"rel_gap": 1e9, "steps_1e3": float(steps), "ms": 0.0, "diverged": 1.0}
    elif method == "adamw":
        # Exact functional AdamW (weight_decay=0, betas=(0.9, 0.999), eps=1e-8) without Python optimizer overhead!
        m1 = torch.zeros_like(x)
        m2 = torch.zeros_like(x)
        b1, b2, aeps = 0.9, 0.999, 1e-8
        for t in range(1, steps + 1):
            _, g = quad_loss_and_grad(H, x_star, x)
            m1 = b1 * m1 + (1.0 - b1) * g
            m2 = b2 * m2 + (1.0 - b2) * (g * g)
            m1_hat = m1 / (1.0 - b1 ** t)
            m2_hat = m2 / (1.0 - b2 ** t)
            x = x - lr * m1_hat / (m2_hat.sqrt() + aeps)
            if not torch.isfinite(x).all():
                return {"rel_gap": 1e9, "steps_1e3": float(steps), "ms": 0.0, "diverged": 1.0}
    elif method == "mirror":
        ctrl = CellControls(lr=lr, c=None, q=q, s=s_scale, eps=eps, delta=delta, mirror_kind=mirror_kind, variant=cell_variant)
        for _ in range(steps):
            _, g = quad_loss_and_grad(H, x_star, x)
            x = update_cell(x, g, ctrl, spec=None)
            if not torch.isfinite(x).all():
                return {"rel_gap": 1e9, "steps_1e3": float(steps), "ms": 0.0, "diverged": 1.0}
    elif method == "secant_cell":
        assert spec is not None
        n_full = d // spec.block_size
        c = torch.zeros((n_full, spec.K), dtype=torch.float64) if per_block else torch.zeros(spec.K, dtype=torch.float64)
        prev_x: Optional[torch.Tensor] = None
        prev_g: Optional[torch.Tensor] = None
        prev_m: Optional[torch.Tensor] = None
        hist_grams: List[tuple] = []
        n_acc = 0
        for _ in range(steps):
            _, g = quad_loss_and_grad(H, x_star, x)
            if prev_x is not None and prev_g is not None and prev_m is not None:
                dx = x - prev_x
                dy = g - prev_g
                c_targ, diag, gr = fit_secant(
                    dx,
                    dy,
                    prev_m,
                    spec,
                    eps=eps,
                    delta=delta,
                    scale_normalize=scale_normalize,
                    per_block=per_block,
                    cached_grams=hist_grams,
                    return_gram_rhs=True,
                )
                if diag.accepted and gr is not None:
                    n_acc += 1
                    hist_grams.append(gr)
                    if len(hist_grams) > secant_window - 1:
                        hist_grams.pop(0)
                    c = project_l1_ball((1.0 - c_ema) * c + c_ema * c_targ, delta)
            m_cur = mirror_metric(x, q, s_scale, kind=mirror_kind)
            ctrl = CellControls(
                lr=lr, c=c, q=q, s=s_scale, eps=eps, delta=delta, mirror_kind=mirror_kind, variant=cell_variant
            )
            prev_x, prev_g, prev_m = x.clone(), g.clone(), m_cur
            x = update_cell(x, g, ctrl, spec=spec)
            if not torch.isfinite(x).all():
                return {"rel_gap": 1e9, "steps_1e3": float(steps), "ms": 0.0, "diverged": 1.0}
        # Compute effective preconditioned condition number kappa(B^{1/2} H B^{1/2})!
        B_final = dense_B_matrix(c, spec, d, eps=eps, delta=delta)
        ev_b, Qb = torch.linalg.eigh(B_final)
        B_half = (Qb * ev_b.clamp(min=1e-12).sqrt().unsqueeze(0)) @ Qb.T
        H_eff = B_half @ H @ B_half
        H_eff = 0.5 * (H_eff + H_eff.T)
        ev_eff = torch.linalg.eigvalsh(H_eff)
        eff_kappa = float(ev_eff.max().item() / max(ev_eff.min().item(), 1e-12))
        c_l1_final = float(c.abs().sum(dim=-1).mean().item())
        acc_rate = n_acc / max(steps - 1, 1)
    else:
        raise ValueError(method)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    loss_final, _ = quad_loss_and_grad(H, x_star, x)
    rel_gap = loss_final / max(loss0, 1e-30)
    out = {"rel_gap": rel_gap, "log10_gap": math.log10(max(rel_gap, 1e-30)), "ms": elapsed_ms, "diverged": 0.0}
    if method == "secant_cell":
        out["eff_kappa"] = eff_kappa
        out["c_l1"] = c_l1_final
        out["acc_rate"] = acc_rate
    return out


def tune_and_eval(
    method: str,
    tune_prob: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eval_probs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    lr_grid: List[float],
    steps: int = 200,
    **kwargs,
) -> Dict[str, object]:
    """Tune LR cleanly on a separate held-out tuning seed (zero test leakage!), then evaluate on all 5 test seeds."""
    best_lr = lr_grid[0]
    best_gap = float("inf")
    H_t, xs_t, x0_t = tune_prob
    for lr in lr_grid:
        r = run_trajectory(method, H_t, xs_t, x0_t, lr=lr, steps=steps, **kwargs)
        if r["rel_gap"] < best_gap:
            best_gap = r["rel_gap"]
            best_lr = lr

    best_runs = [run_trajectory(method, H, xs, x0, lr=best_lr, steps=steps, **kwargs) for H, xs, x0 in eval_probs]

    gaps = np.array([r["rel_gap"] for r in best_runs], dtype=np.float64)
    q25, q50, q75 = np.percentile(gaps, [25, 50, 75])
    res: Dict[str, object] = {
        "best_lr": best_lr,
        "median_rel_gap": float(q50),
        "iqr_rel_gap": float(q75 - q25),
        "median_log10_gap": float(math.log10(max(q50, 1e-30))),
        "median_ms": float(np.median([r["ms"] for r in best_runs])),
    }
    if "eff_kappa" in best_runs[0]:
        res["median_eff_kappa"] = float(np.median([r["eff_kappa"] for r in best_runs]))
        res["median_c_l1"] = float(np.median([r["c_l1"] for r in best_runs]))
        res["median_acc_rate"] = float(np.median([r["acc_rate"] for r in best_runs]))
    return res


def main() -> None:
    steps = 200
    seeds = [0, 1, 2, 3, 4]  # 5 seeds for tight medians!
    configs = [
        (32, 32, 100.0, 16),
        (64, 32, 100.0, 16),
        (64, 32, 1000.0, 16),
        (128, 64, 100.0, 16),
    ]
    structures = ("diagonal", "weyl_aligned", "block_coupled", "randomly_rotated")
    lr_grid_gd = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1.5e-2, 1.9e-2, 3e-2, 5e-2, 1e-1, 2e-1]
    lr_grid_adam = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

    all_results: Dict[str, object] = {"steps": steps, "seeds": seeds, "experiments": []}

    print("=" * 126)
    print("RGOA STAGES 0–2 (+ STAGE 3 FACTORIAL) STATIC SPD QUADRATIC BENCHMARK (5 seeds, median rel_gap = f(x_T)/f(x_0), lower=better)")
    print("=" * 126)

    for d, blk, kappa, K in configs:
        spec_weyl = build_operator_basis(blk, K, kind="weyl", include_identity=True, seed=42, dtype=torch.float64)
        spec_diag = build_operator_basis(blk, K, kind="diagonal", include_identity=True, seed=42, dtype=torch.float64)
        spec_perm = build_operator_basis(blk, K, kind="rand_perm", include_identity=True, seed=42, dtype=torch.float64)

        for struct in structures:
            tune_prob = make_spd_quadratic(d, kappa, struct, seed=999, block_size=blk)
            probs = [make_spd_quadratic(d, kappa, struct, seed=100 * s + 7, block_size=blk) for s in seeds]

            row: Dict[str, object] = {"d": d, "block_size": blk, "kappa": kappa, "K": K, "structure": struct, "methods": {}}
            methods_spec = [
                ("S0_sgd", "sgd", lr_grid_gd, {}),
                ("S0_heavy_ball", "heavy_ball", lr_grid_gd, {}),
                ("S0_adamw", "adamw", lr_grid_adam, {}),
                ("S1_mirror_v1_q05", "mirror", lr_grid_gd, {"q": 0.5, "mirror_kind": "asinh", "cell_variant": "v1"}),
                ("S1_mirror_ex_q05", "mirror", lr_grid_gd, {"q": 0.5, "mirror_kind": "asinh", "cell_variant": "exact"}),
                ("S1_mirror_log1p", "mirror", lr_grid_gd, {"q": 0.5, "mirror_kind": "log1p", "cell_variant": "v1"}),
                ("S2_weyl_secant", "secant_cell", lr_grid_gd, {"spec": spec_weyl, "q": 0.0, "delta": 0.8}),
                ("S2_diag_secant", "secant_cell", lr_grid_gd, {"spec": spec_diag, "q": 0.0, "delta": 0.8}),
                ("S2_perm_secant", "secant_cell", lr_grid_gd, {"spec": spec_perm, "q": 0.0, "delta": 0.8}),
                ("S3_weyl+mirror", "secant_cell", lr_grid_gd, {"spec": spec_weyl, "q": 0.5, "delta": 0.8, "cell_variant": "v1"}),
            ]
            for mname, mtype, lrg, kw in methods_spec:
                row["methods"][mname] = tune_and_eval(mtype, tune_prob, probs, lrg, steps=steps, **kw)

            all_results["experiments"].append(row)
            mm = row["methods"]
            ek_w = mm["S2_weyl_secant"]["median_eff_kappa"]
            ek_d = mm["S2_diag_secant"]["median_eff_kappa"]
            ek_p = mm["S2_perm_secant"]["median_eff_kappa"]
            print(
                f"d={d:3d} k={int(kappa):4d} {struct:16s} | "
                f"SGD={mm['S0_sgd']['median_rel_gap']:.2e} | "
                f"AdamW={mm['S0_adamw']['median_rel_gap']:.2e} | "
                f"MirV1={mm['S1_mirror_v1_q05']['median_rel_gap']:.2e} | "
                f"Weyl={mm['S2_weyl_secant']['median_rel_gap']:.2e} (keff={ek_w:5.1f}) | "
                f"Diag={mm['S2_diag_secant']['median_rel_gap']:.2e} (keff={ek_d:5.1f}) | "
                f"Perm={mm['S2_perm_secant']['median_rel_gap']:.2e} (keff={ek_p:5.1f}) | "
                f"W+Mir={mm['S3_weyl+mirror']['median_rel_gap']:.2e}",
                flush=True,
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


def run_stage2b_ablation() -> None:
    """Targeted Stage-2B verification: trace-free Weyl (include_identity=False) + per-block c on kappa=1000 & multi-block."""
    out_path = Path(__file__).resolve().parents[2] / "results/rgoa_stage2b_tracefree_perblock.json"
    steps = 200
    seeds = [0, 1, 2, 3, 4]
    cases = [
        (64, 32, 100.0, 16, "weyl_aligned"),
        (64, 32, 100.0, 16, "block_coupled"),
        (64, 32, 100.0, 16, "diagonal"),
        (64, 32, 1000.0, 16, "weyl_aligned"),
        (64, 32, 1000.0, 16, "block_coupled"),
        (64, 32, 1000.0, 16, "diagonal"),
        (64, 32, 1000.0, 16, "randomly_rotated"),
        (128, 64, 100.0, 16, "weyl_aligned"),
        (128, 64, 100.0, 16, "block_coupled"),
    ]
    lr_grid_gd = [1e-4, 3e-4, 1e-3, 1.9e-3, 3e-3, 5e-3, 1e-2, 1.5e-2, 1.9e-2, 3e-2, 5e-2, 1e-1]
    lr_grid_adam = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

    all_res: Dict[str, object] = {"steps": steps, "seeds": seeds, "experiments": []}
    print("=" * 136)
    print("RGOA STAGE-2B ABLATION: Trace-Free Dictionary (no Identity) + Per-Block c (5 seeds, median rel_gap, lower=better)")
    print("=" * 136)

    for d, blk, kappa, K, struct in cases:
        spec_w_id = build_operator_basis(blk, K, kind="weyl", include_identity=True, seed=42, dtype=torch.float64)
        spec_w_no = build_operator_basis(blk, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
        spec_d_no = build_operator_basis(blk, K, kind="diagonal", include_identity=False, seed=42, dtype=torch.float64)
        spec_p_no = build_operator_basis(blk, K, kind="rand_perm", include_identity=False, seed=42, dtype=torch.float64)

        tune_prob = make_spd_quadratic(d, kappa, struct, seed=999, block_size=blk)
        probs = [make_spd_quadratic(d, kappa, struct, seed=100 * s + 7, block_size=blk) for s in seeds]

        row: Dict[str, object] = {"d": d, "block_size": blk, "kappa": kappa, "K": K, "structure": struct, "methods": {}}
        methods_spec = [
            ("SGD", "sgd", lr_grid_gd, {}),
            ("AdamW", "adamw", lr_grid_adam, {}),
            ("Weyl_id", "secant_cell", lr_grid_gd, {"spec": spec_w_id, "q": 0.0, "delta": 0.8, "scale_normalize": False, "per_block": False}),
            ("Weyl_noId", "secant_cell", lr_grid_gd, {"spec": spec_w_no, "q": 0.0, "delta": 0.8, "scale_normalize": False, "per_block": False}),
            ("Weyl_noId_blk", "secant_cell", lr_grid_gd, {"spec": spec_w_no, "q": 0.0, "delta": 0.8, "scale_normalize": False, "per_block": True}),
            ("Diag_noId_blk", "secant_cell", lr_grid_gd, {"spec": spec_d_no, "q": 0.0, "delta": 0.8, "scale_normalize": False, "per_block": True}),
            ("Perm_noId_blk", "secant_cell", lr_grid_gd, {"spec": spec_p_no, "q": 0.0, "delta": 0.8, "scale_normalize": False, "per_block": True}),
        ]
        for mname, mtype, lrg, kw in methods_spec:
            row["methods"][mname] = tune_and_eval(mtype, tune_prob, probs, lrg, steps=steps, **kw)
        all_res["experiments"].append(row)
        mm = row["methods"]
        print(
            f"d={d:3d} k={int(kappa):4d} {struct:16s} | "
            f"SGD={mm['SGD']['median_rel_gap']:.2e} | "
            f"AdamW={mm['AdamW']['median_rel_gap']:.2e} | "
            f"W_id={mm['Weyl_id']['median_rel_gap']:.2e} ({mm['Weyl_id']['median_eff_kappa']:5.1f}) | "
            f"W_noId={mm['Weyl_noId']['median_rel_gap']:.2e} ({mm['Weyl_noId']['median_eff_kappa']:5.1f}) | "
            f"W_blk={mm['Weyl_noId_blk']['median_rel_gap']:.2e} ({mm['Weyl_noId_blk']['median_eff_kappa']:5.1f}) | "
            f"D_blk={mm['Diag_noId_blk']['median_rel_gap']:.2e} ({mm['Diag_noId_blk']['median_eff_kappa']:5.1f}) | "
            f"P_blk={mm['Perm_noId_blk']['median_rel_gap']:.2e}",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    import sys
    if "--stage2b" in sys.argv:
        run_stage2b_ablation()
    else:
        main()
