"""Stage 6 Benchmark: Contractive Equilibrium Refinement vs Equal-Parameter Direct Controller (H5).

Per Section 5.3 & Section 8 of `rgoa_optimizer_handoff.md`:
  - Compares fixed refinement depths K = 1, 2, 4, 8, 16 AND adaptive equilibrium tolerance
    (`tol=1e-4`, both unrolled and implicit differentiation!) against:
      1. `Direct_Stage5`       : Standard linear Stage-5B controller (`refine_mode="none"`)
      2. `Direct_MatchedParam` : Direct 1-step nonlinear controller with the EXACT SAME parameter count
                                 `d_p` (`+ K*K` matrix `R_raw`, ZERO fixed-point iteration!)
  - Tests across 3 tasks (all using our winning Stage-5B Nesterov cell, 5 held-out test seeds `0..4`,
    LR & meta_lr tuned strictly on held-out `seed=999`):
      1. `quad_k1000_weyl`   (`d=64, kappa=1000`, 200 steps, fixed `beta=0.9, nesterov=True`)
      2. `regime_moving_64`  (`d=64, kappa=100`, moving_optima, `learn_beta=True, nesterov=True`)
      3. `mlp_regression`    (`d=241`, 2-layer Tanh MLP, held-out `ValMSE`, fixed `beta=0.9, nesterov=True`)

Honest scientific purpose: Determine whether contractive equilibrium refinement actually improves
optimization over an equal-parameter direct controller after charging its compute, or whether it
is merely an iterative filter that adds latency without real task gain.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from benchmarks.rgoa.quadratics import make_spd_quadratic
from benchmarks.rgoa.regime_switch import make_track_instance
from benchmarks.rgoa.stage5_meta import make_mlp_instance, mlp_mse
from optimizers.rgoa.equilibrium import EquilibriumConfig
from optimizers.rgoa.memory import ContextEncoder
from optimizers.rgoa.policy import PolicySpec, init_policy_vector
from optimizers.rgoa.recursive import (
    RecursiveConfig,
    build_meta_operator_basis,
    init_recursive_state,
    meta_step,
)
from optimizers.rgoa.weyl import build_operator_basis

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage6_equilibrium.json"


def _make_arm_pspec(
    arm: str,
    K: int,
    r: int,
    learn_q: bool,
    learn_beta: bool,
) -> PolicySpec:
    if arm == "direct_stage5":
        return PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=learn_q, learn_lr=True,
            learn_beta=learn_beta, beta_max=0.95, nesterov=True, pad_to_multiple=16,
            refine_mode="none",
        )
    if arm == "direct_matched":
        return PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=learn_q, learn_lr=True,
            learn_beta=learn_beta, beta_max=0.95, nesterov=True, pad_to_multiple=16,
            refine_mode="direct_matched",
            eq_cfg=EquilibriumConfig(alpha=0.7, r_bound=0.6, proj="l2", z_radius=4.0, nonlinearity="tanh"),
        )
    if arm.startswith("eq_k"):
        depth = int(arm[4:])
        return PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=learn_q, learn_lr=True,
            learn_beta=learn_beta, beta_max=0.95, nesterov=True, pad_to_multiple=16,
            refine_mode="equilibrium",
            eq_cfg=EquilibriumConfig(
                alpha=0.7, r_bound=0.6, proj="l2", z_radius=4.0, nonlinearity="tanh",
                max_iters=depth, tol=0.0, diff_mode="unrolled",
            ),
        )
    if arm == "eq_tol1e4_unr":
        return PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=learn_q, learn_lr=True,
            learn_beta=learn_beta, beta_max=0.95, nesterov=True, pad_to_multiple=16,
            refine_mode="equilibrium",
            eq_cfg=EquilibriumConfig(
                alpha=0.7, r_bound=0.6, proj="l2", z_radius=4.0, nonlinearity="tanh",
                max_iters=16, tol=1e-4, diff_mode="unrolled",
            ),
        )
    if arm == "eq_tol1e4_imp":
        return PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=learn_q, learn_lr=True,
            learn_beta=learn_beta, beta_max=0.95, nesterov=True, pad_to_multiple=16,
            refine_mode="equilibrium",
            eq_cfg=EquilibriumConfig(
                alpha=0.7, r_bound=0.6, proj="l2", z_radius=4.0, nonlinearity="tanh",
                max_iters=16, tol=1e-4, diff_mode="implicit",
            ),
        )
    raise ValueError(f"Unknown arm: {arm!r}")


def run_quad_s6(arm: str, inst: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], lr: float, meta_lr: float) -> Dict[str, float]:
    H, xs, x0 = inst
    x = x0.clone()
    d = x.shape[0]
    loss0 = max(0.5 * float(torch.dot(x - xs, H @ (x - xs)).item()), 1e-30)
    grad_fn = lambda v: H @ (v - xs)
    loss_fn = lambda v: 0.5 * torch.dot(v - xs, H @ (v - xs))

    K, r = 16, 20
    pspec = _make_arm_pspec(arm, K=K, r=r, learn_q=False, learn_beta=False)
    model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    model_enc = ContextEncoder(d=d, r=r, seed=11, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=22, spec=meta_spec, dtype=torch.float64)
    p = init_policy_vector(pspec, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(
        model_lr=lr, meta_lr=meta_lr, meta_cadence=4, lambda_reg=1e-3, max_p_step=0.25,
        base_beta_model=0.9, enable_meta_updates=True,
    )

    t0 = time.perf_counter()
    it_hist: List[float] = []
    res_hist: List[float] = []
    for _ in range(200):
        x, p, state, info = meta_step(x, p, grad_fn, loss_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc)
        it_hist.append(info["eq_iters"])
        res_hist.append(info["eq_res"])
        if not info["theta_finite"] or float(torch.linalg.norm(x).item()) > 1e8:
            return {"metric": 1e9, "d_p": float(pspec.dim), "eq_iters": 0.0, "eq_res": 1.0, "ms": 0.0}
    ms = (time.perf_counter() - t0) * 1000.0
    lend = float(loss_fn(x).item())
    return {
        "metric": lend / loss0 if math.isfinite(lend) else 1e9,
        "d_p": float(pspec.dim),
        "eq_iters": float(np.mean(it_hist)),
        "eq_res": float(np.mean(res_hist)),
        "ms": ms,
    }


def run_regime_s6(arm: str, inst: Dict[str, Any], lr: float, meta_lr: float) -> Dict[str, float]:
    d = int(inst["d"])
    phase_len = int(inst["phase_len"])
    H_list: List[torch.Tensor] = inst["H_list"]
    schedule: List[Tuple[int, bool]] = inst["schedule"]
    phase_xstars: List[torch.Tensor] = inst["phase_xstars"]
    x = inst["x0"].clone()

    K, r = 16, 20
    pspec = _make_arm_pspec(arm, K=K, r=r, learn_q=False, learn_beta=True)
    model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    model_enc = ContextEncoder(d=d, r=r, seed=321, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=654, spec=meta_spec, dtype=torch.float64)
    p = init_policy_vector(pspec, init_mem_logit=0.5, init_sec_logit=0.5, init_beta_logit=1.0, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(
        model_lr=lr, meta_lr=meta_lr, meta_cadence=2, lambda_reg=1e-3, max_p_step=0.25,
        gamma_model=0.002, rho_model=0.8, enable_meta_updates=True,
    )

    t0 = time.perf_counter()
    it_hist: List[float] = []
    res_hist: List[float] = []
    revisit_20: List[float] = []
    for p_idx, (r_id, is_revisit) in enumerate(schedule):
        H, xs = H_list[r_id], phase_xstars[p_idx]
        loss_fn = lambda v: 0.5 * torch.dot(v - xs, H @ (v - xs))
        grad_fn = lambda v: H @ (v - xs)
        lstart = max(float(loss_fn(x).item()), 1e-30)
        l20 = lstart
        for si in range(phase_len):
            if si == 20:
                l20 = float(loss_fn(x).item())
            x, p, state, info = meta_step(x, p, grad_fn, loss_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc)
            it_hist.append(info["eq_iters"])
            res_hist.append(info["eq_res"])
            if not info["theta_finite"] or float(torch.linalg.norm(x).item()) > 1e7:
                return {"metric": 1e9, "d_p": float(pspec.dim), "eq_iters": 0.0, "eq_res": 1.0, "ms": 0.0}
        if is_revisit:
            revisit_20.append(max(l20 / lstart, 1e-30))
    ms = (time.perf_counter() - t0) * 1000.0
    gmean = float(math.exp(float(np.mean(np.log(revisit_20))))) if revisit_20 else 1.0
    return {
        "metric": gmean,
        "d_p": float(pspec.dim),
        "eq_iters": float(np.mean(it_hist)),
        "eq_res": float(np.mean(res_hist)),
        "ms": ms,
    }


def run_mlp_s6(arm: str, inst: Dict[str, Any], lr: float, meta_lr: float) -> Dict[str, float]:
    d_in, d_hid, d_model = int(inst["d_in"]), int(inst["d_hid"]), int(inst["d_model"])
    X_tr, y_tr, X_val, y_val = inst["X_tr"], inst["y_tr"], inst["X_val"], inst["y_val"]
    n_tr = X_tr.shape[0]
    theta = inst["theta0"].clone()
    gen_b = torch.Generator().manual_seed(int(inst["batch_seed"]))

    K, r = 12, 16
    pspec = _make_arm_pspec(arm, K=K, r=r, learn_q=True, learn_beta=False)
    model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    model_enc = ContextEncoder(d=d_model, r=r, seed=71, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=72, spec=meta_spec, dtype=torch.float64)
    p = init_policy_vector(pspec, init_q_logit=-2.5, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(
        model_lr=lr, meta_lr=meta_lr, meta_cadence=4, lambda_reg=1e-3, max_p_step=0.2,
        base_beta_model=0.9, enable_meta_updates=True,
    )

    t0 = time.perf_counter()
    it_hist: List[float] = []
    res_hist: List[float] = []
    for step in range(1, 201):
        idx_A = torch.randint(0, n_tr, (64,), generator=gen_b)
        idx_B = torch.randint(0, n_tr, (64,), generator=gen_b)
        XA, yA, XB, yB = X_tr[idx_A], y_tr[idx_A], X_tr[idx_B], y_tr[idx_B]

        def grad_A(v: torch.Tensor) -> torch.Tensor:
            vv = v.detach().requires_grad_(True)
            return torch.autograd.grad(mlp_mse(vv, XA, yA, d_in, d_hid), vv)[0].detach()

        def probe_B(v: torch.Tensor) -> torch.Tensor:
            return mlp_mse(v, XB, yB, d_in, d_hid)

        theta, p, state, info = meta_step(
            theta, p, grad_A, probe_B, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc,
            same_batch_grad_fn=(grad_A if step % 4 == 0 else None),
        )
        it_hist.append(info["eq_iters"])
        res_hist.append(info["eq_res"])
        if not info["theta_finite"] or float(torch.linalg.norm(theta).item()) > 1e5:
            return {"metric": 1e9, "d_p": float(pspec.dim), "eq_iters": 0.0, "eq_res": 1.0, "ms": 0.0}

    ms = (time.perf_counter() - t0) * 1000.0
    val = float(mlp_mse(theta, X_val, y_val, d_in, d_hid).item())
    return {
        "metric": val if math.isfinite(val) else 1e9,
        "d_p": float(pspec.dim),
        "eq_iters": float(np.mean(it_hist)),
        "eq_res": float(np.mean(res_hist)),
        "ms": ms,
    }


def tune_eval_s6(
    runner: Callable[..., Dict[str, float]],
    arm: str,
    tune_inst: Any,
    eval_insts: List[Any],
    lr_grid: List[float],
    mlr_grid: List[float],
) -> Dict[str, Any]:
    best_sc = float("inf")
    best_lr, best_mlr = lr_grid[0], mlr_grid[0]
    for mlr in mlr_grid:
        for lr in lr_grid:
            r = runner(arm, tune_inst, lr=lr, meta_lr=mlr)
            if r["metric"] < best_sc:
                best_sc = r["metric"]
                best_lr, best_mlr = lr, mlr
    runs = [runner(arm, inst, lr=best_lr, meta_lr=best_mlr) for inst in eval_insts]
    vals = np.array([r["metric"] for r in runs], dtype=np.float64)
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    return {
        "best_lr": best_lr,
        "best_mlr": best_mlr,
        "d_p": int(runs[0]["d_p"]),
        "median": float(q50),
        "iqr": float(q75 - q25),
        "mean_eq_iters": float(np.median([r["eq_iters"] for r in runs])),
        "mean_eq_res": float(np.median([r["eq_res"] for r in runs])),
        "ms": float(np.median([r["ms"] for r in runs])),
    }


def main() -> None:
    seeds = [0, 1, 2, 3, 4]
    spec_64 = build_operator_basis(32, 16, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)

    arms = [
        ("Direct_Stage5", "direct_stage5"),
        ("Direct_MatchedParam", "direct_matched"),
        ("Equilib_K1", "eq_k1"),
        ("Equilib_K2", "eq_k2"),
        ("Equilib_K4", "eq_k4"),
        ("Equilib_K8", "eq_k8"),
        ("Equilib_K16", "eq_k16"),
        ("Equilib_Tol1e4_Unr", "eq_tol1e4_unr"),
        ("Equilib_Tol1e4_Imp", "eq_tol1e4_imp"),
    ]

    tasks = [
        (
            "quad_k1000_weyl",
            "rel_gap (200 steps)",
            run_quad_s6,
            make_spd_quadratic(64, 1000.0, "weyl_aligned", seed=999, block_size=32),
            [make_spd_quadratic(64, 1000.0, "weyl_aligned", seed=100 * s + 7, block_size=32) for s in seeds],
            [0.02, 0.03, 0.05],
            [0.05, 0.15],
        ),
        (
            "regime_moving_64",
            "revisit drop@20",
            run_regime_s6,
            make_track_instance("moving_optima", 64, 32, 100.0, spec_64, seed=999, phase_len=35),
            [make_track_instance("moving_optima", 64, 32, 100.0, spec_64, seed=100 * s + 13, phase_len=35) for s in seeds],
            [0.04, 0.08],
            [0.05, 0.1],
        ),
        (
            "mlp_regression",
            "held-out ValMSE (200 steps)",
            run_mlp_s6,
            make_mlp_instance(seed=999),
            [make_mlp_instance(seed=100 * s + 31) for s in seeds],
            [0.3, 0.6],
            [0.05, 0.1],
        ),
    ]

    results: Dict[str, Any] = {"seeds": seeds, "tasks": {}}
    print("=" * 124)
    print("RGOA STAGE 6 BENCHMARK: CONTRACTIVE EQUILIBRIUM REFINEMENT VS EQUAL-PARAMETER DIRECT CONTROLLER (5 held-out test seeds)")
    print("=" * 124)

    for tname, mdesc, runner, t_inst, e_insts, lrg, mlrg in tasks:
        print(f"\n--- Task: {tname} ({mdesc}, lower=better) ---", flush=True)
        print(f"{'Arm':22s} | {'d_p':>4s} | {'Median':>10s} | {'IQR':>9s} | {'EqIters':>7s} | {'EqRes':>9s} | {'Time(ms)':>8s}", flush=True)
        print("-" * 86, flush=True)
        tres: Dict[str, Any] = {}
        for label, akey in arms:
            out = tune_eval_s6(runner, akey, t_inst, e_insts, lrg, mlrg)
            tres[label] = out
            print(
                f"{label:22s} | {out['d_p']:4d} | {out['median']:10.3e} | {out['iqr']:9.2e} | "
                f"{out['mean_eq_iters']:7.2f} | {out['mean_eq_res']:9.2e} | {out['ms']:8.1f}",
                flush=True,
            )
        results["tasks"][tname] = tres

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
