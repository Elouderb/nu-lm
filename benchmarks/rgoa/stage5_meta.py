"""Stage 5 Benchmark: Finite Self-Applying Controller (H4) & Nonlinear Mirror Geometry (H2).

Tests `optimizers/rgoa/policy.py` and `optimizers/rgoa/recursive.py` across 3 complementary benchmarks
per `rgoa_optimizer_handoff.md` Sections 5.1 & 8:
  1. `rosenbrock_32`: Extended 32D nonlinear Rosenbrock valley (tests H2 mirror geometry + H4 self-application)
  2. `regime_moving_64`: Recurring curvature regimes (`moving_optima` A->B->C->A->B->C->D, directly tests
     whether self-application closes the Stage-4 moving-optima gap!)
  3. `mlp_regression`: Small 2-layer Tanh MLP (`8 -> 24 -> 1`, `d=241`) with ill-conditioned features,
     independent train `batch_A` vs probe `batch_B`, evaluated on held-out validation MSE (via pure
     functional parameterization — zero in-place model mutation!).

Methods compared (all LRs tuned strictly on held-out `seed=999`, evaluated on 5 independent test seeds `0..4`):
  - `SGD`                  : Tuned SGD baseline
  - `AdamW`                : Tuned functional AdamW baseline
  - `RGOA_Frozen`          : Weyl secant + GDA memory + frozen initial policy `p0` (zero meta-updates)
  - `RGOA_SelfApply_NoQ`   : Self-applying shared-cell controller (`learn_q=False`) — isolates c + lr_mult adaptation
  - `RGOA_SelfApply`       : Full self-applying shared-cell controller (`learn_q=True`, `learn_lr=True`, zero hidden Adam/SGD!)
  - `RGOA_TransferredP`    : Policy `p_learned` adapted on `seed=999`, evaluated FROZEN on held-out test seeds
                             (tests cross-seed meta-generalization at ZERO test-time probe cost!)

Logs exact medians/IQRs, learned `q` and `lr_eff` distributions, gradient/probe evaluation counts,
meta acceptance/rejection rates, and wall-clock ms to `results/rgoa_stage5_meta.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from optimizers.rgoa.memory import ContextEncoder
from optimizers.rgoa.policy import PolicySpec, init_policy_vector
from optimizers.rgoa.recursive import (
    RecursiveConfig,
    build_meta_operator_basis,
    init_recursive_state,
    meta_step,
)
from optimizers.rgoa.weyl import build_operator_basis
from benchmarks.rgoa.regime_switch import make_track_instance

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage5_meta.json"


# ======================================================================
# Task 1: Extended 32D Nonlinear Rosenbrock
# ======================================================================
def make_rosenbrock_instance(d: int, seed: int) -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    # Random perturbations around classic [-1.2, 1.0, ...] starting region (non-trivial curved valley!)
    x_base = torch.tensor([-1.2 if i % 2 == 0 else 1.0 for i in range(d)], dtype=torch.float64)
    x0 = x_base + 0.25 * torch.randn(d, generator=gen, dtype=torch.float64)
    # Mild per-coordinate scale heterogeneity (1x..3x) so mirror geometry & Weyl conditioning are both tested
    scales = torch.linspace(1.0, 2.5, d, dtype=torch.float64)
    return {"d": d, "x0": x0, "scales": scales}


def rosenbrock_loss(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    y = x * scales
    return torch.sum(100.0 * (y[1:] - y[:-1] ** 2) ** 2 + (1.0 - y[:-1]) ** 2) / float(x.shape[0])


def run_rosenbrock(
    method: str,
    inst: Dict[str, Any],
    lr: float,
    steps: int = 250,
    meta_lr: float = 0.05,
    meta_cadence: int = 4,
    p_init_override: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, float], Optional[torch.Tensor]]:
    d = int(inst["d"])
    x = inst["x0"].clone()
    scales = inst["scales"]
    loss0 = float(rosenbrock_loss(x, scales).item())

    def loss_fn(v: torch.Tensor) -> torch.Tensor:
        return rosenbrock_loss(v, scales)

    def grad_fn(v: torch.Tensor) -> torch.Tensor:
        vv = v.detach().requires_grad_(True)
        lv = rosenbrock_loss(vv, scales)
        return torch.autograd.grad(lv, vv)[0].detach()

    t0 = time.perf_counter()
    n_grad = 0
    n_probe = 0
    q_hist: List[float] = []
    lr_hist: List[float] = []
    p_final: Optional[torch.Tensor] = None

    if method == "sgd":
        for _ in range(steps):
            g = grad_fn(x)
            n_grad += 1
            x = x - lr * g
            if not torch.isfinite(x).all() or float(torch.linalg.norm(x).item()) > 1e6:
                return {"rel_loss": 1e9, "final_loss": 1e9, "q_mean": 0.0, "lr_mult_mean": 1.0, "grad_evals": n_grad, "probe_evals": 0, "ms": 0.0}, None
    elif method == "adamw":
        m1 = torch.zeros_like(x)
        m2 = torch.zeros_like(x)
        for t in range(1, steps + 1):
            g = grad_fn(x)
            n_grad += 1
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * (g * g)
            x = x - lr * (m1 / (1.0 - 0.9 ** t)) / ((m2 / (1.0 - 0.999 ** t)).sqrt() + 1e-8)
            if not torch.isfinite(x).all() or float(torch.linalg.norm(x).item()) > 1e6:
                return {"rel_loss": 1e9, "final_loss": 1e9, "q_mean": 0.0, "lr_mult_mean": 1.0, "grad_evals": n_grad, "probe_evals": 0, "ms": 0.0}, None
    else:
        K, r = 12, 16
        learn_q = method != "self_noq"
        enable_meta = method in ("self", "self_noq")
        pspec = PolicySpec(K=K, r=r, delta=0.8, q_max=0.85, learn_q=learn_q, learn_lr=True, pad_to_multiple=16)
        model_spec = build_operator_basis(16, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
        meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
        model_enc = ContextEncoder(d=d, r=r, seed=11, spec=model_spec, dtype=torch.float64)
        meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=22, spec=meta_spec, dtype=torch.float64)

        p = p_init_override.detach().clone() if p_init_override is not None else init_policy_vector(pspec, init_q_logit=-2.5, dtype=torch.float64)
        state = init_recursive_state(pspec, p)
        cfg = RecursiveConfig(
            model_lr=lr,
            meta_lr=meta_lr,
            meta_cadence=meta_cadence,
            lambda_reg=1e-3,
            max_p_step=0.2,
            enable_meta_updates=enable_meta,
        )
        for _ in range(steps):
            x, p, state, info = meta_step(
                x, p, grad_fn, loss_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc
            )
            q_hist.append(info["q"])
            lr_hist.append(info["lr_eff"] / max(lr, 1e-12))
            if not info["theta_finite"] or float(torch.linalg.norm(x).item()) > 1e6:
                return {"rel_loss": 1e9, "final_loss": 1e9, "q_mean": 0.0, "lr_mult_mean": 1.0, "grad_evals": state.total_grad_evals, "probe_evals": state.total_probe_evals, "ms": 0.0}, p
        n_grad = state.total_grad_evals
        n_probe = state.total_probe_evals
        p_final = p.detach().clone()

    ms = (time.perf_counter() - t0) * 1000.0
    final_loss = float(rosenbrock_loss(x, scales).item())
    if not math.isfinite(final_loss):
        final_loss = 1e9
    return {
        "rel_loss": final_loss / max(loss0, 1e-30),
        "final_loss": final_loss,
        "q_mean": float(np.mean(q_hist)) if q_hist else 0.0,
        "lr_mult_mean": float(np.mean(lr_hist)) if lr_hist else 1.0,
        "grad_evals": float(n_grad),
        "probe_evals": float(n_probe),
        "ms": ms,
    }, p_final


# ======================================================================
# Task 2: Recurring Curvature Regimes (`moving_optima`, d=64)
# ======================================================================
def run_regime_stage5(
    method: str,
    inst: Dict[str, Any],
    lr: float,
    meta_lr: float = 0.05,
    meta_cadence: int = 2,
    p_init_override: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, float], Optional[torch.Tensor]]:
    d = int(inst["d"])
    phase_len = int(inst["phase_len"])
    H_list: List[torch.Tensor] = inst["H_list"]
    schedule: List[Tuple[int, bool]] = inst["schedule"]
    phase_xstars: List[torch.Tensor] = inst["phase_xstars"]
    x = inst["x0"].clone()

    t0 = time.perf_counter()
    n_grad = 0
    n_probe = 0
    q_hist: List[float] = []
    lr_hist: List[float] = []
    p_final: Optional[torch.Tensor] = None

    m1 = torch.zeros_like(x)
    m2 = torch.zeros_like(x)
    t_adam = 0

    K, r = 16, 20
    pspec = PolicySpec(K=K, r=r, delta=0.8, q_max=0.85, learn_q=(method != "self_noq"), learn_lr=True, pad_to_multiple=16)
    model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    model_enc = ContextEncoder(d=d, r=r, seed=321, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=654, spec=meta_spec, dtype=torch.float64)

    p = p_init_override.detach().clone() if p_init_override is not None else init_policy_vector(pspec, init_q_logit=-3.5, init_mem_logit=0.5, init_sec_logit=0.5, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(
        model_lr=lr,
        meta_lr=meta_lr,
        meta_cadence=meta_cadence,
        lambda_reg=1e-3,
        max_p_step=0.25,
        gamma_model=0.002,
        rho_model=0.8,
        enable_meta_updates=(method in ("self", "self_noq")),
    )

    revisit_10: List[float] = []
    revisit_20: List[float] = []
    revisit_end: List[float] = []

    for p_idx, (r_id, is_revisit) in enumerate(schedule):
        H = H_list[r_id]
        xs = phase_xstars[p_idx]

        def loss_fn(v: torch.Tensor) -> torch.Tensor:
            diff = v - xs
            return 0.5 * torch.dot(diff, H @ diff)

        def grad_fn(v: torch.Tensor) -> torch.Tensor:
            return H @ (v - xs)

        loss_start = max(float(loss_fn(x).item()), 1e-30)
        l10 = loss_start
        l20 = loss_start
        for step_i in range(phase_len):
            lcur = float(loss_fn(x).item())
            if step_i == 10:
                l10 = lcur
            elif step_i == 20:
                l20 = lcur

            if method == "sgd":
                g = grad_fn(x)
                n_grad += 1
                x = x - lr * g
            elif method == "adamw":
                t_adam += 1
                g = grad_fn(x)
                n_grad += 1
                m1 = 0.9 * m1 + 0.1 * g
                m2 = 0.999 * m2 + 0.001 * (g * g)
                x = x - lr * (m1 / (1.0 - 0.9 ** t_adam)) / ((m2 / (1.0 - 0.999 ** t_adam)).sqrt() + 1e-8)
            else:
                x, p, state, info = meta_step(
                    x, p, grad_fn, loss_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc
                )
                q_hist.append(info["q"])
                lr_hist.append(info["lr_eff"] / max(lr, 1e-12))

            if not torch.isfinite(x).all() or float(torch.linalg.norm(x).item()) > 1e7:
                return {"drop_10": 1e9, "drop_20": 1e9, "drop_end": 1e9, "q_mean": 0.0, "lr_mult_mean": 1.0, "grad_evals": float(n_grad), "probe_evals": float(n_probe), "ms": 0.0}, p

        lend = float(loss_fn(x).item())
        if is_revisit:
            revisit_10.append(max(l10 / loss_start, 1e-30))
            revisit_20.append(max(l20 / loss_start, 1e-30))
            revisit_end.append(max(lend / loss_start, 1e-30))

    if method not in ("sgd", "adamw"):
        n_grad = state.total_grad_evals
        n_probe = state.total_probe_evals
        p_final = p.detach().clone()

    ms = (time.perf_counter() - t0) * 1000.0
    gmean = lambda a: float(math.exp(float(np.mean(np.log(a))))) if a else 1.0
    return {
        "drop_10": gmean(revisit_10),
        "drop_20": gmean(revisit_20),
        "drop_end": gmean(revisit_end),
        "q_mean": float(np.mean(q_hist)) if q_hist else 0.0,
        "lr_mult_mean": float(np.mean(lr_hist)) if lr_hist else 1.0,
        "grad_evals": float(n_grad),
        "probe_evals": float(n_probe),
        "ms": ms,
    }, p_final


# ======================================================================
# Task 3: Small 2-Layer Nonlinear MLP Regression (train A vs probe B vs held-out val!)
# ======================================================================
def make_mlp_instance(seed: int, d_in: int = 8, d_hid: int = 24, n_train: int = 256, n_val: int = 128) -> Dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    # Ill-conditioned input features (scales spanning 10x across input dims!)
    feat_scales = torch.logspace(-0.5, 0.5, d_in, dtype=torch.float64)
    X_all = torch.randn(n_train + n_val, d_in, generator=gen, dtype=torch.float64) * feat_scales

    # Ground-truth nonlinear target
    W_true = torch.randn(d_in, 4, generator=gen, dtype=torch.float64) / math.sqrt(d_in)
    v_true = torch.randn(4, generator=gen, dtype=torch.float64)
    w_quad = torch.randn(d_in, generator=gen, dtype=torch.float64) / math.sqrt(d_in)
    y_clean = torch.sin(X_all @ W_true) @ v_true + 0.3 * ((X_all @ w_quad) ** 2)
    y_all = y_clean + 0.05 * torch.randn(n_train + n_val, generator=gen, dtype=torch.float64)

    # Flat MLP params: W1 [d_hid, d_in] + b1 [d_hid] + W2 [1, d_hid] + b2 [1] -> 24*8 + 24 + 24 + 1 = 241
    d_model = d_hid * d_in + d_hid + d_hid + 1
    theta0 = torch.zeros(d_model, dtype=torch.float64)
    idx = 0
    theta0[idx : idx + d_hid * d_in] = torch.randn(d_hid * d_in, generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(d_in))
    idx += d_hid * d_in + d_hid
    theta0[idx : idx + d_hid] = torch.randn(d_hid, generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(d_hid))

    return {
        "d_in": d_in,
        "d_hid": d_hid,
        "d_model": d_model,
        "X_tr": X_all[:n_train],
        "y_tr": y_all[:n_train],
        "X_val": X_all[n_train:],
        "y_val": y_all[n_train:],
        "theta0": theta0,
        "batch_seed": seed + 555,
    }


def mlp_mse(theta: torch.Tensor, X: torch.Tensor, y: torch.Tensor, d_in: int, d_hid: int) -> torch.Tensor:
    idx = 0
    W1 = theta[idx : idx + d_hid * d_in].view(d_hid, d_in)
    idx += d_hid * d_in
    b1 = theta[idx : idx + d_hid]
    idx += d_hid
    W2 = theta[idx : idx + d_hid]
    idx += d_hid
    b2 = theta[idx]
    h = torch.tanh(X @ W1.T + b1)
    pred = h @ W2 + b2
    return torch.mean((pred - y) ** 2)


def run_mlp_stage5(
    method: str,
    inst: Dict[str, Any],
    lr: float,
    steps: int = 200,
    batch_size: int = 64,
    meta_lr: float = 0.05,
    meta_cadence: int = 4,
    p_init_override: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, float], Optional[torch.Tensor]]:
    d_in, d_hid, d_model = int(inst["d_in"]), int(inst["d_hid"]), int(inst["d_model"])
    X_tr, y_tr = inst["X_tr"], inst["y_tr"]
    X_val, y_val = inst["X_val"], inst["y_val"]
    n_tr = X_tr.shape[0]
    theta = inst["theta0"].clone()
    gen_b = torch.Generator().manual_seed(int(inst["batch_seed"]))

    t0 = time.perf_counter()
    n_grad = 0
    n_probe = 0
    q_hist: List[float] = []
    lr_hist: List[float] = []
    p_final: Optional[torch.Tensor] = None

    m1 = torch.zeros_like(theta)
    m2 = torch.zeros_like(theta)

    K, r = 12, 16
    pspec = PolicySpec(K=K, r=r, delta=0.8, q_max=0.85, learn_q=(method != "self_noq"), learn_lr=True, pad_to_multiple=16)
    model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    model_enc = ContextEncoder(d=d_model, r=r, seed=71, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=72, spec=meta_spec, dtype=torch.float64)

    p = p_init_override.detach().clone() if p_init_override is not None else init_policy_vector(pspec, init_q_logit=-2.5, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(
        model_lr=lr,
        meta_lr=meta_lr,
        meta_cadence=meta_cadence,
        lambda_reg=1e-3,
        max_p_step=0.2,
        use_model_secant=True,
        use_model_memory=True,
        enable_meta_updates=(method in ("self", "self_noq")),
    )

    for step in range(1, steps + 1):
        # Independent minibatches A (train) and B (probe) — Section 5.1!
        idx_A = torch.randint(0, n_tr, (batch_size,), generator=gen_b)
        idx_B = torch.randint(0, n_tr, (batch_size,), generator=gen_b)
        XA, yA = X_tr[idx_A], y_tr[idx_A]
        XB, yB = X_tr[idx_B], y_tr[idx_B]

        def grad_A(v: torch.Tensor) -> torch.Tensor:
            vv = v.detach().requires_grad_(True)
            lv = mlp_mse(vv, XA, yA, d_in, d_hid)
            return torch.autograd.grad(lv, vv)[0].detach()

        def probe_B(v: torch.Tensor) -> torch.Tensor:
            return mlp_mse(v, XB, yB, d_in, d_hid)

        if method == "sgd":
            g = grad_A(theta)
            n_grad += 1
            theta = theta - lr * g
        elif method == "adamw":
            g = grad_A(theta)
            n_grad += 1
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * (g * g)
            theta = theta - lr * (m1 / (1.0 - 0.9 ** step)) / ((m2 / (1.0 - 0.999 ** step)).sqrt() + 1e-8)
        else:
            # Periodic same-batch secant every 4 steps (or direct batch A grad; charge same-batch honestly!)
            theta, p, state, info = meta_step(
                theta, p, grad_A, probe_B, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc,
                same_batch_grad_fn=(grad_A if step % 4 == 0 else None),
            )
            q_hist.append(info["q"])
            lr_hist.append(info["lr_eff"] / max(lr, 1e-12))

        if not torch.isfinite(theta).all() or float(torch.linalg.norm(theta).item()) > 1e5:
            return {"val_mse": 1e9, "tr_mse": 1e9, "q_mean": 0.0, "lr_mult_mean": 1.0, "grad_evals": float(n_grad), "probe_evals": float(n_probe), "ms": 0.0}, p

    if method not in ("sgd", "adamw"):
        n_grad = state.total_grad_evals
        n_probe = state.total_probe_evals
        p_final = p.detach().clone()

    ms = (time.perf_counter() - t0) * 1000.0
    val_mse = float(mlp_mse(theta, X_val, y_val, d_in, d_hid).item())
    tr_mse = float(mlp_mse(theta, X_tr, y_tr, d_in, d_hid).item())
    return {
        "val_mse": val_mse,
        "tr_mse": tr_mse,
        "q_mean": float(np.mean(q_hist)) if q_hist else 0.0,
        "lr_mult_mean": float(np.mean(lr_hist)) if lr_hist else 1.0,
        "grad_evals": float(n_grad),
        "probe_evals": float(n_probe),
        "ms": ms,
    }, p_final


# ======================================================================
# Harness
# ======================================================================
def tune_eval_task(
    runner: Callable[..., Tuple[Dict[str, float], Optional[torch.Tensor]]],
    method: str,
    tune_inst: Dict[str, Any],
    eval_insts: List[Dict[str, Any]],
    metric_key: str,
    lr_grid: List[float],
    meta_lr_grid: Optional[List[float]] = None,
    p_init_override: Optional[torch.Tensor] = None,
    extra_kw: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Optional[torch.Tensor]]:
    kw_base = dict(extra_kw) if extra_kw else {}
    mlrs = meta_lr_grid if meta_lr_grid else [0.05]

    best_score = float("inf")
    best_lr = lr_grid[0]
    best_mlr = mlrs[0]
    best_p_learned: Optional[torch.Tensor] = None

    for mlr in mlrs:
        for lr in lr_grid:
            res, p_end = runner(method, tune_inst, lr=lr, meta_lr=mlr, p_init_override=p_init_override, **kw_base) if method not in ("sgd", "adamw") else runner(method, tune_inst, lr=lr, **kw_base)
            sc = res[metric_key]
            if sc < best_score:
                best_score = sc
                best_lr = lr
                best_mlr = mlr
                best_p_learned = p_end

    eval_runs = []
    for inst in eval_insts:
        r, _ = runner(method, inst, lr=best_lr, meta_lr=best_mlr, p_init_override=p_init_override, **kw_base) if method not in ("sgd", "adamw") else runner(method, inst, lr=best_lr, **kw_base)
        eval_runs.append(r)

    vals = np.array([r[metric_key] for r in eval_runs], dtype=np.float64)
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    out: Dict[str, Any] = {
        "best_lr": best_lr,
        "best_meta_lr": best_mlr if method in ("self", "self_noq") else None,
        f"median_{metric_key}": float(q50),
        f"iqr_{metric_key}": float(q75 - q25),
        "median_q": float(np.median([r["q_mean"] for r in eval_runs])),
        "median_lr_mult": float(np.median([r["lr_mult_mean"] for r in eval_runs])),
        "grad_evals": float(np.median([r["grad_evals"] for r in eval_runs])),
        "probe_evals": float(np.median([r["probe_evals"] for r in eval_runs])),
        "median_ms": float(np.median([r["ms"] for r in eval_runs])),
    }
    return out, best_p_learned


def main() -> None:
    seeds = [0, 1, 2, 3, 4]
    results: Dict[str, Any] = {"seeds": seeds, "tasks": {}}

    print("=" * 124)
    print("RGOA STAGE 5 BENCHMARK: FINITE SELF-APPLYING CONTROLLER (H4) & NONLINEAR MIRROR GEOMETRY (H2) (5 held-out test seeds)")
    print("=" * 124)

    # ------------------------------------------------------------------
    # 1. Extended 32D Nonlinear Rosenbrock
    # ------------------------------------------------------------------
    tune_rb = make_rosenbrock_instance(32, seed=999)
    eval_rb = [make_rosenbrock_instance(32, seed=100 * s + 17) for s in seeds]
    lrs_rb = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    lrs_rb_adam = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    mlrs = [0.02, 0.1, 0.5]

    print("\n--- Task 1: Extended 32D Nonlinear Rosenbrock (250 steps, metric = final_loss, lower=better) ---", flush=True)
    print(f"{'Method':22s} | {'MedLoss':>10s} | {'IQR':>9s} | {'q_mean':>6s} | {'lrMult':>6s} | {'Grads':>6s} | {'Probes':>6s} | {'Time(ms)':>8s}", flush=True)
    print("-" * 96, flush=True)
    rb_res: Dict[str, Any] = {}
    p_learned_rb: Optional[torch.Tensor] = None
    for label, mkey, lrg, mgrid in [
        ("SGD", "sgd", lrs_rb, None),
        ("AdamW", "adamw", lrs_rb_adam, None),
        ("RGOA_Frozen", "frozen", lrs_rb, None),
        ("RGOA_SelfApply_NoQ", "self_noq", lrs_rb, mlrs),
        ("RGOA_SelfApply", "self", lrs_rb, mlrs),
    ]:
        r_out, p_end = tune_eval_task(run_rosenbrock, mkey, tune_rb, eval_rb, "final_loss", lrg, mgrid)
        if label == "RGOA_SelfApply":
            p_learned_rb = p_end
        rb_res[label] = r_out
        print(
            f"{label:22s} | {r_out['median_final_loss']:10.3e} | {r_out['iqr_final_loss']:9.2e} | "
            f"{r_out['median_q']:6.3f} | {r_out['median_lr_mult']:6.2f} | "
            f"{int(r_out['grad_evals']):6d} | {int(r_out['probe_evals']):6d} | {r_out['median_ms']:8.1f}",
            flush=True,
        )
    # Transferred frozen policy (learned on seed=999, zero test-time probes!)
    r_tr, _ = tune_eval_task(run_rosenbrock, "frozen", tune_rb, eval_rb, "final_loss", lrs_rb, None, p_init_override=p_learned_rb)
    rb_res["RGOA_TransferredP"] = r_tr
    print(
        f"{'RGOA_TransferredP':22s} | {r_tr['median_final_loss']:10.3e} | {r_tr['iqr_final_loss']:9.2e} | "
        f"{r_tr['median_q']:6.3f} | {r_tr['median_lr_mult']:6.2f} | "
        f"{int(r_tr['grad_evals']):6d} | {int(r_tr['probe_evals']):6d} | {r_tr['median_ms']:8.1f}",
        flush=True,
    )
    results["tasks"]["rosenbrock_32"] = rb_res

    # ------------------------------------------------------------------
    # 2. Recurring Curvature Regimes (`moving_optima`, d=64)
    # ------------------------------------------------------------------
    spec_reg = build_operator_basis(32, 16, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    tune_reg = make_track_instance("moving_optima", 64, 32, 100.0, spec_reg, seed=999, phase_len=35)
    eval_reg = [make_track_instance("moving_optima", 64, 32, 100.0, spec_reg, seed=100 * s + 13, phase_len=35) for s in seeds]
    lrs_reg = [1e-2, 1.5e-2, 2.5e-2, 4e-2, 6e-2]
    lrs_reg_adam = [3e-2, 1e-1, 3e-1, 1.0]

    print("\n--- Task 2: Recurring Regimes moving_optima (d=64, kappa=100, metric = revisit drop@20, lower=better) ---", flush=True)
    print(f"{'Method':22s} | {'Drop@20':>10s} | {'IQR':>9s} | {'q_mean':>6s} | {'lrMult':>6s} | {'Grads':>6s} | {'Probes':>6s} | {'Time(ms)':>8s}", flush=True)
    print("-" * 96, flush=True)
    reg_res: Dict[str, Any] = {}
    p_learned_reg: Optional[torch.Tensor] = None
    for label, mkey, lrg, mgrid in [
        ("SGD", "sgd", lrs_reg, None),
        ("AdamW", "adamw", lrs_reg_adam, None),
        ("RGOA_Frozen", "frozen", lrs_reg, None),
        ("RGOA_SelfApply_NoQ", "self_noq", lrs_reg, mlrs),
        ("RGOA_SelfApply", "self", lrs_reg, mlrs),
    ]:
        r_out, p_end = tune_eval_task(run_regime_stage5, mkey, tune_reg, eval_reg, "drop_20", lrg, mgrid)
        if label == "RGOA_SelfApply":
            p_learned_reg = p_end
        reg_res[label] = r_out
        print(
            f"{label:22s} | {r_out['median_drop_20']:10.3e} | {r_out['iqr_drop_20']:9.2e} | "
            f"{r_out['median_q']:6.3f} | {r_out['median_lr_mult']:6.2f} | "
            f"{int(r_out['grad_evals']):6d} | {int(r_out['probe_evals']):6d} | {r_out['median_ms']:8.1f}",
            flush=True,
        )
    r_tr_reg, _ = tune_eval_task(run_regime_stage5, "frozen", tune_reg, eval_reg, "drop_20", lrs_reg, None, p_init_override=p_learned_reg)
    reg_res["RGOA_TransferredP"] = r_tr_reg
    print(
        f"{'RGOA_TransferredP':22s} | {r_tr_reg['median_drop_20']:10.3e} | {r_tr_reg['iqr_drop_20']:9.2e} | "
        f"{r_tr_reg['median_q']:6.3f} | {r_tr_reg['median_lr_mult']:6.2f} | "
        f"{int(r_tr_reg['grad_evals']):6d} | {int(r_tr_reg['probe_evals']):6d} | {r_tr_reg['median_ms']:8.1f}",
        flush=True,
    )
    results["tasks"]["regime_moving_64"] = reg_res

    # ------------------------------------------------------------------
    # 3. Small 2-Layer Nonlinear MLP Regression (held-out val MSE, train A vs probe B!)
    # ------------------------------------------------------------------
    tune_mlp = make_mlp_instance(seed=999)
    eval_mlp = [make_mlp_instance(seed=100 * s + 31) for s in seeds]
    lrs_mlp = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    lrs_mlp_adam = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]

    print("\n--- Task 3: Small 2-Layer Tanh MLP Regression (d=241, batch A vs probe B, metric = held-out val_mse) ---", flush=True)
    print(f"{'Method':22s} | {'ValMSE':>10s} | {'IQR':>9s} | {'q_mean':>6s} | {'lrMult':>6s} | {'Grads':>6s} | {'Probes':>6s} | {'Time(ms)':>8s}", flush=True)
    print("-" * 96, flush=True)
    mlp_res: Dict[str, Any] = {}
    p_learned_mlp: Optional[torch.Tensor] = None
    for label, mkey, lrg, mgrid in [
        ("SGD", "sgd", lrs_mlp, None),
        ("AdamW", "adamw", lrs_mlp_adam, None),
        ("RGOA_Frozen", "frozen", lrs_mlp, None),
        ("RGOA_SelfApply_NoQ", "self_noq", lrs_mlp, mlrs),
        ("RGOA_SelfApply", "self", lrs_mlp, mlrs),
    ]:
        r_out, p_end = tune_eval_task(run_mlp_stage5, mkey, tune_mlp, eval_mlp, "val_mse", lrg, mgrid)
        if label == "RGOA_SelfApply":
            p_learned_mlp = p_end
        mlp_res[label] = r_out
        print(
            f"{label:22s} | {r_out['median_val_mse']:10.3e} | {r_out['iqr_val_mse']:9.2e} | "
            f"{r_out['median_q']:6.3f} | {r_out['median_lr_mult']:6.2f} | "
            f"{int(r_out['grad_evals']):6d} | {int(r_out['probe_evals']):6d} | {r_out['median_ms']:8.1f}",
            flush=True,
        )
    r_tr_mlp, _ = tune_eval_task(run_mlp_stage5, "frozen", tune_mlp, eval_mlp, "val_mse", lrs_mlp, None, p_init_override=p_learned_mlp)
    mlp_res["RGOA_TransferredP"] = r_tr_mlp
    print(
        f"{'RGOA_TransferredP':22s} | {r_tr_mlp['median_val_mse']:10.3e} | {r_tr_mlp['iqr_val_mse']:9.2e} | "
        f"{r_tr_mlp['median_q']:6.3f} | {r_tr_mlp['median_lr_mult']:6.2f} | "
        f"{int(r_tr_mlp['grad_evals']):6d} | {int(r_tr_mlp['probe_evals']):6d} | {r_tr_mlp['median_ms']:8.1f}",
        flush=True,
    )
    results["tasks"]["mlp_regression"] = mlp_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
