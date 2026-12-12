"""Stage-5B Momentum Benchmark: Testing Momentum Inside the RGOA/GAMD Algebraic Cell.

Directly tests whether adding scale-invariant normalized EMA / Nesterov momentum inside the
exact same Stage-5 self-applying cell closes the severe ill-conditioning gap (`kappa=1000`
quadratics & 32D Rosenbrock) while preserving or improving non-stationary regime switching
and real nonlinear MLP validation MSE!

Methods compared (all LRs tuned strictly on held-out `seed=999`, evaluated on 5 test seeds `0..4`):
  - `SGD`             : Pure tuned SGD
  - `HeavyBall`       : Pure normalized EMA Heavy-Ball (`beta=0.9`, no Weyl/GDA/meta — matched momentum control!)
  - `AdamW`           : Functional AdamW baseline
  - `RGOA_NoMom`      : Stage-5 self-applying cell with `beta=0`
  - `RGOA_FixedBeta`  : Stage-5 self-applying cell with fixed tuned `beta in {0.8, 0.9}`
  - `RGOA_MetaBeta`   : Stage-5 self-applying cell with meta-learned context-adaptive `beta(p, k) in (0, 0.95)`

Saves exact medians, IQRs, learned `beta_mean`, `lr_mult_mean`, grad/probe counts, and wall-clock ms
to `results/rgoa_stage5_momentum.json`.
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
from benchmarks.rgoa.stage5_meta import (
    make_mlp_instance,
    make_rosenbrock_instance,
    mlp_mse,
    rosenbrock_loss,
)
from optimizers.rgoa.memory import ContextEncoder
from optimizers.rgoa.policy import PolicySpec, init_policy_vector
from optimizers.rgoa.recursive import (
    RecursiveConfig,
    build_meta_operator_basis,
    init_recursive_state,
    meta_step,
)
from optimizers.rgoa.weyl import build_operator_basis

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage5_momentum.json"


# ======================================================================
# Runner 1: Static Ill-Conditioned SPD Quadratics (kappa = 1000)
# ======================================================================
def run_quad_mom(
    method: str,
    inst: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    lr: float,
    steps: int = 200,
    beta: float = 0.85,
    meta_lr: float = 0.05,
    nesterov: bool = False,
) -> Dict[str, float]:
    H, x_star, x0 = inst
    x = x0.clone()
    d = x.shape[0]
    loss0 = max(0.5 * float(torch.dot(x - x_star, H @ (x - x_star)).item()), 1e-30)

    def grad_fn(v: torch.Tensor) -> torch.Tensor:
        return H @ (v - x_star)

    def loss_fn(v: torch.Tensor) -> torch.Tensor:
        diff = v - x_star
        return 0.5 * torch.dot(diff, H @ diff)

    t0 = time.perf_counter()
    beta_hist: List[float] = []
    n_grad = 0
    n_probe = 0

    if method == "sgd":
        for _ in range(steps):
            g = grad_fn(x); n_grad += 1
            x = x - lr * g
            if not torch.isfinite(x).all():
                return {"metric": 1e9, "beta_mean": 0.0, "grads": n_grad, "probes": 0, "ms": 0.0}
    elif method == "heavy_ball":
        v = torch.zeros_like(x)
        for _ in range(steps):
            g = grad_fn(x); n_grad += 1
            v = beta * v + (1.0 - beta) * g
            d_dir = (beta * v + (1.0 - beta) * g) if nesterov else v
            x = x - lr * d_dir
            if not torch.isfinite(x).all():
                return {"metric": 1e9, "beta_mean": beta, "grads": n_grad, "probes": 0, "ms": 0.0}
        beta_hist.append(beta)
    elif method == "adamw":
        m1, m2 = torch.zeros_like(x), torch.zeros_like(x)
        for t in range(1, steps + 1):
            g = grad_fn(x); n_grad += 1
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * (g * g)
            x = x - lr * (m1 / (1.0 - 0.9 ** t)) / ((m2 / (1.0 - 0.999 ** t)).sqrt() + 1e-8)
            if not torch.isfinite(x).all():
                return {"metric": 1e9, "beta_mean": 0.9, "grads": n_grad, "probes": 0, "ms": 0.0}
        beta_hist.append(0.9)
    else:
        K, r = 16, 20
        learn_beta = method == "rgoa_meta_beta"
        base_b = 0.0 if method == "rgoa_nomom" else beta
        pspec = PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=False, learn_lr=True,
            learn_beta=learn_beta, beta_max=0.96, nesterov=nesterov, pad_to_multiple=16,
        )
        model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
        meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
        model_enc = ContextEncoder(d=d, r=r, seed=11, spec=model_spec, dtype=torch.float64)
        meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=22, spec=meta_spec, dtype=torch.float64)
        p = init_policy_vector(pspec, init_beta_logit=2.0, dtype=torch.float64)
        state = init_recursive_state(pspec, p)
        cfg = RecursiveConfig(
            model_lr=lr, meta_lr=meta_lr, meta_cadence=4, lambda_reg=1e-3, max_p_step=0.25,
            base_beta_model=base_b, enable_meta_updates=True,
        )
        for _ in range(steps):
            x, p, state, info = meta_step(
                x, p, grad_fn, loss_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc
            )
            beta_hist.append(info["beta"])
            if not info["theta_finite"] or float(torch.linalg.norm(x).item()) > 1e8:
                return {"metric": 1e9, "beta_mean": 0.0, "grads": state.total_grad_evals, "probes": state.total_probe_evals, "ms": 0.0}
        n_grad, n_probe = state.total_grad_evals, state.total_probe_evals

    ms = (time.perf_counter() - t0) * 1000.0
    loss_end = float(loss_fn(x).item())
    return {
        "metric": loss_end / loss0 if math.isfinite(loss_end) else 1e9,
        "beta_mean": float(np.mean(beta_hist)) if beta_hist else 0.0,
        "grads": float(n_grad),
        "probes": float(n_probe),
        "ms": ms,
    }


# ======================================================================
# Runner 2: Extended 32D Nonlinear Rosenbrock
# ======================================================================
def run_rosenbrock_mom(
    method: str,
    inst: Dict[str, Any],
    lr: float,
    steps: int = 250,
    beta: float = 0.85,
    meta_lr: float = 0.05,
    nesterov: bool = False,
) -> Dict[str, float]:
    d = int(inst["d"])
    x = inst["x0"].clone()
    scales = inst["scales"]

    def loss_fn(v: torch.Tensor) -> torch.Tensor:
        return rosenbrock_loss(v, scales)

    def grad_fn(v: torch.Tensor) -> torch.Tensor:
        vv = v.detach().requires_grad_(True)
        return torch.autograd.grad(rosenbrock_loss(vv, scales), vv)[0].detach()

    t0 = time.perf_counter()
    beta_hist: List[float] = []
    n_grad, n_probe = 0, 0

    if method == "sgd":
        for _ in range(steps):
            g = grad_fn(x); n_grad += 1
            x = x - lr * g
            if not torch.isfinite(x).all() or float(torch.linalg.norm(x).item()) > 1e6:
                return {"metric": 1e9, "beta_mean": 0.0, "grads": n_grad, "probes": 0, "ms": 0.0}
    elif method == "heavy_ball":
        v = torch.zeros_like(x)
        for _ in range(steps):
            g = grad_fn(x); n_grad += 1
            v = beta * v + (1.0 - beta) * g
            d_dir = (beta * v + (1.0 - beta) * g) if nesterov else v
            x = x - lr * d_dir
            if not torch.isfinite(x).all() or float(torch.linalg.norm(x).item()) > 1e6:
                return {"metric": 1e9, "beta_mean": beta, "grads": n_grad, "probes": 0, "ms": 0.0}
        beta_hist.append(beta)
    elif method == "adamw":
        m1, m2 = torch.zeros_like(x), torch.zeros_like(x)
        for t in range(1, steps + 1):
            g = grad_fn(x); n_grad += 1
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * (g * g)
            x = x - lr * (m1 / (1.0 - 0.9 ** t)) / ((m2 / (1.0 - 0.999 ** t)).sqrt() + 1e-8)
            if not torch.isfinite(x).all() or float(torch.linalg.norm(x).item()) > 1e6:
                return {"metric": 1e9, "beta_mean": 0.9, "grads": n_grad, "probes": 0, "ms": 0.0}
        beta_hist.append(0.9)
    else:
        K, r = 12, 16
        learn_beta = method == "rgoa_meta_beta"
        base_b = 0.0 if method == "rgoa_nomom" else beta
        pspec = PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=True, learn_lr=True,
            learn_beta=learn_beta, beta_max=0.95, nesterov=nesterov, pad_to_multiple=16,
        )
        model_spec = build_operator_basis(16, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
        meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
        model_enc = ContextEncoder(d=d, r=r, seed=11, spec=model_spec, dtype=torch.float64)
        meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=22, spec=meta_spec, dtype=torch.float64)
        p = init_policy_vector(pspec, init_q_logit=-2.5, init_beta_logit=2.0, dtype=torch.float64)
        state = init_recursive_state(pspec, p)
        cfg = RecursiveConfig(
            model_lr=lr, meta_lr=meta_lr, meta_cadence=4, lambda_reg=1e-3, max_p_step=0.2,
            base_beta_model=base_b, enable_meta_updates=True,
        )
        for _ in range(steps):
            x, p, state, info = meta_step(
                x, p, grad_fn, loss_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc
            )
            beta_hist.append(info["beta"])
            if not info["theta_finite"] or float(torch.linalg.norm(x).item()) > 1e6:
                return {"metric": 1e9, "beta_mean": 0.0, "grads": state.total_grad_evals, "probes": state.total_probe_evals, "ms": 0.0}
        n_grad, n_probe = state.total_grad_evals, state.total_probe_evals

    ms = (time.perf_counter() - t0) * 1000.0
    val = float(loss_fn(x).item())
    return {
        "metric": val if math.isfinite(val) else 1e9,
        "beta_mean": float(np.mean(beta_hist)) if beta_hist else 0.0,
        "grads": float(n_grad),
        "probes": float(n_probe),
        "ms": ms,
    }


# ======================================================================
# Runner 3: Recurring Curvature Regimes (`moving_optima`, d=64)
# ======================================================================
def run_regime_mom(
    method: str,
    inst: Dict[str, Any],
    lr: float,
    beta: float = 0.85,
    meta_lr: float = 0.05,
    nesterov: bool = False,
) -> Dict[str, float]:
    d = int(inst["d"])
    phase_len = int(inst["phase_len"])
    H_list: List[torch.Tensor] = inst["H_list"]
    schedule: List[Tuple[int, bool]] = inst["schedule"]
    phase_xstars: List[torch.Tensor] = inst["phase_xstars"]
    x = inst["x0"].clone()

    t0 = time.perf_counter()
    beta_hist: List[float] = []
    n_grad, n_probe = 0, 0
    v_hb = torch.zeros_like(x)
    m1, m2, t_adam = torch.zeros_like(x), torch.zeros_like(x), 0

    K, r = 16, 20
    learn_beta = method == "rgoa_meta_beta"
    base_b = 0.0 if method == "rgoa_nomom" else beta
    pspec = PolicySpec(
        K=K, r=r, delta=0.8, q_max=0.85, learn_q=False, learn_lr=True,
        learn_beta=learn_beta, beta_max=0.95, nesterov=nesterov, pad_to_multiple=16,
    )
    model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    model_enc = ContextEncoder(d=d, r=r, seed=321, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=654, spec=meta_spec, dtype=torch.float64)
    p = init_policy_vector(pspec, init_mem_logit=0.5, init_sec_logit=0.5, init_beta_logit=1.0, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(
        model_lr=lr, meta_lr=meta_lr, meta_cadence=2, lambda_reg=1e-3, max_p_step=0.25,
        gamma_model=0.002, rho_model=0.8, base_beta_model=base_b, enable_meta_updates=True,
    )

    revisit_20: List[float] = []
    for p_idx, (r_id, is_revisit) in enumerate(schedule):
        H, xs = H_list[r_id], phase_xstars[p_idx]
        loss_fn = lambda v: 0.5 * torch.dot(v - xs, H @ (v - xs))
        grad_fn = lambda v: H @ (v - xs)

        loss_start = max(float(loss_fn(x).item()), 1e-30)
        l20 = loss_start
        for step_i in range(phase_len):
            if step_i == 20:
                l20 = float(loss_fn(x).item())
            if method == "sgd":
                g = grad_fn(x); n_grad += 1
                x = x - lr * g
            elif method == "heavy_ball":
                g = grad_fn(x); n_grad += 1
                v_hb = beta * v_hb + (1.0 - beta) * g
                d_dir = (beta * v_hb + (1.0 - beta) * g) if nesterov else v_hb
                x = x - lr * d_dir
                beta_hist.append(beta)
            elif method == "adamw":
                t_adam += 1
                g = grad_fn(x); n_grad += 1
                m1 = 0.9 * m1 + 0.1 * g
                m2 = 0.999 * m2 + 0.001 * (g * g)
                x = x - lr * (m1 / (1.0 - 0.9 ** t_adam)) / ((m2 / (1.0 - 0.999 ** t_adam)).sqrt() + 1e-8)
                beta_hist.append(0.9)
            else:
                x, p, state, info = meta_step(
                    x, p, grad_fn, loss_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc
                )
                beta_hist.append(info["beta"])
            if not torch.isfinite(x).all() or float(torch.linalg.norm(x).item()) > 1e7:
                return {"metric": 1e9, "beta_mean": 0.0, "grads": float(n_grad), "probes": float(n_probe), "ms": 0.0}
        if is_revisit:
            revisit_20.append(max(l20 / loss_start, 1e-30))

    if method not in ("sgd", "heavy_ball", "adamw"):
        n_grad, n_probe = state.total_grad_evals, state.total_probe_evals
    ms = (time.perf_counter() - t0) * 1000.0
    gmean = float(math.exp(float(np.mean(np.log(revisit_20))))) if revisit_20 else 1.0
    return {
        "metric": gmean,
        "beta_mean": float(np.mean(beta_hist)) if beta_hist else 0.0,
        "grads": float(n_grad),
        "probes": float(n_probe),
        "ms": ms,
    }


# ======================================================================
# Runner 4: Small 2-Layer Tanh MLP Regression (held-out val_mse!)
# ======================================================================
def run_mlp_mom(
    method: str,
    inst: Dict[str, Any],
    lr: float,
    steps: int = 200,
    batch_size: int = 64,
    beta: float = 0.85,
    meta_lr: float = 0.05,
    nesterov: bool = False,
) -> Dict[str, float]:
    d_in, d_hid, d_model = int(inst["d_in"]), int(inst["d_hid"]), int(inst["d_model"])
    X_tr, y_tr, X_val, y_val = inst["X_tr"], inst["y_tr"], inst["X_val"], inst["y_val"]
    n_tr = X_tr.shape[0]
    theta = inst["theta0"].clone()
    gen_b = torch.Generator().manual_seed(int(inst["batch_seed"]))

    t0 = time.perf_counter()
    beta_hist: List[float] = []
    n_grad, n_probe = 0, 0
    v_hb = torch.zeros_like(theta)
    m1, m2 = torch.zeros_like(theta), torch.zeros_like(theta)

    K, r = 12, 16
    learn_beta = method == "rgoa_meta_beta"
    base_b = 0.0 if method == "rgoa_nomom" else beta
    pspec = PolicySpec(
        K=K, r=r, delta=0.8, q_max=0.85, learn_q=True, learn_lr=True,
        learn_beta=learn_beta, beta_max=0.95, nesterov=nesterov, pad_to_multiple=16,
    )
    model_spec = build_operator_basis(32, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)
    model_enc = ContextEncoder(d=d_model, r=r, seed=71, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=72, spec=meta_spec, dtype=torch.float64)
    p = init_policy_vector(pspec, init_q_logit=-2.5, init_beta_logit=1.5, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(
        model_lr=lr, meta_lr=meta_lr, meta_cadence=4, lambda_reg=1e-3, max_p_step=0.2,
        base_beta_model=base_b, enable_meta_updates=True,
    )

    for step in range(1, steps + 1):
        idx_A = torch.randint(0, n_tr, (batch_size,), generator=gen_b)
        idx_B = torch.randint(0, n_tr, (batch_size,), generator=gen_b)
        XA, yA = X_tr[idx_A], y_tr[idx_A]
        XB, yB = X_tr[idx_B], y_tr[idx_B]

        def grad_A(v: torch.Tensor) -> torch.Tensor:
            vv = v.detach().requires_grad_(True)
            return torch.autograd.grad(mlp_mse(vv, XA, yA, d_in, d_hid), vv)[0].detach()

        def probe_B(v: torch.Tensor) -> torch.Tensor:
            return mlp_mse(v, XB, yB, d_in, d_hid)

        if method == "sgd":
            g = grad_A(theta); n_grad += 1
            theta = theta - lr * g
        elif method == "heavy_ball":
            g = grad_A(theta); n_grad += 1
            v_hb = beta * v_hb + (1.0 - beta) * g
            d_dir = (beta * v_hb + (1.0 - beta) * g) if nesterov else v_hb
            theta = theta - lr * d_dir
            beta_hist.append(beta)
        elif method == "adamw":
            g = grad_A(theta); n_grad += 1
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * (g * g)
            theta = theta - lr * (m1 / (1.0 - 0.9 ** step)) / ((m2 / (1.0 - 0.999 ** step)).sqrt() + 1e-8)
            beta_hist.append(0.9)
        else:
            theta, p, state, info = meta_step(
                theta, p, grad_A, probe_B, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc,
                same_batch_grad_fn=(grad_A if step % 4 == 0 else None),
            )
            beta_hist.append(info["beta"])

        if not torch.isfinite(theta).all() or float(torch.linalg.norm(theta).item()) > 1e5:
            return {"metric": 1e9, "beta_mean": 0.0, "grads": float(n_grad), "probes": float(n_probe), "ms": 0.0}

    if method not in ("sgd", "heavy_ball", "adamw"):
        n_grad, n_probe = state.total_grad_evals, state.total_probe_evals
    ms = (time.perf_counter() - t0) * 1000.0
    val = float(mlp_mse(theta, X_val, y_val, d_in, d_hid).item())
    return {
        "metric": val if math.isfinite(val) else 1e9,
        "beta_mean": float(np.mean(beta_hist)) if beta_hist else 0.0,
        "grads": float(n_grad),
        "probes": float(n_probe),
        "ms": ms,
    }


def tune_eval(
    runner: Callable[..., Dict[str, float]],
    method: str,
    tune_inst: Any,
    eval_insts: List[Any],
    lr_grid: List[float],
    cfg_grid: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    cfgs = cfg_grid if cfg_grid else [{}]
    best_sc = float("inf")
    best_lr = lr_grid[0]
    best_kw: Dict[str, Any] = cfgs[0]
    for kw in cfgs:
        for lr in lr_grid:
            r = runner(method, tune_inst, lr=lr, **kw)
            if r["metric"] < best_sc:
                best_sc = r["metric"]
                best_lr = lr
                best_kw = kw

    runs = [runner(method, inst, lr=best_lr, **best_kw) for inst in eval_insts]
    vals = np.array([r["metric"] for r in runs], dtype=np.float64)
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    return {
        "best_lr": best_lr,
        "best_kw": best_kw,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "beta_mean": float(np.median([r["beta_mean"] for r in runs])),
        "grads": float(np.median([r["grads"] for r in runs])),
        "probes": float(np.median([r["probes"] for r in runs])),
        "ms": float(np.median([r["ms"] for r in runs])),
    }


def main() -> None:
    seeds = [0, 1, 2, 3, 4]
    spec_64 = build_operator_basis(32, 16, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)

    tasks = [
        (
            "quad_k1000_weyl",
            "rel_gap (200 steps)",
            run_quad_mom,
            make_spd_quadratic(64, 1000.0, "weyl_aligned", seed=999, block_size=32),
            [make_spd_quadratic(64, 1000.0, "weyl_aligned", seed=100 * s + 7, block_size=32) for s in seeds],
            [1e-3, 1.9e-3, 3e-3, 1e-2, 2e-2, 3e-2, 5e-2, 1e-1, 2e-1],
            [1e-2, 3e-2, 1e-1, 3e-1, 1.0],
        ),
        (
            "quad_k1000_block",
            "rel_gap (200 steps)",
            run_quad_mom,
            make_spd_quadratic(64, 1000.0, "block_coupled", seed=999, block_size=32),
            [make_spd_quadratic(64, 1000.0, "block_coupled", seed=100 * s + 7, block_size=32) for s in seeds],
            [1e-3, 1.9e-3, 3e-3, 1e-2, 2e-2, 3e-2, 5e-2, 1e-1],
            [1e-2, 3e-2, 1e-1, 3e-1, 1.0],
        ),
        (
            "rosenbrock_32",
            "final_loss (250 steps)",
            run_rosenbrock_mom,
            make_rosenbrock_instance(32, seed=999),
            [make_rosenbrock_instance(32, seed=100 * s + 17) for s in seeds],
            [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
            [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
        ),
        (
            "regime_moving_64",
            "revisit drop@20",
            run_regime_mom,
            make_track_instance("moving_optima", 64, 32, 100.0, spec_64, seed=999, phase_len=35),
            [make_track_instance("moving_optima", 64, 32, 100.0, spec_64, seed=100 * s + 13, phase_len=35) for s in seeds],
            [1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1],
            [3e-2, 1e-1, 3e-1, 1.0],
        ),
        (
            "mlp_regression",
            "held-out ValMSE (200 steps)",
            run_mlp_mom,
            make_mlp_instance(seed=999),
            [make_mlp_instance(seed=100 * s + 31) for s in seeds],
            [1e-2, 3e-2, 1e-1, 3e-1, 6e-1],
            [3e-3, 1e-2, 3e-2, 1e-1],
        ),
    ]

    results: Dict[str, Any] = {"seeds": seeds, "tasks": {}}
    print("=" * 124)
    print("RGOA STAGE-5B MOMENTUM BENCHMARK: Algebraic Cell + Normalized EMA / Nesterov / Meta-Beta (5 held-out test seeds)")
    print("=" * 124)

    for tname, mdesc, runner, t_inst, e_insts, lrg, lrg_adam in tasks:
        print(f"\n--- Task: {tname} ({mdesc}, lower=better) ---", flush=True)
        print(f"{'Method':20s} | {'Median':>10s} | {'IQR':>9s} | {'beta':>6s} | {'BestLR':>7s} | {'Grads':>5s} | {'Probes':>6s} | {'Time(ms)':>8s}", flush=True)
        print("-" * 92, flush=True)

        methods_spec = [
            ("SGD", "sgd", lrg, None),
            ("HeavyBall", "heavy_ball", lrg, [{"beta": 0.85, "nesterov": False}, {"beta": 0.9, "nesterov": False}, {"beta": 0.9, "nesterov": True}]),
            ("AdamW", "adamw", lrg_adam, None),
            ("RGOA_NoMom", "rgoa_nomom", lrg, [{"meta_lr": 0.05}, {"meta_lr": 0.2}]),
            ("RGOA_FixedBeta", "rgoa_fixed_beta", lrg, [{"beta": 0.85, "nesterov": False, "meta_lr": 0.05}, {"beta": 0.9, "nesterov": False, "meta_lr": 0.05}, {"beta": 0.9, "nesterov": True, "meta_lr": 0.05}]),
            ("RGOA_MetaBeta", "rgoa_meta_beta", lrg, [{"nesterov": False, "meta_lr": 0.1}, {"nesterov": True, "meta_lr": 0.1}]),
        ]
        tres: Dict[str, Any] = {}
        for label, mkey, grid, cgrid in methods_spec:
            out = tune_eval(runner, mkey, t_inst, e_insts, grid, cgrid)
            tres[label] = out
            print(
                f"{label:20s} | {out['median']:10.3e} | {out['iqr']:9.2e} | {out['beta_mean']:6.3f} | "
                f"{out['best_lr']:7.4f} | {int(out['grads']):5d} | {int(out['probes']):6d} | {out['ms']:8.1f}",
                flush=True,
            )
        results["tasks"][tname] = tres

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
