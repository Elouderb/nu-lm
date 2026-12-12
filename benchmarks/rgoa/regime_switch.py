"""Stage 4 Benchmark: Recurring Curvature Regimes — GDA Associative Curvature Memory (Section 4 & 8).

Tests Hypothesis H3 (GDA associative curvature memory improves recovery across recurring curvature regimes
after charging memory compute honestly, compared to No Memory, matched-size EMA, SGD, and AdamW).

Tracks implemented (per Section 8 of `rgoa_optimizer_handoff.md`):
  1. `equal_optima`:        A -> B -> C -> A -> B -> C -> D with SHARED optimum x* (isolates pure curvature recall)
  2. `moving_optima`:       A -> B -> C -> A -> B -> C -> D with fresh x*_p per phase (tests tracking + recall)
  3. `randomized_schedule`: 10-phase randomized draws from {A, B, C} + unseen D injection (tests non-periodic recall)

Methods compared (all LR tuned cleanly on held-out seed=999, evaluated on 5 independent test seeds 0..4):
  - `SGD`                : Tuned SGD baseline
  - `AdamW`              : Tuned functional AdamW baseline
  - `Weyl_NoMem`         : Instantaneous/short-window Weyl secant only (forgets previous regimes)
  - `Weyl_EMA`           : Matched-size slow coefficient EMA (no associative key indexing)
  - `Weyl_GDA_noRot`     : GDA associative memory (Omega=0, zero-oracle sign-invariant ContextEncoder, historical-key write)
  - `Weyl_GDA_Rot`       : GDA associative memory with transition-plane rotation Omega = w*(k_{t-1} k_t^T - k_t k_{t-1}^T)
  - `Weyl_GDA_OracleKey` : DIAGNOSTIC UPPER BOUND ONLY — feeds exact one-hot regime key to GDA (clearly labeled!)

Metrics logged per method & track:
  - `revisit_drop_10` / `revisit_drop_20`: geometric-mean relative loss drop f(t+10)/f(t) and f(t+20)/f(t)
    immediately after switching BACK to previously visited regimes (A, B, C) — lower is faster recovery!
  - `unseen_D_drop_20`: relative loss drop over first 20 steps of unseen regime D (tests zero-catastrophic-poisoning!)
  - `recall_cos_at_switch`: cosine similarity between recalled c_mem on step 0 of returning to A/B/C and
    the regime's true converged Weyl curvature vector c_true_R (measured BEFORE any new secant in that phase!)
  - `final_rel_gap`: geometric-mean end-of-phase relative loss drop across all revisited phases
  - `median_ms`: exact end-to-end wall-clock runtime (charging all encoder & GDA memory compute!)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from optimizers.rgoa.cell import CellControls, update_cell
from optimizers.rgoa.memory import (
    ContextEncoder,
    SimplexGDAConfig,
    combine_memory_coeffs,
    gda_write,
    init_simplex_gda,
    memory_read,
    normalize_key,
    simplex_gda_read,
    simplex_gda_write,
)
from optimizers.rgoa.secant import fit_secant
from optimizers.rgoa.weyl import (
    OperatorBasisSpec,
    build_operator_basis,
    dense_B_matrix,
    project_l1_ball,
)

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage4_regime_switch.json"


def make_distinct_weyl_regimes(
    d: int,
    block_size: int,
    kappa: float,
    spec: OperatorBasisSpec,
    seed: int,
    n_regimes: int = 4,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Generate `n_regimes` (A, B, C, D) genuinely distinct SPD Weyl-structured Hessians.

    Each regime draws its inverse-curvature generator from a disjoint (or near-orthogonal) slice
    of non-identity Weyl basis operators so H_A, H_B, H_C, H_D have markedly different eigenvectors
    and high-curvature subspaces. Returns (H_list, c_true_list).
    """
    gen = torch.Generator().manual_seed(seed)
    K = spec.K
    # Partition non-identity basis indices across regimes for genuinely distinct curvature geometry
    start_idx = 1 if (spec.pairs is not None and spec.pairs[0] == (0, 0)) else 0
    avail = list(range(start_idx, K))
    perm = torch.randperm(len(avail), generator=gen).tolist()
    avail = [avail[i] for i in perm]

    H_list: List[torch.Tensor] = []
    c_list: List[torch.Tensor] = []
    chunk = max(len(avail) // n_regimes, 2)

    for r_idx in range(n_regimes):
        c_raw = torch.zeros(K, dtype=torch.float64)
        idxs = avail[(r_idx * chunk) % len(avail) : (r_idx * chunk) % len(avail) + chunk]
        if len(idxs) < 2:
            idxs = avail[:2]
        vals = torch.randn(len(idxs), generator=gen, dtype=torch.float64)
        # Ensure strong nonzero contrast
        vals = vals + 0.5 * torch.sign(vals + 1e-6)
        for ii, j in enumerate(idxs):
            c_raw[j] = vals[ii]
        c_raw = project_l1_ball(c_raw * 2.0, 0.80)
        B_inv = dense_B_matrix(c_raw, spec, d, eps=1e-4)
        H_raw = torch.linalg.inv(B_inv)
        H_raw = 0.5 * (H_raw + H_raw.T)
        ev, Q = torch.linalg.eigh(H_raw)
        ev_lo, ev_hi = float(ev.min().item()), float(ev.max().item())
        ev_norm = (ev - ev_lo) / max(ev_hi - ev_lo, 1e-12)
        ev_scaled = torch.exp(ev_norm * math.log(kappa))
        H = (Q * ev_scaled.unsqueeze(0)) @ Q.T
        H = 0.5 * (H + H.T)
        H_list.append(H)
        c_list.append(c_raw)
    return H_list, c_list


def build_schedule(track: str, seed: int, phase_len: int = 35) -> List[Tuple[int, bool]]:
    """Return list of (regime_id, is_revisit) tuples for each phase.

    Regimes: 0=A, 1=B, 2=C, 3=D (unseen).
    """
    if track in ("equal_optima", "moving_optima"):
        seq = [0, 1, 2, 0, 1, 2, 3]
    elif track == "randomized_schedule":
        rng = np.random.default_rng(seed + 1000)
        # Guarantee each of A, B, C appears in first 3 phases, then 6 random revisits from {0,1,2}, then unseen D
        first3 = list(rng.permutation([0, 1, 2]))
        revisits = []
        prev = first3[-1]
        for _ in range(6):
            choices = [r for r in (0, 1, 2) if r != prev]
            nxt = int(rng.choice(choices))
            revisits.append(nxt)
            prev = nxt
        seq = first3 + revisits + [3]
    else:
        raise ValueError(f"Unknown track: {track!r}")

    seen = set()
    out: List[Tuple[int, bool]] = []
    for r in seq:
        out.append((r, r in seen))
        seen.add(r)
    return out


def make_track_instance(
    track: str,
    d: int,
    block_size: int,
    kappa: float,
    spec: OperatorBasisSpec,
    seed: int,
    phase_len: int = 35,
) -> Dict[str, object]:
    """Create a complete deterministic regime-switching problem instance."""
    H_list, c_true_list = make_distinct_weyl_regimes(d, block_size, kappa, spec, seed=seed, n_regimes=4)
    schedule = build_schedule(track, seed=seed, phase_len=phase_len)
    gen = torch.Generator().manual_seed(seed + 777)

    x_star_base = torch.randn(d, generator=gen, dtype=torch.float64)
    x0 = x_star_base + torch.randn(d, generator=gen, dtype=torch.float64)

    phase_xstars: List[torch.Tensor] = []
    for p_idx, (r_id, _) in enumerate(schedule):
        if track == "equal_optima":
            phase_xstars.append(x_star_base)
        else:
            # Fresh non-zero optimum shifted cleanly per phase so every switch has O(1) fresh energy!
            phase_xstars.append(x_star_base + 1.5 * torch.randn(d, generator=gen, dtype=torch.float64))

    return {
        "track": track,
        "d": d,
        "phase_len": phase_len,
        "H_list": H_list,
        "c_true_list": c_true_list,
        "schedule": schedule,
        "phase_xstars": phase_xstars,
        "x0": x0,
    }


def _quad_fg(H: torch.Tensor, x_star: torch.Tensor, x: torch.Tensor) -> Tuple[float, torch.Tensor]:
    diff = x - x_star
    g = H @ diff
    return 0.5 * float(torch.dot(diff, g).item()), g


def run_regime_trajectory(
    method: str,
    inst: Dict[str, object],
    lr: float,
    spec: OperatorBasisSpec,
    r_key: int = 20,
    delta: float = 0.8,
    eps: float = 1e-4,
    gamma: float = 0.005,
    rho: float = 0.8,
    alpha_mem: float = 0.85,
    rot_strength: float = 0.15,
    ema_beta: float = 0.08,
    secant_window: int = 4,
    use_weyl_key: bool = True,
    novelty_thresh: float = 0.45,
) -> Dict[str, float]:
    """Run one complete multi-phase regime-switching trajectory and measure post-switch recovery."""
    d = int(inst["d"])
    phase_len = int(inst["phase_len"])
    H_list: List[torch.Tensor] = inst["H_list"]            # type: ignore[assignment]
    c_true_list: List[torch.Tensor] = inst["c_true_list"]  # type: ignore[assignment]
    schedule: List[Tuple[int, bool]] = inst["schedule"]    # type: ignore[assignment]
    phase_xstars: List[torch.Tensor] = inst["phase_xstars"]  # type: ignore[assignment]
    x = inst["x0"].clone()                                 # type: ignore[union-attr]

    K = spec.K
    m_ones = torch.ones(d, dtype=torch.float64)

    # Optimizer states
    m1 = torch.zeros_like(x)
    m2 = torch.zeros_like(x)
    t_adam = 0

    c_fast = torch.zeros(K, dtype=torch.float64)
    c_ema = torch.zeros(K, dtype=torch.float64)
    S = torch.zeros(K, r_key, dtype=torch.float64)
    sgda_cfg = SimplexGDAConfig(
        n_slots=8, gamma_hit=gamma, gamma_miss=1e-4, rho_hit=rho, temp=0.06,
        novelty_thresh=novelty_thresh, proto_lr=0.15, hard_snap=True,
    )
    sgda_state = init_simplex_gda(K, r_key, n_slots=8, dtype=torch.float64)
    prev_p_focus: Optional[torch.Tensor] = None
    encoder = ContextEncoder(
        d=d,
        r=r_key,
        seed=321,
        include_scalars=True,
        spec=(spec if use_weyl_key else None),
        dtype=torch.float64,
    )

    # Fixed orthogonal one-hot oracle keys (ONLY used when method == "gda_oracle")
    oracle_keys = torch.eye(r_key, dtype=torch.float64)

    prev_x: Optional[torch.Tensor] = None
    prev_g: Optional[torch.Tensor] = None
    prev_k: Optional[torch.Tensor] = None
    hist_grams: List[tuple] = []
    last_curv_ratio = 1.0
    last_sec_res = 1.0

    revisit_drops_10: List[float] = []
    revisit_drops_20: List[float] = []
    revisit_drops_end: List[float] = []
    unseen_d_drops_20: List[float] = []
    recall_cosines: List[float] = []

    t0 = time.perf_counter()

    for p_idx, (r_id, is_revisit) in enumerate(schedule):
        H = H_list[r_id]
        x_star = phase_xstars[p_idx]

        # Track phase-start loss
        loss_start, _ = _quad_fg(H, x_star, x)
        loss_start = max(loss_start, 1e-30)
        loss_10 = loss_start
        loss_20 = loss_start

        for step_in_phase in range(phase_len):
            loss_cur, g = _quad_fg(H, x_star, x)
            if step_in_phase == 10:
                loss_10 = loss_cur
            elif step_in_phase == 20:
                loss_20 = loss_cur

            if method == "sgd":
                x = x - lr * g
            elif method == "adamw":
                t_adam += 1
                m1 = 0.9 * m1 + 0.1 * g
                m2 = 0.999 * m2 + 0.001 * (g * g)
                x = x - lr * (m1 / (1.0 - 0.9 ** t_adam)) / ((m2 / (1.0 - 0.999 ** t_adam)).sqrt() + 1e-8)
            else:
                # 1. Local secant observation from (prev_x, prev_g) -> (x, g) (NO oracle switch flag!)
                c_targ = None
                if prev_x is not None and prev_g is not None:
                    dx = x - prev_x
                    dy = g - prev_g
                    # Compute 1-step instantaneous secant residual/ratio for context & reliability
                    dx_n = float(torch.linalg.norm(dx).item())
                    dy_n = float(torch.linalg.norm(dy).item())
                    if dx_n > 1e-12 and dy_n > 1e-12:
                        last_curv_ratio = dy_n / dx_n

                    # Fit against short sliding window (cleared naturally if curvature turns non-positive at switch!)
                    c_fit, diag, gr = fit_secant(
                        dx, dy, m_ones, spec, eps=eps, delta=delta,
                        scale_normalize=False, per_block=False,
                        cached_grams=hist_grams, return_gram_rhs=True,
                    )
                    if diag.accepted and gr is not None:
                        last_sec_res = diag.rel_res_after
                        c_targ = c_fit
                        hist_grams.append(gr)
                        if len(hist_grams) > secant_window - 1:
                            hist_grams.pop(0)
                        c_fast = project_l1_ball(0.5 * c_fast + 0.5 * c_fit, delta)
                        c_ema = project_l1_ball((1.0 - ema_beta) * c_ema + ema_beta * c_fit, delta)
                    else:
                        # Unreliable secant (e.g. exact regime transition step!): drop stale window!
                        hist_grams.clear()

                # 2. Encode current context key k_t (zero oracle unless method == "gda_oracle")
                if method == "gda_oracle":
                    k_cur = oracle_keys[r_id]
                elif method in ("gda_norot", "gda_rot", "simplex_gda"):
                    k_cur = encoder.encode(x, g, prev_g=prev_g, curv_ratio=last_curv_ratio, secant_res=last_sec_res)
                else:
                    k_cur = None

                # 3. Historical-key GDA write (Section 3): write secant target against k_{t-1}!
                if method == "simplex_gda" and c_targ is not None and prev_k is not None and prev_p_focus is not None:
                    sgda_state = simplex_gda_write(sgda_state, prev_k, c_targ, prev_p_focus, sgda_cfg)
                elif method in ("gda_norot", "gda_rot", "gda_oracle") and c_targ is not None and prev_k is not None:
                    if method == "gda_rot" and k_cur is not None:
                        a_rot = rot_strength * prev_k
                        b_rot = k_cur
                        S = gda_write(S, prev_k, c_targ, gamma=gamma, rho=rho, h=1.0, a=a_rot, b=b_rot)
                    else:
                        S = gda_write(S, prev_k, c_targ, gamma=gamma, rho=rho, h=1.0)

                # 4. Assemble preconditioner coefficients c_use
                cur_p_focus: Optional[torch.Tensor] = None
                if method == "no_mem":
                    c_use = c_fast
                elif method == "ema":
                    c_use = c_ema
                elif method in ("gda_norot", "gda_rot", "gda_oracle", "simplex_gda"):
                    assert k_cur is not None
                    if method == "simplex_gda":
                        c_mem, cur_p_focus = simplex_gda_read(sgda_state, k_cur, sgda_cfg)
                    else:
                        c_mem = memory_read(S, k_cur)
                    # Record step-0 regime recall accuracy BEFORE any secant in this revisited phase!
                    if step_in_phase == 0 and is_revisit:
                        c_ref = c_true_list[r_id]
                        n_m = float(torch.linalg.norm(c_mem).item())
                        n_r = float(torch.linalg.norm(c_ref).item())
                        cos_rec = float(torch.dot(c_mem, c_ref).item() / (n_m * n_r)) if (n_m > 1e-12 and n_r > 1e-12) else 0.0
                        recall_cosines.append(cos_rec)
                    c_use = combine_memory_coeffs((1.0 - alpha_mem) * c_fast, c_mem, alpha_mem=alpha_mem, delta=delta)
                else:
                    raise ValueError(f"Unknown method: {method!r}")

                # Record step-0 cosine for non-GDA baselines too (comparing their carried c_use to c_true_R!)
                if step_in_phase == 0 and is_revisit and method in ("no_mem", "ema"):
                    c_ref = c_true_list[r_id]
                    n_m = float(torch.linalg.norm(c_use).item())
                    n_r = float(torch.linalg.norm(c_ref).item())
                    cos_rec = float(torch.dot(c_use, c_ref).item() / (n_m * n_r)) if (n_m > 1e-12 and n_r > 1e-12) else 0.0
                    recall_cosines.append(cos_rec)

                prev_x = x.clone()
                prev_g = g.clone()
                prev_k = k_cur
                prev_p_focus = cur_p_focus
                ctrl = CellControls(lr=lr, c=c_use, q=0.0, s=1.0, eps=eps, delta=delta, variant="v1")
                x = update_cell(x, g, ctrl, spec=spec)

            if not torch.isfinite(x).all():
                return {
                    "revisit_drop_10": 1e9,
                    "revisit_drop_20": 1e9,
                    "revisit_drop_end": 1e9,
                    "unseen_D_drop_20": 1e9,
                    "recall_cos": 0.0,
                    "ms": 0.0,
                    "diverged": 1.0,
                }

        loss_end, _ = _quad_fg(H, x_star, x)
        if is_revisit:
            revisit_drops_10.append(max(loss_10 / loss_start, 1e-30))
            revisit_drops_20.append(max(loss_20 / loss_start, 1e-30))
            revisit_drops_end.append(max(loss_end / loss_start, 1e-30))
        elif r_id == 3:
            unseen_d_drops_20.append(max(loss_20 / loss_start, 1e-30))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gmean = lambda arr: float(math.exp(float(np.mean(np.log(arr))))) if arr else 1.0
    return {
        "revisit_drop_10": gmean(revisit_drops_10),
        "revisit_drop_20": gmean(revisit_drops_20),
        "revisit_drop_end": gmean(revisit_drops_end),
        "unseen_D_drop_20": gmean(unseen_d_drops_20),
        "recall_cos": float(np.mean(recall_cosines)) if recall_cosines else 0.0,
        "ms": elapsed_ms,
        "diverged": 0.0,
    }


def tune_and_eval_track(
    method: str,
    tune_inst: Dict[str, object],
    eval_insts: List[Dict[str, object]],
    spec: OperatorBasisSpec,
    lr_grid: List[float],
    extra_grid: Optional[List[Dict[str, float]]] = None,
) -> Dict[str, object]:
    """Tune LR (and memory hyperparams if given) strictly on held-out seed=999, then evaluate on 5 test seeds."""
    configs = extra_grid if extra_grid else [{}]
    best_score = float("inf")
    best_lr = lr_grid[0]
    best_kw: Dict[str, float] = configs[0]

    for kw in configs:
        for lr in lr_grid:
            r = run_regime_trajectory(method, tune_inst, lr=lr, spec=spec, **kw)
            # Tune on post-switch 20-step recovery (the core H3 objective!)
            score = r["revisit_drop_20"]
            if score < best_score:
                best_score = score
                best_lr = lr
                best_kw = kw

    runs = [run_regime_trajectory(method, inst, lr=best_lr, spec=spec, **best_kw) for inst in eval_insts]
    d10 = np.array([r["revisit_drop_10"] for r in runs], dtype=np.float64)
    d20 = np.array([r["revisit_drop_20"] for r in runs], dtype=np.float64)
    dend = np.array([r["revisit_drop_end"] for r in runs], dtype=np.float64)
    unseen = np.array([r["unseen_D_drop_20"] for r in runs], dtype=np.float64)
    rcos = np.array([r["recall_cos"] for r in runs], dtype=np.float64)
    ms = np.array([r["ms"] for r in runs], dtype=np.float64)

    q25, q50, q75 = np.percentile(d20, [25, 50, 75])
    return {
        "best_lr": best_lr,
        "best_kw": best_kw,
        "median_drop_10": float(np.median(d10)),
        "median_drop_20": float(q50),
        "iqr_drop_20": float(q75 - q25),
        "median_drop_end": float(np.median(dend)),
        "median_unseen_D_20": float(np.median(unseen)),
        "median_recall_cos": float(np.median(rcos)),
        "median_ms": float(np.median(ms)),
    }


def main() -> None:
    d, blk, kappa, K = 64, 32, 100.0, 16
    phase_len = 35
    seeds = [0, 1, 2, 3, 4]
    tracks = ("equal_optima", "moving_optima", "randomized_schedule")

    # Use trace-free Weyl dictionary (all 16 slots dedicate 100% of ||c||_1 <= delta to directional curvature!)
    spec = build_operator_basis(blk, K, kind="weyl", include_identity=False, seed=42, dtype=torch.float64)

    lr_grid_gd = [3e-3, 1e-2, 1.5e-2, 1.9e-2, 3e-2, 5e-2, 8e-2]
    lr_grid_adam = [1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    ema_grid = [{"ema_beta": 0.05}, {"ema_beta": 0.15}, {"ema_beta": 0.35}]
    gda_grid = [
        {"gamma": 0.002, "rho": 0.5, "alpha_mem": 0.5},
        {"gamma": 0.002, "rho": 0.8, "alpha_mem": 0.85},
        {"gamma": 0.005, "rho": 1.0, "alpha_mem": 1.0},
    ]
    gda_rot_grid = [
        {"gamma": 0.002, "rho": 0.5, "alpha_mem": 0.5, "rot_strength": 0.1},
        {"gamma": 0.002, "rho": 0.8, "alpha_mem": 0.85, "rot_strength": 0.15},
        {"gamma": 0.005, "rho": 1.0, "alpha_mem": 1.0, "rot_strength": 0.1},
    ]

    sgda_grid = [
        {"gamma": 0.005, "rho": 0.8, "alpha_mem": 0.85, "novelty_thresh": 0.35},
        {"gamma": 0.005, "rho": 0.8, "alpha_mem": 0.85, "novelty_thresh": 0.55},
        {"gamma": 0.005, "rho": 1.0, "alpha_mem": 1.0, "novelty_thresh": 0.45},
    ]

    results: Dict[str, object] = {"d": d, "block_size": blk, "kappa": kappa, "K": K, "phase_len": phase_len, "seeds": seeds, "tracks": {}}

    print("=" * 136)
    print("RGOA STAGE 4B BENCHMARK: GDA vs SIMPLEX x SPLIT-GDA CURVATURE MEMORY ON RECURRING REGIMES (5 seeds, lower = faster recovery)")
    print("=" * 136)

    for track in tracks:
        tune_inst = make_track_instance(track, d, blk, kappa, spec, seed=999, phase_len=phase_len)
        eval_insts = [make_track_instance(track, d, blk, kappa, spec, seed=100 * s + 13, phase_len=phase_len) for s in seeds]

        track_res: Dict[str, object] = {}
        methods_spec = [
            ("Weyl_NoMem", "no_mem", lr_grid_gd, None),
            ("Weyl_EMA", "ema", lr_grid_gd, ema_grid),
            ("Weyl_GDA_noRot", "gda_norot", lr_grid_gd, gda_grid),
            ("Weyl_SimplexGDA", "simplex_gda", lr_grid_gd, sgda_grid),
            ("Weyl_GDA_OracleKey[DIAG]", "gda_oracle", lr_grid_gd, gda_grid),
        ]

        print(f"\n--- Track: {track} (d={d}, kappa={int(kappa)}, phase_len={phase_len}) ---", flush=True)
        print(f"{'Method':26s} | {'Drop@10':>10s} | {'Drop@20':>10s} | {'Drop@End':>10s} | {'UnseenD@20':>10s} | {'RecallCos':>9s} | {'Time(ms)':>8s}", flush=True)
        print("-" * 102, flush=True)
        for label, mkey, lrg, egrid in methods_spec:
            res = tune_and_eval_track(mkey, tune_inst, eval_insts, spec, lrg, extra_grid=egrid)
            track_res[label] = res
            print(
                f"{label:26s} | "
                f"{res['median_drop_10']:10.2e} | "
                f"{res['median_drop_20']:10.2e} | "
                f"{res['median_drop_end']:10.2e} | "
                f"{res['median_unseen_D_20']:10.2e} | "
                f"{res['median_recall_cos']:9.3f} | "
                f"{res['median_ms']:8.1f}",
                flush=True,
            )
        results["tracks"][track] = track_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
