"""Finite Self-Applying Recursive Optimizer Step for RGOA/GAMD (Section 5.1 & Section 7).

Implements exact one-step meta-gradient computation and shared-cell self-application with
ZERO hidden Adam/SGD controller:

    theta_trial(p) = U(theta_t, stopgrad(g_A), C(p, k_t, S_t, c_sec))
    J(p)           = L_B(theta_trial(p)) + 0.5 * lambda_reg * ||p - p_ref||^2
    h              = grad_p J(p)
    ctrl_meta      = C(stopgrad(p_t), k_meta, S_meta, c_sec_meta; base_lr=meta_lr)
    p_next         = bound_policy_update(p_t, U(p_t, h, ctrl_meta))

Strict invariants enforced:
  1. Model parameters `theta` and policy `p` are NEVER mutated in-place during probe evaluation.
  2. Separate GDA states (`S_model`, `S_meta`) and separate context encoders (`model_encoder`, `meta_encoder`)
     for model vs. meta contexts, while sharing the EXACT same `policy_controls` and `update_cell` math.
  3. Pre-update snapshots are used for both updates; commit `theta_trial.detach()` made with old policy
     so the updated `p_next` takes effect on the next step (zero circular autograd).
  4. Non-finite meta-gradients or probe losses reject the meta-update explicitly and log it (never silent!).
  5. Full `state_dict` / `load_state_dict` serialization for bit-exact checkpoint/resume.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .cell import update_cell_with_momentum
from .memory import ContextEncoder, gda_write, memory_read
from .mirror import mirror_metric
from .policy import PolicySpec, bound_policy_update, policy_controls
from .secant import fit_secant
from .weyl import OperatorBasisSpec, build_operator_basis, project_l1_ball


@dataclass
class RecursiveConfig:
    """Configuration for one-step finite self-application (Section 5.1)."""

    model_lr: float = 0.02
    meta_lr: float = 0.05
    meta_cadence: int = 1                # run meta self-update every `meta_cadence` model steps
    lambda_reg: float = 1e-4             # L2 anchor toward p_ref in J(p)
    max_p_step: float = 0.25             # trust-region L2 clamp on ||p_next - p||_2
    max_p_norm: float = 10.0             # L2 bound on ||p_next||_2
    # Fixed GDA memory rates for Stage 5 (Section 5.1: keep GDA decay/write fixed first)
    gamma_model: float = 0.005
    rho_model: float = 0.8
    gamma_meta: float = 0.02
    rho_meta: float = 0.5
    secant_window: int = 4
    secant_ema: float = 0.5
    use_model_secant: bool = True
    use_model_memory: bool = True
    use_meta_secant: bool = True
    use_meta_memory: bool = True
    enable_meta_updates: bool = True     # False -> frozen-policy ablation!
    meta_allow_q: bool = True            # allow policy's own q in meta self-update
    meta_allow_lr: bool = False          # keep meta_lr clean & stable by default unless enabled
    base_beta_model: float = 0.0         # fixed momentum when pspec.learn_beta=False
    base_beta_meta: float = 0.0          # fixed meta momentum when meta_allow_beta=False
    meta_allow_beta: bool = False        # allow policy's own beta in meta self-update


@dataclass
class RecursiveState:
    """Persistent state for finite self-application (fully serializable via state_dict)."""

    step: int
    S_model: torch.Tensor
    S_meta: torch.Tensor
    p_ref: torch.Tensor
    c_sec_model: torch.Tensor
    c_sec_meta: torch.Tensor
    v_model: Optional[torch.Tensor] = None
    v_meta: Optional[torch.Tensor] = None
    prev_theta: Optional[torch.Tensor] = None
    prev_g: Optional[torch.Tensor] = None
    prev_m_model: Optional[torch.Tensor] = None
    prev_k_model: Optional[torch.Tensor] = None
    prev_p: Optional[torch.Tensor] = None
    prev_h: Optional[torch.Tensor] = None
    prev_m_meta: Optional[torch.Tensor] = None
    prev_k_meta: Optional[torch.Tensor] = None
    last_curv_model: float = 1.0
    last_res_model: float = 1.0
    last_curv_meta: float = 1.0
    last_res_meta: float = 1.0
    hist_grams_model: List[tuple] = field(default_factory=list)
    hist_grams_meta: List[tuple] = field(default_factory=list)
    total_grad_evals: int = 0
    total_probe_evals: int = 0
    meta_steps_applied: int = 0
    meta_steps_rejected: int = 0

    def state_dict(self) -> Dict[str, Any]:
        def _c(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.detach().clone()

        def _c_grams(gs: List[tuple]) -> List[tuple]:
            return [tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in item) for item in gs]

        return {
            "step": self.step,
            "S_model": _c(self.S_model),
            "S_meta": _c(self.S_meta),
            "p_ref": _c(self.p_ref),
            "c_sec_model": _c(self.c_sec_model),
            "c_sec_meta": _c(self.c_sec_meta),
            "v_model": _c(self.v_model),
            "v_meta": _c(self.v_meta),
            "prev_theta": _c(self.prev_theta),
            "prev_g": _c(self.prev_g),
            "prev_m_model": _c(self.prev_m_model),
            "prev_k_model": _c(self.prev_k_model),
            "prev_p": _c(self.prev_p),
            "prev_h": _c(self.prev_h),
            "prev_m_meta": _c(self.prev_m_meta),
            "prev_k_meta": _c(self.prev_k_meta),
            "last_curv_model": self.last_curv_model,
            "last_res_model": self.last_res_model,
            "last_curv_meta": self.last_curv_meta,
            "last_res_meta": self.last_res_meta,
            "hist_grams_model": _c_grams(self.hist_grams_model),
            "hist_grams_meta": _c_grams(self.hist_grams_meta),
            "total_grad_evals": self.total_grad_evals,
            "total_probe_evals": self.total_probe_evals,
            "meta_steps_applied": self.meta_steps_applied,
            "meta_steps_rejected": self.meta_steps_rejected,
        }

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "RecursiveState":
        def _c(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.detach().clone()

        def _c_grams(gs: List[tuple]) -> List[tuple]:
            return [tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in item) for item in gs]

        return cls(
            step=int(sd["step"]),
            S_model=_c(sd["S_model"]),            # type: ignore[arg-type]
            S_meta=_c(sd["S_meta"]),              # type: ignore[arg-type]
            p_ref=_c(sd["p_ref"]),                # type: ignore[arg-type]
            c_sec_model=_c(sd["c_sec_model"]),    # type: ignore[arg-type]
            c_sec_meta=_c(sd["c_sec_meta"]),      # type: ignore[arg-type]
            v_model=_c(sd.get("v_model")),
            v_meta=_c(sd.get("v_meta")),
            prev_theta=_c(sd["prev_theta"]),
            prev_g=_c(sd["prev_g"]),
            prev_m_model=_c(sd["prev_m_model"]),
            prev_k_model=_c(sd["prev_k_model"]),
            prev_p=_c(sd["prev_p"]),
            prev_h=_c(sd["prev_h"]),
            prev_m_meta=_c(sd["prev_m_meta"]),
            prev_k_meta=_c(sd["prev_k_meta"]),
            last_curv_model=float(sd["last_curv_model"]),
            last_res_model=float(sd["last_res_model"]),
            last_curv_meta=float(sd["last_curv_meta"]),
            last_res_meta=float(sd["last_res_meta"]),
            hist_grams_model=_c_grams(sd["hist_grams_model"]),
            hist_grams_meta=_c_grams(sd["hist_grams_meta"]),
            total_grad_evals=int(sd["total_grad_evals"]),
            total_probe_evals=int(sd["total_probe_evals"]),
            meta_steps_applied=int(sd["meta_steps_applied"]),
            meta_steps_rejected=int(sd["meta_steps_rejected"]),
        )


def init_recursive_state(
    pspec: PolicySpec,
    p_init: torch.Tensor,
) -> RecursiveState:
    """Initialize fresh zero GDA states S_model, S_meta and anchor p_ref = p_init.detach().clone()."""
    dtype, device = p_init.dtype, p_init.device
    return RecursiveState(
        step=0,
        S_model=torch.zeros(pspec.K, pspec.r, device=device, dtype=dtype),
        S_meta=torch.zeros(pspec.K, pspec.r, device=device, dtype=dtype),
        p_ref=p_init.detach().clone(),
        c_sec_model=torch.zeros(pspec.K, device=device, dtype=dtype),
        c_sec_meta=torch.zeros(pspec.K, device=device, dtype=dtype),
    )


def build_meta_operator_basis(
    pspec: PolicySpec,
    kind: str = "weyl",
    include_identity: bool = False,
    seed: int = 42,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> OperatorBasisSpec:
    """Build a dimension-compatible meta Weyl operator basis with the exact same K terms for p in R^{d_p}."""
    blk = max(int(pspec.pad_to_multiple), 16)
    # Ensure block_size is even and large enough to hold K unique Weyl pairs (N = blk//2 needs >= K pairs!)
    # For N >= 8 (blk >= 16), unique nonzero-sym Weyl pairs >= 24 (enough for K <= 16).
    while kind == "weyl" and (blk // 2) * (blk // 2) // 2 + 2 < pspec.K:
        blk *= 2
    # Cap block_size so at least one full block fits inside pspec.dim
    if blk > pspec.dim:
        blk = (pspec.dim // 2) * 2
    return build_operator_basis(
        block_size=blk,
        K=pspec.K,
        kind=kind,
        include_identity=include_identity,
        seed=seed,
        dtype=dtype,
        device=device,
    )


def compute_meta_objective_and_grad(
    theta: torch.Tensor,
    g_A: torch.Tensor,
    p: torch.Tensor,
    k_model: torch.Tensor,
    c_mem_model: Optional[torch.Tensor],
    c_sec_model: Optional[torch.Tensor],
    probe_loss_fn: Callable[[torch.Tensor], torch.Tensor],
    pspec: PolicySpec,
    model_spec: OperatorBasisSpec,
    base_lr: float,
    s_scale_model: float,
    p_ref: torch.Tensor,
    lambda_reg: float = 1e-4,
    v_prev: Optional[torch.Tensor] = None,
    base_beta: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Pure differentiable one-step meta-objective J(p) and exact gradient h = grad_p J(p).

    Does NOT mutate `theta`, `g_A`, `v_prev`, or `p`.
    Returns: (theta_trial_detached, J_val_detached, h_detached, ctrl_info_detached).
    Note: `ctrl_info["v_next"]` carries the detached post-step momentum buffer!
    """
    theta_det = theta.detach()
    g_det = g_A.detach()
    v_det = None if v_prev is None else v_prev.detach()
    k_det = k_model.detach()
    cm_det = None if c_mem_model is None else c_mem_model.detach()
    cs_det = None if c_sec_model is None else c_sec_model.detach()
    pref_det = p_ref.detach()

    with torch.enable_grad():
        p_var = p.detach().clone().requires_grad_(True)
        ctrl_model, ctrl_info = policy_controls(
            p_var,
            k_det,
            pspec,
            base_lr=base_lr,
            s_scale=s_scale_model,
            c_mem=cm_det,
            c_sec=cs_det,
            base_beta=base_beta,
        )
        theta_trial, v_next = update_cell_with_momentum(theta_det, g_det, v_det, ctrl_model, spec=model_spec)
        probe_loss = probe_loss_fn(theta_trial)
        reg = 0.5 * lambda_reg * torch.sum((p_var - pref_det) ** 2)
        J = probe_loss + reg
        h = torch.autograd.grad(J, p_var, create_graph=False)[0]

    info_det = {k_i: v_i.detach() for k_i, v_i in ctrl_info.items()}
    info_det["v_next"] = v_next.detach()
    return theta_trial.detach(), J.detach(), h.detach(), info_det


def meta_step(
    theta: torch.Tensor,
    p: torch.Tensor,
    grad_A_fn: Callable[[torch.Tensor], torch.Tensor],
    probe_loss_B_fn: Callable[[torch.Tensor], torch.Tensor],
    state: RecursiveState,
    pspec: PolicySpec,
    cfg: RecursiveConfig,
    model_spec: OperatorBasisSpec,
    meta_spec: OperatorBasisSpec,
    model_encoder: ContextEncoder,
    meta_encoder: ContextEncoder,
    same_batch_grad_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, RecursiveState, Dict[str, Any]]:
    """Execute one complete RGOA Stage-5 step: model update + optional self-applied policy update.

    Args:
        theta: [d_model] current model parameter vector (NOT mutated)
        p: [d_p] current policy parameter vector (NOT mutated)
        grad_A_fn: returns gradient of training batch A at given theta
        probe_loss_B_fn: differentiable scalar probe loss on batch B at given theta_trial
        same_batch_grad_fn: optional deterministic/same-batch gradient for reliable secant `dy`
            when `grad_A_fn` is stochastic (if None, uses `g_A` directly — exact for deterministic tasks)
    """
    theta_cur = theta.detach()
    p_cur = p.detach()

    # Clone state containers cleanly so caller's state snapshot is not half-mutated on failure
    next_state = RecursiveState.from_state_dict(state.state_dict())
    next_state.step += 1

    # 1. Evaluate model training gradient g_A
    g_A = grad_A_fn(theta_cur).detach()
    next_state.total_grad_evals += 1

    # 2. Reliable local model secant + historical-key GDA write into S_model
    c_targ_model: Optional[torch.Tensor] = None
    if cfg.use_model_secant and next_state.prev_theta is not None and next_state.prev_g is not None and next_state.prev_m_model is not None:
        dx = theta_cur - next_state.prev_theta
        if same_batch_grad_fn is not None:
            g_sec = same_batch_grad_fn(theta_cur).detach()
            g_prev_sec = same_batch_grad_fn(next_state.prev_theta).detach()
            next_state.total_grad_evals += 2
            dy = g_sec - g_prev_sec
        else:
            dy = g_A - next_state.prev_g

        dx_n = float(torch.linalg.vector_norm(dx).item())
        dy_n = float(torch.linalg.vector_norm(dy).item())
        if dx_n > 1e-12 and dy_n > 1e-12:
            next_state.last_curv_model = dy_n / dx_n

        c_fit, diag, gr = fit_secant(
            dx,
            dy,
            next_state.prev_m_model,
            model_spec,
            eps=pspec.eps,
            delta=pspec.delta,
            scale_normalize=False,
            per_block=False,
            cached_grams=next_state.hist_grams_model,
            return_gram_rhs=True,
        )
        if diag.accepted and gr is not None:
            next_state.last_res_model = diag.rel_res_after
            c_targ_model = c_fit.detach()
            next_state.hist_grams_model.append(gr)
            if len(next_state.hist_grams_model) > max(cfg.secant_window - 1, 0):
                next_state.hist_grams_model.pop(0)
            next_state.c_sec_model = project_l1_ball(
                (1.0 - cfg.secant_ema) * next_state.c_sec_model + cfg.secant_ema * c_targ_model,
                pspec.delta,
            ).detach()
        else:
            next_state.hist_grams_model.clear()

    if cfg.use_model_memory and c_targ_model is not None and next_state.prev_k_model is not None:
        next_state.S_model = gda_write(
            next_state.S_model,
            next_state.prev_k_model,
            c_targ_model,
            gamma=cfg.gamma_model,
            rho=cfg.rho_model,
            h=1.0,
        ).detach()

    # 3. Encode current model context k_model & recall c_mem_model
    k_model = model_encoder.encode(
        theta_cur,
        g_A,
        prev_g=next_state.prev_g,
        curv_ratio=next_state.last_curv_model,
        secant_res=next_state.last_res_model,
    ).detach()
    c_mem_model = memory_read(next_state.S_model, k_model).detach() if cfg.use_model_memory else None
    c_sec_in = next_state.c_sec_model.detach() if cfg.use_model_secant else None

    s_scale_model = max(float(torch.sqrt((theta_cur * theta_cur).mean()).item()), 1e-3)
    meta_due = cfg.enable_meta_updates and (next_state.step % max(cfg.meta_cadence, 1) == 0)

    p_next = p_cur
    meta_applied = False
    meta_reject_reason = "not_due"
    J_val = float("nan")
    h_norm = 0.0
    dp_norm = 0.0

    # 4. Compute candidate step theta_trial (with autograd if meta_due, else pure no_grad!)
    if meta_due:
        theta_trial, J_t, h, ctrl_info = compute_meta_objective_and_grad(
            theta=theta_cur,
            g_A=g_A,
            p=p_cur,
            k_model=k_model,
            c_mem_model=c_mem_model,
            c_sec_model=c_sec_in,
            probe_loss_fn=probe_loss_B_fn,
            pspec=pspec,
            model_spec=model_spec,
            base_lr=cfg.model_lr,
            s_scale_model=s_scale_model,
            p_ref=next_state.p_ref,
            lambda_reg=cfg.lambda_reg,
            v_prev=next_state.v_model,
            base_beta=cfg.base_beta_model,
        )
        v_model_next = ctrl_info["v_next"]
        next_state.total_probe_evals += 1
        J_val = float(J_t.item()) if torch.isfinite(J_t) else float("nan")

        if not (torch.isfinite(J_t) and torch.isfinite(h).all() and torch.isfinite(theta_trial).all()):
            next_state.meta_steps_rejected += 1
            meta_reject_reason = "nonfinite_meta_grad_or_probe"
        else:
            h_norm = float(torch.linalg.vector_norm(h).item())

            # 5. Update meta secant & S_meta (separate state tensor, exact same math!)
            c_targ_meta: Optional[torch.Tensor] = None
            if cfg.use_meta_secant and next_state.prev_p is not None and next_state.prev_h is not None and next_state.prev_m_meta is not None:
                dp_sec = p_cur - next_state.prev_p
                dh_sec = h - next_state.prev_h
                dp_n = float(torch.linalg.vector_norm(dp_sec).item())
                dh_n = float(torch.linalg.vector_norm(dh_sec).item())
                if dp_n > 1e-12 and dh_n > 1e-12:
                    next_state.last_curv_meta = dh_n / dp_n
                cm_fit, cm_diag, cm_gr = fit_secant(
                    dp_sec,
                    dh_sec,
                    next_state.prev_m_meta,
                    meta_spec,
                    eps=pspec.eps,
                    delta=pspec.delta,
                    scale_normalize=False,
                    per_block=False,
                    cached_grams=next_state.hist_grams_meta,
                    return_gram_rhs=True,
                )
                if cm_diag.accepted and cm_gr is not None:
                    next_state.last_res_meta = cm_diag.rel_res_after
                    c_targ_meta = cm_fit.detach()
                    next_state.hist_grams_meta.append(cm_gr)
                    if len(next_state.hist_grams_meta) > max(cfg.secant_window - 1, 0):
                        next_state.hist_grams_meta.pop(0)
                    next_state.c_sec_meta = project_l1_ball(
                        (1.0 - cfg.secant_ema) * next_state.c_sec_meta + cfg.secant_ema * c_targ_meta,
                        pspec.delta,
                    ).detach()
                else:
                    next_state.hist_grams_meta.clear()

            if cfg.use_meta_memory and c_targ_meta is not None and next_state.prev_k_meta is not None:
                next_state.S_meta = gda_write(
                    next_state.S_meta,
                    next_state.prev_k_meta,
                    c_targ_meta,
                    gamma=cfg.gamma_meta,
                    rho=cfg.rho_meta,
                    h=1.0,
                ).detach()

            # 6. SELF-APPLICATION: generate meta controls using the EXACT SAME `policy_controls`
            #    and apply the EXACT SAME `update_cell_with_momentum` to `p` (ZERO hidden Adam/SGD!)
            k_meta = meta_encoder.encode(
                p_cur,
                h,
                prev_g=next_state.prev_h,
                curv_ratio=next_state.last_curv_meta,
                secant_res=next_state.last_res_meta,
            ).detach()
            c_mem_meta = memory_read(next_state.S_meta, k_meta).detach() if cfg.use_meta_memory else None
            c_sec_meta_in = next_state.c_sec_meta.detach() if cfg.use_meta_secant else None
            s_scale_meta = max(float(torch.sqrt((p_cur * p_cur).mean()).item()), 1e-2)

            ctrl_meta, _ = policy_controls(
                p_cur,
                k_meta,
                pspec,
                base_lr=cfg.meta_lr,
                s_scale=s_scale_meta,
                c_mem=c_mem_meta,
                c_sec=c_sec_meta_in,
                allow_q=cfg.meta_allow_q,
                allow_lr=cfg.meta_allow_lr,
                allow_beta=cfg.meta_allow_beta,
                base_beta=cfg.base_beta_meta,
            )
            p_cand, v_meta_next = update_cell_with_momentum(
                p_cur, h, next_state.v_meta, ctrl_meta, spec=meta_spec
            )
            p_cand = p_cand.detach()
            if torch.isfinite(p_cand).all():
                p_next, dp_norm = bound_policy_update(
                    p_cur, p_cand, max_step_norm=cfg.max_p_step, max_p_norm=cfg.max_p_norm
                )
                m_meta_cur = mirror_metric(p_cur, ctrl_meta.q, s_scale_meta, kind=pspec.mirror_kind, q_max=pspec.q_max)
                next_state.prev_p = p_cur.clone()
                next_state.prev_h = h.clone()
                next_state.prev_m_meta = m_meta_cur.detach()
                next_state.prev_k_meta = k_meta.clone()
                next_state.v_meta = v_meta_next.detach()
                next_state.meta_steps_applied += 1
                meta_applied = True
                meta_reject_reason = "ok"
            else:
                next_state.meta_steps_rejected += 1
                meta_reject_reason = "nonfinite_p_cand"
    else:
        with torch.no_grad():
            ctrl_model, ctrl_info_raw = policy_controls(
                p_cur,
                k_model,
                pspec,
                base_lr=cfg.model_lr,
                s_scale=s_scale_model,
                c_mem=c_mem_model,
                c_sec=c_sec_in,
                base_beta=cfg.base_beta_model,
            )
            theta_trial, v_model_next = update_cell_with_momentum(
                theta_cur, g_A, next_state.v_model, ctrl_model, spec=model_spec
            )
            theta_trial = theta_trial.detach()
            v_model_next = v_model_next.detach()
            ctrl_info = {k_i: v_i.detach() for k_i, v_i in ctrl_info_raw.items()}

    # 7. Save pre-update observations for next step's model secant & historical-key write
    m_model_cur = mirror_metric(
        theta_cur,
        ctrl_info["q"],
        s_scale_model,
        kind=pspec.mirror_kind,
        q_max=pspec.q_max,
    ).detach()
    next_state.prev_theta = theta_cur.clone()
    next_state.prev_g = g_A.clone()
    next_state.prev_m_model = m_model_cur
    next_state.prev_k_model = k_model.clone()

    # Safety check on theta_trial (never silently hide NaNs!)
    theta_ok = bool(torch.isfinite(theta_trial).all())
    theta_next = theta_trial if theta_ok else theta_cur
    if theta_ok:
        next_state.v_model = v_model_next.detach()

    step_info: Dict[str, Any] = {
        "step": next_state.step,
        "theta_finite": theta_ok,
        "meta_applied": meta_applied,
        "meta_reason": meta_reject_reason,
        "J": J_val,
        "h_norm": h_norm,
        "dp_norm": dp_norm,
        "q": float(ctrl_info["q"].item()),
        "lr_eff": float(ctrl_info["lr_eff"].item()),
        "beta": float(ctrl_info["beta"].item()),
        "c_l1": float(ctrl_info["c"].abs().sum().item()),
        "gate_mem": float(ctrl_info["gate_mem"].item()),
        "gate_sec": float(ctrl_info["gate_sec"].item()),
        "eq_iters": float(ctrl_info["eq_iters"].item()),
        "eq_res": float(ctrl_info["eq_res"].item()),
        "total_grad_evals": next_state.total_grad_evals,
        "total_probe_evals": next_state.total_probe_evals,
    }
    return theta_next.detach(), p_next.detach(), next_state, step_info
