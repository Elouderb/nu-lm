"""Pure Functional Shared Update Cell U(x, g; controls) for RGOA/GAMD (Section 2.4).

Supports BOTH mathematically distinct variants clearly labeled:
  - `variant="v1"` (first-order variable-metric candidate, guaranteed descent for all admissible controls):
        P_eff = M^{-1/2} B(c) M^{-1/2}
        U(x, g) = x - eta * P_eff g
  - `variant="exact"` (exact nonlinear mirror descent step, matches v1 to O(eta^2)):
        U_exact(x, g) = phi^{-1}(phi(x) - eta * M^{1/2} B(c) M^{-1/2} g)

Both reduce identically to SGD (`x - eta * g`) when `c = 0` and `q = 0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .mirror import mirror_inv, mirror_map, mirror_metric
from .weyl import OperatorBasisSpec, apply_B, project_l1_ball


@dataclass
class CellControls:
    """Admissible controls for one RGOA/GAMD update cell step."""

    lr: float | torch.Tensor
    c: Optional[torch.Tensor] = None       # [K] or [n_blocks, K] operator coefficients (None -> 0 -> B = I)
    q: float | torch.Tensor = 0.0          # mirror curvature in [0, q_max]
    s: float | torch.Tensor = 1.0          # mirror scale > 0
    eps: float = 1e-4                      # SPD floor in B = (A^T A + eps I) / (1 + eps)
    delta: float = 0.8                     # L1 radius bound ||c||_1 <= delta < 1
    q_max: float = 0.9                     # mirror bound q <= q_max < 1
    mirror_kind: str = "asinh"             # "asinh" | "log1p"
    variant: str = "v1"                    # "v1" (first-order variable metric) | "exact" (nonlinear mirror)
    beta: float | torch.Tensor = 0.0       # normalized EMA momentum in [0, beta_max < 1); 0 -> memoryless cell
    nesterov: bool = False                 # if True, uses Nesterov lookahead beta*v_next + (1-beta)*g


def effective_preconditioned_grad(
    x: torch.Tensor,
    g: torch.Tensor,
    controls: CellControls,
    spec: Optional[OperatorBasisSpec] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (P_eff g, M^{1/2} B M^{-1/2} g, m) cleanly without materializing dense matrices."""
    m = mirror_metric(x, controls.q, controls.s, kind=controls.mirror_kind, q_max=controls.q_max)
    inv_sqrt_m = torch.rsqrt(m)
    u = g * inv_sqrt_m

    if controls.c is not None and spec is not None:
        c_proj = project_l1_ball(controls.c, controls.delta)
        Bu = apply_B(u, c_proj, spec, eps=controls.eps)
    else:
        Bu = u

    p_eff_g = Bu * inv_sqrt_m
    dual_step = Bu * torch.sqrt(m)
    return p_eff_g, dual_step, m


def update_cell(
    x: torch.Tensor,
    g: torch.Tensor,
    controls: CellControls,
    spec: Optional[OperatorBasisSpec] = None,
) -> torch.Tensor:
    """Pure functional shared update cell U(x, g; controls)."""
    p_eff_g, dual_step, _ = effective_preconditioned_grad(x, g, controls, spec=spec)

    if controls.variant == "v1":
        return x - controls.lr * p_eff_g

    if controls.variant == "exact":
        z = mirror_map(x, controls.q, controls.s, kind=controls.mirror_kind, q_max=controls.q_max)
        z_next = z - controls.lr * dual_step
        return mirror_inv(z_next, controls.q, controls.s, kind=controls.mirror_kind, q_max=controls.q_max)

    raise ValueError(f"Unknown update cell variant: {controls.variant!r}")


def update_cell_with_momentum(
    x: torch.Tensor,
    g: torch.Tensor,
    v_prev: Optional[torch.Tensor],
    controls: CellControls,
    spec: Optional[OperatorBasisSpec] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure functional shared update cell with normalized EMA / Nesterov momentum.

    Recurrence (no step-1 bias-correction explosion; scale-invariant in beta!):
        v_next = beta * v_prev + (1 - beta) * g
        d_dir  = beta * v_next + (1 - beta) * g   if nesterov else v_next
        x_next = update_cell(x, d_dir, controls, spec=spec)

    Identically reduces to `update_cell(x, g, controls, spec)` when `beta == 0`.
    """
    beta = controls.beta
    if not isinstance(beta, torch.Tensor) and float(beta) == 0.0:
        return update_cell(x, g, controls, spec=spec), g

    v_in = torch.zeros_like(g) if v_prev is None else v_prev
    v_next = beta * v_in + (1.0 - beta) * g
    d_dir = (beta * v_next + (1.0 - beta) * g) if controls.nesterov else v_next
    x_next = update_cell(x, d_dir, controls, spec=spec)
    return x_next, v_next
