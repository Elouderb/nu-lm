"""Contractive Equilibrium Refinement for RGOA/GAMD Controller State (Section 5.3).

Refines a small controller state `z in R^{d_z}` with frozen context `xi` via a strictly
contractive fixed-point map:

    F(z; b, R) = proj_Z( (1 - alpha) * z + alpha * phi(b + R @ z) )

where:
  - `0 < alpha <= 1`
  - `||R||_2 <= r_bound < 1` (enforced explicitly by smooth Frobenius/Weyl norm bounding!)
  - `phi` is 1-Lipschitz (`identity` or `tanh`)
  - `proj_Z` is nonexpansive Euclidean projection (`"none"`, `"l2"`, or `"l1"`)

Guaranteed Banach contraction factor:
    kappa <= 1 - alpha + alpha * r_bound < 1

Guaranteed a posteriori error bound to the unique fixed point z* = F(z*):
    ||z_n - z*||_2 <= ||z_n - F(z_n)||_2 / (1 - kappa)
    ||z_{n+1} - z*||_2 <= (kappa / (1 - kappa)) * ||z_{n+1} - z_n||_2

Supports BOTH:
  - `diff_mode="unrolled"`: exact autograd through fixed-point iterations
  - `diff_mode="implicit"`: exact implicit differentiation solving `(I - J_z F)^T v = grad_z J`
    at the converged fixed point z* (with automatic smooth-boundary handling and fallback check).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .weyl import OperatorBasisSpec, apply_weyl, project_l1_ball


@dataclass(frozen=True)
class EquilibriumConfig:
    alpha: float = 0.7              # relaxation step in (0, 1]
    r_bound: float = 0.6            # strict spectral bound ||R||_2 <= r_bound < 1
    proj: str = "l2"                # "none" | "l2" | "l1"
    z_radius: float = 4.0           # radius of convex set Z (ignored when proj == "none")
    nonlinearity: str = "none"      # "none" | "tanh" (both 1-Lipschitz!)
    max_iters: int = 16             # hard iteration cap
    tol: float = 1e-4               # relative residual stopping tolerance
    diff_mode: str = "unrolled"     # "unrolled" | "implicit"

    @property
    def kappa(self) -> float:
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if not (0.0 <= self.r_bound < 1.0):
            raise ValueError(f"r_bound must be in [0, 1), got {self.r_bound}")
        return 1.0 - self.alpha + self.alpha * self.r_bound


@dataclass
class EquilibriumDiagnostics:
    iters: int
    converged: bool
    residual: float
    rel_residual: float
    aposteriori_bound: float
    kappa: float
    hit_boundary: bool


def project_convex(z: torch.Tensor, proj: str, radius: float) -> torch.Tensor:
    """Nonexpansive Euclidean projection onto convex set Z."""
    if proj == "none":
        return z
    if proj == "l2":
        nrm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
        scale = torch.clamp(radius / nrm.clamp(min=1e-12), max=1.0)
        return z * scale
    if proj == "l1":
        return project_l1_ball(z, radius)
    raise ValueError(f"Unknown projection kind: {proj!r}")


def bound_contractive_matrix(R_raw: torch.Tensor, r_bound: float, tau: float = 1.0) -> torch.Tensor:
    """C^inf-smooth matrix bounding guaranteeing ||R||_2 <= ||R||_F < r_bound < 1 (zero SVD!)."""
    if r_bound <= 0.0:
        return torch.zeros_like(R_raw)
    frob = torch.sqrt(torch.sum(R_raw * R_raw, dim=(-2, -1), keepdim=True) + tau * tau)
    return (r_bound / frob) * R_raw


def bound_contractive_weyl_matrix(
    w_raw: torch.Tensor,
    spec: OperatorBasisSpec,
    d_z: int,
    r_bound: float,
    tau: float = 1e-4,
) -> torch.Tensor:
    """Build explicit dense [d_z, d_z] Weyl contraction matrix R = sum_j w_j W_j with ||R||_2 < r_bound."""
    soft_l1 = torch.sqrt(w_raw * w_raw + tau * tau).sum(dim=-1, keepdim=True)
    w = (r_bound / (1.0 + soft_l1)) * w_raw
    eye = torch.eye(d_z, device=w.device, dtype=w.dtype)
    return apply_weyl(eye, w, spec, adjoint=False).T


def refinement_step(
    z: torch.Tensor,
    b: torch.Tensor,
    R: torch.Tensor,
    alpha: float,
    proj: str,
    z_radius: float,
    nonlinearity: str,
) -> torch.Tensor:
    """Single contractive map evaluation F(z; b, R)."""
    lin = b + torch.matmul(R, z.unsqueeze(-1)).squeeze(-1)
    if nonlinearity == "tanh":
        lin = torch.tanh(lin)
    elif nonlinearity != "none":
        raise ValueError(f"Unknown nonlinearity: {nonlinearity!r}")
    z_raw = (1.0 - alpha) * z + alpha * lin
    return project_convex(z_raw, proj=proj, radius=z_radius)


class _ImplicitEquilibriumFn(torch.autograd.Function):
    """Exact implicit differentiation for 1D fixed point z* = F(z*; b, R).

    Forward: iterates F with no_grad until tol or max_iters.
    Backward: computes exact tiny (d_z x d_z) Jacobian J_z F at z* and solves
        (I - J_z F)^T v = grad_z*
    then propagates v^T (dF/db) and v^T (dF/dR) via a single VJP!
    """

    @staticmethod
    def forward(
        ctx,
        b: torch.Tensor,
        R: torch.Tensor,
        z0: torch.Tensor,
        alpha: float,
        proj: str,
        z_radius: float,
        nonlinearity: str,
        max_iters: int,
        tol: float,
    ) -> torch.Tensor:
        with torch.no_grad():
            z = z0.detach().clone()
            for _ in range(max_iters):
                z_next = refinement_step(z, b.detach(), R.detach(), alpha, proj, z_radius, nonlinearity)
                res = float(torch.linalg.vector_norm(z_next - z).item())
                scale = max(float(torch.linalg.vector_norm(z_next).item()), 1.0)
                z = z_next
                if tol > 0.0 and res <= tol * scale:
                    break
        ctx.save_for_backward(z.detach(), b.detach(), R.detach())
        ctx.meta = (alpha, proj, z_radius, nonlinearity)
        return z

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z_star, b_det, R_det = ctx.saved_tensors
        alpha, proj, z_radius, nonlinearity = ctx.meta
        d_z = z_star.shape[-1]

        with torch.enable_grad():
            z_var = z_star.detach().clone().requires_grad_(True)
            b_var = b_det.detach().clone().requires_grad_(True)
            R_var = R_det.detach().clone().requires_grad_(True)

            # Exact Jacobian J_z F [d_z, d_z] via d_z backward passes (tiny d_z <= 32!)
            f_z = refinement_step(z_var, b_var, R_var, alpha, proj, z_radius, nonlinearity)
            J_rows = []
            for i in range(d_z):
                gi = torch.autograd.grad(f_z[i], z_var, retain_graph=True, allow_unused=True)[0]
                J_rows.append(torch.zeros_like(z_var) if gi is None else gi)
            J_z = torch.stack(J_rows, dim=0)  # [d_z, d_z]

            eye = torch.eye(d_z, device=z_star.device, dtype=z_star.dtype)
            # Solve (I - J_z)^T v = grad_out
            v = torch.linalg.solve((eye - J_z).T, grad_out.detach())

            # VJP: v^T (dF/db, dF/dR)
            grad_b, grad_R = torch.autograd.grad(
                f_z, (b_var, R_var), grad_outputs=v, allow_unused=True
            )

        return grad_b, grad_R, None, None, None, None, None, None, None


def solve_equilibrium(
    b: torch.Tensor,
    R: torch.Tensor,
    cfg: EquilibriumConfig,
    z0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, EquilibriumDiagnostics]:
    """Find the unique fixed point z* = F(z*; b, R) with guaranteed a posteriori error bound.

    Args:
        b: [d_z] forcing vector (e.g. from secant/GDA/context)
        R: [d_z, d_z] contractive operator with ||R||_2 <= cfg.r_bound < 1
        cfg: EquilibriumConfig
        z0: optional initial guess [d_z] (defaults to zeros)
    """
    d_z = b.shape[-1]
    z_init = torch.zeros_like(b) if z0 is None else z0.to(device=b.device, dtype=b.dtype)
    kappa = cfg.kappa

    # Run diagnostic / unrolled trace
    if cfg.diff_mode == "implicit" and (b.requires_grad or R.requires_grad):
        # Measure iteration count & residual under no_grad, and invoke implicit autograd Function
        with torch.no_grad():
            z_chk = z_init.detach().clone()
            iters = 0
            res = 0.0
            rel_res = 0.0
            converged = False
            for it in range(1, cfg.max_iters + 1):
                z_nxt = refinement_step(z_chk, b.detach(), R.detach(), cfg.alpha, cfg.proj, cfg.z_radius, cfg.nonlinearity)
                res = float(torch.linalg.vector_norm(z_nxt - z_chk).item())
                scale = max(float(torch.linalg.vector_norm(z_nxt).item()), 1.0)
                rel_res = res / scale
                z_chk = z_nxt
                iters = it
                if cfg.tol > 0.0 and res <= cfg.tol * scale:
                    converged = True
                    break
            # Check if z* sits on a nonsmooth L1 boundary -> fall back explicitly to unrolled!
            hit_bdry = False
            if cfg.proj == "l1":
                hit_bdry = float(z_chk.abs().sum().item()) >= cfg.z_radius - 1e-6
            elif cfg.proj == "l2":
                hit_bdry = float(torch.linalg.vector_norm(z_chk).item()) >= cfg.z_radius - 1e-6

        if cfg.proj == "l1" and hit_bdry:
            # Nonsmooth L1 projection boundary: unroll cleanly rather than inverting singular subgradient!
            z = z_init
            for _ in range(iters):
                z = refinement_step(z, b, R, cfg.alpha, cfg.proj, cfg.z_radius, cfg.nonlinearity)
            z_star = z
        else:
            z_star = _ImplicitEquilibriumFn.apply(
                b, R, z_init, cfg.alpha, cfg.proj, cfg.z_radius, cfg.nonlinearity, cfg.max_iters, cfg.tol
            )
        bound = (kappa / max(1.0 - kappa, 1e-12)) * res
        diag = EquilibriumDiagnostics(iters, converged, res, rel_res, bound, kappa, hit_bdry)
        return z_star, diag

    # Unrolled (or no-grad inference) path
    z = z_init
    iters = 0
    res = 0.0
    rel_res = 0.0
    converged = False
    for it in range(1, cfg.max_iters + 1):
        z_next = refinement_step(z, b, R, cfg.alpha, cfg.proj, cfg.z_radius, cfg.nonlinearity)
        with torch.no_grad():
            res = float(torch.linalg.vector_norm(z_next - z).item())
            scale = max(float(torch.linalg.vector_norm(z_next).item()), 1.0)
            rel_res = res / scale
        z = z_next
        iters = it
        if cfg.tol > 0.0 and res <= cfg.tol * scale:
            converged = True
            break

    with torch.no_grad():
        hit_bdry = False
        if cfg.proj == "l1":
            hit_bdry = float(z.abs().sum().item()) >= cfg.z_radius - 1e-6
        elif cfg.proj == "l2":
            hit_bdry = float(torch.linalg.vector_norm(z).item()) >= cfg.z_radius - 1e-6
    bound = (kappa / max(1.0 - kappa, 1e-12)) * res
    diag = EquilibriumDiagnostics(iters, converged, res, rel_res, bound, kappa, hit_bdry)
    return z, diag


def analytic_affine_equilibrium(b: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Exact analytic reference solution z* = (I - R)^{-1} b for unclipped affine equilibrium."""
    d_z = b.shape[-1]
    eye = torch.eye(d_z, device=b.device, dtype=b.dtype)
    return torch.linalg.solve(eye - R, b)
