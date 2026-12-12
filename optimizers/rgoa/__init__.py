"""Recursive Geodesic Operator Algebra (RGOA) & Kronecker Newton-Schulz Optimizer Suite.

Production & research optimizers:
  - `RGOAOptimizer`    : Per-tensor 1-sided Weyl + GDA curvature memory + BF16-SR 1-pass Triton (`optimizer.py`)
  - `RGOAv2Optimizer`  : 2-launch Multi-Tensor Triton + Two-Sided Kronecker Weyl + Simplex ⋉ Split-GDA (`rgoa_v2.py`)
  - `RGOANSOptimizer`  : Zero-probe full-rank 32x32 Kronecker coupled Newton-Schulz + Simplex-Gram (`rgoa_ns.py`)
"""

from .cell import CellControls, update_cell, update_cell_with_momentum
from .equilibrium import (
    EquilibriumConfig,
    EquilibriumDiagnostics,
    analytic_affine_equilibrium,
    bound_contractive_matrix,
    bound_contractive_weyl_matrix,
    solve_equilibrium,
)
from .memory import (
    ContextEncoder,
    GDAMemoryControls,
    SimplexGDAConfig,
    SimplexGDAState,
    combine_memory_coeffs,
    gda_write,
    gda_write_augmented_ref,
    gda_write_rank1_ref,
    init_simplex_gda,
    memory_read,
    memory_write,
    normalize_key,
    simplex_gda_read,
    simplex_gda_write,
)
from .mirror import mirror_inv, mirror_map, mirror_metric
from .optimizer import RGOAOptimizer
from .policy import (
    PolicySpec,
    bound_policy_update,
    init_policy_vector,
    policy_controls,
    smooth_l1_ball_map,
    unpack_policy,
)
from .recursive import (
    RecursiveConfig,
    RecursiveState,
    build_meta_operator_basis,
    compute_meta_objective_and_grad,
    init_recursive_state,
    meta_step,
)
from .rgoa_ns import RGOANSOptimizer, coupled_ns_inv_sqrt_batched
from .rgoa_v2 import RGOAv2Optimizer, should_capture_secant
from .secant import SecantDiagnostics, fit_secant
from .weyl import (
    OperatorBasisSpec,
    apply_A,
    apply_B,
    apply_weyl,
    build_operator_basis,
    dense_B_matrix,
    project_l1_ball,
    spectral_bounds,
)

__all__ = [
    "CellControls",
    "ContextEncoder",
    "GDAMemoryControls",
    "OperatorBasisSpec",
    "RGOANSOptimizer",
    "RGOAOptimizer",
    "RGOAv2Optimizer",
    "SecantDiagnostics",
    "SimplexGDAConfig",
    "SimplexGDAState",
    "apply_A",
    "apply_B",
    "apply_weyl",
    "build_operator_basis",
    "combine_memory_coeffs",
    "coupled_ns_inv_sqrt_batched",
    "dense_B_matrix",
    "fit_secant",
    "gda_write",
    "gda_write_augmented_ref",
    "gda_write_rank1_ref",
    "init_simplex_gda",
    "memory_read",
    "memory_write",
    "mirror_inv",
    "mirror_map",
    "mirror_metric",
    "normalize_key",
    "project_l1_ball",
    "should_capture_secant",
    "simplex_gda_read",
    "simplex_gda_write",
    "spectral_bounds",
    "update_cell",
    "update_cell_with_momentum",
]
