"""Heterogeneous Algebraic Dense-MoE (Hetero-MoO) — Round 40!

Composes mathematically complementary sub-bit algebraic operator families inside ONE iso-MB FFN:
  1. Elliptic / Compact   (`hamilton`)   : Hamilton Quaternions (i^2=j^2=k^2=-1, 1 sym + 3 skew, 0.396 BPW)
  2. Hyperbolic / Lorentz (`split_quat`) : Split-Quaternions M_2(R) (i^2=-1, j^2=k^2=+1, 0.396 BPW)
  3. Hermitian / Pauli    (`hermitian`)  : Realified 2x2 Hermitian Pauli {I, sx, sy, sz} (ALL 4 symmetric,
                                           real eigenvalues +/-1, Clifford anticommutation, 0.396 BPW)
  4. Phase-Space / DFT    (`weyl_dft`)   : Finite Heisenberg Weyl N=4, K=8 + Rung-3 Block-DFT (0.198 BPW, 2x width!)
  5. Hyperoperational     (`phiq_gate`)  : Construction A Phi_q continuous additive<->multiplicative FFN gate
  6. Non-Abelian Lie      (`lcsp2`)      : 1-exponential BCH commutator exp(A + B + alpha [A, B])

Supports both:
  - Soft-routed Dense-MoO (`comp_mode="soft"`): per-token + per-visit soft gate `M * softmax(router(x) + b[v])`
  - Construction A Phi_q Hyperoperation Composition (`comp_mode="phiq"`): non-linearly folds head outputs
    through fused Triton `PhiQHyperopResidual` gates!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heisenberg import (
    StructuredTernaryLinear,
    apply_block_inv_transform,
    apply_block_transform,
    build_unitary_transform_matrix,
)
from .lcsp import LCSPTernaryFFN
from .operators import OperatorBase
from .phi_q import phi_q, phi_q_inv_log
from .residual_gates import PhiQHyperopResidual
from .triton_octonion_kernel import HAS_TRITON_OCT as _HAS_TRITON_OCT, fused_octonion_swiglu
from .triton_v5_kernels import fused_herm_phiq_gate
from .triton_weyl_kernels import HAS_TRITON as _HAS_TRITON_WEYL, fused_dft4_dual_swiglu


# ==============================================================================
# 1. Exact 4x4 Algebraic Operator Bases: Split-Quaternion & Hermitian Pauli
# ==============================================================================


def build_split_quaternion_basis(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact 4x4 left-multiplication basis for Split-Quaternions (Coquaternions ~ M_2(R)):
        1^2 = +1,  i^2 = -1,  j^2 = +1,  k^2 = +1
        i*j = k,   j*i = -k,  j*k = -i,  k*j = i,  k*i = j,  i*k = -j
    Hyperbolic / Lorentzian twin of Hamilton Quaternions (preserves x^2 + y^2 - z^2 - w^2).
    """
    mats = torch.tensor(
        [
            # 1 (identity)
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            # i (compact rotation: i^2 = -I, skew-symmetric)
            [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
            # j (hyperbolic boost/reflection: j^2 = +I, symmetric)
            [[0, 0, 1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, -1, 0, 0]],
            # k = i*j (hyperbolic boost/reflection: k^2 = +I, symmetric)
            [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
        ],
        dtype=dtype,
    )
    return mats


def build_hermitian_pauli_basis(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact 4x4 realification of 2x2 Hermitian Pauli basis {I, sigma_x, sigma_y, sigma_z}
    in split [Re(0,1), Im(0,1)] layout (A = B + iC <-> [[B, -C], [C, B]]).

    ALL FOUR basis matrices are real-symmetric (M = M^T) with purely REAL eigenvalues (+1, -1),
    and {sx, sy, sz} satisfy exact Clifford anticommutation {sigma_a, sigma_b} = 2 delta_{ab} I!
    """
    mats = torch.tensor(
        [
            # I_2
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            # sigma_x = [[0, 1], [1, 0]]
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            # sigma_y = [[0, -i], [i, 0]] -> B=0, C=[[0,-1],[1,0]] -> [[0, -C], [C, 0]]
            [[0, 0, 0, 1], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0]],
            # sigma_z = [[1, 0], [0, -1]]
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]],
        ],
        dtype=dtype,
    )
    return mats


class AlgebraicTernaryLinear(StructuredTernaryLinear):
    """Extends `StructuredTernaryLinear` (zero-expansion + optimal dual-contraction!) with
    `split_quat` (hyperbolic M_2(R)) and `hermitian` (realified 2x2 Pauli) 4x4 bases!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kind: str = "hamilton",
        N: int = 2,
        K: int = 4,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        if kind in ("split_quat", "hermitian"):
            assert N == 2 and K == 4, f"{kind} requires N=2, K=4 (4x4 real blocks)"
            super().__init__(in_features, out_features, N=2, K=4, kind="hamilton", seed=seed, max_visits=max_visits)
            self.kind = kind
            basis = (
                build_split_quaternion_basis(torch.float32)
                if kind == "split_quat"
                else build_hermitian_pauli_basis(torch.float32)
            )
            self.basis_mats.copy_(basis)
            self.basis_T_flat.copy_(basis.transpose(-1, -2).permute(1, 0, 2).reshape(4, 16).contiguous())
            self.basis_out_flat.copy_(basis.permute(0, 2, 1).reshape(16, 4).contiguous())
        else:
            super().__init__(in_features, out_features, N=N, K=K, kind=kind, seed=seed, max_visits=max_visits)


# ==============================================================================
# 2. Single Algebraic Expert Head (SwiGLU / Dual-DFT / Phi_q Hyperop / LCSP2)
# ==============================================================================


class AlgebraicExpertHead(nn.Module):
    """Single structured-ternary algebraic FFN expert head.

    Supported `spec` strings:
      - "quat"            : Hamilton Quaternion 4x4 (0.396 BPW) + SwiGLU
      - "split_quat"      : Hyperbolic Split-Quaternion 4x4 (0.396 BPW) + SwiGLU
      - "hermitian"       : Self-Adjoint Hermitian Pauli 4x4 (0.396 BPW) + SwiGLU
      - "hermitian_phiq"  : Self-Adjoint Hermitian Pauli 4x4 (0.396 BPW) + Construction A Phi_q gate!
      - "weyl_dft"        : Finite Heisenberg Weyl N=4, K=8 (0.198 BPW) + Rung-3 Dual-Domain Block-DFT!
      - "weyl_n8"         : Ultra-wide Weyl N=8, K=16 (0.099 BPW) + SwiGLU
      - "quat_lcsp2"      : Hamilton Quaternion 4x4 (0.396 BPW) + 1-exp BCH LCSP2 commutator gate!
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        spec: str = "quat",
        seed: int = 42,
        max_visits: int = 1,
        fused_gate_up: bool = False,
        use_octonion_gate: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.spec = spec
        self.max_visits = max_visits
        self.fused_gate_up = fused_gate_up
        self.use_octonion_gate = use_octonion_gate

        if spec == "quat_lcsp2":
            self.impl: Optional[nn.Module] = LCSPTernaryFFN(
                d_model, hidden_dim, mode="lcsp2", op_kind="quat", basis_mode="none", phase_groups=16, max_visits=max_visits
            )
            self.hidden_dim = self.impl.hidden_dim
            self.w_gate = self.w_up = self.w_gate_up = self.w_down = None
            self.F_mat = None
            self.q_logit = None
            return

        self.impl = None
        if spec == "weyl_dft":
            kind, N, K, use_dft, use_phiq = "weyl", 4, 8, True, False
        elif spec == "weyl_n8":
            kind, N, K, use_dft, use_phiq = "weyl", 8, 16, False, False
        elif spec == "quat":
            kind, N, K, use_dft, use_phiq = "hamilton", 2, 4, False, False
        elif spec == "split_quat":
            kind, N, K, use_dft, use_phiq = "split_quat", 2, 4, False, False
        elif spec == "hermitian":
            kind, N, K, use_dft, use_phiq = "hermitian", 2, 4, False, False
        elif spec == "hermitian_phiq":
            kind, N, K, use_dft, use_phiq = "hermitian", 2, 4, False, True
        else:
            raise ValueError(f"Unknown AlgebraicExpertHead spec: {spec!r}")

        blk = 2 * N
        align = blk * 2 if not use_dft else math.lcm(blk, 8) * 2
        hidden_dim = ((hidden_dim + align - 1) // align) * align
        self.hidden_dim = hidden_dim
        self.use_phiq = use_phiq

        if fused_gate_up:
            self.w_gate_up: Optional[AlgebraicTernaryLinear] = AlgebraicTernaryLinear(
                d_model, 2 * hidden_dim, kind=kind, N=N, K=K, seed=seed, max_visits=max_visits
            )
            self.w_gate = self.w_up = None
        else:
            self.w_gate_up = None
            self.w_gate = AlgebraicTernaryLinear(d_model, hidden_dim, kind=kind, N=N, K=K, seed=seed, max_visits=max_visits)
            self.w_up = AlgebraicTernaryLinear(d_model, hidden_dim, kind=kind, N=N, K=K, seed=seed + 101, max_visits=max_visits)
        self.w_down = AlgebraicTernaryLinear(hidden_dim, d_model, kind=kind, N=N, K=K, seed=seed + 202, max_visits=max_visits)

        if use_dft:
            self.register_buffer("F_mat", build_unitary_transform_matrix(4, "dft", seed=seed + 7))
        else:
            self.F_mat = None

        if use_phiq:
            # Per-group Construction A hyperoperation parameter q in (0.05, 0.95)
            # Smoothly interpolates additive (q->0) vs multiplicative (q->1) gating on positive envelopes!
            self.q_logit = nn.Parameter(torch.zeros(max_visits, hidden_dim // 4))
        else:
            self.q_logit = None

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        if self.impl is not None:
            return self.impl(x, visit_idx=visit_idx)

        if self.w_gate_up is not None:
            uh = self.w_gate_up(x, visit_idx=visit_idx)
            if self.F_mat is not None and _HAS_TRITON_WEYL and uh.is_cuda and (uh.shape[-1] % 32 == 0) and uh.shape[-1] <= 32768:
                gated = fused_dft4_dual_swiglu(uh)
                return self.w_down(gated, visit_idx=visit_idx)
            if self.use_octonion_gate and _HAS_TRITON_OCT and uh.is_cuda and (uh.shape[-1] % 16 == 0):
                gated = fused_octonion_swiglu(uh)
                return self.w_down(gated, visit_idx=visit_idx)
            u, h = uh.chunk(2, dim=-1)
        else:
            u = self.w_gate(x, visit_idx=visit_idx)
            h = self.w_up(x, visit_idx=visit_idx)

        if self.F_mat is not None:
            u1, u2 = u.chunk(2, dim=-1)
            h1, h2 = h.chunk(2, dim=-1)
            y1 = F.silu(u1) * h1
            u2_f = apply_block_transform(u2, self.F_mat)
            h2_f = apply_block_transform(h2, self.F_mat)
            y2 = apply_block_inv_transform(F.silu(u2_f) * h2_f, self.F_mat)
            gated = torch.cat((y1, y2), dim=-1)
        elif self.use_phiq and self.q_logit is not None:
            v = min(visit_idx, self.max_visits - 1)
            gated = fused_herm_phiq_gate(u, h, self.q_logit[v])
        else:
            gated = F.silu(u) * h

        return self.w_down(gated, visit_idx=visit_idx)


# ==============================================================================
# 3. Heterogeneous Algebraic Dense-MoO FFN (Soft-Routed or Phi_q-Composed!)
# ==============================================================================


class HeteroAlgebraicMoOFFN(nn.Module):
    """Dense Heterogeneous Mixture-of-Operators (Hetero-MoO) FFN.

    Runs M mathematically distinct sub-bit algebraic heads in parallel inside ONE iso-MB budget
    and composes their outputs per token and per visit via either:
      - `comp_mode="soft"`: `sum_m (M * p_m(x, v)) * E_m(x, v)` where `p = softmax(router(x) + b[v])`
      - `comp_mode="phiq"`: folds head outputs non-linearly through `PhiQHyperopResidual` gates
                            weighted by per-token router probabilities!
    """

    def __init__(
        self,
        d_model: int,
        head_specs: Sequence[Tuple[str, int]],
        comp_mode: str = "soft",
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_specs = list(head_specs)
        self.n_heads = len(self.head_specs)
        self.comp_mode = comp_mode
        self.max_visits = max_visits

        self.heads = nn.ModuleList(
            [
                AlgebraicExpertHead(d_model, hid, spec=spec, seed=seed + idx * 313, max_visits=max_visits)
                for idx, (spec, hid) in enumerate(self.head_specs)
            ]
        )

        # Per-token + per-visit soft operator router (tiny: d_model * M params!)
        self.router = nn.Linear(d_model, self.n_heads, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, self.n_heads))

        if comp_mode == "phiq":
            # Non-linear Construction A Phi_q composition gates folding heads 1..M-1 onto head 0!
            self.comp_gates = nn.ModuleList(
                [
                    PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
                    for _ in range(self.n_heads - 1)
                ]
            )
        else:
            self.comp_gates = None

        self.last_routing_diag: Dict[str, object] = {}

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        logits = self.router(x) + self.visit_bias[v].to(x.dtype)  # [B, T, M]
        probs = F.softmax(logits.float(), dim=-1).to(x.dtype)     # [B, T, M]
        # Variance-preserving scaling: at uniform p=1/M, sum of M unit-std heads has exact std 1.0!
        weights = probs * math.sqrt(float(self.n_heads))

        outs = [head(x, visit_idx=visit_idx) for head in self.heads]

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                mean_p = p32.mean(dim=(0, 1))
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean()
                max_ent = math.log(float(self.n_heads))
                self.last_routing_diag = {
                    "mean_p": [round(float(z), 4) for z in mean_p.tolist()],
                    "norm_entropy": round(float(ent.item() / max(max_ent, 1e-6)), 4),
                    "specs": [s for s, _ in self.head_specs],
                }

        if self.comp_mode == "soft":
            y = weights[..., 0:1] * outs[0]
            for m in range(1, self.n_heads):
                y = y + weights[..., m : m + 1] * outs[m]
            return y
        elif self.comp_mode == "phiq" and self.comp_gates is not None:
            # Non-linear Construction A Phi_q composition across heterogeneous operator heads!
            y = weights[..., 0:1] * outs[0]
            for m in range(1, self.n_heads):
                y = self.comp_gates[m - 1](y, weights[..., m : m + 1] * outs[m], visit_idx=visit_idx)
            return y
        else:
            raise ValueError(f"Unknown comp_mode: {self.comp_mode!r}")
