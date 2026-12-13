"""TISA Language-Monoid 5th Sub-Bit Algebra (`{I, P_reset, N_neg, D_nilp}`, `0.396 / 0.198 BPW`).

Fills the exact algebraic blind spot of our 4 invertible Hilbert FFN algebras (`Weyl`, `Hermitian`,
`Quaternion`, `Split-Quaternion`) by introducing Krohn-Rhodes / TISA non-invertible monoid operators
(`LANG-1`, `LANG-13`, `LANG-38`, `LANG-43`, `LANG-44`):
  1. `M_0 = I`       : Identity preservation (`I^2 = I`, guarantees full rank in the linear span!)
  2. `M_1 = P_reset` : Exact idempotent reset/copy projection (`P^2 = P`, rank 2, breaks l2 invertibility!)
  3. `M_2 = N_neg`   : Exact involutive negation/polarity flip (`N^2 = I, N != I`, `LANG-13`)
  4. `M_3 = D_nilp`  : Exact strictly-upper nilpotent derivation (`D^2 = 0`, `LANG-1` Twisted Leibniz!)

All 4 basis matrices have identical Frobenius norm `||M_k||_F = 2.0` (variance-matched to `Hamilton`
and `Pauli`) and plug directly into `StructuredTernaryLinear` + `BasisProjectedBackward`!
Also pairs optionally with our division-free `s = -1` polynomial Boolean / Twisted-Leibniz gate
`F_{2, q}(a, b) = a + b + q * a * b` (`q in (-2, 0)`: XOR <-> OR <-> Add, `5D §4.1`).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heisenberg import StructuredTernaryLinear
from .triton_5d_kernels import poly_logic_fold


def build_tisa_monoid_basis_4x4(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact 4x4 Krohn-Rhodes / TISA Language-Monoid basis `{I, P_reset, N_neg, D_nilp}`.

    Exact algebraic identities verified in `tests/rgoa/test_tisa_monoid.py`:
      - M_0^2 == M_0 == I,   ||M_0||_F = 2
      - M_1^2 == M_1,        rank(M_1) = 2 (non-invertible idempotent reset!), ||M_1||_F = 2
      - M_2^2 == I,          M_2 != I (involutive negation!),                  ||M_2||_F = 2
      - M_3^2 == 0,          rank(M_3) = 2 (nilpotent derivation!),            ||M_3||_F = 2
    """
    mats = torch.tensor(
        [
            # M_0: Identity I_4
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            # M_1: Idempotent Reset / Copy Projection (P^2 == P, copies 1->0 & 3->2, resets 1 & 3!)
            [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]],
            # M_2: Involutive Negation / Polarity Flip (N^2 == I)
            [[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            # M_3: Strictly Upper-Triangular Nilpotent Derivation (D^2 == 0, orthogonal 2x2 transfer)
            [[0, 0, 1, 1], [0, 0, 1, -1], [0, 0, 0, 0], [0, 0, 0, 0]],
        ],
        dtype=dtype,
    )
    return mats


class TISAMonoidTernaryLinear(StructuredTernaryLinear):
    """0.396-BPW `StructuredTernaryLinear` using the exact 4x4 TISA Language-Monoid basis."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, N=2, K=4, kind="hamilton", seed=seed, max_visits=max_visits)
        self.kind = "tisa_monoid"
        basis = build_tisa_monoid_basis_4x4(torch.float32)
        self.basis_mats.copy_(basis)
        self.basis_T_flat.copy_(basis.transpose(-1, -2).permute(1, 0, 2).reshape(4, 16).contiguous())
        self.basis_out_flat.copy_(basis.permute(0, 2, 1).reshape(16, 4).contiguous())


class TISAMonoidExpertHead(nn.Module):
    """Sub-bit (`0.396 BPW`) TISA Language-Monoid FFN Expert Head.

    `gate_mode`:
      - `"swiglu"`     : Standard `SiLU(g) * u` (isolates the pure monoid weight-basis effect!)
      - `"poly_logic"` : Division-free `s = -1` polynomial Boolean / Twisted-Leibniz interaction
                         `F_{2, q}(sigmoid(g), sigmoid(u)) * u` with per-channel `q in (-2, 0)`
                         (XOR <-> OR <-> Add) and optional analytical Mobius dropout (`rho_train`)!
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        gate_mode: str = "swiglu",
        rho_train: float = 1.0,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        assert gate_mode in ("swiglu", "poly_logic"), f"Unknown gate_mode: {gate_mode!r}"
        hidden_dim = ((hidden_dim + 7) // 8) * 8
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.gate_mode = gate_mode
        self.rho_train = float(rho_train)
        self.max_visits = max_visits

        self.w_gate_up = TISAMonoidTernaryLinear(d_model, 2 * hidden_dim, seed=seed, max_visits=max_visits)
        self.w_down = TISAMonoidTernaryLinear(hidden_dim, d_model, seed=seed + 202, max_visits=max_visits)

        if gate_mode == "poly_logic":
            # q = -2 * sigmoid(q_logit) in (-2, 0); init q = -1.0 (exact probabilistic OR!)
            self.q_logits: Optional[nn.Parameter] = nn.Parameter(torch.zeros(max_visits, hidden_dim))
        else:
            self.q_logits = None
        self.last_diag: Dict[str, float] = {}

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        uh = self.w_gate_up(x, visit_idx=visit_idx)
        g, u = uh.chunk(2, dim=-1)
        if self.gate_mode == "poly_logic" and self.q_logits is not None:
            v = min(visit_idx, self.max_visits - 1)
            q = -2.0 * torch.sigmoid(self.q_logits[v].float())
            rho = self.rho_train if self.training else 1.0
            # Bounded Boolean pair [sigmoid(g), sigmoid(u)] -> exact division-free F_{2,q} = a + b + q*a*b!
            pair = torch.stack((torch.sigmoid(g.float()), torch.sigmoid(u.float())), dim=-2)
            env = poly_logic_fold(pair, q, rho=rho).to(x.dtype)
            gated = env * u
            if not self.training:
                with torch.no_grad():
                    self.last_diag = {"q_mean": round(float(q.mean().item()), 4)}
        else:
            gated = F.silu(g) * u
        return self.w_down(gated, visit_idx=visit_idx)
