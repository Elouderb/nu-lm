"""Paper 8 §3 (`algebra_interpolation.tex` Eq. 62): Invertible Dual-Quaternion -> Octonion Bilinear Pencil FFN!

Implements the exact 8D Cayley-Dickson / Dual-Quaternion-to-Octonion bilinear pencil on `H + H*l = R^8`:
    (a, b) ★_q (c, d) = ( a*c - q * conj(d)*b,   (1 - q)*(a*d + b*c) + q*(d*a + b*conj(c)) )

Verified algebraic properties (Paper 8 Thm. 1-2):
  - Exact two-sided unit `e_0 = (1, 0)` for EVERY `q in R` (`1 ★_q x = x ★_q 1 = x`).
  - At `q = 0`: exact associative Dual Quaternions `D ⊗ H`.
  - At `q = 1`: exact Hurwitz Octonions `O` (exact norm multiplicativity `|x ★_1 y| = |x| |y|`!).
  - Exact division-algebra phase transition at `q = 1/2`: `(R^8, ★_q)` is an invertible 8D real
    division algebra (zero-divisor-free!) if and only if `q in (1/2, inf)`, with smoothly tunable
    non-associative 3-way binding `[x, y, z]_q ∝ q(q - 1)`!

Here `OctonionPencilFFN` uses `★_q` (with `q` locked inside the invertible division-algebra chamber
`(0.55, 1.0]` by default, or fixed `q=0` / `q=1` for ablations) to replace elementwise SwiGLU
gating `silu(g) * u` with full 8D non-associative division-algebra bilinear binding `silu(g) ★_q u`
at IDENTICAL parameter count!
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_octonion_kernel import HAS_TRITON_OCT, fused_octonion_swiglu


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton quaternion product on last axis `[..., 4]`."""
    a0, a1, a2, a3 = a.unbind(dim=-1)
    b0, b1, b2, b3 = b.unbind(dim=-1)
    return torch.stack(
        (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ),
        dim=-1,
    )


def _quat_conj(a: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton quaternion conjugate `(a0, -a1, -a2, -a3)` on last axis `[..., 4]`."""
    a0, a1, a2, a3 = a.unbind(dim=-1)
    return torch.stack((a0, -a1, -a2, -a3), dim=-1)


def octonion_pencil_mul(x: torch.Tensor, y: torch.Tensor, q: torch.Tensor | float) -> torch.Tensor:
    """Exact Paper 8 Eq. (62) bilinear product `x ★_q y` on `[..., 8]` = `(a, b) ★_q (c, d)`.

        first_4  = a*c - q * conj(d)*b
        second_4 = (1 - q)*(a*d + b*c) + q*(d*a + b*conj(c))
    """
    a, b = x[..., :4], x[..., 4:]
    c, d = y[..., :4], y[..., 4:]
    ac = _quat_mul(a, c)
    db = _quat_mul(_quat_conj(d), b)
    ad_bc = _quat_mul(a, d) + _quat_mul(b, c)
    da_bcj = _quat_mul(d, a) + _quat_mul(b, _quat_conj(c))
    p1 = ac - q * db
    p2 = (1.0 - q) * ad_bc + q * da_bcj
    return torch.cat((p1, p2), dim=-1)


class OctonionPencilFFN(nn.Module):
    """Iso-parameter SwiGLU replacement using Paper 8's Invertible 8D Octonion Pencil `★_q` (`q > 1/2`)!

    Standard SwiGLU:  `W_down( silu(W_gate(x)) * W_up(x) )`           (elementwise 1D product)
    OctonionPencil:   `W_down( silu(W_gate(x)) ★_q W_up(x) / sqrt(8) )` (8D division-algebra product!)

    Supports:
      - `q_mode="learned_div"` : learned per-octonion-group `q in (0.55, 1.0)` (strictly division-algebra!)
      - `q_mode="dynamic_div"` : token-conditioned `q(x) in (0.55, 1.0)` (strictly division-algebra!)
      - `q_mode="fixed_0"`     : pure associative Dual Quaternions (`q = 0.0`, ablation)
      - `q_mode="fixed_1"`     : pure Hurwitz Octonions (`q = 1.0`, ablation)
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        q_mode: str = "learned_div",
        init_q: float = 0.80,
    ) -> None:
        super().__init__()
        assert d_hidden % 8 == 0, f"OctonionPencilFFN requires d_hidden % 8 == 0 (got {d_hidden})"
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.n_oct = d_hidden // 8
        self.q_mode = q_mode

        self.w_gate_up = nn.Linear(d_model, 2 * d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

        if q_mode == "learned_div":
            p0 = max(1e-3, min(1.0 - 1e-3, (init_q - 0.55) / 0.45))
            self.q_logits = nn.Parameter(torch.full((1, 1, self.n_oct, 1), math.log(p0 / (1.0 - p0))))
            self.q_proj: Optional[nn.Linear] = None
        elif q_mode == "dynamic_div":
            p0 = max(1e-3, min(1.0 - 1e-3, (init_q - 0.55) / 0.45))
            self.q_logits = nn.Parameter(torch.full((1, 1, self.n_oct, 1), math.log(p0 / (1.0 - p0))))
            self.q_proj = nn.Linear(d_model, self.n_oct, bias=False)
            nn.init.zeros_(self.q_proj.weight)
        elif q_mode in ("fixed_0", "fixed_1"):
            self.q_logits = None
            self.q_proj = None
        else:
            raise ValueError(f"Unknown q_mode: {q_mode!r}")

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        gu = self.w_gate_up(x)
        if self.q_mode == "fixed_1" and HAS_TRITON_OCT and x.is_cuda:
            return self.w_down(fused_octonion_swiglu(gu))

        B, T, _ = x.shape
        g, u = gu.chunk(2, dim=-1)
        g = F.silu(g).view(B, T, self.n_oct, 8)
        u = u.view(B, T, self.n_oct, 8)

        if self.q_mode == "fixed_0":
            q: torch.Tensor | float = 0.0
        elif self.q_mode == "fixed_1":
            q = 1.0
        else:
            assert self.q_logits is not None
            logits = self.q_logits
            if self.q_proj is not None:
                logits = logits + self.q_proj(x).unsqueeze(-1)
            # Strictly inside Paper 8's proved 8D division-algebra chamber (0.55, 1.0)!
            q = (0.55 + 0.45 * torch.sigmoid(logits.float())).to(x.dtype)

        # Normalize by 1/sqrt(8) so variance matches elementwise SwiGLU (8-term dot per output coord!)
        prod = octonion_pencil_mul(g, u, q) * (1.0 / math.sqrt(8.0))
        return self.w_down(prod.reshape(B, T, self.d_hidden))
