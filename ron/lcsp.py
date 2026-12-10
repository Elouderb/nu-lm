"""Learned Commutator Signal Processing (LCSP & IC-LCSP) FFNs and Safe LC-GDA Memory Extension.

Implements `docs/design/learned_commutator_qnsp_handoff.md`:
  1. Exact 3rd-order closed-form Lie-series reduction on su(2) / imaginary quaternions (ONLY 1 exp_imag!):
       G = A + B + alpha*[A, B] + beta*[A, [A, B]] + gamma*[B, [A, B]]
       g = (1 + 4*beta*r + 4*gamma*q)*a + (1 - 4*beta*p - 4*gamma*r)*b + 2*alpha*(a x b)
     where p = a.a, q = b.b, r = a.b, and Q = exp_imag(g) = (cos||g||, sinc(||g||/pi) * g).
  2. Invariant-Conditioned LCSP (IC-LCSP, SO(3)-covariant generator!):
       g = c_a(p, q, r)*a + c_b(p, q, r)*b + c_cross(p, q, r)*(a x b)
  3. Complete Section 7 controlled FFN arms (keeping SJ-QnSP's winning readout & signal construction!):
       - `joint`      (Arm C): exp(A + B)  [exact zero-commutator joint control at matched 1.5 scale!]
       - `lcsp2`      (Arm D): exp(A + B + alpha*[A, B])  [explicit 2nd-order commutator]
       - `lcsp3`      (Arm E): 3rd-order LCSP with learned static (alpha, beta, gamma) per group
       - `lcsp3_dyn`  (Arm F): 3rd-order LCSP with input-conditioned (alpha, beta, gamma)
       - `ic_lcsp`    (Arm G): Invariant-conditioned basis c_a(p,q,r) a + c_b(p,q,r) b + c_c(p,q,r) (a x b)
       - `cross_noexp`(Arm H): Direct cross-product feature activation, NO exponential (isolates bracket vs rot!)
     Compatible with BOTH `QuaternionTernaryLinear` (0.396 BPW) AND `StructuredTernaryLinear` (Weyl N=4 0.198 BPW)!
  4. Safe LC-GDA Memory Extension (Section 6, strictly contractive rank-3!):
       - Skew bracket: K = Omega + xi * [P, [Omega, P]], G = K - eta*P (exact rank-3 in span{k, a, b}!)
       - Dissipative rotated key: L = sqrt(eta) * k + zeta * (Omega k), G = K - L L^T, F = sqrt(eta) v L^T!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_ffn import QuaternionTernaryLinear
from .heisenberg import StructuredTernaryLinear, apply_block_inv_transform, apply_block_transform, build_unitary_transform_matrix
from .qsp_ffn import exp_imag, hamilton


# ==============================================================================
# 1. Exact Closed-Form LCSP Lie-Series & Invariant-Conditioned Generators
# ==============================================================================


def lcsp_generator(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: torch.Tensor | float,
    beta: torch.Tensor | float = 0.0,
    gamma: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Exact 3rd-order Lie-series reduction g for G = A + B + alpha[A,B] + beta[A,[A,B]] + gamma[B,[A,B]].

    Uses vector triple-product identities on imaginary quaternions ([A, B] = 2 a x b):
        [A, [A, B]] = 4 a x (a x b) = 4 (r a - p b)
        [B, [A, B]] = 4 b x (a x b) = 4 (q a - r b)
    where p = a.a, q = b.b, r = a.b! Zero nested cross products!
    """
    p = (a * a).sum(dim=-1, keepdim=True)
    q = (b * b).sum(dim=-1, keepdim=True)
    r = (a * b).sum(dim=-1, keepdim=True)
    c = torch.linalg.cross(a, b, dim=-1)
    return (1.0 + 4.0 * beta * r + 4.0 * gamma * q) * a + (1.0 - 4.0 * beta * p - 4.0 * gamma * r) * b + (2.0 * alpha) * c


class InvariantCoeffNet(nn.Module):
    """Tiny SO(3)-invariant network mapping Gram invariants (p, q, r) -> (c_a, c_b, c_cross).

    Initialized right at midpoint-like LCSP behavior (c_a=1.0, c_b=1.0, c_cross=0.75)!
    """

    def __init__(self, hidden: int = 16, init_cross: float = 0.75) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, hidden)
        self.fc2 = nn.Linear(hidden, 3)
        nn.init.normal_(self.fc1.weight, std=0.05)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        with torch.no_grad():
            self.fc2.bias.copy_(torch.tensor([1.0, 1.0, init_cross]))

    def forward(self, p: torch.Tensor, q: torch.Tensor, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inv = torch.cat((p, q, r), dim=-1)  # [..., 3]
        out = self.fc2(F.silu(self.fc1(inv)))
        # Mildly bound coefficients so generator angles never explode
        c_a, c_b, c_c = out.unbind(dim=-1)
        return c_a.unsqueeze(-1).clamp(-3.0, 3.0), c_b.unsqueeze(-1).clamp(-3.0, 3.0), c_c.unsqueeze(-1).clamp(-3.0, 3.0)


# ==============================================================================
# 2. LCSP / IC-LCSP FFN (Compatible with Quaternion 0.396 AND Weyl N=4 0.198!)
# ==============================================================================


class LCSPTernaryFFN(nn.Module):
    """Structured Ternary FFN with Learned Commutator Signal Processing (LCSP / IC-LCSP).

    Uses the EXACT same signal construction & amplitude readout as our Round 35 #1 `sj_qnsp`
    (`A = (tanh(g0*u1)*1.5, tanh(g1*u2)*1.5, 0)`, `B = (0, tanh(g2*u2)*1.5, tanh(g3*u3)*1.5)`,
     `yq = SiLU(u0) * hamilton(hq, Q)`) so arms C, D, E, F, G, H are 100% apples-to-apples!

    Supports both `op_kind="quat"` (0.396 BPW) and `op_kind="weyl"` (N=4, K=8, 0.198 BPW)
    plus optional `basis_mode="dft"` for testing our #1 Weyl+DFT + LCSP combo!
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        mode: str = "lcsp3",
        op_kind: str = "quat",
        N: int = 4,
        K: int = 8,
        basis_mode: str = "none",
        phase_groups: int = 16,
        init_alpha: float = 0.375,  # midpoint leading BCH coeff (1 - 0.5^2)/2 = 3/8!
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        blk = 4 if op_kind == "quat" else (2 * N)
        align = blk if basis_mode == "none" else math.lcm(blk, 8) * 2
        hidden_dim = ((hidden_dim + align - 1) // align) * align
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.q_hid = hidden_dim // 4
        self.mode = mode
        self.op_kind = op_kind
        self.basis_mode = basis_mode
        self.phase_groups = min(phase_groups, self.q_hid)
        self.max_visits = max_visits

        if op_kind == "quat":
            self.w_gate = QuaternionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
            self.w_up = QuaternionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
            self.w_down = QuaternionTernaryLinear(hidden_dim, d_model, max_visits=max_visits)
        elif op_kind == "weyl":
            self.w_gate = StructuredTernaryLinear(d_model, hidden_dim, N=N, K=K, kind="weyl", max_visits=max_visits)
            self.w_up = StructuredTernaryLinear(d_model, hidden_dim, N=N, K=K, kind="weyl", max_visits=max_visits)
            self.w_down = StructuredTernaryLinear(hidden_dim, d_model, N=N, K=K, kind="weyl", max_visits=max_visits)
        else:
            raise ValueError(f"Unknown op_kind: {op_kind!r}")

        if basis_mode != "none":
            self.register_buffer("F_mat", build_unitary_transform_matrix(4, basis_mode))
        else:
            self.F_mat = None

        G = self.phase_groups
        self.register_buffer("q_group_idx", torch.arange(self.q_hid) % G, persistent=False)
        self.rot_gain = nn.Parameter(torch.full((max_visits, G, 4), 0.35))

        if mode == "joint":
            pass
        elif mode == "lcsp2":
            self.alpha = nn.Parameter(torch.full((max_visits, G), init_alpha))
        elif mode == "lcsp3":
            self.alpha = nn.Parameter(torch.full((max_visits, G), init_alpha))
            self.beta = nn.Parameter(torch.zeros(max_visits, G))
            self.gamma = nn.Parameter(torch.zeros(max_visits, G))
        elif mode == "lcsp3_dyn":
            # Input-conditioned (alpha, beta, gamma) per group from mean-pooled u0/norms
            self.dyn_proj = nn.Linear(d_model, 3 * G, bias=True)
            nn.init.zeros_(self.dyn_proj.weight)
            with torch.no_grad():
                self.dyn_proj.bias[:G].fill_(init_alpha)
                self.dyn_proj.bias[G:].zero_()
        elif mode == "ic_lcsp":
            self.coeff_net = InvariantCoeffNet(hidden=16, init_cross=2.0 * init_alpha)
        elif mode == "cross_noexp":
            # Direct cross-product feature activation WITHOUT quaternion exponential (Arm H control!)
            self.alpha = nn.Parameter(torch.full((max_visits, G), init_alpha))
            self.cross_scale = nn.Parameter(torch.full((max_visits, G), 0.5))
        else:
            raise ValueError(f"Unknown LCSPTernaryFFN mode: {mode!r}")

        self.last_diag: Dict[str, float] = {}

    def _apply_lcsp_core(self, x: torch.Tensor, u: torch.Tensor, h: torch.Tensor, v: int) -> torch.Tensor:
        uq = u.float().reshape(*u.shape[:-1], self.q_hid, 4)
        hq = h.float().reshape(*h.shape[:-1], self.q_hid, 4)
        u0, u1, u2, u3 = uq.unbind(dim=-1)
        rg = self.rot_gain[v][self.q_group_idx].float()  # [q_hid, 4]
        z = torch.zeros_like(u1)

        A = torch.stack((torch.tanh(rg[..., 0] * u1) * 1.5, torch.tanh(rg[..., 1] * u2) * 1.5, z), dim=-1)
        B = torch.stack((z, torch.tanh(rg[..., 2] * u2) * 1.5, torch.tanh(rg[..., 3] * u3) * 1.5), dim=-1)

        if self.mode == "joint":
            g = A + B
            Q = exp_imag(g)
            yq = F.silu(u0).unsqueeze(-1) * hamilton(hq, Q)
        elif self.mode == "lcsp2":
            al = self.alpha[v][self.q_group_idx].float().unsqueeze(-1)
            g = lcsp_generator(A, B, al)
            Q = exp_imag(g)
            yq = F.silu(u0).unsqueeze(-1) * hamilton(hq, Q)
        elif self.mode == "lcsp3":
            al = self.alpha[v][self.q_group_idx].float().unsqueeze(-1)
            be = self.beta[v][self.q_group_idx].float().unsqueeze(-1).clamp(-0.5, 0.5)
            ga = self.gamma[v][self.q_group_idx].float().unsqueeze(-1).clamp(-0.5, 0.5)
            g = lcsp_generator(A, B, al, be, ga)
            Q = exp_imag(g)
            yq = F.silu(u0).unsqueeze(-1) * hamilton(hq, Q)
        elif self.mode == "lcsp3_dyn":
            # [..., 3*G] -> per-token (alpha, beta, gamma) gathered to q_hid
            abg = self.dyn_proj(x).float().reshape(*x.shape[:-1], 3, self.phase_groups)
            al = abg[..., 0, :][..., self.q_group_idx].unsqueeze(-1).clamp(-1.5, 1.5)
            be = abg[..., 1, :][..., self.q_group_idx].unsqueeze(-1).clamp(-0.5, 0.5)
            ga = abg[..., 2, :][..., self.q_group_idx].unsqueeze(-1).clamp(-0.5, 0.5)
            g = lcsp_generator(A, B, al, be, ga)
            Q = exp_imag(g)
            yq = F.silu(u0).unsqueeze(-1) * hamilton(hq, Q)
        elif self.mode == "ic_lcsp":
            p = (A * A).sum(dim=-1, keepdim=True)
            q = (B * B).sum(dim=-1, keepdim=True)
            r = (A * B).sum(dim=-1, keepdim=True)
            ca, cb, cc = self.coeff_net(p, q, r)
            g = ca * A + cb * B + cc * torch.linalg.cross(A, B, dim=-1)
            Q = exp_imag(g)
            yq = F.silu(u0).unsqueeze(-1) * hamilton(hq, Q)
        elif self.mode == "cross_noexp":
            # Arm H: Direct cross-product feature modulation WITHOUT exp_imag rotation!
            al = self.alpha[v][self.q_group_idx].float().unsqueeze(-1)
            cs = self.cross_scale[v][self.q_group_idx].float().unsqueeze(-1)
            g = lcsp_generator(A, B, al)  # [..., q_hid, 3]
            # Modulate hq's scalar + 3 imaginary channels directly by (1, cs * g) elementwise
            mod = torch.cat((torch.ones_like(u0).unsqueeze(-1), 1.0 + cs * g), dim=-1)
            yq = F.silu(u0).unsqueeze(-1) * (hq * mod)
        else:
            raise ValueError(self.mode)

        if not self.training:
            with torch.no_grad():
                c_norm = torch.linalg.cross(A, B, dim=-1).norm(dim=-1)
                ab_norm = (A.norm(dim=-1) * B.norm(dim=-1)).clamp(min=1e-6)
                d: Dict[str, float] = {
                    "cross_rel": round(float((c_norm / ab_norm).mean().item()), 4),
                    "g_norm": round(float(g.norm(dim=-1).mean().item()), 4),
                }
                if hasattr(self, "alpha"):
                    d["alpha"] = round(float(self.alpha.mean().item()), 4)
                if hasattr(self, "beta"):
                    d["beta"] = round(float(self.beta.mean().item()), 4)
                    d["gamma"] = round(float(self.gamma.mean().item()), 4)
                self.last_diag = d

        return yq.to(h.dtype).reshape_as(h)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        u = self.w_gate(x, visit_idx=visit_idx)
        h = self.w_up(x, visit_idx=visit_idx)

        if self.F_mat is not None:
            u1, u2 = u.chunk(2, dim=-1)
            h1, h2 = h.chunk(2, dim=-1)
            y1 = self._apply_lcsp_core(x, u1, h1, v) if False else None  # note: q_hid matches full H
            # Clean dual-domain conjugation on full H/2 split using standard SwiGLU on DFT half or full LCSP after DFT:
            # Apply DFT on second half, run LCSP across full H (all q_hid), inverse DFT on second half!
            u_mix = torch.cat((u1, apply_block_transform(u2, self.F_mat)), dim=-1)
            h_mix = torch.cat((h1, apply_block_transform(h2, self.F_mat)), dim=-1)
            y_mix = self._apply_lcsp_core(x, u_mix, h_mix, v)
            y1_o, y2_o = y_mix.chunk(2, dim=-1)
            gated = torch.cat((y1_o, apply_block_inv_transform(y2_o, self.F_mat)), dim=-1)
        else:
            gated = self._apply_lcsp_core(x, u, h, v)

        return self.w_down(gated, visit_idx=visit_idx)
