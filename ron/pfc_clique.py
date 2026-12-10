"""Round 46 — Primate PFC Curved Gauge 3-Clique (`300` + `120D` + `SLN` Adjoint Duality + `EllipticChar` A_2)!

Synthesizes all three research tracks into ONE exact iso-MB (0.645 MB) cross-algebra:
  1. `120D` Broadcast Regulator (`Weyl+DFT`) driving all 3 vertices of a Complete `300` Clique
  2. Complete `300` Clique over the 3 Real Forms of SL(2, C):
       - Vertex H: Hermitian Pauli + Phi_q (Cartan complement)
       - Vertex Q: Elliptic Quaternion SU(2) (compact real form)
       - Vertex S: Hyperbolic Split-Quaternion SL(2, R) (split real form)
  3. Exact Primate Cortical `SLN` Adjoint Bridge Duality (SLN(u->v) + SLN(v->u) == 1.00):
       - Forward edges use 3 dynamic canonical 8x8 orthogonal bridges (B_HQ, B_QS, B_SH)
       - Reverse edges use their EXACT adjoint transposes (B_HQ^T, B_QS^T, B_SH^T)
       - Learned per-token/per-visit SLN split s in (0, 1) forward vs (1 - s) backward!
       - Forms a curved discrete O(8) gauge connection on a triangle with measurable Wilson loop W_tri = B_SH B_QS B_HQ!
  4. Optional `EllipticChar.lean` Zero-Trace A_2 Conservation Projection (`use_a2_trace=True`):
       - Projects the 3-vertex clique exchange updates (dH, dQ, dS) onto the exact Weierstrass horizontal-chord
         trace kernel: dH + dQ + dS == 0 with bounded g_2/2 energy (exact lateral competitive redistribution!).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamic_bridge import BRIDGE_NAMES, build_canonical_bridges_8x8
from .hetero_moe import AlgebraicExpertHead
from .residual_gates import PhiQHyperopResidual


class AdjointGaugeEdge(nn.Module):
    """Single undirected edge of the `300` Clique carrying a forward 8x8 canonical bridge B
    and its exact adjoint B^T backward, weighted by a learned Primate-PFC `SLN` split (s, 1-s)!
    """

    def __init__(self, d_model: int, init_bridge_idx: int = 0, max_visits: int = 1) -> None:
        super().__init__()
        assert d_model % 8 == 0
        self.d_model = d_model
        self.max_visits = max_visits
        self.register_buffer("bridges", build_canonical_bridges_8x8(torch.float32))  # [5, 8, 8]
        # Dynamic bridge selector + dynamic SLN feedforward/feedback split (5 + 1 = 6 outputs)
        self.router = nn.Linear(d_model, 6, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, 6))
        with torch.no_grad():
            # Gentle canonical prior toward the mathematically natural intertwiner for this edge
            self.visit_bias[:, init_bridge_idx].fill_(0.35)
        self.last_diag: Dict[str, object] = {}

    def get_operator_and_sln(self, cond: torch.Tensor, visit_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (B_dyn [B, T, 8, 8], sln [B, T, 1] in (0, 1))."""
        v = min(visit_idx, self.max_visits - 1)
        out = self.router(cond) + self.visit_bias[v].to(cond.dtype)
        b_probs = F.softmax(out[..., :5].float(), dim=-1).to(cond.dtype)
        sln = torch.sigmoid(out[..., 5:6].float()).to(cond.dtype)  # s in (0, 1); reverse gets (1 - s)!
        B_dyn = torch.einsum("btk,krc->btrc", b_probs, self.bridges.to(cond.dtype))
        if not self.training:
            with torch.no_grad():
                mp = b_probs.float().mean(dim=(0, 1)).tolist()
                self.last_diag = {
                    "b": {n: round(float(x), 4) for n, x in zip(BRIDGE_NAMES, mp)},
                    "sln": round(float(sln.float().mean().item()), 4),
                }
        return B_dyn, sln

    @staticmethod
    def apply_fwd(z: torch.Tensor, B_dyn: torch.Tensor) -> torch.Tensor:
        B, T, D = z.shape
        return torch.matmul(z.reshape(B, T, D // 8, 8), B_dyn.transpose(-1, -2)).reshape(B, T, D)

    @staticmethod
    def apply_adj(z: torch.Tensor, B_dyn: torch.Tensor) -> torch.Tensor:
        # Exact adjoint transpose B^T applied to row vectors: z_row @ (B^T)^T = z_row @ B!
        B, T, D = z.shape
        return torch.matmul(z.reshape(B, T, D // 8, 8), B_dyn).reshape(B, T, D)


def elliptic_a2_trace_project(
    dH: torch.Tensor,
    dQ: torch.Tensor,
    dS: torch.Tensor,
    g2_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 3-vertex clique exchange updates onto the exact Weierstrass Horizontal-Chord Trace Kernel
    (EllipticChar.lean: x + y + z == 0, x^2 + y^2 + z^2 bounded by g2/2 -> A_2 root-plane circle!).
    """
    mean3 = (dH + dQ + dS) / 3.0
    pH = dH - mean3
    pQ = dQ - mean3
    pS = dS - mean3
    # Smooth bounded energy conservation (exact g_2/2 radius when norm exceeds scale, smooth RMS otherwise)
    e2 = (pH.float().pow(2) + pQ.float().pow(2) + pS.float().pow(2))  # [B, T, D]
    rad = F.softplus(g2_scale.float()).clamp(min=0.25, max=4.0)
    norm_fac = (rad / torch.sqrt(e2 + 1e-4)).clamp(max=2.0).to(dH.dtype)
    return pH * norm_fac, pQ * norm_fac, pS * norm_fac


class PFCClique300FFN(nn.Module):
    """Primate Prefrontal Cortex Curved Gauge 3-Clique (`300` + `120D` + `SLN` Adjoint + optional `EllipticChar` A_2)."""

    def __init__(
        self,
        d_model: int,
        h_weyl: int = 1408,
        h_quad: int = 704,
        use_a2_trace: bool = False,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_a2_trace = use_a2_trace
        self.max_visits = max_visits
        self.stage_names = ["weyl_120D", "herm_300", "quat_300", "split_300"]

        # 120D Regulator + 3 Real-Form Vertices of the Complete 300 Clique
        self.e_reg = AlgebraicExpertHead(d_model, h_weyl, spec="weyl_dft", seed=seed, max_visits=max_visits)
        self.e_H = AlgebraicExpertHead(d_model, h_quad, spec="hermitian_phiq", seed=seed + 313, max_visits=max_visits)
        self.e_Q = AlgebraicExpertHead(d_model, h_quad, spec="quat", seed=seed + 626, max_visits=max_visits)
        self.e_S = AlgebraicExpertHead(d_model, h_quad, spec="split_quat", seed=seed + 939, max_visits=max_visits)

        # Regulator broadcast bridge + 3 undirected adjoint gauge edges of the 300 triangle:
        #   - edge_HQ: Cartan prior (idx 1 = J_cartan)
        #   - edge_QS: Wick prior   (idx 4 = W_wick)
        #   - edge_SH: DFT prior    (idx 2 = F_dft)
        self.b_reg = AdjointGaugeEdge(d_model, init_bridge_idx=0, max_visits=max_visits)
        self.edge_HQ = AdjointGaugeEdge(d_model, init_bridge_idx=1, max_visits=max_visits)
        self.edge_QS = AdjointGaugeEdge(d_model, init_bridge_idx=4, max_visits=max_visits)
        self.edge_SH = AdjointGaugeEdge(d_model, init_bridge_idx=2, max_visits=max_visits)

        self.alphas = nn.Parameter(torch.full((max_visits, 4), 0.30))  # [reg, H, Q, S]
        if use_a2_trace:
            self.g2_scale = nn.Parameter(torch.full((max_visits, d_model), 1.0))
        else:
            self.g2_scale = None

        self.stage_router = nn.Linear(d_model, 4, bias=False)
        nn.init.normal_(self.stage_router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, 4))
        self.comp_gates = nn.ModuleList(
            [
                PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
                for _ in range(3)
            ]
        )
        self.last_diag: Dict[str, object] = {}

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        D = self.d_model
        dt = x.dtype
        probs = F.softmax((self.stage_router(x) + self.visit_bias[v].to(dt)).float(), dim=-1).to(dt)
        w = probs * 2.0

        # 1. 120D Regulator broadcasts into all 3 vertices of the 300 clique
        z_reg = self.e_reg(x, visit_idx=visit_idx)
        B_reg, _ = self.b_reg.get_operator_and_sln(x, visit_idx=visit_idx)
        x_clq = F.rms_norm(x + self.alphas[v, 0].to(dt) * AdjointGaugeEdge.apply_fwd(z_reg, B_reg), (D,))

        # 2. Pass 1: all 3 Real-Form vertices execute in parallel
        z_H1 = self.e_H(x_clq, visit_idx=visit_idx)
        z_Q1 = self.e_Q(x_clq, visit_idx=visit_idx)
        z_S1 = self.e_S(x_clq, visit_idx=visit_idx)

        # 3. Curved Discrete O(8) Gauge Exchange with exact Primate-PFC SLN adjoint duality (s forward, 1-s adjoint!)
        B_HQ, s_HQ = self.edge_HQ.get_operator_and_sln(x, visit_idx=visit_idx)
        B_QS, s_QS = self.edge_QS.get_operator_and_sln(x, visit_idx=visit_idx)
        B_SH, s_SH = self.edge_SH.get_operator_and_sln(x, visit_idx=visit_idx)

        dH = (1.0 - s_HQ) * AdjointGaugeEdge.apply_adj(z_Q1, B_HQ) + s_SH * AdjointGaugeEdge.apply_fwd(z_S1, B_SH)
        dQ = s_HQ * AdjointGaugeEdge.apply_fwd(z_H1, B_HQ) + (1.0 - s_QS) * AdjointGaugeEdge.apply_adj(z_S1, B_QS)
        dS = s_QS * AdjointGaugeEdge.apply_fwd(z_Q1, B_QS) + (1.0 - s_SH) * AdjointGaugeEdge.apply_adj(z_H1, B_SH)

        if self.use_a2_trace and self.g2_scale is not None:
            dH, dQ, dS = elliptic_a2_trace_project(dH, dQ, dS, self.g2_scale[v])

        # 4. Pass 2: each vertex updates on its bridged clique exchange message
        z_H2 = self.e_H(F.rms_norm(x + self.alphas[v, 1].to(dt) * dH, (D,)), visit_idx=visit_idx)
        z_Q2 = self.e_Q(F.rms_norm(x + self.alphas[v, 2].to(dt) * dQ, (D,)), visit_idx=visit_idx)
        z_S2 = self.e_S(F.rms_norm(x + self.alphas[v, 3].to(dt) * dS, (D,)), visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(4.0)
                # Measure live Wilson loop holonomy curvature ||B_SH @ B_QS @ B_HQ - I_8||_F!
                W_tri = torch.matmul(torch.matmul(B_SH.float(), B_QS.float()), B_HQ.float())
                I8 = torch.eye(8, device=x.device, dtype=torch.float32)
                wilson_curv = float(torch.linalg.norm(W_tri - I8, dim=(-2, -1)).mean().item())
                self.last_diag = {
                    "stage_p": {n: round(float(val), 4) for n, val in zip(self.stage_names, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "wilson_curv": round(wilson_curv, 4),
                    "HQ": self.edge_HQ.last_diag,
                    "QS": self.edge_QS.last_diag,
                    "SH": self.edge_SH.last_diag,
                }

        y = w[..., 0:1] * z_reg
        y = self.comp_gates[0](y, w[..., 1:2] * z_H2, visit_idx=visit_idx)
        y = self.comp_gates[1](y, w[..., 2:3] * z_Q2, visit_idx=visit_idx)
        y = self.comp_gates[2](y, w[..., 3:4] * z_S2, visit_idx=visit_idx)
        return y
