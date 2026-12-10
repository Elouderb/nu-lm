"""Round 47 — Grand Algebraic Synthesis (All 5 Algebras + Targeted Clash Intertwiners, Exact Iso-MB!).

Synthesizes every proven algebraic, geometric, connectomic, and Lean 4 discovery into clean iso-MB blocks:
  1. `Grand120UHybridFFN`:
       - Arm 1 (`use_logic=False`, `comp_kind="phiq"`): 4-Algebra `120U` Clean Hybrid — separates
         1-way causal `I1-FFL` temporal motif bridges (`D_tau`, `I_lam`) on Entry (`Weyl -> Pair`)
         and Exit (`Pair -> Split`) from a PURE SPATIAL Primate-PFC Adjoint `(B, B^T) + SLN`
         reciprocal exchange inside the `Herm+PhiQ <-> Quat` loop (fixing R45_1's temporal blur!).
       - Arm 2 (`use_logic=True`, `comp_kind="phiq"`): ALL 5 ALGEBRAS TOGETHER (`Weyl+DFT` +
         `Herm+PhiQ` + `Quat` + `Split-Quat` + `SubBitContinuousTriadicLogic`), with the new
         Hyperbolic->Boolean clash mediated by `H_wht` (`H_8/sqrt(8)` Walsh-Hadamard)!
       - Arm 4 (`use_logic=True`, `comp_kind="elliptic3"`): ALL 5 ALGEBRAS + Lean 4's exact
         3-Regime Elliptic composition `Phi_ell(x) = ln x + alpha*x - beta/x` (Add <-> Mul <-> Harmonic)!
  2. `GrandSeidelClique300FFN`:
       - Arm 3: ALL 5 ALGEBRAS + Serial **Gauss-Seidel** Curved Gauge `300`-Clique (`H -> Q -> S`
         serial sweep + exact adjoint closure `(B_HQ, B_QS, B_SH)` + Lean 4 `EllipticChar` A_2
         zero-trace conservation `dH + dQ + dS == 0`!) + 1-way `D_tau/I_lam` + `H_wht` Triadic Logic!
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .elliptic_boxplus import Elliptic3RegimeComp, SubBitContinuousTriadicLogicHead
from .hetero_moe import AlgebraicExpertHead
from .motif_bridge import ExtendedCanonicalBridge
from .pfc_clique import AdjointGaugeEdge, elliptic_a2_trace_project
from .residual_gates import PhiQHyperopResidual


def _make_comp_gates(comp_kind: str, n_gates: int, d_model: int, max_visits: int) -> nn.ModuleList:
    if comp_kind == "phiq":
        return nn.ModuleList(
            [
                PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
                for _ in range(n_gates)
            ]
        )
    if comp_kind == "elliptic3":
        return nn.ModuleList(
            [Elliptic3RegimeComp(d_model, max_visits=max_visits, init_gamma=1.0, gate_rank=16) for _ in range(n_gates)]
        )
    raise ValueError(f"Unknown comp_kind: {comp_kind!r}")


class Grand120UHybridFFN(nn.Module):
    """Clean 4-Algebra or All-5-Algebra Grand `120U` Synthesis FFN.

    Every algebra-clash boundary carries its mathematically matched intertwiner:
      - `Weyl+DFT -> (Herm <-> Quat)` : 1-way Spatial `{I, J, F, F^-1, W}` + causal `I1-FFL` (`D_tau`, `I_lam`)
      - `Herm+PhiQ <-> Quat`          : PURE SPATIAL Primate-PFC Adjoint `(B_hq, B_hq^T) + SLN` (`J_cartan` prior)
      - `(Herm, Quat) -> Split-Quat`  : 1-way Spatial `{I, J, F, F^-1, W}` + causal `I1-FFL` (`D_tau`, `I_lam`)
      - `Split-Quat -> Triadic Logic` : PURE SPATIAL `{I, J, F, F^-1, W, H_wht}` (Walsh-Hadamard Boolean Fourier!)
    """

    def __init__(
        self,
        d_model: int,
        h_weyl: int = 1408,
        h_quad: int = 704,
        use_logic: bool = False,
        comp_kind: str = "phiq",
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_logic = use_logic
        self.comp_kind = comp_kind
        self.max_visits = max_visits

        self.stage_names = ["weyl_dft", "herm_120U", "quat_120U", "split_quat"] + (["triadic_logic"] if use_logic else [])
        self.n_stages = len(self.stage_names)

        # 4 Continuous Sub-Bit Algebras
        self.e_weyl = AlgebraicExpertHead(d_model, h_weyl, spec="weyl_dft", seed=seed, max_visits=max_visits)
        self.e_herm = AlgebraicExpertHead(d_model, h_quad, spec="hermitian_phiq", seed=seed + 313, max_visits=max_visits)
        self.e_quat = AlgebraicExpertHead(d_model, h_quad, spec="quat", seed=seed + 626, max_visits=max_visits)
        self.e_split = AlgebraicExpertHead(d_model, h_quad, spec="split_quat", seed=seed + 939, max_visits=max_visits)

        # 1-way causal temporal bridges strictly OUTSIDE the reciprocal loop
        self.b_entry = ExtendedCanonicalBridge(d_model, temporal_mode="motif", include_wht=False, max_visits=max_visits)
        self.b_exit = ExtendedCanonicalBridge(d_model, temporal_mode="motif", include_wht=False, max_visits=max_visits)
        # Pure spatial Primate-PFC Adjoint (B, B^T) + SLN edge INSIDE the Herm <-> Quat reciprocal loop!
        self.edge_hq = AdjointGaugeEdge(d_model, init_bridge_idx=1, max_visits=max_visits)  # Cartan prior

        # Optional #5: Sub-Bit Continuous Reversible Triadic Logic + H_wht Walsh-Hadamard bridge
        if use_logic:
            self.b_logic: Optional[ExtendedCanonicalBridge] = ExtendedCanonicalBridge(
                d_model, temporal_mode="none", include_wht=True, max_visits=max_visits
            )
            with torch.no_grad():
                # Gentle prior toward H_wht (idx 5) for Continuous -> Boolean Fourier transition
                self.b_logic.visit_bias[:, 0].fill_(0.10)
                self.b_logic.visit_bias[:, 5].fill_(0.35)
            self.e_logic: Optional[SubBitContinuousTriadicLogicHead] = SubBitContinuousTriadicLogicHead(
                d_model, width=2 * d_model, depth=3, seed=seed + 1252, max_visits=max_visits
            )
        else:
            self.b_logic = None
            self.e_logic = None

        self.alphas = nn.Parameter(torch.full((max_visits, self.n_stages), 0.30))
        self.stage_router = nn.Linear(d_model, self.n_stages, bias=False)
        nn.init.normal_(self.stage_router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, self.n_stages))
        self.comp_gates = _make_comp_gates(comp_kind, self.n_stages - 1, d_model, max_visits)
        self.last_diag: Dict[str, object] = {}

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        D = self.d_model
        dt = x.dtype
        probs = F.softmax((self.stage_router(x) + self.visit_bias[v].to(dt)).float(), dim=-1).to(dt)
        w = probs * math.sqrt(float(self.n_stages))

        # 1. Phase-Space Weyl+DFT -> 1-way Temporal+Spatial bridge into reciprocal pair
        z_w = self.e_weyl(x, visit_idx=visit_idx)
        x_pair = F.rms_norm(x + self.alphas[v, 0].to(dt) * self.b_entry(z_w, x, visit_idx=visit_idx), (D,))

        # 2. Pure-Spatial Adjoint SLN 120U Reciprocal Pair: Herm+PhiQ <-> Quat (exact B forward, B^T backward!)
        z_h1 = self.e_herm(x_pair, visit_idx=visit_idx)
        z_q1 = self.e_quat(x_pair, visit_idx=visit_idx)
        B_hq, s_hq = self.edge_hq.get_operator_and_sln(x, visit_idx=visit_idx)
        # Scale SLN split by 2.0 so at neutral s=0.5 both directions carry unit residual magnitude
        m_qh = (2.0 * (1.0 - s_hq)) * AdjointGaugeEdge.apply_adj(z_q1, B_hq)
        m_hq = (2.0 * s_hq) * AdjointGaugeEdge.apply_fwd(z_h1, B_hq)
        z_h2 = self.e_herm(F.rms_norm(x + self.alphas[v, 1].to(dt) * m_qh, (D,)), visit_idx=visit_idx)
        z_q2 = self.e_quat(F.rms_norm(x + self.alphas[v, 2].to(dt) * m_hq, (D,)), visit_idx=visit_idx)

        # 3. 1-way Temporal+Spatial Exit bridge into Hyperbolic Split-Quaternion
        pair_out = self.b_exit(0.5 * (z_h2 + z_q2), x, visit_idx=visit_idx)
        z_sq = self.e_split(F.rms_norm(x + self.alphas[v, 3].to(dt) * pair_out, (D,)), visit_idx=visit_idx)

        # 4. Optional #5: H_wht Walsh-Hadamard bridge into Continuous Reversible Triadic Logic
        z_log: Optional[torch.Tensor] = None
        if self.use_logic and self.b_logic is not None and self.e_logic is not None:
            x_log = F.rms_norm(x + self.alphas[v, 4].to(dt) * self.b_logic(z_sq, x, visit_idx=visit_idx), (D,))
            z_log = self.e_logic(x_log, visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(float(self.n_stages))
                diag: Dict[str, object] = {
                    "stage_p": {n: round(float(val), 4) for n, val in zip(self.stage_names, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "b_entry": self.b_entry.last_probs,
                    "edge_hq": self.edge_hq.last_diag,
                    "b_exit": self.b_exit.last_probs,
                }
                if self.b_logic is not None:
                    diag["b_logic"] = self.b_logic.last_probs
                self.last_diag = diag

        y = w[..., 0:1] * z_w
        y = self.comp_gates[0](y, w[..., 1:2] * z_h2, visit_idx=visit_idx)
        y = self.comp_gates[1](y, w[..., 2:3] * z_q2, visit_idx=visit_idx)
        y = self.comp_gates[2](y, w[..., 3:4] * z_sq, visit_idx=visit_idx)
        if z_log is not None:
            y = self.comp_gates[3](y, w[..., 4:5] * z_log, visit_idx=visit_idx)
        return y


class GrandSeidelClique300FFN(nn.Module):
    """ALL 5 Algebras + Serial Gauss-Seidel Curved Gauge `300`-Clique + `EllipticChar` A_2 + `H_wht` Triadic Logic!

    Upgrades Round 46's parallel Jacobi `PFC-300 + A_2` (`6.4193`) to full serial Gauss-Seidel depth:
      1. `120D` Regulator (`Weyl+DFT`) -> 1-way `I1-FFL` (`D_tau, I_lam`) + spatial bridge -> `x_clq`
      2. Serial Gauss-Seidel sweep around the curved O(8) `SL(2,C)` triangle:
           H -> [B_HQ] -> Q -> [B_QS + B_SH^T] -> S
      3. Closed-triangle adjoint exchange projected onto the exact Lean 4 `EllipticChar` A_2 trace kernel
         (`dH + dQ + dS == 0`), followed by 2nd-pass refinement (`z_H2, z_Q2, z_S2`)
      4. `H_wht` Walsh-Hadamard bridge from `S` into #5 `SubBitContinuousTriadicLogic`
      5. Construction A `Phi_q` (or `Elliptic3`) composition across all 5 algebras!
    """

    def __init__(
        self,
        d_model: int,
        h_weyl: int = 1344,
        h_quad: int = 672,
        comp_kind: str = "phiq",
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_visits = max_visits
        self.stage_names = ["weyl_120D", "herm_300", "quat_300", "split_300", "triadic_logic"]

        # All 5 Algebras
        self.e_reg = AlgebraicExpertHead(d_model, h_weyl, spec="weyl_dft", seed=seed, max_visits=max_visits)
        self.e_H = AlgebraicExpertHead(d_model, h_quad, spec="hermitian_phiq", seed=seed + 313, max_visits=max_visits)
        self.e_Q = AlgebraicExpertHead(d_model, h_quad, spec="quat", seed=seed + 626, max_visits=max_visits)
        self.e_S = AlgebraicExpertHead(d_model, h_quad, spec="split_quat", seed=seed + 939, max_visits=max_visits)
        self.e_logic = SubBitContinuousTriadicLogicHead(d_model, width=2 * d_model, depth=3, seed=seed + 1252, max_visits=max_visits)

        # 1-way entry bridge with causal temporal motifs (outside the clique loop)
        self.b_reg = ExtendedCanonicalBridge(d_model, temporal_mode="motif", include_wht=False, max_visits=max_visits)
        # 3 pure-spatial adjoint gauge edges forming the curved 300 clique
        self.edge_HQ = AdjointGaugeEdge(d_model, init_bridge_idx=1, max_visits=max_visits)  # Cartan prior
        self.edge_QS = AdjointGaugeEdge(d_model, init_bridge_idx=4, max_visits=max_visits)  # Wick prior
        self.edge_SH = AdjointGaugeEdge(d_model, init_bridge_idx=2, max_visits=max_visits)  # DFT prior
        # H_wht Walsh-Hadamard exit bridge into Boolean Triadic Logic
        self.b_logic = ExtendedCanonicalBridge(d_model, temporal_mode="none", include_wht=True, max_visits=max_visits)
        with torch.no_grad():
            self.b_logic.visit_bias[:, 0].fill_(0.10)
            self.b_logic.visit_bias[:, 5].fill_(0.35)

        # Residual scales: [reg, gs_Q, gs_S, H2, Q2, S2, logic]
        self.alphas = nn.Parameter(torch.full((max_visits, 7), 0.30))
        self.g2_scale = nn.Parameter(torch.full((max_visits, d_model), 1.0))

        self.stage_router = nn.Linear(d_model, 5, bias=False)
        nn.init.normal_(self.stage_router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, 5))
        self.comp_gates = _make_comp_gates(comp_kind, 4, d_model, max_visits)
        self.last_diag: Dict[str, object] = {}

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        D = self.d_model
        dt = x.dtype
        probs = F.softmax((self.stage_router(x) + self.visit_bias[v].to(dt)).float(), dim=-1).to(dt)
        w = probs * math.sqrt(5.0)

        # 1. 120D Regulator (Weyl+DFT) + 1-way Temporal/Spatial broadcast into clique
        z_reg = self.e_reg(x, visit_idx=visit_idx)
        x_clq = F.rms_norm(x + self.alphas[v, 0].to(dt) * self.b_reg(z_reg, x, visit_idx=visit_idx), (D,))

        # Compute curved discrete O(8) gauge connection + Primate-PFC SLN splits once per token
        B_HQ, s_HQ = self.edge_HQ.get_operator_and_sln(x, visit_idx=visit_idx)
        B_QS, s_QS = self.edge_QS.get_operator_and_sln(x, visit_idx=visit_idx)
        B_SH, s_SH = self.edge_SH.get_operator_and_sln(x, visit_idx=visit_idx)

        # 2. Serial Gauss-Seidel Sweep (H -> Q -> S) for full intra-layer algebraic depth!
        z_H1 = self.e_H(x_clq, visit_idx=visit_idx)
        m_hq_gs = (2.0 * s_HQ) * AdjointGaugeEdge.apply_fwd(z_H1, B_HQ)
        z_Q1 = self.e_Q(F.rms_norm(x_clq + self.alphas[v, 1].to(dt) * m_hq_gs, (D,)), visit_idx=visit_idx)
        m_s_gs = s_QS * AdjointGaugeEdge.apply_fwd(z_Q1, B_QS) + (1.0 - s_SH) * AdjointGaugeEdge.apply_adj(z_H1, B_SH)
        z_S1 = self.e_S(F.rms_norm(x_clq + self.alphas[v, 2].to(dt) * m_s_gs, (D,)), visit_idx=visit_idx)

        # 3. Closed-Triangle Adjoint Exchange + Lean 4 EllipticChar A_2 Zero-Trace Conservation (dH + dQ + dS == 0)
        dH = (1.0 - s_HQ) * AdjointGaugeEdge.apply_adj(z_Q1, B_HQ) + s_SH * AdjointGaugeEdge.apply_fwd(z_S1, B_SH)
        dQ = s_HQ * AdjointGaugeEdge.apply_fwd(z_H1, B_HQ) + (1.0 - s_QS) * AdjointGaugeEdge.apply_adj(z_S1, B_QS)
        dS = s_QS * AdjointGaugeEdge.apply_fwd(z_Q1, B_QS) + (1.0 - s_SH) * AdjointGaugeEdge.apply_adj(z_H1, B_SH)
        dH, dQ, dS = elliptic_a2_trace_project(dH, dQ, dS, self.g2_scale[v])

        z_H2 = self.e_H(F.rms_norm(x + self.alphas[v, 3].to(dt) * dH, (D,)), visit_idx=visit_idx)
        z_Q2 = self.e_Q(F.rms_norm(x + self.alphas[v, 4].to(dt) * dQ, (D,)), visit_idx=visit_idx)
        z_S2 = self.e_S(F.rms_norm(x + self.alphas[v, 5].to(dt) * dS, (D,)), visit_idx=visit_idx)

        # 4. H_wht Walsh-Hadamard clash bridge -> #5 Continuous Reversible Triadic Logic
        x_log = F.rms_norm(x + self.alphas[v, 6].to(dt) * self.b_logic(z_S2, x, visit_idx=visit_idx), (D,))
        z_log = self.e_logic(x_log, visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(5.0)
                W_tri = torch.matmul(torch.matmul(B_SH.float(), B_QS.float()), B_HQ.float())
                I8 = torch.eye(8, device=x.device, dtype=torch.float32)
                wilson_curv = float(torch.linalg.norm(W_tri - I8, dim=(-2, -1)).mean().item())
                self.last_diag = {
                    "stage_p": {n: round(float(val), 4) for n, val in zip(self.stage_names, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "wilson_curv": round(wilson_curv, 4),
                    "b_reg": self.b_reg.last_probs,
                    "HQ": self.edge_HQ.last_diag,
                    "QS": self.edge_QS.last_diag,
                    "SH": self.edge_SH.last_diag,
                    "b_logic": self.b_logic.last_probs,
                }

        y = w[..., 0:1] * z_reg
        y = self.comp_gates[0](y, w[..., 1:2] * z_H2, visit_idx=visit_idx)
        y = self.comp_gates[1](y, w[..., 2:3] * z_Q2, visit_idx=visit_idx)
        y = self.comp_gates[2](y, w[..., 3:4] * z_S2, visit_idx=visit_idx)
        y = self.comp_gates[3](y, w[..., 4:5] * z_log, visit_idx=visit_idx)
        return y
