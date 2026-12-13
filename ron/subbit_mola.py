"""Sub-Bit MoLA-Dense: Ultra-Cheap 0.099-BPW Weyl Micro-Expert Banks with Algebraic Feedback.

Combines three core strengths of RON into one fast, CUDA-graph-safe, RGOA-compatible primitive:
  1. Sub-1-bit capacity (`Weyl N=8, K=16`, 16x16 real blocks -> 0.09906 ideal BPW, 16x smaller
     than BitNet b1.58 and ~161x smaller than FP16): a full nonlinear SwiGLU micro-expert of
     width `h_e = 64` at `d = 256` costs only 3,072 ternary weights (~609 bytes deployed!).
  2. Batched variable-k MoLA routing (`M = 8..16` experts packed into ONE `StructuredTernaryLinear`
     `w_gate_up` + `w_down` pair -> 2 Tensor-Core GEMMs for ALL M experts, zero MoE scatter/gather!).
     Supports sigmoid variable-k (`2^M` combinatorial subsets) or smooth dense-simplex routing,
     plus optional 0-bit heterogeneous dual-domain block-DFT conjugation on half the experts so
     micro-experts are genuinely non-commuting in operator space.
  3. Direct algebraic feedback into a main algebraic operation `M(x)`:
       - `additive` : `y = M(x) + alpha * A_g(x)` (control)
       - `phiq_out` : `y = M(x) (+)_q (alpha * A_g(x))` via fused 1-solve `CenterGaugeOddPhiQResidual`
       - `sandwich` : Non-commuting Conjugation Sandwich `A_g o M o A_g` (ZERO extra params for Tick 2!):
            delta_1 = A_g(x)
            x'      = RMSNorm(x (+)_{q1} alpha_1 * delta_1)
            y_main  = M(x')
            delta_2 = A_g(y_main)
            y       = y_main (+)_{q2} alpha_2 * delta_2
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bridge_upgrades import CenterGaugeOddPhiQResidual
from .heisenberg import (
    StructuredTernaryLinear,
    apply_block_transform,
    build_unitary_transform_matrix,
)
from .triton_octonion_kernel import HAS_TRITON_OCT, fused_octonion_swiglu


class SubBitMicroExpertBank(nn.Module):
    """Batched bank of `M` ultra-cheap `0.099 BPW` (`Weyl N=8, K=16`) nonlinear SwiGLU micro-experts.

    All `M` micro-experts execute in 2 fused Tensor-Core GEMMs (`w_gate_up` + `w_down`) with
    per-token variable-k MoLA gates `g_e(x)` applied directly inside the SwiGLU hidden state:
        A_g(x) = W_down( [g_1(x) * u_1 ; ... ; g_M(x) * u_M] )
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        expert_hidden: int = 64,
        N: int = 8,
        K: int = 16,
        router_type: str = "sigmoid",  # "sigmoid" (MoLA variable-k) | "simplex" (dense smooth)
        hetero_dft: bool = True,
        use_octonion_gate: bool = False,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        blk = 2 * N
        assert d_model % blk == 0, f"d_model={d_model} must be divisible by 2N={blk}"
        assert expert_hidden % blk == 0, f"expert_hidden={expert_hidden} must be divisible by 2N={blk}"
        assert router_type in ("sigmoid", "simplex"), f"Unknown router_type: {router_type!r}"

        self.d_model = d_model
        self.n_experts = n_experts
        self.expert_hidden = expert_hidden
        self.total_hidden = n_experts * expert_hidden
        self.N = N
        self.K = K
        self.blk = blk
        self.router_type = router_type
        self.hetero_dft = hetero_dft
        self.use_octonion_gate = use_octonion_gate
        self.max_visits = max_visits

        # Single contiguous 0.099 BPW Weyl bank for ALL M micro-experts (2 Tensor-Core GEMMs total!)
        self.w_gate_up = StructuredTernaryLinear(
            d_model, 2 * self.total_hidden, N=N, K=K, kind="weyl", seed=seed, max_visits=max_visits
        )
        self.w_down = StructuredTernaryLinear(
            self.total_hidden, d_model, N=N, K=K, kind="weyl", seed=seed + 137, max_visits=max_visits
        )

        # Lightweight variable-k combinatorial router (per-token + per-visit bias)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        init_b = -0.25 if router_type == "sigmoid" else 0.0
        self.visit_bias = nn.Parameter(torch.full((max_visits, n_experts), init_b))

        # Optional 0-bit heterogeneous dual-domain DFT conjugation on odd-indexed experts
        # Creates non-commuting (primal vs frequency-domain) micro-experts at ZERO extra params!
        if hetero_dft:
            self.register_buffer("F_dft", build_unitary_transform_matrix(N, "dft", seed=seed + 7))
        else:
            self.F_dft = None

        self.last_diag: Dict[str, float] = {}

    def route(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        dt = x.dtype
        logits = (self.router(x) + self.visit_bias[v].to(dt)).float()
        if self.router_type == "sigmoid":
            # Scale by 1 / sqrt(M / 2) so ~50% active experts give unit-order output variance
            g = torch.sigmoid(logits) * (1.0 / math.sqrt(max(self.n_experts * 0.5, 1.0)))
        else:
            # Smooth dense-simplex weighting (exact match to RON-v5 stage_router convention)
            g = F.softmax(logits, dim=-1) * math.sqrt(float(self.n_experts))
        return g.to(dt)

    def forward(
        self,
        x: torch.Tensor,
        gates: Optional[torch.Tensor] = None,
        visit_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = x.shape[:-1]
        if gates is None:
            gates = self.route(x, visit_idx=visit_idx)  # [..., M]

        gu = self.w_gate_up(x, visit_idx=visit_idx)  # [..., 2 * M * h_e]
        if self.use_octonion_gate and HAS_TRITON_OCT and gu.is_cuda and (gu.shape[-1] % 16 == 0):
            act = fused_octonion_swiglu(gu).reshape(*lead, self.n_experts, self.expert_hidden)
        else:
            g_pre, u_pre = gu.chunk(2, dim=-1)
            act = (F.silu(g_pre) * u_pre).reshape(*lead, self.n_experts, self.expert_hidden)

        if self.hetero_dft and self.F_dft is not None and self.n_experts >= 2:
            # Apply 0-bit unitary DFT to odd micro-experts -> non-commuting phase-space diversity
            even = act[..., 0::2, :]
            odd = apply_block_transform(act[..., 1::2, :], self.F_dft)
            act = torch.stack((even, odd), dim=-2).reshape(*lead, self.n_experts, self.expert_hidden)

        # Variable-k MoLA gating right inside the batched hidden state (zero scatter/gather!)
        act = (act * gates.unsqueeze(-1)).reshape(*lead, self.total_hidden)
        out = self.w_down(act, visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                g32 = gates.float()
                self.last_diag = {
                    "gate_mean": round(float(g32.mean().item()), 4),
                    "gate_std": round(float(g32.std().item()), 4),
                }
        return out, gates

    def deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        b1 = self.w_gate_up.deployed_bits(scale_bits=scale_bits)
        b2 = self.w_down.deployed_bits(scale_bits=scale_bits)
        r_bits = float((self.router.weight.numel() + self.visit_bias.numel()) * scale_bits)
        return {
            "raw_binary_bits": b1["raw_binary_bits"] + b2["raw_binary_bits"],
            "router_bits": r_bits,
            "total_bits": b1["total_bits"] + b2["total_bits"] + r_bits,
            "ideal_bpw": b1["ideal_bpw"],
        }


class SubBitMoLAAlgebraicFFN(nn.Module):
    """Wraps ANY main algebraic FFN `main_ffn` with a `SubBitMicroExpertBank` (`0.099 BPW`).

    Coupling modes:
      - `additive` : `M(x) + alpha * A_g(x)` (parallel additive MoE control)
      - `phiq_out` : `M(x) (+)_q (alpha * A_g(x))` (smooth CenterOddPhiQ output composition)
      - `sandwich` : Non-commuting Conjugation Sandwich `A_g o M o A_g` (zero extra params for Tick 2!)
    """

    def __init__(
        self,
        d_model: int,
        main_ffn: nn.Module,
        n_experts: int = 8,
        expert_hidden: int = 64,
        coupling: str = "sandwich",
        router_type: str = "sigmoid",
        hetero_dft: bool = True,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        assert coupling in ("additive", "phiq_out", "sandwich"), f"Unknown coupling: {coupling!r}"
        self.d_model = d_model
        self.main_ffn = main_ffn
        self.coupling = coupling
        self.max_visits = max_visits

        self.bank = SubBitMicroExpertBank(
            d_model=d_model,
            n_experts=n_experts,
            expert_hidden=expert_hidden,
            N=8,
            K=16,
            router_type=router_type,
            hetero_dft=hetero_dft,
            seed=seed,
            max_visits=max_visits,
        )
        self.alpha_pre = nn.Parameter(torch.zeros((max_visits,)))
        self.alpha_post = nn.Parameter(torch.full((max_visits,), 0.05))

        if coupling in ("phiq_out", "sandwich"):
            self.post_comp: Optional[CenterGaugeOddPhiQResidual] = CenterGaugeOddPhiQResidual(
                d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.30, dynamic_q=True, gate_rank=16
            )
        else:
            self.post_comp = None

        if coupling == "sandwich":
            self.pre_comp: Optional[CenterGaugeOddPhiQResidual] = CenterGaugeOddPhiQResidual(
                d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.30, dynamic_q=True, gate_rank=16
            )
        else:
            self.pre_comp = None

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        dt = x.dtype

        if self.coupling == "additive":
            y_main = self.main_ffn(x)
            delta, _ = self.bank(x, visit_idx=visit_idx)
            return y_main + self.alpha_post[v].to(dt) * delta

        if self.coupling == "phiq_out":
            y_main = self.main_ffn(x)
            delta, _ = self.bank(x, visit_idx=visit_idx)
            assert self.post_comp is not None
            return self.post_comp(y_main, self.alpha_post[v].to(dt) * delta, visit_idx=visit_idx)

        # Conjugation Sandwich: A_g o M o A_g (shared weights & active combinatorial subset g!)
        assert self.pre_comp is not None and self.post_comp is not None
        delta_1, g = self.bank(x, visit_idx=visit_idx)
        x_warped = F.rms_norm(
            self.pre_comp(x, self.alpha_pre[v].to(dt) * delta_1, visit_idx=visit_idx),
            (self.d_model,),
        )
        y_main = self.main_ffn(x_warped)
        delta_2, _ = self.bank(y_main, gates=g, visit_idx=visit_idx)
        return self.post_comp(y_main, self.alpha_post[v].to(dt) * delta_2, visit_idx=visit_idx)


class RONv5SubBitMoLABlock(nn.Module):
    """Wraps a `RON-v5` block with a `0.099 BPW` `SubBitMicroExpertBank` feeding directly into its algebra!

    Two coupling modes:
      - `recip_inject`: Tick 1 (`delta_1 = A_g(x_0)`) injects combinatorial micro-expert context
        directly into the `Herm+PhiQ <-> Quat` reciprocal exchange (`z_q` & `f_2`), and zero-extra-param
        Tick 2 (`delta_2 = A_g(0.5*(f_2+z_q))`) folds back into the final `CenterOddPhiQ` readout!
      - `sandwich`    : Full Conjugation Sandwich (`A_g o RONv5_Core o A_g`) wrapping the 4-algebra
        + mixer core before `out_res`.
    """

    def __init__(
        self,
        base_blk: nn.Module,
        n_experts: int = 8,
        expert_hidden: int = 64,
        mode: str = "recip_inject",
        router_type: str = "sigmoid",
        hetero_dft: bool = True,
        use_octonion_gate: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        assert mode in ("recip_inject", "sandwich"), f"Unknown mode: {mode!r}"
        self.blk = base_blk
        self.mode = mode
        D = base_blk.d_model
        mv = base_blk.max_visits

        self.bank = SubBitMicroExpertBank(
            d_model=D,
            n_experts=n_experts,
            expert_hidden=expert_hidden,
            N=8,
            K=16,
            router_type=router_type,
            hetero_dft=hetero_dft,
            use_octonion_gate=use_octonion_gate,
            seed=seed,
            max_visits=mv,
        )
        self.alpha_pre = nn.Parameter(torch.zeros((mv,)))
        self.alpha_post = nn.Parameter(torch.full((mv,), 0.05))
        self.pre_comp = CenterGaugeOddPhiQResidual(
            D, max_visits=mv, init_gamma=1.0, init_q=0.30, dynamic_q=True, gate_rank=16
        )
        self.post_comp = CenterGaugeOddPhiQResidual(
            D, max_visits=mv, init_gamma=1.0, init_q=0.30, dynamic_q=True, gate_rank=16
        )

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        engram_raw: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state=None,
        visit_idx: int = 0,
    ):
        from .pfc_clique import AdjointGaugeEdge
        from .triton_v5_kernels import fused_bridge8_add_rmsnorm

        blk = self.blk
        v = min(visit_idx, blk.max_visits - 1)
        D = blk.d_model
        dt = h.dtype

        if blk.engram_inj is not None and engram_raw is not None:
            if blk.engram_visit_limit is None or visit_idx < blk.engram_visit_limit:
                h = h + blk.engram_inj(h, engram_raw)

        x = F.rms_norm(h, (D,))
        if self.mode == "sandwich":
            d1, g_mola = self.bank(x, visit_idx=visit_idx)
            x = F.rms_norm(self.pre_comp(x, self.alpha_pre[v].to(dt) * d1, visit_idx=visit_idx), (D,))
        else:
            d1 = None
            g_mola = None

        probs = F.softmax((blk.stage_router(x) + blk.visit_bias[v].to(dt)).float(), dim=-1).to(dt)
        w = probs * math.sqrt(5.0)

        # 1. Phase-Space Weyl+DFT Broadcast
        z_w = blk.e_weyl(x, visit_idx=visit_idx)
        B_entry = blk.b_entry.get_B_dyn(x, visit_idx=visit_idx)
        x_0 = fused_bridge8_add_rmsnorm(z_w, x, B_entry, blk.alphas[v, 0], adjoint=False)

        if self.mode == "recip_inject":
            # Sub-bit micro-experts read x_0 and inject directly into the Herm <-> Quat reciprocal loop!
            d1, g_mola = self.bank(x_0, visit_idx=visit_idx)
            x_inj = self.alpha_pre[v].to(dt) * d1
        else:
            x_inj = None

        # 2. Coupled Reciprocal Pair: Herm+PhiQ <--> Quad-Triad Mixer <--> Quat
        f_1 = blk.e_herm(x_0, visit_idx=visit_idx)
        B_mf, s_mf = blk.edge_mf.get_operator_and_sln(x, visit_idx=visit_idx)
        sc_mf_adj = blk.alphas[v, 1].to(dt) * (2.0 * (1.0 - s_mf))
        x_q = fused_bridge8_add_rmsnorm(f_1, x_0, B_mf, sc_mf_adj, adjoint=True)
        if blk._decoupled_q:
            m_1, state = blk.mixer(x_0, cos=cos, sin=sin, q_input=x_q, active_mask=active_mask, state=state)
        else:
            m_1, state = blk.mixer(x_q, cos=cos, sin=sin, active_mask=active_mask, state=state)

        m_alg = (2.0 * s_mf) * AdjointGaugeEdge.apply_fwd(m_1, B_mf)
        B_hq, s_hq = blk.edge_hq.get_operator_and_sln(x, visit_idx=visit_idx)

        base_q = x + blk.alphas[v, 2].to(dt) * m_alg
        base_h = x + (0.5 * blk.alphas[v, 4].to(dt)) * m_alg
        if x_inj is not None:
            # Smooth CenterOddPhiQ injection into BOTH sides of the Herm <-> Quat reciprocal exchange!
            base_q = self.pre_comp(base_q, x_inj, visit_idx=visit_idx)
            base_h = base_h + 0.5 * x_inj

        z_q = blk.e_quat(
            fused_bridge8_add_rmsnorm(f_1, base_q, B_hq, blk.alphas[v, 3].to(dt) * (2.0 * s_hq), adjoint=False),
            visit_idx=visit_idx,
        )
        f_2 = blk.e_herm(
            fused_bridge8_add_rmsnorm(z_q, base_h, B_hq, blk.alphas[v, 4].to(dt) * (1.0 - s_hq), adjoint=True),
            visit_idx=visit_idx,
        )

        # 3. Regulated Hyperbolic Split-Quaternion Readout
        B_exit = blk.b_exit.get_B_dyn(x, visit_idx=visit_idx)
        pair_mid = 0.5 * (f_2 + z_q)
        z_sq = blk.e_split(
            fused_bridge8_add_rmsnorm(pair_mid, x, B_exit, blk.alphas[v, 5], adjoint=False),
            visit_idx=visit_idx,
        )

        # 4. Unified Construction A Phi_q Spatio-Temporal Composition
        y = w[..., 0:1] * z_w
        y = blk.comp_gates[0](y, w[..., 1:2] * m_1, visit_idx=visit_idx)
        y = blk.comp_gates[1](y, w[..., 2:3] * f_2, visit_idx=visit_idx)
        y = blk.comp_gates[2](y, w[..., 3:4] * z_q, visit_idx=visit_idx)
        y = blk.comp_gates[3](y, w[..., 4:5] * z_sq, visit_idx=visit_idx)

        # 5. Zero-Extra-Param Tick 2 Feedback back into the main algebraic readout!
        tick2_in = pair_mid if self.mode == "recip_inject" else y
        d2, _ = self.bank(tick2_in, gates=g_mola, visit_idx=visit_idx)
        y = self.post_comp(y, self.alpha_post[v].to(dt) * d2, visit_idx=visit_idx)
        return blk.out_res(h, y, visit_idx=visit_idx), state

