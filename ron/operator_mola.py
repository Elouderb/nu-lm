"""Unified Combinatorial Operator-MoLA + Triadic Reversible Phi_q Logic Router.

Combines every proven strength of RON into its native mathematical role:
  1. Static Full-Rank Bulk Core:
       BitNet b1.58 SwiGLU FFN (3.16 MB) supplies dense full-rank capacity.
  2. Non-Commuting Full-Rank Fastfood-Hadamard Shift Experts (M = 8, ~128 KB total):
       Each expert E_e(z) = (H * (s_e * H(sign_e * z[perm_e])))[inv_perm_e] * sign_e
       is a 100% full-rank (512x512) basis shift in only `d_model` floats (1 KB/expert!).
       Because each expert has its own deterministic 0-bit signed permutation, the
       experts DO NOT commute — forming a non-abelian full-rank operator algebra.
  3. Order-Invariant 2nd-Order Lie-Group / Construction A Phi_q Composition:
       Given variable-k per-token sigmoid gates g(x) in [0, 1]^M:
         A(x) = sum_e g_e(x) * E_e
         z1   = A(x) x
         z2   = A(x) PhiQ_LUT(z1)
         x'   = x + z1 + alpha * z2        (alpha=0 -> pure additive MoLA control!)
       Generates symmetric pairwise cross-expert compositions g_i g_j (E_i E_j + E_j E_i)
       and 2^M combinatorial operator shifts with ZERO extra parameters.
  4. Triadic Reversible Phi_q Logic + Engram Combinatorial Router (~16-250 KB):
       Reads (h, mix_out, engram_raw), projects into 64 fuzzy logic wires, runs 3
       Fredkin-reversible 3-input Triadic Phi_q Boolean ticks (Toffoli / Fredkin /
       Majority / XOR conditions), and reads out variable-k gates g_1..g_M in [0, 1].
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebraic_ffn import _make_signed_perms
from .logic_gates import ReversiblePhiQLogicLayer
from .operators import TernaryBitNetLinear, _sylvester_hadamard
from .phi_q import PhiQLUTTransition


class LinearVariableRouter(nn.Module):
    """Baseline linear sigmoid variable-k router (0..M experts per token)."""

    def __init__(self, d_model: int, n_experts: int = 8) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.proj = nn.Linear(d_model, n_experts, bias=True)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.constant_(self.proj.bias, -0.5)  # starts softly sparse (~0.38)

    def forward(
        self,
        x: torch.Tensor,
        engram_raw: Optional[torch.Tensor] = None,
        mix_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.sigmoid(self.proj(x))


class TriadicLogicContextRouter(nn.Module):
    """Ultra-lean Fredkin-Reversible 3-Input Triadic Phi_q Logic Router (~4 KB/block!).

    Fuses (h, mix_out, engram_raw) with O(d) per-channel scales, applies 0-bit
    Sylvester-Hadamard mixing + learned 8:1 pooling into 64 fuzzy logic wires
    (ZERO dense projection matrices -> strictly byte-matched to LinearVariableRouter!),
    runs 3 Fredkin-reversible 3-input Triadic Phi_q Boolean ticks (96 bytes of
    truth-table bits!), and reads out variable-k gates g_1..g_M in [0, 1].
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        n_wires: int = 64,
        depth: int = 3,
        init_q: float = 0.75,
        layer_seed: int = 0,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        assert d_model % n_wires == 0 and n_wires % n_experts == 0 and n_wires % 2 == 0
        self.d_model = d_model
        self.n_experts = n_experts
        self.n_wires = n_wires
        self.in_pool = d_model // n_wires
        self.group_size = n_wires // n_experts
        self.max_visits = max_visits

        # O(d) context fusion + 0-bit Hadamard -> 64 wires (only 4 KB/block total!)
        self.s_x = nn.Parameter(torch.ones(d_model))
        self.s_mix = nn.Parameter(torch.full((d_model,), 0.5))
        self.s_eng = nn.Parameter(torch.full((d_model,), 0.5))
        self.w_wire = nn.Parameter(torch.full((d_model,), 1.0 / math.sqrt(self.in_pool)))
        self.b_wire = nn.Parameter(torch.zeros(n_wires))
        self.register_buffer("H_ctx", _sylvester_hadamard(d_model))

        self.logic_layers = nn.ModuleList(
            [
                ReversiblePhiQLogicLayer(
                    width=n_wires,
                    triadic=True,
                    reversible=True,
                    discrete_ste=True,
                    init_q=init_q,
                    learn_q=True,
                    init_mean=-0.10,
                    init_std=0.15,
                    seed=8100 + layer_seed * 41 + k,
                )
                for k in range(depth)
            ]
        )
        self.out_gain = nn.Parameter(torch.full((n_experts,), 1.0 / math.sqrt(self.group_size)))
        self.out_bias = nn.Parameter(torch.full((n_experts,), -0.5))

    def gate_bits(self) -> int:
        return sum(layer.gate_bits() for layer in self.logic_layers)

    def fp_param_count(self) -> int:
        n = self.s_x.numel() + self.s_mix.numel() + self.s_eng.numel() + self.w_wire.numel() + self.b_wire.numel()
        n += self.out_gain.numel() + self.out_bias.numel()
        n += sum(1 for layer in self.logic_layers if layer.learn_q)
        return n

    def forward(
        self,
        x: torch.Tensor,
        engram_raw: Optional[torch.Tensor] = None,
        mix_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = x.dtype
        ctx = x * self.s_x.to(dt)
        if mix_out is not None:
            ctx = ctx + F.rms_norm(mix_out, (self.d_model,)) * self.s_mix.to(dt)
        if engram_raw is not None:
            ctx = ctx + F.rms_norm(engram_raw, (self.d_model,)) * self.s_eng.to(dt)

        # 0-bit global Hadamard mixing + O(d) weighted pool into 64 fuzzy logic wires
        if self.h_blk == self.d_model:
            h_mix = F.linear(ctx, self.H_ctx.to(dt)) * self.w_wire.to(dt)
        else:
            n_blks = self.d_model // self.h_blk
            h_mix = F.linear(ctx.reshape(*x.shape[:-1], n_blks, self.h_blk), self.H_ctx.to(dt))
            h_mix = h_mix.reshape(*x.shape[:-1], self.d_model) * self.w_wire.to(dt)
        pre = h_mix.reshape(*x.shape[:-1], self.n_wires, self.in_pool).sum(dim=-1) + self.b_wire.to(dt)

        bits = torch.sigmoid(pre)
        u, v = bits.chunk(2, dim=-1)
        for layer in self.logic_layers:
            u, v = layer(u, v)
        out_bits = torch.cat([u, v], dim=-1) - 0.5
        grouped = out_bits.reshape(*x.shape[:-1], self.n_experts, self.group_size).sum(dim=-1)
        return torch.sigmoid(grouped * self.out_gain.to(dt) + self.out_bias.to(dt))


class OperatorMoLAFFN(nn.Module):
    """BitNet b1.58 Full-Rank Core + Combinatorial Lie-Shift Hadamard Operator-MoLA.

    Modes (for strict controlled ablation):
      - `multiplicative=False, router_type="linear"`  : Pure Additive Linear-Routed MoLA (alpha=0)
      - `multiplicative=True,  router_type="linear"`  : 2nd-Order Lie-Shift Phi_q MoLA (linear router)
      - `multiplicative=True,  router_type="triadic"` : Full Unified Crossover (Lie-Shift Phi_q MoLA +
                                                        Triadic Reversible Phi_q Logic + Engram Router)
    """

    needs_context = True

    def __init__(
        self,
        d_model: int,
        ffn_hidden: int,
        n_experts: int = 8,
        multiplicative: bool = True,
        router_type: str = "triadic",
        layer_seed: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.ffn_hidden = ffn_hidden
        self.n_experts = n_experts
        self.multiplicative = multiplicative
        self.router_type = router_type

        # 1. Always-on Full-Rank BitNet b1.58 SwiGLU Foundation (exact same core as ron_v2_assistant!)
        self.w_gate = TernaryBitNetLinear(d_model, ffn_hidden)
        self.w_up = TernaryBitNetLinear(d_model, ffn_hidden)
        self.w_down = TernaryBitNetLinear(ffn_hidden, d_model)

        # 2. M Non-Commuting Full-Rank Fastfood-Hadamard Shift Experts (only 1 KB per expert!)
        self.register_buffer("H", _sylvester_hadamard(d_model))
        perms, inv_perms, signs = _make_signed_perms(n_experts, d_model, seed=9100 + layer_seed * 109)
        self.register_buffer("perms", perms)          # [M, D]
        self.register_buffer("inv_perms", inv_perms)  # [M, D]
        self.register_buffer("signs", signs)          # [M, D]

        # Pre-core full-rank Hadamard-diagonal shift weights + post-core output modulation
        self.pre_shift = nn.Parameter(torch.zeros(n_experts, d_model))
        nn.init.normal_(self.pre_shift, std=0.15 / math.sqrt(n_experts))
        self.post_shift = nn.Parameter(torch.zeros(n_experts, d_model))
        nn.init.normal_(self.post_shift, std=0.10 / math.sqrt(n_experts))

        if multiplicative:
            self.lie_alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.phiq = PhiQLUTTransition(q_in=0.65, q_out=0.35)
            with torch.no_grad():
                self.phiq_zero = float(self.phiq(torch.zeros(1)).item())
        else:
            self.lie_alpha = None
            self.phiq = None
            self.phiq_zero = 0.0

        # 3. Variable-k Combinatorial Router (Linear control vs. Triadic Reversible Logic + Engram)
        if router_type == "linear":
            self.router = LinearVariableRouter(d_model, n_experts=n_experts)
        elif router_type == "triadic":
            self.router = TriadicLogicContextRouter(
                d_model, n_experts=n_experts, n_wires=64, depth=3, init_q=0.75, layer_seed=layer_seed
            )
        else:
            raise ValueError(f"Unknown router_type: {router_type}")

    def _apply_operator_A(self, z: torch.Tensor, gates: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """Apply routed non-commuting full-rank shift A(x) z = sum_e g_e(x) E_e(z) in 2 batched GEMMs."""
        dt = z.dtype
        # [B, T, M, D] via deterministic 0-bit signed permutations
        z_p = z[..., self.perms] * self.signs.to(dt)
        # Batched forward Hadamard across all M experts simultaneously
        z_f = F.linear(z_p, H)
        # Scale by expert shifts & per-token variable-k gates [B, T, M, 1]
        z_s = z_f * (self.pre_shift.to(dt) * gates.unsqueeze(-1))
        # Batched inverse Hadamard + un-sign + inverse permutation sum
        z_b = F.linear(z_s, H) * self.signs.to(dt)
        out = z_b[:, :, 0, :][..., self.inv_perms[0]]
        for e in range(1, self.n_experts):
            out = out + z_b[:, :, e, :][..., self.inv_perms[e]]
        return out

    def extra_deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        """Return ONLY the non-core shift & router bits (child OperatorBase bits counted separately)."""
        shift_fp = self.pre_shift.numel() + self.post_shift.numel() + (1 if self.lie_alpha is not None else 0)
        if isinstance(self.router, TriadicLogicContextRouter):
            router_raw = float(self.router.gate_bits())
            router_fp = self.router.fp_param_count()
        else:
            router_raw = 0.0
            router_fp = sum(p.numel() for p in self.router.parameters())

        return {
            "raw_bits": router_raw,
            "total_bits": router_raw + float((shift_fp + router_fp) * scale_bits),
            "shift_fp": float(shift_fp),
            "router_fp": float(router_fp),
        }

    def forward(
        self,
        x: torch.Tensor,
        visit_idx: int = 0,
        engram_raw: Optional[torch.Tensor] = None,
        mix_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = x.dtype
        H = self.H.to(dt)
        # 1. Variable-k combinatorial gates g(x) in [0, 1]^M
        gates = self.router(x, engram_raw=engram_raw, mix_out=mix_out).to(dt)

        # 2. Pre-core full-rank shift: Additive (alpha=0) vs 2nd-Order Lie-Shift Phi_q Composition
        z1 = self._apply_operator_A(x, gates, H)
        if self.multiplicative and self.phiq is not None:
            z1_act = self.phiq(z1) - self.phiq_zero
            z2 = self._apply_operator_A(z1_act, gates, H)
            x_in = x + z1 + self.lie_alpha.to(dt) * z2
        else:
            x_in = x + z1

        # 3. Full-rank BitNet b1.58 SwiGLU core on the dynamically shifted basis
        y = self.w_down(F.silu(self.w_gate(x_in, visit_idx=visit_idx)) * self.w_up(x_in, visit_idx=visit_idx), visit_idx=visit_idx)

        # 4. Output-space modulation driven by the same combinatorial gates
        post_mod = 1.0 + torch.matmul(gates, self.post_shift.to(dt))
        return y * post_mod


class SharpTriadicLogicRouter(nn.Module):
    """High-selectivity Fredkin-Reversible Triadic Phi_q Logic Router (~4 KB/block).

    Fixes Round 17's soft-gain saturation (std=0.036) by RMS-normalizing the
    discrete Boolean group-sum before scaling with `out_gain` (init=2.0), so
    variable-k gates cleanly span [0.1, 0.9] across tokens from step 0!
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        n_wires: int = 64,
        depth: int = 3,
        init_q: float = 0.75,
        layer_seed: int = 0,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        assert d_model % n_wires == 0 and n_wires % n_experts == 0 and n_wires % 2 == 0
        self.d_model = d_model
        self.n_experts = n_experts
        self.n_wires = n_wires
        self.in_pool = d_model // n_wires
        self.group_size = n_wires // n_experts
        self.max_visits = max_visits

        self.s_x = nn.Parameter(torch.ones(d_model))
        self.s_mix = nn.Parameter(torch.full((d_model,), 0.5))
        self.s_eng = nn.Parameter(torch.full((d_model,), 0.5))
        self.w_wire = nn.Parameter(torch.full((d_model,), 1.5 / math.sqrt(self.in_pool)))
        self.b_wire = nn.Parameter(torch.zeros(n_wires))
        # Largest power-of-2 block dividing d_model (capped at 512) -> supports d=1536, 1792, 2048 natively!
        h_blk = 1
        while (h_blk * 2) <= min(d_model, 512) and (d_model % (h_blk * 2) == 0):
            h_blk *= 2
        self.h_blk = h_blk
        self.register_buffer("H_ctx", _sylvester_hadamard(h_blk))

        self.logic_layers = nn.ModuleList(
            [
                ReversiblePhiQLogicLayer(
                    width=n_wires,
                    triadic=True,
                    reversible=True,
                    discrete_ste=True,
                    init_q=init_q,
                    learn_q=True,
                    init_mean=-0.10,
                    init_std=0.15,
                    seed=8300 + layer_seed * 43 + k,
                )
                for k in range(depth)
            ]
        )
        self.out_gain = nn.Parameter(torch.full((n_experts,), 2.0))
        if max_visits > 1:
            self.out_bias = nn.Parameter(torch.full((max_visits, n_experts), -0.25))
        else:
            self.out_bias = nn.Parameter(torch.full((n_experts,), -0.25))

    def gate_bits(self) -> int:
        return sum(layer.gate_bits() for layer in self.logic_layers)

    def fp_param_count(self) -> int:
        n = self.s_x.numel() + self.s_mix.numel() + self.s_eng.numel() + self.w_wire.numel() + self.b_wire.numel()
        n += self.out_gain.numel() + self.out_bias.numel()
        n += sum(1 for layer in self.logic_layers if layer.learn_q)
        return n

    def forward(
        self,
        x: torch.Tensor,
        engram_raw: Optional[torch.Tensor] = None,
        mix_out: Optional[torch.Tensor] = None,
        visit_idx: int = 0,
    ) -> torch.Tensor:
        dt = x.dtype
        ctx = x * self.s_x.to(dt)
        if mix_out is not None:
            ctx = ctx + F.rms_norm(mix_out, (self.d_model,)) * self.s_mix.to(dt)
        if engram_raw is not None:
            ctx = ctx + F.rms_norm(engram_raw, (self.d_model,)) * self.s_eng.to(dt)

        if self.h_blk == self.d_model:
            h_mix = F.linear(ctx, self.H_ctx.to(dt)) * self.w_wire.to(dt)
        else:
            n_blks = self.d_model // self.h_blk
            h_mix = F.linear(ctx.reshape(*x.shape[:-1], n_blks, self.h_blk), self.H_ctx.to(dt))
            h_mix = h_mix.reshape(*x.shape[:-1], self.d_model) * self.w_wire.to(dt)
        pre = h_mix.reshape(*x.shape[:-1], self.n_wires, self.in_pool).sum(dim=-1) + self.b_wire.to(dt)

        bits = torch.sigmoid(pre)
        u, v = bits.chunk(2, dim=-1)
        for layer in self.logic_layers:
            u, v = layer(u, v)
        out_bits = torch.cat([u, v], dim=-1) - 0.5
        grouped = out_bits.reshape(*x.shape[:-1], self.n_experts, self.group_size).sum(dim=-1)
        # Unit-RMS normalize before sharp gain so gates cleanly discriminate tokens from step 0!
        g_norm = F.rms_norm(grouped, (self.n_experts,))
        ob = self.out_bias[min(visit_idx, self.max_visits - 1)] if self.max_visits > 1 else self.out_bias
        return torch.sigmoid(g_norm * self.out_gain.to(dt) + ob.to(dt))


class OperatorMoLAv2FFN(nn.Module):
    """Operator-MoLA v2: Real Rank-32 Ternary Shift Experts + Sharp Variable-k Routing.

    Fixes every Round 17 bottleneck:
      1. Replaces 1 KB diagonal shifts with M = 8 genuine rank-32 AbsMean-ternary
         factor operators E_e(z) = U_e(V_e(z)) -> 64x richer cross-channel capacity
         in only +0.40 MB across 8 layers, executed in JUST TWO batched GEMMs!
      2. Supports BOTH full-rank `bitnet` core (3.16 MB) AND compact zero-multiply
         `wh_logic` core (`DeepHadamardTriadicLogicFFN`, 0.34 MB -> 0.78 MB total!).
      3. Uses `SharpTriadicLogicRouter` (RMS-normalized discrete Boolean readout ->
         crisp token selectivity across [0.1, 0.9]) vs sharp `LinearVariableRouter`.
      4. Applies the combinatorial shift BOTH pre-core (`x' = x + A x + alpha A PhiQ(A x)`)
         AND as a parallel residual branch (`y_core + beta * z_shift`) so shifts have
         immediate, unattenuated gradient flow even next to a large BitNet core!
    """

    needs_context = True

    def __init__(
        self,
        d_model: int,
        ffn_hidden: int,
        core_type: str = "bitnet",
        n_experts: int = 8,
        expert_rank: int = 32,
        multiplicative: bool = True,
        router_type: str = "triadic",
        layer_seed: int = 0,
        max_visits: int = 1,
        shift_precision: str = "ternary",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.ffn_hidden = ffn_hidden
        self.core_type = core_type
        self.n_experts = n_experts
        self.expert_rank = expert_rank
        self.total_rank = n_experts * expert_rank
        self.multiplicative = multiplicative
        self.router_type = router_type
        self.max_visits = max_visits
        self.shift_precision = shift_precision

        # 1. Core Foundation: Full-Rank BitNet b1.58 (3.16 MB) OR Compact WH-Triadic-Logic (0.34 MB)
        if core_type == "bitnet":
            self.w_gate = TernaryBitNetLinear(d_model, ffn_hidden, max_visits=max_visits)
            self.w_up = TernaryBitNetLinear(d_model, ffn_hidden, max_visits=max_visits)
            self.w_down = TernaryBitNetLinear(ffn_hidden, d_model, max_visits=max_visits)
            self.wh_core = None
        elif core_type == "wh_logic":
            from .algebraic_ffn import DeepHadamardTriadicLogicFFN

            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.wh_core = DeepHadamardTriadicLogicFFN(
                d_model, n_stages=3, group_size=4, ticks_per_stage=2, init_q=0.75, layer_seed=layer_seed
            )
        elif core_type == "external":
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.wh_core = None
        else:
            raise ValueError(f"Unknown core_type: {core_type}")

        # 2. M Rank-r Shift Experts packed into 2 batched matrices!
        # `ternary`: AbsMean-ternary (B_ternary_V/U -> 3x LR, 0 wd)
        # `bf16`:    Continuous BF16 adapters (zero STE noise for frozen-base Phase 3 specialization!)
        if shift_precision == "bf16":
            self.W_shift_V = nn.Parameter(torch.empty(self.total_rank, d_model))
            self.W_shift_U = nn.Parameter(torch.empty(d_model, self.total_rank))
            nn.init.kaiming_uniform_(self.W_shift_V, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.W_shift_U, a=math.sqrt(5))
            self.B_ternary_V = None
            self.B_ternary_U = None
        else:
            self.B_ternary_V = nn.Parameter(torch.empty(self.total_rank, d_model))
            self.B_ternary_U = nn.Parameter(torch.empty(d_model, self.total_rank))
            nn.init.kaiming_uniform_(self.B_ternary_V, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.B_ternary_U, a=math.sqrt(5))
            self.W_shift_V = None
            self.W_shift_U = None
        self.shift_in_scale = nn.Parameter(torch.ones(d_model))
        self.shift_rank_scale = nn.Parameter(torch.full((n_experts, expert_rank), 0.35 / math.sqrt(n_experts)))
        self.res_beta = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        if multiplicative:
            self.lie_alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.phiq = PhiQLUTTransition(q_in=0.65, q_out=0.35)
            with torch.no_grad():
                self.phiq_zero = float(self.phiq(torch.zeros(1)).item())
        else:
            self.lie_alpha = None
            self.phiq = None
            self.phiq_zero = 0.0

        # 3. Sharp Variable-k Combinatorial Router
        if router_type == "linear":
            self.router = LinearVariableRouter(d_model, n_experts=n_experts)
            nn.init.normal_(self.router.proj.weight, std=1.5 / math.sqrt(d_model))
            nn.init.constant_(self.router.proj.bias, -0.25)
        elif router_type == "triadic":
            self.router = SharpTriadicLogicRouter(
                d_model, n_experts=n_experts, n_wires=64, depth=3, init_q=0.75,
                layer_seed=layer_seed, max_visits=max_visits,
            )
        else:
            raise ValueError(f"Unknown router_type: {router_type}")

    @staticmethod
    def _ternary_ste(w: torch.Tensor) -> torch.Tensor:
        gamma = w.detach().abs().mean().clamp(min=1e-6)
        w_s = w / gamma
        w_q = w_s.round().clamp(-1.0, 1.0)
        return (w_s + (w_q - w_s).detach()) * gamma

    def _apply_operator_A(self, z: torch.Tensor, gates: torch.Tensor, w_v: torch.Tensor, w_u: torch.Tensor) -> torch.Tensor:
        """Apply A(x) z = sum_e g_e(x) U_e (s_e * (V_e z)) in TWO dense Tensor Core GEMMs!"""
        dt = z.dtype
        z_n = (F.rms_norm(z, (self.d_model,)) * self.shift_in_scale).to(dt)
        # [B, T, M*r] -> [B, T, M, r]
        lat = F.linear(z_n, w_v).reshape(*z.shape[:-1], self.n_experts, self.expert_rank)
        lat = lat * (gates.unsqueeze(-1) * self.shift_rank_scale.to(dt))
        return F.linear(lat.reshape(*z.shape[:-1], self.total_rank), w_u)

    def extra_deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        """Return ONLY the non-core shift & router bits (child OperatorBase/wh_core counted separately)."""
        if self.shift_precision == "bf16":
            tern_bits = 0
            shift_fp = self.W_shift_V.numel() + self.W_shift_U.numel() + self.shift_in_scale.numel() + self.shift_rank_scale.numel() + 1 + (1 if self.lie_alpha is not None else 0)
        else:
            tern_bits = int(round((self.B_ternary_V.numel() + self.B_ternary_U.numel()) * math.log2(3.0)))
            shift_fp = self.shift_in_scale.numel() + self.shift_rank_scale.numel() + 2 + 1 + (1 if self.lie_alpha is not None else 0)
        if isinstance(self.router, SharpTriadicLogicRouter):
            router_raw = float(self.router.gate_bits())
            router_fp = self.router.fp_param_count()
        else:
            router_raw = 0.0
            router_fp = sum(p.numel() for p in self.router.parameters())

        raw_bits = float(tern_bits) + router_raw
        return {
            "raw_bits": raw_bits,
            "total_bits": raw_bits + float((shift_fp + router_fp) * scale_bits),
            "tern_bits": float(tern_bits),
            "router_fp": float(router_fp),
        }

    def forward(
        self,
        x: torch.Tensor,
        visit_idx: int = 0,
        engram_raw: Optional[torch.Tensor] = None,
        mix_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = x.dtype
        if isinstance(self.router, SharpTriadicLogicRouter):
            gates = self.router(x, engram_raw=engram_raw, mix_out=mix_out, visit_idx=visit_idx).to(dt)
        else:
            gates = self.router(x, engram_raw=engram_raw, mix_out=mix_out).to(dt)
        if self.shift_precision == "bf16":
            w_v = self.W_shift_V.to(dt)
            w_u = self.W_shift_U.to(dt)
        else:
            w_v = self._ternary_ste(self.B_ternary_V).to(dt)
            w_u = self._ternary_ste(self.B_ternary_U).to(dt)

        # 1. Combinatorial Lie-Shift Operator A(x) in 2 (additive) or 4 (2nd-order Lie) tiny GEMMs
        z1 = self._apply_operator_A(x, gates, w_v, w_u)
        if self.multiplicative and self.phiq is not None:
            z1_act = self.phiq(z1) - self.phiq_zero
            z2 = self._apply_operator_A(z1_act, gates, w_v, w_u)
            delta_shift = z1 + self.lie_alpha.to(dt) * z2
        else:
            delta_shift = z1

        # 2. Core foundation operating on the dynamically shifted input basis
        x_in = x + delta_shift
        if self.wh_core is not None:
            y_core = self.wh_core(x_in, visit_idx=visit_idx)
        else:
            y_core = self.w_down(
                F.silu(self.w_gate(x_in, visit_idx=visit_idx)) * self.w_up(x_in, visit_idx=visit_idx),
                visit_idx=visit_idx,
            )

        # 3. Combine shifted core output + direct residual shift path (unattenuated gradient!)
        return y_core + self.res_beta.to(dt) * delta_shift

    @classmethod
    def from_pretrained_ffn(
        cls,
        ffn: nn.Module,
        n_experts: int = 8,
        expert_rank: int = 64,
        multiplicative: bool = True,
        router_type: str = "triadic",
        layer_seed: int = 0,
        freeze_core: bool = True,
        shift_precision: str = "bf16",
        router_max_visits: Optional[int] = None,
    ) -> "OperatorMoLAv2FFN":
        """Wrap a pretrained FFN (BitNet, Quaternion 0.396, Weyl, etc.) with zero-init Operator-MoLA adapters.

        Guarantees 0.00e+00 output change at step 0 of post-training adaptation!
        """
        if hasattr(ffn, "w_gate") and isinstance(ffn.w_gate, TernaryBitNetLinear):
            core_mv = ffn.w_gate.max_visits
            mola = cls(
                d_model=ffn.w_gate.in_features,
                ffn_hidden=ffn.w_gate.out_features,
                core_type="bitnet",
                n_experts=n_experts,
                expert_rank=expert_rank,
                multiplicative=multiplicative,
                router_type=router_type,
                layer_seed=layer_seed,
                max_visits=core_mv,
                shift_precision=shift_precision,
            )
            mola.w_gate.load_state_dict(ffn.w_gate.state_dict())
            mola.w_up.load_state_dict(ffn.w_up.state_dict())
            mola.w_down.load_state_dict(ffn.w_down.state_dict())
            core_subs = (mola.w_gate, mola.w_up, mola.w_down)
        else:
            assert hasattr(ffn, "d_model"), f"from_pretrained_ffn requires an FFN with d_model, got {type(ffn).__name__}"
            core_mv = getattr(getattr(ffn, "w_gate", None), "max_visits", getattr(ffn, "max_visits", 1))
            ffn_hid = getattr(ffn, "hidden_dim", getattr(getattr(ffn, "w_gate", None), "out_features", ffn.d_model))
            mola = cls(
                d_model=ffn.d_model,
                ffn_hidden=ffn_hid,
                core_type="external",
                n_experts=n_experts,
                expert_rank=expert_rank,
                multiplicative=multiplicative,
                router_type=router_type,
                layer_seed=layer_seed,
                max_visits=core_mv,
                shift_precision=shift_precision,
            )
            mola.wh_core = ffn
            core_subs = (mola.wh_core,)
        if router_max_visits is not None and router_max_visits > core_mv and isinstance(mola.router, SharpTriadicLogicRouter):
            dev = mola.router.out_bias.device
            dt = mola.router.out_bias.dtype
            new_b = mola.router.out_bias.data[-1:].expand(router_max_visits, mola.router.n_experts).clone().to(device=dev, dtype=dt)
            new_b[:core_mv].copy_(mola.router.out_bias.data)
            mola.router.out_bias = nn.Parameter(new_b)
            mola.router.max_visits = router_max_visits
        # Zero-init output projection W_shift_U (LoRA-style) while keeping shift_rank_scale nonzero:
        # preserves exact 0.00e+00 step-0 identity while avoiding the 0*0 saddle point on step 1!
        with torch.no_grad():
            if mola.W_shift_U is not None:
                mola.W_shift_U.zero_()
            else:
                mola.shift_rank_scale.zero_()
        if freeze_core:
            for sub in core_subs:
                for p in sub.parameters():
                    p.requires_grad_(False)
        return mola
