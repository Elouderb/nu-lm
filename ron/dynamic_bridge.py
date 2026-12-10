"""Dynamic Canonical Bridge Operators & Learned Composition Algebra FFNs (Round 41)!

Implements exact 8x8 orthogonal canonical intertwiner bridges connecting our algebraic families:
  - B_0 = I_8      : Identity (stay in current algebraic frame)
  - B_1 = J_8      : Cartan Complex Structure (J^2 = -I, bridges Quat <-> Hermitian Pauli!)
  - B_2 = F_dft    : Metaplectic Block-DFT (N=4 realified, bridges Spatial <-> Spectral/Weyl!)
  - B_3 = F_inv    : Inverse Metaplectic Block-DFT (bridges Spectral <-> Spatial!)
  - B_4 = W_wick   : Wick Metric Involution diag(+1,+1,-1,-1,+1,+1,-1,-1) (Elliptic <-> Hyperbolic!)

Three Dynamic Composition Architectures (all exact iso-MB, 100% differentiable, CUDA-Graphable):
  1. `BridgedPhiQMoOFFN`         : Parallel 4-algebra bank + per-head dynamic 8x8 bridge -> Phi_q composition
  2. `SequentialBridgePipelineFFN`: Cascade Weyl+DFT -> B_1 -> Herm+PhiQ -> B_2 -> SplitQuat -> B_3 -> Quat
  3. `DynamicAlgebraicProgramFFN`: Full Dynamic Composition Algebra — 2 sequential stages reusing ONE
                                   0.645 MB 4-algebra bank where every token dynamically chooses
                                   (Stage-1 Algebra -> Dynamic 8x8 Bridge -> Stage-2 Algebra -> Phi_q)!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heisenberg import complex_to_real_matrix, dft_complex_matrix
from .hetero_moe import AlgebraicExpertHead
from .logic_gates import ReversiblePhiQLogicLayer
from .operator_mola import _sylvester_hadamard
from .residual_gates import PhiQHyperopResidual

BRIDGE_NAMES = ("I", "J_cartan", "F_dft", "F_inv", "W_wick")


def build_canonical_bridges_8x8(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return [5, 8, 8] exact orthogonal canonical bridge matrices."""
    I8 = torch.eye(8, dtype=torch.float64)

    # B_1: Cartan complex structure J ([Re, Im] -> [-Im, Re], J^2 = -I_8)
    I4 = torch.eye(4, dtype=torch.float64)
    Z4 = torch.zeros(4, 4, dtype=torch.float64)
    J8 = torch.cat((torch.cat((Z4, -I4), dim=-1), torch.cat((I4, Z4), dim=-1)), dim=-2)

    # B_2, B_3: Metaplectic Block-DFT (N=4 complex DFT realified to 8x8) & its exact inverse F^T
    F8 = complex_to_real_matrix(dft_complex_matrix(4, dtype=torch.complex128))
    Finv8 = F8.T.contiguous()

    # B_4: Wick Elliptic <-> Hyperbolic metric signature flip diag(+1,+1,-1,-1, +1,+1,-1,-1)
    W8 = torch.diag(torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=torch.float64))

    return torch.stack((I8, J8, F8, Finv8, W8), dim=0).to(dtype)


class DynamicCanonicalBridge(nn.Module):
    """Per-token, per-visit dynamic 8x8 block bridge over {I, J_cartan, F_dft, F_inv, W_wick}."""

    def __init__(self, d_model: int, max_visits: int = 1) -> None:
        super().__init__()
        assert d_model % 8 == 0, f"DynamicCanonicalBridge requires d_model % 8 == 0, got {d_model}"
        self.d_model = d_model
        self.max_visits = max_visits
        self.n_bridges = 5
        self.register_buffer("bridges", build_canonical_bridges_8x8(torch.float32))  # [5, 8, 8]
        self.router = nn.Linear(d_model, self.n_bridges, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, self.n_bridges))
        with torch.no_grad():
            # Gentle init preference for Identity (start smoothly near unbridged, free to specialize!)
            self.visit_bias[:, 0].fill_(0.25)
        self.last_probs: Optional[List[float]] = None

    def forward(self, z: torch.Tensor, cond: torch.Tensor, visit_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform `z` [B, T, D] by per-token dynamic 8x8 bridge conditioned on `cond` [B, T, D]."""
        B, T, D = z.shape
        v = min(visit_idx, self.max_visits - 1)
        logits = self.router(cond) + self.visit_bias[v].to(cond.dtype)
        probs = F.softmax(logits.float(), dim=-1).to(z.dtype)  # [B, T, 5]
        if not self.training:
            with torch.no_grad():
                self.last_probs = [round(float(x), 4) for x in probs.float().mean(dim=(0, 1)).tolist()]
        # Dynamic 8x8 matrix per token: [B, T, 8, 8]
        B_dyn = torch.einsum("btk,krc->btrc", probs, self.bridges.to(z.dtype))
        zr = z.reshape(B, T, D // 8, 8)
        out = torch.matmul(zr, B_dyn.transpose(-1, -2)).reshape(B, T, D)
        return out, probs


class BridgedPhiQMoOFFN(nn.Module):
    """Arm 1: Parallel 4-algebra bank + per-head DynamicCanonicalBridge -> Construction A Phi_q fold."""

    def __init__(
        self,
        d_model: int,
        head_specs: Sequence[Tuple[str, int]],
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_specs = list(head_specs)
        self.n_heads = len(self.head_specs)
        self.max_visits = max_visits

        self.heads = nn.ModuleList(
            [
                AlgebraicExpertHead(d_model, hid, spec=spec, seed=seed + idx * 313, max_visits=max_visits)
                for idx, (spec, hid) in enumerate(self.head_specs)
            ]
        )
        self.bridges = nn.ModuleList([DynamicCanonicalBridge(d_model, max_visits=max_visits) for _ in range(self.n_heads)])
        self.router = nn.Linear(d_model, self.n_heads, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, self.n_heads))
        self.comp_gates = nn.ModuleList(
            [
                PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
                for _ in range(self.n_heads - 1)
            ]
        )
        self.last_diag: Dict[str, object] = {}

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        probs = F.softmax((self.router(x) + self.visit_bias[v].to(x.dtype)).float(), dim=-1).to(x.dtype)
        weights = probs * math.sqrt(float(self.n_heads))

        outs = []
        for m in range(self.n_heads):
            ym = self.heads[m](x, visit_idx=visit_idx)
            ym_b, _ = self.bridges[m](ym, x, visit_idx=visit_idx)
            outs.append(weights[..., m : m + 1] * ym_b)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(self.n_heads)
                self.last_diag = {
                    "head_p": {sp: round(float(z), 4) for (sp, _), z in zip(self.head_specs, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "bridges": {sp: self.bridges[i].last_probs for i, (sp, _) in enumerate(self.head_specs)},
                }

        y = outs[0]
        for m in range(1, self.n_heads):
            y = self.comp_gates[m - 1](y, outs[m], visit_idx=visit_idx)
        return y


class SequentialBridgePipelineFFN(nn.Module):
    """Arm 2: Sequential Bridged Algebraic Cascade (Weyl+DFT -> B_1 -> Herm+PhiQ -> B_2 -> SplitQuat -> B_3 -> Quat).

    Each algebraic stage receives the dynamically bridged output of the previous stage AND folds its
    output into the running representation via Construction A Phi_q!
    """

    def __init__(
        self,
        d_model: int,
        stage_specs: Sequence[Tuple[str, int]],
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.stage_specs = list(stage_specs)
        self.n_stages = len(self.stage_specs)
        self.max_visits = max_visits

        self.stages = nn.ModuleList(
            [
                AlgebraicExpertHead(d_model, hid, spec=spec, seed=seed + idx * 313, max_visits=max_visits)
                for idx, (spec, hid) in enumerate(self.stage_specs)
            ]
        )
        # Dynamic bridges between consecutive stages (stage m-1 -> stage m)
        self.bridges = nn.ModuleList([DynamicCanonicalBridge(d_model, max_visits=max_visits) for _ in range(self.n_stages - 1)])
        # Per-stage learned coupling strength (starts moderate so gradient flows cleanly through cascade!)
        self.bridge_alpha = nn.Parameter(torch.full((max_visits, self.n_stages - 1), 0.35))
        self.stage_router = nn.Linear(d_model, self.n_stages, bias=False)
        nn.init.normal_(self.stage_router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, self.n_stages))
        self.comp_gates = nn.ModuleList(
            [
                PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
                for _ in range(self.n_stages - 1)
            ]
        )
        self.last_diag: Dict[str, object] = {}

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        probs = F.softmax((self.stage_router(x) + self.visit_bias[v].to(x.dtype)).float(), dim=-1).to(x.dtype)
        weights = probs * math.sqrt(float(self.n_stages))

        z = self.stages[0](x, visit_idx=visit_idx)
        y = weights[..., 0:1] * z
        for m in range(1, self.n_stages):
            z_bridged, _ = self.bridges[m - 1](z, x, visit_idx=visit_idx)
            x_in = F.rms_norm(x + self.bridge_alpha[v, m - 1].to(x.dtype) * z_bridged, (self.d_model,))
            z = self.stages[m](x_in, visit_idx=visit_idx)
            y = self.comp_gates[m - 1](y, weights[..., m : m + 1] * z, visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(self.n_stages)
                self.last_diag = {
                    "stage_p": {sp: round(float(val), 4) for (sp, _), val in zip(self.stage_specs, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "alpha": [round(float(a), 3) for a in self.bridge_alpha[v].tolist()],
                    "bridges": [b.last_probs for b in self.bridges],
                }
        return y


class DynamicAlgebraicProgramFFN(nn.Module):
    """Arm 3: Full Dynamic Learned Composition Algebra!

    Reuses ONE iso-MB 4-algebra operator bank across 2 dynamically-routed sequential stages:
        Stage 1: z1 = sum_m w1_m(x, v) * E_m(x)
        Bridge : z1_b = DynamicBridge(x, v)(z1)
        Stage 2: x2 = RMSNorm(x + alpha * z1_b),  z2 = sum_m w2_m(x2, v) * E_m(x2)
        Compose: y = PhiQHyperopResidual(z1, z2)

    Every token dynamically picks BOTH its Stage-1 algebra, its canonical 8x8 coordinate bridge,
    AND its Stage-2 algebra (conditioned on the bridged Stage-1 result!) — zero extra weight bytes!
    """

    def __init__(
        self,
        d_model: int,
        head_specs: Sequence[Tuple[str, int]],
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_specs = list(head_specs)
        self.n_heads = len(self.head_specs)
        self.max_visits = max_visits

        self.heads = nn.ModuleList(
            [
                AlgebraicExpertHead(d_model, hid, spec=spec, seed=seed + idx * 313, max_visits=max_visits)
                for idx, (spec, hid) in enumerate(self.head_specs)
            ]
        )
        self.router1 = nn.Linear(d_model, self.n_heads, bias=False)
        self.router2 = nn.Linear(d_model, self.n_heads, bias=False)
        nn.init.normal_(self.router1.weight, std=0.02)
        nn.init.normal_(self.router2.weight, std=0.02)
        self.visit_bias1 = nn.Parameter(torch.zeros(max_visits, self.n_heads))
        self.visit_bias2 = nn.Parameter(torch.zeros(max_visits, self.n_heads))

        self.bridge = DynamicCanonicalBridge(d_model, max_visits=max_visits)
        self.seq_alpha = nn.Parameter(torch.full((max_visits,), 0.4))
        self.comp_gate = PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=0.7, init_q=0.35, dynamic_q=True, gate_rank=16)
        self.last_diag: Dict[str, object] = {}

    def _run_bank(self, inp: torch.Tensor, probs: torch.Tensor, visit_idx: int) -> torch.Tensor:
        w = probs * math.sqrt(float(self.n_heads))
        y = w[..., 0:1] * self.heads[0](inp, visit_idx=visit_idx)
        for m in range(1, self.n_heads):
            y = y + w[..., m : m + 1] * self.heads[m](inp, visit_idx=visit_idx)
        return y

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        p1 = F.softmax((self.router1(x) + self.visit_bias1[v].to(x.dtype)).float(), dim=-1).to(x.dtype)
        z1 = self._run_bank(x, p1, visit_idx)

        z1_b, pb = self.bridge(z1, x, visit_idx=visit_idx)
        x2 = F.rms_norm(x + self.seq_alpha[v].to(x.dtype) * z1_b, (self.d_model,))

        p2 = F.softmax((self.router2(x2) + self.visit_bias2[v].to(x.dtype)).float(), dim=-1).to(x.dtype)
        z2 = self._run_bank(x2, p2, visit_idx)

        if not self.training:
            with torch.no_grad():
                p1f, p2f, pbf = p1.float(), p2.float(), pb.float()
                ent1 = -(p1f * p1f.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(self.n_heads)
                ent2 = -(p2f * p2f.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(self.n_heads)
                # Track top argmax (Op1 -> Bridge -> Op2) learned programs!
                o1 = p1f.argmax(dim=-1).reshape(-1)
                ob = pbf.argmax(dim=-1).reshape(-1)
                o2 = p2f.argmax(dim=-1).reshape(-1)
                counts: Dict[str, int] = {}
                total = max(int(o1.numel()), 1)
                for a, b, c in zip(o1.tolist(), ob.tolist(), o2.tolist()):
                    k = f"{self.head_specs[a][0]}->{BRIDGE_NAMES[b]}->{self.head_specs[c][0]}"
                    counts[k] = counts.get(k, 0) + 1
                top3 = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
                self.last_diag = {
                    "s1_p": {sp: round(float(val), 4) for (sp, _), val in zip(self.head_specs, p1f.mean(dim=(0, 1)).tolist())},
                    "s2_p": {sp: round(float(val), 4) for (sp, _), val in zip(self.head_specs, p2f.mean(dim=(0, 1)).tolist())},
                    "bridge_p": {bn: round(float(val), 4) for bn, val in zip(BRIDGE_NAMES, pbf.mean(dim=(0, 1)).tolist())},
                    "ent1_ent2": [round(ent1, 4), round(ent2, 4)],
                    "seq_alpha": round(float(self.seq_alpha[v].item()), 4),
                    "top_programs": [(k, round(cnt / total, 3)) for k, cnt in top3],
                }

        return self.comp_gate(z1, z2, visit_idx=visit_idx)


# ==============================================================================
# 4. Unified Fredkin Triadic Logic Composition Controller (Round 43!)
# ==============================================================================


class TriadicCompositionController(nn.Module):
    """Fredkin-reversible 3-input Boolean logic controller over (h, mix_out, engram_raw, visit_idx).

    Replaces 4 blind 1-input linear routers with ONE unified 64-wire triadic logic circuit
    (block-Hadamard context mixing + 3 reversible Phi_q logic layers) that jointly emits:
      - `n_stages` operator stage weights, AND
      - `(n_stages - 1) x 5` canonical 8x8 dynamic bridge logits!
    """

    def __init__(
        self,
        d_model: int,
        n_stages: int = 4,
        n_bridges: int = 5,
        n_wires: int = 64,
        depth: int = 3,
        init_q: float = 0.75,
        layer_seed: int = 0,
        max_visits: int = 2,
    ) -> None:
        super().__init__()
        assert d_model % n_wires == 0 and n_wires % 2 == 0, f"d_model={d_model} must be divisible by even n_wires={n_wires}"
        self.d_model = d_model
        self.n_stages = n_stages
        self.n_transitions = n_stages - 1
        self.n_bridges = n_bridges
        self.n_wires = n_wires
        self.in_pool = d_model // n_wires
        self.max_visits = max_visits
        self.n_outputs = n_stages + self.n_transitions * n_bridges

        # Three-stream context fusion scales: (h, mix_out, engram_raw)
        self.s_x = nn.Parameter(torch.ones(d_model))
        self.s_mix = nn.Parameter(torch.full((d_model,), 0.5))
        self.s_eng = nn.Parameter(torch.full((d_model,), 0.5))
        self.w_wire = nn.Parameter(torch.full((d_model,), 1.5 / math.sqrt(self.in_pool)))
        self.b_wire = nn.Parameter(torch.zeros(n_wires))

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
                    seed=8700 + layer_seed * 43 + k,
                )
                for k in range(depth)
            ]
        )

        # Compact readout from 64 reversible logic wires -> (4 stage + 3x5 bridge = 19) logits
        self.out_proj = nn.Linear(n_wires, self.n_outputs, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.15)
        self.out_gain = nn.Parameter(torch.full((self.n_outputs,), 1.5))
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, self.n_outputs))
        with torch.no_grad():
            # Gentle initial Identity preference on each bridge transition (exact match to linear control!)
            for t in range(self.n_transitions):
                self.visit_bias[:, n_stages + t * n_bridges].fill_(0.25)

    def forward(
        self,
        x: torch.Tensor,
        engram_raw: Optional[torch.Tensor] = None,
        mix_out: Optional[torch.Tensor] = None,
        visit_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (stage_logits [B, T, n_stages], bridge_logits [B, T, n_stages-1, n_bridges])."""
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
        out_bits = torch.cat((u, v), dim=-1) - 0.5  # [B, T, 64]

        raw = self.out_proj(out_bits.to(dt))
        raw = F.rms_norm(raw, (self.n_outputs,))
        vi = min(visit_idx, self.max_visits - 1)
        logits = raw * self.out_gain.to(dt) + self.visit_bias[vi].to(dt)

        stage_logits = logits[..., : self.n_stages]
        bridge_logits = logits[..., self.n_stages :].reshape(*x.shape[:-1], self.n_transitions, self.n_bridges)
        return stage_logits, bridge_logits


class TriadicSequentialBridgePipelineFFN(nn.Module):
    """Round 43: Sequential Bridged 4-Algebra Cascade driven by ONE unified Fredkin Triadic Logic Controller!

    Sets `needs_context = True` so `RONBlock` and `RONInferenceCache` automatically pass
    `(norm2, visit_idx=visit_idx, engram_raw=engram_raw, mix_out=mix_out)` on every pass!
    """

    needs_context = True

    def __init__(
        self,
        d_model: int,
        stage_specs: Sequence[Tuple[str, int]],
        seed: int = 42,
        layer_idx: int = 0,
        max_visits: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.stage_specs = list(stage_specs)
        self.n_stages = len(self.stage_specs)
        self.max_visits = max_visits

        self.stages = nn.ModuleList(
            [
                AlgebraicExpertHead(d_model, hid, spec=spec, seed=seed + idx * 313, max_visits=max_visits)
                for idx, (spec, hid) in enumerate(self.stage_specs)
            ]
        )
        self.register_buffer("bridge_mats", build_canonical_bridges_8x8(torch.float32))  # [5, 8, 8]
        self.controller = TriadicCompositionController(
            d_model=d_model,
            n_stages=self.n_stages,
            n_bridges=5,
            n_wires=64,
            depth=3,
            init_q=0.75,
            layer_seed=layer_idx,
            max_visits=max_visits,
        )
        self.bridge_alpha = nn.Parameter(torch.full((max_visits, self.n_stages - 1), 0.35))
        self.comp_gates = nn.ModuleList(
            [
                PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
                for _ in range(self.n_stages - 1)
            ]
        )
        self.last_diag: Dict[str, object] = {}

    def forward(
        self,
        x: torch.Tensor,
        visit_idx: int = 0,
        engram_raw: Optional[torch.Tensor] = None,
        mix_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        v = min(visit_idx, self.max_visits - 1)
        stage_logits, bridge_logits = self.controller(x, engram_raw=engram_raw, mix_out=mix_out, visit_idx=visit_idx)

        probs = F.softmax(stage_logits.float(), dim=-1).to(x.dtype)          # [B, T, S]
        b_probs = F.softmax(bridge_logits.float(), dim=-1).to(x.dtype)       # [B, T, S-1, 5]
        weights = probs * math.sqrt(float(self.n_stages))

        # Precompute all (S-1) per-token dynamic 8x8 bridge matrices in ONE batched einsum!
        B_all = torch.einsum("btsk,krc->btsrc", b_probs, self.bridge_mats.to(x.dtype))

        z = self.stages[0](x, visit_idx=visit_idx)
        y = weights[..., 0:1] * z
        for m in range(1, self.n_stages):
            B_m = B_all[:, :, m - 1]  # [B, T, 8, 8]
            z_bridged = torch.matmul(z.reshape(B, T, D // 8, 8), B_m.transpose(-1, -2)).reshape(B, T, D)
            x_in = F.rms_norm(x + self.bridge_alpha[v, m - 1].to(x.dtype) * z_bridged, (D,))
            z = self.stages[m](x_in, visit_idx=visit_idx)
            y = self.comp_gates[m - 1](y, weights[..., m : m + 1] * z, visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(self.n_stages)
                bp32 = b_probs.float().mean(dim=(0, 1))  # [S-1, 5]
                self.last_diag = {
                    "stage_p": {sp: round(float(val), 4) for (sp, _), val in zip(self.stage_specs, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "alpha": [round(float(a), 3) for a in self.bridge_alpha[v].tolist()],
                    "bridges": [[round(float(z), 4) for z in row] for row in bp32.tolist()],
                }
        return y
