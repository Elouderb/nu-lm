"""Round 44 — Algebraic Biological Motifs (Temporal Bridges + 120U Reciprocal Pair) & Continuous Triadic Logic Stage!

Translates C. elegans connectome motifs & Boolean/continuous logic cleanly into our Sequential Bridged Cascade:
  1. `TemporalMotifBridge`       : Extends the 5 canonical 8x8 spatial bridges {I, J_cartan, F_dft, F_inv, W_wick}
                                   with 2 strictly causal O(d) biological temporal motif bridges:
                                     - D_tau (Incoherent Feedforward Temporal Differentiator, exact 0 DC gain!)
                                     - I_lam (Leaky Integrator / Persistence EMA, exact unit DC gain!)
                                   plus optional B_wht = H_8/sqrt(8) (exact Boolean Walsh-Hadamard intertwiner!).
  2. `PlainConvControlBridge`    : Exact Section 7 Run B control replacing {D_tau, I_lam} with unconstrained
                                   learned causal k=8 depthwise convs!
  3. `ContinuousTriadicLogicHead`: Smooth continuous (`discrete_ste=False`) Fredkin-reversible 3-input
                                   Boolean/Phi_q logic operator stage with Walsh-Hadamard input/output mixing!
  4. `MotifCascadeFFN`           : Sequential Bridged Cascade supporting temporal bridges, plain conv control,
                                   and the Continuous Triadic Logic stage!
  5. `Reciprocal120UCascadeFFN`  : Algebraic translation of C. elegans' #1 motif `120U` (A <-> B -> C, z=+35.12):
                                   1-step Cartan/Wick-bridged reciprocal exchange between Hermitian+PhiQ & Quat!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamic_bridge import build_canonical_bridges_8x8
from .hetero_moe import AlgebraicExpertHead
from .logic_gates import ReversiblePhiQLogicLayer
from .operator_mola import _sylvester_hadamard
from .residual_gates import PhiQHyperopResidual


def build_wht_8x8(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact orthogonal 8x8 Sylvester Walsh-Hadamard matrix H_8 / sqrt(8) (H_8^2 = I_8, Boolean Fourier bridge!)."""
    H = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(3):
        H = torch.cat((torch.cat((H, H), dim=-1), torch.cat((H, -H), dim=-1)), dim=-2)
    return (H / math.sqrt(8.0)).to(dtype)


class ExtendedCanonicalBridge(nn.Module):
    """Per-token, per-visit dynamic bridge combining:
      - 5 spatial 8x8 orthogonal bridges: {I, J_cartan, F_dft, F_inv, W_wick}
      - optional H_8 Boolean Walsh-Hadamard bridge (`include_wht=True`)
      - optional 2 causal temporal bridges:
          * `temporal_mode="motif"` : Fixed structured I1-FFL Differentiator (D_tau) + Leaky Integrator (I_lam)
          * `temporal_mode="conv"`  : Exact Section 7 Run B control — 2 unconstrained learned causal k=8 depthwise convs!
          * `temporal_mode="none"`  : Pure spatial bridges only
    """

    def __init__(
        self,
        d_model: int,
        temporal_mode: str = "motif",
        include_wht: bool = False,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        assert d_model % 8 == 0
        self.d_model = d_model
        self.temporal_mode = temporal_mode
        self.include_wht = include_wht
        self.max_visits = max_visits

        sp = build_canonical_bridges_8x8(torch.float32)  # [5, 8, 8]
        names = ["I", "J_cartan", "F_dft", "F_inv", "W_wick"]
        if include_wht:
            sp = torch.cat((sp, build_wht_8x8(torch.float32).unsqueeze(0)), dim=0)  # [6, 8, 8]
            names.append("H_wht")
        self.register_buffer("spatial_bridges", sp)
        self.n_spatial = sp.shape[0]

        if temporal_mode == "motif":
            names.extend(["D_tau", "I_lam"])
            self.n_temporal = 2
            # Fixed strictly causal I1-FFL fast past average kernel (shifts past t-4..t-1)
            # D_tau(z)_t = z_t - sum_{j=1}^4 w_fast[j] z_{t-j}  -> exact 0 DC gain!
            wf = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)  # oldest -> t-1
            # Full k=5 causal kernel: [-0.1, -0.2, -0.3, -0.4, +1.0] -> sum = 0.0 exact!
            k_diff = torch.cat((-wf, torch.tensor([1.0], dtype=torch.float32)), dim=0)  # [5]
            # Fixed strictly causal leaky integrator kernel over t-7..t (exact sum = 1.0!)
            lags = torch.arange(7, -1, -1, dtype=torch.float32)
            k_int = torch.exp(-0.35 * lags)
            k_int = k_int / k_int.sum()
            self.register_buffer("k_diff", k_diff.view(1, 1, 5))
            self.register_buffer("k_int", k_int.view(1, 1, 8))
            # Per-channel learned output gains (tiny 2*D params, init 1.0)
            self.t_scale_diff = nn.Parameter(torch.ones(d_model))
            self.t_scale_int = nn.Parameter(torch.ones(d_model))
            self.conv_a = self.conv_b = None
        elif temporal_mode == "conv":
            names.extend(["Conv_A", "Conv_B"])
            self.n_temporal = 2
            self.conv_a = nn.Conv1d(d_model, d_model, kernel_size=8, groups=d_model, bias=False)
            self.conv_b = nn.Conv1d(d_model, d_model, kernel_size=8, groups=d_model, bias=False)
            self.k_diff = self.k_int = None
            self.t_scale_diff = self.t_scale_int = None
        else:
            self.n_temporal = 0
            self.k_diff = self.k_int = None
            self.t_scale_diff = self.t_scale_int = None
            self.conv_a = self.conv_b = None

        self.bridge_names = names
        self.n_total = self.n_spatial + self.n_temporal
        self.router = nn.Linear(d_model, self.n_total, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, self.n_total))
        with torch.no_grad():
            self.visit_bias[:, 0].fill_(0.25)
        self.last_probs: Optional[Dict[str, float]] = None

    def get_B_dyn(self, cond: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        """Return spatial dynamic 8x8 bridge [B, T, 8, 8] for fused Triton bridge+add+RMSNorm."""
        v = min(visit_idx, self.max_visits - 1)
        probs = F.softmax((self.router(cond) + self.visit_bias[v].to(cond.dtype)).float(), dim=-1).to(cond.dtype)
        if not self.training:
            with torch.no_grad():
                mp = probs.float().mean(dim=(0, 1)).tolist()
                self.last_probs = {n: round(float(val), 4) for n, val in zip(self.bridge_names, mp)}
        p_sp = probs[..., : self.n_spatial]
        return torch.einsum("btk,krc->btrc", p_sp, self.spatial_bridges.to(cond.dtype))

    def forward(self, z: torch.Tensor, cond: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        B, T, D = z.shape
        v = min(visit_idx, self.max_visits - 1)
        probs = F.softmax((self.router(cond) + self.visit_bias[v].to(cond.dtype)).float(), dim=-1).to(z.dtype)

        if not self.training:
            with torch.no_grad():
                mp = probs.float().mean(dim=(0, 1)).tolist()
                self.last_probs = {n: round(float(val), 4) for n, val in zip(self.bridge_names, mp)}

        # Spatial 8x8 block combination weighted directly by spatial probabilities
        p_sp = probs[..., : self.n_spatial]  # [B, T, n_sp]
        B_dyn = torch.einsum("btk,krc->btrc", p_sp, self.spatial_bridges.to(z.dtype))
        out = torch.matmul(z.reshape(B, T, D // 8, 8), B_dyn.transpose(-1, -2)).reshape(B, T, D)

        if self.n_temporal > 0:
            zt = z.transpose(1, 2)  # [B, D, T]
            if self.temporal_mode == "motif" and self.k_diff is not None and self.k_int is not None:
                # Strictly causal left-pad depthwise conv using shared biological impulse kernels
                kd = self.k_diff.to(z.dtype).expand(D, 1, 5)
                ki = self.k_int.to(z.dtype).expand(D, 1, 8)
                t1 = F.conv1d(F.pad(zt, (4, 0)), kd, groups=D).transpose(1, 2) * self.t_scale_diff.to(z.dtype)
                t2 = F.conv1d(F.pad(zt, (7, 0)), ki, groups=D).transpose(1, 2) * self.t_scale_int.to(z.dtype)
            else:
                assert self.conv_a is not None and self.conv_b is not None
                t1 = self.conv_a(F.pad(zt, (7, 0))).transpose(1, 2)
                t2 = self.conv_b(F.pad(zt, (7, 0))).transpose(1, 2)
            out = out + probs[..., self.n_spatial : self.n_spatial + 1] * t1
            out = out + probs[..., self.n_spatial + 1 : self.n_spatial + 2] * t2

        return out


class ContinuousTriadicLogicHead(nn.Module):
    """Smooth continuous (`discrete_ste=False`) Fredkin-reversible 3-input Boolean/Phi_q logic operator stage!

    Maps x -> Walsh-Hadamard mix -> sigmoid -> 3 reversible triadic Phi_q logic layers -> Walsh-Hadamard readout!
    Provides combinatorial IF-THEN-ELSE / XOR / MAJ Boolean algebra with zero discrete STE flip noise
    and tiny storage (~0.03 MB across 6 layers!).
    """

    def __init__(
        self,
        d_model: int,
        width: int = 512,
        depth: int = 3,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.width = width
        self.max_visits = max_visits

        # Block-Hadamard mixing (zero params!) + tiny diagonal/linear lift to logic wires
        h_blk = 1
        while (h_blk * 2) <= min(d_model, 256) and (d_model % (h_blk * 2) == 0):
            h_blk *= 2
        self.h_blk = h_blk
        self.register_buffer("H_in", _sylvester_hadamard(h_blk))

        # Lift d_model -> width via compact per-block expansion + learnable scales
        assert width % d_model == 0
        self.mult = width // d_model
        self.in_scale = nn.Parameter(torch.ones(max_visits, self.mult, d_model))
        self.in_bias = nn.Parameter(torch.zeros(max_visits, width))
        with torch.no_grad():
            if self.mult > 1:
                # Distinct initial scales per wire bank for rich Boolean diversity
                for m in range(self.mult):
                    self.in_scale[:, m, :].fill_(1.0 + 0.35 * (m - 0.5 * (self.mult - 1)))

        self.logic_layers = nn.ModuleList(
            [
                ReversiblePhiQLogicLayer(
                    width=width,
                    triadic=True,
                    reversible=True,
                    discrete_ste=False,  # Smooth continuous Boolean/Phi_q logic!
                    init_q=0.75,
                    learn_q=True,
                    init_mean=-0.05,
                    init_std=0.25,
                    seed=seed + k * 53,
                )
                for k in range(depth)
            ]
        )
        self.out_proj = nn.Linear(width, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(width))
        self.out_scale = nn.Parameter(torch.ones(max_visits, d_model))

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        B, T, D = x.shape
        v = min(visit_idx, self.max_visits - 1)
        dt = x.dtype
        # Walsh-Hadamard transform into Boolean Fourier domain
        n_blks = D // self.h_blk
        xh = F.linear(x.reshape(B, T, n_blks, self.h_blk), self.H_in.to(dt)).reshape(B, T, D)
        # Expand to logic wires [B, T, mult, D] -> [B, T, width]
        pre = (xh.unsqueeze(2) * self.in_scale[v].to(dt)).reshape(B, T, self.width) + self.in_bias[v].to(dt)
        bits = torch.sigmoid(pre.float())
        u, w = bits.chunk(2, dim=-1)
        for layer in self.logic_layers:
            u, w = layer(u, w)
        # Centered continuous Boolean output in [-0.5, +0.5] -> project & WHT back!
        out_bits = (torch.cat((u, w), dim=-1) - 0.5).to(dt)
        y = self.out_proj(out_bits) * self.out_scale[v].to(dt)
        return y


class MotifCascadeFFN(nn.Module):
    """Sequential Bridged Cascade with Temporal Motif Bridges, Plain Conv Control, or Continuous Triadic Logic Stage."""

    def __init__(
        self,
        d_model: int,
        stage_specs: Sequence[Tuple[str, int]],
        temporal_mode: str = "motif",
        include_wht: bool = False,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.stage_specs = list(stage_specs)
        self.n_stages = len(self.stage_specs)
        self.max_visits = max_visits

        stages: List[nn.Module] = []
        for idx, (spec, hid) in enumerate(self.stage_specs):
            if spec == "triadic_logic":
                stages.append(ContinuousTriadicLogicHead(d_model, width=hid, depth=3, seed=seed + idx * 313, max_visits=max_visits))
            else:
                stages.append(AlgebraicExpertHead(d_model, hid, spec=spec, seed=seed + idx * 313, max_visits=max_visits))
        self.stages = nn.ModuleList(stages)

        self.bridges = nn.ModuleList(
            [
                ExtendedCanonicalBridge(d_model, temporal_mode=temporal_mode, include_wht=include_wht, max_visits=max_visits)
                for _ in range(self.n_stages - 1)
            ]
        )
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
            z_b = self.bridges[m - 1](z, x, visit_idx=visit_idx)
            x_in = F.rms_norm(x + self.bridge_alpha[v, m - 1].to(x.dtype) * z_b, (self.d_model,))
            z = self.stages[m](x_in, visit_idx=visit_idx)
            y = self.comp_gates[m - 1](y, weights[..., m : m + 1] * z, visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(self.n_stages)
                self.last_diag = {
                    "stage_p": {sp: round(float(val), 4) for (sp, _), val in zip(self.stage_specs, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "bridges": [b.last_probs for b in self.bridges],
                }
        return y


class Reciprocal120UCascadeFFN(nn.Module):
    """Algebraic translation of C. elegans' #1 enriched motif `120U` (A <-> B -> C, z=+35.12)!

    1. Phase-Space preprocessing: `z_w = Weyl+DFT(x)`
    2. Reciprocal Mutual Pair (`Hermitian+PhiQ <-> Quat`) with 1-step Cartan/Wick/Temporal bridged exchange:
         z_h1 = Herm(rms(x + a0 * B0(z_w))),  z_q1 = Quat(rms(x + a0 * B0(z_w)))
         z_h2 = Herm(rms(x + a_qh * B_qh(z_q1))),  z_q2 = Quat(rms(x + a_hq * B_hq(z_h1)))
    3. Regulated downstream Hyperbolic readout: `z_sq = SplitQuat(rms(x + a_out * (B_o1(z_h2) + B_o2(z_q2))))`
    4. Soft-routed Construction A Phi_q composition across [z_w, z_h2, z_q2, z_sq]!
    """

    def __init__(
        self,
        d_model: int,
        h_weyl: int = 1408,
        h_quad: int = 704,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_visits = max_visits
        self.stage_names = ["weyl_dft", "herm_120U", "quat_120U", "split_quat"]

        self.e_weyl = AlgebraicExpertHead(d_model, h_weyl, spec="weyl_dft", seed=seed, max_visits=max_visits)
        self.e_herm = AlgebraicExpertHead(d_model, h_quad, spec="hermitian_phiq", seed=seed + 313, max_visits=max_visits)
        self.e_quat = AlgebraicExpertHead(d_model, h_quad, spec="quat", seed=seed + 626, max_visits=max_visits)
        self.e_split = AlgebraicExpertHead(d_model, h_quad, spec="split_quat", seed=seed + 939, max_visits=max_visits)

        # Canonical bridges for 120U reciprocal pair + downstream projection
        self.b_w = ExtendedCanonicalBridge(d_model, temporal_mode="none", max_visits=max_visits)
        self.b_qh = ExtendedCanonicalBridge(d_model, temporal_mode="none", max_visits=max_visits)
        self.b_hq = ExtendedCanonicalBridge(d_model, temporal_mode="none", max_visits=max_visits)
        self.b_out = ExtendedCanonicalBridge(d_model, temporal_mode="none", max_visits=max_visits)

        self.alphas = nn.Parameter(torch.full((max_visits, 4), 0.30))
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
        w = probs * 2.0  # sqrt(4)

        # 1. Weyl+DFT entry
        z_w = self.e_weyl(x, visit_idx=visit_idx)
        x_pair = F.rms_norm(x + self.alphas[v, 0].to(dt) * self.b_w(z_w, x, visit_idx=visit_idx), (D,))

        # 2. 120U Reciprocal Mutual Pair: Herm+PhiQ <-> Quat!
        z_h1 = self.e_herm(x_pair, visit_idx=visit_idx)
        z_q1 = self.e_quat(x_pair, visit_idx=visit_idx)
        z_h2 = self.e_herm(F.rms_norm(x + self.alphas[v, 1].to(dt) * self.b_qh(z_q1, x, visit_idx=visit_idx), (D,)), visit_idx=visit_idx)
        z_q2 = self.e_quat(F.rms_norm(x + self.alphas[v, 2].to(dt) * self.b_hq(z_h1, x, visit_idx=visit_idx), (D,)), visit_idx=visit_idx)

        # 3. Regulated downstream Hyperbolic readout (A <-> B -> C)
        pair_out = self.b_out(0.5 * (z_h2 + z_q2), x, visit_idx=visit_idx)
        z_sq = self.e_split(F.rms_norm(x + self.alphas[v, 3].to(dt) * pair_out, (D,)), visit_idx=visit_idx)

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(4.0)
                self.last_diag = {
                    "stage_p": {n: round(float(val), 4) for n, val in zip(self.stage_names, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "b_qh": self.b_qh.last_probs,
                    "b_hq": self.b_hq.last_probs,
                }

        y = w[..., 0:1] * z_w
        y = self.comp_gates[0](y, w[..., 1:2] * z_h2, visit_idx=visit_idx)
        y = self.comp_gates[1](y, w[..., 2:3] * z_q2, visit_idx=visit_idx)
        y = self.comp_gates[2](y, w[..., 3:4] * z_sq, visit_idx=visit_idx)
        return y
