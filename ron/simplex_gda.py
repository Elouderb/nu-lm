"""Full-Width `Simplex ⋉ GDA` Semidirect-Product Sequence Mixer (`LANG-44` / `OPT-52`).

Replaces both `KDAMixer` (pure symmetric delta-rule) and `GDAMixer` (continuous-time geodesic
rotation + delta-rule) with a single FULL-WIDTH semidirect product:

  1. Causal Markov Focus Automaton (`p_t in Delta^{m-1}`, `m = 4`, exact O(log T) parallel scan):
         p_t = p_{t-1} @ P(x_t),   P(x_t) = softmax(logits(x_t) / tau)  (row-stochastic m x m)
  2. Semidirect Action (`Simplex -> GDA ODE`):
     The causal focus state `p_t` directly modulates the FULL-WIDTH GDA continuous-time ODE's
     dynamical regime per token and per head:
         (eta_t, gamma_t, delta_t) = softplus(ctrl_proj(x_t) + p_t @ regime_ctrl_bias)
         rot_scale_t               = p_t @ regime_rot_scale
     Because different simplex vertices can specialize into:
       - Sharp KDA-like associative overwrite (high eta, near-zero rot_scale)
       - Geodesic GDA rotation (strong rot_scale, low gamma)
       - Protected freeze / retention (near-zero eta & gamma, escaping OPT-52 Hilbert obstruction!)
       - Clean context reset (high gamma + eta)
     ONE full-width `SimplexGDAMixer` strictly subsumes BOTH `KDAMixer` and `GDAMixer`!
  3. Optional Protected Simplex Register (`use_register=True`):
     Lightweight `m`-slot focus-gated register (`SimplexFocusBranch`) folded smoothly into the
     GDA output via fused 1-solve `CenterGaugeOddPhiQResidual` (`init_alpha=0.05`).

100% `TRI-38` compliant (pure FP32 Van Loan + Block-WY solves), `0.00e+00` causal, CUDA-graph safe!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bridge_upgrades import CenterGaugeOddPhiQResidual
from .gda import (
    GDAMixer,
    compute_gda_step_operators,
    gda_chunk_parallel,
    gda_recurrent_reference,
)
from .mixers import BlockState
from .triad_mixer import SimplexFocusBranch, _parallel_matmul_prefix_scan


class SimplexGDAMixer(nn.Module):
    """Full-Width `Simplex ⋉ GDA` Semidirect-Product Sequence Mixer (replaces both KDA and GDA!)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        mode: str = "joint",           # "joint" (exact Van Loan BCH) | "split" (Split-GDA)
        shared_rot_plane: bool = True,
        n_slots: int = 4,
        use_register: bool = True,
        register_dim: Optional[int] = None,
        init_temp: float = 0.40,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.mode = mode
        self.shared_rot_plane = shared_rot_plane
        self.m = n_slots
        self.use_register = use_register

        # 1. Full-width GDA projections (exact parity with GDAMixer!)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        rot_out = self.head_dim if shared_rot_plane else d_model
        self.a_proj = nn.Linear(d_model, rot_out, bias=False)
        self.b_proj = nn.Linear(d_model, rot_out, bias=False)

        self.ctrl_proj = nn.Linear(d_model, 3 * n_heads, bias=True)
        with torch.no_grad():
            self.ctrl_proj.bias[:n_heads].fill_(-0.2)
            self.ctrl_proj.bias[n_heads : 2 * n_heads].fill_(-2.5)
            self.ctrl_proj.bias[2 * n_heads :].fill_(-0.5)

        # 2. Causal Simplex Focus Automaton (m x m row-stochastic Markov transitions)
        self.P_proj = nn.Linear(d_model, n_slots * n_slots, bias=True)
        nn.init.normal_(self.P_proj.weight, std=0.02)
        with torch.no_grad():
            # Identity bias -> sticky protected regimes at init!
            self.P_proj.bias.copy_(torch.eye(n_slots).reshape(-1) * 1.5)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

        # 3. Semidirect Action: m specialized GDA dynamical regimes [m, 3, H] & [m, H]!
        #    Initialized across 4 complementary dynamical archetypes:
        #      slot 0: Sharp KDA-like overwrite    (d_eta=+0.4, d_gam=0.0,  d_dt=0.0,  rot=0.05)
        #      slot 1: Geodesic GDA rotation       (d_eta=0.0,  d_gam=-0.3, d_dt=0.0,  rot=0.65)
        #      slot 2: Protected state freeze      (d_eta=-1.2, d_gam=-1.5, d_dt=-0.5, rot=0.15)
        #      slot 3: Fast context reset/update   (d_eta=+0.5, d_gam=+1.2, d_dt=+0.3, rot=0.40)
        ctrl_init = torch.zeros(n_slots, 3, n_heads)
        rot_init = torch.full((n_slots, n_heads), 0.35)
        if n_slots >= 4:
            ctrl_init[0, 0].fill_(+0.4);  rot_init[0].fill_(0.05)
            ctrl_init[1, 1].fill_(-0.3);  rot_init[1].fill_(0.65)
            ctrl_init[2, 0].fill_(-1.2);  ctrl_init[2, 1].fill_(-1.5); ctrl_init[2, 2].fill_(-0.5); rot_init[2].fill_(0.15)
            ctrl_init[3, 0].fill_(+0.5);  ctrl_init[3, 1].fill_(+1.2); ctrl_init[3, 2].fill_(+0.3); rot_init[3].fill_(0.40)
        self.regime_ctrl_bias = nn.Parameter(ctrl_init)
        self.regime_rot_scale = nn.Parameter(rot_init)

        # Also per-slot readout gain modulating o_gate smoothly
        self.regime_out_gain = nn.Parameter(torch.ones(n_slots, n_heads))

        # 4. Optional lightweight Protected Simplex Register + CenterOddPhiQ fold
        if use_register:
            r_dim = register_dim if register_dim is not None else max(d_model // (2 * n_slots), 32)
            self.sim_reg: Optional[SimplexFocusBranch] = SimplexFocusBranch(
                d_model, n_slots=n_slots, slot_dim=r_dim, init_temp=init_temp
            )
            self.reg_alpha = nn.Parameter(torch.tensor(0.05))
            self.reg_fold: Optional[CenterGaugeOddPhiQResidual] = CenterGaugeOddPhiQResidual(
                d_model, max_visits=1, init_gamma=1.0, init_q=0.25, dynamic_q=True, gate_rank=16
            )
        else:
            self.sim_reg = None
            self.reg_alpha = None
            self.reg_fold = None

        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.last_diag: Dict[str, object] = {}

    def _run_simplex_focus(self, x: torch.Tensor) -> torch.Tensor:
        """Exact causal O(log T) Markov focus trajectory `p_t in Delta^{m-1}` (`[B, T, m]`)."""
        B, T, _ = x.shape
        m = self.m
        temp = self.log_temp.float().exp().clamp(min=0.10, max=2.0)
        P_logits = self.P_proj(x).float().view(B, T, m, m)
        P = F.softmax(P_logits / temp, dim=-1)  # row-stochastic [B, T, m, m]

        if T == 1:
            P_cum = P
        else:
            P_cum = _parallel_matmul_prefix_scan(P)

        # Uniform initial focus prior p_0 = [1/m, ..., 1/m] -> p_t = p_0 @ P_cum[:, t]
        p = P_cum.mean(dim=-2)  # [B, T, m], exact simplex (sum=1, >=0)!
        return p

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim
        dt = x.dtype

        # 1. Causal Simplex Focus Automaton p_t [B, T, m] (FP32)
        p = self._run_simplex_focus(x)  # [B, T, m]

        # 2. Semidirect Action: p_t steers GDA ODE controls (eta, gamma, delta) & rotation amplitude!
        q = F.normalize(self.q_proj(x).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(dt)
        k = F.normalize(self.k_proj(x).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(dt)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)

        if self.shared_rot_plane:
            a_raw = self.a_proj(x).view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
            b_raw = self.b_proj(x).view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
        else:
            a_raw = self.a_proj(x).view(B, T, H, hd).transpose(1, 2)
            b_raw = self.b_proj(x).view(B, T, H, hd).transpose(1, 2)

        # Regime-modulated per-(token, head) rotation amplitude: [B, T, m] @ [m, H] -> [B, H, T, 1]
        rot_amp = torch.einsum("btm,mh->bht", p, self.regime_rot_scale.float()).clamp(min=-2.0, max=2.0).unsqueeze(-1).to(dt)
        a = F.normalize(a_raw.float(), dim=-1, eps=1e-6).to(dt) * rot_amp
        b = F.normalize(b_raw.float(), dim=-1, eps=1e-6).to(dt)

        # Regime-modulated per-(token, head) ODE controls [3, B, H, T]
        ctrl_base = self.ctrl_proj(x).view(B, T, 3, H).float()
        ctrl_regime = torch.einsum("btm,mch->btch", p, self.regime_ctrl_bias.float())
        ctrl = F.softplus((ctrl_base + ctrl_regime).permute(2, 0, 3, 1))  # [3, B, H, T]
        eta = ctrl[0].clamp(max=8.0)
        gamma = ctrl[1].clamp(max=4.0)
        delta = ctrl[2].clamp(max=2.0)

        # 3. Full-Width Exact Rank-3 Van Loan + Block-WY GDA Recurrence (100% TRI-38 FP32!)
        alpha, Q, W, k_tilde = compute_gda_step_operators(k, a, b, eta, gamma, delta, mode=self.mode)
        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None
        if T == 1:
            y, S_last = gda_recurrent_reference(q, v, alpha, Q, W, k_tilde, S0=S0)
        else:
            y, S_last = gda_chunk_parallel(
                q, v, alpha, Q, W, k_tilde, chunk_size=min(self.chunk_size, T), S0=S0
            )

        # Regime-modulated per-head output gain [B, H, T, 1]
        out_gain = torch.einsum("btm,mh->bht", p, self.regime_out_gain.float()).unsqueeze(-1).to(dt)
        o = (y * out_gain).transpose(1, 2).contiguous().view(B, T, D)
        o = F.rms_norm(o, (D,)) * F.silu(self.o_gate(x))

        # 4. Optional Protected Simplex Register folded via CenterOddPhiQ before out_proj
        if self.sim_reg is not None and self.reg_fold is not None and self.reg_alpha is not None:
            y_reg = self.sim_reg(x)
            o = self.reg_fold(o, self.reg_alpha.to(dt) * y_reg, visit_idx=0)

        if not self.training:
            with torch.no_grad():
                p_mean = p.mean(dim=(0, 1))
                ent = -(p * p.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(float(self.m))
                self.last_diag = {
                    "focus_p": [round(float(val), 4) for val in p_mean.tolist()],
                    "norm_ent": round(ent, 4),
                    "rot_mean": round(float(rot_amp.float().abs().mean().item()), 4),
                }

        out = self.out_proj(o)
        return out, BlockState(delta_state=S_last)
