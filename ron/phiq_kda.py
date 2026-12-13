"""Phi_q-Continuous Kimi Delta Attention (`PhiQKDAMixer`): 3 Genuinely New Continuous-Gate Extensions.

Extends `KDAMixer` (`ron/mixers.py`) with three orthogonal Construction A `Phi_q` continuities
while keeping 100% exact chunk-parallel unit-triangular WY solves and `TRI-38` spectral stability:

  1. `decouple_erase=True` (Continuous Additive <-> Delta-Overwrite Memory Rank `q_kda in [0, 1]`):
       Decouples erasure from writing via per-head/per-token rank `q_kda(x_t) in (0, 1)`:
           beta_erase = q_kda(x_t) * beta_write
           S_t = alpha_t * (I - beta_erase * k_t k_t^T) S_{t-1} + beta_write * k_t v_t^T
       - `q_kda -> 0`: pure additive linear attention (GLA / Mamba-2 gist accumulation, zero erasure!)
       - `q_kda -> 1`: exact Householder Delta-Rule associative overwrite (standard KDA!)
       - Exact single C x C unit-triangular WY solve: `A_sys` uses `beta_erase`, `rhs_v` uses `beta_write`!
       - Strictly MORE `TRI-38` stable than standard KDA since `beta_erase <= beta_write < 1`!
  2. `phiq_out_gate=True` (1-Launch Fused `CenterGaugeOddPhiQResidual` Output Gate):
       Replaces pure multiplicative `RMSNorm(o) * SiLU(o_gate(x))` (`q = 1`) with fused odd
       `CenterGaugeOddPhiQResidual(RMSNorm(o), o_gate(x))`, letting heads interpolate smoothly
       between additive memory pass-through (`q -> 0`) and multiplicative Lorentz gating (`q -> 1`).
  3. `phiq_decay=True` (Construction A `Phi_q`-Deformed Sub-Exponential Intra-Chunk Decay):
       Replaces pure `q = 1` exponential intra-chunk attention decay `exp(g_t - g_j)` with
       Construction A `D_q(j -> t) = Phi_q^{-1}(Phi_q(1) + c_t - c_j)` (gentle sub-exponential
       short-range retention + smooth exponential tail, learned per head `q_dec in (0.05, 0.99)`!).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bridge_upgrades import CenterGaugeOddPhiQResidual
from .mixers import BlockState, _HoistedLeftAffineScanFn, _get_kda_masks
from .phi_q import phi_q_inv_log


class PhiQKDAMixer(nn.Module):
    """Chunk-Parallel `Phi_q`-Continuous KDA Mixer (`decouple_erase`, `phiq_out_gate`, `phiq_decay`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        conv_kernel: int = 4,
        decouple_erase: bool = True,
        phiq_out_gate: bool = True,
        phiq_decay: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.conv_kernel = conv_kernel
        self.decouple_erase = decouple_erase
        self.phiq_out_gate = phiq_out_gate
        self.phiq_decay = phiq_decay

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.2)
        nn.init.constant_(self.beta_proj.bias, -1.0)

        # 1. Continuous Additive <-> Overwrite erasure rank q_kda(x) in (0, 1)
        if decouple_erase:
            self.erase_rank_proj: Optional[nn.Linear] = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.erase_rank_proj.weight, std=0.02)
            # Start near ~0.75 (gentle delta-rule bias, free to slide to 0.0 additive or 1.0 full KDA!)
            nn.init.constant_(self.erase_rank_proj.bias, 1.1)
        else:
            self.erase_rank_proj = None

        # 3. Optional per-head Construction A Phi_q intra-chunk decay rank q_dec in (0.05, 0.99)
        if phiq_decay:
            # Start near q_dec ~ 0.80 (close to exponential, smoothly learns sub-exponential retention!)
            self.q_dec_logit: Optional[nn.Parameter] = nn.Parameter(torch.full((1, n_heads, 1, 1, 1), 1.38))
        else:
            self.q_dec_logit = None

        self.q_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.k_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.v_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)

        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        # 2. Optional 1-launch fused CenterOddPhiQ output gate (additive <-> multiplicative readout!)
        if phiq_out_gate:
            self.out_phiq_gate: Optional[CenterGaugeOddPhiQResidual] = CenterGaugeOddPhiQResidual(
                d_model, max_visits=1, init_gamma=1.0, init_q=0.50, dynamic_q=True, gate_rank=16
            )
        else:
            self.out_phiq_gate = None

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.last_diag: Dict[str, float] = {}

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        x_ct = F.pad(x.transpose(1, 2), (self.conv_kernel - 1, 0))
        return F.silu(conv(x_ct).transpose(1, 2))

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        orig_dtype = x.dtype

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self._causal_conv(q, self.q_conv).reshape(B, T, H, Dh).transpose(1, 2)
        k = self._causal_conv(k, self.k_conv).reshape(B, T, H, Dh).transpose(1, 2)
        v = self._causal_conv(v, self.v_conv).reshape(B, T, H, Dh).transpose(1, 2)

        q = F.normalize(q.float(), p=2, dim=-1)
        k = F.normalize(k.float(), p=2, dim=-1)
        v = v.float()

        a_logit = self.alpha_proj(x).float().transpose(1, 2)
        log_alpha = F.logsigmoid(a_logit)               # [B, H, T] <= 0
        beta_write = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)  # [B, H, T] in (0, 1)

        if self.erase_rank_proj is not None:
            q_kda = torch.sigmoid(self.erase_rank_proj(x).float()).transpose(1, 2)  # [B, H, T] in (0, 1)
            beta_erase = q_kda * beta_write
        else:
            q_kda = None
            beta_erase = beta_write

        if active_mask is not None:
            m = active_mask[:, None, :].float()
            log_alpha = log_alpha * m
            beta_write = beta_write * m
            beta_erase = beta_erase * m

        C = self.chunk_size
        pad_len = (C - (T % C)) % C
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            log_alpha = F.pad(log_alpha, (0, pad_len), value=0.0)
            beta_write = F.pad(beta_write, (0, pad_len), value=0.0)
            beta_erase = F.pad(beta_erase, (0, pad_len), value=0.0)

        T_pad = q.shape[2]
        n_chunks = T_pad // C

        q_c = q.reshape(B, H, n_chunks, C, Dh)
        k_c = k.reshape(B, H, n_chunks, C, Dh)
        v_c = v.reshape(B, H, n_chunks, C, Dh)
        la_c = log_alpha.reshape(B, H, n_chunks, C)
        bw_c = beta_write.reshape(B, H, n_chunks, C)
        be_c = beta_erase.reshape(B, H, n_chunks, C)

        eye_c, tril_strict, tril_incl, eye_d = _get_kda_masks(C, Dh, x.device)

        g = torch.cumsum(la_c, dim=-1)  # [B, H, N, C]
        g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)  # [B, H, N, C, C]
        decay_strict = torch.where(tril_strict, torch.exp(g_diff), torch.zeros_like(g_diff))

        if self.q_dec_logit is not None:
            # Construction A Phi_q-deformed sub-exponential intra-chunk attention decay!
            # Carrier c_m = (1 - q_d)*(alpha_m - 1) + q_d*ln(alpha_m) <= 0, D_q = Phi_q^{-1}((1-q_d) + c_t - c_j)
            q_d = torch.sigmoid(self.q_dec_logit.float()) * 0.94 + 0.05  # [1, H, 1, 1, 1]
            alpha_c = torch.exp(la_c)  # in (0, 1]
            c_step = (1.0 - q_d.squeeze(-1)) * (alpha_c - 1.0) + q_d.squeeze(-1) * la_c
            c_cum = torch.cumsum(c_step, dim=-1)
            c_diff = (c_cum.unsqueeze(-1) - c_cum.unsqueeze(-2)).clamp(max=0.0)
            # Phi_q(1) = (1 - q_d) * 1 + q_d * ln(1) = 1 - q_d
            s_arg = (1.0 - q_d) + c_diff
            u_log = phi_q_inv_log(s_arg, q_d)  # exact log(D_q) <= 0 via Halley + implicit diff!
            decay_incl = torch.where(tril_incl, torch.exp(u_log.clamp(max=0.0)), torch.zeros_like(u_log))
        else:
            decay_incl = torch.where(tril_incl, torch.exp(g_diff), torch.zeros_like(g_diff))

        # Exact decoupled unit-lower-triangular WY system (identical cost to standard KDA!):
        #   (I + tril_strict(beta_erase * decay * KK^T)) [U_base | W] = [beta_write * V | beta_erase * exp(g) * K]
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        A_sys = eye_c + (be_c.unsqueeze(-1) * decay_strict) * kk

        exp_g = torch.exp(g).unsqueeze(-1)
        rhs_v = bw_c.unsqueeze(-1) * v_c
        rhs_k = (be_c.unsqueeze(-1) * exp_g) * k_c
        sol_both = torch.linalg.solve_triangular(A_sys, torch.cat([rhs_v, rhs_k], dim=-1), upper=False, unitriangular=True)
        U_base, W_wy = sol_both.chunk(2, dim=-1)

        g_last = g[..., -1:]
        exp_g_last = torch.exp(g_last).unsqueeze(-1)
        scale_end = torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1)
        k_scaled_t = (scale_end * k_c).transpose(-1, -2)

        if state is not None and state.delta_state is not None:
            S0_f = state.delta_state.float()
        else:
            S0_f = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)

        A_kda = exp_g_last * eye_d - torch.matmul(k_scaled_t, W_wy)
        D_kda = torch.matmul(k_scaled_t, U_base)
        S_all, S = _HoistedLeftAffineScanFn.apply(A_kda, D_kda, S0_f)
        U_all = U_base - torch.matmul(W_wy, S_all)

        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        out_c = exp_g * torch.matmul(q_c, S_all) + torch.matmul(decay_incl * qk, U_all)
        out = out_c.reshape(B, H, T_pad, Dh)[:, :, :T, :]
        out = out.transpose(1, 2).reshape(B, T, D).to(orig_dtype)

        # Output gating: either fused CenterOddPhiQ continuous gate OR standard multiplicative SiLU gate
        o_norm = F.rms_norm(out, (D,))
        if self.out_phiq_gate is not None:
            out = self.out_phiq_gate(o_norm, self.o_gate(x), visit_idx=0)
        else:
            out = o_norm * F.silu(self.o_gate(x))

        if not self.training:
            with torch.no_grad():
                d: Dict[str, float] = {}
                if q_kda is not None:
                    d["q_erase_mean"] = round(float(q_kda.mean().item()), 4)
                    d["q_erase_std"] = round(float(q_kda.std().item()), 4)
                if self.q_dec_logit is not None:
                    qd = torch.sigmoid(self.q_dec_logit.float()) * 0.94 + 0.05
                    d["q_dec_mean"] = round(float(qd.mean().item()), 4)
                self.last_diag = d

        return self.o_proj(out), BlockState(delta_state=S.to(orig_dtype))
