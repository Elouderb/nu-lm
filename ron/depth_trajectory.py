"""Macro-Depth Trajectory & Kernel-Evolution Condensers for Looped `RON-v5` (`quad_triad`).

Instead of discarding earlier macro-block & loop-pass outputs through a single overwritten residual
stream, tracks the full evolution tensor `H = [h_1, ..., h_S]` (`S = 8` for 4 groups x 2 loops)
and its stage-to-stage transformation velocity `Delta = [h_1 - h_0, ..., h_S - h_{S-1}]`:

  1. `KernelGramTrajectoryCondenser`:
       Computes the exact per-token `S x S` Depth-Gram / Kernel Evolution Matrix
           `K_{ij}(b, t) = <h_hat_i, h_hat_j> / D`
       which explicitly tracks representation rotation, convergence (`K_{k, k-1}`), and loop-pass
       refinement (`K_{2g+1, 2g}`), then maps `K` into geometry-aware state + velocity condensation
       weights folded smoothly onto `h_final` via `CenterGaugeOddPhiQResidual`.
  2. `OctonionTrajectoryCondenser`:
       Treats the exact `S = 8` depth trajectory as an 8D Hurwitz Octonion (`q = 1.0`) per channel:
           `O = fused_octonion_swiglu([H_n, Delta_n])`   (`H_n ★_1 Delta_n / sqrt(8)` along depth-8!)
       paired with exact 0-bit `DFT-8` depth-frequency decomposition (DC + macro-progression +
       Pass-1/Pass-2 Nyquist contrast), condensed with token-conditioned emphasis on `h_8`.
  3. `RONv5DepthTrajectoryModel`:
       Clean wrapper around `RONModel` (`loop_mode="quad_triad"`) supporting:
         - `mode="decoder_kgram"`   : 8-stage Kernel-Gram condenser at decoder only
         - `mode="decoder_oct"`     : 8-stage Hurwitz Octonion State x Velocity + DFT-8 at decoder only
         - `mode="causal_kgram"`    : Causal Kernel-Gram evolution condenser at EVERY group/pass
                                      boundary (`k = 1..7`) + full Kernel-Gram & Octonion decoder!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bridge_upgrades import CenterGaugeOddPhiQResidual
from .heisenberg import build_unitary_transform_matrix
from .octonion_pencil import octonion_pencil_mul
from .triton_octonion_kernel import HAS_TRITON_OCT, fused_octonion_swiglu


class KernelGramTrajectoryCondenser(nn.Module):
    """Per-token `S x S` Depth-Kernel Evolution Tracker -> Geometry-Aware Trajectory Condenser.

    Works for ANY prefix length `S >= 2` (up to `max_stages`, e.g., `S=8` at decoder or `S=2..7`
    at intermediate causal macro-block / loop-pass boundaries!).
    """

    def __init__(
        self,
        d_model: int,
        n_stages: int = 8,
        hidden_k: int = 32,
        init_alpha: float = 0.05,
        use_phiq: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_stages = n_stages
        self.use_phiq = use_phiq

        # Map flattened S x S kernel evolution matrix K -> state weights + velocity weights
        k_in = n_stages * n_stages
        self.k_net = nn.Sequential(
            nn.Linear(k_in, hidden_k, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_k, 2 * n_stages, bias=True),
        )
        # Initialize small so early training puts crisp emphasis on the latest stage h_S
        nn.init.normal_(self.k_net[0].weight, std=0.02)
        nn.init.zeros_(self.k_net[0].bias)
        nn.init.zeros_(self.k_net[2].weight)
        nn.init.zeros_(self.k_net[2].bias)

        # Static emphasis prior strongly favoring final stage (index S-1)
        prior = torch.linspace(-1.5, 0.0, n_stages)
        prior[-1] = 2.0
        self.stage_bias = nn.Parameter(prior)

        # Lightweight token-conditioned query from final state h_S attending over H_n
        self.q_proj = nn.Linear(d_model, 32, bias=False)
        self.k_proj = nn.Linear(d_model, 32, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)

        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        if use_phiq:
            self.res_gate: Optional[CenterGaugeOddPhiQResidual] = CenterGaugeOddPhiQResidual(
                d_model, max_visits=1, init_gamma=1.0, init_q=0.25, dynamic_q=True, gate_rank=16
            )
        else:
            self.res_gate = None

        self.last_diag: Dict[str, object] = {}

    def forward(self, states: List[torch.Tensor], h0: torch.Tensor) -> torch.Tensor:
        """Condense `states = [h_1, ..., h_S]` (with `h0 = tok_emb` for velocity `h_1 - h_0`)."""
        S = len(states)
        assert S == self.n_stages, f"Expected {self.n_stages} stages, got {S}"
        dt = states[-1].dtype
        D = self.d_model

        # Stack [B, T, S, D] and compute normalized states + exact stage-to-stage velocities
        H = torch.stack(states, dim=-2)  # [B, T, S, D]
        H_prev = torch.stack([h0] + states[:-1], dim=-2)
        Delta = H - H_prev

        Hn = F.rms_norm(H, (D,))
        Dn = F.rms_norm(Delta, (D,))

        # Exact S x S Depth-Kernel / Gram Evolution Matrix: K_{ij} = <h_hat_i, h_hat_j> / D
        Hn32 = Hn.float()
        K = torch.matmul(Hn32, Hn32.transpose(-1, -2)) * (1.0 / float(D))  # [B, T, S, S]
        K_flat = K.reshape(*K.shape[:-2], S * S).to(dt)

        # Kernel-evolution logits + lightweight content-query alignment against h_S
        k_out = self.k_net(K_flat)
        w_k_logits, v_raw = k_out.chunk(2, dim=-1)  # [B, T, S] each

        q = self.q_proj(Hn[..., -1, :])  # [B, T, 32]
        kk = self.k_proj(Hn)             # [B, T, S, 32]
        attn_logits = torch.einsum("btr,btsr->bts", q.float(), kk.float()) * (1.0 / math.sqrt(32.0))

        w_state = F.softmax(w_k_logits.float() + attn_logits + self.stage_bias.float(), dim=-1).to(dt)
        w_vel = (torch.tanh(v_raw.float()) * (1.0 / math.sqrt(float(S)))).to(dt)

        # Geometry-weighted state + velocity condensation
        z_state = torch.einsum("bts,btsd->btd", w_state, Hn)
        z_vel = torch.einsum("bts,btsd->btd", w_vel, Dn)
        z_traj = z_state + z_vel

        if not self.training:
            with torch.no_grad():
                self.last_diag = {
                    "stage_w": [round(float(x), 4) for x in w_state.float().mean(dim=(0, 1)).tolist()],
                    "alpha": round(float(self.alpha.item()), 4),
                    "k_diag_sub1": round(float(K[..., 1:, :-1].diagonal(dim1=-2, dim2=-1).mean().item()), 4),
                }

        h_final = states[-1]
        upd = self.alpha.to(dt) * z_traj
        if self.res_gate is not None:
            return self.res_gate(h_final, upd, visit_idx=0)
        return h_final + upd


class OctonionTrajectoryCondenser(nn.Module):
    """8-Stage Hurwitz Octonion `State ★_1 Velocity` + `DFT-8` Depth-Spectral Condenser (`S = 8`).

    Applies our 1-launch Fused Triton Hurwitz Octonion product (`q = 1.0`) directly ALONG THE
    8-STAGE DEPTH AXIS between `[H_n, Delta_n]`, plus 0-bit `DFT-8` depth-frequency separation!
    """

    def __init__(
        self,
        d_model: int,
        init_alpha: float = 0.05,
        use_phiq: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_stages = 8
        self.use_phiq = use_phiq

        # Exact 0-bit unitary 8x8 realified DFT along the depth-8 evolution axis!
        self.register_buffer("F_dft8", build_unitary_transform_matrix(4, "dft", seed=17))  # [8, 8]

        # Per-token depth-mode readout weights over 3 complementary 8-stage views:
        #   [state_8, octonion(state ★_1 velocity)_8, dft8(state)_8] -> 24 scalar mode weights!
        self.mode_router = nn.Linear(d_model, 24, bias=True)
        nn.init.normal_(self.mode_router.weight, std=0.02)
        with torch.no_grad():
            self.mode_router.bias.zero_()
            # Emphasis prior on final stage (idx 7) in state view
            self.mode_router.bias[7] = 1.5

        # Also lightweight channel-wise 8-mode mixing weights (zero-bloat: 8 * D = 2k params!)
        self.oct_chan_scale = nn.Parameter(torch.full((8, d_model), 1.0 / math.sqrt(8.0)))

        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        if use_phiq:
            self.res_gate: Optional[CenterGaugeOddPhiQResidual] = CenterGaugeOddPhiQResidual(
                d_model, max_visits=1, init_gamma=1.0, init_q=0.25, dynamic_q=True, gate_rank=16
            )
        else:
            self.res_gate = None

        self.last_diag: Dict[str, object] = {}

    def forward(self, states: List[torch.Tensor], h0: torch.Tensor) -> torch.Tensor:
        assert len(states) == 8, f"OctonionTrajectoryCondenser requires 8 stages, got {len(states)}"
        dt = states[-1].dtype
        D = self.d_model

        H = torch.stack(states, dim=-2)  # [B, T, 8, D]
        H_prev = torch.stack([h0] + states[:-1], dim=-2)
        Delta = H - H_prev

        Hn = F.rms_norm(H, (D,))     # [B, T, 8, D]
        Dn = F.rms_norm(Delta, (D,)) # [B, T, 8, D]

        # Transpose so the 8-stage depth evolution axis is the last dim: [B, T, D, 8]
        Hn_d8 = Hn.transpose(-1, -2).contiguous()
        Dn_d8 = Dn.transpose(-1, -2).contiguous()

        # 1. Exact 8D Hurwitz Octonion product along depth: silu(H_n) ★_1 Delta_n / sqrt(8)!
        if HAS_TRITON_OCT and Hn_d8.is_cuda:
            gu_d = torch.cat((Hn_d8, Dn_d8), dim=-1)  # [B, T, D, 16]
            O_d8 = fused_octonion_swiglu(gu_d)        # [B, T, D, 8]
        else:
            O_d8 = octonion_pencil_mul(F.silu(Hn_d8), Dn_d8, 1.0) * (1.0 / math.sqrt(8.0))
        O_8d = O_d8.transpose(-1, -2) * self.oct_chan_scale.to(dt)  # [B, T, 8, D]

        # 2. Exact 0-bit DFT-8 along the depth-8 axis (DC + macro progression + Pass1/Pass2 Nyquist!)
        F_8d = torch.matmul(Hn_d8, self.F_dft8.to(dt).T).transpose(-1, -2)  # [B, T, 8, D]

        # 3. Token-conditioned emphasis readout from h_8 over all 3 views
        logits = self.mode_router(Hn[..., -1, :]).float()  # [B, T, 24]
        w_s = F.softmax(logits[..., 0:8], dim=-1).to(dt)
        w_o = (torch.tanh(logits[..., 8:16]) * (1.0 / math.sqrt(8.0))).to(dt)
        w_f = (torch.tanh(logits[..., 16:24]) * (1.0 / math.sqrt(8.0))).to(dt)

        z_traj = (
            torch.einsum("bts,btsd->btd", w_s, Hn)
            + torch.einsum("bts,btsd->btd", w_o, O_8d)
            + torch.einsum("bts,btsd->btd", w_f, F_8d)
        )

        if not self.training:
            with torch.no_grad():
                self.last_diag = {
                    "state_w": [round(float(x), 4) for x in w_s.float().mean(dim=(0, 1)).tolist()],
                    "alpha": round(float(self.alpha.item()), 4),
                }

        h_final = states[-1]
        upd = self.alpha.to(dt) * z_traj
        if self.res_gate is not None:
            return self.res_gate(h_final, upd, visit_idx=0)
        return h_final + upd


class RONv5DepthTrajectoryModel(nn.Module):
    """Wraps a `RONModel` (`loop_mode="quad_triad"`) to expose all 8 group-pass outputs to
    our Depth Trajectory & Kernel-Evolution Condensers without touching block internals!

    Modes:
      - `decoder_kgram` : `KernelGramTrajectoryCondenser` at decoder over all 8 group-pass states.
      - `decoder_oct`   : `OctonionTrajectoryCondenser` (`H ★_1 Delta` + `DFT-8`) at decoder.
      - `causal_kgram`  : Causal `KernelGramTrajectoryCondenser` at EVERY boundary (`k=2..7`) so
                          every pass & group sees all prior macro-outputs + full `k=8` Kernel-Gram
                          & Octonion decoder!
    """

    def __init__(self, base_model: nn.Module, mode: str = "decoder_kgram") -> None:
        super().__init__()
        assert mode in ("decoder_kgram", "decoder_oct", "causal_kgram"), f"Unknown mode: {mode!r}"
        assert base_model.cfg.routing_mode == "loop" and base_model.cfg.loop_mode == "quad_triad", (
            "RONv5DepthTrajectoryModel requires routing_mode='loop', loop_mode='quad_triad'"
        )
        self.base = base_model
        self.cfg = base_model.cfg
        self.mode = mode
        D = self.cfg.d_model
        self.n_total_stages = 4 * self.cfg.loop_repeats  # 8 for R=2

        if mode == "decoder_kgram":
            self.boundary_condensers = nn.ModuleDict()
            self.decoder_kgram: Optional[KernelGramTrajectoryCondenser] = KernelGramTrajectoryCondenser(
                D, n_stages=self.n_total_stages, init_alpha=0.05, use_phiq=True
            )
            self.decoder_oct: Optional[OctonionTrajectoryCondenser] = None
        elif mode == "decoder_oct":
            self.boundary_condensers = nn.ModuleDict()
            self.decoder_kgram = None
            self.decoder_oct = OctonionTrajectoryCondenser(D, init_alpha=0.05, use_phiq=True)
        else:
            # Causal inter-group / inter-loop condensers at boundaries k = 2 .. S-1 (lightweight, linear residual!)
            self.boundary_condensers = nn.ModuleDict(
                {
                    str(k): KernelGramTrajectoryCondenser(D, n_stages=k, hidden_k=16, init_alpha=0.05, use_phiq=False)
                    for k in range(2, self.n_total_stages)
                }
            )
            self.decoder_kgram = KernelGramTrajectoryCondenser(
                D, n_stages=self.n_total_stages, init_alpha=0.05, use_phiq=True
            )
            self.decoder_oct = (
                OctonionTrajectoryCondenser(D, init_alpha=0.05, use_phiq=False)
                if self.n_total_stages == 8
                else None
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        ponder_scale: float = 1.0,
        sync_stats: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        base = self.base
        B, T = input_ids.shape
        h0 = base.tok_emb(input_ids)
        h = h0
        cos, sin = base._get_rope(T, h.device, h.dtype)
        if base.engram_store is not None:
            engram_raw = base.engram_store(input_ids)
            if base.engram_proj is not None:
                engram_raw = base.engram_proj(engram_raw)
        else:
            engram_raw = None

        L = base.cfg.n_layers
        R = base.cfg.loop_repeats
        g_sz = L // 4
        use_gc = base.cfg.grad_checkpoint and self.training and h.requires_grad

        def _run_blk(h_in: torch.Tensor, blk: nn.Module, v_idx: int) -> torch.Tensor:
            if use_gc:
                if engram_raw is not None:
                    def _fn(_h, _e, _b=blk, _v=v_idx):
                        return _b(_h, cos, sin, engram_raw=_e, visit_idx=_v)[0]
                    return torch.utils.checkpoint.checkpoint(_fn, h_in, engram_raw, use_reentrant=False)
                def _fn(_h, _b=blk, _v=v_idx):
                    return _b(_h, cos, sin, engram_raw=None, visit_idx=_v)[0]
                return torch.utils.checkpoint.checkpoint(_fn, h_in, use_reentrant=False)
            return blk(h_in, cos, sin, engram_raw=engram_raw, visit_idx=v_idx)[0]

        states: List[torch.Tensor] = []
        stage_k = 0
        for g in range(4):
            lo = g * g_sz
            hi = lo + g_sz
            for rep in range(R):
                for i in range(lo, hi):
                    h = _run_blk(h, base.blocks[i], rep)
                states.append(h)
                stage_k += 1
                if self.mode == "causal_kgram" and str(stage_k) in self.boundary_condensers:
                    h = self.boundary_condensers[str(stage_k)](states, h0)

        # Final decoder trajectory condensation over ALL 8 macro-stage outputs!
        if self.decoder_kgram is not None:
            h = self.decoder_kgram(states, h0)
        if self.decoder_oct is not None:
            if self.decoder_kgram is not None:
                # Fold Octonion trajectory contrast smoothly on top of Kernel-Gram readout
                states_oct = states[:-1] + [h]
                h = self.decoder_oct(states_oct, h0)
            else:
                h = self.decoder_oct(states, h0)

        h = F.rms_norm(h, (base.cfg.d_model,))
        logits = base.lm_head(h)

        loss = None
        stats: Dict[str, float] = {"avg_ticks": float(L * R)}
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = ce
            if sync_stats:
                stats["ce_loss"] = float(ce.detach().item())
                stats["aux_loss"] = 0.0
            else:
                stats["ce_tensor"] = ce.detach()
                stats["aux_tensor"] = h.new_zeros(())
        return logits, loss, stats
