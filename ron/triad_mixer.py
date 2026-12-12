"""Algebraic Triad Sequence Mixer: KDA + Simplex Focus Router + (s,q) Split-GDA with Learned Intertwined Composition.

Unifies three complementary temporal memory algebras inside ONE sequence mixer block — mirroring
the 4-algebra FFN design in `PostTransformer120UQuadBlock`:
  1. `KDA` (Symmetric PSD Delta Associative Memory, `KDAMixer`):
     Fast rank-1 Euclidean key-value overwriting & associative retrieval.
  2. `Split-GDA (s,q)` (`GDAMixer(mode="split")` + `s=-1` shifted-log `aff(1)` adaptive-rank gate):
     Solves `OPT-48` parity/oscillatory rotations & `OPT-47` recall plateau escape with dynamic
     `(1 - q_t) + q_t * |x|/rms` scaling (unique 2D `aff(1)`-closing slice from `rank_q_gradient_descent_handoff.md`!).
  3. `Simplex` (`SimplexFocusBranch`, `LANG-44` Semidirect Product):
     Parallel O(log T) prefix-scan over row-stochastic 4x4 focus transitions `p_t = p_{t-1} P_t in Delta^{m-1}`
     gating `m` focused vs. protected register slots — escaping the Lean-proved `OPT-52` Hilbert obstruction!

Learned Algebraic Readout Composition (`combine_mode`):
  - `"additive"` (control): plain sum `y_kda + y_gda + y_simplex`
  - `"algebraic"` (full proposal):
      1. Canonical 8x8 algebraic intertwiner bridges (`ExtendedCanonicalBridge` / `fused_bridge8_add_rmsnorm`)
         translate clashing geometries (`KDA <-> Split-GDA`, `Simplex <-> (KDA, GDA)`) before interaction!
      2. Token-conditioned 3-way algebraic router `w_kda, w_gda, w_sim`
      3. Learned Construction A `PhiQHyperopResidual` hyperoperational composition + simplex-gated
         bilinear cross-term `y_sim * B_kg(y_kda, y_gda)` feeding directly into the next block stage!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gauge_attention import ExtendedCanonicalBridge
from .gda import GDAMixer
from .mixers import BlockState, KDAMixer
from .residual_gates import PhiQHyperopResidual
from .triton_v5_kernels import fused_bridge8_add_rmsnorm


def _parallel_matmul_prefix_scan(M: torch.Tensor) -> torch.Tensor:
    """Exact causal associative prefix product M_out[:, t] = M[:, 0] @ M[:, 1] @ ... @ M[:, t].

    Runs in O(log T) batched matmuls (zero Python T-loops!).
    Input shape: [B, T, m, m] (e.g. row-stochastic 4x4 simplex transition matrices).
    """
    B, T, m, _ = M.shape
    out = M
    stride = 1
    while stride < T:
        # out[:, stride:] = out[:, :-stride] @ out[:, stride:] (right-acting row-state order!)
        prod = torch.matmul(out[:, :-stride], out[:, stride:])
        out = torch.cat((out[:, :stride], prod), dim=1)
        stride <<= 1
    return out


def _parallel_affine_prefix_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact causal associative prefix scan for S_t = a_t * S_{t-1} + b_t (S_{-1} = 0).

    Runs in O(log T) vectorized steps (zero Python T-loops!).
    Shapes: a [B, T, ...], b [B, T, ...] broadcastable -> returns S [B, T, ...].
    """
    T = b.shape[1]
    aa = a
    bb = b
    stride = 1
    while stride < T:
        a_prev = aa[:, :-stride]
        b_prev = bb[:, :-stride]
        a_cur = aa[:, stride:]
        b_cur = bb[:, stride:]
        # Compose (a_prev, b_prev) followed by (a_cur, b_cur):
        #   S_cur = a_cur * (a_prev * S + b_prev) + b_cur = (a_cur * a_prev) * S + (a_cur * b_prev + b_cur)
        aa = torch.cat((aa[:, :stride], a_cur * a_prev), dim=1)
        bb = torch.cat((bb[:, :stride], a_cur * b_prev + b_cur), dim=1)
        stride <<= 1
    return bb


class SimplexFocusBranch(nn.Module):
    """GPU-fast parallel O(log T) `Simplex ⋉ Register` focus-switching memory branch (LANG-44/45).

    Maintains a row-stochastic focus distribution `p_t in Delta^{m-1}` evolved via exact parallel
    prefix product of token-conditioned row-stochastic `m x m` matrices `P(x_t)` (with sharp
    learnable temperature), which gates focused HIT writes vs. protected MISS retention across
    `m` contractive register slots `S_t in R^{m x d_s}` and produces a bilinear readout!
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int = 4,
        slot_dim: Optional[int] = None,
        init_temp: float = 0.35,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.m = n_slots
        self.d_s = slot_dim if slot_dim is not None else max(d_model // n_slots, 32)

        # Row-stochastic transition matrix P(x_t) [m, m] biased toward identity (protected focus!)
        self.P_proj = nn.Linear(d_model, n_slots * n_slots, bias=True)
        nn.init.normal_(self.P_proj.weight, std=0.02)
        with torch.no_grad():
            eye_bias = torch.eye(n_slots).reshape(-1) * 1.5
            self.P_proj.bias.copy_(eye_bias)

        # Learnable log-temperature (clamped cleanly into [0.1, 2.0] for LANG-45 boundary sharpness)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

        # Register write value, focused hit decay/write gates, and protected background miss retention
        self.val_proj = nn.Linear(d_model, self.d_s, bias=False)
        self.gate_proj = nn.Linear(d_model, 3, bias=True)  # alpha_hit, beta_hit, alpha_miss
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            # alpha_hit ~ 0.88, beta_hit ~ 0.25, alpha_miss ~ 0.99 (unfocused slots stay protected!)
            self.gate_proj.bias.copy_(torch.tensor([2.0, -1.1, 4.5]))

        # Bilinear per-slot readout back to d_model: y_t = sum_a p_{t,a} * (S_{t,a} @ W_read[a])
        self.read_W = nn.Parameter(torch.randn(n_slots, self.d_s, d_model) * (1.0 / math.sqrt(float(self.d_s * n_slots))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Strictly causal parallel forward: x [B, T, D] -> y_simplex [B, T, D]."""
        B, T, _ = x.shape
        dt = x.dtype

        # 1. Exact O(log T) parallel row-stochastic simplex focus scan in FP32 for precision
        temp = self.log_temp.exp().clamp(min=0.1, max=2.0).float()
        P_logits = self.P_proj(x).float().view(B, T, self.m, self.m)
        P_mat = F.softmax(P_logits / temp, dim=-1)  # exact row-stochastic [B, T, m, m]
        P_cum = _parallel_matmul_prefix_scan(P_mat)
        # Initial focus p_{-1} = e_0 -> p_t = e_0 @ P_cum[:, t] = row 0 of P_cum[:, t]!
        p_t = P_cum[:, :, 0, :]  # [B, T, m], strictly on Delta^{m-1} (sum=1, >=0)!

        # 2. Simplex-gated focused HIT vs protected MISS affine register scan!
        g = self.gate_proj(x).float()
        a_hit = torch.sigmoid(g[..., 0:1])   # [B, T, 1]
        b_hit = torch.sigmoid(g[..., 1:2])   # [B, T, 1]
        a_miss = torch.sigmoid(g[..., 2:3])  # [B, T, 1]

        # Convex per-slot contraction factor alpha_{t,a} in (0, 1); ONLY focused slot writes!
        alpha_slot = (p_t * a_hit * (1.0 - b_hit) + (1.0 - p_t) * a_miss).unsqueeze(-1)  # [B, T, m, 1]
        v_in = self.val_proj(x).float().unsqueeze(2)                                      # [B, T, 1, d_s]
        u_slot = (p_t * b_hit).unsqueeze(-1) * v_in                                       # [B, T, m, d_s]

        S_t = _parallel_affine_prefix_scan(alpha_slot, u_slot)                            # [B, T, m, d_s]

        # 3. Exact bilinear readout y_t = sum_a p_{t,a} * (S_{t,a} @ W_read[a])
        weighted_S = (p_t.unsqueeze(-1) * S_t).to(dt)  # [B, T, m, d_s]
        y = torch.einsum("btmd,mdo->bto", weighted_S, self.read_W.to(dt))
        return y


class ShiftedLogSQGate(nn.Module):
    """Exact `s = -1` Shifted-Log `aff(1)` Adaptive-Rank `(s, q)` Feature Modulation (`rank_q_gradient_descent_handoff.md §4`).

    On the unique 2D Lie-closing `s = -1` slice, the inverse metric factor is `(1 - q_t) + q_t * |x| / rms(x)`,
    smoothly interpolating additive (q=0) vs. scale-proportional multiplicative (q=1) dynamics under
    token-varying `q_t in (0, 1)` without non-closing BCH drift!
    """

    def __init__(self, d_model: int, init_q: float = 0.25) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.q_proj.weight)
        init_logit = math.log(init_q / max(1.0 - init_q, 1e-4))
        nn.init.constant_(self.q_proj.bias, init_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        q_t = torch.sigmoid(self.q_proj(x).float())  # [B, T, 1] in (0, 1)
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        # Smooth s=-1 shifted-log factor normalized to mean ~1 at unit rms
        mag = torch.sqrt((xf / rms).pow(2) + 1e-4)
        scale = (1.0 - q_t) + q_t * mag
        # Keep norm-stable by dividing by rms of scale!
        scale = scale / torch.sqrt(scale.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (xf * scale).to(dt)


class AlgebraicTriadMixer(nn.Module):
    """Unified Algebraic Sequence Mixer: KDA + Simplex Focus + (s,q) Split-GDA with Learned Intertwined Composition.

    Matches the exact `RONBlock` / `PostTransformer120UQuadBlock` mixer interface:
        forward(x, cos=..., sin=..., active_mask=..., state=...) -> (y, state)

    Uses iso-width head partitioning (`n_heads // 2` for KDA, `n_heads // 2` for Split-GDA) + a lean
    parallel `SimplexFocusBranch` so total parameter count & compute stay tightly comparable to a
    single full-width mixer while combining all three temporal memory algebras!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size_kda: int = 32,
        chunk_size_gda: int = 16,
        n_simplex_slots: int = 4,
        combine_mode: str = "algebraic",  # "additive" | "algebraic"
        use_sq_split: bool = True,
        shared_rot_plane: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % 2 == 0 and n_heads >= 2 and n_heads % 2 == 0, (
            f"AlgebraicTriadMixer requires even d_model ({d_model}) and even n_heads >= 2 ({n_heads})"
        )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_half = d_model // 2
        self.h_half = n_heads // 2
        self.combine_mode = combine_mode
        self.use_sq_split = use_sq_split

        # Input projections splitting d_model cleanly into KDA subspace & Split-GDA subspace
        self.in_kda = nn.Linear(d_model, self.d_half, bias=False)
        self.in_gda = nn.Linear(d_model, self.d_half, bias=False)

        # Branch 1: Symmetric PSD KDA (half-width!)
        self.kda = KDAMixer(self.d_half, self.h_half, chunk_size=chunk_size_kda)

        # Branch 2: OPT-9 Split-GDA + optional s=-1 (s,q) adaptive-rank gate (half-width!)
        self.gda = GDAMixer(
            self.d_half,
            self.h_half,
            chunk_size=chunk_size_gda,
            mode="split",
            shared_rot_plane=shared_rot_plane,
            dropout=dropout,
        )
        self.sq_gate = ShiftedLogSQGate(self.d_half, init_q=0.25) if use_sq_split else None

        # Lift half-width readouts back to full d_model
        self.out_kda = nn.Linear(self.d_half, d_model, bias=False)
        self.out_gda = nn.Linear(self.d_half, d_model, bias=False)

        # Branch 3: Parallel O(log T) l1-Simplex Focus Router (`LANG-44`)
        self.simplex = SimplexFocusBranch(d_model, n_slots=n_simplex_slots, slot_dim=max(d_model // 4, 32))

        if combine_mode == "algebraic":
            # Learned Algebraic Composition between clashing memory geometries (mirroring our winning FFN!):
            #   1. Canonical 8x8 Intertwiners translating KDA <-> GDA and Simplex <-> (KDA, GDA)
            self.bridge_kg = ExtendedCanonicalBridge(d_model, temporal_mode="none", include_wht=False, max_visits=1)
            self.bridge_sg = ExtendedCanonicalBridge(d_model, temporal_mode="none", include_wht=False, max_visits=1)
            self.alpha_kg = nn.Parameter(torch.tensor(0.30))
            self.alpha_sg = nn.Parameter(torch.tensor(0.30))

            #   2. Token-conditioned 3-way algebraic router (KDA, Split-GDA(s,q), Simplex-Coupled)
            self.branch_router = nn.Linear(d_model, 3, bias=False)
            nn.init.normal_(self.branch_router.weight, std=0.02)

            #   3. Construction A Phi_q hyperoperational composition + bounded bilinear cross-interaction
            self.comp_kg = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
            self.comp_sim = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
            self.bilin_gamma = nn.Parameter(torch.tensor(0.15))
        elif combine_mode == "additive":
            self.add_scales = nn.Parameter(torch.ones(3) / math.sqrt(3.0))
        else:
            raise ValueError(f"Unknown combine_mode: {combine_mode!r}")

        self.out_norm = nn.RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        dt = x.dtype

        # 1. Run all three temporal memory algebras in parallel!
        xk = self.in_kda(x)
        yk_half, _ = self.kda(xk, cos=cos, sin=sin, active_mask=active_mask, state=None)
        y_kda = self.out_kda(yk_half)

        xg = self.in_gda(x)
        if self.sq_gate is not None:
            xg = self.sq_gate(xg)
        yg_half, _ = self.gda(xg, cos=cos, sin=sin, active_mask=active_mask, state=None)
        if self.sq_gate is not None:
            yg_half = self.sq_gate(yg_half)
        y_gda = self.out_gda(yg_half)

        y_sim = self.simplex(x)

        # 2. Compose readouts via learned algebraic operation (or additive control!)
        if self.combine_mode == "additive":
            s = self.add_scales.to(dt)
            y_comb = s[0] * y_kda + s[1] * y_gda + s[2] * y_sim
        else:
            # Canonical 8x8 bridges align clashing KDA (PSD) <-> Split-GDA (SO(d)) <-> Simplex (l1) readouts!
            B_kg = self.bridge_kg.get_B_dyn(x, visit_idx=0)
            y_kg_aligned = fused_bridge8_add_rmsnorm(y_kda, y_gda, B_kg, self.alpha_kg, adjoint=False)

            B_sg = self.bridge_sg.get_B_dyn(x, visit_idx=0)
            y_sg_aligned = fused_bridge8_add_rmsnorm(y_sim, y_kg_aligned, B_sg, self.alpha_sg, adjoint=False)

            # Dynamic 3-way routing + Construction A Phi_q hyperoperational composition
            probs = F.softmax(self.branch_router(x).float(), dim=-1).to(dt)
            w = probs * math.sqrt(3.0)
            y_h = self.comp_kg(w[..., 0:1] * y_kda, w[..., 1:2] * y_kg_aligned, visit_idx=0)
            y_h = self.comp_sim(y_h, w[..., 2:3] * y_sg_aligned, visit_idx=0)

            # Simplex-gated bilinear cross-algebra interaction (strictly bounded via tanh on y_sim!)
            y_bilin = torch.tanh(F.rms_norm(y_sim, (self.d_model,))) * F.rms_norm(y_kg_aligned, (self.d_model,))
            y_comb = y_h + self.bilin_gamma.to(dt) * y_bilin

        out = self.out_proj(F.rms_norm(y_comb, (self.d_model,), self.out_norm.weight.to(y_comb.dtype)))
        return out, state

    @torch.no_grad()
    def diagnostics(self, x: torch.Tensor) -> dict:
        """Inspect learned branch routing, Simplex focus sharpness (LANG-45), (s,q) gate, and bridge scales."""
        B, T, _ = x.shape
        temp = float(self.simplex.log_temp.exp().clamp(min=0.1, max=2.0).item())
        P_logits = self.simplex.P_proj(x).float().view(B, T, self.simplex.m, self.simplex.m)
        P_mat = F.softmax(P_logits / temp, dim=-1)
        p_t = _parallel_matmul_prefix_scan(P_mat)[:, :, 0, :]
        p_max = float(p_t.max(dim=-1).values.mean().item())
        p_ent = float((-(p_t * (p_t.clamp(min=1e-8)).log()).sum(dim=-1)).mean().item())

        diag: dict = {
            "combine_mode": self.combine_mode,
            "simplex_temp": temp,
            "simplex_p_max": p_max,
            "simplex_entropy": p_ent,
        }
        if self.sq_gate is not None:
            xg = self.in_gda(x)
            q_t = torch.sigmoid(self.sq_gate.q_proj(xg).float())
            diag["sq_q_mean"] = float(q_t.mean().item())
            diag["sq_q_std"] = float(q_t.std().item())
        if self.combine_mode == "algebraic":
            probs = F.softmax(self.branch_router(x).float(), dim=-1)
            pm = probs.mean(dim=(0, 1)).tolist()
            diag["router_w_kda"] = float(pm[0])
            diag["router_w_gda"] = float(pm[1])
            diag["router_w_sim"] = float(pm[2])
            diag["alpha_kg"] = float(self.alpha_kg.item())
            diag["alpha_sg"] = float(self.alpha_sg.item())
            diag["bilin_gamma"] = float(self.bilin_gamma.item())
        else:
            diag["add_scales"] = [float(v) for v in self.add_scales.detach().cpu().tolist()]
        return diag
