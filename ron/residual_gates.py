"""Residual Gating Modules for RON (Round 22).

Provides three strictly token-local, 0.00e+00 causal, CUDA-Graph-safe residual mechanisms:
1. `SigmoidGatedResidual`:  Matched baseline Highway/GRU-style content-gated residual
                            (`h = g(h) * h + gamma[v] * delta`), lean low-rank bottleneck.
2. `PhiQHyperopResidual`:   Exact Signed Construction A (Phi_q) Hyperoperation Residual
                            continuously interpolating between standard additive residual
                            (q -> 0: h + gamma*delta) and signed multiplicative gating
                            (q -> 1: h + u*(p_+ - 1) - v*(p_- - 1)), exact identity at delta=0,
                            using ONE batched fused Triton `phi_q_inv_log` call.
3. `PhiQDepthFold`:         Cross-pass Construction A Phi_q Depth-Fold fusing checkpoint states
                            `[h_entry, h_pass0, h_pass1, ...]` across twin-half / loop boundaries.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .phi_q import phi_q, phi_q_inv_log
from .triton_res_kernel import fused_phiq_hyperop_res, fused_phiq_hyperop_res_logits

_LN2 = math.log(2.0)


class SigmoidGatedResidual(nn.Module):
    """Lean content-gated Highway/GRU-style residual control baseline.

    Computes:
        g = sigmoid(W_up(silu(W_down(rms_norm(h)))) + bias[v])
        h_new = g * h + gamma[v] * delta

    Initialized with bias = +3.0 (g ~= 0.953) so step 0 starts near exact identity
    while giving every token & channel a learnable forget/retention gate on `h`.
    """

    def __init__(
        self,
        d_model: int,
        max_visits: int = 1,
        init_gamma: float = 1.0,
        pass2_init: float = 1.0,
        gate_rank: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_visits = max_visits
        r = min(gate_rank, d_model)
        self.w_down = nn.Linear(d_model, r, bias=False)
        self.w_up = nn.Linear(r, d_model, bias=False)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_up.weight)
        self.gate_bias = nn.Parameter(torch.full((max_visits, d_model), 3.0))

        init_g = torch.full((max_visits, 1, 1), init_gamma)
        if max_visits > 1 and pass2_init != 1.0:
            init_g[1:].fill_(init_gamma * pass2_init)
        self.gamma = nn.Parameter(init_g)

    def forward(self, h: torch.Tensor, delta: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        h_n = F.rms_norm(h, (self.d_model,))
        g_logits = self.w_up(F.silu(self.w_down(h_n))) + self.gate_bias[v]
        g = torch.sigmoid(g_logits).to(h.dtype)
        return g * h + self.gamma[v].to(delta.dtype) * delta


class PhiQHyperopResidual(nn.Module):
    """Exact Signed Construction A (Phi_q) Hyperoperation Residual.

    Decomposes signed hidden state `h` identically via `u - v == h`:
        u = softplus(h) + eps,      v = softplus(-h) + eps
    and centers positive update factors at 1 (`p_+ - p_- == gamma * delta`, strictly > 0.306):
        p_+ = 1 + softplus(gamma * delta) - ln(2)
        p_- = 1 + softplus(-gamma * delta) - ln(2)
    then applies the exact zero-centered Construction A deformed sum `a (+)_q b = Phi_q^{-1}(Phi_q(a) + Phi_q(b))`:
        h_new = h + [(u (+)_q p_+ - u (+)_q 1) - (v (+)_q p_- - v (+)_q 1)]

    Exact mathematical properties:
      - At delta = 0 (any q in (0,1)):  h_new == h identically (0.00e+00 distortion).
      - As q -> 0:                      h_new -> h + gamma * delta (standard additive residual).
      - As q -> 1:                      h_new -> h + u*(p_+ - 1) - v*(p_- - 1) (signed multiplicative gating).
      - Learned per-(visit, channel) q in (0.03, 0.97) + optional lean token-dynamic q shift.
      - Runs all 4 Phi_q^{-1} solves in ONE batched fused Triton kernel call (CUDA-Graph safe).
    """

    def __init__(
        self,
        d_model: int,
        max_visits: int = 1,
        init_gamma: float = 1.0,
        pass2_init: float = 1.0,
        init_q: float = 0.25,
        dynamic_q: bool = True,
        gate_rank: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_visits = max_visits
        self.dynamic_q = dynamic_q

        # Map init_q in (0.03, 0.97) to raw logit
        p0 = max(1e-3, min(1.0 - 1e-3, (init_q - 0.03) / 0.94))
        logit0 = math.log(p0 / (1.0 - p0))
        self.q_logits = nn.Parameter(torch.full((max_visits, d_model), logit0))

        if dynamic_q:
            r = min(gate_rank, d_model)
            self.q_down = nn.Linear(d_model, r, bias=False)
            self.q_up = nn.Linear(r, d_model, bias=False)
            nn.init.normal_(self.q_down.weight, std=0.02)
            nn.init.zeros_(self.q_up.weight)
        else:
            self.q_down = None
            self.q_up = None

        init_g = torch.full((max_visits, 1, 1), init_gamma)
        if max_visits > 1 and pass2_init != 1.0:
            init_g[1:].fill_(init_gamma * pass2_init)
        self.gamma = nn.Parameter(init_g)

    def expand_visits(self, new_max_visits: int, new_gamma_init: float = 0.0) -> None:
        """Zero-shock visit expansion (e.g. R=2 -> R=4): preserves visits 0..old-1 verbatim
        and initializes new visits with `gamma=new_gamma_init` (0.0 -> exact identity at step 0!)."""
        old_mv = self.max_visits
        if new_max_visits <= old_mv:
            return
        dev, dt_g, dt_q = self.gamma.device, self.gamma.dtype, self.q_logits.dtype
        new_g = torch.full((new_max_visits, 1, 1), new_gamma_init, device=dev, dtype=dt_g)
        new_g[:old_mv].copy_(self.gamma.data)
        new_q = self.q_logits.data[-1:].expand(new_max_visits, self.d_model).clone().to(device=dev, dtype=dt_q)
        new_q[:old_mv].copy_(self.q_logits.data)
        self.gamma = nn.Parameter(new_g, requires_grad=self.gamma.requires_grad)
        self.q_logits = nn.Parameter(new_q, requires_grad=self.q_logits.requires_grad)
        self.max_visits = new_max_visits

    def forward(
        self,
        h: torch.Tensor,
        delta: torch.Tensor,
        visit_idx: int = 0,
        delta_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        if self.q_down is not None:
            h_n = F.rms_norm(h, (self.d_model,))
            q_dyn = self.q_up(F.silu(self.q_down(h_n)))
            return fused_phiq_hyperop_res_logits(
                h, delta, self.q_logits[v], q_dyn, self.gamma[v], log_carrier=True, delta_scale=delta_scale
            )
        d_eff = delta if delta_scale is None else delta * delta_scale.unsqueeze(-1)
        q = torch.sigmoid(self.q_logits[v].float()) * 0.94 + 0.03  # strictly in (0.03, 0.97)
        return fused_phiq_hyperop_res(h, d_eff, q, self.gamma[v], log_carrier=True)


class PhiQDepthFold(nn.Module):
    """Construction A Phi_q Depth-Fold across loop pass checkpoints [h_0, h_1, ..., h_K].

    Analogous to `LocalHorizonCombiner`'s temporal Phi_q fold, but folding across
    depth / loop-pass checkpoints (e.g. `[h_entry, h_pass0, h_pass1]` at the end of
    each twin half). Initialized at exact identity (`out == h_last`) so pass-2
    depth folding starts smoothly without perturbing step 0.
    """

    def __init__(self, d_model: int, n_states: int = 3, init_q: float = 0.50) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_states = n_states
        # Softmax weights over depth checkpoints; bias strongly toward latest state at init
        init_w = torch.zeros(n_states, d_model)
        init_w[-1].fill_(3.0)
        self.depth_logits = nn.Parameter(init_w)
        p0 = max(1e-3, min(1.0 - 1e-3, (init_q - 0.03) / 0.94))
        self.q_logits = nn.Parameter(torch.full((d_model,), math.log(p0 / (1.0 - p0))))
        # Zero-init residual blend alpha -> exact identity h_last at step 0!
        self.alpha = nn.Parameter(torch.zeros(d_model))

    def forward(self, states: List[torch.Tensor]) -> torch.Tensor:
        assert len(states) == self.n_states, f"Expected {self.n_states} states, got {len(states)}"
        h_last = states[-1]
        orig_dtype = h_last.dtype

        st = torch.stack([s.float() for s in states], dim=0)  # [K, B, T, D]
        w = F.softmax(self.depth_logits.float(), dim=0)[:, None, None, :]  # [K, 1, 1, D]
        q = (torch.sigmoid(self.q_logits.float()) * 0.94 + 0.03)[None, None, None, :]  # [1, 1, 1, D]

        # Signed exact decomposition folded under Phi_q mean:
        #   fold_+(st) = Phi_q^{-1}( sum_k w_k Phi_q(softplus(st_k) + eps) )
        #   fold_-(st) = Phi_q^{-1}( sum_k w_k Phi_q(softplus(-st_k) + eps) )
        #   folded = fold_+ - fold_-  (reduces to weighted linear mean at q->0, weighted geometric mean at q->1!)
        u = F.softplus(st) + 0.05
        vv = F.softplus(-st) + 0.05
        z_u = (w * phi_q(u, q)).sum(dim=0)
        z_v = (w * phi_q(vv, q)).sum(dim=0)

        z_both = torch.stack([z_u, z_v], dim=0)
        q_both = q.squeeze(0).expand_as(z_u).unsqueeze(0).expand_as(z_both)
        inv_both = phi_q_inv_log(z_both, q_both)
        folded = inv_both[0] - inv_both[1]

        out = h_last.float() + self.alpha.float() * (folded - h_last.float())
        return out.to(orig_dtype)
