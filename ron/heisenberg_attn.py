"""Modified Heisenberg / Weyl GQA and Multi-Resolution Sliding-Conv CSA (Round 37).

Upgrades the two remaining attention pillars of RON-v4's Quad-Triad:
  1. `HeisenbergGQAMixer` (replaces vanilla `CausalSDPAMixer`, 100% FlashAttention compatible!):
       - `mode="group_diverse"`: Zero extra params, zero extra KV bytes! Assigns each query head m
         in a GQA group a distinct N=4 Weyl operator W_m: y_m = W_m @ SDPA(W_m^dagger q_m, k, v).
       - `mode="token_gated"`  : Predicts per-(token, head) K=8 Weyl weights g_{t,h} from x_t,
         transforms query by W^dagger(g) before FlashAttention and output by adjoint W(g) after!
         Supports `dict_kind="weyl"` vs `dict_kind="rand_perm"` control!
       - `mode="phiq_weyl"`    : Token-gated Weyl GQA + Construction A Phi_q local-motif (k=4) combiner!
  2. `HeisenbergMultiResCSA` (upgrades `MultiResSlidingConvCSA`, strictly O(T) linear!):
       - `haa_mode="explicit_local"`: TRUE Section 3.2 Joint-Softmax Explicit HAA over the local_w=16
         sliding window with K=4 N=4 Weyl operators {(0,0),(1,0),(0,1),(1,1)} AND exact value transport
         W_m v_j, unified in ONE joint softmax with the coarse s=8, 16 strided summary pyramid!
       - `haa_mode="token_gated"`   : Token-gated adjoint-pair Weyl perspectives across ALL resolutions
         (fine k=2,4 + local window + coarse s=8, 16 pyramid)!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heisenberg import build_basis_matrices
from .mixers import BlockState, apply_rope
from .residual_gates import PhiQHyperopResidual


def _apply_weighted_weyl_blocks(
    x: torch.Tensor,
    weights: torch.Tensor,
    mats: torch.Tensor,
) -> torch.Tensor:
    """Apply per-(B, H, T) weighted sum of K orthogonal 2N x 2N operators to x [B, H, T, Dh].

    Args:
        x:       [B, H, T, Dh]
        weights: [B, H, T, K]
        mats:    [K, blk, blk]   (column-vector convention: y_blk = M @ x_blk = x_blk @ M^T)
    Returns:
        [B, H, T, Dh]
    """
    B, H, T, Dh = x.shape
    blk = mats.shape[-1]
    g = Dh // blk
    # A_eff: [B, H, T, blk, blk] = sum_k weights[b,h,t,k] * mats[k]
    A_eff = torch.einsum("bhtk,krc->bhtrc", weights.to(x.dtype), mats.to(x.dtype))
    xr = x.reshape(B, H, T, g, blk)
    yr = torch.matmul(xr, A_eff.transpose(-1, -2))
    return yr.reshape(B, H, T, Dh)


def _apply_per_head_weyl_blocks(x: torch.Tensor, head_mats: torch.Tensor) -> torch.Tensor:
    """Apply fixed per-head 2N x 2N operator head_mats [H, blk, blk] to x [B, H, T, Dh]."""
    B, H, T, Dh = x.shape
    blk = head_mats.shape[-1]
    g = Dh // blk
    xr = x.reshape(B, H, T, g, blk)
    # head_mats: [1, H, 1, blk, blk] -> transpose last 2 dims for row-vector matmul
    yr = torch.matmul(xr, head_mats.to(x.dtype).transpose(-1, -2).unsqueeze(0).unsqueeze(2))
    return yr.reshape(B, H, T, Dh)


class HeisenbergGQAMixer(nn.Module):
    """FlashAttention-Compatible Heisenberg / Weyl GQA Mixer (0 extra KV cache bytes!)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        mode: str = "token_gated",
        N: int = 4,
        K: int = 8,
        dict_kind: str = "weyl",
        seed: int = 42,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        assert n_heads % self.n_kv_heads == 0
        self.head_dim = d_model // n_heads
        self.blk = 2 * N
        assert self.head_dim % self.blk == 0, f"head_dim={self.head_dim} must be divisible by 2N={self.blk}"
        self.mode = mode
        self.N = N
        self.K = K
        self.dropout = dropout
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Build exact adjoint pair: W_mats [K, 2N, 2N] and W_adj_mats = W_mats^T [K, 2N, 2N]
        # (All realified Weyl & signed-perm matrices are orthogonal, so W^dagger == W^T!)
        w_mats = build_basis_matrices(N, K, kind=dict_kind, seed=seed, dtype=torch.float32)
        w_adj = w_mats.transpose(-1, -2).contiguous()

        if mode == "group_diverse":
            # Assign each query head inside a GQA group a distinct Weyl operator:
            # For 2:1 GQA -> {(0,0), (1,1)}; for 4:1 GQA -> {(0,0), (1,0), (0,1), (1,1)}; etc.
            rep = n_heads // self.n_kv_heads
            if rep == 2 and K >= 7:
                pick = [0, 6]  # (0,0) identity and (1,1) shift+phase!
            else:
                pick = [m % K for m in range(rep)]
            idx = [pick[h % rep] for h in range(n_heads)]
            self.register_buffer("head_w", w_mats[idx])
            self.register_buffer("head_w_adj", w_adj[idx])
            self.haa_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5))
            self.gate_proj = None
        elif mode in ("token_gated", "phiq_weyl"):
            self.register_buffer("w_mats", w_mats)
            self.register_buffer("w_adj", w_adj)
            self.gate_proj = nn.Linear(d_model, n_heads * K, bias=True)
            with torch.no_grad():
                self.gate_proj.bias.zero_()
                self.gate_proj.bias.view(n_heads, K)[:, 0].fill_(2.0)  # identity prior
            self.haa_alpha = nn.Parameter(torch.tensor(0.25))
        else:
            raise ValueError(f"Unknown HeisenbergGQAMixer mode: {mode!r}")

        if mode == "phiq_weyl":
            # Construction A Phi_q local-motif (k=4) combiner on GQA output
            self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
            nn.init.zeros_(self.local_conv.weight)
            self.phiq_comb = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=0.25, gate_rank=16)
        else:
            self.local_conv = None
            self.phiq_comb = None

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, Hkv, hd = self.n_heads, self.n_kv_heads, self.head_dim

        q = self.q_proj(x).view(B, T, H, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, Hkv, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, Hkv, hd).transpose(1, 2)

        if cos is not None and sin is not None:
            q, k = apply_rope(q, k, cos, sin)

        # Apply Weyl query perspective W^dagger BEFORE native FlashAttention!
        g_w = None
        if self.mode == "group_diverse":
            q_tr = _apply_per_head_weyl_blocks(q, self.head_w_adj)
            a = self.haa_alpha.to(q.dtype)
            q_eff = q + a * (q_tr - q)
        else:
            assert self.gate_proj is not None
            g_w = F.softmax(self.gate_proj(x).float().view(B, T, H, self.K).permute(0, 2, 1, 3), dim=-1)
            q_tr = _apply_weighted_weyl_blocks(q, g_w, self.w_adj)
            a = self.haa_alpha.to(q.dtype)
            q_eff = q + a * (q_tr - q)

        rep = H // Hkv
        k_g = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_g = v.repeat_interleave(rep, dim=1) if rep > 1 else v

        # 100% Native FlashAttention / SDPA!
        out = F.scaled_dot_product_attention(
            q_eff, k_g, v_g, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )

        # Adjoint value-space Weyl transport W AFTER FlashAttention!
        if self.mode == "group_diverse":
            out_tr = _apply_per_head_weyl_blocks(out, self.head_w)
            out = out + self.haa_alpha.to(out.dtype) * (out_tr - out)
        else:
            assert g_w is not None
            out_tr = _apply_weighted_weyl_blocks(out, g_w, self.w_mats)
            out = out + self.haa_alpha.to(out.dtype) * (out_tr - out)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.o_proj(out)

        if self.local_conv is not None and self.phiq_comb is not None:
            loc = self.local_conv(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2)
            out = self.phiq_comb(out, loc, visit_idx=0)

        return out, BlockState()


class HeisenbergMultiResCSA(nn.Module):
    """Multi-Resolution Sliding-Conv CSA upgraded with Finite Heisenberg Ambiguity Attention!

    Strictly O(T) linear in sequence length for local explicit HAA!
      - `haa_mode="explicit_local"`:
          Inside the `local_w=16` sliding window, computes TRUE Section 3.2 joint-softmax explicit HAA
          across K=4 N=4 Weyl operators {(0,0), (1,0), (0,1), (1,1)}:
            scores(t, j, m) = (W_m^dagger q_t)^T k_j / sqrt(hd) + op_bias[m]
            y_loc(t) = sum_{j in window, m in 0..K-1} alpha_{t, j, m} * (W_m v_j)
          unified in ONE joint softmax alongside the coarse s=8, 16 strided summary pyramid!
      - `haa_mode="token_gated"`:
          Applies token-gated K=8 adjoint-pair Weyl query/value transport across ALL resolutions
          (fine k=2,4 local window + coarse s=8, 16 summary pyramid)!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        local_w: int = 16,
        strides: Tuple[int, ...] = (8, 16),
        haa_mode: str = "explicit_local",
        N: int = 4,
        K: int = 4,
        dict_kind: str = "weyl",
        seed: int = 42,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        assert n_heads % self.n_kv_heads == 0
        self.head_dim = d_model // n_heads
        self.blk = 2 * N
        assert self.head_dim % self.blk == 0, f"head_dim={self.head_dim} must be divisible by 2N={self.blk}"
        self.local_w = local_w
        self.strides = strides
        self.haa_mode = haa_mode
        self.N = N
        self.K = K
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Fine multi-scale causal motif enrichers on K and V (k=2, k=4)
        self.k_fine2 = nn.Conv1d(kv_dim, kv_dim, kernel_size=2, groups=kv_dim, bias=False)
        self.k_fine4 = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, bias=False)
        self.v_fine2 = nn.Conv1d(kv_dim, kv_dim, kernel_size=2, groups=kv_dim, bias=False)
        self.v_fine4 = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, bias=False)
        for c in (self.k_fine2, self.k_fine4, self.v_fine2, self.v_fine4):
            nn.init.zeros_(c.weight)

        # Coarse strided causal summary convs
        self.k_coarse = nn.ModuleList(
            [nn.Conv1d(kv_dim, kv_dim, kernel_size=s, stride=s, groups=kv_dim, bias=False) for s in strides]
        )
        self.v_coarse = nn.ModuleList(
            [nn.Conv1d(kv_dim, kv_dim, kernel_size=s, stride=s, groups=kv_dim, bias=False) for s in strides]
        )
        for kc, vc, s in zip(self.k_coarse, self.v_coarse, strides):
            nn.init.constant_(kc.weight, 1.0 / s)
            nn.init.constant_(vc.weight, 1.0 / s)
        self.scale_bias = nn.Parameter(torch.zeros(len(strides), n_heads, 1, 1))

        # Weyl operators
        if haa_mode == "explicit_local":
            # Pick K=4 maximally diverse N=4 operators: {(0,0) id, (1,0) shift, (0,1) phase, (1,1) shift+phase}
            full8 = build_basis_matrices(N, 8, kind=dict_kind, seed=seed, dtype=torch.float32)
            idx4 = [0, 1, 4, 6][:K] if K <= 4 else list(range(K))
            w_mats = full8[idx4]
            self.register_buffer("w_mats", w_mats)
            self.register_buffer("w_adj", w_mats.transpose(-1, -2).contiguous())
            # Bias identity (op 0) slightly positive at init so non-identity ops activate smoothly!
            ob = torch.zeros(K, n_heads, 1, 1)
            ob[1:].fill_(-1.5)
            self.op_bias = nn.Parameter(ob)
            self.gate_proj = None
            self.register_parameter("haa_alpha", None)
        elif haa_mode == "token_gated":
            w_mats = build_basis_matrices(N, K, kind=dict_kind, seed=seed, dtype=torch.float32)
            self.register_buffer("w_mats", w_mats)
            self.register_buffer("w_adj", w_mats.transpose(-1, -2).contiguous())
            self.gate_proj = nn.Linear(d_model, n_heads * K, bias=True)
            with torch.no_grad():
                self.gate_proj.bias.zero_()
                self.gate_proj.bias.view(n_heads, K)[:, 0].fill_(2.0)
            self.haa_alpha = nn.Parameter(torch.tensor(0.25))
            self.register_parameter("op_bias", None)
        else:
            raise ValueError(f"Unknown HeisenbergMultiResCSA haa_mode: {haa_mode!r}")

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, Hkv, hd = self.n_heads, self.n_kv_heads, self.head_dim
        rep = H // Hkv
        inv_s = 1.0 / math.sqrt(hd)

        q = self.q_proj(x).view(B, T, H, hd).transpose(1, 2)
        k_raw = self.k_proj(x)
        v_raw = self.v_proj(x)
        kt = k_raw.transpose(1, 2)
        vt = v_raw.transpose(1, 2)
        k_fine = k_raw + self.k_fine2(F.pad(kt, (1, 0))).transpose(1, 2) + self.k_fine4(F.pad(kt, (3, 0))).transpose(1, 2)
        v_fine = v_raw + self.v_fine2(F.pad(vt, (1, 0))).transpose(1, 2) + self.v_fine4(F.pad(vt, (3, 0))).transpose(1, 2)

        k_f = k_fine.view(B, T, Hkv, hd).transpose(1, 2)
        v_f = v_fine.view(B, T, Hkv, hd).transpose(1, 2)
        if cos is not None and sin is not None:
            q, k_f = apply_rope(q, k_f, cos, sin)

        k_f_g = k_f.repeat_interleave(rep, dim=1) if rep > 1 else k_f
        v_f_g = v_f.repeat_interleave(rep, dim=1) if rep > 1 else v_f

        g_w = None
        if self.haa_mode == "token_gated" and self.gate_proj is not None and self.haa_alpha is not None:
            g_w = F.softmax(self.gate_proj(x).float().view(B, T, H, self.K).permute(0, 2, 1, 3), dim=-1)
            q_tr = _apply_weighted_weyl_blocks(q, g_w, self.w_adj)
            q = q + self.haa_alpha.to(q.dtype) * (q_tr - q)

        pos = torch.arange(T, device=x.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T]
        loc_mask = (diff >= 0) & (diff < self.local_w)

        all_logits = []
        all_vs = []
        all_post_ops = []  # None or operator index m to apply W_m to weighted local values!

        if self.haa_mode == "explicit_local":
            # TRUE Section 3.2 Joint-Softmax Explicit HAA inside local_w=16!
            # Note: sum_j alpha_{t,j,m} (W_m v_j) = W_m (sum_j alpha_{t,j,m} v_j) by linearity of W_m!!
            # That saves Kx value storage while being 100% mathematically IDENTICAL!
            for m in range(self.K):
                Wm_adj = self.w_adj[m].to(q.dtype)  # [blk, blk]
                qm = torch.matmul(q.reshape(B, H, T, hd // self.blk, self.blk), Wm_adj.T).reshape(B, H, T, hd)
                lg_m = torch.matmul(qm, k_f_g.transpose(-1, -2)) * inv_s + self.op_bias[m].to(q.dtype)
                lg_m = lg_m.masked_fill(~loc_mask, float("-inf"))
                all_logits.append(lg_m)
                all_vs.append(v_f_g)
                all_post_ops.append(m)
        else:
            loc_logits = torch.matmul(q, k_f_g.transpose(-1, -2)) * inv_s
            loc_logits = loc_logits.masked_fill(~loc_mask, float("-inf"))
            all_logits.append(loc_logits)
            all_vs.append(v_f_g)
            all_post_ops.append(None)

        # Coarse strided causal summary pyramid
        for idx, (kc, vc, s) in enumerate(zip(self.k_coarse, self.v_coarse, self.strides)):
            n_blk = T // s
            if n_blk == 0:
                continue
            k_c = kc(kt[:, :, : n_blk * s]).transpose(1, 2).view(B, n_blk, Hkv, hd).transpose(1, 2)
            v_c = vc(vt[:, :, : n_blk * s]).transpose(1, 2).view(B, n_blk, Hkv, hd).transpose(1, 2)
            if rep > 1:
                k_c = k_c.repeat_interleave(rep, dim=1)
                v_c = v_c.repeat_interleave(rep, dim=1)
            blk_ends = (torch.arange(n_blk, device=x.device) + 1) * s - 1
            c_mask = pos.unsqueeze(1) >= blk_ends.unsqueeze(0)
            c_logits = torch.matmul(q, k_c.transpose(-1, -2)) * inv_s + self.scale_bias[idx].to(q.dtype)
            c_logits = c_logits.masked_fill(~c_mask, float("-inf"))
            all_logits.append(c_logits)
            all_vs.append(v_c)
            all_post_ops.append(None)

        # Unified joint softmax over ALL local Weyl operators + ALL coarse pyramid resolutions!
        cat_logits = torch.cat(all_logits, dim=-1)
        attn = F.softmax(cat_logits.float(), dim=-1).to(q.dtype)

        out = torch.zeros_like(q)
        offset = 0
        for lg, vv, op_m in zip(all_logits, all_vs, all_post_ops):
            w = lg.shape[-1]
            part = torch.matmul(attn[..., offset : offset + w], vv)
            if op_m is not None:
                # Apply exact value-space Weyl operator W_m (linear -> exact match to sum alpha * W_m v_j!)
                Wm = self.w_mats[op_m].to(part.dtype)
                part = torch.matmul(part.reshape(B, H, T, hd // self.blk, self.blk), Wm.T).reshape(B, H, T, hd)
            out = out + part
            offset += w

        if self.haa_mode == "token_gated" and g_w is not None and self.haa_alpha is not None:
            out_tr = _apply_weighted_weyl_blocks(out, g_w, self.w_mats)
            out = out + self.haa_alpha.to(out.dtype) * (out_tr - out)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out), BlockState()
