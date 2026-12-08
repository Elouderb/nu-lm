"""Compression-Driven Attention Modules (Round 38A):
  1. `WeylCompressedGQAMixer`   : Replaces BF16 q/k/v/o with 0.198-BPW Weyl N=4, K=8 ternary linear (80x smaller weights!)
  2. `WeylMLAGQAMixer`          : Compresses KV into a single tiny latent c_t (4x smaller KV cache than GQA!)
                                  expanded via 0.198-BPW Weyl N=4, K=8 ternary up-projections!
  3. `PrototypeTrajectoryCSA`   : Video-compression analog on MultiResSlidingConvCSA coarse s=8,16 pyramid:
                                  encodes coarse KV blocks as reusable prototypes x N=4 Weyl trajectories + gated residual!
  4. `WeylCompressedMultiResCSA`: Replaces BF16 q/k/v/o in MultiResSlidingConvCSA with 0.198-BPW Weyl N=4, K=8!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heisenberg import StructuredTernaryLinear, build_basis_matrices
from .mixers import BlockState, apply_rope


class WeylCompressedGQAMixer(nn.Module):
    """GQA with 0.198-BPW Weyl N=4, K=8 ternary q/k/v/o projections (80x weight compression!)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        N: int = 4,
        K: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = StructuredTernaryLinear(d_model, d_model, N=N, K=K, kind="weyl")
        self.k_proj = StructuredTernaryLinear(d_model, kv_dim, N=N, K=K, kind="weyl")
        self.v_proj = StructuredTernaryLinear(d_model, kv_dim, N=N, K=K, kind="weyl")
        self.o_proj = StructuredTernaryLinear(d_model, d_model, N=N, K=K, kind="weyl")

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
        rep = H // Hkv
        k_g = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_g = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        out = F.scaled_dot_product_attention(q, k_g, v_g, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D)), BlockState()


class WeylMLAGQAMixer(nn.Module):
    """Weyl-Compressed Multi-Head Latent Attention (Weyl-MLA):
    Compresses each token's K and V into ONE shared latent c_t of dim `kv_latent_dim` (4x smaller KV cache
    than GQA!), then expands K and V via 0.198-BPW Weyl N=4, K=8 ternary up-projections!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        kv_latent_dim: Optional[int] = None,
        N: int = 4,
        K: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        kv_dim = self.n_kv_heads * self.head_dim
        # Default latent dim = kv_dim // 2 (stores 1 latent instead of K+V -> 4x smaller KV cache!)
        self.kv_latent_dim = kv_latent_dim if kv_latent_dim is not None else max(2 * N, (kv_dim // 2 // (2 * N)) * (2 * N))

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        # Single tiny shared KV bottleneck (this is ALL that gets cached at inference!)
        self.kv_down = nn.Linear(d_model, self.kv_latent_dim, bias=False)
        # Ultra-compact 0.198-BPW Weyl N=4 up-projections from shared latent -> K, V
        self.k_up = StructuredTernaryLinear(self.kv_latent_dim, kv_dim, N=N, K=K, kind="weyl")
        self.v_up = StructuredTernaryLinear(self.kv_latent_dim, kv_dim, N=N, K=K, kind="weyl")
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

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
        c_kv = F.rms_norm(self.kv_down(x), (self.kv_latent_dim,))
        k = self.k_up(c_kv).view(B, T, Hkv, hd).transpose(1, 2)
        v = self.v_up(c_kv).view(B, T, Hkv, hd).transpose(1, 2)
        if cos is not None and sin is not None:
            q, k = apply_rope(q, k, cos, sin)
        rep = H // Hkv
        k_g = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_g = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        out = F.scaled_dot_product_attention(q, k_g, v_g, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D)), BlockState()


class _WeylPrototypeCodec(nn.Module):
    """Encodes coarse KV summary blocks via M reusable prototypes x K N=4 Weyl trajectories + gated residual!

    Video-compression analog: h_block ~ sum_{m, j} c_{m, j} (W_j psi_m) + alpha * eps
    """

    def __init__(self, kv_dim: int, n_protos: int = 16, N: int = 4, K: int = 4) -> None:
        super().__init__()
        self.kv_dim = kv_dim
        self.n_protos = n_protos
        self.blk = 2 * N
        self.K = K
        assert kv_dim % self.blk == 0
        # Learned prototype bank [M, kv_dim]
        self.protos = nn.Parameter(torch.randn(n_protos, kv_dim) * (1.0 / math.sqrt(kv_dim)))
        # K=4 diverse N=4 Weyl operators: {(0,0), (1,0), (0,1), (1,1)}
        full8 = build_basis_matrices(N, 8, kind="weyl", dtype=torch.float32)
        self.register_buffer("w_mats", full8[[0, 1, 4, 6][:K]])  # [K, 8, 8]
        self.temp = nn.Parameter(torch.tensor(4.0))
        # Gated residual strength (initialized moderate so gradient flows cleanly!)
        self.res_gate = nn.Parameter(torch.tensor(0.5))
        self.last_recon_r2: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, n_blk, kv_dim] -> prototype-trajectory reconstruction + gated residual."""
        B, Nb, D = x.shape
        g = D // self.blk
        # Build transformed dictionary U: [M, K, D] = W_j @ psi_m
        pr = self.protos.to(x.dtype).reshape(self.n_protos, g, self.blk)
        # [M, g, blk] x [K, blk, blk]^T -> [M, K, g, blk] -> [M*K, D]
        U = torch.einsum("mgb,kcb->mkgc", pr, self.w_mats.to(x.dtype)).reshape(self.n_protos * self.K, D)
        U_n = F.normalize(U.float(), dim=-1, eps=1e-6)
        x_n = F.normalize(x.float(), dim=-1, eps=1e-6)
        # Soft trajectory matching weights [B, Nb, M*K]
        logits = torch.matmul(x_n, U_n.T) * self.temp.float().clamp(0.5, 20.0)
        weights = F.softmax(logits, dim=-1)
        # Optimal scale-matched prototype reconstruction
        x_hat_dir = torch.matmul(weights, U_n)  # [B, Nb, D]
        x_norm = x.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        x_hat = (x_hat_dir * x_norm).to(x.dtype)
        eps = x - x_hat
        if not self.training:
            with torch.no_grad():
                r2 = 1.0 - (eps.float().pow(2).sum() / x.float().pow(2).sum().clamp(min=1e-12)).item()
                self.last_recon_r2 = round(r2, 4)
        return x_hat + torch.sigmoid(self.res_gate).to(x.dtype) * eps


class PrototypeTrajectoryCSA(nn.Module):
    """MultiResSlidingConvCSA with Prototype+Weyl-Trajectory Coarse Pyramid OR 0.198-BPW Weyl Projections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        local_w: int = 16,
        strides: Tuple[int, ...] = (8, 16),
        use_proto_coarse: bool = True,
        weyl_projs: bool = False,
        N: int = 4,
        K: int = 8,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = d_model // n_heads
        self.local_w = local_w
        self.strides = strides
        self.use_proto_coarse = use_proto_coarse
        kv_dim = self.n_kv_heads * self.head_dim

        if weyl_projs:
            self.q_proj = StructuredTernaryLinear(d_model, d_model, N=N, K=K, kind="weyl")
            self.k_proj = StructuredTernaryLinear(d_model, kv_dim, N=N, K=K, kind="weyl")
            self.v_proj = StructuredTernaryLinear(d_model, kv_dim, N=N, K=K, kind="weyl")
            self.out_proj = StructuredTernaryLinear(d_model, d_model, N=N, K=K, kind="weyl")
        else:
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
            self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.k_fine2 = nn.Conv1d(kv_dim, kv_dim, kernel_size=2, groups=kv_dim, bias=False)
        self.k_fine4 = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, bias=False)
        self.v_fine2 = nn.Conv1d(kv_dim, kv_dim, kernel_size=2, groups=kv_dim, bias=False)
        self.v_fine4 = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, bias=False)
        for c in (self.k_fine2, self.k_fine4, self.v_fine2, self.v_fine4):
            nn.init.zeros_(c.weight)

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

        if use_proto_coarse:
            self.k_codec = _WeylPrototypeCodec(kv_dim, n_protos=16, N=4, K=4)
            self.v_codec = _WeylPrototypeCodec(kv_dim, n_protos=16, N=4, K=4)
        else:
            self.k_codec = self.v_codec = None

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
        kt, vt = k_raw.transpose(1, 2), v_raw.transpose(1, 2)
        k_fine = k_raw + self.k_fine2(F.pad(kt, (1, 0))).transpose(1, 2) + self.k_fine4(F.pad(kt, (3, 0))).transpose(1, 2)
        v_fine = v_raw + self.v_fine2(F.pad(vt, (1, 0))).transpose(1, 2) + self.v_fine4(F.pad(vt, (3, 0))).transpose(1, 2)

        k_f = k_fine.view(B, T, Hkv, hd).transpose(1, 2)
        v_f = v_fine.view(B, T, Hkv, hd).transpose(1, 2)
        if cos is not None and sin is not None:
            q, k_f = apply_rope(q, k_f, cos, sin)

        k_f_g = k_f.repeat_interleave(rep, dim=1) if rep > 1 else k_f
        v_f_g = v_f.repeat_interleave(rep, dim=1) if rep > 1 else v_f

        pos = torch.arange(T, device=x.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        loc_mask = (diff >= 0) & (diff < self.local_w)
        loc_logits = (torch.matmul(q, k_f_g.transpose(-1, -2)) * inv_s).masked_fill(~loc_mask, float("-inf"))

        all_logits = [loc_logits]
        all_vs = [v_f_g]
        for idx, (kc, vc, s) in enumerate(zip(self.k_coarse, self.v_coarse, self.strides)):
            n_blk = T // s
            if n_blk == 0:
                continue
            k_c_flat = kc(kt[:, :, : n_blk * s]).transpose(1, 2)  # [B, n_blk, kv_dim]
            v_c_flat = vc(vt[:, :, : n_blk * s]).transpose(1, 2)
            if self.k_codec is not None and self.v_codec is not None:
                k_c_flat = self.k_codec(k_c_flat)
                v_c_flat = self.v_codec(v_c_flat)
            k_c = k_c_flat.view(B, n_blk, Hkv, hd).transpose(1, 2)
            v_c = v_c_flat.view(B, n_blk, Hkv, hd).transpose(1, 2)
            if rep > 1:
                k_c = k_c.repeat_interleave(rep, dim=1)
                v_c = v_c.repeat_interleave(rep, dim=1)
            blk_ends = (torch.arange(n_blk, device=x.device) + 1) * s - 1
            c_mask = pos.unsqueeze(1) >= blk_ends.unsqueeze(0)
            c_logits = (torch.matmul(q, k_c.transpose(-1, -2)) * inv_s + self.scale_bias[idx].to(q.dtype)).masked_fill(~c_mask, float("-inf"))
            all_logits.append(c_logits)
            all_vs.append(v_c)

        attn = F.softmax(torch.cat(all_logits, dim=-1).float(), dim=-1).to(q.dtype)
        out = torch.zeros_like(q)
        offset = 0
        for lg, vv in zip(all_logits, all_vs):
            w = lg.shape[-1]
            out = out + torch.matmul(attn[..., offset : offset + w], vv)
            offset += w

        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D)), BlockState()
