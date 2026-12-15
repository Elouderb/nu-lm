"""Deterministic Tensorized / Multi-Hash Engram Knowledge Tables.

Offloads high-entropy static/factual n-gram memory out of compressed MLP layers
into O(1) deterministic lookup tables with context-dependent gating.

Supports two storage modes:
1. Multi-hash sub-tables (`tensorized=False`): K independent hashed embedding
   tables over 2-gram and 3-gram token windows (DeepSeek Engram style).
2. Tensorized CP/product-key sub-tables (`tensorized=True`): each logical
   table of size M^2 is represented as the Hadamard product of two small
   factor tables of size M (`E_a[h % M] * E_b[(h // M) % M]`), slashing VRAM
   by O(M) while keeping deterministic O(1) lookup.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Fixed large odd primes for deterministic multiplicative-XOR n-gram hashing
_HASH_PRIMES_2G = (
    (1000003, 1000033),
    (1000037, 1000039),
    (1000081, 1000099),
    (1000117, 1000121),
)
_HASH_PRIMES_3G = (
    (1000133, 1000151, 1000159),
    (1000171, 1000183, 1000187),
    (1000193, 1000199, 1000211),
    (1000213, 1000231, 1000249),
)


class _TensorizedTable(nn.Module):
    """Logical size M*M embedding table stored as two M x D factor tables."""

    def __init__(self, logical_size: int, dim: int, rank_copies: int = 2) -> None:
        super().__init__()
        self.side = int(math.ceil(math.sqrt(logical_size)))
        self.dim = dim
        self.rank_copies = rank_copies
        # Sum of `rank_copies` Hadamard products: sum_r E_a[r, i] * E_b[r, j]
        # Init scaled so output variance is small and well-behaved at step 0
        std = 0.08 / math.sqrt(rank_copies)
        self.E_a = nn.Parameter(torch.randn(rank_copies, self.side, dim) * std)
        self.E_b = nn.Parameter(torch.randn(rank_copies, self.side, dim) * std)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        idx_a = idx % self.side
        idx_b = (idx // self.side) % self.side
        # Gather: [rank_copies, ..., dim] -> sum over rank_copies
        flat_a = idx_a.reshape(-1)
        flat_b = idx_b.reshape(-1)
        va = self.E_a[:, flat_a, :]  # [R, N, D]
        vb = self.E_b[:, flat_b, :]  # [R, N, D]
        out = (va * vb).sum(dim=0)  # [N, D]
        return out.reshape(*idx.shape, self.dim)

    def param_elements(self) -> int:
        return self.E_a.numel() + self.E_b.numel()


class EngramTableStore(nn.Module):
    """Shared deterministic 2-gram + 3-gram Engram lookup bank.

    Computed once per sequence from `input_ids`, then injected with lightweight
    per-layer context gates into chosen blocks.
    """

    def __init__(
        self,
        engram_dim: int = 128,
        num_heads_per_order: int = 4,
        table_size: int = 65536,
        tensorized: bool = True,
        tensor_rank: int = 2,
    ) -> None:
        super().__init__()
        assert num_heads_per_order <= 4, "Up to 4 hash heads per n-gram order supported"
        self.engram_dim = engram_dim
        self.num_heads_per_order = num_heads_per_order
        self.total_heads = num_heads_per_order * 2
        assert engram_dim % self.total_heads == 0, "engram_dim must be divisible by 2 * num_heads_per_order"
        self.head_dim = engram_dim // self.total_heads
        self.table_size = table_size
        self.tensorized = tensorized

        self.tables = nn.ModuleList()
        for _ in range(self.total_heads):
            if tensorized:
                self.tables.append(_TensorizedTable(table_size, self.head_dim, rank_copies=tensor_rank))
            else:
                emb = nn.Embedding(table_size, self.head_dim)
                nn.init.normal_(emb.weight, std=0.02)
                self.tables.append(emb)

    def _hash_ngrams(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Deterministic causal 2-gram and 3-gram hash indices of shape [B, T]."""
        x0 = input_ids.to(torch.int64)
        T = x0.shape[1]
        x1 = F.pad(x0[:, :-1], (1, 0), value=0) if T > 1 else torch.zeros_like(x0)
        x2 = F.pad(x0[:, :-2], (2, 0), value=0) if T > 2 else torch.zeros_like(x0)

        indices = []
        mod = self.table_size
        for h in range(self.num_heads_per_order):
            p1, p2 = _HASH_PRIMES_2G[h]
            idx = ((x0 * p1) ^ (x1 * p2)) & 0x7FFFFFFFFFFFFFFF
            indices.append(idx % mod)
        for h in range(self.num_heads_per_order):
            p1, p2, p3 = _HASH_PRIMES_3G[h]
            idx = ((x0 * p1) ^ (x1 * p2) ^ (x2 * p3)) & 0x7FFFFFFFFFFFFFFF
            indices.append(idx % mod)
        return tuple(indices)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return deterministic raw Engram embeddings of shape [B, T, engram_dim]."""
        indices = self._hash_ngrams(input_ids)
        chunks = [table(idx) for table, idx in zip(self.tables, indices)]
        return torch.cat(chunks, dim=-1)

    def deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        n_params = sum(p.numel() for p in self.parameters())
        return {
            "engram_params": float(n_params),
            "engram_bits": float(n_params * scale_bits),
            "logical_entries_per_head": float(self.table_size),
            "tensorized": float(1 if self.tensorized else 0),
        }


def _engram_quat_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton product p * q on last dim = 4."""
    p0, p1, p2, p3 = p.unbind(dim=-1)
    q0, q1, q2, q3 = q.unbind(dim=-1)
    return torch.stack(
        (
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ),
        dim=-1,
    )


def _engram_quat_conj(q: torch.Tensor) -> torch.Tensor:
    q0, q1, q2, q3 = q.unbind(dim=-1)
    return torch.stack((q0, -q1, -q2, -q3), dim=-1)


class EngramInjector(nn.Module):
    """Per-block context-gated Engram injection into the residual stream.

    Supports both full per-layer projections (`lean=False`) and lean shared-projection
    mode (`lean=True`), plus Round 32 geometric/multi-scale upgrades:
      - `gate_mode="scalar"`       : Baseline 1-scalar sigmoid dot-product gate
      - `gate_mode="quat_signed"`  : D/4 per-quaternion signed gates tanh(<h_g, k_g> / 2)
      - `gate_mode="quat_hamilton"`: Context-rotated Hamilton-product Engram:
                                       q_rel = (h_g * conj(k_g)) / (|h_g| |k_g| + eps)
                                       gated_v_g = tanh(q_rel) * v_g
      - `multi_conv=True`          : Tiny causal k=2 + k=4 depthwise motif conv (zero-init)
      - `max_visits > 1`           : Visit-indexed gate_scale[visit_idx] across loop passes
    """

    def __init__(
        self,
        d_model: int,
        engram_dim: int,
        conv_kernel: int = 4,
        lean: bool = False,
        gate_mode: str = "scalar",
        multi_conv: bool = False,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.lean = lean
        self.conv_kernel = conv_kernel
        self.gate_mode = gate_mode
        self.multi_conv = multi_conv
        self.max_visits = max_visits
        if gate_mode in ("quat_signed", "quat_hamilton"):
            assert d_model % 4 == 0, f"gate_mode={gate_mode!r} requires d_model % 4 == 0"

        if lean:
            self.w_k = None
            self.w_v = None
            # Diagonal per-channel key & value scales (only 2*d_model params per block!)
            self.k_scale = nn.Parameter(torch.ones(d_model))
            self.v_scale = nn.Parameter(torch.ones(d_model))
            self.dw_conv = None
        else:
            self.w_k = nn.Linear(engram_dim, d_model, bias=False)
            self.w_v = nn.Linear(engram_dim, d_model, bias=False)
            self.dw_conv = nn.Conv1d(
                d_model, d_model, kernel_size=conv_kernel, groups=d_model, bias=False
            )
            nn.init.zeros_(self.dw_conv.weight)

        if multi_conv:
            self.dw_conv2 = nn.Conv1d(d_model, d_model, kernel_size=2, groups=d_model, bias=False)
            self.dw_conv4 = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
            nn.init.zeros_(self.dw_conv2.weight)
            nn.init.zeros_(self.dw_conv4.weight)
        else:
            self.dw_conv2 = None
            self.dw_conv4 = None

        init_s = 0.2 if lean else 0.1
        if max_visits > 1:
            self.gate_scale = nn.Parameter(torch.full((max_visits,), init_s))
        else:
            self.gate_scale = nn.Parameter(torch.tensor(init_s))

    def forward(self, h: torch.Tensor, engram_feat: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        """Return residual delta [B, T, D] to add to h.

        If `lean=True`, `engram_feat` is already projected to `[B, T, d_model]`.
        """
        if self.lean:
            k = engram_feat * self.k_scale
            v = engram_feat * self.v_scale
        else:
            k = self.w_k(engram_feat)
            v = self.w_v(engram_feat)

        h_norm = F.rms_norm(h, (self.d_model,))
        k_norm = F.rms_norm(k, (self.d_model,))

        if self.gate_mode == "scalar":
            alpha = torch.sigmoid((h_norm * k_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
            gated_v = alpha * v
        elif self.gate_mode == "quat_signed":
            hq = h_norm.float().reshape(*h.shape[:-1], self.d_model // 4, 4)
            kq = k_norm.float().reshape(*k.shape[:-1], self.d_model // 4, 4)
            vq = v.float().reshape(*v.shape[:-1], self.d_model // 4, 4)
            # D/4 independent signed quaternion alignment gates in (-1, 1)
            alpha_q = torch.tanh((hq * kq).sum(dim=-1, keepdim=True) * 0.5)
            gated_v = (alpha_q * vq).to(h.dtype).reshape_as(v)
        elif self.gate_mode == "quat_hamilton":
            hq = h_norm.float().reshape(*h.shape[:-1], self.d_model // 4, 4)
            kq = k_norm.float().reshape(*k.shape[:-1], self.d_model // 4, 4)
            vq = v.float().reshape(*v.shape[:-1], self.d_model // 4, 4)
            hm = torch.sqrt(hq.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            km = torch.sqrt(kq.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            # Relative quaternion q_rel = (h_g * conj(k_g)) / (|h_g| |k_g|) -> 3D context rotation + gating!
            q_rel = _engram_quat_mul(hq, _engram_quat_conj(kq)) / (hm * km)
            gated_v = _engram_quat_mul(torch.tanh(q_rel), vq).to(h.dtype).reshape_as(v)
        else:
            raise ValueError(f"Unknown EngramInjector gate_mode: {self.gate_mode!r}")

        gs = self.gate_scale[min(visit_idx, self.max_visits - 1)] if self.max_visits > 1 else self.gate_scale
        gs = gs.to(h.dtype)

        if self.dw_conv2 is not None and self.dw_conv4 is not None:
            gv_t = gated_v.transpose(1, 2)
            c2 = self.dw_conv2(F.pad(gv_t, (1, 0))).transpose(1, 2)
            c4 = self.dw_conv4(F.pad(gv_t, (3, 0))).transpose(1, 2)
            return gs * (gated_v + F.silu(c2 + c4))
        if self.dw_conv is not None:
            gv_ct = F.pad(gated_v.transpose(1, 2), (self.conv_kernel - 1, 0))
            conv_out = self.dw_conv(gv_ct).transpose(1, 2)
            return gs * (gated_v + F.silu(conv_out))
        return gs * gated_v
