"""Sequence Mixers & Local 8-16 Token Horizon Combiner for RON.

Implements:
1. CausalSDPAMixer:          Standard GQA/MHA causal attention with RoPE & KV overwrite support.
2. KDAMixer:                 Exact chunked Gated Delta Attention (Kimi Delta Attention style)
                             with masked no-op support for dynamic routing & persistent state.
3. CompressedSparseAttnMixer: Compressed + Top-k Selected Block Sparse Attention (CSA / NSA style)
                             with persistent KV overwrite support.
4. LocalHorizonCombiner:     8-16 token causal local horizon mixer that fuses dual attention
                             branches, with optional Construction A Phi_q deformed-fold gating.
5. HybridSequenceMixer:      Parallel [Linear/Stateful (KDA) + Sparse/Exact (CSA)] + Local Combiner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .phi_q import deformed_fold_window


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q, k of shape [B, H, T, Dh]."""
    # cos, sin: [1, 1, T, Dh // 2]
    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)

    return _rot(q), _rot(k)


def build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, Dh//2]
    cos = freqs.cos().to(dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype)[None, None, :, :]
    return cos, sin


@dataclass
class BlockState:
    """Persistent per-block state carried across dynamic routing ticks."""
    k_buf: Optional[torch.Tensor] = None       # [B, H, T, Dh] for KV-based mixers
    v_buf: Optional[torch.Tensor] = None       # [B, H, T, Dh]
    delta_state: Optional[torch.Tensor] = None # [B, H, Dh, Dh] for KDA initial/carry state


class CausalSDPAMixer(nn.Module):
    """Standard causal GQA/MHA attention with RoPE & optional persistent KV overwrite."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        assert self.n_kv_heads >= 1 and n_heads % self.n_kv_heads == 0, (
            f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
        )
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.dropout = dropout
        # Layout [Q (d_model), K (kv_dim), V (kv_dim)] is bit-identical to 3*d_model when n_kv_heads == n_heads
        self.qkv = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        B, T, D = x.shape
        q, k, v = self.qkv(x).split([D, self.kv_dim, self.kv_dim], dim=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)       # [B, H, T, Dh]
        k = k.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)    # [B, H_kv, T, Dh]
        v = v.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)    # [B, H_kv, T, Dh]
        q, k = apply_rope(q, k, cos, sin)

        # Overwrite persistent KV entries for active tokens on re-entry ticks
        if state is not None:
            if state.k_buf is not None and active_mask is not None:
                m = active_mask[:, None, :, None].to(k.dtype)  # [B, 1, T, 1]
                k = m * k + (1.0 - m) * state.k_buf
                v = m * v + (1.0 - m) * state.v_buf
            state = BlockState(k_buf=k, v_buf=v, delta_state=state.delta_state)

        k_att, v_att = k, v
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k_att = k.unsqueeze(2).expand(B, self.n_kv_heads, rep, T, self.head_dim).reshape(B, self.n_heads, T, self.head_dim)
            v_att = v.unsqueeze(2).expand(B, self.n_kv_heads, rep, T, self.head_dim).reshape(B, self.n_heads, T, self.head_dim)
        out = F.scaled_dot_product_attention(
            q,
            k_att,
            v_att,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out), state


class CausalSWASDPAMixer(nn.Module):
    """Exact Sliding-Window Causal GQA/MHA Attention (SWA-SDPA) with RoPE.

    For T <= window, uses PyTorch's fast fused `is_causal=True` Flash/Memory-Efficient SDPA.
    For T > window (e.g. zero-shot 8x length extrapolation at 4,096 tokens), enforces
    strict sliding window `0 <= i - j < window` so every attended RoPE relative offset
    stays strictly inside the training distribution (zero RoPE blowup + full copy recall!).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window: int = 512,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        assert self.n_kv_heads >= 1 and n_heads % self.n_kv_heads == 0, (
            f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
        )
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.window = window
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        B, T, D = x.shape
        q, k, v = self.qkv(x).split([D, self.kv_dim, self.kv_dim], dim=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if state is not None:
            if state.k_buf is not None and active_mask is not None:
                m = active_mask[:, None, :, None].to(k.dtype)
                k = m * k + (1.0 - m) * state.k_buf
                v = m * v + (1.0 - m) * state.v_buf
            state = BlockState(k_buf=k, v_buf=v, delta_state=state.delta_state)

        use_gqa = self.n_kv_heads != self.n_heads
        if T <= self.window:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
                enable_gqa=use_gqa,
            )
        else:
            pos = torch.arange(T, device=x.device)
            diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
            swa_mask = (diff >= 0) & (diff < self.window)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=swa_mask,
                dropout_p=self.dropout if self.training else 0.0,
                enable_gqa=use_gqa,
            )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out), state


class CausalSDPALocalConvMixer(nn.Module):
    """Baseline control (#14): Standard CausalSDPAMixer + plain 12-token causal
    depthwise conv residual to separate local-window gain from KDA/CSA/PhiQ.
    """

    def __init__(self, d_model: int, n_heads: int, window: int = 12, dropout: float = 0.0) -> None:
        super().__init__()
        self.sdpa = CausalSDPAMixer(d_model, n_heads, dropout=dropout)
        self.window = window
        self.d_model = d_model
        self.dw_weights = nn.Parameter(torch.zeros(d_model, 1, window))
        with torch.no_grad():
            decay = torch.linspace(-2.0, 0.0, window).exp()
            decay = decay / decay.sum()
            self.dw_weights[:, 0, :] = decay.unsqueeze(0)
        self.local_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        out, state = self.sdpa(x, cos=cos, sin=sin, active_mask=active_mask, state=state)
        o_ct = F.pad(out.transpose(1, 2), (self.window - 1, 0))
        local = F.conv1d(o_ct, self.dw_weights, groups=self.d_model).transpose(1, 2)
        return out + self.local_scale * local, state


_KDA_MASK_CACHE: dict = {}


def _get_kda_masks(C: int, Dh: int, device: torch.device):
    key = (C, Dh, device)
    m = _KDA_MASK_CACHE.get(key)
    if m is None:
        eye_c = torch.eye(C, device=device, dtype=torch.float32)
        tril_strict = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=0)
        eye_d = torch.eye(Dh, device=device, dtype=torch.float32)
        m = (eye_c, tril_strict, tril_incl, eye_d)
        _KDA_MASK_CACHE[key] = m
    return m


class _HoistedLeftAffineScanFn(torch.autograd.Function):
    """Exact inter-chunk scan S_{n+1} = A_n @ S_n + D_n with hoisted batched dA GEMM in backward!"""

    @staticmethod
    def forward(ctx, A: torch.Tensor, D: torch.Tensor, S0: torch.Tensor):
        with torch.amp.autocast(A.device.type, enabled=False):
            Af, Df, Sf = A.float(), D.float(), S0.float()
            N = Af.shape[2]
            S = Sf
            S_starts = []
            for n in range(N):
                S_starts.append(S)
                S = torch.matmul(Af[:, :, n], S) + Df[:, :, n]
            S_all = torch.stack(S_starts, dim=2)
        ctx.save_for_backward(Af, S_all)
        return S_all, S

    @staticmethod
    def backward(ctx, dS_all: Optional[torch.Tensor], dS_last: Optional[torch.Tensor]):
        A, S_all = ctx.saved_tensors
        N = A.shape[2]
        with torch.amp.autocast(A.device.type, enabled=False):
            dS = torch.zeros_like(S_all[:, :, 0]) if dS_last is None else dS_last.float()
            dS_next = [None] * N
            if dS_all is not None:
                dS_all_f = dS_all.float()
                for n in range(N - 1, -1, -1):
                    dS_next[n] = dS
                    dS = torch.matmul(A[:, :, n].transpose(-1, -2), dS) + dS_all_f[:, :, n]
            else:
                for n in range(N - 1, -1, -1):
                    dS_next[n] = dS
                    dS = torch.matmul(A[:, :, n].transpose(-1, -2), dS)
            dS_next_all = torch.stack(dS_next, dim=2)
            dA = torch.matmul(dS_next_all, S_all.transpose(-1, -2))
        return dA, dS_next_all, dS


def _kda_chunk_parallel_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact unit-triangular WY chunk-parallel KDA core (returns [B, H, T, Dh] and S_last).

    When inputs are BF16 on CUDA, runs all 7 dense chunk GEMMs on BF16 Tensor Cores (`s16816`, ~2x faster
    and 2x less activation VRAM) while keeping cumsum, unit-triangular solve, and affine scan in FP32.
    """
    B, H, T, Dh = q.shape
    orig_dtype = q.dtype
    use_bf16_gemm = q.is_cuda and orig_dtype == torch.bfloat16
    gemm_dt = torch.bfloat16 if use_bf16_gemm else torch.float32

    qg = q.to(gemm_dt)
    kg = k.to(gemm_dt)
    vg = v.to(gemm_dt)
    laf = log_alpha.float()
    bf = beta.float()

    C = chunk_size
    pad_len = (C - (T % C)) % C
    if pad_len > 0:
        qg = F.pad(qg, (0, 0, 0, pad_len))
        kg = F.pad(kg, (0, 0, 0, pad_len))
        vg = F.pad(vg, (0, 0, 0, pad_len))
        laf = F.pad(laf, (0, pad_len), value=0.0)
        bf = F.pad(bf, (0, pad_len), value=0.0)

    T_pad = qg.shape[2]
    n_chunks = T_pad // C

    q_c = qg.reshape(B, H, n_chunks, C, Dh)
    k_c = kg.reshape(B, H, n_chunks, C, Dh)
    v_c = vg.reshape(B, H, n_chunks, C, Dh)
    la_c = laf.reshape(B, H, n_chunks, C)
    bc_c = bf.reshape(B, H, n_chunks, C)

    eye_c, tril_strict, tril_incl, eye_d = _get_kda_masks(C, Dh, q.device)

    g = torch.cumsum(la_c, dim=-1)
    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    exp_g_diff = torch.exp(g_diff)
    decay_strict = torch.where(tril_strict, exp_g_diff, 0.0)
    decay_incl = torch.where(tril_incl, exp_g_diff, 0.0)

    kk = torch.matmul(k_c, k_c.transpose(-1, -2)).float()
    A_sys = eye_c + (bc_c.unsqueeze(-1) * decay_strict) * kk

    exp_g = torch.exp(g).unsqueeze(-1)
    rhs_v = bc_c.unsqueeze(-1) * v_c.float()
    rhs_k = (bc_c.unsqueeze(-1) * exp_g) * k_c.float()
    rhs_both = torch.cat([rhs_v, rhs_k], dim=-1)

    sol_both = torch.linalg.solve_triangular(A_sys, rhs_both, upper=False, unitriangular=True)
    U_base, W_wy = sol_both.chunk(2, dim=-1)
    U_base_g = U_base.to(gemm_dt)
    W_wy_g = W_wy.to(gemm_dt)

    g_last = g[..., -1:]
    exp_g_last = torch.exp(g_last).unsqueeze(-1)
    scale_end = torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1).to(gemm_dt)
    k_scaled_t = (scale_end * k_c).transpose(-1, -2)

    S0_f = torch.zeros(B, H, Dh, Dh, device=q.device, dtype=torch.float32) if S0 is None else S0.float()

    A_kda = exp_g_last * eye_d - torch.matmul(k_scaled_t, W_wy_g).float()
    D_kda = torch.matmul(k_scaled_t, U_base_g).float()
    if q.is_cuda and Dh in (32, 64):
        from .triton_mixer_kernels import fused_affine_scan_left
        S_all, S = fused_affine_scan_left(A_kda, D_kda, S0_f)
    else:
        S_all, S = _HoistedLeftAffineScanFn.apply(A_kda, D_kda, S0_f)
    S_all_g = S_all.to(gemm_dt)
    U_all_g = (U_base - torch.matmul(W_wy_g, S_all_g).float()).to(gemm_dt)

    qk = torch.matmul(q_c, k_c.transpose(-1, -2)).float()
    P_g = (decay_incl * qk).to(gemm_dt)
    out_c = exp_g.to(gemm_dt) * torch.matmul(q_c, S_all_g) + torch.matmul(P_g, U_all_g)
    out = out_c.reshape(B, H, T_pad, Dh)[:, :, :T, :]
    return out.to(orig_dtype), S.to(orig_dtype)


class _FastKDAChunkFn(torch.autograd.Function):
    """Exact analytical-backward BF16-GEMM Chunk-Parallel KDA (zero forward TRSM/scan recompute, ~4 MB/visit!)."""

    @staticmethod
    def forward(ctx, q, k, v, log_alpha, beta, chunk_size: int):
        from .triton_mixer_kernels import affine_scan_fwd_raw

        B, H, T, Dh = q.shape
        orig_dtype = q.dtype
        use_bf16 = q.is_cuda and orig_dtype == torch.bfloat16
        gdt = torch.bfloat16 if use_bf16 else torch.float32
        C = chunk_size
        pad_len = (C - (T % C)) % C

        with torch.amp.autocast(q.device.type, enabled=False):
            qg = q.to(gdt)
            kg = k.to(gdt)
            vg = v.to(gdt)
            laf = log_alpha.float()
            bf = beta.float()
            if pad_len > 0:
                qg = F.pad(qg, (0, 0, 0, pad_len))
                kg = F.pad(kg, (0, 0, 0, pad_len))
                vg = F.pad(vg, (0, 0, 0, pad_len))
                laf = F.pad(laf, (0, pad_len), value=0.0)
                bf = F.pad(bf, (0, pad_len), value=0.0)
            T_pad = qg.shape[2]
            N = T_pad // C

            q_c = qg.reshape(B, H, N, C, Dh)
            k_c = kg.reshape(B, H, N, C, Dh)
            v_c = vg.reshape(B, H, N, C, Dh)
            la_c = laf.reshape(B, H, N, C)
            bc_c = bf.reshape(B, H, N, C)

            eye_c, tril_strict, tril_incl, eye_d = _get_kda_masks(C, Dh, q.device)
            g = torch.cumsum(la_c, dim=-1)
            g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
            exp_g_diff = torch.exp(g_diff)
            decay_strict = torch.where(tril_strict, exp_g_diff, 0.0)
            decay_incl = torch.where(tril_incl, exp_g_diff, 0.0)

            kk = torch.matmul(k_c, k_c.transpose(-1, -2)).float()
            A_sys = eye_c + (bc_c.unsqueeze(-1) * decay_strict) * kk

            exp_g = torch.exp(g).unsqueeze(-1)
            rhs_v = bc_c.unsqueeze(-1) * v_c.float()
            rhs_k = (bc_c.unsqueeze(-1) * exp_g) * k_c.float()
            sol_both = torch.linalg.solve_triangular(
                A_sys, torch.cat([rhs_v, rhs_k], dim=-1), upper=False, unitriangular=True
            )
            U_base, W_wy = sol_both.chunk(2, dim=-1)
            U_base_g = U_base.to(gdt)
            W_wy_g = W_wy.to(gdt)

            g_last = g[..., -1:]
            exp_g_last = torch.exp(g_last).unsqueeze(-1)
            scale_end_g = torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1).to(gdt)
            k_scaled_t = (scale_end_g * k_c).transpose(-1, -2)

            S0_f = torch.zeros(B, H, Dh, Dh, device=q.device, dtype=torch.float32)
            A_kda = exp_g_last * eye_d - torch.matmul(k_scaled_t, W_wy_g).float()
            D_kda = torch.matmul(k_scaled_t, U_base_g).float()
            S_all, S_last = affine_scan_fwd_raw(A_kda, D_kda, S0_f, is_right=False)
            S_all_g = S_all.to(gdt)

            U_all_g = (U_base - torch.matmul(W_wy_g, S_all_g).float()).to(gdt)
            qk_g = torch.matmul(q_c, k_c.transpose(-1, -2))
            P_g = (decay_incl * qk_g.float()).to(gdt)
            qS_g = torch.matmul(q_c, S_all_g)
            out_c = exp_g.to(gdt) * qS_g + torch.matmul(P_g, U_all_g)
            out = out_c.reshape(B, H, T_pad, Dh)[:, :, :T, :].to(orig_dtype)

        # Save compact BF16 tensors (~8 MB/visit = 96 MB total across 12 visits -> ZERO redundant bwd GEMMs!)
        ctx.save_for_backward(
            q_c, k_c, v_c, la_c, bc_c,
            U_base_g, W_wy_g, S_all_g, A_kda.to(gdt), U_all_g, qk_g, qS_g, kk.to(gdt),
        )
        ctx.meta = (B, H, T, T_pad, Dh, C, N, pad_len, orig_dtype, log_alpha.dtype, beta.dtype, gdt)
        return out, S_last.to(orig_dtype)

    @staticmethod
    def backward(ctx, dout, dS_last):
        from .triton_mixer_kernels import affine_scan_bwd_raw

        (
            q_c, k_c, v_c, la_c, bc_c,
            U_base_g, W_wy_g, S_all_g, A_kda_g, U_all_g, qk_g, qS_g, kk_g,
        ) = ctx.saved_tensors
        B, H, T, T_pad, Dh, C, N, pad_len, orig_dtype, la_dtype, be_dtype, gdt = ctx.meta

        with torch.amp.autocast(q_c.device.type, enabled=False):
            eye_c, tril_strict, tril_incl, eye_d = _get_kda_masks(C, Dh, q_c.device)

            if dout is None:
                dout_c = torch.zeros(B, H, N, C, Dh, device=q_c.device, dtype=gdt)
            else:
                do = dout.to(gdt)
                if pad_len > 0:
                    do = F.pad(do, (0, 0, 0, pad_len))
                dout_c = do.reshape(B, H, N, C, Dh)

            g = torch.cumsum(la_c, dim=-1)
            g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
            exp_g_diff = torch.exp(g_diff)
            decay_strict = torch.where(tril_strict, exp_g_diff, 0.0)
            decay_incl = torch.where(tril_incl, exp_g_diff, 0.0)
            exp_g = torch.exp(g).unsqueeze(-1)
            g_last = g[..., -1:]
            exp_g_last = torch.exp(g_last).unsqueeze(-1)
            scale_end = torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1)
            scale_end_g = scale_end.to(gdt)
            k_scaled_t = (scale_end_g * k_c).transpose(-1, -2)

            P_g = (decay_incl * qk_g.float()).to(gdt)

            # Step 8: out_c = exp_g * qS + P @ U_all
            dg = (dout_c.float() * qS_g.float()).sum(dim=-1) * exp_g.squeeze(-1)
            d_qS_g = (exp_g * dout_c.float()).to(gdt)
            dq_c = torch.matmul(d_qS_g, S_all_g.transpose(-1, -2))
            dS_all = torch.matmul(q_c.transpose(-1, -2), d_qS_g).float()

            dP = torch.matmul(dout_c, U_all_g.transpose(-1, -2)).float()
            dU_all_g = torch.matmul(P_g.transpose(-1, -2), dout_c)

            w_incl = (dP * qk_g.float()) * decay_incl
            dg = dg + w_incl.sum(dim=-1) - w_incl.sum(dim=-2)

            dqk_g = (dP * decay_incl).to(gdt)
            dq_c = dq_c + torch.matmul(dqk_g, k_c)
            dk_c = torch.matmul(dqk_g.transpose(-1, -2), q_c).float()

            # Step 7: U_all = U_base - W_wy @ S_all
            dU_base = dU_all_g.float()
            dW_wy = -torch.matmul(dU_all_g, S_all_g.transpose(-1, -2)).float()
            dS_all = dS_all - torch.matmul(W_wy_g.transpose(-1, -2), dU_all_g).float()

            # Step 6: 1-launch Triton left affine scan backward!
            dA_kda, dD_kda, _ = affine_scan_bwd_raw(A_kda_g, S_all_g, dS_all, dS_last, is_right=False)
            dA_kda_g = dA_kda.to(gdt)
            dD_kda_g = dD_kda.to(gdt)

            # Step 5: A_kda = exp_g_last * I - k_scaled_t @ W_wy, D_kda = k_scaled_t @ U_base
            d_exp_g_last = (dA_kda * eye_d).sum(dim=(-1, -2))
            dg[..., -1] = dg[..., -1] + d_exp_g_last * exp_g_last.squeeze(-1).squeeze(-1)

            d_k_scaled_t = torch.matmul(dD_kda_g, U_base_g.transpose(-1, -2)) - torch.matmul(
                dA_kda_g, W_wy_g.transpose(-1, -2)
            )
            dU_base = dU_base + torch.matmul(k_scaled_t.transpose(-1, -2), dD_kda_g).float()
            dW_wy = dW_wy - torch.matmul(k_scaled_t.transpose(-1, -2), dA_kda_g).float()

            d_k_scaled = d_k_scaled_t.transpose(-1, -2).float()
            dk_c = dk_c + scale_end * d_k_scaled
            d_scale_end = (d_k_scaled * k_c.float()).sum(dim=-1) * scale_end.squeeze(-1)
            dg[..., -1] = dg[..., -1] + d_scale_end.sum(dim=-1)
            dg = dg - d_scale_end

            # Step 4: Exact backward of A_sys @ [U_base, W_wy] = [rhs_v, rhs_k] (1 TRSM, saved kk!)
            kk = kk_g.float()
            A_sys = eye_c + (bc_c.unsqueeze(-1) * decay_strict) * kk
            d_rhs_both = torch.linalg.solve_triangular(
                A_sys.transpose(-1, -2),
                torch.cat([dU_base, dW_wy], dim=-1),
                upper=True,
                unitriangular=True,
            )
            sol_both_g = torch.cat([U_base_g, W_wy_g], dim=-1)
            dA_sys = -torch.matmul(d_rhs_both.to(gdt), sol_both_g.transpose(-1, -2)).float()

            d_rhs_v, d_rhs_k = d_rhs_both.chunk(2, dim=-1)
            dv_c = bc_c.unsqueeze(-1) * d_rhs_v
            dbc_c = (d_rhs_v * v_c.float()).sum(dim=-1)

            dk_c = dk_c + (bc_c.unsqueeze(-1) * exp_g) * d_rhs_k
            t_k = (d_rhs_k * k_c.float()).sum(dim=-1)
            dbc_c = dbc_c + t_k * exp_g.squeeze(-1)
            dg = dg + t_k * bc_c * exp_g.squeeze(-1)

            # Step 3: A_sys = eye_c + (bc_c * decay_strict) * kk
            dA_strict = torch.where(tril_strict, dA_sys, 0.0)
            dbc_c = dbc_c + (dA_strict * decay_strict * kk).sum(dim=-1)
            w_strict = dA_strict * (bc_c.unsqueeze(-1) * kk) * decay_strict
            dg = dg + w_strict.sum(dim=-1) - w_strict.sum(dim=-2)

            dkk = dA_strict * (bc_c.unsqueeze(-1) * decay_strict)
            dk_c = dk_c + torch.matmul((dkk + dkk.transpose(-1, -2)).to(gdt), k_c).float()

            # Step 1: reverse cumsum for g = cumsum(la_c, dim=-1)
            dla_c = torch.flip(torch.cumsum(torch.flip(dg, dims=[-1]), dim=-1), dims=[-1])

            dq = dq_c.reshape(B, H, T_pad, Dh)[:, :, :T, :].to(orig_dtype)
            dk = dk_c.reshape(B, H, T_pad, Dh)[:, :, :T, :].to(orig_dtype)
            dv = dv_c.reshape(B, H, T_pad, Dh)[:, :, :T, :].to(orig_dtype)
            dla = dla_c.reshape(B, H, T_pad)[:, :, :T].to(la_dtype)
            dbc = dbc_c.reshape(B, H, T_pad)[:, :, :T].to(be_dtype)

        return dq, dk, dv, dla, dbc, None


class _RecomputeKDAChunkFn(torch.autograd.Function):
    """CUDA-Graph-safe, exact (0.00e+00 parity) activation-recomputing wrapper for KDA chunk-parallel."""

    @staticmethod
    def forward(ctx, q, k, v, log_alpha, beta, chunk_size: int):
        ctx.chunk_size = chunk_size
        ctx.save_for_backward(q, k, v, log_alpha, beta)
        with torch.no_grad():
            out, S = _kda_chunk_parallel_impl(q, k, v, log_alpha, beta, chunk_size=chunk_size, S0=None)
        return out, S

    @staticmethod
    def backward(ctx, dout, dS):
        q, k, v, log_alpha, beta = ctx.saved_tensors
        with torch.enable_grad():
            q_ = q.detach().requires_grad_(True)
            k_ = k.detach().requires_grad_(True)
            v_ = v.detach().requires_grad_(True)
            la_ = log_alpha.detach().requires_grad_(True)
            b_ = beta.detach().requires_grad_(True)
            out, S = _kda_chunk_parallel_impl(q_, k_, v_, la_, b_, chunk_size=ctx.chunk_size, S0=None)
            outs, grads = [], []
            if dout is not None:
                outs.append(out)
                grads.append(dout)
            if dS is not None:
                outs.append(S)
                grads.append(dS)
            if not outs:
                return (None, None, None, None, None, None)
            res = torch.autograd.grad(outs, (q_, k_, v_, la_, b_), grads, allow_unused=True)
        return (*res, None)


class KDAMixer(nn.Module):
    """Chunked Gated Delta Attention (Kimi Delta Attention style).

    Exact recurrence per head:
        S_t = alpha_t * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T
        o_t = S_t^T q_t

    Computed in exact parallel chunks of length `chunk_size` via unit-triangular
    WY solves (all exp(g_t - g_j) <= 1, strictly overflow-free).
    Supports masked no-ops (alpha_t = 1, beta_t = 0) when `active_mask == 0`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.conv_kernel = conv_kernel

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # Per-head decay alpha in (0, 1) and write gate beta in (0, 1)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        # Initialize decay bias positive (~0.90 retention) and beta moderate (~0.25)
        nn.init.constant_(self.alpha_proj.bias, 2.2)
        nn.init.constant_(self.beta_proj.bias, -1.0)

        self.q_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.k_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.v_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)

        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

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

        # Fused 3x depthwise causal conv + SiLU (1 conv1d instead of 3, identical state_dict!)
        qkv_raw = self.qkv(x)
        w_conv = torch.cat([self.q_conv.weight, self.k_conv.weight, self.v_conv.weight], dim=0)
        qkv_ct = F.pad(qkv_raw.transpose(1, 2), (self.conv_kernel - 1, 0))
        qkv_c = F.silu(F.conv1d(qkv_ct, w_conv, groups=3 * D)).transpose(1, 2)

        # Single batched L2-normalize on (q, k) per head before transpose (guarantees spectral stability)
        qk_cat = F.normalize(qkv_c[..., : 2 * D].reshape(B, T, 2 * H, Dh).float(), p=2, dim=-1).to(orig_dtype)
        q = qk_cat[:, :, :H, :].transpose(1, 2)
        k = qk_cat[:, :, H:, :].transpose(1, 2)
        v = qkv_c[..., 2 * D :].reshape(B, T, H, Dh).transpose(1, 2)

        # Fused alpha + beta projection (1 GEMM instead of 2, identical state_dict!)
        ab = F.linear(
            x,
            torch.cat([self.alpha_proj.weight, self.beta_proj.weight], dim=0),
            torch.cat([self.alpha_proj.bias, self.beta_proj.bias], dim=0),
        ).float()
        log_alpha = F.logsigmoid(ab[..., :H]).transpose(1, 2)  # [B, H, T]
        beta = torch.sigmoid(ab[..., H:]).transpose(1, 2)      # [B, H, T]

        if active_mask is not None:
            m = active_mask[:, None, :].float()  # [B, 1, T]
            # Inactive tokens: alpha = 1 (log_alpha = 0), beta = 0 -> exact state no-op
            log_alpha = log_alpha * m
            beta = beta * m

        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None
        if S0 is None and torch.is_grad_enabled() and (q.requires_grad or v.requires_grad):
            if q.is_cuda and Dh in (32, 64):
                out_h, S = _FastKDAChunkFn.apply(q, k, v, log_alpha, beta, self.chunk_size)
            else:
                out_h, S = _RecomputeKDAChunkFn.apply(q, k, v, log_alpha, beta, self.chunk_size)
        else:
            out_h, S = _kda_chunk_parallel_impl(q, k, v, log_alpha, beta, chunk_size=self.chunk_size, S0=S0)

        out = out_h.transpose(1, 2).reshape(B, T, D).to(orig_dtype)
        out = F.rms_norm(out, (D,)) * F.silu(self.o_gate(x))

        if state is not None:
            # Store final state (or refine persistent buffer)
            state = BlockState(k_buf=state.k_buf, v_buf=state.v_buf, delta_state=S.to(orig_dtype))

        return self.o_proj(out), state


class CompressedSparseAttnMixer(nn.Module):
    """Compressed + Top-k Selected Block Sparse Attention (CSA / NSA style).

    1. Compresses KV blocks of `block_size` tokens into coarse summary KV tokens.
    2. Runs causal coarse attention over compressed blocks.
    3. Selects top-k highest-scoring causal blocks per query block and runs exact
       fine attention over those selected blocks (+ current causal block).
    4. Fuses coarse + fine via learned per-head sigmoid gates.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int = 16,
        top_k_blocks: int = 4,
        use_guide: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks
        self.use_guide = use_guide

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # Learned pooling weights across each block of `block_size` tokens
        self.k_pool = nn.Linear(block_size, 1, bias=False)
        self.v_pool = nn.Linear(block_size, 1, bias=False)
        nn.init.constant_(self.k_pool.weight, 1.0 / block_size)
        nn.init.constant_(self.v_pool.weight, 1.0 / block_size)

        if use_guide:
            # Sneak-peek latent guidance into block selector + needle-preserving max-key mix
            self.guide_q = nn.Linear(d_model, d_model, bias=False)
            self.guide_k = nn.Linear(d_model, d_model, bias=False)
            nn.init.normal_(self.guide_q.weight, std=0.02)
            nn.init.normal_(self.guide_k.weight, std=0.02)
            self.k_max_gate = nn.Parameter(torch.zeros(n_heads, 1, 1))
        else:
            self.guide_q = None
            self.guide_k = None
            self.k_max_gate = None

        self.branch_gate = nn.Linear(d_model, 2 * n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
        guide: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        bs = self.block_size

        qkv = self.qkv(x).reshape(B, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if state is not None:
            if state.k_buf is not None and active_mask is not None:
                m = active_mask[:, None, :, None].to(k.dtype)
                k = m * k + (1.0 - m) * state.k_buf
                v = m * v + (1.0 - m) * state.v_buf
            state = BlockState(k_buf=k, v_buf=v, delta_state=state.delta_state)

        # Optional latent sneak-peek guidance for block-selection scoring (strictly causal!)
        if self.guide_q is not None and guide is not None:
            q_sel = q + self.guide_q(guide).reshape(B, T, H, Dh).transpose(1, 2)
            k_sel = k + self.guide_k(guide).reshape(B, T, H, Dh).transpose(1, 2)
        else:
            q_sel, k_sel = q, k

        # Pad to multiple of block_size for clean block compression
        pad_len = (bs - (T % bs)) % bs
        if pad_len > 0:
            q_p = F.pad(q, (0, 0, 0, pad_len))
            k_p = F.pad(k, (0, 0, 0, pad_len))
            v_p = F.pad(v, (0, 0, 0, pad_len))
            qs_p = F.pad(q_sel, (0, 0, 0, pad_len))
            ks_p = F.pad(k_sel, (0, 0, 0, pad_len))
        else:
            q_p, k_p, v_p = q, k, v
            qs_p, ks_p = q_sel, k_sel

        T_pad = q_p.shape[2]
        n_blocks = T_pad // bs

        # 1. Compressed KV summaries: [B, H, n_blocks, Dh]
        k_blk = ks_p.reshape(B, H, n_blocks, bs, Dh).transpose(-1, -2)  # [B, H, nb, Dh, bs]
        v_blk = v_p.reshape(B, H, n_blocks, bs, Dh).transpose(-1, -2)
        k_cmp = self.k_pool(k_blk).squeeze(-1)  # [B, H, nb, Dh]
        if self.k_max_gate is not None:
            # Blend learned mean pool with max-key envelope so needle tokens stand out
            mg = torch.sigmoid(self.k_max_gate).to(k_cmp.dtype)
            k_cmp = (1.0 - mg) * k_cmp + mg * k_blk.amax(dim=-1)
        v_cmp = self.v_pool(v_blk).squeeze(-1)  # [B, H, nb, Dh]

        scale = 1.0 / math.sqrt(Dh)
        # STRICTLY CAUSAL coarse scores: token t in block b_t = t // bs may ONLY
        # attend to strictly past compressed blocks b < b_t (since k_cmp[b_t]
        # pools all tokens in block b_t, including future tokens > t).
        q_block_idx = torch.arange(T_pad, device=x.device) // bs  # [T_pad]
        blk_idx = torch.arange(n_blocks, device=x.device)         # [nb]
        coarse_valid = blk_idx.unsqueeze(0) < q_block_idx.unsqueeze(1)  # [T_pad, nb]

        scores_cmp = torch.matmul(qs_p, k_cmp.transpose(-1, -2)) * scale  # [B, H, T_pad, nb]
        scores_cmp_masked = scores_cmp.masked_fill(~coarse_valid[None, None, :, :], float("-inf"))
        # Block 0 has no strictly past blocks; guard softmax against all -inf rows
        has_past = (q_block_idx > 0)[None, None, :, None]  # [1, 1, T_pad, 1]
        safe_scores = torch.where(has_past, scores_cmp_masked, torch.zeros_like(scores_cmp_masked))
        attn_cmp = F.softmax(safe_scores, dim=-1) * has_past.to(scores_cmp.dtype)
        out_cmp = torch.matmul(attn_cmp, v_cmp)  # [B, H, T_pad, Dh]

        # 2. STRICTLY CAUSAL Per-Token Fine Top-k Block Sparse Attention:
        # Every token t attends causally to its own current block (b == b_t, j <= t)
        # PLUS up to (top_k_blocks - 1) strictly past blocks (b < b_t) selected by
        # token t's own coarse scores (zero future-token routing leakage!).
        k_past = min(max(self.top_k_blocks - 1, 0), max(n_blocks - 1, 0))
        sel_tok_blk = torch.zeros(B, H, T_pad, n_blocks, device=x.device, dtype=torch.bool)
        # Always select each token's own current block
        cur_blk_idx = q_block_idx[None, None, :, None].expand(B, H, T_pad, 1)
        sel_tok_blk.scatter_(-1, cur_blk_idx, True)
        if k_past > 0:
            top_past = torch.topk(scores_cmp_masked, k=k_past, dim=-1).indices  # [B, H, T_pad, k_past]
            # Only keep indices that are actually strictly past (b < b_t)
            valid_top = top_past < q_block_idx[None, None, :, None]
            sel_tok_blk.scatter_(-1, top_past, valid_top)

        # Expand selected blocks along the key dimension, union with a guaranteed
        # strictly-causal 64-token local sliding window (NSA-style), and intersect with causal mask
        tok_mask = sel_tok_blk.repeat_interleave(bs, dim=-1)  # [B, H, T_pad, T_pad]
        pos_p = torch.arange(T_pad, device=x.device)
        diff_p = pos_p.unsqueeze(1) - pos_p.unsqueeze(0)  # i - j
        causal_tok = diff_p >= 0
        local_tok = causal_tok & (diff_p < 64)
        tok_mask = (tok_mask | local_tok[None, None, :, :]) & causal_tok[None, None, :, :]

        if self.guide_q is not None and guide is not None:
            # Direct differentiable selector bias from coarse scores onto selected past blocks
            blk_bias = (0.25 * torch.tanh(scores_cmp)).repeat_interleave(bs, dim=-1)
            blk_bias = blk_bias.masked_fill(local_tok[None, None, :, :], 0.0)
            attn_bias = blk_bias.to(q_p.dtype).masked_fill(~tok_mask, float("-inf"))
            out_fine = F.scaled_dot_product_attention(q_p, k_p, v_p, attn_mask=attn_bias)
        else:
            out_fine = F.scaled_dot_product_attention(q_p, k_p, v_p, attn_mask=tok_mask)

        # 3. Learned per-head fusion of compressed + fine selected branches
        gates = torch.sigmoid(self.branch_gate(x)).reshape(B, T, H, 2).permute(0, 2, 1, 3)  # [B, H, T, 2]
        out = gates[..., 0:1] * out_cmp[:, :, :T, :] + gates[..., 1:2] * out_fine[:, :, :T, :]
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out), state


class LocalHorizonCombiner(nn.Module):
    """Causal 8-16 token local horizon mixer that fuses dual attention branches.

    Receives `[out_linear, out_sparse, h_in]` and produces a locally coherent
    fused output over a causal window of `window` (8-16) tokens.
    When `use_phiq=True`, uses Construction A's `deformed_fold_window` on the
    positive local gating field so the 8-16 token window smoothly interpolates
    between additive local smoothing (q -> 0) and multiplicative gating (q -> 1).
    """

    def __init__(
        self,
        d_model: int,
        window: int = 12,
        use_phiq: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.window = window
        self.use_phiq = use_phiq

        # Context-aware gating weights for [linear_branch, sparse_branch]
        self.gate_proj = nn.Linear(3 * d_model, 2 * d_model, bias=True)
        # Causal depthwise local horizon filter over 8-16 tokens
        self.dw_weights = nn.Parameter(torch.zeros(d_model, 1, window))
        # Initialize as exponentially decaying causal filter over window
        with torch.no_grad():
            decay = torch.linspace(-2.0, 0.0, window).exp()
            decay = decay / decay.sum()
            self.dw_weights[:, 0, :] = decay.unsqueeze(0)

        if use_phiq:
            # Per-channel learnable rank q in (0, 1) for deformed_fold_window
            self.q_logits = nn.Parameter(torch.zeros(d_model))

        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        out_linear: torch.Tensor,
        out_sparse: torch.Tensor,
        h_in: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = h_in.shape
        cat = torch.cat([out_linear, out_sparse, h_in], dim=-1)
        g_lin, g_sp = torch.sigmoid(self.gate_proj(cat)).chunk(2, dim=-1)
        blended = g_lin * out_linear + g_sp * out_sparse

        if self.use_phiq:
            # Deformed-fold over the local 8-16 token positive gate envelope,
            # modulating the blended dual-mixer signal
            q = torch.sigmoid(self.q_logits) * 0.94 + 0.03  # [D] in (0.03, 0.97)
            pos_env = F.softplus(blended) + 0.1  # strictly > 0 carrier
            folded = deformed_fold_window(pos_env, self.dw_weights, q)
            # Local residual fusion: blended signal + deformed-fold modulation
            fused = blended + 0.25 * (folded - pos_env)
        else:
            b_ct = F.pad(blended.transpose(1, 2), (self.window - 1, 0))
            local = F.conv1d(b_ct, self.dw_weights, groups=D).transpose(1, 2)
            fused = blended + 0.25 * local

        return self.out_proj(fused)


class HybridSequenceMixer(nn.Module):
    """Parallel Linear/Delta (KDA) + Sparse/Exact (CSA) fused by Local 8-16 Combiner.

    When `slim=True`, splits width equally (`d_model // 2` per branch, preserving
    `head_dim = d_model // n_heads`) and uses a compact fused combiner so total
    parameters closely match a single standard CausalSDPAMixer (~4.5 d^2 vs 4 d^2).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        sparse_block_size: int = 16,
        sparse_top_k: int = 4,
        local_window: int = 12,
        combiner_phiq: bool = True,
        slim: bool = False,
    ) -> None:
        super().__init__()
        self.slim = slim
        self.d_model = d_model
        if slim:
            assert d_model % 2 == 0 and n_heads >= 2 and n_heads % 2 == 0
            bd = d_model // 2
            bh = n_heads // 2
            self.branch_in = nn.Linear(d_model, d_model, bias=False)
            self.kda = KDAMixer(bd, bh, chunk_size=chunk_size)
            self.csa = CompressedSparseAttnMixer(
                bd, bh, block_size=sparse_block_size, top_k_blocks=sparse_top_k
            )
            # Compact local horizon combiner operating on the concatenated [d/2, d/2] = d stream
            self.local_window = local_window
            self.combiner_phiq = combiner_phiq
            self.branch_gate = nn.Linear(d_model, 2, bias=True)  # lightweight scalar/channel blend
            self.dw_weights = nn.Parameter(torch.zeros(d_model, 1, local_window))
            with torch.no_grad():
                decay = torch.linspace(-2.0, 0.0, local_window).exp()
                decay = decay / decay.sum()
                self.dw_weights[:, 0, :] = decay.unsqueeze(0)
            if combiner_phiq:
                self.q_logits = nn.Parameter(torch.zeros(d_model))
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            self.combiner = None
        else:
            self.branch_in = None
            self.kda = KDAMixer(d_model, n_heads, chunk_size=chunk_size)
            self.csa = CompressedSparseAttnMixer(
                d_model, n_heads, block_size=sparse_block_size, top_k_blocks=sparse_top_k
            )
            self.combiner = LocalHorizonCombiner(d_model, window=local_window, use_phiq=combiner_phiq)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        if not self.slim:
            out_lin, state = self.kda(x, cos=cos, sin=sin, active_mask=active_mask, state=state)
            out_sp, state = self.csa(x, cos=cos, sin=sin, active_mask=active_mask, state=state)
            out = self.combiner(out_lin, out_sp, x)
            return out, state

        x_lin, x_sp = self.branch_in(x).chunk(2, dim=-1)
        out_lin, state = self.kda(x_lin, cos=cos, sin=sin, active_mask=active_mask, state=state)
        out_sp, state = self.csa(x_sp, cos=cos, sin=sin, active_mask=active_mask, state=state)
        g = torch.sigmoid(self.branch_gate(x))  # [B, T, 2]
        cat = torch.cat([g[..., 0:1] * out_lin, g[..., 1:2] * out_sp], dim=-1)  # [B, T, D]
        if self.combiner_phiq:
            q = torch.sigmoid(self.q_logits) * 0.94 + 0.03
            pos_env = F.softplus(cat) + 0.1
            folded = deformed_fold_window(pos_env, self.dw_weights, q)
            fused = cat + 0.25 * (folded - pos_env)
        else:
            c_ct = F.pad(cat.transpose(1, 2), (self.local_window - 1, 0))
            fused = cat + 0.25 * F.conv1d(c_ct, self.dw_weights, groups=self.d_model).transpose(1, 2)
        return self.out_proj(fused), state


def _apply_2d_rot(x: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Apply 2D complex rotation R(-phi) to paired coordinates of x [..., D].
    phi has shape [..., D // 2]."""
    cos = torch.cos(phi)
    sin = torch.sin(phi)
    x1, x2 = x[..., ::2], x[..., 1::2]
    # R(-phi) [x1, x2]^T = [x1*cos + x2*sin, -x1*sin + x2*cos]^T
    y1 = x1 * cos + x2 * sin
    y2 = -x1 * sin + x2 * cos
    return torch.stack([y1, y2], dim=-1).flatten(-2)


class Mamba3Mixer(nn.Module):
    """Mamba-3-style Trapezoidal Complex-Rotary State-Space Mixer (Chunked SSD).

    Exact recurrence per head:
        S_t = alpha_t * R(theta_t) S_{t-1}
              + beta_t * (B_t (x) v_t)
              + gamma_t * alpha_t * R(theta_t) (B_{t-1} (x) v_{t-1})
        o_t = C_t^T S_t

    Uses cumulative data-dependent 2D phase rotation phi_t = cumsum(theta_t) to
    convert the complex-eigenvalue trapezoidal SSM into a 100% vectorized,
    overflow-free real-valued chunked SSD scan (strictly 0.00e+00 causal!).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0, "Mamba3Mixer requires even head_dim for complex pairs"
        self.chunk_size = chunk_size
        self.conv_kernel = conv_kernel

        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)  # C, B, V
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.gamma_proj = nn.Linear(d_model, n_heads, bias=True)
        # Data-dependent rotary state angles theta_t per complex pair
        self.theta_proj = nn.Linear(d_model, d_model // 2, bias=True)

        nn.init.constant_(self.alpha_proj.bias, 2.2)   # ~0.90 retention
        nn.init.constant_(self.beta_proj.bias, -1.0)   # ~0.27 current tap
        nn.init.constant_(self.gamma_proj.bias, -1.5)  # ~0.18 trapezoidal previous tap
        nn.init.zeros_(self.theta_proj.bias)
        nn.init.normal_(self.theta_proj.weight, std=0.02)

        self.v_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.b_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.c_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)

        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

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

        c_raw, b_raw, v_raw = self.in_proj(x).chunk(3, dim=-1)
        c_t = self._causal_conv(c_raw, self.c_conv).reshape(B, T, H, Dh).transpose(1, 2)
        b_t = self._causal_conv(b_raw, self.b_conv).reshape(B, T, H, Dh).transpose(1, 2)
        v_t = self._causal_conv(v_raw, self.v_conv).reshape(B, T, H, Dh).transpose(1, 2)

        c_t = F.normalize(c_t.float(), p=2, dim=-1)
        b_t = F.normalize(b_t.float(), p=2, dim=-1)
        v_t = v_t.float()

        log_alpha = F.logsigmoid(self.alpha_proj(x).float()).transpose(1, 2)  # [B, H, T]
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)       # [B, H, T]
        gamma = torch.sigmoid(self.gamma_proj(x).float()).transpose(1, 2)     # [B, H, T]
        # Bounded data-dependent rotation step per complex pair: [-pi/2, pi/2]
        theta = (math.pi * 0.5) * torch.tanh(self.theta_proj(x).float())
        theta = theta.reshape(B, T, H, Dh // 2).transpose(1, 2)  # [B, H, T, Dh//2]

        if active_mask is not None:
            m = active_mask[:, None, :].float()
            log_alpha = log_alpha * m
            beta = beta * m
            gamma = gamma * m
            theta = theta * m.unsqueeze(-1)

        # Cumulative data-dependent phase phi_t = cumsum(theta_t) -> exact complex duality
        phi = torch.cumsum(theta, dim=2)  # [B, H, T, Dh//2]
        c_rot = _apply_2d_rot(c_t, phi)
        b_rot = _apply_2d_rot(b_t, phi)

        # Trapezoidal weights: token j contributes beta_j at j=t, and (beta_j + gamma_{j+1}) for all t > j!
        # Since j+1 <= t whenever j < t, gamma_{j+1} is 100% strictly causal at step t!
        gamma_next = F.pad(gamma[:, :, 1:], (0, 1), value=0.0)  # [B, H, T]
        v_past = (beta + gamma_next).unsqueeze(-1) * v_t       # [B, H, T, Dh]
        v_diag = beta.unsqueeze(-1) * v_t                      # [B, H, T, Dh]

        # Pad to multiple of chunk_size
        C = self.chunk_size
        pad_len = (C - (T % C)) % C
        if pad_len > 0:
            c_rot = F.pad(c_rot, (0, 0, 0, pad_len))
            b_rot = F.pad(b_rot, (0, 0, 0, pad_len))
            v_past = F.pad(v_past, (0, 0, 0, pad_len))
            v_diag = F.pad(v_diag, (0, 0, 0, pad_len))
            log_alpha = F.pad(log_alpha, (0, pad_len), value=0.0)

        T_pad = c_rot.shape[2]
        n_chunks = T_pad // C

        c_c = c_rot.reshape(B, H, n_chunks, C, Dh)
        b_c = b_rot.reshape(B, H, n_chunks, C, Dh)
        vp_c = v_past.reshape(B, H, n_chunks, C, Dh)
        vd_c = v_diag.reshape(B, H, n_chunks, C, Dh)
        la_c = log_alpha.reshape(B, H, n_chunks, C)

        tril_strict = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1)
        g = torch.cumsum(la_c, dim=-1)  # [B, H, N, C]
        g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)  # [B, H, N, C, C]
        decay_strict = torch.where(tril_strict, torch.exp(g_diff), torch.zeros_like(g_diff))

        exp_g = torch.exp(g).unsqueeze(-1)  # [B, H, N, C, 1]
        g_last = g[..., -1:]                # [B, H, N, 1]
        exp_g_last = torch.exp(g_last).unsqueeze(-1)  # [B, H, N, 1, 1]
        scale_end = torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1)  # [B, H, N, C, 1]

        # Batched per-chunk state increments: dS_c = sum_j exp(g_last - g_j) * b_j (x) v_past_j
        dS = torch.matmul((scale_end * b_c).transpose(-1, -2), vp_c)  # [B, H, N, Dh, Dh]

        S = (
            state.delta_state.float()
            if (state is not None and state.delta_state is not None)
            else torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
        )
        S_starts = []
        for idx in range(n_chunks):
            S_starts.append(S)
            S = exp_g_last[:, :, idx] * S + dS[:, :, idx]
        S_all = torch.stack(S_starts, dim=2)  # [B, H, N, Dh, Dh]

        # Batched output across ALL chunks: inter-chunk + strictly past intra-chunk + diagonal tap!
        cb = torch.matmul(c_c, b_c.transpose(-1, -2))  # [B, H, N, C, C]
        out_inter = exp_g * torch.matmul(c_c, S_all)
        out_intra_past = torch.matmul(decay_strict * cb, vp_c)
        out_diag = (c_c * b_c).sum(dim=-1, keepdim=True) * vd_c
        out = (out_inter + out_intra_past + out_diag).reshape(B, H, T_pad, Dh)[:, :, :T, :]

        out = out.transpose(1, 2).reshape(B, T, D).to(orig_dtype)
        out = F.rms_norm(out, (D,)) * F.silu(self.o_gate(x))

        if state is not None:
            state = BlockState(k_buf=state.k_buf, v_buf=state.v_buf, delta_state=S.to(orig_dtype))
        return self.o_proj(out), state


class DSAMixer(nn.Module):
    """DeepSeek Sparse Attention (DSA): MLA Low-Rank Compressed KV + Sparse Lightning Indexer.

    1. Compresses KV into a compact latent `c_kv` of dim `kv_lora_rank` (MLA),
       slashing KV cache & KV projection storage while keeping decoupled RoPE.
    2. Ultra-lightweight ReLU lightning indexer scores strictly causal past tokens
       and selects Top-k tokens (+ guaranteed local causal window of 16 tokens).
    3. Runs exact fused SDPA over the sparse selected token set (0.00e+00 causal!).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kv_lora_rank: Optional[int] = None,
        indexer_dim: int = 32,
        top_k_tokens: int = 64,
        local_keep: int = 64,
        indexer_kl_weight: float = 0.02,
        use_guide: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.kv_lora_rank = kv_lora_rank if kv_lora_rank is not None else max(32, d_model // 3)
        self.indexer_dim = indexer_dim
        self.top_k_tokens = top_k_tokens
        self.local_keep = local_keep
        self.indexer_kl_weight = indexer_kl_weight
        self.use_guide = use_guide

        # MLA query + compressed KV latent projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, self.kv_lora_rank, bias=False)
        self.k_up = nn.Linear(self.kv_lora_rank, d_model, bias=False)
        self.v_up = nn.Linear(self.kv_lora_rank, d_model, bias=False)

        # Lightweight sparse lightning indexer (DeepSeek-V3.2 style, trained via
        # direct logit-bias gradient + auxiliary KL distillation from exact attention).
        # When `use_guide=True`, the indexer gets a direct sneak-peek at the paired
        # linear/SSM latent space (`[x, guide]`) to form 1-layer induction queries!
        idx_in = 2 * d_model if use_guide else d_model
        self.idx_q = nn.Linear(idx_in, indexer_dim, bias=False)
        self.idx_k = nn.Linear(idx_in, indexer_dim, bias=False)
        self.idx_w = nn.Linear(idx_in, 1, bias=False)
        self.last_aux_loss: Optional[torch.Tensor] = None

        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
        guide: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        q = self.q_proj(x).reshape(B, T, H, Dh).transpose(1, 2)
        c_kv = F.rms_norm(self.kv_down(x), (self.kv_lora_rank,))
        k = self.k_up(c_kv).reshape(B, T, H, Dh).transpose(1, 2)
        v = self.v_up(c_kv).reshape(B, T, H, Dh).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if state is not None:
            if state.k_buf is not None and active_mask is not None:
                m = active_mask[:, None, :, None].to(k.dtype)
                k = m * k + (1.0 - m) * state.k_buf
                v = m * v + (1.0 - m) * state.v_buf
            state = BlockState(k_buf=k, v_buf=v, delta_state=state.delta_state)

        # Lightning indexer: score all strictly causal past tokens j <= t (NoPE content match!)
        if self.use_guide:
            g_in = guide if guide is not None else torch.zeros_like(x)
            idx_src = torch.cat([x, g_in], dim=-1)
        else:
            idx_src = x
        iq = self.idx_q(idx_src)  # [B, T, d_idx]
        ik = self.idx_k(idx_src)  # [B, T, d_idx]
        iw = F.softplus(self.idx_w(idx_src))  # [B, T, 1] positive scale
        # Signed dot-product indexer logits [B, T, T] (smooth everywhere, zero dead-ReLU!)
        idx_scores = iw * (torch.matmul(iq, ik.transpose(-1, -2)) / math.sqrt(self.indexer_dim))

        pos = torch.arange(T, device=x.device)
        causal = pos.unsqueeze(0) <= pos.unsqueeze(1)  # [T, T], j <= t
        local_win = causal & (pos.unsqueeze(1) - pos.unsqueeze(0) < self.local_keep)

        # Mask future tokens BEFORE topk -> strictly 0.00e+00 causal!
        idx_scores_masked = idx_scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        k_sel = min(self.top_k_tokens, T)
        top_idx = torch.topk(idx_scores_masked, k=k_sel, dim=-1).indices  # [B, T, k_sel]

        sel_mask = torch.zeros(B, T, T, device=x.device, dtype=torch.bool)
        sel_mask.scatter_(-1, top_idx, True)
        sel_mask = (sel_mask | local_win.unsqueeze(0)) & causal.unsqueeze(0)

        # DeepSeek-V3.2-style auxiliary KL distillation loss during training:
        # aligns the lightweight lightning indexer against detached full causal QK^T attention
        # so idx_q / idx_k / idx_w learn to retrieve ALL high-value past tokens!
        if self.training and self.indexer_kl_weight > 0.0:
            with torch.no_grad():
                qk_full = torch.matmul(q.detach(), k.detach().transpose(-1, -2)) / math.sqrt(Dh)
                qk_full = qk_full.masked_fill(~causal[None, None, :, :], float("-inf"))
                p_target = F.softmax(qk_full.float(), dim=-1).mean(dim=1)  # [B, T, T] head-avg target
            log_p_idx = F.log_softmax(idx_scores_masked.float(), dim=-1)
            # Cross-entropy H(p_target, p_idx) (exact KL up to constant target entropy, zero NaN on -inf!)
            ce_idx = -(p_target * log_p_idx.masked_fill(~causal.unsqueeze(0), 0.0)).sum(dim=-1).mean()
            self.last_aux_loss = self.indexer_kl_weight * ce_idx
        else:
            self.last_aux_loss = None

        # Also pass bounded differentiable indexer bias on selected tokens for direct task grads
        attn_bias = (0.25 * torch.tanh(idx_scores)).to(q.dtype).masked_fill(~sel_mask, float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.unsqueeze(1))
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out), state


class HeteroHybridSequenceMixer(nn.Module):
    """Parallel ½ Mamba-3 (trapezoidal complex SSM) + ½ DSA (MLA sparse attn)
    fused by the Local 8-16 Token Construction A Phi_q Combiner.

    Paired on odd blocks against `HybridSequenceMixer(slim=True)` (½ KDA + ½ CSA)
    on even blocks so all 4 requested attention mechanisms collaborate cleanly!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        dsa_top_k: int = 64,
        local_window: int = 12,
        combiner_phiq: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % 2 == 0 and n_heads >= 2 and n_heads % 2 == 0
        self.d_model = d_model
        bd = d_model // 2
        bh = n_heads // 2

        self.branch_in = nn.Linear(d_model, d_model, bias=False)
        self.mamba3 = Mamba3Mixer(bd, bh, chunk_size=chunk_size)
        self.dsa = DSAMixer(bd, bh, top_k_tokens=dsa_top_k)

        self.local_window = local_window
        self.combiner_phiq = combiner_phiq
        self.branch_gate = nn.Linear(d_model, 2, bias=True)
        self.dw_weights = nn.Parameter(torch.zeros(d_model, 1, local_window))
        with torch.no_grad():
            decay = torch.linspace(-2.0, 0.0, local_window).exp()
            decay = decay / decay.sum()
            self.dw_weights[:, 0, :] = decay.unsqueeze(0)
        if combiner_phiq:
            self.q_logits = nn.Parameter(torch.zeros(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        x_ssm, x_sp = self.branch_in(x).chunk(2, dim=-1)
        out_ssm, state = self.mamba3(x_ssm, cos=cos, sin=sin, active_mask=active_mask, state=state)
        out_sp, state = self.dsa(x_sp, cos=cos, sin=sin, active_mask=active_mask, state=state)

        g = torch.sigmoid(self.branch_gate(x))  # [B, T, 2]
        cat = torch.cat([g[..., 0:1] * out_ssm, g[..., 1:2] * out_sp], dim=-1)
        if self.combiner_phiq:
            q = torch.sigmoid(self.q_logits) * 0.94 + 0.03
            pos_env = F.softplus(cat) + 0.1
            folded = deformed_fold_window(pos_env, self.dw_weights, q)
            fused = cat + 0.25 * (folded - pos_env)
        else:
            c_ct = F.pad(cat.transpose(1, 2), (self.local_window - 1, 0))
            fused = cat + 0.25 * F.conv1d(c_ct, self.dw_weights, groups=self.d_model).transpose(1, 2)
        return self.out_proj(fused), state


class CoupledKDADSAMixer(nn.Module):
    """Latent-Guided Zero-SDPA Mixer (Even Blocks): ½ KDA -> ½ DSA + Local-12 Phi_q.

    KDA runs first to build the local/recurrent working-memory latent state `out_lin`,
    then gives DSA's lightning indexer a direct differentiable sneak-peek into `out_lin`
    so DSA can perform 1-layer induction & content-addressed sparse retrieval.
    Both branch outputs are then fused by the Construction A Local-12 Phi_q Combiner.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        dsa_top_k: int = 64,
        local_window: int = 12,
        combiner_phiq: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % 2 == 0 and n_heads >= 2 and n_heads % 2 == 0
        self.d_model = d_model
        bd = d_model // 2
        bh = n_heads // 2

        self.branch_in = nn.Linear(d_model, d_model, bias=False)
        self.kda = KDAMixer(bd, bh, chunk_size=chunk_size)
        self.dsa = DSAMixer(
            bd,
            bh,
            kv_lora_rank=max(32, bd // 2),
            indexer_dim=64,
            top_k_tokens=dsa_top_k,
            local_keep=64,
            indexer_kl_weight=0.10,
            use_guide=True,
        )

        self.local_window = local_window
        self.combiner_phiq = combiner_phiq
        self.branch_gate = nn.Linear(d_model, 2, bias=True)
        self.dw_weights = nn.Parameter(torch.zeros(d_model, 1, local_window))
        with torch.no_grad():
            decay = torch.linspace(-2.0, 0.0, local_window).exp()
            decay = decay / decay.sum()
            self.dw_weights[:, 0, :] = decay.unsqueeze(0)
        if combiner_phiq:
            self.q_logits = nn.Parameter(torch.zeros(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        x_lin, x_sp = self.branch_in(x).chunk(2, dim=-1)
        out_lin, state = self.kda(x_lin, cos=cos, sin=sin, active_mask=active_mask, state=state)
        # Sneak-peek: DSA's lightning indexer sees KDA's latent state `out_lin`!
        out_sp, state = self.dsa(x_sp, cos=cos, sin=sin, active_mask=active_mask, state=state, guide=out_lin)

        g = torch.sigmoid(self.branch_gate(x))  # [B, T, 2]
        cat = torch.cat([g[..., 0:1] * out_lin, g[..., 1:2] * out_sp], dim=-1)
        if self.combiner_phiq:
            q = torch.sigmoid(self.q_logits) * 0.94 + 0.03
            pos_env = F.softplus(cat) + 0.1
            folded = deformed_fold_window(pos_env, self.dw_weights, q)
            fused = cat + 0.25 * (folded - pos_env)
        else:
            c_ct = F.pad(cat.transpose(1, 2), (self.local_window - 1, 0))
            fused = cat + 0.25 * F.conv1d(c_ct, self.dw_weights, groups=self.d_model).transpose(1, 2)
        return self.out_proj(fused), state


class CoupledMamba3CSAMixer(nn.Module):
    """Latent-Guided Zero-SDPA Mixer (Odd Blocks): ½ Mamba-3 -> ½ CSA + Local-12 Phi_q.

    Mamba-3 runs first to build the complex-rotary trapezoidal state `out_ssm`, then
    gives CSA's needle-preserving block selector a direct differentiable sneak-peek
    into `out_ssm` before fusing both branches via the Local-12 Phi_q Combiner.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        csa_block_size: int = 16,
        csa_top_k: int = 4,
        local_window: int = 12,
        combiner_phiq: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % 2 == 0 and n_heads >= 2 and n_heads % 2 == 0
        self.d_model = d_model
        bd = d_model // 2
        bh = n_heads // 2

        self.branch_in = nn.Linear(d_model, d_model, bias=False)
        self.mamba3 = Mamba3Mixer(bd, bh, chunk_size=chunk_size)
        self.csa = CompressedSparseAttnMixer(
            bd,
            bh,
            block_size=csa_block_size,
            top_k_blocks=csa_top_k,
            use_guide=True,
        )

        self.local_window = local_window
        self.combiner_phiq = combiner_phiq
        self.branch_gate = nn.Linear(d_model, 2, bias=True)
        self.dw_weights = nn.Parameter(torch.zeros(d_model, 1, local_window))
        with torch.no_grad():
            decay = torch.linspace(-2.0, 0.0, local_window).exp()
            decay = decay / decay.sum()
            self.dw_weights[:, 0, :] = decay.unsqueeze(0)
        if combiner_phiq:
            self.q_logits = nn.Parameter(torch.zeros(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        x_ssm, x_sp = self.branch_in(x).chunk(2, dim=-1)
        out_ssm, state = self.mamba3(x_ssm, cos=cos, sin=sin, active_mask=active_mask, state=state)
        # Sneak-peek: CSA's block selector sees Mamba-3's latent state `out_ssm`!
        out_sp, state = self.csa(x_sp, cos=cos, sin=sin, active_mask=active_mask, state=state, guide=out_ssm)

        g = torch.sigmoid(self.branch_gate(x))  # [B, T, 2]
        cat = torch.cat([g[..., 0:1] * out_ssm, g[..., 1:2] * out_sp], dim=-1)
        if self.combiner_phiq:
            q = torch.sigmoid(self.q_logits) * 0.94 + 0.03
            pos_env = F.softplus(cat) + 0.1
            folded = deformed_fold_window(pos_env, self.dw_weights, q)
            fused = cat + 0.25 * (folded - pos_env)
        else:
            c_ct = F.pad(cat.transpose(1, 2), (self.local_window - 1, 0))
            fused = cat + 0.25 * F.conv1d(c_ct, self.dw_weights, groups=self.d_model).transpose(1, 2)
        return self.out_proj(fused), state
