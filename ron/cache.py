"""Exact Stateful Incremental KV + Recurrent State Inference Cache for RON-v2/v3.

Supports:
  - Both `routing_mode="static"` AND `routing_mode="loop"` (including `twin_full` R=2/4/8!)
  - Batched prefill + single-token incremental decode (`[B, 1]`) for BOTH `generate.py`
    AND fast Phase 5 GRPO batched rollouts (`B = group_size`)!
  - Exact mathematical parity with full-sequence forward passes across:
      * CausalSDPAMixer & CausalSWASDPAMixer (GQA KV cache)
      * KDAMixer (exact O(1) delta state S + 3-token conv ring buffer)
      * Mamba3Mixer (exact O(1) complex-rotary trapezoidal state S + phase + conv buffer)
      * DSAMixer (MLA KV + lightning indexer key cache)
      * CompressedSparseAttnMixer (incremental block-summary + fine KV cache)
      * CoupledKDADSAMixer & CoupledMamba3CSAMixer (12-tok Phi_q local combiner ring buffer)
      * EngramTableStore (exact 2-token rolling ID history for 2-gram & 3-gram hashes)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .compressed_attn import WeylMLAGQAMixer
from .gauge_attention import PostTransformer120UQuadBlock, SteerableWeylMLAMixer
from .gda import GDAMixer, compute_gda_step_operators, gda_recurrent_reference
from .pfc_clique import AdjointGaugeEdge
from .triton_v5_kernels import fused_bridge8_add_rmsnorm
from .mixers import (
    CausalSDPAMixer,
    CausalSWASDPAMixer,
    CompressedSparseAttnMixer,
    CoupledKDADSAMixer,
    CoupledMamba3CSAMixer,
    DSAMixer,
    KDAMixer,
    Mamba3Mixer,
    _apply_2d_rot,
    apply_rope,
)
from .model import RONBlock, RONModel
from .phi_q import deformed_fold_window
from .rog_primitives import MultiResSlidingConvCSA


@dataclass
class RONInferenceCache:
    """Holds per-(layer_idx, visit_idx) KV/recurrent states + Engram 2-token history."""

    pos: int = 0
    engram_tail: Optional[torch.Tensor] = None  # [B, <=2] last token IDs
    slots: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = field(default_factory=dict)

    def get_slot(self, layer_idx: int, visit_idx: int) -> Dict[str, torch.Tensor]:
        key = (layer_idx, visit_idx)
        if key not in self.slots:
            self.slots[key] = {}
        return self.slots[key]


def _engram_step(model: RONModel, input_ids: torch.Tensor, cache: RONInferenceCache) -> Optional[torch.Tensor]:
    """Compute exact 2-gram + 3-gram Engram embeddings matching full-sequence prefill bit-for-bit."""
    if model.engram_store is None:
        return None
    B, T = input_ids.shape
    if cache.engram_tail is not None:
        ext = torch.cat([cache.engram_tail, input_ids], dim=1)
        pad_n = cache.engram_tail.shape[1]
        raw_ext = model.engram_store(ext)
        raw = raw_ext[:, pad_n:, :]
    else:
        raw = model.engram_store(input_ids)
    # Keep last 2 token IDs for next decode step
    if cache.engram_tail is not None:
        tail_src = torch.cat([cache.engram_tail, input_ids], dim=1)
    else:
        tail_src = input_ids
    cache.engram_tail = tail_src[:, -2:].clone()
    if model.engram_proj is not None:
        raw = model.engram_proj(raw)
    return raw


def _causal_conv_cached(
    x: torch.Tensor,
    conv: torch.nn.Conv1d,
    slot: Dict[str, torch.Tensor],
    buf_key: str,
    kernel_size: int,
) -> torch.Tensor:
    """Exact causal depthwise Conv1d with ring buffer of length (kernel_size - 1)."""
    x_ct = x.transpose(1, 2)  # [B, D, T]
    k_pad = kernel_size - 1
    prev = slot.get(buf_key)
    if prev is None:
        x_in = F.pad(x_ct, (k_pad, 0))
    else:
        x_in = torch.cat([prev, x_ct], dim=2)
    slot[buf_key] = x_in[:, :, -k_pad:].detach()
    return F.silu(conv(x_in).transpose(1, 2))


def _sdpa_step(
    mixer: CausalSDPAMixer | CausalSWASDPAMixer,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slot: Dict[str, torch.Tensor],
) -> torch.Tensor:
    B, T, D = x.shape
    q, k, v = mixer.qkv(x).split([D, mixer.kv_dim, mixer.kv_dim], dim=-1)
    q = q.reshape(B, T, mixer.n_heads, mixer.head_dim).transpose(1, 2)
    k = k.reshape(B, T, mixer.n_kv_heads, mixer.head_dim).transpose(1, 2)
    v = v.reshape(B, T, mixer.n_kv_heads, mixer.head_dim).transpose(1, 2)
    q, k = apply_rope(q, k, cos, sin)

    if "k" in slot:
        k_full = torch.cat([slot["k"], k], dim=2)
        v_full = torch.cat([slot["v"], v], dim=2)
    else:
        k_full, v_full = k, v
    slot["k"] = k_full
    slot["v"] = v_full

    use_gqa = mixer.n_kv_heads != mixer.n_heads
    T_kv = k_full.shape[2]
    window = getattr(mixer, "window", None)
    if T == 1:
        if window is not None and T_kv > window:
            k_att = k_full[:, :, -window:, :]
            v_att = v_full[:, :, -window:, :]
        else:
            k_att, v_att = k_full, v_full
        out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False, enable_gqa=use_gqa)
    else:
        if window is not None and T_kv > window:
            pos_q = torch.arange(T_kv - T, T_kv, device=x.device)
            pos_k = torch.arange(T_kv, device=x.device)
            diff = pos_q.unsqueeze(1) - pos_k.unsqueeze(0)
            mask = (diff >= 0) & (diff < window)
            out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, enable_gqa=use_gqa)
        elif T == T_kv:
            out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True, enable_gqa=use_gqa)
        else:
            pos_q = torch.arange(T_kv - T, T_kv, device=x.device)
            pos_k = torch.arange(T_kv, device=x.device)
            mask = pos_k.unsqueeze(0) <= pos_q.unsqueeze(1)
            out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, enable_gqa=use_gqa)
    return mixer.o_proj(out.transpose(1, 2).reshape(B, T, D))


def _kda_step(mixer: KDAMixer, x: torch.Tensor, slot: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact O(1)-state KDA recurrence (prefill or incremental decode)."""
    B, T, D = x.shape
    H, Dh = mixer.n_heads, mixer.head_dim
    orig_dtype = x.dtype

    q_raw, k_raw, v_raw = mixer.qkv(x).chunk(3, dim=-1)
    q = _causal_conv_cached(q_raw, mixer.q_conv, slot, "kda_q", mixer.conv_kernel).reshape(B, T, H, Dh).transpose(1, 2)
    k = _causal_conv_cached(k_raw, mixer.k_conv, slot, "kda_k", mixer.conv_kernel).reshape(B, T, H, Dh).transpose(1, 2)
    v = _causal_conv_cached(v_raw, mixer.v_conv, slot, "kda_v", mixer.conv_kernel).reshape(B, T, H, Dh).transpose(1, 2)

    q = F.normalize(q.float(), p=2, dim=-1)
    k = F.normalize(k.float(), p=2, dim=-1)
    v = v.float()

    alpha = torch.sigmoid(mixer.alpha_proj(x).float()).transpose(1, 2)  # [B, H, T]
    beta = torch.sigmoid(mixer.beta_proj(x).float()).transpose(1, 2)    # [B, H, T]

    S = slot.get("kda_S")
    if S is None:
        S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)

    outs = []
    for t in range(T):
        kt = k[:, :, t, :]  # [B, H, Dh]
        vt = v[:, :, t, :]
        qt = q[:, :, t, :]
        at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].unsqueeze(-1)  # [B, H, 1]
        # Exact delta rule: S = alpha * (S - beta * k (k^T S)) + beta * k v^T
        kS = torch.einsum("bhd,bhde->bhe", kt, S)  # [B, H, Dh]
        S = at * (S - torch.einsum("bhd,bhe->bhde", kt * bt, kS)) + torch.einsum("bhd,bhe->bhde", kt * bt, vt)
        ot = torch.einsum("bhde,bhd->bhe", S, qt)  # [B, H, Dh]
        outs.append(ot)

    slot["kda_S"] = S
    o = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, D).to(orig_dtype)
    o = F.rms_norm(o, (D,)) * F.silu(mixer.o_gate(x))
    return mixer.o_proj(o)


def _mamba3_step(mixer: Mamba3Mixer, x: torch.Tensor, slot: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact O(1)-state Mamba-3 complex-rotary trapezoidal recurrence."""
    B, T, D = x.shape
    H, Dh = mixer.n_heads, mixer.head_dim
    orig_dtype = x.dtype

    c_raw, b_raw, v_raw = mixer.in_proj(x).chunk(3, dim=-1)
    c_t = _causal_conv_cached(c_raw, mixer.c_conv, slot, "m3_c", mixer.conv_kernel).reshape(B, T, H, Dh).transpose(1, 2)
    b_t = _causal_conv_cached(b_raw, mixer.b_conv, slot, "m3_b", mixer.conv_kernel).reshape(B, T, H, Dh).transpose(1, 2)
    v_t = _causal_conv_cached(v_raw, mixer.v_conv, slot, "m3_v", mixer.conv_kernel).reshape(B, T, H, Dh).transpose(1, 2)

    c_t = F.normalize(c_t.float(), p=2, dim=-1)
    b_t = F.normalize(b_t.float(), p=2, dim=-1)
    v_t = v_t.float()

    alpha = torch.sigmoid(mixer.alpha_proj(x).float()).transpose(1, 2)
    beta = torch.sigmoid(mixer.beta_proj(x).float()).transpose(1, 2)
    gamma = torch.sigmoid(mixer.gamma_proj(x).float()).transpose(1, 2)
    theta = (math.pi * 0.5) * torch.tanh(mixer.theta_proj(x).float()).reshape(B, T, H, Dh // 2).transpose(1, 2)

    S = slot.get("m3_S")
    if S is None:
        S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)
        phi = torch.zeros(B, H, Dh // 2, device=x.device, dtype=torch.float32)
        prev_br = torch.zeros(B, H, Dh, device=x.device, dtype=torch.float32)
        prev_v = torch.zeros(B, H, Dh, device=x.device, dtype=torch.float32)
    else:
        phi = slot["m3_phi"]
        prev_br = slot["m3_prev_br"]
        prev_v = slot["m3_prev_v"]

    outs = []
    for t in range(T):
        phi = phi + theta[:, :, t, :]
        cr = _apply_2d_rot(c_t[:, :, t, :], phi)
        br = _apply_2d_rot(b_t[:, :, t, :], phi)
        vt = v_t[:, :, t, :]
        at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].unsqueeze(-1)
        gt = gamma[:, :, t].unsqueeze(-1)

        # Exact trapezoidal carry: previous token's gamma_t arrives now before decay alpha_t!
        S = at * (S + torch.einsum("bhd,bhe->bhde", prev_br * gt, prev_v)) + torch.einsum("bhd,bhe->bhde", br * bt, vt)
        ot = torch.einsum("bhde,bhd->bhe", S, cr)
        outs.append(ot)
        prev_br = br
        prev_v = vt

    slot["m3_S"] = S
    slot["m3_phi"] = phi
    slot["m3_prev_br"] = prev_br
    slot["m3_prev_v"] = prev_v

    o = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, D).to(orig_dtype)
    o = F.rms_norm(o, (D,)) * F.silu(mixer.o_gate(x))
    return mixer.o_proj(o)


def _dsa_step(
    mixer: DSAMixer,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    guide: Optional[torch.Tensor],
    slot: Dict[str, torch.Tensor],
) -> torch.Tensor:
    B, T, D = x.shape
    H, Dh = mixer.n_heads, mixer.head_dim

    q = mixer.q_proj(x).reshape(B, T, H, Dh).transpose(1, 2)
    c_kv = F.rms_norm(mixer.kv_down(x), (mixer.kv_lora_rank,))
    k = mixer.k_up(c_kv).reshape(B, T, H, Dh).transpose(1, 2)
    v = mixer.v_up(c_kv).reshape(B, T, H, Dh).transpose(1, 2)
    q, k = apply_rope(q, k, cos, sin)

    if mixer.use_guide:
        g_in = guide if guide is not None else torch.zeros_like(x)
        idx_src = torch.cat([x, g_in], dim=-1)
    else:
        idx_src = x
    iq = mixer.idx_q(idx_src)
    ik = mixer.idx_k(idx_src)
    iw = F.softplus(mixer.idx_w(idx_src))

    if "dsa_k" in slot:
        k_full = torch.cat([slot["dsa_k"], k], dim=2)
        v_full = torch.cat([slot["dsa_v"], v], dim=2)
        ik_full = torch.cat([slot["dsa_ik"], ik], dim=1)
    else:
        k_full, v_full, ik_full = k, v, ik
    slot["dsa_k"] = k_full
    slot["dsa_v"] = v_full
    slot["dsa_ik"] = ik_full

    T_kv = k_full.shape[2]
    idx_scores = iw * (torch.matmul(iq, ik_full.transpose(-1, -2)) / math.sqrt(mixer.indexer_dim))  # [B, T, T_kv]

    pos_q = torch.arange(T_kv - T, T_kv, device=x.device)
    pos_k = torch.arange(T_kv, device=x.device)
    diff = pos_q.unsqueeze(1) - pos_k.unsqueeze(0)  # [T, T_kv]
    causal = diff >= 0
    local_win = causal & (diff < mixer.local_keep)

    idx_masked = idx_scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
    k_sel = min(mixer.top_k_tokens, T_kv)
    top_idx = torch.topk(idx_masked, k=k_sel, dim=-1).indices
    sel_mask = torch.zeros(B, T, T_kv, device=x.device, dtype=torch.bool)
    sel_mask.scatter_(-1, top_idx, True)
    sel_mask = (sel_mask | local_win.unsqueeze(0)) & causal.unsqueeze(0)

    attn_bias = (0.25 * torch.tanh(idx_scores)).to(q.dtype).masked_fill(~sel_mask, float("-inf"))
    out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_bias.unsqueeze(1))
    return mixer.o_proj(out.transpose(1, 2).reshape(B, T, D))


def _csa_step(
    mixer: CompressedSparseAttnMixer,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    guide: Optional[torch.Tensor],
    slot: Dict[str, torch.Tensor],
) -> torch.Tensor:
    B, T, D = x.shape
    H, Dh = mixer.n_heads, mixer.head_dim
    bs = mixer.block_size

    qkv = mixer.qkv(x).reshape(B, T, 3, H, Dh)
    q, k, v = qkv.unbind(dim=2)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    q, k = apply_rope(q, k, cos, sin)

    if mixer.guide_q is not None and guide is not None:
        q_sel = q + mixer.guide_q(guide).reshape(B, T, H, Dh).transpose(1, 2)
        k_sel = k + mixer.guide_k(guide).reshape(B, T, H, Dh).transpose(1, 2)
        has_guide = True
    else:
        q_sel, k_sel = q, k
        has_guide = False

    if "csa_k" in slot:
        k_full = torch.cat([slot["csa_k"], k], dim=2)
        v_full = torch.cat([slot["csa_v"], v], dim=2)
        ks_full = torch.cat([slot["csa_ks"], k_sel], dim=2)
    else:
        k_full, v_full, ks_full = k, v, k_sel
    slot["csa_k"] = k_full
    slot["csa_v"] = v_full
    slot["csa_ks"] = ks_full

    T_kv = k_full.shape[2]
    n_complete = T_kv // bs
    scale = 1.0 / math.sqrt(Dh)

    # Pool any newly completed blocks incrementally
    prev_nb = slot.get("csa_nb", 0)
    if n_complete > prev_nb:
        new_ks = ks_full[:, :, prev_nb * bs : n_complete * bs, :].reshape(B, H, n_complete - prev_nb, bs, Dh).transpose(-1, -2)
        new_v = v_full[:, :, prev_nb * bs : n_complete * bs, :].reshape(B, H, n_complete - prev_nb, bs, Dh).transpose(-1, -2)
        kc_new = mixer.k_pool(new_ks).squeeze(-1)
        if mixer.k_max_gate is not None:
            mg = torch.sigmoid(mixer.k_max_gate).to(kc_new.dtype)
            kc_new = (1.0 - mg) * kc_new + mg * new_ks.amax(dim=-1)
        vc_new = mixer.v_pool(new_v).squeeze(-1)
        if prev_nb > 0:
            slot["csa_kcmp"] = torch.cat([slot["csa_kcmp"], kc_new], dim=2)
            slot["csa_vcmp"] = torch.cat([slot["csa_vcmp"], vc_new], dim=2)
        else:
            slot["csa_kcmp"] = kc_new
            slot["csa_vcmp"] = vc_new
        slot["csa_nb"] = n_complete

    pos_q = torch.arange(T_kv - T, T_kv, device=x.device)
    q_blk = pos_q // bs  # [T]
    pos_k = torch.arange(T_kv, device=x.device)
    diff = pos_q.unsqueeze(1) - pos_k.unsqueeze(0)  # [T, T_kv]
    causal = diff >= 0
    local_tok = causal & (diff < 64)

    if n_complete > 0:
        k_cmp = slot["csa_kcmp"]
        v_cmp = slot["csa_vcmp"]
        blk_idx = torch.arange(n_complete, device=x.device)
        coarse_valid = blk_idx.unsqueeze(0) < q_blk.unsqueeze(1)  # [T, n_complete]
        scores_cmp = torch.matmul(q_sel, k_cmp.transpose(-1, -2)) * scale  # [B, H, T, n_complete]
        scores_masked = scores_cmp.masked_fill(~coarse_valid[None, None, :, :], float("-inf"))
        has_past = (q_blk > 0)[None, None, :, None]
        safe_scores = torch.where(has_past, scores_masked, torch.zeros_like(scores_masked))
        attn_cmp = F.softmax(safe_scores, dim=-1) * has_past.to(scores_cmp.dtype)
        out_cmp = torch.matmul(attn_cmp, v_cmp)

        k_past = min(max(mixer.top_k_blocks - 1, 0), n_complete)
        sel_blk = torch.zeros(B, H, T, n_complete, device=x.device, dtype=torch.bool)
        if k_past > 0:
            top_past = torch.topk(scores_masked, k=k_past, dim=-1).indices
            valid_top = top_past < q_blk[None, None, :, None]
            sel_blk.scatter_(-1, top_past, valid_top)
        past_tok_mask = sel_blk.repeat_interleave(bs, dim=-1)  # [B, H, T, n_complete*bs]
        rem = T_kv - n_complete * bs
        if rem > 0:
            past_tok_mask = F.pad(past_tok_mask, (0, rem), value=True)
        # Always include each token's own current block
        cur_blk_mask = (pos_k.unsqueeze(0) // bs) == q_blk.unsqueeze(1)
        tok_mask = (past_tok_mask | cur_blk_mask[None, None, :, :] | local_tok[None, None, :, :]) & causal[None, None, :, :]

        if has_guide:
            blk_bias = (0.25 * torch.tanh(scores_cmp)).repeat_interleave(bs, dim=-1)
            if rem > 0:
                blk_bias = F.pad(blk_bias, (0, rem), value=0.0)
            blk_bias = blk_bias.masked_fill(local_tok[None, None, :, :], 0.0)
            attn_bias = blk_bias.to(q.dtype).masked_fill(~tok_mask, float("-inf"))
            out_fine = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_bias)
        else:
            out_fine = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=tok_mask)
    else:
        out_cmp = torch.zeros_like(q)
        out_fine = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=causal[None, None, :, :])

    gates = torch.sigmoid(mixer.branch_gate(x)).reshape(B, T, H, 2).permute(0, 2, 1, 3)
    out = gates[..., 0:1] * out_cmp + gates[..., 1:2] * out_fine
    return mixer.o_proj(out.transpose(1, 2).reshape(B, T, D))


def _local_combiner_step(
    cat: torch.Tensor,
    dw_weights: torch.Tensor,
    window: int,
    combiner_phiq: bool,
    q_logits: Optional[torch.Tensor],
    slot: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Exact 12-token causal local combiner with 11-token ring buffer."""
    k_pad = window - 1
    prev = slot.get("comb_buf")
    if prev is None:
        cat_ext = cat
        pad_n = 0
    else:
        cat_ext = torch.cat([prev, cat], dim=1)
        pad_n = prev.shape[1]
    slot["comb_buf"] = cat_ext[:, -k_pad:, :].detach()

    if combiner_phiq and q_logits is not None:
        q = torch.sigmoid(q_logits) * 0.94 + 0.03
        pos_env = F.softplus(cat_ext) + 0.1
        folded = deformed_fold_window(pos_env, dw_weights, q)
        fused_ext = cat_ext + 0.25 * (folded - pos_env)
        return fused_ext[:, pad_n:, :]
    else:
        c_ct = F.pad(cat_ext.transpose(1, 2), (k_pad, 0))
        local_ext = F.conv1d(c_ct, dw_weights, groups=cat.shape[-1]).transpose(1, 2)
        return (cat_ext + 0.25 * local_ext)[:, pad_n:, :]


def _gda_step(mixer: GDAMixer, x: torch.Tensor, slot: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact O(1)-state Geometric Delta Attention recurrence (prefill or incremental decode)."""
    B, T, D = x.shape
    q, k, v, a, b, eta, gamma, delta = mixer._project(x)
    alpha, Q, W, k_tilde = compute_gda_step_operators(k, a, b, eta, gamma, delta, mode=mixer.mode)
    S0 = slot.get("gda_S")
    y, S_last = gda_recurrent_reference(q, v, alpha, Q, W, k_tilde, S0=S0)
    slot["gda_S"] = S_last.detach()
    o = y.transpose(1, 2).contiguous().view(B, T, D)
    o = F.rms_norm(o, (D,)) * F.silu(mixer.o_gate(x))
    return mixer.out_proj(o)


def _weyl_mla_step(
    mixer: WeylMLAGQAMixer | SteerableWeylMLAMixer,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_full: torch.Tensor,
    sin_full: torch.Tensor,
    slot: Dict[str, torch.Tensor],
    q_input: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """4x KV-compressed Weyl-MLA cached attention (supports Steerable q_input!): caches ONLY c_kv [B, T_kv, d_c]!"""
    B, T, D = x.shape
    H, Hkv, hd = mixer.n_heads, mixer.n_kv_heads, mixer.head_dim
    qx = x if q_input is None else q_input
    q = mixer.q_proj(qx).view(B, T, H, hd).transpose(1, 2)
    c_kv = F.rms_norm(mixer.kv_down(x), (mixer.kv_latent_dim,))

    if "mla_c" in slot:
        c_full = torch.cat([slot["mla_c"], c_kv], dim=1)
    else:
        c_full = c_kv
    slot["mla_c"] = c_full.detach()

    T_kv = c_full.shape[1]
    k_full = mixer.k_up(c_full).view(B, T_kv, Hkv, hd).transpose(1, 2)
    v_full = mixer.v_up(c_full).view(B, T_kv, Hkv, hd).transpose(1, 2)
    q, _ = apply_rope(q, q, cos, sin)
    _, k_full = apply_rope(k_full, k_full, cos_full[:, :, :T_kv, :], sin_full[:, :, :T_kv, :])

    rep = H // Hkv
    k_g = k_full.repeat_interleave(rep, dim=1) if rep > 1 else k_full
    v_g = v_full.repeat_interleave(rep, dim=1) if rep > 1 else v_full

    if T == 1:
        out = F.scaled_dot_product_attention(q, k_g, v_g, is_causal=False)
    elif T == T_kv:
        out = F.scaled_dot_product_attention(q, k_g, v_g, is_causal=True)
    else:
        pos_q = torch.arange(T_kv - T, T_kv, device=x.device)
        pos_k = torch.arange(T_kv, device=x.device)
        mask = pos_k.unsqueeze(0) <= pos_q.unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k_g, v_g, attn_mask=mask)
    return mixer.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


def _mres_csa_step(
    mixer: MultiResSlidingConvCSA,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_start: int,
    slot: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Exact incremental MultiResSlidingConvCSA: O(1) W=16 local window + strided coarse pyramid cache."""
    B, T, D = x.shape
    H, Hkv, hd = mixer.n_heads, mixer.n_kv_heads, mixer.head_dim
    rep = H // Hkv
    inv_s = 1.0 / math.sqrt(hd)

    q = mixer.q_proj(x).view(B, T, H, hd).transpose(1, 2)
    k_raw = mixer.k_proj(x)
    v_raw = mixer.v_proj(x)
    kt = k_raw.transpose(1, 2)  # [B, kv_dim, T]
    vt = v_raw.transpose(1, 2)

    # 1. Exact causal 3-token ring buffer for k_fine2 (k=2) and k_fine4 (k=4)
    prev_k3 = slot.get("mres_k_raw3")
    prev_v3 = slot.get("mres_v_raw3")
    k_ext3 = F.pad(kt, (3, 0)) if prev_k3 is None else torch.cat([prev_k3, kt], dim=2)
    v_ext3 = F.pad(vt, (3, 0)) if prev_v3 is None else torch.cat([prev_v3, vt], dim=2)
    slot["mres_k_raw3"] = k_ext3[:, :, -3:].detach()
    slot["mres_v_raw3"] = v_ext3[:, :, -3:].detach()

    k_fine = k_raw + mixer.k_fine2(k_ext3[:, :, 2:]).transpose(1, 2) + mixer.k_fine4(k_ext3).transpose(1, 2)
    v_fine = v_raw + mixer.v_fine2(v_ext3[:, :, 2:]).transpose(1, 2) + mixer.v_fine4(v_ext3).transpose(1, 2)

    k_f = k_fine.view(B, T, Hkv, hd).transpose(1, 2)
    v_f = v_fine.view(B, T, Hkv, hd).transpose(1, 2)
    q, k_f = apply_rope(q, k_f, cos, sin)
    k_f_g = k_f.repeat_interleave(rep, dim=1) if rep > 1 else k_f
    v_f_g = v_f.repeat_interleave(rep, dim=1) if rep > 1 else v_f

    # 2. O(1) local sliding window cache (keeps only last local_w - 1 tokens!)
    prev_lk = slot.get("mres_loc_k")
    prev_lv = slot.get("mres_loc_v")
    if prev_lk is not None:
        k_loc = torch.cat([prev_lk, k_f_g], dim=2)
        v_loc = torch.cat([prev_lv, v_f_g], dim=2)
        n_prev = prev_lk.shape[2]
    else:
        k_loc, v_loc = k_f_g, v_f_g
        n_prev = 0
    keep_w = max(mixer.local_w - 1, 0)
    if keep_w > 0:
        slot["mres_loc_k"] = k_loc[:, :, -keep_w:].detach()
        slot["mres_loc_v"] = v_loc[:, :, -keep_w:].detach()

    pos_q = torch.arange(pos_start, pos_start + T, device=x.device)
    pos_k = torch.arange(pos_start - n_prev, pos_start + T, device=x.device)
    diff = pos_q.unsqueeze(1) - pos_k.unsqueeze(0)
    loc_mask = (diff >= 0) & (diff < mixer.local_w)
    loc_logits = (torch.matmul(q, k_loc.transpose(-1, -2)) * inv_s).masked_fill(~loc_mask, float("-inf"))

    all_logits = [loc_logits]
    all_vs = [v_loc]

    # 3. Multi-resolution coarse strided-conv pyramid (strictly causal block emission!)
    for idx, (kc, vc, s) in enumerate(zip(mixer.k_coarse, mixer.v_coarse, mixer.strides)):
        ktail_key, vtail_key = f"mres_ktail_{idx}", f"mres_vtail_{idx}"
        kc_key, vc_key = f"mres_kc_{idx}", f"mres_vc_{idx}"
        k_cat = torch.cat([slot[ktail_key], kt], dim=2) if ktail_key in slot else kt
        v_cat = torch.cat([slot[vtail_key], vt], dim=2) if vtail_key in slot else vt
        n_new = k_cat.shape[2] // s
        if n_new > 0:
            kc_new = kc(k_cat[:, :, : n_new * s]).transpose(1, 2).view(B, n_new, Hkv, hd).transpose(1, 2)
            vc_new = vc(v_cat[:, :, : n_new * s]).transpose(1, 2).view(B, n_new, Hkv, hd).transpose(1, 2)
            if rep > 1:
                kc_new = kc_new.repeat_interleave(rep, dim=1)
                vc_new = vc_new.repeat_interleave(rep, dim=1)
            slot[kc_key] = torch.cat([slot[kc_key], kc_new], dim=2).detach() if kc_key in slot else kc_new.detach()
            slot[vc_key] = torch.cat([slot[vc_key], vc_new], dim=2).detach() if vc_key in slot else vc_new.detach()
        rem_k = k_cat[:, :, n_new * s :]
        rem_v = v_cat[:, :, n_new * s :]
        if rem_k.shape[2] > 0:
            slot[ktail_key] = rem_k.detach()
            slot[vtail_key] = rem_v.detach()
        else:
            slot.pop(ktail_key, None)
            slot.pop(vtail_key, None)

        if kc_key in slot:
            k_c = slot[kc_key]
            v_c = slot[vc_key]
            n_blk = k_c.shape[2]
            blk_ends = (torch.arange(n_blk, device=x.device) + 1) * s - 1
            c_mask = pos_q.unsqueeze(1) >= blk_ends.unsqueeze(0)
            c_logits = torch.matmul(q, k_c.transpose(-1, -2)) * inv_s + mixer.scale_bias[idx].to(q.dtype)
            c_logits = c_logits.masked_fill(~c_mask, float("-inf"))
            all_logits.append(c_logits)
            all_vs.append(v_c)

    cat_logits = torch.cat(all_logits, dim=-1)
    attn = F.softmax(cat_logits.float(), dim=-1).to(q.dtype)
    out = torch.zeros_like(q)
    offset = 0
    for lg, vv in zip(all_logits, all_vs):
        w = lg.shape[-1]
        out = out + torch.matmul(attn[..., offset : offset + w], vv)
        offset += w
    return mixer.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))


def _post120u_block_step(
    blk: PostTransformer120UQuadBlock,
    h: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    engram_raw: Optional[torch.Tensor],
    visit_idx: int,
    slot: Dict[str, torch.Tensor],
    cos_full: Optional[torch.Tensor] = None,
    sin_full: Optional[torch.Tensor] = None,
    pos_start: int = 0,
) -> torch.Tensor:
    """Exact stateful incremental inference step for RON-v5 `PostTransformer120UQuadBlock`!"""
    v = min(visit_idx, blk.max_visits - 1)
    D = blk.d_model
    dt = h.dtype

    if blk.engram_inj is not None and engram_raw is not None:
        if blk.engram_visit_limit is None or visit_idx < blk.engram_visit_limit:
            h = h + blk.engram_inj(h, engram_raw)

    x = F.rms_norm(h, (D,))
    probs = F.softmax((blk.stage_router(x) + blk.visit_bias[v].to(dt)).float(), dim=-1).to(dt)
    w = probs * math.sqrt(5.0)

    # 1. Phase-Space Weyl+DFT Broadcast
    z_w = blk.e_weyl(x, visit_idx=visit_idx)
    B_entry = blk.b_entry.get_B_dyn(x, visit_idx=visit_idx)
    x_0 = fused_bridge8_add_rmsnorm(z_w, x, B_entry, blk.alphas[v, 0], adjoint=False)

    # 2. Coupled Reciprocal Pair: Herm+PhiQ <--[Exact Adjoint (B_mf, B_mf^T) + SLN]--> Stateful Quad-Triad Mixer
    f_1 = blk.e_herm(x_0, visit_idx=visit_idx)
    B_mf, s_mf = blk.edge_mf.get_operator_and_sln(x, visit_idx=visit_idx)
    sc_mf_adj = blk.alphas[v, 1].to(dt) * (2.0 * (1.0 - s_mf))
    x_q = fused_bridge8_add_rmsnorm(f_1, x_0, B_mf, sc_mf_adj, adjoint=True)

    m = blk.mixer
    if isinstance(m, SteerableWeylMLAMixer):
        m_1 = _weyl_mla_step(
            m, x_0, cos, sin, cos_full if cos_full is not None else cos, sin_full if sin_full is not None else sin, slot, q_input=x_q
        )
    elif isinstance(m, KDAMixer):
        m_1 = _kda_step(m, x_q, slot)
    elif isinstance(m, GDAMixer):
        m_1 = _gda_step(m, x_q, slot)
    elif isinstance(m, MultiResSlidingConvCSA):
        m_1 = _mres_csa_step(m, x_q, cos, sin, pos_start, slot)
    else:
        raise NotImplementedError(f"Stateful cache not implemented for RON-v5 mixer {type(m).__name__}")

    m_alg = (2.0 * s_mf) * AdjointGaugeEdge.apply_fwd(m_1, B_mf)
    B_hq, s_hq = blk.edge_hq.get_operator_and_sln(x, visit_idx=visit_idx)
    z_q = blk.e_quat(
        fused_bridge8_add_rmsnorm(
            f_1, x + blk.alphas[v, 2].to(dt) * m_alg, B_hq, blk.alphas[v, 3].to(dt) * (2.0 * s_hq), adjoint=False
        ),
        visit_idx=visit_idx,
    )
    f_2 = blk.e_herm(
        fused_bridge8_add_rmsnorm(
            z_q, x + (0.5 * blk.alphas[v, 4].to(dt)) * m_alg, B_hq, blk.alphas[v, 4].to(dt) * (1.0 - s_hq), adjoint=True
        ),
        visit_idx=visit_idx,
    )

    # 3. Regulated Hyperbolic Split-Quaternion Readout
    B_exit = blk.b_exit.get_B_dyn(x, visit_idx=visit_idx)
    z_sq = blk.e_split(
        fused_bridge8_add_rmsnorm(0.5 * (f_2 + z_q), x, B_exit, blk.alphas[v, 5], adjoint=False),
        visit_idx=visit_idx,
    )

    # 4. Unified Construction A Phi_q Spatio-Temporal Composition
    y = w[..., 0:1] * z_w
    y = blk.comp_gates[0](y, w[..., 1:2] * m_1, visit_idx=visit_idx)
    y = blk.comp_gates[1](y, w[..., 2:3] * f_2, visit_idx=visit_idx)
    y = blk.comp_gates[2](y, w[..., 3:4] * z_q, visit_idx=visit_idx)
    y = blk.comp_gates[3](y, w[..., 4:5] * z_sq, visit_idx=visit_idx)
    return blk.out_res(h, y, visit_idx=visit_idx)


def _block_step(
    blk: RONBlock | PostTransformer120UQuadBlock,
    h: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    engram_raw: Optional[torch.Tensor],
    visit_idx: int,
    slot: Dict[str, torch.Tensor],
    cos_full: Optional[torch.Tensor] = None,
    sin_full: Optional[torch.Tensor] = None,
    pos_start: int = 0,
) -> torch.Tensor:
    if isinstance(blk, PostTransformer120UQuadBlock):
        return _post120u_block_step(
            blk, h, cos, sin, engram_raw, visit_idx, slot, cos_full=cos_full, sin_full=sin_full, pos_start=pos_start
        )
    if blk.engram_inj is not None and engram_raw is not None:
        if blk.engram_visit_limit is None or visit_idx < blk.engram_visit_limit:
            h = h + blk.engram_inj(h, engram_raw)

    norm1 = F.rms_norm(h, (blk.d_model,))
    m = blk.mixer
    if isinstance(m, (CausalSDPAMixer, CausalSWASDPAMixer)):
        mix_out = _sdpa_step(m, norm1, cos, sin, slot)
    elif isinstance(m, WeylMLAGQAMixer):
        mix_out = _weyl_mla_step(m, norm1, cos, sin, cos_full if cos_full is not None else cos, sin_full if sin_full is not None else sin, slot)
    elif isinstance(m, KDAMixer):
        mix_out = _kda_step(m, norm1, slot)
    elif isinstance(m, GDAMixer):
        mix_out = _gda_step(m, norm1, slot)
    elif isinstance(m, MultiResSlidingConvCSA):
        mix_out = _mres_csa_step(m, norm1, cos, sin, pos_start, slot)
    elif isinstance(m, CoupledKDADSAMixer):
        x_lin, x_sp = m.branch_in(norm1).chunk(2, dim=-1)
        out_lin = _kda_step(m.kda, x_lin, slot)
        out_sp = _dsa_step(m.dsa, x_sp, cos, sin, out_lin, slot)
        g = torch.sigmoid(m.branch_gate(norm1))
        cat = torch.cat([g[..., 0:1] * out_lin, g[..., 1:2] * out_sp], dim=-1)
        fused = _local_combiner_step(
            cat, m.dw_weights, m.local_window, m.combiner_phiq, getattr(m, "q_logits", None), slot
        )
        mix_out = m.out_proj(fused)
    elif isinstance(m, CoupledMamba3CSAMixer):
        x_ssm, x_sp = m.branch_in(norm1).chunk(2, dim=-1)
        out_ssm = _mamba3_step(m.mamba3, x_ssm, slot)
        out_sp = _csa_step(m.csa, x_sp, cos, sin, out_ssm, slot)
        g = torch.sigmoid(m.branch_gate(norm1))
        cat = torch.cat([g[..., 0:1] * out_ssm, g[..., 1:2] * out_sp], dim=-1)
        fused = _local_combiner_step(
            cat, m.dw_weights, m.local_window, m.combiner_phiq, getattr(m, "q_logits", None), slot
        )
        mix_out = m.out_proj(fused)
    else:
        raise NotImplementedError(f"Stateful cache not implemented for mixer type {type(m).__name__}")

    if blk.mix_res_gate is not None:
        h = blk.mix_res_gate(h, mix_out, visit_idx=visit_idx)
    elif blk.visit_mix_scale is not None:
        v = min(visit_idx, blk.visit_mix_scale.shape[0] - 1)
        h = h + blk.visit_mix_scale[v].to(mix_out.dtype) * mix_out
    else:
        h = h + mix_out

    norm2 = F.rms_norm(h, (blk.d_model,))
    if getattr(blk.ffn, "needs_context", False):
        ffn_out = blk.ffn(norm2, visit_idx=visit_idx, engram_raw=engram_raw, mix_out=mix_out)
    else:
        ffn_out = blk.ffn(norm2, visit_idx=visit_idx)

    if blk.ffn_res_gate is not None:
        h = blk.ffn_res_gate(h, ffn_out, visit_idx=visit_idx)
    elif blk.visit_ffn_scale is not None:
        v = min(visit_idx, blk.visit_ffn_scale.shape[0] - 1)
        h = h + blk.visit_ffn_scale[v].to(ffn_out.dtype) * ffn_out
    else:
        h = h + ffn_out
    return h


@torch.no_grad()
def forward_cached(
    model: RONModel,
    input_ids: torch.Tensor,
    cache: Optional[RONInferenceCache] = None,
) -> Tuple[torch.Tensor, RONInferenceCache]:
    """Run stateful prefill (`T >= 1`) or incremental decode (`T == 1`) for static or looped RONModel."""
    if cache is None:
        cache = RONInferenceCache()
    B, T = input_ids.shape
    h = model.tok_emb(input_ids)
    total_len = cache.pos + T
    cos_full, sin_full = model._get_rope(total_len, h.device, h.dtype)
    cos = cos_full[:, :, cache.pos : total_len, :]
    sin = sin_full[:, :, cache.pos : total_len, :]
    engram_raw = _engram_step(model, input_ids, cache)

    cfg = model.cfg
    L = cfg.n_layers
    pos_start = cache.pos

    def _run(blk: RONBlock, h_in: torch.Tensor, idx: int, rep: int) -> torch.Tensor:
        return _block_step(
            blk, h_in, cos, sin, engram_raw, rep, cache.get_slot(idx, rep),
            cos_full=cos_full, sin_full=sin_full, pos_start=pos_start,
        )

    if cfg.routing_mode == "static":
        for i, blk in enumerate(model.blocks):
            h = _run(blk, h, i, 0)
    elif cfg.routing_mode == "loop":
        R = cfg.loop_repeats
        lm = cfg.loop_mode
        if lm == "twin_full":
            half = L // 2
            for rep in range(R):
                for i in range(0, half):
                    h = _run(model.blocks[i], h, i, rep)
            for rep in range(R):
                for i in range(half, L):
                    h = _run(model.blocks[i], h, i, rep)
        elif lm == "quad_triad":
            g_sz = L // 4
            for g in range(4):
                lo = g * g_sz
                hi = lo + g_sz
                for rep in range(R):
                    for i in range(lo, hi):
                        h = _run(model.blocks[i], h, i, rep)
        elif lm == "macro_loop":
            pat = model.cfg.macro_block_pattern
            g_sz = len(pat) if pat else (L // 4)
            n_groups = L // g_sz
            for g in range(n_groups):
                lo = g * g_sz
                hi = lo + g_sz
                for rep in range(R):
                    for i in range(lo, hi):
                        h = _run(model.blocks[i], h, i, rep)
        elif lm == "twin":
            mid_lo, mid_hi = L // 2 - 1, L // 2
            h = _run(model.blocks[0], h, 0, 0)
            for rep in range(R):
                for i in range(1, mid_lo):
                    h = _run(model.blocks[i], h, i, rep)
            h = _run(model.blocks[mid_lo], h, mid_lo, 0)
            h = _run(model.blocks[mid_hi], h, mid_hi, 0)
            for rep in range(R):
                for i in range(mid_hi + 1, L - 1):
                    h = _run(model.blocks[i], h, i, rep)
            h = _run(model.blocks[L - 1], h, L - 1, 0)
        elif lm == "upper":
            mid_lo = L // 2 - 1
            for i in range(0, mid_lo):
                h = _run(model.blocks[i], h, i, 0)
            for rep in range(R):
                for i in range(mid_lo, L - 1):
                    h = _run(model.blocks[i], h, i, rep)
            h = _run(model.blocks[L - 1], h, L - 1, 0)
        elif lm == "micro":
            for i in range(L):
                for rep in range(R):
                    h = _run(model.blocks[i], h, i, rep)
        else:
            # middle
            h = _run(model.blocks[0], h, 0, 0)
            for rep in range(R):
                for i in range(1, L - 1):
                    h = _run(model.blocks[i], h, i, rep)
            h = _run(model.blocks[L - 1], h, L - 1, 0)
    else:
        raise NotImplementedError("Stateful cache supports routing_mode='static' and 'loop'")

    cache.pos = total_len
    h = F.rms_norm(h, (cfg.d_model,))
    logits = model.lm_head(h)
    return logits, cache
