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


def _block_step(
    blk: RONBlock,
    h: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    engram_raw: Optional[torch.Tensor],
    visit_idx: int,
    slot: Dict[str, torch.Tensor],
) -> torch.Tensor:
    if blk.engram_inj is not None and engram_raw is not None:
        h = h + blk.engram_inj(h, engram_raw)

    norm1 = F.rms_norm(h, (blk.d_model,))
    m = blk.mixer
    if isinstance(m, (CausalSDPAMixer, CausalSWASDPAMixer)):
        mix_out = _sdpa_step(m, norm1, cos, sin, slot)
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
    if cfg.routing_mode == "static":
        for i, blk in enumerate(model.blocks):
            h = _block_step(blk, h, cos, sin, engram_raw, 0, cache.get_slot(i, 0))
    elif cfg.routing_mode == "loop":
        R = cfg.loop_repeats
        lm = cfg.loop_mode
        if lm == "twin_full":
            half = L // 2
            for rep in range(R):
                for i in range(0, half):
                    h = _block_step(model.blocks[i], h, cos, sin, engram_raw, rep, cache.get_slot(i, rep))
            for rep in range(R):
                for i in range(half, L):
                    h = _block_step(model.blocks[i], h, cos, sin, engram_raw, rep, cache.get_slot(i, rep))
        elif lm == "twin":
            mid_lo, mid_hi = L // 2 - 1, L // 2
            h = _block_step(model.blocks[0], h, cos, sin, engram_raw, 0, cache.get_slot(0, 0))
            for rep in range(R):
                for i in range(1, mid_lo):
                    h = _block_step(model.blocks[i], h, cos, sin, engram_raw, rep, cache.get_slot(i, rep))
            h = _block_step(model.blocks[mid_lo], h, cos, sin, engram_raw, 0, cache.get_slot(mid_lo, 0))
            h = _block_step(model.blocks[mid_hi], h, cos, sin, engram_raw, 0, cache.get_slot(mid_hi, 0))
            for rep in range(R):
                for i in range(mid_hi + 1, L - 1):
                    h = _block_step(model.blocks[i], h, cos, sin, engram_raw, rep, cache.get_slot(i, rep))
            h = _block_step(model.blocks[L - 1], h, cos, sin, engram_raw, 0, cache.get_slot(L - 1, 0))
        elif lm == "upper":
            mid_lo = L // 2 - 1
            for i in range(0, mid_lo):
                h = _block_step(model.blocks[i], h, cos, sin, engram_raw, 0, cache.get_slot(i, 0))
            for rep in range(R):
                for i in range(mid_lo, L - 1):
                    h = _block_step(model.blocks[i], h, cos, sin, engram_raw, rep, cache.get_slot(i, rep))
            h = _block_step(model.blocks[L - 1], h, cos, sin, engram_raw, 0, cache.get_slot(L - 1, 0))
        elif lm == "micro":
            for i in range(L):
                for rep in range(R):
                    h = _block_step(model.blocks[i], h, cos, sin, engram_raw, rep, cache.get_slot(i, rep))
        else:
            # middle
            h = _block_step(model.blocks[0], h, cos, sin, engram_raw, 0, cache.get_slot(0, 0))
            for rep in range(R):
                for i in range(1, L - 1):
                    h = _block_step(model.blocks[i], h, cos, sin, engram_raw, rep, cache.get_slot(i, rep))
            h = _block_step(model.blocks[L - 1], h, cos, sin, engram_raw, 0, cache.get_slot(L - 1, 0))
    else:
        raise NotImplementedError("Stateful cache supports routing_mode='static' and 'loop'")

    cache.pos = total_len
    h = F.rms_norm(h, (cfg.d_model,))
    logits = model.lm_head(h)
    return logits, cache
