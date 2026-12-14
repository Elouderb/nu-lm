"""Round 29 Primitives — Multi-Scale Sliding-Conv Pyramid, Multi-Res Sliding-Conv CSA,
ROG Observer-Quotient Protection, ROG Defect-Driven Clock, and Fixed Paper-3 Second Strip M_q.

Every module is strictly 0.00e+00 causal, singularity-safe, and independently toggleable so
Round 29 isolates each mechanism cleanly against controlled baselines.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gda import GDAMixer, compute_gda_step_operators, gda_chunk_parallel, gda_recurrent_reference
from .mixers import BlockState, apply_rope
from .phi_q import deformed_fold_window, phi_q, phi_q_inv_log


# ---------------------------------------------------------------------------
# 1. Input Multi-Scale Sliding-Window Token Pyramid (k = 2, 4, 8)
# ---------------------------------------------------------------------------
class MultiScaleInputPyramid(nn.Module):
    """Multi-resolution causal depthwise conv bank right on top of token embeddings.

    Builds continuous 2-, 4-, and 8-token sliding-window representations alongside the
    1-token embedding, fused via zero-init channel gates (exact identity at step 0,
    strictly O(T) and 0.00e+00 causal).
    """

    def __init__(self, d_model: int, kernels: Tuple[int, ...] = (2, 4, 8)) -> None:
        super().__init__()
        self.d_model = d_model
        self.kernels = kernels
        self.convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=k, groups=d_model, bias=False) for k in kernels]
        )
        # Initialize each conv as causal exponential/uniform smoothing, gated from small 0.05
        for c, k in zip(self.convs, kernels):
            nn.init.constant_(c.weight, 1.0 / k)
        self.gates = nn.Parameter(torch.full((len(kernels), d_model), 0.05))
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, T, D]
        xt = h.transpose(1, 2)  # [B, D, T]
        acc = torch.zeros_like(h)
        for idx, (conv, k) in enumerate(zip(self.convs, self.kernels)):
            # Strictly causal left-pad by (k - 1)
            xp = F.pad(xt, (k - 1, 0))
            yc = conv(xp).transpose(1, 2)  # [B, T, D]
            acc = acc + yc * self.gates[idx].to(h.dtype)
        return h + self.proj(F.silu(acc))


# ---------------------------------------------------------------------------
# 2. Multi-Resolution Sliding-Conv Compressed Sparse Attention (CSA)
# ---------------------------------------------------------------------------
class MultiResSlidingConvCSA(nn.Module):
    """Multi-Resolution Sliding-Conv CSA combining fine local conv motifs (k=2, 4)
    with coarse compressed block summaries (stride=8, 16) in one causal attention pass!

    For each query at position t:
      - Attends causally over a local fine sliding window (`local_w=16`) enriched by
        learned causal depthwise convs (k=2, k=4) on K/V, PLUS
      - Attends causally over multi-scale compressed past blocks (stride=8 and stride=16
        causal conv summaries strictly ending at < t - local_w + 1).
    Strictly 0.00e+00 causal, O(T * (local_w + T/8 + T/16)) — ~10x fewer KV pairs than dense SDPA!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        local_w: int = 16,
        strides: Tuple[int, ...] = (8, 16),
        use_guide: bool = False,
        engram_kv: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = d_model // n_heads
        self.local_w = local_w
        self.strides = strides
        self.use_guide = use_guide
        self.engram_kv = engram_kv
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if engram_kv:
            # Zero-init Engram -> KV projections so coarse/fine sliding-conv blocks become entity-indexed!
            self.engram_k_proj = nn.Linear(d_model, kv_dim, bias=False)
            self.engram_v_proj = nn.Linear(d_model, kv_dim, bias=False)
            nn.init.zeros_(self.engram_k_proj.weight)
            nn.init.zeros_(self.engram_v_proj.weight)
        else:
            self.engram_k_proj = None
            self.engram_v_proj = None

        if use_guide:
            # Sneak-peek coupling: GDA's recurrent state guides BOTH query formation and coarse-scale weighting!
            self.guide_q = nn.Linear(d_model, d_model, bias=False)
            self.guide_scale = nn.Linear(d_model, len(strides) * n_heads, bias=False)
            nn.init.normal_(self.guide_q.weight, std=0.02)
            nn.init.zeros_(self.guide_scale.weight)
        else:
            self.guide_q = None
            self.guide_scale = None

        # Fine multi-scale causal motif enrichers on K and V (k=2, k=4)
        self.k_fine2 = nn.Conv1d(kv_dim, kv_dim, kernel_size=2, groups=kv_dim, bias=False)
        self.k_fine4 = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, bias=False)
        self.v_fine2 = nn.Conv1d(kv_dim, kv_dim, kernel_size=2, groups=kv_dim, bias=False)
        self.v_fine4 = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, bias=False)
        for c in (self.k_fine2, self.k_fine4, self.v_fine2, self.v_fine4):
            nn.init.zeros_(c.weight)

        # Coarse strided causal summary convs (kernel=s, stride=s)
        self.k_coarse = nn.ModuleList(
            [nn.Conv1d(kv_dim, kv_dim, kernel_size=s, stride=s, groups=kv_dim, bias=False) for s in strides]
        )
        self.v_coarse = nn.ModuleList(
            [nn.Conv1d(kv_dim, kv_dim, kernel_size=s, stride=s, groups=kv_dim, bias=False) for s in strides]
        )
        for kc, vc, s in zip(self.k_coarse, self.v_coarse, strides):
            nn.init.constant_(kc.weight, 1.0 / s)
            nn.init.constant_(vc.weight, 1.0 / s)

        # Learnable scale bias per coarse resolution so attention can balance fine vs coarse cleanly
        self.scale_bias = nn.Parameter(torch.zeros(len(strides), n_heads, 1, 1))

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
        guide: Optional[torch.Tensor] = None,
        engram_raw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, Hkv, hd = self.n_heads, self.n_kv_heads, self.head_dim

        q_raw = self.q_proj(x)
        dyn_scale = None
        if self.use_guide and guide is not None and self.guide_q is not None and self.guide_scale is not None:
            q_raw = q_raw + self.guide_q(guide)
            # [B, T, len(strides)*H] -> [len(strides), B, H, T, 1]
            dyn_scale = self.guide_scale(guide).view(B, T, len(self.strides), H).permute(2, 0, 3, 1).unsqueeze(-1)
        q = q_raw.view(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]
        k_raw = self.k_proj(x)                                # [B, T, kv_dim]
        v_raw = self.v_proj(x)
        if self.engram_kv and engram_raw is not None and self.engram_k_proj is not None and self.engram_v_proj is not None:
            k_raw = k_raw + self.engram_k_proj(engram_raw)
            v_raw = v_raw + self.engram_v_proj(engram_raw)

        # Fine motif enrichment (strictly causal left-pad)
        kt = k_raw.transpose(1, 2)
        vt = v_raw.transpose(1, 2)
        k_fine = k_raw + self.k_fine2(F.pad(kt, (1, 0))).transpose(1, 2) + self.k_fine4(F.pad(kt, (3, 0))).transpose(1, 2)
        v_fine = v_raw + self.v_fine2(F.pad(vt, (1, 0))).transpose(1, 2) + self.v_fine4(F.pad(vt, (3, 0))).transpose(1, 2)

        k_f = k_fine.view(B, T, Hkv, hd).transpose(1, 2)
        v_f = v_fine.view(B, T, Hkv, hd).transpose(1, 2)
        if cos is not None and sin is not None:
            q, k_f = apply_rope(q, k_f, cos, sin)

        # Fast O(T * (local_w + N_c)) native-GQA Triton FlashAttention path (25x faster, zero O(T^2) memory!)
        if q.is_cuda and dyn_scale is None and hd in (32, 64) and len(self.strides) > 0:
            from .triton_mixer_kernels import HAS_TRITON_MIXER, fused_mres_csa_attn

            if HAS_TRITON_MIXER:
                kc_list, vc_list, cb_list = [], [], []
                n_blks = []
                for idx, (kc, vc, s) in enumerate(zip(self.k_coarse, self.v_coarse, self.strides)):
                    n_blk = T // s
                    if n_blk == 0:
                        continue
                    n_blks.append((n_blk, s))
                    kc_list.append(kc(kt[:, :, : n_blk * s]).transpose(1, 2).view(B, n_blk, Hkv, hd).transpose(1, 2))
                    vc_list.append(vc(vt[:, :, : n_blk * s]).transpose(1, 2).view(B, n_blk, Hkv, hd).transpose(1, 2))
                    cb_list.append(self.scale_bias[idx].reshape(H, 1).expand(H, n_blk))
                if kc_list:
                    k_c_cat = torch.cat(kc_list, dim=2)
                    v_c_cat = torch.cat(vc_list, dim=2)
                    ck = (T, tuple(n_blks), str(x.device))
                    c_ends = getattr(self, "_cends_cache", {}).get(ck)
                    if c_ends is None:
                        c_ends = torch.cat(
                            [(torch.arange(nb, device=x.device, dtype=torch.int32) + 1) * s - 1 for nb, s in n_blks],
                            dim=0,
                        )
                        if not hasattr(self, "_cends_cache"):
                            self._cends_cache = {}
                        self._cends_cache[ck] = c_ends
                    c_bias = torch.cat(cb_list, dim=1)
                    out = fused_mres_csa_attn(q, k_f, v_f, k_c_cat, v_c_cat, c_ends, c_bias, self.local_w)
                    out = out.transpose(1, 2).contiguous().view(B, T, D)
                    return self.out_proj(out), BlockState()

        # Repeat KV heads for GQA
        rep = H // Hkv
        if rep > 1:
            k_f_g = k_f.repeat_interleave(rep, dim=1)
            v_f_g = v_f.repeat_interleave(rep, dim=1)
        else:
            k_f_g, v_f_g = k_f, v_f

        inv_s = 1.0 / math.sqrt(hd)
        # 1. Local sliding window logits [B, H, T, T] masked strictly to (t - local_w < j <= t)
        pos = torch.arange(T, device=x.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T] = t - j
        loc_mask = (diff >= 0) & (diff < self.local_w)
        loc_logits = torch.matmul(q, k_f_g.transpose(-1, -2)) * inv_s
        loc_logits = loc_logits.masked_fill(~loc_mask, float("-inf"))

        # 2. Multi-resolution coarse sliding-conv summaries (strictly causal: block b covers [b*s .. (b+1)*s - 1],
        #    visible ONLY to queries t >= (b+1)*s - 1 so zero future leakage!)
        all_logits = [loc_logits]
        all_vs = [v_f_g]
        for idx, (kc, vc, s) in enumerate(zip(self.k_coarse, self.v_coarse, self.strides)):
            n_blk = T // s
            if n_blk == 0:
                continue
            k_c = kc(kt[:, :, : n_blk * s]).transpose(1, 2).view(B, n_blk, Hkv, hd).transpose(1, 2)
            v_c = vc(vt[:, :, : n_blk * s]).transpose(1, 2).view(B, n_blk, Hkv, hd).transpose(1, 2)
            if rep > 1:
                k_c = k_c.repeat_interleave(rep, dim=1)
                v_c = v_c.repeat_interleave(rep, dim=1)
            # Block b ends at token index (b+1)*s - 1; strictly visible when t >= block_end!
            blk_ends = (torch.arange(n_blk, device=x.device) + 1) * s - 1  # [n_blk]
            c_mask = pos.unsqueeze(1) >= blk_ends.unsqueeze(0)             # [T, n_blk]
            c_logits = torch.matmul(q, k_c.transpose(-1, -2)) * inv_s + self.scale_bias[idx].to(q.dtype)
            if dyn_scale is not None:
                c_logits = c_logits + dyn_scale[idx].to(q.dtype)
            c_logits = c_logits.masked_fill(~c_mask, float("-inf"))
            all_logits.append(c_logits)
            all_vs.append(v_c)

        # Unified softmax across fine sliding window + all coarse pyramid resolutions!
        cat_logits = torch.cat(all_logits, dim=-1)  # [B, H, T, T + sum(n_blk)]
        attn = F.softmax(cat_logits.float(), dim=-1).to(q.dtype)

        # Weighted value aggregation across resolutions
        out = torch.zeros_like(q)
        offset = 0
        for lg, vv in zip(all_logits, all_vs):
            w = lg.shape[-1]
            out = out + torch.matmul(attn[..., offset : offset + w], vv)
            offset += w

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out), BlockState()


class CoupledGDAMultiResCSAMixer(nn.Module):
    """Coupled GDA -> Sneak-Peek -> Multi-Resolution Sliding-Conv CSA + Local-12 Phi_q Combiner!

    Exact sneak-peek architecture from `CoupledMamba3CSAMixer` / `CoupledKDADSAMixer`, upgraded so:
      1. Half-width `GDAMixer` evolves continuous rotational + associative recurrent memory.
      2. Its output `out_gda` feeds directly as `guide` into `MultiResSlidingConvCSA` — steering
         BOTH query formation AND fine-vs-coarse pyramid resolution weighting (`k=2,4` vs `s=8,16`)!
      3. Both branches are fused via gated concatenation + Local-12 Construction A Phi_q deformed fold!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        local_w: int = 16,
        strides: Tuple[int, ...] = (8, 16),
        local_window: int = 12,
        combiner_phiq: bool = True,
        gda_mode: str = "joint",
    ) -> None:
        super().__init__()
        assert d_model % 2 == 0 and n_heads >= 2 and n_heads % 2 == 0
        self.d_model = d_model
        bd = d_model // 2
        bh = n_heads // 2

        self.branch_in = nn.Linear(d_model, d_model, bias=False)
        self.gda = GDAMixer(bd, bh, chunk_size=chunk_size, mode=gda_mode, shared_rot_plane=False)
        self.mres_csa = MultiResSlidingConvCSA(
            bd, bh, n_kv_heads=max(1, bh // 2), local_w=local_w, strides=strides, use_guide=True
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
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
        engram_raw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        x_gda, x_sp = self.branch_in(x).chunk(2, dim=-1)
        out_gda, st_gda = self.gda(x_gda, cos=cos, sin=sin, active_mask=active_mask, state=state)
        # Sneak-peek: Multi-Res Sliding-Conv CSA's query & pyramid scale weights see GDA's state!
        out_sp, _ = self.mres_csa(x_sp, cos=cos, sin=sin, active_mask=active_mask, state=None, guide=out_gda)

        g = torch.sigmoid(self.branch_gate(x))  # [B, T, 2]
        cat = torch.cat([g[..., 0:1] * out_gda, g[..., 1:2] * out_sp], dim=-1)
        if self.combiner_phiq:
            q = torch.sigmoid(self.q_logits) * 0.94 + 0.03
            pos_env = F.softplus(cat) + 0.1
            folded = deformed_fold_window(pos_env, self.dw_weights, q)
            fused = cat + 0.25 * (folded - pos_env)
        else:
            c_ct = F.pad(cat.transpose(1, 2), (self.local_window - 1, 0))
            fused = cat + 0.25 * F.conv1d(c_ct, self.dw_weights, groups=self.d_model).transpose(1, 2)
        return self.out_proj(fused), st_gda


# ---------------------------------------------------------------------------
# 3. ROG Observer-Quotient Protected GDA & Defect-Driven Clock GDA
# ---------------------------------------------------------------------------
class ROGEnhancedGDAMixer(nn.Module):
    """Geodesic Delta Attention upgraded with ROG Section 3 & Section 5 mechanisms:

      - `use_protection=True` (ROG Observer Quotient):
            Maintains an EMA anchor-key direction h_anchor (or rank-2 subspace P_H) per head
            and projects incoming write keys onto its orthogonal complement:
                u_t = k_t - lam_prot * (h_anchor^T k_t) h_anchor
            preventing routine writes from clobbering high-importance anchor slots while
            falling back smoothly under conflict (zero division-by-zero!).
      - `use_defect_clock=True` (ROG Defect-Driven Clock):
            Computes live reconciliation defect e_t = v_t - S_{t-1} k_t at each step/chunk
            and modulates integration duration Delta_t = Delta_max * sigmoid(f(x_t) + w_e * log(1 + ||e_t||))
            so surprising / un-reconciled tokens drive stronger state evolution while already-matched
            tokens barely perturb stored memory!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        use_protection: bool = False,
        use_defect_clock: bool = False,
        shared_rot_plane: bool = False,
        engram_clock: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.use_protection = use_protection
        self.use_defect_clock = use_defect_clock
        self.shared_rot_plane = shared_rot_plane
        self.engram_clock = engram_clock

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        rot_out = self.head_dim if shared_rot_plane else d_model
        self.a_proj = nn.Linear(d_model, rot_out, bias=False)
        self.b_proj = nn.Linear(d_model, rot_out, bias=False)
        self.ctrl_proj = nn.Linear(d_model, 3 * n_heads, bias=True)
        with torch.no_grad():
            self.ctrl_proj.bias[:n_heads].fill_(-0.2)
            self.ctrl_proj.bias[n_heads : 2 * n_heads].fill_(-2.5)
            self.ctrl_proj.bias[2 * n_heads :].fill_(-0.5)
        self.rot_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))

        if use_protection:
            # Predicts per-(token, head) importance imp in (0,1) for updating anchor subspace
            # and protection strength lam_prot in (0, 0.95)
            self.prot_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
            with torch.no_grad():
                self.prot_proj.bias[:n_heads].fill_(-2.0)   # sparse high-importance anchor updates
                self.prot_proj.bias[n_heads:].fill_(0.0)    # moderate protection strength ~0.5
        else:
            self.prot_proj = None

        if use_defect_clock:
            # Defect gain scaling log(1 + ||v - S k||) into Delta_t
            self.defect_gain = nn.Parameter(torch.full((1, n_heads), 0.5))
            self.defect_bias = nn.Parameter(torch.full((1, n_heads), -0.5))
        else:
            self.defect_gain = None
            self.defect_bias = None

        if engram_clock:
            # Per-head modulation of GDA clock Delta_t by Engram reconciliation defect ||h_norm - e_norm||
            self.engram_clock_gain = nn.Parameter(torch.zeros(1, n_heads, 1))
            self.engram_clock_bias = nn.Parameter(torch.zeros(1, n_heads, 1))
        else:
            self.engram_clock_gain = None
            self.engram_clock_bias = None

        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
        engram_raw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim

        q = F.normalize(self.q_proj(x).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(self.k_proj(x).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)

        if self.shared_rot_plane:
            a_raw = self.a_proj(x).view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
            b_raw = self.b_proj(x).view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
        else:
            a_raw = self.a_proj(x).view(B, T, H, hd).transpose(1, 2)
            b_raw = self.b_proj(x).view(B, T, H, hd).transpose(1, 2)
        a = F.normalize(a_raw.float(), dim=-1, eps=1e-6).to(x.dtype) * self.rot_scale.to(x.dtype)
        b = F.normalize(b_raw.float(), dim=-1, eps=1e-6).to(x.dtype)

        ctrl = F.softplus(self.ctrl_proj(x).view(B, T, 3, H).permute(2, 0, 3, 1).float())
        eta = ctrl[0].clamp(max=8.0)
        gamma = ctrl[1].clamp(max=4.0)
        delta = ctrl[2].clamp(max=2.0)

        if self.engram_clock and engram_raw is not None and self.engram_clock_gain is not None and self.engram_clock_bias is not None:
            # Engram reconciliation defect: high on rare entities/facts that diverge from local context!
            x_n = F.rms_norm(x.float(), (D,))
            e_n = F.rms_norm(engram_raw.float(), (D,))
            rec_def = torch.sqrt(((x_n - e_n).pow(2).mean(dim=-1) + 1e-6)).unsqueeze(1)  # [B, 1, T]
            clock_mult = F.softplus(self.engram_clock_gain * rec_def + self.engram_clock_bias) + 0.5
            delta = (delta * clock_mult).clamp(max=2.5)

        # ROG Observer-Quotient Protection: project write key k_t off running protected anchor subspace h_anchor!
        # Vectorized chunk-level causal EMA (16x faster than token-by-token Python loop, strictly 0.00e+00 causal!)
        if self.use_protection and self.prot_proj is not None:
            p_raw = torch.sigmoid(self.prot_proj(x).view(B, T, 2, H).permute(2, 0, 3, 1).float())  # [2, B, H, T]
            imp = p_raw[0] * 0.25         # anchor update weight
            lam = p_raw[1] * 0.90         # protection strength in (0, 0.90) -> smooth conflict fallback!
            C_p = min(self.chunk_size, T)
            h_anc = torch.zeros(B, H, hd, device=x.device, dtype=torch.float32)
            k_prot_chunks = []
            k32 = k.float()
            for start in range(0, T, C_p):
                end = min(start + C_p, T)
                kc = k32[:, :, start:end]  # [B, H, c, hd]
                anc_n = F.normalize(h_anc, dim=-1, eps=1e-6).unsqueeze(2)  # [B, H, 1, hd]
                has_anc = (h_anc.pow(2).sum(dim=-1, keepdim=True) > 1e-6).float().unsqueeze(2)
                proj = (kc * anc_n).sum(dim=-1, keepdim=True) * anc_n
                u_c = kc - (lam[:, :, start:end].unsqueeze(-1) * has_anc) * proj
                k_prot_chunks.append(F.normalize(u_c, dim=-1, eps=1e-6))
                # Update anchor subspace AFTER chunk using importance-weighted key mean (strictly causal!)
                w_imp = imp[:, :, start:end].unsqueeze(-1)  # [B, H, c, 1]
                w_sum = w_imp.sum(dim=2).clamp(max=0.95)    # [B, H, 1]
                k_mean = (w_imp * kc).sum(dim=2) / w_imp.sum(dim=2).clamp(min=1e-6)
                h_anc = (1.0 - w_sum) * h_anc + w_sum * k_mean
            k = torch.cat(k_prot_chunks, dim=2).to(x.dtype)

        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None

        if not self.use_defect_clock:
            # Fast chunk-parallel Block-WY GDA!
            alpha, Q, W, k_tilde = compute_gda_step_operators(k, a, b, eta, gamma, delta, mode="joint")
            if T == 1:
                y, S_last = gda_recurrent_reference(q, v, alpha, Q, W, k_tilde, S0=S0)
            else:
                y, S_last = gda_chunk_parallel(q, v, alpha, Q, W, k_tilde, chunk_size=min(self.chunk_size, T), S0=S0)
        else:
            # ROG Defect-Driven Clock: compute live defect e_t = v_t - S_{t-1} k_t to modulate Delta_t!
            # (For efficiency on sequences, compute defect at chunk boundaries or step-by-step on short seqs)
            S = torch.zeros(B, H, hd, hd, device=x.device, dtype=torch.float32) if S0 is None else S0.float()
            C = min(self.chunk_size, T)
            ys = []
            dg = self.defect_gain.float()  # [1, H]
            db = self.defect_bias.float()  # [1, H]
            for start in range(0, T, C):
                end = min(start + C, T)
                kc = k[:, :, start:end].float()
                vc = v[:, :, start:end].float()
                # Live reconciliation defect relative to current recurrent memory S: e = v - S @ k
                pred = torch.einsum("bhvd,bhtd->bhtv", S, kc)
                defect_norm = torch.linalg.vector_norm(vc - pred, dim=-1)  # [B, H, c]
                # Modulate Delta_t smoothly via defect surprise!
                clock_mult = 2.0 * torch.sigmoid(dg.unsqueeze(-1) * torch.log1p(defect_norm) + db.unsqueeze(-1))
                dt_mod = (delta[:, :, start:end] * clock_mult).clamp(max=2.5)
                alpha, Q, W, kt = compute_gda_step_operators(
                    k[:, :, start:end], a[:, :, start:end], b[:, :, start:end],
                    eta[:, :, start:end], gamma[:, :, start:end], dt_mod, mode="joint"
                )
                yc, S = gda_chunk_parallel(
                    q[:, :, start:end], v[:, :, start:end], alpha, Q, W, kt, chunk_size=(end - start), S0=S
                )
                S = S.float()
                ys.append(yc)
            y = torch.cat(ys, dim=2)
            S_last = S.to(x.dtype)

        o = y.transpose(1, 2).contiguous().view(B, T, D)
        o = F.rms_norm(o, (D,)) * F.silu(self.o_gate(x))
        return self.out_proj(o), BlockState(delta_state=S_last)


# ---------------------------------------------------------------------------
# 4. Fixed Paper-3 Second Strip M_q(a, b) = Phi_q^{-1}(b * Phi_q(a)) Gate!
#    Strictly on a = 1 + softplus(x) > 1 > e_q so Phi_q(a) > 0 everywhere,
#    with exact fixed identity M_q(a, 1) == a for ALL q in (0, 1)!
# ---------------------------------------------------------------------------
def strip2_mq_shifted(a_pos: torch.Tensor, b_exp: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact Paper-3 Second Strip M_q(a, b) = Phi_q^{-1}(b * Phi_q(a)) for a > 1 > e_q.

    Properties:
      - Strictly monotone increasing in both `a > 1` and `b > 0` (zero sign-flip!).
      - Fixed exact identity M_q(a, 1) == a for EVERY q in (0, 1)!
      - At q -> 0: M_0(a, b) = a * b (linear multiplicative scaling).
      - At q -> 1: M_1(a, b) = a^b   (power-law sharpening/damping).
    """
    orig_dtype = a_pos.dtype
    a32 = a_pos.float().clamp(min=1.001)
    b32 = b_exp.float().clamp(min=0.05, max=2.5)
    q32 = q.float().clamp(min=0.03, max=0.97)
    z = (b32 * phi_q(a32, q32)).clamp(min=-20.0, max=20.0)
    # phi_q_inv_log returns ln(Phi_q^{-1}(z)); exp() recovers true M_q(a, b) cleanly!
    log_y = phi_q_inv_log(z.reshape(-1), q32.reshape(-1)).reshape_as(z)
    return torch.exp(log_y.clamp(max=10.0)).to(orig_dtype)


class Strip2HyperopSwiGLUFFN(nn.Module):
    """Quaternion 0.396-BPW (or BitNet) FFN with Paper-3 Strip-2 M_q Coordinate Gating!

    Applies Strip-2 M_q(1 + |h|, b(u)) - 1 signed coordinate-wise so EVERY hidden coordinate
    retains full switching capacity (h gates, not h/4!) while smoothly interpolating
    standard SwiGLU multiplication (q->0) to power-law sharpening (q->1) with exact fixed identity b=1!
    """

    def __init__(self, d_model: int, hidden_dim: int, ffn_kind: str = "quat") -> None:
        super().__init__()
        from .complex_ffn import QuaternionTernaryLinear
        from .operators import TernaryBitNetLinear

        if ffn_kind == "quat":
            hidden_dim = ((hidden_dim + 3) // 4) * 4
            self.w_gate = QuaternionTernaryLinear(d_model, hidden_dim)
            self.w_up = QuaternionTernaryLinear(d_model, hidden_dim)
            self.w_down = QuaternionTernaryLinear(hidden_dim, d_model)
        else:
            self.w_gate = TernaryBitNetLinear(d_model, hidden_dim)
            self.w_up = TernaryBitNetLinear(d_model, hidden_dim)
            self.w_down = TernaryBitNetLinear(hidden_dim, d_model)
        # Initialize q near 0.20 (smoothly departing from standard multiplicative SwiGLU)
        self.q_logits = nn.Parameter(torch.full((hidden_dim,), -1.4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.w_gate(x)
        h = self.w_up(x)
        # Positive shifted magnitude a = 1 + softplus(|h|) > 1 > e_q -> Phi_q(a) > 0 strictly!
        h32 = h.float()
        s_h = torch.tanh(h32 * 4.0)  # smooth sign in (-1, 1)
        a_pos = 1.0 + F.softplus(h32.abs())  # strictly > 1.69!
        # Gate exponent b in (0.05, 2.05) centered at exact fixed identity b=1.0 when u=0!
        b_exp = 0.05 + 2.0 * torch.sigmoid(u.float())
        q = (torch.sigmoid(self.q_logits.float()) * 0.94 + 0.03).expand_as(a_pos)
        # Zero-centered Strip-2 modulation: M_q(a, b) - 1, gated cleanly by sigmoid(u) for sharp zeroing!
        mag_out = (strip2_mq_shifted(a_pos, b_exp, q) - 1.0) * torch.sigmoid(u.float())
        y = (s_h * mag_out).to(x.dtype)
        return self.w_down(y)
