"""Unified Recursive Operator Network (RON) Transformer with Swappable Axes.

Every architectural axis is a clean config toggle on one shared codebase:
1. FFN Operator (`ffn_op`):
   - "dense", "littlebit", "resbin", "kron", "compose_ab", "compose_adb",
     "phiq_bin", "res_latent_silu"
2. FFN Gate (`ffn_gate`):
   - "swiglu" (standard SiLU gate) or "phiq_glu" (Construction A PhiQRankTransition gate)
3. Sequence Mixer (`mixer_type`):
   - "sdpa"   (standard causal attention)
   - "kda"    (chunked Kimi Delta Attention)
   - "csa"    (compressed + top-k block sparse attention)
   - "hybrid" (parallel KDA + CSA fused by 8-16 token LocalHorizonCombiner)
4. Knowledge Store (`use_engram`):
   - Deterministic multi-hash / tensorized Engram table store + per-block context gates
5. Execution Topology (`routing_mode`):
   - "static"  (standard sequential spine 0 -> 1 -> ... -> L-1)
   - "dynamic" (learned per-block router with relative jumps {-2,-1,0,+1,+2,EXIT},
                synchronous outer ticks, persistent block state, visit-conditioned ops,
                and differentiable ponder cost)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebraic_ffn import (
    DeepHadamardPhiQGatedFFN,
    DeepHadamardSplineFFN,
    DeepHadamardTriadicLogicFFN,
)
from .complex_ffn import QuaternionTernaryFFN
from .compressed_attn import WeylMLAGQAMixer
from .engram import EngramInjector, EngramTableStore
from .gauge_attention import PostTransformer120UQuadBlock
from .gda import GDAMixer
from .heisenberg import HeisenbergDualDomainFFN
from .logic_gates import ReversiblePhiQLogicFFN
from .operator_mola import OperatorMoLAFFN, OperatorMoLAv2FFN
from .rog_primitives import MultiResSlidingConvCSA
from .mixers import (
    BlockState,
    CausalSDPALocalConvMixer,
    CausalSDPAMixer,
    CausalSWASDPAMixer,
    CompressedSparseAttnMixer,
    CoupledKDADSAMixer,
    CoupledMamba3CSAMixer,
    DSAMixer,
    HeteroHybridSequenceMixer,
    HybridSequenceMixer,
    KDAMixer,
    Mamba3Mixer,
    build_rope_cache,
)
from .operators import (
    DenseLinear,
    KroneckerBinaryLinear,
    KronPhiQBinaryLinear,
    LearnedComposeBinaryLinear,
    LittleBitLinear,
    MonarchAlgebraicLinear,
    MultiFactorBinaryLinear,
    OperatorBase,
    PhiQBinaryLinear,
    ResidualBinaryProductLinear,
    ResLatentLeakyLinear,
    ResLatentPReLULinear,
    ResLatentSiLULinear,
    ResLatentSmoothPReLULinear,
    SharedPrimitiveBankLinear,
    TernaryBitNetLinear,
    PhiQLoRALinear,
)
from .phi_q import PhiQRankTransition
from .residual_gates import PhiQDepthFold, PhiQHyperopResidual, SigmoidGatedResidual


@dataclass
class RONConfig:
    vocab_size: int = 50304          # GPT-2 padded to multiple of 64
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: Optional[int] = None  # None -> MHA (n_heads); < n_heads -> GQA on full/SWA attention layers
    ffn_mult: float = 2.6667         # SwiGLU hidden dim ~ 8/3 * d_model (rounded to 64)
    max_seq_len: int = 512
    rope_base: float = 10000.0       # RoPE theta base (10k for 2K pretrain, 500k for 8K extension)
    dropout: float = 0.0

    # Axis 1: Compressed / Recursive FFN operator (+ Sparse Sub-Bit MoE / RON-v5 Post-Transformer)
    block_type: str = "standard"     # standard | post_transformer_120u (RON-v5 unified coupled 120U block!)
    v5_h_weyl: Optional[int] = None  # RON-v5 Weyl+DFT hidden dim (None -> auto ~2.625*d_model)
    v5_h_quad: Optional[int] = None  # RON-v5 Quat/Split (and default Herm) hidden dim (None -> auto ~1.3125*d_model)
    v5_h_herm: Optional[int] = None  # Optional override for 2x-executed Herm+PhiQ hidden dim (None -> v5_h_quad)
    v5_octonion_gate: bool = False   # Opt-in 1-launch fused 8D Hurwitz Octonion-SwiGLU on RON-v5 Quat/Split heads
    ffn_op: str = "dense"            # dense | littlebit | multifact | resbin | kron | compose_ab | compose_adb | phiq_bin | phiq_frozen | phiq_lut | res_latent_silu | res_latent_leaky | res_latent_prelu | res_latent_smooth_prelu
    ffn_bpw: float = 0.25            # target raw BPW for binary operators
    ffn_gate: str = "swiglu"         # swiglu | phiq_glu | octonion_swiglu | shifted_log_glu
    moe_experts: int = 1             # 1 = single FFN; >1 = Sparse Sub-Bit MoE
    moe_top_k: int = 2               # active routed experts per token
    moe_shared_experts: int = 0      # optional always-on shared expert (DeepSeek style)
    moe_lb_weight: float = 0.01      # Switch-Transformer load-balancing aux loss weight

    # Axis 2: Sequence Mixer + Local 8-16 Horizon Combiner
    mixer_type: str = "sdpa"         # sdpa | sdpa_local | kda | csa | hybrid | hybrid_slim | ron_v4_quad | ron_v4_quad_mla
    kda_chunk_size: int = 32
    gda_chunk_size: int = 16
    gda_shared_rot_plane: bool = True
    mla_kv_latent_dim: Optional[int] = None  # None -> kv_dim // 2 (exact 4x smaller GQA KV cache!)
    mres_local_w: int = 16
    mres_strides: Tuple[int, ...] = (8, 16)
    csa_block_size: int = 16
    csa_top_k: int = 4
    local_window: int = 12           # 8-16 token local horizon combiner
    combiner_phiq: bool = True       # Construction A deformed-fold inside local combiner

    # Axis 3: Deterministic Multi-Hash / Tensorized Engram Tables
    use_engram: bool = False
    engram_dim: int = 64
    engram_heads_per_order: int = 4
    engram_table_size: int = 8192
    engram_tensorized: bool = False  # Direct unfactorized tables avoid random-hash rank-2 interference
    engram_tensor_rank: int = 2
    engram_lean_gate: bool = True    # Shared engram_dim->d_model proj + O(d) per-layer gates
    engram_layers: Optional[List[int]] = None  # None -> inject at even layers [0, 2, 4, ...]

    # Axis 4: Dynamic Block Routing / Synchronous Looping & Visit-Conditioned Ops
    routing_mode: str = "static"     # static | loop | dynamic
    loop_mode: str = "middle"        # middle | micro | upper | twin | twin_full | quad_triad | macro_loop
    macro_block_pattern: Optional[Tuple[str, ...]] = None  # For loop_mode="macro_loop", e.g. ("mla","gda","kda","csa")
    loop_repeats: int = 2            # for routing_mode="loop": number of passes over looped block group(s)
    loop_pass2_init: float = 1.0     # initial residual scale for pass >= 1 (e.g. 0.1 ReZero-style damping for deep loops)
    max_visits: int = 3              # visit-conditioned operator slots per block
    # Axis 5: Residual Connection Scaling / Gating (Round 22) + Macro-Depth Kernel-Gram Trajectory Evolution
    residual_mode: str = "plain"     # plain | scaled | sigmoid_gate | phiq_hyperop | phiq_depthfold
    residual_gate_rank: int = 32     # low-rank bottleneck for sigmoid_gate / phiq_hyperop dynamic q
    depth_trajectory_mode: str = "none"  # none | causal_kgram | causal_nilp8 (5D 1-launch Nilpotent (I-Q)^{-1} Depth-8!)
    max_ticks: int = 8               # max outer ticks (typically n_layers + 2)
    target_ticks: Optional[float] = None  # None -> n_layers; quadratic budget prevents tick-1 collapse
    ponder_weight: float = 0.02      # quadratic target-tick budget weight (warmed up from 0)
    router_temp: float = 0.4         # Gumbel-Softmax temperature during training
    router_noise_scale: float = 0.35 # Scale of Gumbel exploration noise
    dynamic_checkpoint: bool = True  # gradient-checkpoint dynamic block mixers to save VRAM
    grad_checkpoint: bool = False    # block-level activation checkpointing for larger d/seq_len on 8GB GPU

    def ffn_hidden_dim(self) -> int:
        raw = int(self.d_model * self.ffn_mult)
        return max(64, ((raw + 31) // 64) * 64)

    def effective_layers(self) -> int:
        L = max(self.n_layers, 1)
        if self.routing_mode != "loop":
            return L
        R = max(self.loop_repeats, 1)
        if self.loop_mode in ("micro", "twin_full", "quad_triad", "macro_loop"):
            return L * R
        if self.loop_mode == "twin":
            return 4 + max(L - 4, 0) * R
        if self.loop_mode == "upper":
            return (L // 2 - 1) + (L // 2) * R + 1
        # default "middle"
        return L * R if L <= 2 else 2 + (L - 2) * R


def make_ffn_operator(
    in_features: int,
    out_features: int,
    op_name: str,
    target_bpw: float,
    max_visits: int,
) -> OperatorBase:
    """Factory matching every compressed operator to target raw BPW."""
    if op_name == "dense":
        return DenseLinear(in_features, out_features)

    # For rectangular m x n, 2-factor binary has (m + n) * r bits -> r = bpw * m * n / (m + n)
    eff_dim = (2.0 * in_features * out_features) / (in_features + out_features)
    r_lb = max(8, int(round(target_bpw * eff_dim / 2.0)))

    if op_name == "littlebit":
        return LittleBitLinear(in_features, out_features, rank=r_lb, max_visits=max_visits)
    if op_name == "multifact":
        r_m = max(8, int(round(r_lb * 0.85)))
        return MultiFactorBinaryLinear(
            in_features, out_features, rank=r_m, num_latent_factors=2, max_visits=max_visits
        )
    if op_name == "resbin":
        stage_r = max(4, r_lb // 4)
        return ResidualBinaryProductLinear(
            in_features, out_features, num_stages=4, stage_rank=stage_r, max_visits=max_visits
        )
    if op_name == "kron":
        # Choose term count so 2-layer Kronecker approximates target_bpw
        s_terms = max(4, int(round(target_bpw * eff_dim / 4.0)))
        return KroneckerBinaryLinear(
            in_features, out_features, num_terms=s_terms, num_layers=2, max_visits=max_visits
        )
    if op_name == "compose_ab":
        return LearnedComposeBinaryLinear(
            in_features, out_features, rank_per_op=max(4, r_lb // 2), use_diagonal_gate=False, max_visits=max_visits
        )
    if op_name == "compose_adb":
        return LearnedComposeBinaryLinear(
            in_features, out_features, rank_per_op=max(4, r_lb // 2), use_diagonal_gate=True, max_visits=max_visits
        )
    if op_name == "phiq_bin":
        r_p = max(8, int(round(r_lb * 0.85)))
        return PhiQBinaryLinear(
            in_features, out_features, rank=r_p, num_latent_stages=2, max_visits=max_visits, transition_mode="learned"
        )
    if op_name == "phiq_frozen":
        r_p = max(8, int(round(r_lb * 0.85)))
        return PhiQBinaryLinear(
            in_features, out_features, rank=r_p, num_latent_stages=2, max_visits=max_visits, transition_mode="frozen"
        )
    if op_name == "phiq_lut":
        r_p = max(8, int(round(r_lb * 0.85)))
        return PhiQBinaryLinear(
            in_features, out_features, rank=r_p, num_latent_stages=2, max_visits=max_visits, transition_mode="lut"
        )
    if op_name == "ternary_158":
        return TernaryBitNetLinear(in_features, out_features, max_visits=max_visits)
    if op_name == "monarch":
        return MonarchAlgebraicLinear(
            in_features, out_features, target_blocks=32, use_phiq=False, use_hadamard=False, ternary=False, max_visits=max_visits
        )
    if op_name == "monarch_phiq":
        return MonarchAlgebraicLinear(
            in_features, out_features, target_blocks=32, use_phiq=True, use_hadamard=False, ternary=False, max_visits=max_visits
        )
    if op_name == "hadamard_monarch_phiq":
        return MonarchAlgebraicLinear(
            in_features, out_features, target_blocks=32, use_phiq=True, use_hadamard=True, ternary=False, max_visits=max_visits
        )
    if op_name == "monarch_ternary_phiq":
        return MonarchAlgebraicLinear(
            in_features, out_features, target_blocks=32, use_phiq=True, use_hadamard=True, ternary=True, num_terms=4, max_visits=max_visits
        )
    if op_name == "phiq_lut_lora":
        # Sub-bit PhiQ_LUT core (~target_bpw raw) + rank-16 continuous FP16 LoRA residual
        r_p = max(8, int(round(r_lb * 0.85)))
        return PhiQLoRALinear(
            in_features, out_features, rank=r_p, lora_rank=16, num_latent_stages=2, max_visits=max_visits
        )
    if op_name == "kron_phiq":
        # Full-rank 2-layer Kronecker (~0.07 BPW) + Construction A PhiQ_LUT core (~0.43 BPW)
        r_p = max(8, int(round(r_lb * 0.72)))
        return KronPhiQBinaryLinear(
            in_features, out_features, rank=r_p, kron_terms=8, num_latent_stages=2, max_visits=max_visits
        )
    if op_name == "prim_bank":
        # Batched Shared-Primitive Recursive Operator Graph: 8 primitives (Top-4 composed)
        # + full-rank Kron2L bulk, matched around target_bpw (100% batched, zero cold-start!)
        n_prim = 8
        prim_r = max(8, int(round((r_lb * 0.90) / n_prim)))
        return SharedPrimitiveBankLinear(
            in_features,
            out_features,
            n_primitives=n_prim,
            top_k=4,
            prim_rank=prim_r,
            kron_terms=8,
            max_visits=max_visits,
        )
    if op_name == "res_latent_silu":
        r_p = max(8, int(round(r_lb * 0.85)))
        return ResLatentSiLULinear(
            in_features, out_features, rank=r_p, num_latent_stages=2, max_visits=max_visits
        )
    if op_name == "res_latent_prelu":
        r_p = max(8, int(round(r_lb * 0.85)))
        return ResLatentPReLULinear(
            in_features, out_features, rank=r_p, num_latent_stages=2, max_visits=max_visits
        )
    if op_name == "res_latent_leaky":
        r_p = max(8, int(round(r_lb * 0.85)))
        return ResLatentLeakyLinear(
            in_features, out_features, rank=r_p, num_latent_stages=2, max_visits=max_visits
        )
    if op_name == "res_latent_smooth_prelu":
        r_p = max(8, int(round(r_lb * 0.85)))
        return ResLatentSmoothPReLULinear(
            in_features, out_features, rank=r_p, num_latent_stages=2, max_visits=max_visits
        )
    raise ValueError(f"Unknown ffn_op: {op_name}")


class ZeroFFN(nn.Module):
    """Negative-control 0.00 MB FFN (returns exact zero residual)."""

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        return torch.zeros_like(x)


class RONFeedForward(nn.Module):
    """SwiGLU (or PhiQ-GLU) FFN backed by any Phase 0 Recursive Operator."""

    def __init__(self, cfg: RONConfig) -> None:
        super().__init__()
        d = cfg.d_model
        h = cfg.ffn_hidden_dim()
        mv = cfg.max_visits if cfg.routing_mode in ("dynamic", "loop") else 1
        self.ffn_gate = cfg.ffn_gate

        self.w_gate = make_ffn_operator(d, h, cfg.ffn_op, cfg.ffn_bpw, mv)
        self.w_up = make_ffn_operator(d, h, cfg.ffn_op, cfg.ffn_bpw, mv)
        self.w_down = make_ffn_operator(h, d, cfg.ffn_op, cfg.ffn_bpw, mv)

        if cfg.ffn_gate == "phiq_glu":
            self.phiq_act = PhiQRankTransition(h, init_q_in=0.70, init_q_out=0.30, max_visits=mv)
            self.slog_gate = None
        elif cfg.ffn_gate == "shifted_log_glu":
            from .triton_shifted_log_kernel import ShiftedLogGLUGate
            self.phiq_act = None
            self.slog_gate = ShiftedLogGLUGate(h, init_q_in=0.65, init_q_out=0.35, max_visits=mv)
        else:
            self.phiq_act = None
            self.slog_gate = None

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        g = self.w_gate(x, visit_idx=visit_idx)
        u = self.w_up(x, visit_idx=visit_idx)
        if self.phiq_act is not None:
            gated = self.phiq_act(g, visit_idx=visit_idx) * u
        elif self.slog_gate is not None:
            gated = self.slog_gate(g, u, visit_idx=visit_idx)
        elif self.ffn_gate == "octonion_swiglu":
            from .triton_octonion_kernel import HAS_TRITON_OCT, fused_octonion_swiglu
            if HAS_TRITON_OCT and g.is_cuda and (g.shape[-1] % 8 == 0):
                gated = fused_octonion_swiglu(torch.cat((g, u), dim=-1))
            else:
                from .octonion_pencil import octonion_pencil_mul
                h_d = g.shape[-1]
                gated = octonion_pencil_mul(
                    F.silu(g).reshape(*g.shape[:-1], h_d // 8, 8),
                    u.reshape(*u.shape[:-1], h_d // 8, 8),
                    1.0,
                ).reshape_as(g) * (1.0 / math.sqrt(8.0))
        else:
            gated = F.silu(g) * u
        return self.w_down(gated, visit_idx=visit_idx)


class RONMoEFeedForward(nn.Module):
    """Sparse Mixture-of-Experts over compressed RONFeedForward experts.

    At 0.50 BPW with PhiQ_LUT, 8 routed experts fit in 3.84 MB — 3.5x smaller
    than a SINGLE dense BF16 FFN (13.5 MB at d=384) — while providing 8x nominal
    capacity with only Top-2 active FLOPs per token.
    """

    def __init__(self, cfg: RONConfig) -> None:
        super().__init__()
        self.n_experts = cfg.moe_experts
        self.top_k = min(cfg.moe_top_k, cfg.moe_experts)
        self.n_shared = cfg.moe_shared_experts
        self.lb_weight = cfg.moe_lb_weight

        self.gate = nn.Linear(cfg.d_model, self.n_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        self.experts = nn.ModuleList([RONFeedForward(cfg) for _ in range(self.n_experts)])
        self.shared_experts = (
            nn.ModuleList([RONFeedForward(cfg) for _ in range(self.n_shared)])
            if self.n_shared > 0
            else None
        )
        # Populated during forward for auxiliary load-balancing loss & diagnostics
        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_max_load: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_flat = x.reshape(-1, D)  # [N, D]
        N = x_flat.shape[0]

        logits = self.gate(x_flat)  # [N, E]
        probs = F.softmax(logits.float(), dim=-1)  # [N, E] in fp32 for clean routing
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # [N, K]
        if self.top_k > 1:
            top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)
        else:
            # Switch-Transformer Top-1: keep raw softmax probability so gate gets CE gradients!
            top_w = top_w.to(x.dtype)

        # Switch-Transformer load-balancing loss: E * sum_e (f_e * P_e)
        one_hot_hits = F.one_hot(top_idx, num_classes=self.n_experts).float()  # [N, K, E]
        f_e = one_hot_hits.sum(dim=(0, 1)) / float(N * self.top_k)  # [E]
        P_e = probs.mean(dim=0)  # [E]
        self.last_aux_loss = (self.lb_weight * self.n_experts) * (f_e * P_e).sum()
        self.last_max_load = f_e.detach().max()

        out = torch.zeros_like(x_flat)
        for e in range(self.n_experts):
            # Find all (token_idx, k_slot) routed to expert e
            tok_idx, k_slot = (top_idx == e).nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            x_e = x_flat.index_select(0, tok_idx)
            y_e = self.experts[e](x_e, visit_idx=visit_idx)
            w_e = top_w[tok_idx, k_slot].unsqueeze(-1)
            out.index_add_(0, tok_idx, (y_e * w_e).to(out.dtype))

        if self.shared_experts is not None:
            for sh in self.shared_experts:
                out = out + sh(x_flat, visit_idx=visit_idx)

        return out.reshape(orig_shape)


class BlockActionRouter(nn.Module):
    """Learned per-block router deciding relative jump Δ ∈ {-2, -1, 0, +1, +2, EXIT}.

    Initialized strongly toward +1 (or EXIT on the final layer) so dynamic
    routing starts out behaving like a clean sequential transformer and learns
    when to loop back or skip forward.
    """

    OFFSETS = (-2, -1, 0, 1, 2)  # index 5 = EXIT

    def __init__(self, d_model: int, layer_idx: int, n_layers: int, max_visits: int, max_ticks: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_layers = n_layers
        self.max_visits = max_visits
        self.max_ticks = max_ticks
        self.visit_emb = nn.Embedding(max_visits + 1, d_model)
        self.tick_emb = nn.Embedding(max_ticks + 1, d_model)
        nn.init.normal_(self.visit_emb.weight, std=0.02)
        nn.init.normal_(self.tick_emb.weight, std=0.02)

        self.head = nn.Linear(d_model, 6, bias=True)
        nn.init.normal_(self.head.weight, std=0.01)
        with torch.no_grad():
            self.head.bias.zero_()
            if layer_idx == n_layers - 1:
                self.head.bias[5] = 4.0  # Last block defaults to EXIT
            else:
                self.head.bias[3] = 4.0  # Other blocks default to +1

        # Precompute mask of valid actions from this block
        valid = torch.ones(6, dtype=torch.bool)
        for idx, delta in enumerate(self.OFFSETS):
            dest = layer_idx + delta
            if dest < 0 or dest >= n_layers:
                valid[idx] = False
        self.register_buffer("valid_mask", valid)

    def forward(
        self, h: torch.Tensor, visit_counts: torch.Tensor, tick: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [..., 6], probs [..., 6]). Supports [B, T, D] or packed [N, D]."""
        v_idx = visit_counts.clamp(max=self.max_visits)
        t_idx = min(tick, self.max_ticks)
        feat = F.rms_norm(h, (h.shape[-1],)) + self.visit_emb(v_idx) + self.tick_emb.weight[t_idx]
        logits = self.head(feat)
        mask = self.valid_mask.view(*([1] * (logits.ndim - 1)), 6)
        logits = logits.masked_fill(~mask, -1e4)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


class RONBlock(nn.Module):
    """Single RON Transformer block with swappable mixer, Engram gate, FFN op, and router."""

    def __init__(self, cfg: RONConfig, layer_idx: int, has_engram: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model

        if cfg.mixer_type == "sdpa":
            self.mixer = CausalSDPAMixer(
                cfg.d_model, cfg.n_heads, n_kv_heads=cfg.n_kv_heads, dropout=cfg.dropout
            )
        elif cfg.mixer_type == "sdpa_local":
            self.mixer = CausalSDPALocalConvMixer(
                cfg.d_model, cfg.n_heads, window=cfg.local_window, dropout=cfg.dropout
            )
        elif cfg.mixer_type == "kda":
            self.mixer = KDAMixer(cfg.d_model, cfg.n_heads, chunk_size=cfg.kda_chunk_size)
        elif cfg.mixer_type == "csa":
            self.mixer = CompressedSparseAttnMixer(
                cfg.d_model, cfg.n_heads, block_size=cfg.csa_block_size, top_k_blocks=cfg.csa_top_k
            )
        elif cfg.mixer_type == "mamba3":
            self.mixer = Mamba3Mixer(cfg.d_model, cfg.n_heads, chunk_size=cfg.kda_chunk_size)
        elif cfg.mixer_type == "dsa":
            self.mixer = DSAMixer(cfg.d_model, cfg.n_heads)
        elif cfg.mixer_type in ("hybrid", "hybrid_slim"):
            self.mixer = HybridSequenceMixer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.kda_chunk_size,
                sparse_block_size=cfg.csa_block_size,
                sparse_top_k=cfg.csa_top_k,
                local_window=cfg.local_window,
                combiner_phiq=cfg.combiner_phiq,
                slim=(cfg.mixer_type == "hybrid_slim"),
            )
        elif cfg.mixer_type == "hetero4_slim":
            # All 4 requested attention mechanisms working together:
            # Even blocks: ½KDA + ½CSA + Local 12-tok Phi_q Combiner
            # Odd blocks:  ½Mamba-3 + ½DSA (MLA+sparse) + Local 12-tok Phi_q Combiner
            if layer_idx % 2 == 0:
                self.mixer = HybridSequenceMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    sparse_block_size=cfg.csa_block_size,
                    sparse_top_k=cfg.csa_top_k,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                    slim=True,
                )
            else:
                self.mixer = HeteroHybridSequenceMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                )
        elif cfg.mixer_type == "coupled4_slim":
            # Latent-guided zero-SDPA spine:
            # Even blocks: KDA -> DSA (DSA indexer peeks into KDA latent state)
            # Odd  blocks: Mamba-3 -> CSA (CSA selector peeks into Mamba-3 latent state)
            if layer_idx % 2 == 0:
                self.mixer = CoupledKDADSAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    dsa_top_k=64,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                )
            else:
                self.mixer = CoupledMamba3CSAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    csa_block_size=cfg.csa_block_size,
                    csa_top_k=cfg.csa_top_k,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                )
        elif cfg.mixer_type == "ron_v2_3to1":
            # RON-v2 Assistant 3:1 Hybrid Spine (evidence-backed from Rounds 1-11):
            # - Every 4th layer (3, 7, 11, ...): exact Sliding-Window SDPA (W=max_seq_len)
            #   for crisp +0.67 verbatim copy/induction recall & zero 8x-length RoPE collapse.
            # - Remaining 3/4 layers: alternating Coupled KDA->DSA & Coupled Mamba-3->CSA
            #   with latent sneak-peek indexers + Construction A Local-12 Phi_q combiner.
            if (layer_idx + 1) % 4 == 0:
                self.mixer = CausalSWASDPAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    window=cfg.max_seq_len,
                    n_kv_heads=cfg.n_kv_heads,
                    dropout=cfg.dropout,
                )
            elif (layer_idx % 4) in (0, 2):
                self.mixer = CoupledKDADSAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    dsa_top_k=64,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                )
            else:
                self.mixer = CoupledMamba3CSAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    csa_block_size=cfg.csa_block_size,
                    csa_top_k=cfg.csa_top_k,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                )
        elif cfg.mixer_type == "ron_v2_bookend_gqa":
            # Bookend + Mid-Sync GQA Hybrid Spine (for 24L: 4 GQA + 10 CSA+Mamba3 + 10 KDA+DSA):
            # - Full causal GQA on first (0), middle two (L//2-1, L//2), and last (L-1) layers:
            #   at 24L -> {0, 11, 12, 23} (4 layers).
            # - Remaining even layers -> Coupled Mamba-3 -> CSA (+ Local-12 Phi_q):
            #   at 24L -> [2, 4, 6, 8, 10, 14, 16, 18, 20, 22] (10 layers).
            # - Remaining odd layers  -> Coupled KDA -> DSA (+ Local-12 Phi_q):
            #   at 24L -> [1, 3, 5, 7, 9, 13, 15, 17, 19, 21] (10 layers).
            assert cfg.n_layers >= 4 and cfg.n_layers % 2 == 0, (
                f"ron_v2_bookend_gqa requires an even n_layers >= 4, got {cfg.n_layers}"
            )
            full_attn_layers = {0, cfg.n_layers // 2 - 1, cfg.n_layers // 2, cfg.n_layers - 1}
            if layer_idx in full_attn_layers:
                self.mixer = CausalSDPAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    dropout=cfg.dropout,
                )
            elif layer_idx % 2 == 0:
                self.mixer = CoupledMamba3CSAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    csa_block_size=cfg.csa_block_size,
                    csa_top_k=cfg.csa_top_k,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                )
            else:
                self.mixer = CoupledKDADSAMixer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.kda_chunk_size,
                    dsa_top_k=64,
                    local_window=cfg.local_window,
                    combiner_phiq=cfg.combiner_phiq,
                )
        elif cfg.mixer_type in ("ron_v4_quad", "ron_v4_quad_mla"):
            # RON-v4 Full-Width Quad-Triad Hybrid (Rounds 31-39 locked champion):
            # 4 independent looped triads of [GQA (or Weyl-MLA) -> KDA/GDA -> MultiResSlidingConvCSA]:
            #   - pos 0 (0, 3, 6, 9): Exact GQA or 4x KV-compressed Weyl-MLA
            #   - pos 1 (1, 7 -> KDA; 4, 10 -> GDA): Explicit alternating associative + non-commutative ODE
            #   - pos 2 (2, 5, 8, 11): Full-width MultiResSlidingConvCSA (W=16 + s=(8,16))
            pos = layer_idx % 3
            triad = layer_idx // 3
            if pos == 0:
                if cfg.mixer_type == "ron_v4_quad_mla":
                    self.mixer = WeylMLAGQAMixer(
                        cfg.d_model,
                        cfg.n_heads,
                        n_kv_heads=cfg.n_kv_heads,
                        kv_latent_dim=cfg.mla_kv_latent_dim,
                        N=4,
                        K=8,
                        dropout=cfg.dropout,
                    )
                else:
                    self.mixer = CausalSDPAMixer(
                        cfg.d_model,
                        cfg.n_heads,
                        n_kv_heads=cfg.n_kv_heads,
                        dropout=cfg.dropout,
                    )
            elif pos == 1:
                if triad % 2 == 0:
                    self.mixer = KDAMixer(cfg.d_model, cfg.n_heads, chunk_size=cfg.kda_chunk_size)
                else:
                    self.mixer = GDAMixer(
                        cfg.d_model,
                        cfg.n_heads,
                        chunk_size=cfg.gda_chunk_size,
                        mode="joint",
                        shared_rot_plane=cfg.gda_shared_rot_plane,
                        dropout=cfg.dropout,
                    )
            else:
                self.mixer = MultiResSlidingConvCSA(
                    cfg.d_model,
                    cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    local_w=cfg.mres_local_w,
                    strides=cfg.mres_strides,
                )
        else:
            raise ValueError(f"Unknown mixer_type: {cfg.mixer_type}")

        mv_ffn = max(cfg.max_visits, cfg.loop_repeats) if cfg.routing_mode == "loop" else cfg.max_visits
        self.engram_inj = (
            EngramInjector(cfg.d_model, cfg.engram_dim, lean=cfg.engram_lean_gate)
            if has_engram
            else None
        )
        if cfg.ffn_op == "none":
            self.ffn = ZeroFFN()
        elif cfg.ffn_op == "quat_0396":
            self.ffn = QuaternionTernaryFFN(
                cfg.d_model, hidden_dim=cfg.ffn_hidden_dim(), act="coord_silu", max_visits=mv_ffn
            )
        elif cfg.ffn_op == "weyl_n4_0198":
            self.ffn = HeisenbergDualDomainFFN(
                cfg.d_model,
                hidden_dim=cfg.ffn_hidden_dim(),
                op_kind="weyl",
                N=4,
                K=8,
                basis_mode="none",
                seed=42 + layer_idx * 17,
                max_visits=mv_ffn,
            )
        elif cfg.ffn_op == "weyl_n8_0099":
            self.ffn = HeisenbergDualDomainFFN(
                cfg.d_model,
                hidden_dim=cfg.ffn_hidden_dim(),
                op_kind="weyl",
                N=8,
                K=16,
                basis_mode="none",
                seed=42 + layer_idx * 17,
                max_visits=mv_ffn,
            )
        elif cfg.ffn_op == "hadamard_spline":
            self.ffn = ReversiblePhiQLogicFFN(
                cfg.d_model, width=2048, depth=0, encoder_mode="hadamard", layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "wh_spline_6":
            self.ffn = DeepHadamardSplineFFN(cfg.d_model, n_stages=6, n_knots=4, layer_seed=layer_idx)
        elif cfg.ffn_op == "wh_gated_6":
            self.ffn = DeepHadamardPhiQGatedFFN(cfg.d_model, n_stages=6, n_views=4, layer_seed=layer_idx)
        elif cfg.ffn_op == "wh_gated_12":
            self.ffn = DeepHadamardPhiQGatedFFN(cfg.d_model, n_stages=12, n_views=4, layer_seed=layer_idx)
        elif cfg.ffn_op == "wh_logic_deep":
            self.ffn = DeepHadamardTriadicLogicFFN(
                cfg.d_model, n_stages=3, group_size=4, ticks_per_stage=2, init_q=0.75, layer_seed=layer_idx
            )
        elif cfg.ffn_op == "mola2_bitnet_add":
            self.ffn = OperatorMoLAv2FFN(
                cfg.d_model, cfg.ffn_hidden_dim(), core_type="bitnet", n_experts=8, expert_rank=32,
                multiplicative=False, router_type="linear", layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "mola2_bitnet_lie":
            self.ffn = OperatorMoLAv2FFN(
                cfg.d_model, cfg.ffn_hidden_dim(), core_type="bitnet", n_experts=8, expert_rank=32,
                multiplicative=True, router_type="linear", layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "mola2_bitnet_unified":
            self.ffn = OperatorMoLAv2FFN(
                cfg.d_model, cfg.ffn_hidden_dim(), core_type="bitnet", n_experts=8, expert_rank=32,
                multiplicative=True, router_type="triadic", layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "mola2_whlogic_unified":
            self.ffn = OperatorMoLAv2FFN(
                cfg.d_model, cfg.ffn_hidden_dim(), core_type="wh_logic", n_experts=8, expert_rank=32,
                multiplicative=True, router_type="triadic", layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "mola_add":
            self.ffn = OperatorMoLAFFN(
                cfg.d_model, cfg.ffn_hidden_dim(), n_experts=8, multiplicative=False, router_type="linear", layer_seed=layer_idx
            )
        elif cfg.ffn_op == "mola_lie":
            self.ffn = OperatorMoLAFFN(
                cfg.d_model, cfg.ffn_hidden_dim(), n_experts=8, multiplicative=True, router_type="linear", layer_seed=layer_idx
            )
        elif cfg.ffn_op == "mola_unified":
            self.ffn = OperatorMoLAFFN(
                cfg.d_model, cfg.ffn_hidden_dim(), n_experts=8, multiplicative=True, router_type="triadic", layer_seed=layer_idx
            )
        elif cfg.ffn_op == "logic_pure":
            self.ffn = ReversiblePhiQLogicFFN(
                cfg.d_model, width=2048, depth=4, triadic=False, reversible=True, encoder_mode="hadamard",
                discrete_ste=True, init_q=0.75, learn_q=True, init_mean=-0.10, init_std=0.15, layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "logic_triadic":
            self.ffn = ReversiblePhiQLogicFFN(
                cfg.d_model, width=2048, depth=4, triadic=True, reversible=True, encoder_mode="hadamard",
                discrete_ste=True, init_q=0.75, learn_q=True, init_mean=-0.10, init_std=0.15, layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "logic_nonrev":
            self.ffn = ReversiblePhiQLogicFFN(
                cfg.d_model, width=2048, depth=4, triadic=False, reversible=False, encoder_mode="hadamard",
                discrete_ste=True, init_q=0.75, learn_q=True, init_mean=0.0, init_std=0.25, layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "logic_hybrid":
            self.ffn = ReversiblePhiQLogicFFN(
                cfg.d_model, width=2048, depth=4, triadic=True, reversible=True, encoder_mode="ternary",
                discrete_ste=True, init_q=0.75, learn_q=True, init_mean=-0.10, init_std=0.15, layer_seed=layer_idx,
            )
        elif cfg.ffn_op == "logic_hybrid_q1":
            self.ffn = ReversiblePhiQLogicFFN(
                cfg.d_model, width=2048, depth=4, triadic=True, reversible=True, encoder_mode="ternary",
                discrete_ste=True, init_q=1.0, learn_q=False, init_mean=-0.10, init_std=0.15, layer_seed=layer_idx,
            )
        else:
            self.ffn = RONMoEFeedForward(cfg) if cfg.moe_experts > 1 else RONFeedForward(cfg)

        self.router = (
            BlockActionRouter(cfg.d_model, layer_idx, cfg.n_layers, cfg.max_visits, cfg.max_ticks)
            if cfg.routing_mode == "dynamic"
            else None
        )
        # Per-visit residual scaling / gating (plain + static keeps prior state_dict 100% untouched)
        rm = cfg.residual_mode
        mv = max(cfg.max_visits, cfg.loop_repeats) if cfg.routing_mode == "loop" else 1
        depth_scale = 1.0 / math.sqrt(2.0 * max(cfg.effective_layers(), 1))
        self.mix_res_gate = None
        self.ffn_res_gate = None
        self.visit_mix_scale = None
        self.visit_ffn_scale = None
        self.engram_visit_limit: Optional[int] = None
        if rm == "sigmoid_gate":
            self.mix_res_gate = SigmoidGatedResidual(
                cfg.d_model, max_visits=mv, init_gamma=depth_scale,
                pass2_init=cfg.loop_pass2_init, gate_rank=cfg.residual_gate_rank,
            )
            self.ffn_res_gate = SigmoidGatedResidual(
                cfg.d_model, max_visits=mv, init_gamma=depth_scale,
                pass2_init=cfg.loop_pass2_init, gate_rank=cfg.residual_gate_rank,
            )
        elif rm == "phiq_hyperop":
            self.mix_res_gate = PhiQHyperopResidual(
                cfg.d_model, max_visits=mv, init_gamma=depth_scale,
                pass2_init=cfg.loop_pass2_init, init_q=0.25, dynamic_q=True,
                gate_rank=cfg.residual_gate_rank,
            )
            self.ffn_res_gate = PhiQHyperopResidual(
                cfg.d_model, max_visits=mv, init_gamma=depth_scale,
                pass2_init=cfg.loop_pass2_init, init_q=0.25, dynamic_q=True,
                gate_rank=cfg.residual_gate_rank,
            )
        elif rm in ("scaled", "phiq_depthfold"):
            init_scales = torch.full((mv, 1, 1), depth_scale)
            if mv > 1 and cfg.loop_pass2_init != 1.0:
                init_scales[1:].fill_(depth_scale * cfg.loop_pass2_init)
            self.visit_mix_scale = nn.Parameter(init_scales.clone())
            self.visit_ffn_scale = nn.Parameter(init_scales.clone())
        elif cfg.routing_mode == "loop":
            init_scales = torch.ones(mv, 1, 1)
            if mv > 1 and cfg.loop_pass2_init != 1.0:
                init_scales[1:].fill_(cfg.loop_pass2_init)
            self.visit_mix_scale = nn.Parameter(init_scales.clone())
            self.visit_ffn_scale = nn.Parameter(init_scales.clone())

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        engram_raw: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
        visit_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        # 1. Optional deterministic Engram injection (context-gated)
        if self.engram_inj is not None and engram_raw is not None:
            if self.engram_visit_limit is None or visit_idx < self.engram_visit_limit:
                h = h + self.engram_inj(h, engram_raw)

        # 2. Sequence mixer branch (pre-norm residual / hyperop gate)
        norm1 = F.rms_norm(h, (self.d_model,))
        mix_out, state = self.mixer(norm1, cos=cos, sin=sin, active_mask=active_mask, state=state)
        if self.mix_res_gate is not None:
            h = self.mix_res_gate(h, mix_out, visit_idx=visit_idx)
        elif self.visit_mix_scale is not None:
            v = min(visit_idx, self.visit_mix_scale.shape[0] - 1)
            h = h + self.visit_mix_scale[v].to(mix_out.dtype) * mix_out
        else:
            h = h + mix_out

        # 3. Compressed SwiGLU / Recursive Operator FFN (visit-conditioned)
        norm2 = F.rms_norm(h, (self.d_model,))
        if getattr(self.ffn, "needs_context", False):
            ffn_out = self.ffn(norm2, visit_idx=visit_idx, engram_raw=engram_raw, mix_out=mix_out)
        else:
            ffn_out = self.ffn(norm2, visit_idx=visit_idx)
        if self.ffn_res_gate is not None:
            h = self.ffn_res_gate(h, ffn_out, visit_idx=visit_idx)
        elif self.visit_ffn_scale is not None:
            v = min(visit_idx, self.visit_ffn_scale.shape[0] - 1)
            h = h + self.visit_ffn_scale[v].to(ffn_out.dtype) * ffn_out
        else:
            h = h + ffn_out
        return h, state


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Exact, CUDA-Graph-safe chunked `lm_head + cross_entropy` (zero full [B*T, V] logits materialization!)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        orig_shape = h.shape
        D = orig_shape[-1]
        h_2d = h.reshape(-1, D)
        t_1d = targets.reshape(-1)
        N = h_2d.shape[0]
        w_dt = weight.to(h_2d.dtype)

        with torch.no_grad():
            loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
            valid_sum = torch.zeros((), device=h.device, dtype=torch.float32)
            for i in range(0, N, chunk_size):
                j = min(i + chunk_size, N)
                logits_c = F.linear(h_2d[i:j], w_dt).float()
                t_c = t_1d[i:j]
                loss_sum = loss_sum + F.cross_entropy(logits_c, t_c, ignore_index=-100, reduction="sum")
                valid_sum = valid_sum + (t_c != -100).float().sum()
            inv_valid = 1.0 / valid_sum.clamp(min=1.0)
            loss = loss_sum * inv_valid

        ctx.save_for_backward(h_2d, weight, t_1d, inv_valid)
        ctx.orig_shape = orig_shape
        ctx.chunk_size = chunk_size
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        h_2d, weight, t_1d, inv_valid = ctx.saved_tensors
        N, D = h_2d.shape
        chunk_size = ctx.chunk_size
        h_dt = h_2d.dtype
        w_dt = weight.to(h_dt)
        scale = grad_loss.float() * inv_valid

        dh_2d = torch.empty_like(h_2d)
        dw = torch.zeros_like(w_dt)
        for i in range(0, N, chunk_size):
            j = min(i + chunk_size, N)
            h_c = h_2d[i:j]
            t_c = t_1d[i:j]
            logits_c = F.linear(h_c, w_dt).float()
            probs_c = F.softmax(logits_c, dim=-1)
            valid_f = (t_c != -100).float()
            t_safe = t_c.clamp(min=0)
            probs_c.scatter_add_(1, t_safe.unsqueeze(1), (-valid_f).unsqueeze(1))
            probs_c.mul_((scale * valid_f).unsqueeze(1))
            dlogits_c = probs_c.to(h_dt)
            dh_2d[i:j] = torch.matmul(dlogits_c, w_dt)
            dw.addmm_(dlogits_c.T, h_c)

        return dh_2d.view(ctx.orig_shape), dw.to(weight.dtype), None, None


class RONModel(nn.Module):
    """Full Recursive Operator Network Language Model."""

    def __init__(self, cfg: RONConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        if cfg.use_engram:
            self.engram_store = EngramTableStore(
                engram_dim=cfg.engram_dim,
                num_heads_per_order=cfg.engram_heads_per_order,
                table_size=cfg.engram_table_size,
                tensorized=cfg.engram_tensorized,
                tensor_rank=cfg.engram_tensor_rank,
            )
            self.engram_proj = (
                nn.Linear(cfg.engram_dim, cfg.d_model, bias=False)
                if cfg.engram_lean_gate
                else None
            )
            engram_set = (
                set(cfg.engram_layers)
                if cfg.engram_layers is not None
                else set(range(0, cfg.n_layers, 2))
            )
        else:
            self.engram_store = None
            self.engram_proj = None
            engram_set = set()

        if cfg.block_type == "post_transformer_120u":
            mv_v5 = max(cfg.max_visits, cfg.loop_repeats) if cfg.routing_mode == "loop" else cfg.max_visits
            h_quad = cfg.v5_h_quad if cfg.v5_h_quad is not None else max(64, (int(round(cfg.d_model * 1.3125)) // 16) * 16)
            h_weyl = cfg.v5_h_weyl if cfg.v5_h_weyl is not None else 2 * h_quad
            n_kv = cfg.n_heads if cfg.n_kv_heads is None else cfg.n_kv_heads
            blks: List[nn.Module] = []
            pat = tuple(cfg.macro_block_pattern) if cfg.macro_block_pattern is not None else None
            for i in range(cfg.n_layers):
                mixer_inner: Optional[nn.Module] = None
                if pat is not None:
                    m_kind = pat[i % len(pat)].lower()
                    if m_kind == "mla":
                        mixer_inner = None
                    elif m_kind == "kda":
                        mixer_inner = KDAMixer(cfg.d_model, cfg.n_heads, chunk_size=cfg.kda_chunk_size)
                    elif m_kind == "gda":
                        mixer_inner = GDAMixer(
                            cfg.d_model,
                            cfg.n_heads,
                            chunk_size=cfg.gda_chunk_size,
                            mode="joint",
                            shared_rot_plane=cfg.gda_shared_rot_plane,
                            dropout=cfg.dropout,
                        )
                    elif m_kind == "csa":
                        mixer_inner = MultiResSlidingConvCSA(
                            cfg.d_model,
                            cfg.n_heads,
                            n_kv_heads=n_kv,
                            local_w=cfg.mres_local_w,
                            strides=cfg.mres_strides,
                        )
                    else:
                        raise ValueError(f"Unknown macro_block_pattern mixer kind: {m_kind!r}")
                else:
                    pos = i % 3
                    triad = i // 3
                    if pos == 1:
                        if triad % 2 == 0:
                            mixer_inner = KDAMixer(cfg.d_model, cfg.n_heads, chunk_size=cfg.kda_chunk_size)
                        else:
                            mixer_inner = GDAMixer(
                                cfg.d_model,
                                cfg.n_heads,
                                chunk_size=cfg.gda_chunk_size,
                                mode="joint",
                                shared_rot_plane=cfg.gda_shared_rot_plane,
                                dropout=cfg.dropout,
                            )
                    elif pos == 2:
                        mixer_inner = MultiResSlidingConvCSA(
                            cfg.d_model,
                            cfg.n_heads,
                            n_kv_heads=n_kv,
                            local_w=cfg.mres_local_w,
                            strides=cfg.mres_strides,
                        )
                eng_inj = EngramInjector(cfg.d_model, cfg.engram_dim, lean=cfg.engram_lean_gate) if (i in engram_set) else None
                blks.append(
                    PostTransformer120UQuadBlock(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        layer_idx=i,
                        n_layers=cfg.n_layers,
                        n_kv_heads=n_kv,
                        mla_kv_latent_dim=cfg.mla_kv_latent_dim if cfg.mla_kv_latent_dim is not None else max(8, (n_kv * (cfg.d_model // cfg.n_heads)) // 2),
                        h_weyl=h_weyl,
                        h_quad=h_quad,
                        h_herm=cfg.v5_h_herm,
                        max_visits=mv_v5,
                        engram_inj=eng_inj,
                        engram_visit_limit=None,
                        mixer_inner=mixer_inner,
                        pass2_init=cfg.loop_pass2_init,
                        gate_rank=cfg.residual_gate_rank,
                        use_octonion_gate=cfg.v5_octonion_gate,
                    )
                )
            self.blocks = nn.ModuleList(blks)
        else:
            self.blocks = nn.ModuleList(
                [RONBlock(cfg, i, has_engram=(i in engram_set)) for i in range(cfg.n_layers)]
            )
        # Optional cross-depth Construction A Phi_q Depth-Fold at mid-network & final GQA sync
        if cfg.residual_mode == "phiq_depthfold":
            self.depth_fold_mid = PhiQDepthFold(cfg.d_model, n_states=3, init_q=0.50)
            self.depth_fold_end = PhiQDepthFold(cfg.d_model, n_states=3, init_q=0.50)
        else:
            self.depth_fold_mid = None
            self.depth_fold_end = None

        # Optional Causal Macro-Depth Kernel-Gram / 5D Nilpotent Depth-8 Evolution for quad_triad & macro_loop
        if (
            cfg.depth_trajectory_mode in ("causal_kgram", "causal_nilp8")
            and cfg.routing_mode == "loop"
            and cfg.loop_mode in ("quad_triad", "macro_loop")
        ):
            from .depth_trajectory import KernelGramTrajectoryCondenser, OctonionTrajectoryCondenser

            if cfg.loop_mode == "quad_triad":
                n_tot_stages = 4 * max(cfg.loop_repeats, 1)
            else:
                total_eff = cfg.n_layers * max(cfg.loop_repeats, 1)
                if total_eff % 8 == 0:
                    n_tot_stages = 8
                else:
                    g_sz = len(cfg.macro_block_pattern) if cfg.macro_block_pattern else 3
                    n_tot_stages = (cfg.n_layers // g_sz) * max(cfg.loop_repeats, 1)
            self.depth_boundary_condensers: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    str(k): KernelGramTrajectoryCondenser(
                        cfg.d_model, n_stages=k, hidden_k=16, init_alpha=0.05, use_phiq=False
                    )
                    for k in range(2, n_tot_stages)
                }
            )
            if cfg.depth_trajectory_mode == "causal_nilp8" and n_tot_stages == 8:
                from .five_d_integration import NilpotentDepth8Condenser
                self.depth_decoder_nilp8: Optional[nn.Module] = NilpotentDepth8Condenser(cfg.d_model, init_alpha=0.05)
                self.depth_decoder_kgram: Optional[nn.Module] = None
                self.depth_decoder_oct: Optional[nn.Module] = None
            else:
                self.depth_decoder_nilp8 = None
                self.depth_decoder_kgram = KernelGramTrajectoryCondenser(
                    cfg.d_model, n_stages=n_tot_stages, init_alpha=0.05, use_phiq=True
                )
                self.depth_decoder_oct = (
                    OctonionTrajectoryCondenser(cfg.d_model, init_alpha=0.05, use_phiq=False)
                    if n_tot_stages == 8
                    else None
                )
        else:
            self.depth_boundary_condensers = None
            self.depth_decoder_nilp8 = None
            self.depth_decoder_kgram = None
            self.depth_decoder_oct = None
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        # Lazily built RoPE cache
        self._rope_cache: Optional[Tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor]] = None

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cache is not None
            and self._rope_cache[0] >= seq_len
            and self._rope_cache[1] == device
            and self._rope_cache[2] == dtype
        ):
            return self._rope_cache[3][:, :, :seq_len, :], self._rope_cache[4][:, :, :seq_len, :]
        cos, sin = build_rope_cache(
            seq_len, self.cfg.d_model // self.cfg.n_heads, device, dtype, base=self.cfg.rope_base
        )
        self._rope_cache = (seq_len, device, dtype, cos, sin)
        return cos, sin

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        ponder_scale: float = 1.0,
        sync_stats: bool = True,
        return_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, float]]:
        B, T = input_ids.shape
        h = self.tok_emb(input_ids)
        cos, sin = self._get_rope(T, h.device, h.dtype)
        if self.engram_store is not None:
            engram_raw = self.engram_store(input_ids)
            if self.engram_proj is not None:
                engram_raw = self.engram_proj(engram_raw)
        else:
            engram_raw = None

        aux_loss = h.new_zeros(())
        stats: Dict[str, float] = {}

        if self.cfg.routing_mode == "static":
            use_gc = self.cfg.grad_checkpoint and self.training and h.requires_grad
            h_emb = h
            h_gqa0 = None
            h_mid = None
            mid_idx = self.cfg.n_layers // 2 - 1
            for idx, blk in enumerate(self.blocks):
                if use_gc:
                    if engram_raw is not None:
                        def _blk_fn(_h, _e, _b=blk):
                            return _b(_h, cos, sin, engram_raw=_e, visit_idx=0)[0]
                        h = torch.utils.checkpoint.checkpoint(_blk_fn, h, engram_raw, use_reentrant=False)
                    else:
                        def _blk_fn(_h, _b=blk):
                            return _b(_h, cos, sin, engram_raw=None, visit_idx=0)[0]
                        h = torch.utils.checkpoint.checkpoint(_blk_fn, h, use_reentrant=False)
                else:
                    h, _ = blk(h, cos, sin, engram_raw=engram_raw, visit_idx=0)
                if self.depth_fold_mid is not None:
                    if idx == 0:
                        h_gqa0 = h
                    elif idx == mid_idx:
                        h = self.depth_fold_mid([h_emb, h_gqa0 if h_gqa0 is not None else h_emb, h])
                        h_mid = h
                    elif idx == self.cfg.n_layers - 1:
                        h = self.depth_fold_end([h_gqa0 if h_gqa0 is not None else h_emb, h_mid if h_mid is not None else h_emb, h])
            stats["avg_ticks"] = float(self.cfg.n_layers)
        elif self.cfg.routing_mode == "loop":
            # Synchronous block-level looping (100% CUDA-Graph safe, strictly 0.00e+00 causal!).
            # Each pass starts its causal sequence mixer fresh (state=None) over the
            # refined hidden states h_{0..t} so end-of-sequence state S_{T-1} NEVER
            # wraps back into t=0.
            # Supports 4 schedules via `cfg.loop_mode`:
            #   - "middle": 0 -> [1..L-2] x R -> L-1             (Huginn / full-core loop)
            #   - "micro":  b0 x R -> b1 x R -> ... -> b_{L-1} x R (individual-block loop)
            #   - "upper":  0..mid_lo-1 -> [mid_lo..L-2] x R -> L-1 (upper reasoning-core loop)
            #   - "twin":   0 -> [1..mid_lo-1] x R -> mid_lo,mid_hi -> [mid_hi+1..L-2] x R -> L-1
            L = self.cfg.n_layers
            R = self.cfg.loop_repeats
            use_gc = self.cfg.grad_checkpoint and self.training and h.requires_grad

            def _run_blk(h_in: torch.Tensor, blk: RONBlock, v_idx: int) -> torch.Tensor:
                if use_gc:
                    if engram_raw is not None:
                        def _fn(_h, _e, _b=blk, _v=v_idx):
                            return _b(_h, cos, sin, engram_raw=_e, visit_idx=_v)[0]
                        return torch.utils.checkpoint.checkpoint(_fn, h_in, engram_raw, use_reentrant=False)
                    else:
                        def _fn(_h, _b=blk, _v=v_idx):
                            return _b(_h, cos, sin, engram_raw=None, visit_idx=_v)[0]
                        return torch.utils.checkpoint.checkpoint(_fn, h_in, use_reentrant=False)
                return blk(h_in, cos, sin, engram_raw=engram_raw, visit_idx=v_idx)[0]

            ticks_run = 0
            lm = self.cfg.loop_mode
            if lm == "micro":
                for i in range(L):
                    for rep in range(R):
                        h = _run_blk(h, self.blocks[i], rep)
                        ticks_run += 1
            elif lm == "upper":
                assert L >= 4 and L % 2 == 0, f"loop_mode='upper' requires even L >= 4, got {L}"
                mid_lo = L // 2 - 1
                for i in range(0, mid_lo):
                    h = _run_blk(h, self.blocks[i], 0)
                    ticks_run += 1
                for rep in range(R):
                    for i in range(mid_lo, L - 1):
                        h = _run_blk(h, self.blocks[i], rep)
                        ticks_run += 1
                h = _run_blk(h, self.blocks[L - 1], 0)
                ticks_run += 1
            elif lm == "twin":
                assert L >= 4 and L % 2 == 0, f"loop_mode='twin' requires even L >= 4, got {L}"
                mid_lo = L // 2 - 1
                mid_hi = L // 2
                # Prelude GQA (layer 0)
                h = _run_blk(h, self.blocks[0], 0)
                ticks_run += 1
                # Lower hybrid core [1 .. mid_lo-1] repeated R times
                for rep in range(R):
                    for i in range(1, mid_lo):
                        h = _run_blk(h, self.blocks[i], rep)
                        ticks_run += 1
                # Middle GQA sync [mid_lo, mid_hi]
                h = _run_blk(h, self.blocks[mid_lo], 0)
                h = _run_blk(h, self.blocks[mid_hi], 0)
                ticks_run += 2
                # Upper hybrid core [mid_hi+1 .. L-2] repeated R times
                for rep in range(R):
                    for i in range(mid_hi + 1, L - 1):
                        h = _run_blk(h, self.blocks[i], rep)
                        ticks_run += 1
                # Coda GQA (layer L-1)
                h = _run_blk(h, self.blocks[L - 1], 0)
                ticks_run += 1
            elif lm == "twin_full":
                assert L >= 4 and L % 2 == 0, f"loop_mode='twin_full' requires even L >= 4, got {L}"
                half = L // 2
                # First half [0 .. L/2-1] (including prelude GQA 0 & mid-GQA L/2-1) repeated R times
                for rep in range(R):
                    for i in range(0, half):
                        h = _run_blk(h, self.blocks[i], rep)
                        ticks_run += 1
                # Second half [L/2 .. L-1] (including mid-GQA L/2 & coda GQA L-1) repeated R times
                for rep in range(R):
                    for i in range(half, L):
                        h = _run_blk(h, self.blocks[i], rep)
                        ticks_run += 1
            elif lm == "quad_triad":
                assert L >= 4 and L % 4 == 0, f"loop_mode='quad_triad' requires L % 4 == 0, got {L}"
                g_sz = L // 4
                use_traj = (self.depth_decoder_kgram is not None) or (self.depth_decoder_nilp8 is not None)
                h0_traj = h if use_traj else None
                traj_states: List[torch.Tensor] = []
                stage_k = 0
                # 4 independent looped groups (e.g. for L=12: 4 triads of [GQA -> GDA -> MultiResCSA] x R)
                for g in range(4):
                    lo = g * g_sz
                    hi = lo + g_sz
                    for rep in range(R):
                        for i in range(lo, hi):
                            h = _run_blk(h, self.blocks[i], rep)
                            ticks_run += 1
                        if use_traj:
                            traj_states.append(h)
                            stage_k += 1
                            if self.depth_boundary_condensers is not None and str(stage_k) in self.depth_boundary_condensers:
                                assert h0_traj is not None
                                h = self.depth_boundary_condensers[str(stage_k)](traj_states, h0_traj)
                if use_traj:
                    if self.depth_decoder_nilp8 is not None:
                        h = self.depth_decoder_nilp8(traj_states)
                    elif self.depth_decoder_kgram is not None:
                        assert h0_traj is not None
                        h = self.depth_decoder_kgram(traj_states, h0_traj)
                        if self.depth_decoder_oct is not None:
                            h = self.depth_decoder_oct(traj_states[:-1] + [h], h0_traj)
            elif lm == "macro_loop":
                assert self.cfg.macro_block_pattern is not None and len(self.cfg.macro_block_pattern) > 0, (
                    "loop_mode='macro_loop' requires non-empty macro_block_pattern"
                )
                g_sz = len(self.cfg.macro_block_pattern)
                assert L >= g_sz and L % g_sz == 0, f"loop_mode='macro_loop' requires L % {g_sz} == 0, got {L}"
                n_groups = L // g_sz
                total_eff = L * R
                use_traj = (self.depth_decoder_kgram is not None) or (self.depth_decoder_nilp8 is not None)
                tap_every = (total_eff // 8) if (use_traj and total_eff % 8 == 0) else g_sz
                h0_traj = h if use_traj else None
                traj_states_m: List[torch.Tensor] = []
                stage_k = 0
                for g in range(n_groups):
                    lo = g * g_sz
                    hi = lo + g_sz
                    for rep in range(R):
                        for i in range(lo, hi):
                            h = _run_blk(h, self.blocks[i], rep)
                            ticks_run += 1
                            if use_traj and (ticks_run % tap_every == 0):
                                traj_states_m.append(h)
                                stage_k += 1
                                if self.depth_boundary_condensers is not None and str(stage_k) in self.depth_boundary_condensers:
                                    assert h0_traj is not None
                                    h = self.depth_boundary_condensers[str(stage_k)](traj_states_m, h0_traj)
                if use_traj:
                    if self.depth_decoder_nilp8 is not None:
                        h = self.depth_decoder_nilp8(traj_states_m)
                    elif self.depth_decoder_kgram is not None:
                        assert h0_traj is not None
                        h = self.depth_decoder_kgram(traj_states_m, h0_traj)
                        if self.depth_decoder_oct is not None:
                            h = self.depth_decoder_oct(traj_states_m[:-1] + [h], h0_traj)
            elif lm == "middle":
                if L <= 2:
                    for rep in range(R):
                        for blk in self.blocks:
                            h = _run_blk(h, blk, rep)
                            ticks_run += 1
                else:
                    h = _run_blk(h, self.blocks[0], 0)
                    ticks_run += 1
                    for rep in range(R):
                        for i in range(1, L - 1):
                            h = _run_blk(h, self.blocks[i], rep)
                            ticks_run += 1
                    h = _run_blk(h, self.blocks[L - 1], 0)
                    ticks_run += 1
            else:
                raise ValueError(f"Unknown loop_mode: {lm}")
            stats["avg_ticks"] = float(ticks_run)
        else:
            h, aux_loss, stats = self._forward_dynamic(
                h, cos, sin, engram_raw, ponder_scale=ponder_scale
            )

        # Collect any MoE, SharedPrimitiveBank, or DSAMixer lightning-indexer auxiliary losses
        moe_loads = []
        for m in self.modules():
            if isinstance(m, (RONMoEFeedForward, SharedPrimitiveBankLinear)) and m.last_aux_loss is not None:
                aux_loss = aux_loss + m.last_aux_loss
                if m.last_max_load is not None:
                    moe_loads.append(m.last_max_load)
            elif isinstance(m, DSAMixer) and m.last_aux_loss is not None:
                aux_loss = aux_loss + m.last_aux_loss
        if moe_loads and sync_stats:
            stats["moe_max_load"] = float(torch.stack(moe_loads).max().item())

        h = F.rms_norm(h, (self.cfg.d_model,))
        if targets is not None and not return_logits and h.is_cuda and self.lm_head.bias is None:
            logits = None
            ce = _ChunkedLinearCrossEntropyFn.apply(h, self.lm_head.weight, targets, 256)
            loss = ce + aux_loss
            if sync_stats:
                stats["ce_loss"] = float(ce.detach().item())
                stats["aux_loss"] = float(aux_loss.detach().item())
            else:
                stats["ce_tensor"] = ce.detach()
                stats["aux_tensor"] = aux_loss.detach()
            return logits, loss, stats

        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = ce + aux_loss
            if sync_stats:
                stats["ce_loss"] = float(ce.detach().item())
                stats["aux_loss"] = float(aux_loss.detach().item())
            else:
                stats["ce_tensor"] = ce.detach()
                stats["aux_tensor"] = aux_loss.detach()
        return logits, loss, stats

    def _forward_dynamic(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        engram_raw: Optional[torch.Tensor],
        ponder_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        B, T, D = h.shape
        L = self.cfg.n_layers
        device = h.device

        cur_block = torch.zeros(B, T, dtype=torch.long, device=device)
        visit_counts = torch.zeros(B, T, L, dtype=torch.long, device=device)
        alive = torch.ones(B, T, dtype=torch.bool, device=device)
        exited_h = torch.zeros_like(h)
        block_states: List[BlockState] = [BlockState() for _ in range(L)]

        # Differentiable expected-ticks accumulator (starts at 1.0 since tick 0 always runs)
        soft_ticks = h.new_ones(())
        total_ticks = torch.zeros(B, T, device=device)
        exit_counts = [0.0 for _ in range(L + 1)]  # 0..L-1 = exited at block i; L = max_ticks timeout
        loop_backs = 0.0
        skips = 0.0
        total_actions = 0.0

        # Track STE routing gate carried from previous tick's router decision
        route_gate = torch.ones(B, T, 1, device=device, dtype=h.dtype)

        for tick in range(self.cfg.max_ticks):
            if not alive.any():
                break

            next_block = cur_block.clone()
            next_alive = alive.clone()
            next_gate = torch.ones_like(route_gate)
            new_h = h.clone()

            # Dispatch active tokens to whichever blocks are occupied on this tick
            for i in range(L):
                active_i = alive & (cur_block == i)
                if not active_i.any():
                    continue

                blk = self.blocks[i]

                # 1. Sequence-level Engram + Mixer runs ONCE per active block on this tick
                # (with optional gradient checkpointing to keep VRAM lean on 8GB GPUs)
                h_seq = h
                if blk.engram_inj is not None and engram_raw is not None:
                    h_seq = h_seq + blk.engram_inj(h_seq, engram_raw)
                norm1 = F.rms_norm(h_seq, (D,))
                if self.training and self.cfg.dynamic_checkpoint:
                    # Detach state buffers across checkpoint boundary for clean autograd,
                    # still updating persistent KV / delta state for subsequent ticks.
                    st_in = block_states[i]
                    k_in = st_in.k_buf
                    v_in = st_in.v_buf
                    ds_in = st_in.delta_state

                    def _mix_fn(x_in, k_b, v_b, ds_b, act_m, _blk=blk):
                        st = BlockState(k_buf=k_b, v_buf=v_b, delta_state=ds_b)
                        m_out, st_out = _blk.mixer(x_in, cos=cos, sin=sin, active_mask=act_m, state=st)
                        return (
                            m_out,
                            st_out.k_buf if st_out.k_buf is not None else x_in.new_empty(0),
                            st_out.v_buf if st_out.v_buf is not None else x_in.new_empty(0),
                            st_out.delta_state if st_out.delta_state is not None else x_in.new_empty(0),
                        )

                    mix_out, k_out, v_out, ds_out = torch.utils.checkpoint.checkpoint(
                        _mix_fn, norm1, k_in, v_in, ds_in, active_i, use_reentrant=False
                    )
                    block_states[i] = BlockState(
                        k_buf=k_out if k_out.numel() > 0 else None,
                        v_buf=v_out if v_out.numel() > 0 else None,
                        delta_state=ds_out if ds_out.numel() > 0 else None,
                    )
                else:
                    mix_out, block_states[i] = blk.mixer(
                        norm1, cos=cos, sin=sin, active_mask=active_i, state=block_states[i]
                    )
                h_after_mix = h_seq + mix_out

                # 2. Pack ONLY active tokens for the token-local visit-conditioned FFN & router!
                # This slashes dynamic FFN compute & VRAM from O(L * B * T) down to O(B * T).
                act_idx = active_i.nonzero(as_tuple=False)  # [N_act, 2] -> (b, t)
                b_idx, t_idx = act_idx[:, 0], act_idx[:, 1]
                h_pre_act = h[b_idx, t_idx]                 # [N_act, D]
                h_mid_act = h_after_mix[b_idx, t_idx]       # [N_act, D]
                rg_act = route_gate[b_idx, t_idx]           # [N_act, 1]
                v_act = visit_counts[b_idx, t_idx, i].clamp(max=self.cfg.max_visits - 1)

                norm2_act = F.rms_norm(h_mid_act, (D,))
                ffn_out_act = torch.empty_like(norm2_act)
                for v_val in torch.unique(v_act).tolist():
                    vm = v_act == v_val
                    ffn_out_act[vm] = blk.ffn(norm2_act[vm], visit_idx=int(v_val))

                cand_act = h_mid_act + ffn_out_act
                out_act = h_pre_act + rg_act * (cand_act - h_pre_act)

                # Scatter updated hidden states back into new_h
                new_h = new_h.clone()
                new_h[b_idx, t_idx] = out_act
                visit_counts[b_idx, t_idx, i] += 1
                total_ticks[b_idx, t_idx] += 1.0

                # 3. Packed router decision on active tokens (strictly float32 so BF16
                # never rounds 1-1e-6 -> 1.0 and produces +inf Gumbel noise!)
                logits_r, probs_r = blk.router(out_act, visit_counts[b_idx, t_idx, i], tick)
                logits_f32 = logits_r.float()
                probs_f32 = probs_r.float()
                if self.training:
                    u_rand = torch.rand(logits_f32.shape, device=device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
                    gumbel = -torch.log(-torch.log(u_rand)) * self.cfg.router_noise_scale
                    noisy = (logits_f32 + gumbel).masked_fill(~blk.router.valid_mask.unsqueeze(0), -1e9)
                    idx_max = noisy.argmax(dim=-1)
                    onehot = F.one_hot(idx_max, num_classes=6).float()
                else:
                    idx_max = logits_f32.argmax(dim=-1)
                    onehot = F.one_hot(idx_max, num_classes=6).float()

                action_idx = idx_max  # [N_act]
                p_chosen = (probs_f32 * onehot).sum(dim=-1, keepdim=True)  # [N_act, 1]
                ste_gate = (1.0 + p_chosen - p_chosen.detach()).to(h.dtype)

                # Differentiable expected-continuation contribution to soft_ticks
                if tick < self.cfg.max_ticks - 1:
                    p_cont = (1.0 - probs_f32[..., 5]).sum() / float(B * T)
                    soft_ticks = soft_ticks + p_cont

                is_exit = action_idx == 5
                deltas = torch.tensor([-2, -1, 0, 1, 2, 0], device=device, dtype=torch.long)[action_idx]
                dest = (i + deltas).clamp(0, L - 1)

                next_block[b_idx, t_idx] = dest
                exit_pos = is_exit.nonzero(as_tuple=False).squeeze(-1)
                if exit_pos.numel() > 0:
                    eb = b_idx[exit_pos]
                    et = t_idx[exit_pos]
                    next_alive[eb, et] = False
                    exited_h = exited_h.clone()
                    exited_h[eb, et] = out_act[exit_pos]
                    exit_counts[i] += float(exit_pos.numel())
                next_gate = next_gate.clone()
                next_gate[b_idx, t_idx] = ste_gate

                with torch.no_grad():
                    total_actions += float(act_idx.shape[0])
                    loop_backs += float((action_idx <= 2).sum().item())
                    skips += float((action_idx == 4).sum().item())

            h = new_h
            cur_block = next_block
            alive = next_alive
            route_gate = next_gate

        # Any token still alive at max_ticks exits with its final state
        final_h = torch.where(alive.unsqueeze(-1), h, exited_h)
        exit_counts[L] += float(alive.sum().item())
        target_t = float(self.cfg.n_layers if self.cfg.target_ticks is None else self.cfg.target_ticks)
        # Quadratic target-tick budget prevents tick-1 collapse while still allowing
        # early EXIT on easy tokens balanced by extra loops on hard tokens!
        aux_loss = (ponder_scale * self.cfg.ponder_weight) * (soft_ticks - target_t).pow(2)

        n_tok = float(B * T)
        stats = {
            "avg_ticks": float(total_ticks.mean().item()),
            "loop_back_rate": loop_backs / max(total_actions, 1.0),
            "skip_rate": skips / max(total_actions, 1.0),
            "early_exit_frac": float((~alive).float().mean().item()),
            "exit_hist": [round(c / n_tok, 3) for c in exit_counts],
        }
        return final_h, aux_loss, stats

    def wrap_with_mola(
        self,
        n_experts: int = 8,
        expert_rank: int = 64,
        shift_precision: str = "bf16",
        freeze_base: bool = True,
        router_max_visits: Optional[int] = None,
    ) -> int:
        """Phase 3 post-training hook: wrap every BitNet FFN block in continuous BF16 OperatorMoLAv2FFN
        with zero-init shift scales (0.00e+00 output change at step 0!). Returns trainable param count."""
        if freeze_base:
            for p in self.parameters():
                p.requires_grad_(False)
        for i, blk in enumerate(self.blocks):
            if isinstance(blk, PostTransformer120UQuadBlock):
                blk.e_split = OperatorMoLAv2FFN.from_pretrained_ffn(
                    blk.e_split,
                    n_experts=n_experts,
                    expert_rank=expert_rank,
                    multiplicative=True,
                    router_type="triadic",
                    layer_seed=i,
                    freeze_core=freeze_base,
                    shift_precision=shift_precision,
                    router_max_visits=router_max_visits,
                )
            else:
                blk.ffn = OperatorMoLAv2FFN.from_pretrained_ffn(
                    blk.ffn,
                    n_experts=n_experts,
                    expert_rank=expert_rank,
                    multiplicative=True,
                    router_type="triadic",
                    layer_seed=i,
                    freeze_core=freeze_base,
                    shift_precision=shift_precision,
                    router_max_visits=router_max_visits,
                )
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def expand_loop_visits(
        self,
        new_repeats: int,
        new_gamma_init: float = 0.0,
        unfreeze_res_gates: bool = True,
    ) -> int:
        """Zero-shock loop-depth expansion (e.g. R=2 -> R=4) for Phase 3 MoLA specialization.

        Preserves visits 0..old_R-1 identically, initializes new visits' `PhiQHyperopResidual`
        gamma to `new_gamma_init` (0.0 -> 0.00e+00 output diff at step 0!), caps raw Engram
        re-injection to the original visit count, and expands `SharpTriadicLogicRouter` visit biases.
        """
        old_r = self.cfg.loop_repeats
        if new_repeats <= old_r:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        for blk in self.blocks:
            blk.engram_visit_limit = old_r
            if isinstance(blk, PostTransformer120UQuadBlock):
                def _exp_v(p: nn.Parameter, zero_new: bool = False) -> nn.Parameter:
                    old = p.data
                    if old.shape[0] >= new_repeats:
                        return p
                    add_n = new_repeats - old.shape[0]
                    new_t = torch.cat((old, old[-1:].expand(add_n, *old.shape[1:]).clone()), dim=0)
                    if zero_new:
                        new_t[old.shape[0] :].zero_()
                    return nn.Parameter(new_t.to(device=old.device, dtype=old.dtype), requires_grad=p.requires_grad or unfreeze_res_gates)

                blk.max_visits = max(blk.max_visits, new_repeats)
                blk.alphas = _exp_v(blk.alphas)
                blk.visit_bias = _exp_v(blk.visit_bias)
                for br in (blk.b_entry, blk.b_exit, blk.edge_mf, blk.edge_hq):
                    br.max_visits = max(br.max_visits, new_repeats)
                    br.visit_bias = _exp_v(br.visit_bias)
                for head in (blk.e_weyl, blk.e_herm, blk.e_quat, blk.e_split):
                    if isinstance(head, OperatorMoLAv2FFN):
                        if hasattr(head.router, "out_bias") and new_repeats > head.router.max_visits:
                            rtr = head.router
                            dev, dt = rtr.out_bias.device, rtr.out_bias.dtype
                            new_b = rtr.out_bias.data[-1:].expand(new_repeats, rtr.n_experts).clone().to(device=dev, dtype=dt)
                            new_b[: rtr.max_visits].copy_(rtr.out_bias.data)
                            rtr.out_bias = nn.Parameter(new_b, requires_grad=True)
                            rtr.max_visits = new_repeats
                        core = getattr(head, "ext_ffn", None)
                        head = core if core is not None else head
                    if hasattr(head, "max_visits"):
                        head.max_visits = max(head.max_visits, new_repeats)
                    if getattr(head, "q_logit", None) is not None:
                        head.q_logit = _exp_v(head.q_logit)
                    for lin_name in ("w_gate_up", "w_gate", "w_up", "w_down"):
                        lin = getattr(head, lin_name, None)
                        if lin is not None and hasattr(lin, "in_scale"):
                            lin.max_visits = max(lin.max_visits, new_repeats)
                            lin.in_scale = _exp_v(lin.in_scale)
                            lin.out_scale = _exp_v(lin.out_scale)
                for g in blk.comp_gates:
                    if isinstance(g, PhiQHyperopResidual):
                        g.expand_visits(new_repeats, new_gamma_init=float(g.gamma.data[-1].mean().item()))
                        if unfreeze_res_gates:
                            for p in g.parameters():
                                p.requires_grad_(True)
                blk.out_res.expand_visits(new_repeats, new_gamma_init=new_gamma_init)
                if unfreeze_res_gates:
                    for p in blk.out_res.parameters():
                        p.requires_grad_(True)
                continue
            for gate in (blk.mix_res_gate, blk.ffn_res_gate):
                if isinstance(gate, PhiQHyperopResidual):
                    gate.expand_visits(new_repeats, new_gamma_init=new_gamma_init)
                    if unfreeze_res_gates:
                        for p in gate.parameters():
                            p.requires_grad_(True)
            if isinstance(blk.ffn, OperatorMoLAv2FFN) and hasattr(blk.ffn.router, "out_bias"):
                rtr = blk.ffn.router
                old_mv = rtr.max_visits
                if new_repeats > old_mv:
                    dev, dt = rtr.out_bias.device, rtr.out_bias.dtype
                    new_b = rtr.out_bias.data[-1:].expand(new_repeats, rtr.n_experts).clone().to(device=dev, dtype=dt)
                    new_b[:old_mv].copy_(rtr.out_bias.data)
                    rtr.out_bias = nn.Parameter(new_b, requires_grad=True)
                    rtr.max_visits = new_repeats
        self.cfg.loop_repeats = new_repeats
        self.cfg.max_visits = max(self.cfg.max_visits, new_repeats)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def honest_summary(self, scale_bits: int = 16) -> Dict[str, float]:
        """Report trainable shadow params, deployed bytes, FFN BPW, and Engram table vs gate MB."""
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        ffn_raw_bin = 0.0
        ffn_tot_bits = 0.0
        ffn_nominal = 0.0
        ffn_param_ids = set()
        for m in self.modules():
            if isinstance(m, OperatorBase):
                b = m.deployed_bits(scale_bits=scale_bits)
                ffn_raw_bin += b["raw_binary_bits"]
                ffn_tot_bits += b["total_bits"]
                ffn_nominal += m.in_features * m.out_features
                for p in m.parameters():
                    ffn_param_ids.add(id(p))
            elif isinstance(m, (OperatorMoLAFFN, OperatorMoLAv2FFN)):
                b = m.extra_deployed_bits(scale_bits=scale_bits)
                ffn_raw_bin += b["raw_bits"]
                ffn_tot_bits += b["total_bits"]
                for p in m.parameters():
                    ffn_param_ids.add(id(p))
            elif isinstance(
                m,
                (
                    ReversiblePhiQLogicFFN,
                    DeepHadamardSplineFFN,
                    DeepHadamardPhiQGatedFFN,
                    DeepHadamardTriadicLogicFFN,
                ),
            ):
                b = m.deployed_bits(scale_bits=scale_bits)
                ffn_raw_bin += b["raw_bits"]
                ffn_tot_bits += b["total_bits"]
                ffn_nominal += 3 * self.cfg.d_model * self.cfg.ffn_hidden_dim()
                for p in m.parameters():
                    ffn_param_ids.add(id(p))

        # Separate Engram lookup table bytes from Engram gate/projection bytes (control #12)
        engram_table_params = (
            sum(p.numel() for p in self.engram_store.parameters())
            if self.engram_store is not None
            else 0
        )
        engram_gate_params = (
            sum(p.numel() for p in self.engram_proj.parameters())
            if self.engram_proj is not None
            else 0
        ) + sum(
            sum(p.numel() for p in blk.engram_inj.parameters())
            for blk in self.blocks
            if blk.engram_inj is not None
        )

        non_ffn_params = sum(p.numel() for p in self.parameters() if id(p) not in ffn_param_ids)
        total_deployed_bits = ffn_tot_bits + non_ffn_params * scale_bits
        bits_to_mb = 8.0 * 1024 * 1024
        return {
            "trainable_params": float(total_trainable),
            "non_ffn_params": float(non_ffn_params),
            "ffn_nominal_weights": float(ffn_nominal),
            "ffn_bpw_raw": ffn_raw_bin / max(ffn_nominal, 1.0),
            "ffn_bpw_total": ffn_tot_bits / max(ffn_nominal, 1.0),
            "ffn_deployed_mb": ffn_tot_bits / bits_to_mb,
            "engram_table_mb": (engram_table_params * scale_bits) / bits_to_mb,
            "engram_gate_mb": (engram_gate_params * scale_bits) / bits_to_mb,
            "deployed_mb": total_deployed_bits / bits_to_mb,
        }
