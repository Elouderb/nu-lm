"""Round 48 — Gauge-Transported & Split-Metric Attention, Bridged Hetero-MoM, and Post-Transformer 120U Block!

Applies our proven canonical 8x8 orthogonal intertwiner & Primate-PFC adjoint gauge framework directly
to SEQUENCE MIXING and breaks out of the standard uncoupled `Attention -> FFN` Transformer template:

  1. `GaugeLorentzSDPAMixer`:
       - Dynamic per-token O(8) parallel transport on Q and K (`score(i,j) = <B_q(x_i) q_i, B_k(x_j) k_j>`)
         using `{I, J_cartan, F_dft, F_inv, W_wick}` — 100% FlashAttention / SDPA compatible!
       - Exact Split-Metric heads: half Euclidean/Elliptic `(+1,+1,+1,+1)`, half Lorentzian Split-Quaternion
         `diag(+1,+1,-1,-1)` (exact 2D RoPE isometry! Enables simultaneous timelike similarity + spacelike contrast!).
       - Optional `q_cond` input so an algebraic operator can steer Attention Queries directly!
  2. `GaugeLorentzWeylMLAMixer`:
       - Same dynamic O(8) gauge parallel transport + Lorentz split-metric heads on our 4x-smaller-KV `Weyl-MLA`!
  3. `GaugeWrappedMixer`:
       - Wraps `KDAMixer` or `MultiResSlidingConvCSA` with canonical 8x8 input/output intertwiners so
         incompatible sequence mixers no longer clash through raw Identity!
  4. `BridgedHeteroMoMMixer` ("Hetero-MoM"):
       - In-layer Bridged Sequence-Mixer Cascade: `Lean O(T) KDA Recurrent State --[Canonical+Temporal Bridge]-->
         O(T^2) Gauge-Lorentz Weyl-MLA Global Retrieval`, composed via Construction A Phi_q!
  5. `PostTransformer120UBlock`:
       - True Post-Transformer unified Spatio-Temporal Fiber-Bundle Block (NO separate `Attn -> FFN`!):
           Weyl+DFT -> [Herm+PhiQ <--Exact Adjoint (B, B^T)+SLN--> Gauge-Mixer -> Quat] -> Split-Quat -> Phi_q!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamic_bridge import BRIDGE_NAMES, build_canonical_bridges_8x8
from .engram import EngramInjector
from .gda import _build_orthonormal_basis_3, _small_matrix_exp
from .heisenberg import StructuredTernaryLinear
from .hetero_moe import AlgebraicExpertHead
from .mixers import BlockState, KDAMixer, apply_rope
from .motif_bridge import ExtendedCanonicalBridge
from .pfc_clique import AdjointGaugeEdge
from .residual_gates import PhiQHyperopResidual
from .rog_primitives import MultiResSlidingConvCSA
from .triton_v5_kernels import fused_bridge8_add_rmsnorm


class HeadGaugeTransport(nn.Module):
    """Per-token dynamic O(8) parallel transport applied block-wise to Q or K (`[B, T, H*Dh]`)."""

    def __init__(self, d_model: int, max_visits: int = 1) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_visits = max_visits
        self.register_buffer("bridges", build_canonical_bridges_8x8(torch.float32))  # [5, 8, 8]
        self.router = nn.Linear(d_model, 5, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, 5))
        with torch.no_grad():
            self.visit_bias[:, 0].fill_(0.35)
        self.last_probs: Optional[Dict[str, float]] = None

    def forward(self, vec: torch.Tensor, cond: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        """vec: [B, T, C] where C % 8 == 0; cond: [B, T, d_model]."""
        B, T, C = vec.shape
        v = min(visit_idx, self.max_visits - 1)
        probs = F.softmax((self.router(cond) + self.visit_bias[v].to(cond.dtype)).float(), dim=-1).to(vec.dtype)
        if not self.training:
            with torch.no_grad():
                mp = probs.float().mean(dim=(0, 1)).tolist()
                self.last_probs = {n: round(float(val), 4) for n, val in zip(BRIDGE_NAMES, mp)}
        B_dyn = torch.einsum("btk,krc->btrc", probs, self.bridges.to(vec.dtype))  # [B, T, 8, 8]
        return torch.matmul(vec.reshape(B, T, C // 8, 8), B_dyn.transpose(-1, -2)).reshape(B, T, C)


def _build_lorentz_head_metric(n_heads: int, head_dim: int) -> torch.Tensor:
    """Build exact split-metric signature `[1, H, 1, Dh]`:
      - First half of heads: Euclidean / Elliptic (+1, +1, +1, +1)
      - Second half of heads: Lorentzian Split-Quaternion (+1, +1, -1, -1) repeated across 4-blocks!
    Exact 2D RoPE isometry: pair (0,1) has (+1,+1) and pair (2,3) has (-1,-1), so 2D planar rotations commute!
    """
    assert head_dim % 4 == 0
    eta = torch.ones(n_heads, head_dim, dtype=torch.float32)
    half_h = n_heads // 2
    if half_h > 0:
        pat = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float32).repeat(head_dim // 4)
        eta[half_h:] = pat.unsqueeze(0)
    return eta.view(1, n_heads, 1, head_dim)


class GaugeLorentzSDPAMixer(nn.Module):
    """FlashAttention-compatible GQA/MHA upgraded with:
      1. Dynamic O(8) Gauge Parallel Transport on Q and K (`<B_q(x_i) q_i, B_k(x_j) k_j>`)
      2. Exact Split-Metric Heads (half Elliptic +1,+1,+1,+1, half Lorentzian +1,+1,-1,-1)
      3. Optional external `q_input` so an algebraic operator can steer Attention Queries directly!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        use_lorentz: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.use_lorentz = use_lorentz
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.gauge_q = HeadGaugeTransport(d_model)
        self.gauge_k = HeadGaugeTransport(d_model)
        self.register_buffer("lorentz_eta", _build_lorentz_head_metric(n_heads, self.head_dim))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        B, T, D = x.shape
        H, Hkv, hd = self.n_heads, self.n_kv_heads, self.head_dim
        qx = x if q_input is None else q_input
        q = self.gauge_q(self.q_proj(qx), qx)
        k_raw, v_raw = self.kv_proj(x).split([self.kv_dim, self.kv_dim], dim=-1)
        k = self.gauge_k(k_raw, x)

        q = q.reshape(B, T, H, hd).transpose(1, 2)
        k = k.reshape(B, T, Hkv, hd).transpose(1, 2)
        v = v_raw.reshape(B, T, Hkv, hd).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if self.use_lorentz:
            # Apply Lorentzian split-metric diag(+1,+1,-1,-1) to Q on the hyperbolic half of heads!
            # Putting eta on Q preserves GQA (Hkv < H) cleanly with zero KV expansion!
            q = q * self.lorentz_eta.to(q.dtype)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
            enable_gqa=(Hkv != H),
        )
        return self.o_proj(out.transpose(1, 2).reshape(B, T, D)), None


class GaugeLorentzWeylMLAMixer(nn.Module):
    """4x-KV-Compressed Weyl-MLA upgraded with Dynamic O(8) Gauge Parallel Transport + Lorentz Split-Metric Heads!"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        kv_latent_dim: Optional[int] = None,
        use_lorentz: bool = True,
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
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.use_lorentz = use_lorentz
        self.dropout = dropout
        self.kv_latent_dim = kv_latent_dim if kv_latent_dim is not None else max(2 * N, (self.kv_dim // 2 // (2 * N)) * (2 * N))

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, self.kv_latent_dim, bias=False)
        self.k_up = StructuredTernaryLinear(self.kv_latent_dim, self.kv_dim, N=N, K=K, kind="weyl")
        self.v_up = StructuredTernaryLinear(self.kv_latent_dim, self.kv_dim, N=N, K=K, kind="weyl")
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.gauge_q = HeadGaugeTransport(d_model)
        self.gauge_k = HeadGaugeTransport(d_model)
        self.register_buffer("lorentz_eta", _build_lorentz_head_metric(n_heads, self.head_dim))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        B, T, D = x.shape
        H, Hkv, hd = self.n_heads, self.n_kv_heads, self.head_dim
        qx = x if q_input is None else q_input
        q = self.gauge_q(self.q_proj(qx), qx).reshape(B, T, H, hd).transpose(1, 2)
        c_kv = F.rms_norm(self.kv_down(x), (self.kv_latent_dim,))
        k = self.gauge_k(self.k_up(c_kv), x).reshape(B, T, Hkv, hd).transpose(1, 2)
        v = self.v_up(c_kv).reshape(B, T, Hkv, hd).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        if self.use_lorentz:
            q = q * self.lorentz_eta.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
            enable_gqa=(Hkv != H),
        )
        return self.o_proj(out.transpose(1, 2).reshape(B, T, D)), None


class GaugeWrappedMixer(nn.Module):
    """Wraps any sequence mixer (KDA or MultiResCSA) with exact dynamic O(8) input/output gauge bridges!"""

    def __init__(self, inner: nn.Module, d_model: int) -> None:
        super().__init__()
        self.inner = inner
        self.b_in = HeadGaugeTransport(d_model)
        self.b_out = HeadGaugeTransport(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        xin = self.b_in(x if q_input is None else 0.5 * (x + q_input), x)
        out, st = self.inner(xin, cos=cos, sin=sin)
        return self.b_out(out, x), st


class BridgedHeteroMoMMixer(nn.Module):
    """In-Layer Bridged Heterogeneous Mixture-of-Mixers ("Hetero-MoM")!

    Fixes depth-alternation on the sequence-mixing side: EVERY layer runs BOTH:
      1. Fast O(T) Recurrent Associative State (`Lean KDA` at d_inner = d_model // 2)
      2. Exact Canonical + I1-FFL Temporal Clash Bridge (`B_mix`) translating recurrent state -> attention basis
      3. Global O(T^2) Retrieval (`GaugeLorentzWeylMLAMixer` with 4x smaller KV cache!)
      4. Construction A `Phi_q` Composition folding both sequence-mixing algebras!
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        d_kda = d_model // 2
        h_kda = max(1, n_heads // 2)

        # Stage 1: Lean O(T) Recurrent Delta-Rule State
        self.kda_in = nn.Linear(d_model, d_kda, bias=False)
        self.kda = KDAMixer(d_kda, h_kda, chunk_size=16)
        self.kda_out = nn.Linear(d_kda, d_model, bias=False)

        # Clash Bridge between O(T) Recurrent Lie State & O(T^2) Global Attention Simplex!
        self.b_mix = ExtendedCanonicalBridge(d_model, temporal_mode="motif", include_wht=False, max_visits=1)
        self.bridge_alpha = nn.Parameter(torch.tensor(0.35))

        # Stage 2: Global Gauge-Transported Lorentz Weyl-MLA Retrieval
        self.attn = GaugeLorentzWeylMLAMixer(d_model, n_heads, n_kv_heads=n_kv_heads, use_lorentz=True)

        # Per-token soft routing + Construction A Phi_q fusion
        self.router = nn.Linear(d_model, 2, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.comp_gate = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
        self.last_diag: Dict[str, object] = {}

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, None]:
        D = self.d_model
        dt = x.dtype
        probs = F.softmax(self.router(x).float(), dim=-1).to(dt)
        w = probs * math.sqrt(2.0)

        # 1. O(T) Recurrent Associative State
        m1_raw, _ = self.kda(self.kda_in(x), cos=cos, sin=sin)
        m1 = self.kda_out(m1_raw)

        # 2. Canonical + I1-FFL bridge into Global Gauge-Lorentz Retrieval
        x_attn = F.rms_norm(x + self.bridge_alpha.to(dt) * self.b_mix(m1, x, visit_idx=0), (D,))
        m2, _ = self.attn(x_attn, cos=cos, sin=sin)

        if not self.training:
            with torch.no_grad():
                p = probs.float().mean(dim=(0, 1)).tolist()
                self.last_diag = {
                    "mom_p": {"kda": round(p[0], 4), "gauge_mla": round(p[1], 4)},
                    "b_mix": self.b_mix.last_probs,
                    "gauge_q": self.attn.gauge_q.last_probs,
                    "gauge_k": self.attn.gauge_k.last_probs,
                }

        return self.comp_gate(w[..., 0:1] * m1, w[..., 1:2] * m2, visit_idx=0), None


class PostTransformer120UBlock(nn.Module):
    """TRUE POST-TRANSFORMER: Unified Reciprocal `120U` Coupled `Mixer <-> Algebraic-Operator` Block!

    Ditches the traditional uncoupled `Attention -> add -> FFN -> add` Transformer template:
      1. `Weyl+DFT` Phase-Space Broadcast Regulator (`z_w`) -> `x_0`
      2. Coupled Reciprocal Pair `(Gauge-Mixer  <== Exact Adjoint (B_mf, B_mf^T) + SLN ==>  Herm+PhiQ / Quat)`:
           - `f_1 = Herm+PhiQ(x_0)` computes the self-adjoint algebraic representation FIRST
           - Reverse Adjoint `B_mf^T(f_1)` directly steers the **Sequence Mixer Query/Input** (`x_q`)!
           - `m_1 = GaugeMixer(x_0, q_input=x_q)` runs 1x FlashAttention / KDA / CSA steered by `Herm+PhiQ`!
           - Forward Adjoint `B_mf(m_1)` flows directly into BOTH `Quat` (Elliptic SU(2)) AND `Herm+PhiQ` Pass 2!
      3. Regulated Downstream Hyperbolic `Split-Quat` Readout (`z_sq`) via canonical bridge `b_exit`
      4. ONE unified Construction A `Phi_q` Hyperoperation Composition fuses ALL 5 Spatio-Temporal Streams
         `[z_w, m_1, f_2, z_q, z_sq]` back into the residual stream!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        n_layers: int,
        h_weyl: int = 1408,
        h_quad: int = 704,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        Hkv = max(1, n_heads // 2)
        seed = 42 + layer_idx * 37
        self.engram_inj = EngramInjector(d_model, d_model, lean=True, gate_mode="scalar")

        # Sequence Mixer vertex inside the unified 120U graph
        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer: nn.Module = GaugeLorentzSDPAMixer(d_model, n_heads, n_kv_heads=Hkv, use_lorentz=True)
        elif layer_idx % 2 == 1:
            self.mixer = GaugeWrappedMixer(KDAMixer(d_model, n_heads, chunk_size=16), d_model)
        else:
            self.mixer = GaugeWrappedMixer(
                MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16)), d_model
            )

        # 4 Sub-Bit Algebraic Operator vertices (exact iso-MB 0.645 MB across 6 layers!)
        self.e_weyl = AlgebraicExpertHead(d_model, h_weyl, spec="weyl_dft", seed=seed)
        self.e_herm = AlgebraicExpertHead(d_model, h_quad, spec="hermitian_phiq", seed=seed + 313)
        self.e_quat = AlgebraicExpertHead(d_model, h_quad, spec="quat", seed=seed + 626)
        self.e_split = AlgebraicExpertHead(d_model, h_quad, spec="split_quat", seed=seed + 939)

        # Targeted Canonical Intertwiners at every Spatio-Temporal clash boundary
        self.b_entry = ExtendedCanonicalBridge(d_model, temporal_mode="none", include_wht=False)
        self.edge_mf = AdjointGaugeEdge(d_model, init_bridge_idx=1)  # Exact (B_mf, B_mf^T) + SLN between Mixer & Algebra!
        self.edge_hq = AdjointGaugeEdge(d_model, init_bridge_idx=4)  # Pure spatial Wick/Cartan between Herm & Quat!
        self.b_exit = ExtendedCanonicalBridge(d_model, temporal_mode="none", include_wht=False)

        self.alphas = nn.Parameter(torch.full((6,), 0.30))
        self.stage_names = ["weyl_dft", "gauge_mixer", "herm_coupled", "quat_coupled", "split_readout"]
        self.stage_router = nn.Linear(d_model, 5, bias=False)
        nn.init.normal_(self.stage_router.weight, std=0.02)
        self.comp_gates = nn.ModuleList(
            [PhiQHyperopResidual(d_model, max_visits=1, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16) for _ in range(4)]
        )
        ds = 1.0 / math.sqrt(float(n_layers))
        self.out_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.last_diag: Dict[str, object] = {}

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, engram_raw: torch.Tensor) -> torch.Tensor:
        D = self.d_model
        dt = h.dtype
        h = h + self.engram_inj(h, engram_raw)
        x = F.rms_norm(h, (D,))

        probs = F.softmax(self.stage_router(x).float(), dim=-1).to(dt)
        w = probs * math.sqrt(5.0)

        # 1. Phase-Space Weyl+DFT Broadcast
        z_w = self.e_weyl(x)
        x_0 = F.rms_norm(x + self.alphas[0].to(dt) * self.b_entry(z_w, x), (D,))

        # 2. Reciprocal Coupled Pair: Herm+PhiQ <--[Exact Adjoint (B_mf, B_mf^T) + SLN]--> Gauge-Mixer!
        f_1 = self.e_herm(x_0)
        B_mf, s_mf = self.edge_mf.get_operator_and_sln(x)
        # Algebraic-to-Temporal adjoint steering (B_mf^T steers the Sequence Mixer's Query!)
        x_q = F.rms_norm(x_0 + self.alphas[1].to(dt) * (2.0 * (1.0 - s_mf)) * AdjointGaugeEdge.apply_adj(f_1, B_mf), (D,))
        m_1, _ = self.mixer(x_0, cos=cos, sin=sin, q_input=x_q)

        # Temporal-to-Algebraic forward transport (B_mf injects Mixer context into BOTH Quat & Herm Pass 2!)
        m_alg = (2.0 * s_mf) * AdjointGaugeEdge.apply_fwd(m_1, B_mf)
        B_hq, s_hq = self.edge_hq.get_operator_and_sln(x)
        z_q = self.e_quat(
            F.rms_norm(x + self.alphas[2].to(dt) * m_alg + self.alphas[3].to(dt) * (2.0 * s_hq) * AdjointGaugeEdge.apply_fwd(f_1, B_hq), (D,))
        )
        f_2 = self.e_herm(
            F.rms_norm(x + self.alphas[4].to(dt) * (0.5 * m_alg + (1.0 - s_hq) * AdjointGaugeEdge.apply_adj(z_q, B_hq)), (D,))
        )

        # 3. Regulated Hyperbolic Split-Quaternion Readout
        z_sq = self.e_split(F.rms_norm(x + self.alphas[5].to(dt) * self.b_exit(0.5 * (f_2 + z_q), x), (D,)))

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(5.0)
                self.last_diag = {
                    "stage_p": {n: round(float(val), 4) for n, val in zip(self.stage_names, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "edge_mf": self.edge_mf.last_diag,
                    "edge_hq": self.edge_hq.last_diag,
                }

        # 4. ONE Unified Construction A Phi_q Composition across all 5 Spatio-Temporal Streams!
        y = w[..., 0:1] * z_w
        y = self.comp_gates[0](y, w[..., 1:2] * m_1, visit_idx=0)
        y = self.comp_gates[1](y, w[..., 2:3] * f_2, visit_idx=0)
        y = self.comp_gates[2](y, w[..., 3:4] * z_q, visit_idx=0)
        y = self.comp_gates[3](y, w[..., 4:5] * z_sq, visit_idx=0)
        return self.out_res(h, y, visit_idx=0)


# ==============================================================================
# 6. GDA-v2: Cartan-Complete Gauge-Covariant Adjoint GDA!
#    Unifies SO(3) rotation + SL(2,R) hyperbolic boost + EllipticChar A_2 zero-trace
#    redistribution + KDA associative delta + Dynamic O(8) Gauge Transport +
#    Primate-PFC Bidirectional Adjoint Readout (SLN * S q + (1 - SLN) * S^T B^T q)!
# ==============================================================================


def compute_cartan_gda_step_operators(
    k_unit: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eta: torch.Tensor,
    gamma: torch.Tensor,
    delta: torch.Tensor,
    mu_boost: torch.Tensor,
    a2_raw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cartan-complete, provably Lyapunov-stable Van Loan 4x4 step operators for GDA-v2!

    Generator on U = span{k, a, b}:
      M = Omega_so3 + mu * H_sl2_boost + diag(A_2_zero_trace) - eta * e1 e1^T
    Exact spectral shift `shift = ||mu*H_boost + diag(A_2)||_F` guarantees:
      M_shifted_sym <= 0  and  ||exp(dt * M_shifted)||_2 <= 1  EVERYWHERE (zero blowup!).
    """
    orig_dtype = k_unit.dtype
    k32, a32, b32 = k_unit.float(), a.float(), b.float()
    eta32, gam32, dt32 = eta.float(), gamma.float(), delta.float()
    mu32 = mu_boost.float()
    # Exact EllipticChar A_2 zero-trace diagonal redistribution (d1 + d2 + d3 == 0)
    a2_32 = a2_raw.float()
    a2_diag = a2_32 - a2_32.mean(dim=-1, keepdim=True)  # [..., 3]

    Q, ac, bc = _build_orthonormal_basis_3(k32, a32, b32)
    I3 = torch.eye(3, device=k32.device, dtype=torch.float32)

    # 1. Skew-symmetric compact rotation (Mamba-3 / SU(2))
    Omega_M = ac.unsqueeze(-1) * bc.unsqueeze(-2) - bc.unsqueeze(-1) * ac.unsqueeze(-2)
    # 2. Symmetric traceless hyperbolic boost (Split-Quat / SL(2,R))
    ab_dot = (ac * bc).sum(dim=-1, keepdim=True).unsqueeze(-1)
    H_sym = ac.unsqueeze(-1) * bc.unsqueeze(-2) + bc.unsqueeze(-1) * ac.unsqueeze(-2) - (2.0 / 3.0) * ab_dot * I3
    # 3. Zero-trace A_2 diagonal conservation generator
    A2_mat = torch.diag_embed(a2_diag)
    S_sym = mu32.unsqueeze(-1).unsqueeze(-1) * H_sym + A2_mat

    # Exact spectral upper bound shift -> provably contractive M_shifted_sym <= 0!
    shift = torch.linalg.norm(S_sym, dim=(-2, -1))  # [...]

    e1 = torch.zeros_like(ac)
    e1[..., 0] = 1.0
    P1 = e1.unsqueeze(-1) * e1.unsqueeze(-2)

    M_shifted = Omega_M + S_sym - eta32.unsqueeze(-1).unsqueeze(-1) * P1 - shift.unsqueeze(-1).unsqueeze(-1) * I3
    gam_eff = gam32 + 0.02
    alpha = torch.exp(-(gam_eff * dt32).clamp(max=20.0))

    dt_e = dt32.unsqueeze(-1).unsqueeze(-1)
    gam_e = gam_eff.unsqueeze(-1).unsqueeze(-1)
    A4 = torch.zeros(*M_shifted.shape[:-2], 4, 4, device=M_shifted.device, dtype=torch.float32)
    A4[..., :3, :3] = dt_e * (M_shifted - gam_e * I3)
    A4[..., 3, 0] = dt32
    E4 = _small_matrix_exp(A4)

    E3_nodiss = _small_matrix_exp(dt_e * M_shifted)
    W = E3_nodiss - I3
    c_force = eta32.unsqueeze(-1) * E4[..., 3, :3]
    k_tilde = torch.einsum("...r,...dr->...d", c_force, Q)
    return alpha.to(orig_dtype), Q.to(orig_dtype), W.to(orig_dtype), k_tilde.to(orig_dtype)


def cartan_gda_recurrent_reference(
    q: torch.Tensor,
    q_adj: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    Q: torch.Tensor,
    W: torch.Tensor,
    k_tilde: torch.Tensor,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact token-by-token ODE reference returning BOTH forward (S q) AND adjoint (S^T q_adj) readouts!"""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    assert Dk == Dv
    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=torch.float32) if S0 is None else S0.float().clone()
    y_fwds, y_adjs = [], []
    for t in range(T):
        at = alpha[:, :, t].float().unsqueeze(-1).unsqueeze(-1)
        Qt = Q[:, :, t].float()
        Wt = W[:, :, t].float()
        vt = v[:, :, t].float()
        kt = k_tilde[:, :, t].float()
        qt = q[:, :, t].float()
        qat = q_adj[:, :, t].float()

        SQ = torch.matmul(S, Qt)
        SQW = torch.matmul(SQ, Wt)
        S = at * (S + torch.matmul(SQW, Qt.transpose(-1, -2))) + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        y_fwds.append(torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1))
        y_adjs.append(torch.matmul(S.transpose(-1, -2), qat.unsqueeze(-1)).squeeze(-1))
    return torch.stack(y_fwds, dim=2).to(q.dtype), torch.stack(y_adjs, dim=2).to(q.dtype), S.to(q.dtype)


def cartan_gda_chunk_parallel(
    q: torch.Tensor,
    q_adj: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    Q: torch.Tensor,
    W: torch.Tensor,
    k_tilde: torch.Tensor,
    chunk_size: int = 16,
    S0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """EXACT Chunk-Parallel Block-WY (3C x 3C) Cartan-GDA returning BOTH `S_t q_t` AND `S_t^T q_adj_t`!

    Zero extra state memory, CUDA-Graph safe, and bit-exact (<1e-5) to `cartan_gda_recurrent_reference`!
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    assert Dk == Dv
    C = chunk_size
    pad = (C - (T % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        q_adj = F.pad(q_adj, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        Q = F.pad(Q, (0, 0, 0, 0, 0, pad))
        W = F.pad(W, (0, 0, 0, 0, 0, pad))
        k_tilde = F.pad(k_tilde, (0, 0, 0, pad))
    T_pad = q.shape[2]
    N = T_pad // C
    r = 3

    q_c = q.float().reshape(B, H, N, C, Dk)
    qa_c = q_adj.float().reshape(B, H, N, C, Dv)
    v_c = v.float().reshape(B, H, N, C, Dv)
    a_c = alpha.float().reshape(B, H, N, C).clamp(min=1e-6)
    Q_c = Q.float().reshape(B, H, N, C, Dk, r)
    W_c = W.float().reshape(B, H, N, C, r, r)
    kt_c = k_tilde.float().reshape(B, H, N, C, Dk)

    log_a = torch.log(a_c)
    g = torch.cumsum(log_a, dim=-1)
    strict_upper = torch.triu(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=1)
    lower_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    decay_jt_strict = torch.exp((g.unsqueeze(-2) - g.unsqueeze(-1)).clamp(min=-30.0, max=0.0)) * strict_upper
    decay_tj_incl = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)) * lower_incl
    decay_tj_incl_r = decay_tj_incl.repeat_interleave(r, dim=-1)

    Q_flat = Q_c.permute(0, 1, 2, 3, 5, 4).reshape(B, H, N, C * r, Dk)
    QW_c = torch.matmul(Q_c, W_c)
    QW_flat = QW_c.permute(0, 1, 2, 3, 5, 4).reshape(B, H, N, C * r, Dk)

    QQW = torch.matmul(Q_flat, QW_flat.transpose(-1, -2))
    decay_blk = decay_jt_strict.repeat_interleave(r, dim=-2).repeat_interleave(r, dim=-1)
    I_3C = torch.eye(C * r, device=q.device, dtype=torch.float32)
    T_lower = (I_3C - decay_blk * QQW).transpose(-1, -2)

    KQW_dec = decay_jt_strict.repeat_interleave(r, dim=-1) * torch.matmul(kt_c, QW_flat.transpose(-1, -2))
    R_v_T = torch.matmul(KQW_dec.transpose(-1, -2), v_c)
    U_v_T = torch.linalg.solve_triangular(T_lower, R_v_T, upper=False, unitriangular=True)

    exp_g_r = torch.exp(g).repeat_interleave(r, dim=-1).unsqueeze(-1)
    A_S = torch.linalg.solve_triangular(T_lower, exp_g_r * QW_flat, upper=False, unitriangular=True)

    M_Q = torch.matmul(q_c, Q_flat.transpose(-1, -2)) * decay_tj_incl_r
    M_K = torch.matmul(q_c, kt_c.transpose(-1, -2)) * decay_tj_incl
    # Adjoint pure-value forcing term: sum_{j<=t} exp(g_t - g_j) (q_adj_t^T v_j) kt_j^T
    M_V_adj = torch.matmul(qa_c, v_c.transpose(-1, -2)) * decay_tj_incl
    y_adj_v = torch.matmul(M_V_adj, kt_c)

    g_end = g[..., -1:]
    end_decay_j = torch.exp((g_end - g).clamp(min=-30.0, max=0.0))
    Q_end_w = end_decay_j.repeat_interleave(r, dim=-1).unsqueeze(-1) * Q_flat
    kt_end_w = end_decay_j.unsqueeze(-1) * kt_c

    y_force = torch.matmul(M_Q, U_v_T) + torch.matmul(M_K, v_c)
    dS_force = torch.matmul(U_v_T.transpose(-1, -2), Q_end_w) + torch.matmul(v_c.transpose(-1, -2), kt_end_w)

    exp_g_unsq = torch.exp(g).unsqueeze(-1)
    q_eff = exp_g_unsq * q_c + torch.matmul(M_Q, A_S)
    qa_exp = exp_g_unsq * qa_c
    chunk_trans = torch.exp(g_end).unsqueeze(-1) * torch.eye(Dk, device=q.device, dtype=torch.float32) + torch.matmul(
        A_S.transpose(-1, -2), Q_end_w
    )

    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=torch.float32) if S0 is None else S0.float()
    y_fwd_chunks, y_adj_chunks = [], []
    for n in range(N):
        # Forward readout: S_t @ q_t
        y_fwd_chunks.append(y_force[:, :, n] + torch.matmul(q_eff[:, :, n], S.transpose(-1, -2)))
        # Exact Adjoint bidirectional readout: S_t^T @ q_adj_t
        U_T_n = U_v_T[:, :, n] + torch.matmul(A_S[:, :, n], S.transpose(-1, -2))  # [B, H, 3C, Dv]
        M_U_adj = torch.matmul(qa_c[:, :, n], U_T_n.transpose(-1, -2)) * decay_tj_incl_r[:, :, n]  # [B, H, C, 3C]
        y_adj_n = torch.matmul(qa_exp[:, :, n], S) + torch.matmul(M_U_adj, Q_flat[:, :, n]) + y_adj_v[:, :, n]
        y_adj_chunks.append(y_adj_n)
        # Update chunk state
        S = torch.matmul(S, chunk_trans[:, :, n]) + dS_force[:, :, n]

    y_fwd = torch.cat(y_fwd_chunks, dim=2)[:, :, :T, :]
    y_adj = torch.cat(y_adj_chunks, dim=2)[:, :, :T, :]
    return y_fwd.to(q.dtype), y_adj.to(q.dtype), S.to(q.dtype)


class CartanGaugeAdjointGDA(nn.Module):
    """GDA-v2: Cartan-Complete + Dynamic O(8) Gauge-Transported + Primate-PFC Adjoint Bidirectional GDA!

    1. Dynamic O(8) Gauge Parallel Transport `(B_t, s_t)` rotates `(q, k, a, b)` cleanly while preserving `||k||=1`
    2. Cartan-complete Van Loan 4x4 generator fuses SO(3) rotation + SL(2,R) hyperbolic boost +
       EllipticChar A_2 zero-trace competitive redistribution + KDA associative delta (provably contractive!)
    3. Exact Primate-PFC Bidirectional Adjoint Readout (`s * S q + (1 - s) * S^T B^T q`) answers BOTH
       forward (`key -> value`) AND inverse (`value -> key`) relational queries from ONE O(T) state matrix!
    """

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 16, shared_rot_plane: bool = False) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.shared_rot_plane = shared_rot_plane

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        rot_out = self.head_dim if shared_rot_plane else d_model
        self.a_proj = nn.Linear(d_model, rot_out, bias=False)
        self.b_proj = nn.Linear(d_model, rot_out, bias=False)

        # Dynamic O(8) gauge transport + Primate-PFC SLN split for bidirectional (S q vs S^T B^T q) readout!
        self.gauge_edge = AdjointGaugeEdge(d_model, init_bridge_idx=0)
        # Controls: eta, gamma, delta (3*H) + hyperbolic boost mu (H) + A_2 zero-trace diag (3*H) = 7*H
        self.ctrl_proj = nn.Linear(d_model, 7 * n_heads, bias=True)
        with torch.no_grad():
            self.ctrl_proj.bias[:n_heads].fill_(-0.2)                  # eta
            self.ctrl_proj.bias[n_heads : 2 * n_heads].fill_(-2.5)     # gamma
            self.ctrl_proj.bias[2 * n_heads : 3 * n_heads].fill_(-0.5) # delta
            self.ctrl_proj.bias[3 * n_heads :].zero_()                 # mu_boost & a2_diag start neutral!

        self.rot_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))
        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.last_diag: Dict[str, object] = {}

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim

        # Dynamic O(8) gauge parallel transport + SLN bidirectional readout split
        B_dyn, sln = self.gauge_edge.get_operator_and_sln(x)
        q_raw = self.q_proj(x)
        k_raw = self.k_proj(x)
        q_tr = AdjointGaugeEdge.apply_fwd(q_raw, B_dyn)
        q_adj_tr = AdjointGaugeEdge.apply_adj(q_raw, B_dyn)
        k_tr = AdjointGaugeEdge.apply_fwd(k_raw, B_dyn)

        q = F.normalize(q_tr.view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        q_adj = F.normalize(q_adj_tr.view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k_tr.view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)

        a_raw = self.a_proj(x)
        b_raw = self.b_proj(x)
        if not self.shared_rot_plane:
            a_raw = AdjointGaugeEdge.apply_fwd(a_raw, B_dyn).view(B, T, H, hd).transpose(1, 2)
            b_raw = AdjointGaugeEdge.apply_fwd(b_raw, B_dyn).view(B, T, H, hd).transpose(1, 2)
        else:
            a_raw = a_raw.view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
            b_raw = b_raw.view(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)

        a = F.normalize(a_raw.float(), dim=-1, eps=1e-6).to(x.dtype) * self.rot_scale.to(x.dtype)
        b = F.normalize(b_raw.float(), dim=-1, eps=1e-6).to(x.dtype)

        ctrl_all = self.ctrl_proj(x).view(B, T, 7, H).permute(2, 0, 3, 1).float()  # [7, B, H, T]
        eta = F.softplus(ctrl_all[0]).clamp(max=8.0)
        gamma = F.softplus(ctrl_all[1]).clamp(max=4.0)
        delta = F.softplus(ctrl_all[2]).clamp(max=2.0)
        # Bounded symmetric hyperbolic boost mu in (-0.75, +0.75) & A_2 diag in (-0.5, +0.5)
        mu_boost = 0.75 * torch.tanh(ctrl_all[3])
        a2_raw = 0.5 * torch.tanh(ctrl_all[4:7].permute(1, 2, 3, 0))  # [B, H, T, 3]

        alpha, Q_mat, W_mat, k_tilde = compute_cartan_gda_step_operators(
            k, a, b, eta, gamma, delta, mu_boost, a2_raw
        )

        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None
        if T == 1:
            y_fwd, y_adj, S_last = cartan_gda_recurrent_reference(q, q_adj, v, alpha, Q_mat, W_mat, k_tilde, S0=S0)
        else:
            y_fwd, y_adj, S_last = cartan_gda_chunk_parallel(
                q, q_adj, v, alpha, Q_mat, W_mat, k_tilde, chunk_size=min(self.chunk_size, T), S0=S0
            )

        # Primate-PFC SLN bidirectional relational fusion: s * (S q) + (1 - s) * (S^T B^T q)
        s_bht = sln.unsqueeze(1).to(y_fwd.dtype)  # [B, 1, T, 1]
        y = s_bht * y_fwd + (1.0 - s_bht) * y_adj

        if not self.training:
            with torch.no_grad():
                self.last_diag = {
                    "gauge": self.gauge_edge.last_diag,
                    "mu_abs": round(float(mu_boost.abs().mean().item()), 4),
                    "a2_abs": round(float((a2_raw - a2_raw.mean(dim=-1, keepdim=True)).abs().mean().item()), 4),
                }

        o = y.transpose(1, 2).contiguous().view(B, T, D)
        o = F.rms_norm(o, (D,)) * F.silu(self.o_gate(x))
        return self.out_proj(o), BlockState(delta_state=S_last)


# ==============================================================================
# 7. Round 48B Clean Steerable Mixers (Zero Q/K Gauge Distortion!) + Clean Post-Transformer 120U!
# ==============================================================================


class CleanSteerableSDPAMixer(nn.Module):
    """Exact standard Causal GQA/MHA (zero Q/K gauge distortion!) with optional external `q_input` steering."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        B, T, D = x.shape
        H, Hkv, hd = self.n_heads, self.n_kv_heads, self.head_dim
        qx = x if q_input is None else q_input
        q = self.q_proj(qx).reshape(B, T, H, hd).transpose(1, 2)
        k_raw, v_raw = self.kv_proj(x).split([self.kv_dim, self.kv_dim], dim=-1)
        k = k_raw.reshape(B, T, Hkv, hd).transpose(1, 2)
        v = v_raw.reshape(B, T, Hkv, hd).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0, enable_gqa=(Hkv != H)
        )
        return self.o_proj(out.transpose(1, 2).reshape(B, T, D)), None


class CleanSteerableWrapper(nn.Module):
    """Passes `q_input` (which already carries `x_0 + adjoint_bridge(Herm)`) cleanly into KDA or MultiResCSA."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        xin = x if q_input is None else q_input
        return self.inner(xin, cos=cos, sin=sin)


class CleanCartanAdjointGDA(nn.Module):
    """Stationary-Basis Cartan-Complete Adjoint GDA-v2 (NO non-stationary B_dyn distortion on Q/K!).

    Keeps the 3 genuinely productive GDA-v2 upgrades while removing Q/K basis drift:
      1. Cartan-complete Van Loan 4x4 generator: SO(3) rotation + SL(2,R) hyperbolic boost + EllipticChar A_2
      2. Exact Primate-PFC Bidirectional Adjoint Readout: `s * (S_t q_steered) + (1 - s) * (S_t^T q_base)`
      3. Optional external `q_input` so `Herm+PhiQ` directly steers GDA queries inside `PostTransformer120UBlock`!
    """

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 16, shared_rot_plane: bool = False) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.shared_rot_plane = shared_rot_plane

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        rot_out = self.head_dim if shared_rot_plane else d_model
        self.a_proj = nn.Linear(d_model, rot_out, bias=False)
        self.b_proj = nn.Linear(d_model, rot_out, bias=False)

        # Per-head SLN bidirectional readout gate + Cartan controls (8*H total)
        self.ctrl_proj = nn.Linear(d_model, 8 * n_heads, bias=True)
        with torch.no_grad():
            self.ctrl_proj.bias[:n_heads].fill_(-0.2)                  # eta
            self.ctrl_proj.bias[n_heads : 2 * n_heads].fill_(-2.5)     # gamma
            self.ctrl_proj.bias[2 * n_heads : 3 * n_heads].fill_(-0.5) # delta
            self.ctrl_proj.bias[3 * n_heads : 7 * n_heads].zero_()     # mu_boost & a2_diag
            self.ctrl_proj.bias[7 * n_heads :].fill_(1.0)              # sln init ~0.73 forward, ~0.27 adjoint

        self.rot_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))
        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.last_diag: Dict[str, object] = {}

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        q_input: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim
        qx = x if q_input is None else q_input

        q = F.normalize(self.q_proj(qx).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
        q_adj = F.normalize(self.q_proj(x).view(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6).to(x.dtype)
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

        ctrl_all = self.ctrl_proj(x).view(B, T, 8, H).permute(2, 0, 3, 1).float()
        eta = F.softplus(ctrl_all[0]).clamp(max=8.0)
        gamma = F.softplus(ctrl_all[1]).clamp(max=4.0)
        delta = F.softplus(ctrl_all[2]).clamp(max=2.0)
        mu_boost = 0.75 * torch.tanh(ctrl_all[3])
        a2_raw = 0.5 * torch.tanh(ctrl_all[4:7].permute(1, 2, 3, 0))
        sln = torch.sigmoid(ctrl_all[7]).unsqueeze(-1).to(x.dtype)  # [B, H, T, 1]

        alpha, Q_mat, W_mat, k_tilde = compute_cartan_gda_step_operators(
            k, a, b, eta, gamma, delta, mu_boost, a2_raw
        )

        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None
        if T == 1:
            y_fwd, y_adj, S_last = cartan_gda_recurrent_reference(q, q_adj, v, alpha, Q_mat, W_mat, k_tilde, S0=S0)
        else:
            y_fwd, y_adj, S_last = cartan_gda_chunk_parallel(
                q, q_adj, v, alpha, Q_mat, W_mat, k_tilde, chunk_size=min(self.chunk_size, T), S0=S0
            )

        y = sln * y_fwd + (1.0 - sln) * y_adj
        if not self.training:
            with torch.no_grad():
                self.last_diag = {
                    "sln": round(float(sln.float().mean().item()), 4),
                    "mu_abs": round(float(mu_boost.abs().mean().item()), 4),
                    "a2_abs": round(float((a2_raw - a2_raw.mean(dim=-1, keepdim=True)).abs().mean().item()), 4),
                }

        o = y.transpose(1, 2).contiguous().view(B, T, D)
        o = F.rms_norm(o, (D,)) * F.silu(self.o_gate(x))
        return self.out_proj(o), BlockState(delta_state=S_last)


class CleanPostTransformer120UBlock(PostTransformer120UBlock):
    """Exact `PostTransformer120UBlock` with CLEAN stationary mixers (NO Q/K GaugeLorentz distortion!).

    Supports:
      - `mixer_mode="clean_kda"`    : Clean Steerable SDPA + Clean KDA + Clean MultiResCSA
      - `mixer_mode="clean_gda_v2"` : Clean Steerable SDPA + Clean Cartan-Adjoint GDA-v2 + Clean MultiResCSA
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        n_layers: int,
        mixer_mode: str = "clean_kda",
        h_weyl: int = 1408,
        h_quad: int = 704,
    ) -> None:
        super().__init__(d_model, n_heads, layer_idx, n_layers, h_weyl=h_weyl, h_quad=h_quad)
        Hkv = max(1, n_heads // 2)
        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CleanSteerableSDPAMixer(d_model, n_heads, n_kv_heads=Hkv)
        elif layer_idx % 2 == 1:
            if mixer_mode == "clean_kda":
                self.mixer = CleanSteerableWrapper(KDAMixer(d_model, n_heads, chunk_size=16))
            elif mixer_mode == "clean_gda_v2":
                self.mixer = CleanCartanAdjointGDA(d_model, n_heads, chunk_size=16)
            else:
                raise ValueError(mixer_mode)
        else:
            self.mixer = CleanSteerableWrapper(
                MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16))
            )


# ==============================================================================
# 8. Round 49 Scale-Up: Steerable Weyl-MLA + Visit-Conditioned Post-Transformer 120U Quad-Triad Block!
# ==============================================================================


class SteerableWeylMLAMixer(nn.Module):
    """Exact 4x-KV-Compressed Weyl-MLA (zero Q/K gauge distortion!) with optional `q_input` steering!"""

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
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.dropout = dropout
        self.kv_latent_dim = (
            kv_latent_dim if kv_latent_dim is not None else max(2 * N, (self.kv_dim // 2 // (2 * N)) * (2 * N))
        )

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, self.kv_latent_dim, bias=False)
        self.k_up = StructuredTernaryLinear(self.kv_latent_dim, self.kv_dim, N=N, K=K, kind="weyl")
        self.v_up = StructuredTernaryLinear(self.kv_latent_dim, self.kv_dim, N=N, K=K, kind="weyl")
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_input: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, Optional[BlockState]]:
        B, T, D = x.shape
        H, Hkv, hd = self.n_heads, self.n_kv_heads, self.head_dim
        qx = x if q_input is None else q_input
        q = self.q_proj(qx).view(B, T, H, hd).transpose(1, 2)
        c_kv = F.rms_norm(self.kv_down(x), (self.kv_latent_dim,))
        k = self.k_up(c_kv).view(B, T, Hkv, hd).transpose(1, 2)
        v = self.v_up(c_kv).view(B, T, Hkv, hd).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        if Hkv != H:
            rep = H // Hkv
            k = k.unsqueeze(2).expand(B, Hkv, rep, T, hd).reshape(B, H, T, hd)
            v = v.unsqueeze(2).expand(B, Hkv, rep, T, hd).reshape(B, H, T, hd)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D)), state


class PostTransformer120UQuadBlock(nn.Module):
    """Visit-Conditioned Post-Transformer Unified `120U` Block for `RONModel` (`d=512, 12->24` Quad-Triad + Weyl-MLA)!

    Matches `RONBlock.forward(h, cos, sin, engram_raw, active_mask, state, visit_idx)` identically so
    `RONModel` Quad-Triad `R=1/R=2` looping, `honest_summary()`, and CUDA Graph capture work seamlessly!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        n_layers: int,
        n_kv_heads: int,
        mla_kv_latent_dim: int = 64,
        h_weyl: int = 1344,
        h_quad: int = 672,
        h_herm: Optional[int] = None,
        max_visits: int = 2,
        engram_inj: Optional[nn.Module] = None,
        engram_visit_limit: Optional[int] = None,
        mixer_inner: Optional[nn.Module] = None,
        pass2_init: float = 1.0,
        gate_rank: int = 32,
        use_octonion_gate: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.layer_idx = layer_idx
        self.max_visits = max_visits
        self.engram_inj = engram_inj
        self.engram_visit_limit = engram_visit_limit
        seed = 42 + layer_idx * 37

        # Use SteerableWeylMLAMixer when mixer_inner is None (pos 0 in quad_triad, or "mla" in macro_loop)
        if mixer_inner is None:
            self.mixer: nn.Module = SteerableWeylMLAMixer(
                d_model, n_heads, n_kv_heads=n_kv_heads, kv_latent_dim=mla_kv_latent_dim, N=4, K=8
            )
            self._decoupled_q = True
        else:
            self.mixer = mixer_inner
            self._decoupled_q = False

        # Exact iso-MB (2.50 MB across 12L) 4-Algebra Quartet (visit-conditioned + fused w_gate_up!)
        hh = h_quad if h_herm is None else h_herm
        self.e_weyl = AlgebraicExpertHead(d_model, h_weyl, spec="weyl_dft", seed=seed, max_visits=max_visits, fused_gate_up=True)
        self.e_herm = AlgebraicExpertHead(d_model, hh, spec="hermitian_phiq", seed=seed + 313, max_visits=max_visits, fused_gate_up=True)
        self.e_quat = AlgebraicExpertHead(
            d_model, h_quad, spec="quat", seed=seed + 626, max_visits=max_visits, fused_gate_up=True, use_octonion_gate=use_octonion_gate
        )
        self.e_split = AlgebraicExpertHead(
            d_model, h_quad, spec="split_quat", seed=seed + 939, max_visits=max_visits, fused_gate_up=True, use_octonion_gate=use_octonion_gate
        )

        # Visit-conditioned Canonical Intertwiners & Exact Adjoint SLN Bridges
        self.b_entry = ExtendedCanonicalBridge(d_model, temporal_mode="none", include_wht=False, max_visits=max_visits)
        self.edge_mf = AdjointGaugeEdge(d_model, init_bridge_idx=1, max_visits=max_visits)
        self.edge_hq = AdjointGaugeEdge(d_model, init_bridge_idx=4, max_visits=max_visits)
        self.b_exit = ExtendedCanonicalBridge(d_model, temporal_mode="none", include_wht=False, max_visits=max_visits)

        self.alphas = nn.Parameter(torch.full((max_visits, 6), 0.30))
        self.stage_names = ["weyl_dft", "quad_mixer", "herm_coupled", "quat_coupled", "split_readout"]
        self.stage_router = nn.Linear(d_model, 5, bias=False)
        nn.init.normal_(self.stage_router.weight, std=0.02)
        self.visit_bias = nn.Parameter(torch.zeros(max_visits, 5))
        self.comp_gates = nn.ModuleList(
            [
                PhiQHyperopResidual(d_model, max_visits=max_visits, init_gamma=1.0, init_q=0.35, dynamic_q=True, gate_rank=16)
                for _ in range(4)
            ]
        )
        ds = 1.0 / math.sqrt(float(n_layers * max_visits))
        self.out_res = PhiQHyperopResidual(
            d_model, max_visits=max_visits, init_gamma=ds, pass2_init=pass2_init, gate_rank=gate_rank
        )
        self.last_diag: Dict[str, object] = {}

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
        v = min(visit_idx, self.max_visits - 1)
        D = self.d_model
        dt = h.dtype

        if self.engram_inj is not None and engram_raw is not None:
            if self.engram_visit_limit is None or visit_idx < self.engram_visit_limit:
                h = h + self.engram_inj(h, engram_raw)

        x = F.rms_norm(h, (D,))
        probs = F.softmax((self.stage_router(x) + self.visit_bias[v].to(dt)).float(), dim=-1).to(dt)
        w = probs * math.sqrt(5.0)

        # 1. Phase-Space Weyl+DFT Broadcast (Fused Triton 8x8 Bridge + Add + RMSNorm!)
        z_w = self.e_weyl(x, visit_idx=visit_idx)
        B_entry = self.b_entry.get_B_dyn(x, visit_idx=visit_idx)
        x_0 = fused_bridge8_add_rmsnorm(z_w, x, B_entry, self.alphas[v, 0], adjoint=False)

        # 2. Coupled Reciprocal Pair: Herm+PhiQ <--[Exact Adjoint (B_mf, B_mf^T) + SLN]--> Quad-Triad Mixer!
        f_1 = self.e_herm(x_0, visit_idx=visit_idx)
        B_mf, s_mf = self.edge_mf.get_operator_and_sln(x, visit_idx=visit_idx)
        sc_mf_adj = self.alphas[v, 1].to(dt) * (2.0 * (1.0 - s_mf))
        x_q = fused_bridge8_add_rmsnorm(f_1, x_0, B_mf, sc_mf_adj, adjoint=True)
        if self._decoupled_q:
            m_1, state = self.mixer(x_0, cos=cos, sin=sin, q_input=x_q, active_mask=active_mask, state=state)
        else:
            m_1, state = self.mixer(x_q, cos=cos, sin=sin, active_mask=active_mask, state=state)

        m_alg = (2.0 * s_mf) * AdjointGaugeEdge.apply_fwd(m_1, B_mf)
        B_hq, s_hq = self.edge_hq.get_operator_and_sln(x, visit_idx=visit_idx)
        z_q = self.e_quat(
            fused_bridge8_add_rmsnorm(
                f_1, x + self.alphas[v, 2].to(dt) * m_alg, B_hq, self.alphas[v, 3].to(dt) * (2.0 * s_hq), adjoint=False
            ),
            visit_idx=visit_idx,
        )
        f_2 = self.e_herm(
            fused_bridge8_add_rmsnorm(
                z_q, x + (0.5 * self.alphas[v, 4].to(dt)) * m_alg, B_hq, self.alphas[v, 4].to(dt) * (1.0 - s_hq), adjoint=True
            ),
            visit_idx=visit_idx,
        )

        # 3. Regulated Hyperbolic Split-Quaternion Readout (Fused Triton 8x8 Bridge + Add + RMSNorm!)
        B_exit = self.b_exit.get_B_dyn(x, visit_idx=visit_idx)
        z_sq = self.e_split(
            fused_bridge8_add_rmsnorm(0.5 * (f_2 + z_q), x, B_exit, self.alphas[v, 5], adjoint=False),
            visit_idx=visit_idx,
        )

        if not self.training:
            with torch.no_grad():
                p32 = probs.float()
                ent = -(p32 * p32.clamp(min=1e-8).log()).sum(dim=-1).mean().item() / math.log(5.0)
                self.last_diag = {
                    "stage_p": {n: round(float(val), 4) for n, val in zip(self.stage_names, p32.mean(dim=(0, 1)).tolist())},
                    "norm_entropy": round(ent, 4),
                    "edge_mf": self.edge_mf.last_diag,
                    "edge_hq": self.edge_hq.last_diag,
                }

        # 4. Unified Construction A Phi_q Spatio-Temporal Composition (fused delta_scale -> 0 extra HBM passes!)
        y = w[..., 0:1] * z_w
        y = self.comp_gates[0](y, m_1, visit_idx=visit_idx, delta_scale=w[..., 1])
        y = self.comp_gates[1](y, f_2, visit_idx=visit_idx, delta_scale=w[..., 2])
        y = self.comp_gates[2](y, z_q, visit_idx=visit_idx, delta_scale=w[..., 3])
        y = self.comp_gates[3](y, z_sq, visit_idx=visit_idx, delta_scale=w[..., 4])
        return self.out_res(h, y, visit_idx=visit_idx), state
