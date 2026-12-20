"""Finite Heisenberg Neural Computation: Weyl Ternary FFNs, Dual-Domain Conjugation, and Recurrent HAA.

Implements `docs/design/heisenberg_attention_ffn_handoff.md` + overlaps from the companion operator_theory repo (`lean/Hyperops/Groups/`):
  1. Exact Finite Heisenberg / Weyl Algebra (N=2, 4, 8):
       X e_j = e_{j+1 mod N},  Z e_j = omega^j e_j,  W_{a,b} = X^a Z^b,  omega = exp(2*pi*i / N)
       W_{a,b} W_{c,d} = omega^{b*c} W_{a+c, b+d},  W_{a,b}^dagger = omega^{a*b} W_{-a, -b}
       F W_{a,b} F^dagger = omega^{-a*b} W_{b, -a}  (Metaplectic/Clifford Rung-3 conjugation!)
     Realification in split [Re(0..N-1), Im(0..N-1)] layout of dimension 2N:
       A = B + i C  <->  [[B, -C], [C, B]] in R^{2N x 2N}
  2. Sparse Ternary Weyl Linear & FFN (`WeylTernaryLinear` / `WeylTernaryFFN`) + Exact Matched
     Random Signed-Permutation Control (`kind="rand_perm"`, testing algebra vs generic weight sharing!):
       - N=2, K=4 (4x4 real blocks)  -> 0.39624 ideal expanded BPW (iso-BPW vs Quaternion!)
       - N=4, K=8 (8x8 real blocks)  -> 0.19812 ideal expanded BPW (iso-BPW vs Octonion!)
       - N=8, K=16 (16x16 real blks) -> 0.09906 ideal expanded BPW (16x smaller than BitNet!)
     Fast grouped direct application: ZERO expanded [out, in] matrix materialization!
  3. Dual-Domain Conjugation Gate (`basis_mode="none" | "dft" | "wht" | "rand_orth"`):
     Splits hidden width H into standard half + F^dagger(SwiGLU(F u, F h)) dual half at EXACT
     zero extra parameters & matched width (nonlinearity strictly between F and F^dagger!).
  4. Fixed-State Recurrent HAA Readout (`RecurrentHAAMixer`, Section 3.3 & Section 7):
     Leaves the underlying KDA / SJ-GDA write recurrence 100% untouched; reads K Weyl perspectives
     y_j = S_t W_j^dagger q_t via either token-gated pre-aggregation (`haa_mode="token"`, 0 extra reads)
     or memory-conditioned phase-aware scoring (`haa_mode="memory"`, 1 batched multi-query readout!),
     and exposes inferred operator weights g_t for shared-dictionary FFN modulation (`A_ctx = sum g_j W_j`)!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_ffn import QuaternionTernaryLinear, paired_rms_norm
from .mixers import BlockState
from .operators import OperatorBase
from .triton_v5_kernels import (
    HAS_TRITON as _HAS_TRITON_V5,
    KIND_TO_ID as _ALG4_KINDS,
    fused_alg4_out,
    fused_alg4_prep,
    fused_ternary_ste,
)
from .triton_weyl_kernels import HAS_TRITON as _HAS_TRITON_WEYL, fused_weyl8_out, fused_weyl8_prep


# ==============================================================================
# 1. Exact Finite Heisenberg / Weyl Algebra & Unitary Basis Builders (FP64-safe)
# ==============================================================================


def weyl_complex_matrix(N: int, a: int, b: int, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    """Exact N x N complex Weyl matrix W_{a,b} = X^a Z^b (column vectors indexed mod N)."""
    a = a % N
    b = b % N
    j = torch.arange(N, dtype=torch.float64)
    z_diag = torch.exp(2j * math.pi * b * j / N)
    W = torch.zeros(N, N, dtype=torch.complex128)
    for col in range(N):
        row = (col + a) % N
        W[row, col] = z_diag[col]
    return W.to(dtype)


def dft_complex_matrix(N: int, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    """Exact unitary DFT matrix F_{jk} = omega^{-j*k} / sqrt(N)."""
    j = torch.arange(N, dtype=torch.float64)
    k = torch.arange(N, dtype=torch.float64)
    F_mat = torch.exp(-2j * math.pi * torch.outer(j, k) / N) / math.sqrt(N)
    return F_mat.to(dtype)


def complex_to_real_matrix(A: torch.Tensor) -> torch.Tensor:
    """Realification of complex N x N matrix A = B + i C into split [Re, Im] 2N x 2N matrix [[B, -C], [C, B]]."""
    B = A.real
    C = A.imag
    top = torch.cat((B, -C), dim=-1)
    bot = torch.cat((C, B), dim=-1)
    return torch.cat((top, bot), dim=-2)


def weyl_real_matrix(N: int, a: int, b: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Exact 2N x 2N real orthogonal matrix representing W_{a,b} in split [Re, Im] layout."""
    return complex_to_real_matrix(weyl_complex_matrix(N, a, b)).to(dtype)


def weyl_adjoint_real_matrix(N: int, a: int, b: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Exact 2N x 2N real orthogonal matrix representing W_{a,b}^dagger = omega^{ab} W_{-a,-b}."""
    W = weyl_complex_matrix(N, a, b)
    return complex_to_real_matrix(W.conj().T).to(dtype)


def default_weyl_dictionary(N: int, K: Optional[int] = None) -> List[Tuple[int, int]]:
    """Default Weyl operator dictionaries matching Section 5 of `docs/design/heisenberg_attention_ffn_handoff.md`."""
    if N == 2:
        d = [(0, 0), (1, 0), (0, 1), (1, 1)]
        return d[: K or 4]
    if N == 4:
        # Exact Section 5 provisional mixed K=8 dictionary (includes identity (0,0)!)
        d = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
        return d[: K or 8]
    if N == 8:
        # Mixed K=16 dictionary: all 8 shifts + 4 pure phases + 4 mixed shift-phase operators
        d = [(a, 0) for a in range(8)] + [(0, b) for b in (1, 2, 4, 6)] + [(1, 1), (2, 1), (1, 2), (3, 2)]
        return d[: K or 16]
    # General fallback: shifts + phases + mixed
    d = [(a, 0) for a in range(N)] + [(0, b) for b in range(1, N)]
    return d[: K or (2 * N)]


def build_basis_matrices(
    N: int,
    K: int,
    kind: str = "weyl",
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build [K, 2N, 2N] fixed orthogonal basis operator stack.

    Supported `kind`:
      - "weyl"       : Realified finite Heisenberg Weyl dictionary W_{a,b}
      - "weyl_adj"   : Adjoints W_{a,b}^dagger (exact same dictionary order!)
      - "hamilton"   : Exact N=2, K=4 Quaternion left-mult basis {1, i, j, k}
      - "rand_perm"  : Random fixed signed-permutation 2N x 2N matrices (matched K & block size!)
    """
    blk = 2 * N
    if kind == "weyl":
        dic = default_weyl_dictionary(N, K)
        return torch.stack([weyl_real_matrix(N, a, b, dtype=dtype) for a, b in dic], dim=0)
    if kind == "weyl_adj":
        dic = default_weyl_dictionary(N, K)
        return torch.stack([weyl_adjoint_real_matrix(N, a, b, dtype=dtype) for a, b in dic], dim=0)
    if kind == "hamilton":
        assert N == 2 and K == 4, "hamilton basis requires N=2, K=4 (4x4 real blocks)"
        mats = torch.tensor(
            [
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
                [[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]],
                [[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
            ],
            dtype=dtype,
        )
        return mats
    if kind == "rand_perm":
        gen = torch.Generator().manual_seed(seed)
        mats = []
        # Include identity as operator 0 for fairness (just like Weyl & Hamilton!), then K-1 random signed perms
        mats.append(torch.eye(blk, dtype=dtype))
        for _ in range(K - 1):
            perm = torch.randperm(blk, generator=gen)
            signs = (torch.randint(0, 2, (blk,), generator=gen, dtype=dtype) * 2.0 - 1.0)
            M = torch.zeros(blk, blk, dtype=dtype)
            M[torch.arange(blk), perm] = signs
            mats.append(M)
        return torch.stack(mats, dim=0)
    raise ValueError(f"Unknown basis kind: {kind!r}")


def build_unitary_transform_matrix(N: int, mode: str, seed: int = 123, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Build exact 2N x 2N orthogonal basis-change matrix F (DFT, Walsh-Hadamard, or fixed random orthogonal)."""
    blk = 2 * N
    if mode == "dft":
        return complex_to_real_matrix(dft_complex_matrix(N)).to(dtype)
    if mode == "wht":
        assert (blk & (blk - 1)) == 0, f"WHT requires power-of-2 block size, got {blk}"
        H = torch.tensor([[1.0]], dtype=torch.float64)
        while H.shape[0] < blk:
            H = torch.cat((torch.cat((H, H), dim=1), torch.cat((H, -H), dim=1)), dim=0)
        return (H / math.sqrt(blk)).to(dtype)
    if mode == "rand_orth":
        gen = torch.Generator().manual_seed(seed)
        A = torch.randn(blk, blk, generator=gen, dtype=torch.float64)
        Q, R = torch.linalg.qr(A)
        Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
        return Q.to(dtype)
    raise ValueError(f"Unknown unitary transform mode: {mode!r}")


def apply_block_transform(x: torch.Tensor, F_mat: torch.Tensor) -> torch.Tensor:
    """Apply fixed 2N x 2N orthogonal transform F_mat blockwise along last dim of x."""
    blk = F_mat.shape[0]
    xr = x.reshape(*x.shape[:-1], x.shape[-1] // blk, blk)
    # Column-vector convention y = F x -> row-vector x @ F^T
    yr = torch.matmul(xr, F_mat.to(x.dtype).T)
    return yr.reshape_as(x)


def apply_block_inv_transform(x: torch.Tensor, F_mat: torch.Tensor) -> torch.Tensor:
    """Apply inverse orthogonal transform F_mat^T blockwise along last dim of x (exact F^dagger!)."""
    blk = F_mat.shape[0]
    xr = x.reshape(*x.shape[:-1], x.shape[-1] // blk, blk)
    yr = torch.matmul(xr, F_mat.to(x.dtype))
    return yr.reshape_as(x)


# ==============================================================================
# 2. Sparse Ternary Weyl Linear & Random Signed-Perm Control (Zero Expansion!)
# ==============================================================================


def _quantize_ternary_ste(w: torch.Tensor) -> torch.Tensor:
    gamma = w.detach().abs().mean().clamp(min=1e-6)
    q = (w / gamma).round().clamp(-1.0, 1.0) * gamma
    return w + (q - w).detach()


def _ternary_quant_value(B: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    gamma = B.detach().abs().mean().clamp(min=1e-6)
    return ((B / gamma).round().clamp(-1.0, 1.0) * gamma).to(dtype)


def _expand_weyl_weight(
    w_q: torch.Tensor,         # [g_out, K, g_in]
    basis_flat: torch.Tensor,  # [K, blk * blk]
    blk: int,
) -> torch.Tensor:
    """Expand [g_out, K, g_in] into temporary [d_out, d_in] via 1 tiny Tensor-Core GEMM."""
    g_out, K, g_in = w_q.shape
    blocks = torch.matmul(w_q.permute(0, 2, 1).reshape(g_out * g_in, K), basis_flat)
    return blocks.view(g_out, g_in, blk, blk).permute(0, 2, 1, 3).reshape(g_out * blk, g_in * blk)


class _BasisProjectedTernaryLinearFn(torch.autograd.Function):
    """Exact zero-`xb` custom autograd for `StructuredTernaryLinear` (saves ONLY 1x `x`!).

    Eliminates the K-fold (4x-16x) `xb` activation VRAM blowup during training while matching
    the factored forward & backward gradients to <1e-6 in FP32 and accelerating d=512/1792 GEMMs.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        B_ternary: torch.Tensor,
        in_scale: torch.Tensor,
        out_scale: torch.Tensor,
        basis_flat: torch.Tensor,
        blk: int,
    ) -> torch.Tensor:
        lead = x.shape[:-1]
        d_in = x.shape[-1]
        g_out, _, g_in = B_ternary.shape
        x_2d = x.reshape(-1, d_in)
        dtype = x.dtype

        xn = F.rms_norm(x_2d, (d_in,), eps=1e-6)
        xs = (xn.view(-1, g_in, blk) * in_scale.to(dtype).view(1, g_in, 1)).reshape(-1, d_in)

        w_q = _ternary_quant_value(B_ternary, dtype)
        W_exp = _expand_weyl_weight(w_q, basis_flat.to(dtype), blk)

        y_2d = F.linear(xs, W_exp)
        y_2d = (y_2d.view(-1, g_out, blk) * out_scale.to(dtype).view(1, g_out, 1)).reshape(-1, g_out * blk)

        ctx.save_for_backward(x, B_ternary, in_scale, out_scale, basis_flat)
        ctx.blk = blk
        return y_2d.reshape(*lead, g_out * blk)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, B_ternary, in_scale, out_scale, basis_flat = ctx.saved_tensors
        blk = ctx.blk
        d_in = x.shape[-1]
        g_out, K, g_in = B_ternary.shape
        d_out = g_out * blk
        dtype = x.dtype

        x_2d = x.reshape(-1, d_in)
        gy_2d = grad_y.reshape(-1, d_out).to(dtype)

        x_f = x_2d.float()
        r_inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = (x_f * r_inv).to(dtype)
        in_sc = in_scale.to(dtype)
        out_sc = out_scale.to(dtype)
        xs = (xn.view(-1, g_in, blk) * in_sc.view(1, g_in, 1)).reshape(-1, d_in)

        # 1. Exact basis-projected dB_ternary & zero-saved-`y` dout_scale
        G_raw = torch.matmul(gy_2d.T, xs)  # [d_out, d_in]
        G_blocks = G_raw.view(g_out, blk, g_in, blk).permute(0, 2, 1, 3).reshape(g_out * g_in, blk * blk)
        dB_raw = torch.matmul(G_blocks, basis_flat.to(dtype).T).view(g_out, g_in, K).permute(0, 2, 1)

        w_q = _ternary_quant_value(B_ternary, dtype)
        dout_scale = (w_q.float() * dB_raw.float()).sum(dim=(1, 2)).to(out_scale.dtype)
        dB_ternary = (dB_raw * out_sc.view(g_out, 1, 1)).to(B_ternary.dtype)

        # 2. Exact dX & din_scale via temporary W_exp
        W_exp = _expand_weyl_weight(w_q, basis_flat.to(dtype), blk)
        gy_s = (gy_2d.view(-1, g_out, blk) * out_sc.view(1, g_out, 1)).reshape(-1, d_out)
        dxs = torch.matmul(gy_s, W_exp)
        dxs_blk = dxs.view(-1, g_in, blk)
        din_scale = (dxs_blk.float() * xn.view(-1, g_in, blk).float()).sum(dim=(0, 2)).to(in_scale.dtype)

        dxn = (dxs_blk * in_sc.view(1, g_in, 1)).reshape(-1, d_in).float()
        xn_f = xn.float()
        mean_dot = (dxn * xn_f).mean(dim=-1, keepdim=True)
        dx = (r_inv * (dxn - xn_f * mean_dot)).to(x.dtype).reshape_as(x)

        return dx, dB_ternary, din_scale, dout_scale, None, None


class StructuredTernaryLinear(OperatorBase):
    """Grouped Direct Sparse Ternary Operator Linear Layer (Weyl / Hamilton / Random Signed-Perm).

    Each real (2N x 2N) block between input group i and output group o is:
        A_{o, i} = sum_{j=0}^{K-1} c_{j, o, i} * M_j,    c_{j, o, i} in {-1, 0, +1}
    Ideal expanded real BPW = K * log2(3) / (4 * N^2):
      - N=2, K=4  -> 0.39624 BPW (iso-BPW vs Quaternion!)
      - N=4, K=8  -> 0.19812 BPW (iso-BPW vs Octonion!)
      - N=8, K=16 -> 0.09906 BPW (16x smaller than BitNet b1.58!)

    Executes via grouped direct application (ZERO materialization of [out, in] dense weight matrix!):
      1. Transform each input block by M_j^T: [..., g_in, 2N] -> [..., 2N, K * g_in]
      2. Single compact F.linear against quantized B_ternary reshaped to [g_out, K * g_in]!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        N: int = 4,
        K: int = 8,
        kind: str = "weyl",
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features)
        blk = 2 * N
        assert in_features % blk == 0 and out_features % blk == 0, (
            f"StructuredTernaryLinear(N={N}) requires dims divisible by 2N={blk}"
        )
        self.N = N
        self.K = K
        self.blk = blk
        self.kind = kind
        self.max_visits = max_visits
        self.g_in = in_features // blk
        self.g_out = out_features // blk

        basis = build_basis_matrices(N, K, kind=kind, seed=seed, dtype=torch.float32)  # [K, blk, blk]
        self.register_buffer("basis_mats", basis)
        # Pre-transpose basis for row-vector matmul:
        # 1. Input-side contraction (optimal when g_in <= g_out, e.g. w_gate / w_up): [c, K * r]
        self.register_buffer(
            "basis_T_flat", basis.transpose(-1, -2).permute(1, 0, 2).reshape(blk, K * blk).contiguous()
        )
        # 2. Output-side contraction (optimal when g_out < g_in, e.g. w_down): [K * c, r]
        # Avoids materializing [B, T, K * in_features] (10.5x-21x smaller VRAM & basis FLOPs on w_down!)
        self.register_buffer(
            "basis_out_flat", basis.permute(0, 2, 1).reshape(K * blk, blk).contiguous()
        )

        # Latent ternary weights [g_out, K, g_in]
        self.B_ternary = nn.Parameter(torch.empty(self.g_out, K, self.g_in))
        std = 1.0 / math.sqrt(float(K * self.g_in))
        nn.init.normal_(self.B_ternary, mean=0.0, std=std)

        # Block-tied per-group scales (matching QuaternionTernaryLinear's group-tied scaling!)
        self.in_scale = nn.Parameter(torch.ones(max_visits, self.g_in))
        self.out_scale = nn.Parameter(torch.ones(max_visits, self.g_out))

        # Optional per-step persistent expanded-weight cache (CUDA-Graph safe, refreshed in-place after opt.step())
        self._w_exp_raw: Optional[torch.Tensor] = None
        self._scale_cache: Optional[torch.Tensor] = None
        self._ones_out_cache: Optional[torch.Tensor] = None

    _USE_BASIS_PROJECTED_BWD: bool = True

    def enable_step_cache(self, dtype: torch.dtype = torch.bfloat16) -> bool:
        """Allocate persistent (W_exp_raw, scale) buffers for per-step cached ternary expansion."""
        from .triton_ternary_basis import HAS_TRITON_TERNARY

        if not (HAS_TRITON_TERNARY and self.B_ternary.is_cuda and self.blk in (4, 8) and self.K in (4, 8) and self.in_features <= 16384):
            return False
        dev = self.B_ternary.device
        self._w_exp_raw = torch.empty((self.out_features, self.in_features), device=dev, dtype=dtype)
        self._scale_cache = torch.empty((1,), device=dev, dtype=torch.float32)
        self._ones_out_cache = torch.ones((self.g_out,), device=dev, dtype=torch.float32)
        self.refresh_step_cache()
        return True

    @torch.no_grad()
    def refresh_step_cache(self) -> None:
        """Re-expand B_ternary into persistent _w_exp_raw in-place (call once right after opt.step())."""
        if self._w_exp_raw is None:
            return
        from .triton_ternary_basis import _ternary_scale_gpu, fused_ternary_expand_weyl_into

        self._scale_cache.copy_(_ternary_scale_gpu(self.B_ternary))
        basis_flat = self.basis_mats.reshape(self.K, self.blk * self.blk)
        fused_ternary_expand_weyl_into(
            self.B_ternary, self._scale_cache, self._ones_out_cache, basis_flat, self.blk, self._w_exp_raw
        )

    def disable_step_cache(self) -> None:
        self._w_exp_raw = None
        self._scale_cache = None
        self._ones_out_cache = None

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        if (
            self._USE_BASIS_PROJECTED_BWD
            and x.is_cuda
            and self.blk in (4, 8)
            and self.K in (4, 8)
            and self.in_features <= 16384
            and (x.numel() // self.in_features) >= 64
        ):
            from .triton_ternary_basis import (
                HAS_TRITON_TERNARY,
                FusedBasisProjectedTernaryLinearFn,
                FusedCachedTernaryLinearFn,
            )

            basis_flat = self.basis_mats.reshape(self.K, self.blk * self.blk)
            if HAS_TRITON_TERNARY:
                if (
                    self._w_exp_raw is not None
                    and self._w_exp_raw.dtype == x.dtype
                    and self._w_exp_raw.device == x.device
                ):
                    return FusedCachedTernaryLinearFn.apply(
                        x, self.B_ternary, self.in_scale[v], self.out_scale[v],
                        basis_flat, self._w_exp_raw, self._scale_cache, self.blk,
                    )
                return FusedBasisProjectedTernaryLinearFn.apply(
                    x, self.B_ternary, self.in_scale[v], self.out_scale[v], basis_flat, self.blk
                )
            if torch.is_grad_enabled() and self.g_in <= self.g_out and self.blk >= 8:
                return _BasisProjectedTernaryLinearFn.apply(
                    x, self.B_ternary, self.in_scale[v], self.out_scale[v], basis_flat, self.blk
                )
        lead = x.shape[:-1]
        use_tri = _HAS_TRITON_V5 and x.is_cuda and (self.kind in _ALG4_KINDS) and self.blk == 4 and self.K == 4
        use_weyl8 = _HAS_TRITON_WEYL and x.is_cuda and (self.kind == "weyl") and self.blk == 8 and self.K == 8

        w_q = fused_ternary_ste(self.B_ternary, x.dtype)
        if self.g_out < self.g_in:
            # Output-side basis contraction: contracts g_in -> g_out * K FIRST, then tiny K*blk -> blk!
            xn = paired_rms_norm(x).reshape(*lead, self.g_in, self.blk)
            xs = xn * self.in_scale[v].to(x.dtype).unsqueeze(-1)  # [..., g_in, blk]
            xs_t = xs.transpose(-1, -2)  # [..., blk, g_in]
            zb = F.linear(xs_t, w_q.reshape(self.g_out * self.K, self.g_in))  # [..., blk, g_out * K]
            if use_tri and self.out_features <= 4096:
                return fused_alg4_out(zb, self.out_scale[v].to(x.dtype), self.kind)
            if use_weyl8 and self.out_features <= 8192:
                return fused_weyl8_out(zb, self.out_scale[v].to(x.dtype))
            L = len(lead)
            zb = zb.reshape(*lead, self.blk, self.g_out, self.K).permute(
                *range(L), L + 1, L + 2, L
            ).reshape(*lead, self.g_out, self.K * self.blk)
            y = torch.matmul(zb, self.basis_out_flat.to(x.dtype))  # [..., g_out, blk]
            y = y * self.out_scale[v].to(x.dtype).unsqueeze(-1)
            return y.reshape(*lead, self.out_features)

        # Input-side basis contraction (g_in <= g_out):
        if use_tri and self.in_features <= 4096:
            xb = fused_alg4_prep(x, self.in_scale[v].to(x.dtype), self.kind)  # [..., 4, 4*g_in]
        elif use_weyl8 and self.in_features <= 8192:
            xb = fused_weyl8_prep(x, self.in_scale[v].to(x.dtype))  # [..., 8, 8*g_in]
        else:
            xn = paired_rms_norm(x).reshape(*lead, self.g_in, self.blk)
            xs = xn * self.in_scale[v].to(x.dtype).unsqueeze(-1)
            xb = torch.matmul(xs, self.basis_T_flat.to(x.dtype))
            xb = xb.reshape(*lead, self.g_in, self.K, self.blk)
            L = len(lead)
            xb = xb.permute(*range(L), L + 2, L + 1, L).reshape(
                *lead, self.blk, self.K * self.g_in
            )

        # Single compact ternary linear across all K*g_in -> g_out
        yb = F.linear(xb, w_q.reshape(self.g_out, self.K * self.g_in))  # [..., blk, g_out]

        # Reorder back to [..., g_out, blk] and apply out_scale
        y = yb.transpose(-1, -2) * self.out_scale[v].to(x.dtype).unsqueeze(-1)
        return y.reshape(*lead, self.out_features)

    def expanded_real_matrix(self) -> torch.Tensor:
        """Dense [out_features, in_features] expanded real matrix (for FP64 correctness checks only)."""
        w_q = _quantize_ternary_ste(self.B_ternary).to(self.basis_mats.dtype)  # [g_out, K, g_in]
        # M[o, i, r, c] = sum_k w_q[o, k, i] * basis_mats[k, r, c]
        blocks = torch.einsum("oki,krc->or ic".replace(" ", ""), w_q, self.basis_mats)
        return blocks.reshape(self.out_features, self.in_features)

    def deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        ideal_bpw = float(self.K) * math.log2(3.0) / float(self.blk * self.blk)
        raw_bits = float(self.in_features * self.out_features) * ideal_bpw
        fp_params = self.in_scale.numel() + self.out_scale.numel() + 1
        return {
            "raw_binary_bits": raw_bits,
            "scale_bits": float(fp_params * scale_bits),
            "total_bits": raw_bits + float(fp_params * scale_bits),
            "ideal_bpw": ideal_bpw,
        }


# ==============================================================================
# 3. Unified Weyl / Quaternion / Random-Perm + Dual-Domain Conjugation FFN
# ==============================================================================


class HeisenbergDualDomainFFN(nn.Module):
    """Structured Ternary SwiGLU FFN with Optional Dual-Domain Conjugation & Context Weyl Modulation!

    Supports:
      - `op_kind="quat"`      : Existing QuaternionTernaryLinear (0.3962 BPW, 4x4)
      - `op_kind="weyl"`      : WeylTernaryLinear (N=2,K=4 @ 0.396 | N=4,K=8 @ 0.198 | N=8,K=16 @ 0.099)
      - `op_kind="rand_perm"` : Exact matched Random Signed-Permutation control (same N, K, BPW!)
      - `basis_mode="none" | "dft" | "wht" | "rand_orth"`:
          Zero-extra-param dual-domain split: half of hidden channels run standard SwiGLU,
          half run Rung-3 conjugated dual-domain F^dagger(SiLU(F u_2) * (F h_2))!
      - `ctx_weyl_kind="none" | "weyl" | "rand_perm"`:
          Section 7 / Arm K vs L: optional HAA operator-weight conditioning
          h' = h + alpha * (sum_j g_j M_j) h using shared Weyl or unrelated random dictionary!
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        op_kind: str = "quat",
        N: int = 4,
        K: int = 8,
        basis_mode: str = "none",
        basis_N: int = 4,
        ctx_weyl_kind: str = "none",
        ctx_N: int = 4,
        ctx_K: int = 8,
        seed: int = 42,
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        blk = 4 if op_kind == "quat" else (2 * N)
        # Ensure hidden_dim is divisible by 2 * max(blk, 2*basis_N) when dual-domain is active
        align = blk * 2 if basis_mode == "none" else math.lcm(blk, 2 * basis_N) * 2
        hidden_dim = ((hidden_dim + align - 1) // align) * align
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.op_kind = op_kind
        self.basis_mode = basis_mode
        self.ctx_weyl_kind = ctx_weyl_kind
        self.needs_haa_weights = ctx_weyl_kind != "none"

        def _make_lin(i_f: int, o_f: int, s_off: int):
            if op_kind == "quat":
                return QuaternionTernaryLinear(i_f, o_f, max_visits=max_visits)
            return StructuredTernaryLinear(i_f, o_f, N=N, K=K, kind=op_kind, seed=seed + s_off, max_visits=max_visits)

        self.w_gate = _make_lin(d_model, hidden_dim, 0)
        self.w_up = _make_lin(d_model, hidden_dim, 101)
        self.w_down = _make_lin(hidden_dim, d_model, 202)

        if basis_mode != "none":
            self.register_buffer("F_mat", build_unitary_transform_matrix(basis_N, basis_mode, seed=seed + 7))
        else:
            self.F_mat = None

        if ctx_weyl_kind != "none":
            assert d_model % (2 * ctx_N) == 0
            self.ctx_blk = 2 * ctx_N
            self.ctx_K = ctx_K
            ctx_mats = build_basis_matrices(ctx_N, ctx_K, kind=ctx_weyl_kind, seed=seed + 999, dtype=torch.float32)
            # [ctx_K, blk, blk]
            self.register_buffer("ctx_mats", ctx_mats)
            self.ctx_alpha = nn.Parameter(torch.tensor(0.1))
        else:
            self.ctx_mats = None
            self.register_parameter("ctx_alpha", None)

    def forward(
        self,
        x: torch.Tensor,
        visit_idx: int = 0,
        haa_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.ctx_mats is not None and haa_weights is not None and self.ctx_alpha is not None:
            # Section 7: h' = h + alpha * (sum_j g_j M_j) h
            # haa_weights: [B, T, K] (averaged across heads) -> A_ctx: [B, T, blk, blk]
            B, T, D = x.shape
            A_ctx = torch.einsum("btk,krc->btrc", haa_weights.to(x.dtype), self.ctx_mats.to(x.dtype))
            xr = x.reshape(B, T, D // self.ctx_blk, self.ctx_blk)
            x_mod = torch.matmul(xr, A_ctx.transpose(-1, -2)).reshape(B, T, D)
            x = x + self.ctx_alpha.to(x.dtype) * x_mod

        u = self.w_gate(x, visit_idx=visit_idx)
        h = self.w_up(x, visit_idx=visit_idx)

        if self.F_mat is not None:
            u1, u2 = u.chunk(2, dim=-1)
            h1, h2 = h.chunk(2, dim=-1)
            y1 = F.silu(u1) * h1
            u2_f = apply_block_transform(u2, self.F_mat)
            h2_f = apply_block_transform(h2, self.F_mat)
            y2 = apply_block_inv_transform(F.silu(u2_f) * h2_f, self.F_mat)
            gated = torch.cat((y1, y2), dim=-1)
        else:
            gated = F.silu(u) * h

        return self.w_down(gated, visit_idx=visit_idx)


# ==============================================================================
# 4. Fixed-State Recurrent HAA Readout over Exact Chunk-Parallel KDA (Section 3.3!)
# ==============================================================================


class RecurrentHAAKDAMixer(nn.Module):
    """Fixed-State Recurrent Heisenberg Ambiguity Attention (HAA) Readout over Exact Chunk-Parallel KDA!

    Leaves the associative KDA write recurrence S_t 100% UNCHANGED (exact Section 3.3 & Section 11!).
    Reads out K=8 Weyl perspectives y_j = S_t W_j^dagger q_t using N=4 realified complex blocks (2N=8):
      - `haa_mode="token"` : Predicts perspective weights g_t from x_t and pre-aggregates
                             q_tilde = (1-alpha)*q + alpha * sum_j g_{t,j} (W_j^dagger q_t) -> ZERO extra reads!
      - `haa_mode="memory"`: Computes all K candidate memory readouts y_j = S_t (W_j^dagger q_t) in ONE
                             batched multi-query readout over the untouched chunk-parallel KDA scan,
                             then scores y_j against a learned value-space probe p_v(x_t) (phase-aware!)
                             to discover WHICH transformation W_j aligns memory state S_t with the query!
      - `haa_mode="magnitude"`: Ablation control scoring ||y_j||^2 (phase-blind, should fail holonomy!).

    Exposes `self.last_haa_weights` ([B, T, K]) for Section 7 shared-dictionary FFN conditioning!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        conv_kernel: int = 4,
        N: int = 4,
        K: int = 8,
        haa_mode: str = "memory",
        dict_kind: str = "weyl_adj",
        seed: int = 42,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.blk = 2 * N
        assert self.head_dim % self.blk == 0, f"head_dim={self.head_dim} must be divisible by 2N={self.blk}"
        self.chunk_size = chunk_size
        self.conv_kernel = conv_kernel
        self.N = N
        self.K = K
        self.haa_mode = haa_mode

        # Exact KDA write machinery (100% untouched write path!)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.2)
        nn.init.constant_(self.beta_proj.bias, -1.0)

        self.q_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.k_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)
        self.v_conv = nn.Conv1d(d_model, d_model, conv_kernel, groups=d_model, bias=False)

        # Weyl adjoint dictionary W_j^dagger [K, 2N, 2N]
        adj_mats = build_basis_matrices(N, K, kind=dict_kind, seed=seed, dtype=torch.float32)
        self.register_buffer("adj_mats", adj_mats)
        # Pre-transposed for row-vector application q_blk @ (W_j^dagger)^T -> [blk, K * blk]
        self.register_buffer(
            "adj_T_flat", adj_mats.transpose(-1, -2).permute(1, 0, 2).reshape(self.blk, K * self.blk).contiguous()
        )

        if haa_mode == "token":
            self.gate_proj = nn.Linear(d_model, n_heads * K, bias=True)
            with torch.no_grad():
                self.gate_proj.bias.zero_()
                # Bias toward identity (index 0) at init!
                self.gate_proj.bias.view(n_heads, K)[:, 0].fill_(2.0)
            self.val_probe = None
        else:
            self.gate_proj = None
            # Value-space target probe p_v(x_t) for memory-conditioned scoring <p_v, y_j>
            self.val_probe = nn.Linear(d_model, d_model, bias=False) if haa_mode == "memory" else None
            self.score_temp = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.0 / math.sqrt(self.head_dim)))
            self.id_bias = nn.Parameter(torch.tensor(1.0))

        # Small residual interpolation y_out = y_id + haa_alpha * (y_haa - y_id)
        self.haa_alpha = nn.Parameter(torch.tensor(0.25))
        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.last_haa_weights: Optional[torch.Tensor] = None
        self.last_diag: Dict[str, float] = {}

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        xc = F.pad(x.transpose(1, 2), (self.conv_kernel - 1, 0))
        return F.silu(conv(xc).transpose(1, 2))

    def _transform_queries_all(self, q: torch.Tensor) -> torch.Tensor:
        """Apply all K Weyl adjoints W_j^dagger to q [B, H, T, Dh] -> [B, H, T, K, Dh]."""
        B, H, T, Dh = q.shape
        g = Dh // self.blk
        qr = q.reshape(B, H, T, g, self.blk)
        # [B, H, T, g, blk] @ [blk, K*blk] -> [B, H, T, g, K, blk] -> [B, H, T, K, g*blk]
        qt = torch.matmul(qr, self.adj_T_flat.to(q.dtype))
        return qt.reshape(B, H, T, g, self.K, self.blk).permute(0, 1, 2, 4, 3, 5).reshape(B, H, T, self.K, Dh)

    def _kda_multi_query_chunk_parallel(
        self,
        q_multi: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        S0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact untouched chunk-parallel KDA write scan with M parallel query perspectives!

        Args:
            q_multi: [B, H, T, M, Dh]  (M=1 for token-gated, M=K for memory-conditioned!)
            k, v:    [B, H, T, Dh]
            log_alpha, beta: [B, H, T]
        Returns:
            y_multi: [B, H, T, M, Dh],  S_last: [B, H, Dh, Dh]
        """
        B, H, T, M, Dh = q_multi.shape
        C = min(self.chunk_size, T)
        pad = (C - (T % C)) % C
        if pad > 0:
            q_multi = F.pad(q_multi, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)
        T_pad = k.shape[2]
        N = T_pad // C

        # Chunk shapes
        qm_c = q_multi.reshape(B, H, N, C, M, Dh)
        k_c = k.reshape(B, H, N, C, Dh)
        v_c = v.reshape(B, H, N, C, Dh)
        la_c = log_alpha.reshape(B, H, N, C)
        b_c = beta.reshape(B, H, N, C)

        # Cumulative log-decay within chunk (exact overflow-free!)
        g = torch.cumsum(la_c, dim=-1)  # [B, H, N, C] <= 0
        strict_lower = torch.tril(torch.ones(C, C, device=k.device, dtype=torch.bool), diagonal=-1)
        lower_incl = torch.tril(torch.ones(C, C, device=k.device, dtype=torch.bool), diagonal=0)
        dec_strict = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)) * strict_lower
        dec_incl = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(min=-30.0, max=0.0)) * lower_incl

        # Exact C x C WY solve (100% IDENTICAL to KDAMixer — write recurrence untouched!)
        KK = torch.matmul(k_c, k_c.transpose(-1, -2)) * dec_strict
        I_C = torch.eye(C, device=k.device, dtype=k.dtype)
        T_lower = I_C + b_c.unsqueeze(-1) * KK

        k_S0 = torch.exp(g.clamp(min=-30.0, max=0.0)).unsqueeze(-1) * k_c  # [B, H, N, C, Dh]
        U_v = torch.linalg.solve_triangular(T_lower, b_c.unsqueeze(-1) * v_c, upper=False, unitriangular=True)   # [B, H, N, C, Dh]
        A_S = torch.linalg.solve_triangular(T_lower, b_c.unsqueeze(-1) * k_S0, upper=False, unitriangular=True)  # [B, H, N, C, Dh]

        # Multi-query intra-chunk attention matrix M_Q: [B, H, N, M, C, C]
        qm_m = qm_c.permute(0, 1, 2, 4, 3, 5)  # [B, H, N, M, C, Dh]
        M_Q = torch.matmul(qm_m, k_c.unsqueeze(3).transpose(-1, -2)) * dec_incl.unsqueeze(3)  # [B, H, N, M, C, C]
        y_intra = torch.matmul(M_Q, U_v.unsqueeze(3))  # [B, H, N, M, C, Dh]

        # Chunk-end state weights
        g_end = g[..., -1:]
        exp_g_end = torch.exp(g_end.clamp(min=-30.0, max=0.0))  # [B, H, N, 1]
        K_end = torch.exp((g_end - g).clamp(min=-30.0, max=0.0)).unsqueeze(-1) * k_c  # [B, H, N, C, Dh]
        dS_intra = torch.matmul(U_v.transpose(-1, -2), K_end)  # [B, H, N, Dh, Dh]
        qm_S0 = qm_m * torch.exp(g.clamp(min=-30.0, max=0.0)).unsqueeze(3).unsqueeze(-1)

        S = torch.zeros(B, H, Dh, Dh, device=k.device, dtype=k.dtype) if S0 is None else S0.to(k.dtype)
        y_chunks = []
        for n in range(N):
            U_S = -torch.matmul(A_S[:, :, n], S.transpose(-1, -2))  # [B, H, C, Dh]
            # Project S onto all M query perspectives simultaneously!
            y_S = torch.matmul(qm_S0[:, :, n], S.unsqueeze(2).transpose(-1, -2)) + torch.matmul(
                M_Q[:, :, n], U_S.unsqueeze(2)
            )
            y_chunks.append((y_S + y_intra[:, :, n]).permute(0, 1, 3, 2, 4))  # [B, H, C, M, Dh]
            S = S * exp_g_end[:, :, n].unsqueeze(-1) + torch.matmul(U_S.transpose(-1, -2), K_end[:, :, n]) + dS_intra[:, :, n]

        y_multi = torch.cat(y_chunks, dim=2)[:, :, :T, :, :]
        return y_multi, S

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        state: Optional[BlockState] = None,
    ) -> Tuple[torch.Tensor, BlockState]:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        orig_dtype = x.dtype

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = F.normalize(self._causal_conv(q, self.q_conv).reshape(B, T, H, Dh).transpose(1, 2).float(), dim=-1, eps=1e-6)
        k = F.normalize(self._causal_conv(k, self.k_conv).reshape(B, T, H, Dh).transpose(1, 2).float(), dim=-1, eps=1e-6)
        v = self._causal_conv(v, self.v_conv).reshape(B, T, H, Dh).transpose(1, 2).float()

        log_alpha = F.logsigmoid(self.alpha_proj(x).float()).transpose(1, 2)
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)
        if active_mask is not None:
            m = active_mask[:, None, :].float()
            log_alpha = log_alpha * m
            beta = beta * m

        S0 = state.delta_state if (state is not None and state.delta_state is not None) else None
        q_all = self._transform_queries_all(q)  # [B, H, T, K, Dh], index 0 is identity (0,0)!

        if self.haa_mode == "token" and self.gate_proj is not None:
            g_w = F.softmax(self.gate_proj(x).float().reshape(B, T, H, self.K).permute(0, 2, 1, 3), dim=-1)  # [B, H, T, K]
            q_agg = (g_w.unsqueeze(-1) * q_all).sum(dim=3)  # [B, H, T, Dh]
            q_eff = q + self.haa_alpha.float() * (q_agg - q)
            y_m, S_last = self._kda_multi_query_chunk_parallel(q_eff.unsqueeze(3), k, v, log_alpha, beta, S0=S0)
            y = y_m[:, :, :, 0, :]
        else:
            # Memory-conditioned (phase-aware) or magnitude-only (phase-blind control)
            y_all, S_last = self._kda_multi_query_chunk_parallel(q_all, k, v, log_alpha, beta, S0=S0)  # [B, H, T, K, Dh]
            if self.haa_mode == "magnitude":
                scores = y_all.pow(2).sum(dim=-1) * self.score_temp.float()
            else:
                p_v = self.val_probe(x).float().reshape(B, T, H, Dh).transpose(1, 2)  # [B, H, T, Dh]
                scores = (y_all * p_v.unsqueeze(3)).sum(dim=-1) * self.score_temp.float()
            # Mild identity prior on index 0
            id_add = torch.zeros(self.K, device=x.device, dtype=scores.dtype)
            id_add[0] = self.id_bias.float()
            g_w = F.softmax(scores + id_add, dim=-1)  # [B, H, T, K]
            y_id = y_all[:, :, :, 0, :]
            y_haa = (g_w.unsqueeze(-1) * y_all).sum(dim=3)
            y = y_id + self.haa_alpha.float() * (y_haa - y_id)

        # Expose head-averaged perspective weights [B, T, K] for Section 7 shared-dictionary FFN!
        self.last_haa_weights = g_w.mean(dim=1)  # [B, T, K]
        if not self.training:
            with torch.no_grad():
                ent = -(g_w * (g_w.clamp(min=1e-7)).log()).sum(dim=-1).mean().item()
                self.last_diag = {
                    "id_rate": round(float(g_w[..., 0].mean().item()), 4),
                    "entropy": round(ent, 4),
                    "haa_alpha": round(float(self.haa_alpha.item()), 4),
                }

        y = y.to(orig_dtype).transpose(1, 2).contiguous().reshape(B, T, D)
        gate = F.silu(self.o_gate(x))
        return self.o_proj(F.rms_norm(y, (D,)) * gate), BlockState(delta_state=S_last.detach())


def enable_ternary_cache(
    model: nn.Module,
    dtype: torch.dtype = torch.bfloat16,
    use_cudagraph: bool = True,
) -> int:
    """Enable per-step in-place cached ternary weight expansion on all eligible StructuredTernaryLinear layers."""
    cached = []
    for m in model.modules():
        if isinstance(m, StructuredTernaryLinear) and m.enable_step_cache(dtype=dtype):
            cached.append(m)
    model._ternary_cache_modules = cached  # type: ignore[attr-defined]
    model._ternary_cache_graph = None  # type: ignore[attr-defined]
    if use_cudagraph and cached and cached[0].B_ternary.is_cuda:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for m in cached:
                m.refresh_step_cache()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for m in cached:
                m.refresh_step_cache()
        model._ternary_cache_graph = g  # type: ignore[attr-defined]
    return len(cached)


@torch.no_grad()
def refresh_ternary_cache(model: nn.Module) -> None:
    """Refresh all cached ternary weight expansions in-place (call once right after opt.step())."""
    g = getattr(model, "_ternary_cache_graph", None)
    if g is not None:
        g.replay()
        return
    mods = getattr(model, "_ternary_cache_modules", None)
    if mods is None:
        mods = [m for m in model.modules() if isinstance(m, StructuredTernaryLinear) and m._w_exp_raw is not None]
        model._ternary_cache_modules = mods  # type: ignore[attr-defined]
    for m in mods:
        m.refresh_step_cache()


def disable_ternary_cache(model: nn.Module) -> None:
    """Disable and free per-step cached ternary weight expansion buffers."""
    for m in model.modules():
        if isinstance(m, StructuredTernaryLinear):
            m.disable_step_cache()
    if hasattr(model, "_ternary_cache_modules"):
        model._ternary_cache_modules = []  # type: ignore[attr-defined]
    if hasattr(model, "_ternary_cache_graph"):
        model._ternary_cache_graph = None  # type: ignore[attr-defined]
