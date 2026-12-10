"""Phase 0 Recursive Operator Library (RON).

Implements the candidate sub-bit and recursively composed linear/nonlinear
operators from recursive_operator_llm.md and architecture_spec.md:

- DenseLinear:                 dense FP control baseline
- LowRankLinear:               dense low-rank control baseline
- LittleBitLinear:             2-factor binary D_o B_o D_r B_i D_i
- MultiFactorBinaryLinear:     multi-factor binary chain B_o D_k B_k ... B_i
- ResidualBinaryProductLinear: residual product prod_i (I + U_i D_i V_i)
- KroneckerBinaryLinear:       sum of Kronecker binary products (contraction, no expansion)
- LearnedComposeBinaryLinear:  implicit A + B + lambda * A(B(x)) composition
- PhiQBinaryLinear:            multi-stage binary factors linked by Construction A
                               rank-transition h_{q_in -> q_out}(s) = Phi_{q_out}(Phi_{q_in}^{-1}(s))

Every operator exposes:
- forward(x, visit_idx=0)
- deployed_bits(scale_bits=16) -> dict with raw_binary_bits, scale_bits, total_bits, bpw_raw, bpw_total
- trainable_params() -> int
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .phi_q import PhiQLUTTransition, PhiQRankTransition
from .triton_kernels import HAS_TRITON, triton_binarize_ste


class _BinarizeSTE(torch.autograd.Function):
    """Sign quantization to {-1, +1} with clipped Straight-Through Estimator."""

    @staticmethod
    def forward(ctx, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w)
        return torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (w,) = ctx.saved_tensors
        # Standard Htanh/clipped STE keeps shadow weights well-conditioned
        mask = (w.abs() <= 1.5).to(grad_out.dtype)
        return grad_out * mask


def _target_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def binarize_ste(w: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Binarize a shadow weight tensor to {-1, +1} after RMS normalization."""
    if HAS_TRITON and w.is_cuda and w.dtype != torch.float64:
        return triton_binarize_ste(w, out_dtype=out_dtype)
    # RMS-normalize shadow weights before sign so the STE clip window [-1.5, 1.5]
    # stays scale-invariant and never stalls if weights shrink or grow.
    rms = w.detach().pow(2).mean().sqrt().clamp(min=1e-6)
    y = _BinarizeSTE.apply(w / rms)
    return y.to(out_dtype) if (out_dtype is not None and y.dtype != out_dtype) else y


class OperatorBase(nn.Module):
    """Common interface & honest bit/parameter accounting for all Phase 0 operators."""

    def __init__(self, in_features: int, out_features: int, max_visits: int = 1) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.max_visits = max_visits

    def _binary_element_count(self) -> int:
        raise NotImplementedError

    def _fp_scale_element_count(self) -> int:
        raise NotImplementedError

    def deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        raw_bin = self._binary_element_count()
        fp_scales = self._fp_scale_element_count()
        total_bits = raw_bin + fp_scales * scale_bits
        nominal = self.in_features * self.out_features
        return {
            "raw_binary_bits": float(raw_bin),
            "scale_elements": float(fp_scales),
            "scale_bits": float(fp_scales * scale_bits),
            "total_bits": float(total_bits),
            "bpw_raw": raw_bin / nominal,
            "bpw_total": total_bits / nominal,
        }

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def materialize_linear(self, visit_idx: int = 0) -> torch.Tensor:
        """Return effective [out_features, in_features] matrix for linear operators."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        eye = torch.eye(self.in_features, device=device, dtype=dtype)
        return self.forward(eye, visit_idx=visit_idx).T

    @torch.no_grad()
    def binary_signs(self) -> Dict[str, torch.Tensor]:
        """Snapshot current binary sign tensors for flip-rate diagnostics."""
        signs = {}
        for name, p in self.named_parameters():
            if "B_" in name or name.startswith("B") or ".U_" in name or ".V_" in name or "factors" in name:
                signs[name] = (p >= 0).clone()
        return signs


class DenseLinear(OperatorBase):
    """Standard dense linear layer (control baseline)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, max_visits=1)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _binary_element_count(self) -> int:
        return 0

    def _fp_scale_element_count(self) -> int:
        return self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LowRankLinear(OperatorBase):
    """Standard dense low-rank factorization W = U @ V (control baseline)."""

    def __init__(self, in_features: int, out_features: int, rank: int) -> None:
        super().__init__(in_features, out_features, max_visits=1)
        self.rank = rank
        self.V = nn.Parameter(torch.randn(rank, in_features) / math.sqrt(in_features))
        self.U = nn.Parameter(torch.randn(out_features, rank) / math.sqrt(rank))

    def _binary_element_count(self) -> int:
        return 0

    def _fp_scale_element_count(self) -> int:
        return self.U.numel() + self.V.numel()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        return F.linear(F.linear(x, self.V), self.U)


class LittleBitLinear(OperatorBase):
    """Native LittleBit-style two-factor binary projection: W = D_o B_o D_r(v) B_i D_i."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.rank = rank
        self.B_i = nn.Parameter(torch.randn(rank, in_features))
        self.B_o = nn.Parameter(torch.randn(out_features, rank))
        # Diagonal scales; normalize by 1/sqrt(in * rank) so initial output variance ~ O(1)
        scale_init = 1.0 / math.sqrt(math.sqrt(in_features * rank))
        self.D_i = nn.Parameter(torch.full((in_features,), scale_init))
        self.D_r = nn.Parameter(torch.ones(max_visits, rank))
        self.D_o = nn.Parameter(torch.full((out_features,), scale_init))

    def _binary_element_count(self) -> int:
        return self.B_i.numel() + self.B_o.numel()

    def _fp_scale_element_count(self) -> int:
        return self.D_i.numel() + self.D_r.numel() + self.D_o.numel()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        Bi = binarize_ste(self.B_i)
        Bo = binarize_ste(self.B_o)
        h = F.linear(x * self.D_i, Bi)
        h = h * self.D_r[v]
        return F.linear(h, Bo) * self.D_o


class MultiFactorBinaryLinear(OperatorBase):
    """Multi-factor binary chain: D_o B_o D_k B_k ... D_1 B_1 D_0 B_i D_i."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_latent_factors: int = 2,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.rank = rank
        self.num_latent_factors = num_latent_factors
        self.B_i = nn.Parameter(torch.randn(rank, in_features))
        self.B_o = nn.Parameter(torch.randn(out_features, rank))
        self.B_mid = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, rank)) for _ in range(num_latent_factors)]
        )

        # Variance-preserving scale initialization across all factors
        self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
        self.D_mid = nn.Parameter(
            torch.full((max_visits, num_latent_factors + 1, rank), 1.0 / math.sqrt(rank))
        )
        self.D_o = nn.Parameter(torch.ones(out_features))

    def _binary_element_count(self) -> int:
        mid = sum(p.numel() for p in self.B_mid)
        return self.B_i.numel() + self.B_o.numel() + mid

    def _fp_scale_element_count(self) -> int:
        return self.D_i.numel() + self.D_mid.numel() + self.D_o.numel()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        h = F.linear(x * self.D_i, binarize_ste(self.B_i))
        h = h * self.D_mid[v, 0]
        for idx, B_m in enumerate(self.B_mid):
            h = F.linear(h, binarize_ste(B_m)) * self.D_mid[v, idx + 1]
        return F.linear(h, binarize_ste(self.B_o)) * self.D_o


class ResidualBinaryProductLinear(OperatorBase):
    """Residual product of low-rank binary updates.

    Square case (in == out):
        T(x) = D_o * prod_{k=K}^{1} (I + U_k D_k(v) V_k) (D_i * x)
        optionally subtracting the bare identity (residual_subtract_eye=True) when
        used as a general matrix approximator rather than an identity-centered residual.

    Rectangular case (in != out):
        Projects via outer LittleBit factors and applies residual binary products
        in the latent bottleneck, or adapts dimensions cleanly.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_stages: int = 4,
        stage_rank: int = 16,
        include_identity: bool = True,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.num_stages = num_stages
        self.stage_rank = stage_rank
        self.include_identity = include_identity
        self.is_square = in_features == out_features

        if self.is_square:
            d = in_features
            self.U = nn.ParameterList([nn.Parameter(torch.randn(d, stage_rank)) for _ in range(num_stages)])
            self.V = nn.ParameterList([nn.Parameter(torch.randn(stage_rank, d)) for _ in range(num_stages)])
            # Small initial step size so product stays well-conditioned (avoids exploding singular values)
            step_scale = 0.25 / math.sqrt(d * stage_rank)
            self.D_stage = nn.Parameter(torch.full((max_visits, num_stages, stage_rank), step_scale))
            self.D_i = nn.Parameter(torch.ones(d))
            self.D_o = nn.Parameter(torch.ones(d))
        else:
            # Rectangular adapter: low-rank binary bridge + residual stages in latent space
            r_lat = num_stages * stage_rank
            self.B_i = nn.Parameter(torch.randn(r_lat, in_features))
            self.B_o = nn.Parameter(torch.randn(out_features, r_lat))
            self.U = nn.ParameterList([nn.Parameter(torch.randn(r_lat, stage_rank)) for _ in range(num_stages)])
            self.V = nn.ParameterList([nn.Parameter(torch.randn(stage_rank, r_lat)) for _ in range(num_stages)])
            step_scale = 0.25 / math.sqrt(r_lat * stage_rank)
            self.D_stage = nn.Parameter(torch.full((max_visits, num_stages, stage_rank), step_scale))
            self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
            self.D_o = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(r_lat)))

    def _binary_element_count(self) -> int:
        uv = sum(p.numel() for p in self.U) + sum(p.numel() for p in self.V)
        if not self.is_square:
            uv += self.B_i.numel() + self.B_o.numel()
        return uv

    def _fp_scale_element_count(self) -> int:
        return self.D_i.numel() + self.D_o.numel() + self.D_stage.numel()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        if self.is_square:
            h0 = x * self.D_i
            h = h0
            for k in range(self.num_stages):
                Vk = binarize_ste(self.V[k])
                Uk = binarize_ste(self.U[k])
                delta = F.linear(F.linear(h, Vk) * self.D_stage[v, k], Uk)
                h = h + delta
            if not self.include_identity:
                h = h - h0
            return h * self.D_o
        else:
            h = F.linear(x * self.D_i, binarize_ste(self.B_i))
            for k in range(self.num_stages):
                Vk = binarize_ste(self.V[k])
                Uk = binarize_ste(self.U[k])
                h = h + F.linear(F.linear(h, Vk) * self.D_stage[v, k], Uk)
            return F.linear(h, binarize_ste(self.B_o)) * self.D_o


def _factorize_2d(n: int) -> Tuple[int, int]:
    """Split n into two balanced factors (n1, n2) with n1 * n2 == n."""
    root = int(math.isqrt(n))
    for f in range(root, 0, -1):
        if n % f == 0:
            return f, n // f
    return 1, n


class KroneckerBinaryLinear(OperatorBase):
    """Sum of 2-factor binary Kronecker products, executed via tensor contraction.

    y = D_o * sum_{s=1}^{S} alpha_s(v) * (A_s (x) B_s) (D_i * x)

    Optionally composes two Kronecker layers with a fixed random coordinate
    permutation in between (num_layers=2) to break separability while staying
    full-rank and ultra-compact.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_terms: int = 4,
        num_layers: int = 1,
        max_visits: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.num_terms = num_terms
        self.num_layers = num_layers
        self.in1, self.in2 = _factorize_2d(in_features)
        self.out1, self.out2 = _factorize_2d(out_features)
        assert self.in1 * self.in2 == in_features and self.out1 * self.out2 == out_features

        # Layer 0 maps (in1, in2) -> (out1, out2); extra layers map (out1, out2) -> (out1, out2)
        self.A_factors = nn.ParameterList()
        self.B_factors = nn.ParameterList()
        for layer in range(num_layers):
            i1, i2 = (self.in1, self.in2) if layer == 0 else (self.out1, self.out2)
            self.A_factors.append(nn.Parameter(torch.randn(num_terms, self.out1, i1)))
            self.B_factors.append(nn.Parameter(torch.randn(num_terms, self.out2, i2)))

        # Fixed permutations between Kronecker layers break axis separability at 0 learned bits
        g = torch.Generator().manual_seed(seed)
        for layer in range(num_layers - 1):
            perm = torch.randperm(out_features, generator=g)
            self.register_buffer(f"perm_{layer}", perm)

        scale_init = 1.0 / math.sqrt(in_features * num_terms)
        self.alpha = nn.Parameter(torch.full((max_visits, num_layers, num_terms), scale_init))
        self.D_i = nn.Parameter(torch.ones(in_features))
        self.D_o = nn.Parameter(torch.ones(out_features))

    def _binary_element_count(self) -> int:
        return sum(p.numel() for p in self.A_factors) + sum(p.numel() for p in self.B_factors)

    def _fp_scale_element_count(self) -> int:
        return self.alpha.numel() + self.D_i.numel() + self.D_o.numel()

    def _apply_kron_sum(
        self,
        x: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        alpha: torch.Tensor,
        i1: int,
        i2: int,
        o1: int,
        o2: int,
    ) -> torch.Tensor:
        # x: [..., i1 * i2] -> [..., i1, i2]
        # (A (x) B) vec(X) = vec(A X B^T) when X is shaped [i1, i2]
        lead_shape = x.shape[:-1]
        X = x.reshape(-1, i1, i2)  # [N, i1, i2]
        A_b = binarize_ste(A)  # [S, o1, i1]
        B_b = binarize_ste(B)  # [S, o2, i2]
        # Contract over i2 then i1: [N, S, o1, o2]
        # First: T[n, s, i1, o2] = sum_{i2} X[n, i1, i2] * B_b[s, o2, i2]
        T = torch.einsum("nij,soj->nsio", X, B_b)
        # Second: Y[n, o1, o2] = sum_{s, i1} alpha[s] * A_b[s, o1, i1] * T[n, s, i1, o2]
        Y = torch.einsum("s,spi,nsio->npo", alpha, A_b, T)
        return Y.reshape(*lead_shape, o1 * o2)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        h = x * self.D_i
        for layer in range(self.num_layers):
            i1, i2 = (self.in1, self.in2) if layer == 0 else (self.out1, self.out2)
            h = self._apply_kron_sum(
                h,
                self.A_factors[layer],
                self.B_factors[layer],
                self.alpha[v, layer],
                i1,
                i2,
                self.out1,
                self.out2,
            )
            if layer < self.num_layers - 1:
                perm = getattr(self, f"perm_{layer}")
                h = h[..., perm]
        return h * self.D_o


class LearnedComposeBinaryLinear(OperatorBase):
    r"""Cheap matrix-compatible composition from Section 5.2:

        Square (in == out):  (A (+)_\lambda B)(x) = A(x) + B(x) + \lambda(v) * A(B(x))
        Rect   (in != out):  A(x) + B(x) + \lambda(v) * A(C(x))  where C: in -> in is binary

    where A and B are compressed LittleBit binary operators, with an optional
    diagonal gate D(v) for non-associative trees.
    """

    def __init__(
        self,
        in_features: int,
        out_features: Optional[int] = None,
        rank_per_op: int = 16,
        use_diagonal_gate: bool = False,
        max_visits: int = 1,
    ) -> None:
        out_f = in_features if out_features is None else out_features
        super().__init__(in_features, out_f, max_visits=max_visits)
        self.is_square = in_features == out_f
        self.op_a = LittleBitLinear(in_features, out_f, rank=rank_per_op, max_visits=max_visits)
        self.op_b = LittleBitLinear(in_features, out_f, rank=rank_per_op, max_visits=max_visits)
        if not self.is_square:
            # Tiny square binary inner operator so A(C(x)) is dimension-compatible
            self.op_c = LittleBitLinear(
                in_features, in_features, rank=max(4, rank_per_op // 2), max_visits=max_visits
            )
        else:
            self.op_c = None
        self.use_diagonal_gate = use_diagonal_gate
        gate_dim = in_features if use_diagonal_gate else 1
        self.lam = nn.Parameter(torch.full((max_visits, gate_dim), 0.25))

    def _binary_element_count(self) -> int:
        c = self.op_c._binary_element_count() if self.op_c is not None else 0
        return self.op_a._binary_element_count() + self.op_b._binary_element_count() + c

    def _fp_scale_element_count(self) -> int:
        c = self.op_c._fp_scale_element_count() if self.op_c is not None else 0
        return (
            self.op_a._fp_scale_element_count()
            + self.op_b._fp_scale_element_count()
            + c
            + self.lam.numel()
        )

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        ax = self.op_a(x, visit_idx=v)
        bx = self.op_b(x, visit_idx=v)
        inner = bx if self.is_square else self.op_c(x, visit_idx=v)
        abx = (
            self.op_a(inner * self.lam[v], visit_idx=v)
            if self.use_diagonal_gate
            else self.lam[v] * self.op_a(inner, visit_idx=v)
        )
        return ax + bx + abx


class ResLatentSiLULinear(OperatorBase):
    """Control baseline for PhiQBinaryLinear: identical binary footprint + residual
    latent stages, but with standard SiLU instead of Construction A PhiQRankTransition.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_latent_stages: int = 2,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.rank = rank
        self.num_latent_stages = num_latent_stages
        self.B_i = nn.Parameter(torch.randn(rank, in_features))
        self.B_o = nn.Parameter(torch.randn(out_features, rank))
        self.B_lat = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, rank)) for _ in range(num_latent_stages)]
        )
        self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
        self.D_lat = nn.Parameter(
            torch.full((max_visits, num_latent_stages, rank), 0.35 / math.sqrt(rank))
        )
        self.D_o = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(rank)))

    def _binary_element_count(self) -> int:
        return self.B_i.numel() + self.B_o.numel() + sum(p.numel() for p in self.B_lat)

    def _fp_scale_element_count(self) -> int:
        return self.D_i.numel() + self.D_lat.numel() + self.D_o.numel()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        z = F.linear(x * self.D_i, binarize_ste(self.B_i))
        for k in range(self.num_latent_stages):
            z = z + F.linear(F.silu(z), binarize_ste(self.B_lat[k])) * self.D_lat[v, k]
        return F.linear(F.silu(z), binarize_ste(self.B_o)) * self.D_o


class ResLatentPReLULinear(OperatorBase):
    """Tightest control for PhiQBinaryLinear: identical binary footprint + residual
    latent stages + per-channel learnable PReLU slopes (plus visit modulation),
    isolating Construction A's smooth rank-transition geometry from generic PReLU.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_latent_stages: int = 2,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.rank = rank
        self.num_latent_stages = num_latent_stages
        self.B_i = nn.Parameter(torch.randn(rank, in_features))
        self.B_o = nn.Parameter(torch.randn(out_features, rank))
        self.B_lat = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, rank)) for _ in range(num_latent_stages)]
        )
        # Per-channel learnable negative & positive slopes per stage/visit (matched param count to PhiQ!)
        self.neg_slope = nn.Parameter(torch.full((max_visits, num_latent_stages + 1, rank), 0.54))
        self.pos_slope = nn.Parameter(torch.full((max_visits, num_latent_stages + 1, rank), 1.86))
        self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
        self.D_lat = nn.Parameter(
            torch.full((max_visits, num_latent_stages, rank), 0.35 / math.sqrt(rank))
        )
        self.D_o = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(rank)))

    def _binary_element_count(self) -> int:
        return self.B_i.numel() + self.B_o.numel() + sum(p.numel() for p in self.B_lat)

    def _fp_scale_element_count(self) -> int:
        return (
            self.D_i.numel()
            + self.D_lat.numel()
            + self.D_o.numel()
            + self.neg_slope.numel()
            + self.pos_slope.numel()
        )

    def _act(self, z: torch.Tensor, v: int, k: int) -> torch.Tensor:
        return torch.where(z >= 0, self.pos_slope[v, k] * z, self.neg_slope[v, k] * z)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        z = F.linear(x * self.D_i, binarize_ste(self.B_i))
        for k in range(self.num_latent_stages):
            z = z + F.linear(self._act(z, v, k), binarize_ste(self.B_lat[k])) * self.D_lat[v, k]
        return F.linear(self._act(z, v, self.num_latent_stages), binarize_ste(self.B_o)) * self.D_o


class ResLatentLeakyLinear(OperatorBase):
    """Baseline control 1a: fixed two-slope LeakyReLU matching PhiQ init slopes
    (neg = 0.35/0.65 = 0.5385, pos = 0.65/0.35 = 1.8571) with zero learned
    activation parameters. Tests whether PhiQ's win comes purely from init slopes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_latent_stages: int = 2,
        neg_slope: float = 0.35 / 0.65,
        pos_slope: float = 0.65 / 0.35,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.rank = rank
        self.num_latent_stages = num_latent_stages
        self.neg_slope = neg_slope
        self.pos_slope = pos_slope
        self.B_i = nn.Parameter(torch.randn(rank, in_features))
        self.B_o = nn.Parameter(torch.randn(out_features, rank))
        self.B_lat = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, rank)) for _ in range(num_latent_stages)]
        )
        self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
        self.D_lat = nn.Parameter(
            torch.full((max_visits, num_latent_stages, rank), 0.35 / math.sqrt(rank))
        )
        self.D_o = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(rank)))

    def _binary_element_count(self) -> int:
        return self.B_i.numel() + self.B_o.numel() + sum(p.numel() for p in self.B_lat)

    def _fp_scale_element_count(self) -> int:
        return self.D_i.numel() + self.D_lat.numel() + self.D_o.numel()

    def _act(self, z: torch.Tensor) -> torch.Tensor:
        return torch.where(z >= 0, self.pos_slope * z, self.neg_slope * z)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        z = F.linear(x * self.D_i, binarize_ste(self.B_i))
        for k in range(self.num_latent_stages):
            z = z + F.linear(self._act(z), binarize_ste(self.B_lat[k])) * self.D_lat[v, k]
        return F.linear(self._act(z), binarize_ste(self.B_o)) * self.D_o


class ResLatentSmoothPReLULinear(OperatorBase):
    """Baseline control 1c (fair centered per-channel version): smooth two-slope
    softplus activation matching PhiQ's C^inf bend, asymptotic slopes, AND s=0
    offset, with per-channel learnable (neg_slope, pos_slope, log_k, bias):
        f(s) = b * s + (a - b) * (-softplus(-k * s) / k)
        y(s) = (f(s) - f(0)) + bias
    As s -> +inf: slope -> b.  As s -> -inf: slope -> a.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_latent_stages: int = 2,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.rank = rank
        self.num_latent_stages = num_latent_stages
        self.B_i = nn.Parameter(torch.randn(rank, in_features))
        self.B_o = nn.Parameter(torch.randn(out_features, rank))
        self.B_lat = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, rank)) for _ in range(num_latent_stages)]
        )
        self.neg_slope = nn.Parameter(torch.full((max_visits, num_latent_stages + 1, rank), 0.35 / 0.65))
        self.pos_slope = nn.Parameter(torch.full((max_visits, num_latent_stages + 1, rank), 0.65 / 0.35))
        # Per-channel learnable log-sharpness k > 0 + centered bias initialized to match PhiQ(0) ~ 0.318
        self.log_k = nn.Parameter(torch.zeros(max_visits, num_latent_stages + 1, rank))
        self.bias = nn.Parameter(torch.full((max_visits, num_latent_stages + 1, rank), 0.318))
        self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
        self.D_lat = nn.Parameter(
            torch.full((max_visits, num_latent_stages, rank), 0.35 / math.sqrt(rank))
        )
        self.D_o = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(rank)))

    def _binary_element_count(self) -> int:
        return self.B_i.numel() + self.B_o.numel() + sum(p.numel() for p in self.B_lat)

    def _fp_scale_element_count(self) -> int:
        return (
            self.D_i.numel()
            + self.D_lat.numel()
            + self.D_o.numel()
            + self.neg_slope.numel()
            + self.pos_slope.numel()
            + self.log_k.numel()
            + self.bias.numel()
        )

    def _act(self, z: torch.Tensor, v: int, k_idx: int) -> torch.Tensor:
        a = self.neg_slope[v, k_idx]
        b = self.pos_slope[v, k_idx]
        kappa = self.log_k[v, k_idx].exp().clamp(min=0.1, max=20.0)
        # Centered at z = 0: f(0) = -(a - b) * ln(2) / kappa
        raw = b * z + (a - b) * (-F.softplus(-kappa * z) / kappa)
        f0 = (a - b) * (-math.log(2.0) / kappa)
        return (raw - f0) + self.bias[v, k_idx]

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        z = F.linear(x * self.D_i, binarize_ste(self.B_i))
        for k in range(self.num_latent_stages):
            z = z + F.linear(self._act(z, v, k), binarize_ste(self.B_lat[k])) * self.D_lat[v, k]
        return F.linear(self._act(z, v, self.num_latent_stages), binarize_ste(self.B_o)) * self.D_o


class PhiQBinaryLinear(OperatorBase):
    """Nested nonlinear binary operator using Construction A rank transitions.

    Computes:
        z_0 = D_0(v) * B_i (D_i * x)            in Phi_{q_0}-space (= R^r)
        z_j = z_{j-1} + D_j(v) * B_j( h_{q_{j-1} -> q_j}(z_{j-1}) )
        y   = D_o * B_o( h_{q_K -> q_out}(z_K) )

    `transition_mode`:
      - "learned": per-channel learnable (q_in, q_out) via Halley solver
      - "frozen":  frozen q_in=0.65, q_out=0.35 via Halley solver (Baseline control 2a)
      - "lut":     frozen 1025-pt L1-cached GPU lookup table for h_{0.65->0.35} (Baseline control 2b)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_latent_stages: int = 2,
        per_channel_rank: bool = True,
        max_visits: int = 1,
        transition_mode: str = "learned",
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.rank = rank
        self.num_latent_stages = num_latent_stages
        self.transition_mode = transition_mode
        self.B_i = nn.Parameter(torch.randn(rank, in_features))
        self.B_o = nn.Parameter(torch.randn(out_features, rank))
        self.B_lat = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, rank)) for _ in range(num_latent_stages)]
        )
        if transition_mode == "lut":
            # Shared frozen LUT across stages (4 KB buffer, 0 learned params)
            self.shared_lut = PhiQLUTTransition(q_in=0.65, q_out=0.35)
            self.transitions = None
        else:
            self.shared_lut = None
            self.transitions = nn.ModuleList(
                [
                    PhiQRankTransition(
                        rank,
                        init_q_in=0.65,
                        init_q_out=0.35,
                        per_channel=per_channel_rank,
                        max_visits=max_visits,
                        frozen=(transition_mode == "frozen"),
                    )
                    for _ in range(num_latent_stages + 1)
                ]
            )

        self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
        self.D_lat = nn.Parameter(
            torch.full((max_visits, num_latent_stages, rank), 0.35 / math.sqrt(rank))
        )
        self.D_o = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(rank)))

    def _binary_element_count(self) -> int:
        return self.B_i.numel() + self.B_o.numel() + sum(p.numel() for p in self.B_lat)

    def _fp_scale_element_count(self) -> int:
        trans_params = sum(p.numel() for p in self.transitions.parameters()) if self.transitions is not None else 0
        return self.D_i.numel() + self.D_lat.numel() + self.D_o.numel() + trans_params

    def _apply_trans(self, z: torch.Tensor, k: int, v: int) -> torch.Tensor:
        if self.shared_lut is not None:
            return self.shared_lut(z, visit_idx=v)
        return self.transitions[k](z, visit_idx=v)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        dt = _target_compute_dtype(x)
        # Keep latent residual stream z in FP32 (matching Round 6 precision!) while
        # emitting binary weights directly in compute dtype (BF16) via fused Triton.
        z = F.linear(x * self.D_i, binarize_ste(self.B_i, out_dtype=dt))
        for k in range(self.num_latent_stages):
            z_act = self._apply_trans(z, k, v)
            z = z + F.linear(z_act, binarize_ste(self.B_lat[k], out_dtype=dt)) * self.D_lat[v, k]
        z_out = self._apply_trans(z, self.num_latent_stages, v)
        return F.linear(z_out, binarize_ste(self.B_o, out_dtype=dt)) * self.D_o


class KronPhiQBinaryLinear(OperatorBase):
    """Full-Rank Structured + Nonlinear Construction A Recursive Operator.

    Combines:
      1. 2-layer permuted binary Kronecker (`Kron2L`, ~0.07 BPW) providing
         full-rank mixing across all input/output coordinates (fixing the flat
         tail that pure low-rank binary projections miss).
      2. `PhiQ_LUT` binary operator (~0.43 BPW) providing nonlinear Construction A
         feature transformations.
      3. Learned visit-modulated cross-composition coefficient `lam(v)`:
            y = y_kron + y_phiq + lam(v) * PhiQ_LUT(y_kron) * y_phiq
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        kron_terms: int = 8,
        num_latent_stages: int = 2,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.kron = KroneckerBinaryLinear(
            in_features, out_features, num_terms=kron_terms, num_layers=2, max_visits=max_visits
        )
        self.phiq = PhiQBinaryLinear(
            in_features,
            out_features,
            rank=rank,
            num_latent_stages=num_latent_stages,
            max_visits=max_visits,
            transition_mode="lut",
        )
        # Small initial cross-interaction weight (visit-conditioned)
        self.lam = nn.Parameter(torch.full((max_visits, 1), 0.05))

    def _binary_element_count(self) -> int:
        return self.kron._binary_element_count() + self.phiq._binary_element_count()

    def _fp_scale_element_count(self) -> int:
        return self.kron._fp_scale_element_count() + self.phiq._fp_scale_element_count() + self.lam.numel()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        yk = self.kron(x, visit_idx=v)
        yp = self.phiq(x, visit_idx=v)
        # Cheap O(d_out) learned nonlinear composition between full-rank Kron & PhiQ core
        return yk + yp + self.lam[v] * (self.phiq.shared_lut(yk) * yp)


class SharedPrimitiveBankLinear(OperatorBase):
    """Batched Shared-Primitive Recursive Operator Graph (§1.6 & §4).

    Maintains a bank of `n_primitives` binary latent primitives (each of rank
    `prim_rank`, with a batched Construction A `PhiQ_LUT` latent transformation),
    plus a shared full-rank `Kron2L` bulk.

    A token-level router dynamically selects/weights which primitives compose
    the effective transformation for each token:
        y(x) = Kron2L(x) + sum_{p=1}^P w_p(x) * U_p( PhiQ_LUT( B_lat_p( PhiQ_LUT(V_p x) ) ) )

    Executed in 3 fully batched GPU matmuls (ZERO Python loops over primitives!),
    giving 100% token coverage on the binary bank (zero MoE cold-start) and
    high throughput on GPU.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_primitives: int = 8,
        top_k: int = 4,
        prim_rank: int = 16,
        kron_terms: int = 8,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.n_primitives = n_primitives
        self.top_k = min(top_k, n_primitives)
        self.prim_rank = prim_rank
        total_r = n_primitives * prim_rank

        # Packed binary bank: all P primitives concatenated for single-GEMM GPU execution
        self.B_i = nn.Parameter(torch.randn(total_r, in_features))
        self.B_lat = nn.Parameter(torch.randn(n_primitives, prim_rank, prim_rank))
        self.B_o = nn.Parameter(torch.randn(out_features, total_r))
        self.lut = PhiQLUTTransition(q_in=0.65, q_out=0.35)

        self.D_i = nn.Parameter(torch.full((in_features,), 1.0 / math.sqrt(in_features)))
        self.D_lat = nn.Parameter(torch.full((max_visits, n_primitives, prim_rank), 0.35 / math.sqrt(prim_rank)))
        self.D_o = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(self.top_k * prim_rank)))

        # Full-rank Kronecker bulk runs in parallel (~0.07 BPW)
        self.kron = (
            KroneckerBinaryLinear(
                in_features, out_features, num_terms=kron_terms, num_layers=2, max_visits=max_visits
            )
            if kron_terms > 0
            else None
        )

        # Lightweight primitive-composition router
        self.router = nn.Linear(in_features, n_primitives, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_max_load: Optional[torch.Tensor] = None

    def _binary_element_count(self) -> int:
        k_bits = self.kron._binary_element_count() if self.kron is not None else 0
        return self.B_i.numel() + self.B_lat.numel() + self.B_o.numel() + k_bits

    def _fp_scale_element_count(self) -> int:
        k_sc = self.kron._fp_scale_element_count() if self.kron is not None else 0
        return (
            self.D_i.numel()
            + self.D_lat.numel()
            + self.D_o.numel()
            + self.router.weight.numel()
            + k_sc
        )

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        lead = x.shape[:-1]
        P, R = self.n_primitives, self.prim_rank

        # 1. Per-token primitive composition weights (Top-k out of P, strictly batched!)
        r_logits = self.router(x)  # [..., P]
        probs = F.softmax(r_logits.float(), dim=-1)  # [..., P]
        if self.top_k < P:
            top_v, top_i = torch.topk(probs, k=self.top_k, dim=-1)
            top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            weights = torch.zeros_like(probs).scatter_(-1, top_i, top_v)
            # Load-balancing aux loss across all tokens
            flat_hits = F.one_hot(top_i, num_classes=P).float().reshape(-1, self.top_k, P)
            f_p = flat_hits.sum(dim=(0, 1)) / float(flat_hits.shape[0] * self.top_k)
            P_p = probs.reshape(-1, P).mean(dim=0)
            self.last_aux_loss = (0.005 * P) * (f_p * P_p).sum()
            self.last_max_load = f_p.detach().max()
        else:
            weights = probs
            self.last_aux_loss = None
            self.last_max_load = probs.reshape(-1, P).mean(dim=0).max().detach()

        # 2. Single batched input projection across all P primitives
        dt = _target_compute_dtype(x)
        z = F.linear(x * self.D_i, binarize_ste(self.B_i, out_dtype=dt)).reshape(*lead, P, R)
        # 3. Batched Construction A PhiQ_LUT latent stage across all P primitives in parallel!
        z_act = self.lut(z)  # [..., P, R]
        B_lat_b = binarize_ste(self.B_lat, out_dtype=dt)  # [P, R, R]
        z_lat = torch.einsum("...pr,pqr->...pq", z_act, B_lat_b)
        z = z + z_lat * self.D_lat[v]
        z_out = self.lut(z)

        # 4. Dynamic per-token weighted composition + single batched output projection
        # Scale by sqrt(top_k) so output variance stays O(1) regardless of P
        z_weighted = (z_out * (weights.to(z_out.dtype) * math.sqrt(self.top_k)).unsqueeze(-1)).reshape(*lead, P * R)
        y = F.linear(z_weighted, binarize_ste(self.B_o, out_dtype=dt)) * self.D_o

        if self.kron is not None:
            y = y + self.kron(x, visit_idx=v)
        return y


class TernaryBitNetLinear(OperatorBase):
    """Standard BitNet b1.58 AbsMean ternary linear layer (reviewer baseline).

    Quantizes full-rank weights W to {-1, 0, +1} via:
        gamma = mean(|W|)
        W_q   = round(clip(W / gamma, -1, 1)) * gamma
    with Straight-Through Estimator (STE) and RMS-normalized input scaling.
    Exact information-theoretic weight cost: log2(3) ~= 1.58496 bits/weight
    plus 1 FP16 scale scalar per matrix.

    When `max_visits > 1` (looped/dynamic routing), maintains per-visit input &
    output diagonal scales `[max_visits, features]` so shared ternary weights
    can specialize across loop passes while keeping `max_visits == 1` bit- and
    state_dict-identical to prior static checkpoints.
    """

    def __init__(self, in_features: int, out_features: int, max_visits: int = 1) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.B_ternary = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.B_ternary, a=math.sqrt(5))
        if max_visits > 1:
            self.in_scale = nn.Parameter(torch.ones(max_visits, in_features))
            self.out_scale = nn.Parameter(torch.ones(max_visits, out_features))
        else:
            self.in_scale = nn.Parameter(torch.ones(in_features))
            self.out_scale = None

    def _binary_element_count(self) -> int:
        # Information-theoretic ternary entropy log2(3) ~= 1.5849625 bits/weight
        return int(round(self.B_ternary.numel() * math.log2(3.0)))

    def _fp_scale_element_count(self) -> int:
        out_cnt = self.out_scale.numel() if self.out_scale is not None else 0
        return self.in_scale.numel() + out_cnt + 1  # per-channel norm scales + matrix gamma

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        dt = _target_compute_dtype(x)
        # SubLN-style RMS normalization on input (standard BitNet b1.58 stability)
        if self.max_visits > 1:
            v = min(visit_idx, self.max_visits - 1)
            in_s = self.in_scale[v]
        else:
            v = 0
            in_s = self.in_scale
        x_norm = F.rms_norm(x, (self.in_features,)) * in_s
        w = self.B_ternary
        gamma = w.detach().abs().mean().clamp(min=1e-6)
        w_scaled = w / gamma
        w_q = w_scaled.round().clamp(-1.0, 1.0)
        w_ste = (w_scaled + (w_q - w_scaled).detach()) * gamma
        y = F.linear(x_norm.to(dt), w_ste.to(dt))
        if self.out_scale is not None:
            y = y * self.out_scale[v].to(y.dtype)
        return y


class PhiQLoRALinear(OperatorBase):
    """Sub-bit Construction A PhiQ_LUT core + continuous FP16 LoRA residual.

    Combines a compact sub-bit PhiQ_LUT binary operator (~0.75 BPW) with a
    low-rank continuous FP16 residual branch (lora_B @ lora_A) to eliminate
    STE sign-flip jitter at long training horizons while staying byte-matched
    to BitNet b1.58 / higher-BPW PhiQ_LUT.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        lora_rank: int = 16,
        num_latent_stages: int = 2,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.phiq = PhiQBinaryLinear(
            in_features,
            out_features,
            rank=rank,
            num_latent_stages=num_latent_stages,
            max_visits=max_visits,
            transition_mode="lut",
        )
        self.lora_rank = lora_rank
        self.lora_A = nn.Parameter(torch.empty(lora_rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, lora_rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_scale = 1.0 / math.sqrt(max(lora_rank, 1))

    def _binary_element_count(self) -> int:
        return self.phiq._binary_element_count()

    def _fp_scale_element_count(self) -> int:
        return self.phiq._fp_scale_element_count() + self.lora_A.numel() + self.lora_B.numel()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        dt = _target_compute_dtype(x)
        y_bin = self.phiq(x, visit_idx=visit_idx)
        x_c = x.to(dt) if x.dtype != dt else x
        y_lora = F.linear(F.linear(x_c, self.lora_A.to(dt)), self.lora_B.to(dt)) * self.lora_scale
        return y_bin + y_lora


def _pick_monarch_blocks(dim: int, target: int = 32, pow2_only: bool = False) -> int:
    """Pick the divisor of `dim` closest to `target` (optionally a power of 2)."""
    divs = [d for d in range(2, dim) if dim % d == 0 and (not pow2_only or (d & (d - 1)) == 0)]
    if not divs:
        raise ValueError(f"No valid Monarch block count dividing dim={dim} (pow2_only={pow2_only})")
    return min(divs, key=lambda d: (abs(d - target), -d))


def _sylvester_hadamard(n: int) -> torch.Tensor:
    """Exact orthonormal Sylvester-Hadamard matrix of size n x n (n must be power of 2)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester-Hadamard requires power-of-2 size, got {n}")
    H = torch.ones((1, 1), dtype=torch.float32)
    while H.shape[0] < n:
        top = torch.cat([H, H], dim=1)
        bot = torch.cat([H, -H], dim=1)
        H = torch.cat([top, bot], dim=0)
    return H / math.sqrt(float(n))


class MonarchAlgebraicLinear(OperatorBase):
    """Full-Rank Algebraic Monarch Matrix-Product Operator (+ optional Hadamard & Construction A Phi_q).

    Implements the full-rank block-diagonal matrix product:
        z = Pi(R x)                                   # [b_out, N, b_in], intermediate width = b_in * b_out >= min(in, out)
        if use_hadamard: z = z @ H_{b_in}^T           # 0-bit exact orthonormal Sylvester-Hadamard block mixing
        if use_phiq:     z = z + alpha * (PhiQ(z)-h0) # 0-param fused-Triton Construction A algebraic nonlinearity
        y = L z                                       # [b_out, N, m_b] -> [..., out_features]

    Unlike low-rank factorizations (rank <= r << d), Monarch products are 100% FULL RANK
    with O(d * sqrt(d)) parameters, run as 2 batched Tensor Core `bmm` GEMMs (CUDA-Graph safe),
    and support either continuous BF16 (zero STE quantization noise!) or AbsMean ternary factors.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        target_blocks: int = 32,
        use_phiq: bool = False,
        use_hadamard: bool = False,
        ternary: bool = False,
        num_terms: int = 1,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features, max_visits=max_visits)
        self.b_in = _pick_monarch_blocks(in_features, target=target_blocks, pow2_only=use_hadamard)
        self.b_out = _pick_monarch_blocks(out_features, target=target_blocks, pow2_only=False)
        self.n_b = in_features // self.b_in
        self.m_b = out_features // self.b_out
        self.use_phiq = use_phiq
        self.use_hadamard = use_hadamard
        self.ternary = ternary
        self.num_terms = num_terms

        # Factor 1: [T, b_in, n_b, b_out], Factor 2: [T, b_out, b_in, m_b]
        # Matched to nn.Linear output variance (1/3 * var(x)) across num_terms
        self.R = nn.Parameter(torch.empty(num_terms, self.b_in, self.n_b, self.b_out))
        self.L = nn.Parameter(torch.empty(num_terms, self.b_out, self.b_in, self.m_b))
        nn.init.normal_(self.R, std=1.0 / math.sqrt(float(self.n_b)))
        nn.init.normal_(self.L, std=1.0 / math.sqrt(float(3.0 * self.b_in * num_terms)))

        if use_hadamard:
            self.register_buffer("H", _sylvester_hadamard(self.b_in))
        else:
            self.H = None

        if use_phiq:
            self.phiq = PhiQLUTTransition(q_in=0.65, q_out=0.35)
            # Precompute exact h(0) so residual starts centered at 0
            with torch.no_grad():
                h0 = float(self.phiq(torch.zeros(1)).item())
            self.phiq_zero = h0
            self.phi_alpha = nn.Parameter(torch.full((num_terms,), 0.5))
        else:
            self.phiq = None
            self.phiq_zero = 0.0
            self.phi_alpha = None

        if ternary:
            self.in_scale = nn.Parameter(torch.ones(in_features))
        else:
            self.in_scale = None

    def _binary_element_count(self) -> int:
        if self.ternary:
            return int(round((self.R.numel() + self.L.numel()) * math.log2(3.0)))
        return 0

    def _fp_scale_element_count(self) -> int:
        extra = self.phi_alpha.numel() if self.phi_alpha is not None else 0
        if self.ternary:
            return self.in_scale.numel() + 2 * self.num_terms + extra
        return self.R.numel() + self.L.numel() + extra

    @staticmethod
    def _absmean_ternary_ste(w: torch.Tensor) -> torch.Tensor:
        gamma = w.detach().abs().mean().clamp(min=1e-6)
        w_s = w / gamma
        w_q = w_s.round().clamp(-1.0, 1.0)
        return (w_s + (w_q - w_s).detach()) * gamma

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        dt = _target_compute_dtype(x)
        orig_shape = x.shape
        if self.ternary:
            x = F.rms_norm(x, (self.in_features,)) * self.in_scale
        x_c = x.to(dt) if x.dtype != dt else x
        N = x_c.numel() // self.in_features
        # [N, b_in, n_b] -> [b_in, N, n_b]
        x_r = x_c.reshape(N, self.b_in, self.n_b).transpose(0, 1)

        H_c = self.H.to(dt) if self.H is not None else None
        out_acc = None
        for t in range(self.num_terms):
            Rt = self._absmean_ternary_ste(self.R[t]).to(dt) if self.ternary else self.R[t].to(dt)
            Lt = self._absmean_ternary_ste(self.L[t]).to(dt) if self.ternary else self.L[t].to(dt)
            # 1. Right block-diagonal factor: [b_in, N, n_b] @ [b_in, n_b, b_out] -> [b_in, N, b_out]
            z = torch.bmm(x_r, Rt)
            # 2. Exact Monarch permutation Pi: [b_in, N, b_out] -> [b_out, N, b_in]
            z = z.transpose(0, 2)
            # 3. Optional 0-bit exact orthonormal Sylvester-Hadamard block mixing
            if H_c is not None:
                z = F.linear(z, H_c)
            # 4. Optional 0-param fused-Triton Construction A Phi_q algebraic composition
            if self.phiq is not None:
                z_phi = self.phiq(z) - self.phiq_zero
                z = z + self.phi_alpha[t].to(dt) * z_phi
            # 5. Left block-diagonal factor: [b_out, N, b_in] @ [b_out, b_in, m_b] -> [b_out, N, m_b]
            y_t = torch.bmm(z, Lt)
            out_acc = y_t if out_acc is None else (out_acc + y_t)

        # [b_out, N, m_b] -> [N, b_out, m_b] -> [..., out_features]
        return out_acc.transpose(0, 1).reshape(*orig_shape[:-1], self.out_features)
