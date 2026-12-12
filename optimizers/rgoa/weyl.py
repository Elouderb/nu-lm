"""Compact Finite Weyl Operator Dictionaries & Controls for RGOA/GAMD (Section 2.2).

Implements exact finite Heisenberg-Weyl operators on N-dim complex vectors:
    P e_j = e_{(j+1) mod N},   D e_j = omega^j e_j,   omega = exp(2*pi*i / N)
    W_{a,b} = P^a D^b,         W_{a,b} W_{c,d} = omega^{b*c} W_{a+c, b+d}
Realified in split [Re(0..N-1), Im(0..N-1)] layout of dimension `block_size = 2*N`
(matching `ron/heisenberg.py`'s exact convention!).

Also provides matched-K control bases for Stage 2 H1 ablations:
  - `kind="weyl"`      : Implicit O(K*d) realified finite Weyl dictionary
  - `kind="diagonal"`  : Orthogonal diagonal sign/Walsh-style controls (+/-1 diagonals, ||W_j||_2 = 1)
  - `kind="rand_perm"` : Fixed random signed permutation matrices (||W_j||_2 = 1)

Preconditioner construction:
    A(c) = I + sum_j c_j W_j,    ||c||_1 <= delta < 1
    B(c) = (A(c)^T A(c) + eps * I) / (1 + eps)
Guaranteed SPD with exact spectral bounds:
    b_min = ((1 - delta)^2 + eps) / (1 + eps) <= eig(B(c)) <= ((1 + delta)^2 + eps) / (1 + eps) = b_max.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch


def spectral_bounds(delta: float, eps: float = 1e-4) -> Tuple[float, float]:
    """Exact guaranteed eigenvalue bounds [b_min, b_max] for B(c) when ||c||_1 <= delta < 1."""
    if not (0.0 <= delta < 1.0):
        raise ValueError(f"delta must satisfy 0 <= delta < 1, got {delta}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    b_min = ((1.0 - delta) ** 2 + eps) / (1.0 + eps)
    b_max = ((1.0 + delta) ** 2 + eps) / (1.0 + eps)
    return b_min, b_max


def project_l1_ball(c: torch.Tensor, delta: float) -> torch.Tensor:
    """Exact Euclidean projection onto the L1 ball {v : ||v||_1 <= delta} (Duchi et al. 2008).

    Supports 1D [K] or batched [..., K] tensors in float32/float64.
    """
    if delta <= 0.0:
        return torch.zeros_like(c)
    orig_shape = c.shape
    c_flat = c.reshape(-1, orig_shape[-1])
    abs_c = c_flat.abs()
    l1 = abs_c.sum(dim=-1, keepdim=True)
    need_proj = l1 > delta
    if not bool(need_proj.any()):
        return c

    u, _ = torch.sort(abs_c, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - delta
    ind = torch.arange(1, orig_shape[-1] + 1, device=c.device, dtype=c.dtype).unsqueeze(0)
    cond = u - cssv / ind > 0
    # Last index where cond is True (always >= 0 when l1 > delta)
    rho = cond.to(torch.int64).sum(dim=-1, keepdim=True).clamp(min=1) - 1
    theta = cssv.gather(-1, rho) / (rho.to(c.dtype) + 1.0)
    proj = torch.sign(c_flat) * (abs_c - theta).clamp(min=0.0)
    out = torch.where(need_proj, proj, c_flat)
    return out.reshape(orig_shape)


def _symmetric_signature_weyl(N: int, a: int, b: int) -> Tuple[torch.Tensor, float]:
    """Compute exact realified symmetric part S = W + W^T of W_{a,b} for deduplication."""
    j = torch.arange(N, dtype=torch.float64)
    ang = 2.0 * math.pi * (b % N) * j / N
    c_vec = torch.cos(ang)
    s_vec = torch.sin(ang)
    B = torch.zeros(N, N, dtype=torch.float64)
    C = torch.zeros(N, N, dtype=torch.float64)
    for col in range(N):
        row = (col + a) % N
        B[row, col] = c_vec[col]
        C[row, col] = s_vec[col]
    W = torch.cat((torch.cat((B, -C), dim=1), torch.cat((C, B), dim=1)), dim=0)
    sym = W + W.T
    norm = float(torch.linalg.norm(sym).item())
    return sym, norm


def default_rgoa_weyl_pairs(N: int, K: int, include_identity: bool = True) -> List[Tuple[int, int]]:
    """Select K Weyl pairs (a, b) with pairwise linearly-independent nonzero symmetric parts W+W^T.

    Prioritizes:
      1. Identity (0, 0) if `include_identity=True` (controls isotropic step scaling)
      2. Pure phase diagonals (0, b) for b = 1 .. N//2 (diagonal frequency/cosine modes!)
      3. Pure shifts (a, 0) for a = 1 .. N//2 (local & multi-scale off-diagonal coupling!)
      4. Mixed shift-phase (a, b) covering the remaining slots cleanly without conjugate duplicates.
    """
    candidates: List[Tuple[int, int]] = []
    if include_identity:
        candidates.append((0, 0))
    # Pure phases (diagonal blocks in realification; b and N-b have identical cos(2*pi*b*j/N) symmetric part!)
    for b in range(1, N // 2 + 1):
        candidates.append((0, b))
    # Pure shifts (a and N-a have identical X^a + X^{-a} symmetric part!)
    for a in range(1, N // 2 + 1):
        candidates.append((a, 0))
    # Mixed shift-phase pairs
    for a in range(1, N):
        for b in range(1, N):
            candidates.append((a, b))

    selected: List[Tuple[int, int]] = []
    sym_vecs: List[torch.Tensor] = []
    for a, b in candidates:
        if len(selected) >= K:
            break
        sym, norm = _symmetric_signature_weyl(N, a, b)
        if norm < 1e-10:
            continue
        v = sym.reshape(-1) / norm
        # Check collinearity against already-selected symmetric parts
        is_dup = False
        for prev in sym_vecs:
            if abs(float(torch.dot(v, prev).item())) > 1.0 - 1e-8:
                is_dup = True
                break
        if not is_dup:
            selected.append((a % N, b % N))
            sym_vecs.append(v)

    if len(selected) < K:
        raise ValueError(
            f"Could only find {len(selected)} unique nonzero-symmetric Weyl pairs for N={N} (requested K={K})"
        )
    return selected


@dataclass
class OperatorBasisSpec:
    """Immutable specification for a K-term orthogonal operator dictionary on blocks of size `block_size`."""

    kind: str  # "weyl" | "diagonal" | "rand_perm"
    block_size: int
    K: int
    # For kind == "weyl":
    pairs: Optional[Tuple[Tuple[int, int], ...]] = None
    cos_table: Optional[torch.Tensor] = None  # [K, N]
    sin_table: Optional[torch.Tensor] = None  # [K, N]
    # For kind == "diagonal":
    diag_signs: Optional[torch.Tensor] = None  # [K, block_size] in {-1, +1}
    # For kind == "rand_perm":
    perm_idx: Optional[torch.Tensor] = None      # [K, block_size] forward: out[r] = sign[r] * x[perm[r]]
    perm_inv_idx: Optional[torch.Tensor] = None  # [K, block_size] adjoint
    perm_signs: Optional[torch.Tensor] = None    # [K, block_size]
    perm_inv_signs: Optional[torch.Tensor] = None  # [K, block_size]
    # Precomputed active indices with nonzero, non-duplicate symmetric parts Q_j = W_j + W_j^T
    active_sym_indices: Tuple[int, ...] = ()
    # Optional compact [K, blk, blk] fast-path cache for small blocks (blk <= 128); exact match to implicit!
    dense_W: Optional[torch.Tensor] = None
    dense_Q_act: Optional[torch.Tensor] = None  # [K_act, blk, blk] = (W + W^T)

    def to(self, device: torch.device, dtype: torch.dtype = torch.float64) -> "OperatorBasisSpec":
        return OperatorBasisSpec(
            kind=self.kind,
            block_size=self.block_size,
            K=self.K,
            pairs=self.pairs,
            cos_table=None if self.cos_table is None else self.cos_table.to(device=device, dtype=dtype),
            sin_table=None if self.sin_table is None else self.sin_table.to(device=device, dtype=dtype),
            diag_signs=None if self.diag_signs is None else self.diag_signs.to(device=device, dtype=dtype),
            perm_idx=None if self.perm_idx is None else self.perm_idx.to(device=device),
            perm_inv_idx=None if self.perm_inv_idx is None else self.perm_inv_idx.to(device=device),
            perm_signs=None if self.perm_signs is None else self.perm_signs.to(device=device, dtype=dtype),
            perm_inv_signs=None if self.perm_inv_signs is None else self.perm_inv_signs.to(device=device, dtype=dtype),
            active_sym_indices=self.active_sym_indices,
            dense_W=None if self.dense_W is None else self.dense_W.to(device=device, dtype=dtype),
            dense_Q_act=None if self.dense_Q_act is None else self.dense_Q_act.to(device=device, dtype=dtype),
        )


def _compute_active_sym_indices(spec: OperatorBasisSpec) -> Tuple[Tuple[int, ...], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Identify basis indices with nonzero, pairwise-non-collinear symmetric parts W_j + W_j^T."""
    blk = spec.block_size
    eye = torch.eye(blk, dtype=torch.float64)
    active: List[int] = []
    vecs: List[torch.Tensor] = []
    W_all: List[torch.Tensor] = []
    Q_act: List[torch.Tensor] = []
    for j in range(spec.K):
        W_j = apply_basis_single(eye, j, spec, adjoint=False).T
        if blk <= 128:
            W_all.append(W_j)
        sym = W_j + W_j.T
        nrm = float(torch.linalg.norm(sym).item())
        if nrm < 1e-10:
            continue
        v = sym.reshape(-1) / nrm
        dup = any(abs(float(torch.dot(v, prev).item())) > 1.0 - 1e-8 for prev in vecs)
        if not dup:
            active.append(j)
            vecs.append(v)
            if blk <= 128:
                Q_act.append(sym)
    dense_W = torch.stack(W_all, dim=0) if (blk <= 128 and len(W_all) == spec.K) else None
    dense_Q = torch.stack(Q_act, dim=0) if (blk <= 128 and len(Q_act) > 0) else None
    return tuple(active), dense_W, dense_Q


def build_operator_basis(
    block_size: int,
    K: int,
    kind: str = "weyl",
    include_identity: bool = True,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    seed: int = 42,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> OperatorBasisSpec:
    """Build an orthogonal K-term operator dictionary on real blocks of size `block_size`."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")

    if kind == "weyl":
        if block_size % 2 != 0:
            raise ValueError(f"Weyl realification requires even block_size, got {block_size}")
        N = block_size // 2
        sel = tuple(pairs) if pairs is not None else tuple(default_rgoa_weyl_pairs(N, K, include_identity=include_identity))
        K_eff = len(sel)
        j = torch.arange(N, dtype=torch.float64)
        cos_rows, sin_rows = [], []
        for _, b in sel:
            ang = 2.0 * math.pi * (b % N) * j / N
            cos_rows.append(torch.cos(ang))
            sin_rows.append(torch.sin(ang))
        spec = OperatorBasisSpec(
            kind="weyl",
            block_size=block_size,
            K=K_eff,
            pairs=sel,
            cos_table=torch.stack(cos_rows, dim=0),
            sin_table=torch.stack(sin_rows, dim=0),
        )
    elif kind == "diagonal":
        # Structured orthogonal diagonal +/-1 signs (Walsh/Rademacher + identity at index 0)
        gen = torch.Generator().manual_seed(seed)
        rows = []
        if include_identity:
            rows.append(torch.ones(block_size, dtype=torch.float64))
        idx_coord = torch.arange(block_size, dtype=torch.int64)
        # First fill structured Walsh-Hadamard frequency patterns (exact diagonal Fourier analog!)
        bit = 1
        while len(rows) < K and bit < block_size:
            sgn = torch.where(((idx_coord & bit) != 0), -1.0, 1.0).to(torch.float64)
            rows.append(sgn)
            bit <<= 1
        while len(rows) < K:
            sgn = (torch.randint(0, 2, (block_size,), generator=gen, dtype=torch.float64) * 2.0 - 1.0)
            rows.append(sgn)
        spec = OperatorBasisSpec(
            kind="diagonal",
            block_size=block_size,
            K=K,
            diag_signs=torch.stack(rows[:K], dim=0),
        )
    elif kind == "rand_perm":
        gen = torch.Generator().manual_seed(seed)
        p_list, pi_list, s_list, si_list = [], [], [], []
        if include_identity:
            id_p = torch.arange(block_size, dtype=torch.int64)
            id_s = torch.ones(block_size, dtype=torch.float64)
            p_list.append(id_p)
            pi_list.append(id_p.clone())
            s_list.append(id_s)
            si_list.append(id_s.clone())
        while len(p_list) < K:
            perm = torch.randperm(block_size, generator=gen)
            signs = torch.randint(0, 2, (block_size,), generator=gen, dtype=torch.float64) * 2.0 - 1.0
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(block_size, dtype=torch.int64)
            inv_signs = signs[inv_perm]
            p_list.append(perm)
            pi_list.append(inv_perm)
            s_list.append(signs)
            si_list.append(inv_signs)
        spec = OperatorBasisSpec(
            kind="rand_perm",
            block_size=block_size,
            K=K,
            perm_idx=torch.stack(p_list, dim=0),
            perm_inv_idx=torch.stack(pi_list, dim=0),
            perm_signs=torch.stack(s_list, dim=0),
            perm_inv_signs=torch.stack(si_list, dim=0),
        )
    else:
        raise ValueError(f"Unknown operator basis kind: {kind!r}")

    spec.active_sym_indices, spec.dense_W, spec.dense_Q_act = _compute_active_sym_indices(spec)
    if device is not None or dtype != torch.float64:
        spec = spec.to(device=device if device is not None else torch.device("cpu"), dtype=dtype)
    return spec


def _apply_single_blocks(x_blk: torch.Tensor, j: int, spec: OperatorBasisSpec, adjoint: bool = False) -> torch.Tensor:
    """Apply basis operator W_j (or W_j^T) to blocked tensor x_blk of shape [..., G, block_size]."""
    if spec.kind == "weyl":
        assert spec.pairs is not None and spec.cos_table is not None and spec.sin_table is not None
        N = spec.block_size // 2
        a, _ = spec.pairs[j]
        xr = x_blk[..., :N]
        xi = x_blk[..., N:]
        cv = spec.cos_table[j].to(device=x_blk.device, dtype=x_blk.dtype)
        sv = spec.sin_table[j].to(device=x_blk.device, dtype=x_blk.dtype)
        if not adjoint:
            # W_{a,b} = P^a D^b: multiply by (cos + i*sin), then circularly shift index by +a
            yr = xr * cv - xi * sv
            yi = xr * sv + xi * cv
            if a != 0:
                yr = torch.roll(yr, shifts=a, dims=-1)
                yi = torch.roll(yi, shifts=a, dims=-1)
        else:
            # W_{a,b}^dagger = D^{-b} P^{-a}: shift by -a first, then multiply by (cos - i*sin)
            if a != 0:
                xr = torch.roll(xr, shifts=-a, dims=-1)
                xi = torch.roll(xi, shifts=-a, dims=-1)
            yr = xr * cv + xi * sv
            yi = -xr * sv + xi * cv
        return torch.cat((yr, yi), dim=-1)

    if spec.kind == "diagonal":
        assert spec.diag_signs is not None
        # Diagonal real matrices are self-adjoint (W_j^T == W_j)
        s = spec.diag_signs[j].to(device=x_blk.device, dtype=x_blk.dtype)
        return x_blk * s

    if spec.kind == "rand_perm":
        assert spec.perm_idx is not None and spec.perm_inv_idx is not None
        assert spec.perm_signs is not None and spec.perm_inv_signs is not None
        if not adjoint:
            idx = spec.perm_idx[j].to(device=x_blk.device)
            sgn = spec.perm_signs[j].to(device=x_blk.device, dtype=x_blk.dtype)
        else:
            idx = spec.perm_inv_idx[j].to(device=x_blk.device)
            sgn = spec.perm_inv_signs[j].to(device=x_blk.device, dtype=x_blk.dtype)
        return x_blk.index_select(-1, idx) * sgn

    raise ValueError(f"Unknown spec kind: {spec.kind!r}")


def apply_basis_single(x: torch.Tensor, j: int, spec: OperatorBasisSpec, adjoint: bool = False) -> torch.Tensor:
    """Apply a single orthogonal basis operator W_j (or W_j^T) to vector x [..., d].

    Handles arbitrary dimension d cleanly: full blocks of size `block_size` use W_j,
    while any trailing remainder coordinates (d % block_size != 0) are mapped by zero
    for W_j (so A(c) = I + sum c_j W_j acts as exact identity on the tail, preserving
    the exact spectral bounds [b_min, b_max] for ALL d!).
    """
    d = x.shape[-1]
    blk = spec.block_size
    n_full = d // blk
    main_d = n_full * blk
    if main_d == d:
        x_blk = x.reshape(*x.shape[:-1], n_full, blk)
        return _apply_single_blocks(x_blk, j, spec, adjoint=adjoint).reshape_as(x)
    out = torch.zeros_like(x)
    if n_full > 0:
        x_blk = x[..., :main_d].reshape(*x.shape[:-1], n_full, blk)
        out[..., :main_d] = _apply_single_blocks(x_blk, j, spec, adjoint=adjoint).reshape(*x.shape[:-1], main_d)
    return out


def apply_weyl(
    x: torch.Tensor,
    c: torch.Tensor,
    spec: OperatorBasisSpec,
    adjoint: bool = False,
) -> torch.Tensor:
    """Implicit O(K*d) application of sum_{j=0}^{K-1} c_j W_j (or W_j^T when adjoint=True).

    Supports both:
      - shared coefficients `c` of shape `[K]` (applied to every full block)
      - per-block coefficients `c` of shape `[n_full, K]` (block b uses `c[b]`)

    Args:
        x: [..., d] vector(s)
        c: [K] or [n_full, K] coefficients
        spec: OperatorBasisSpec
        adjoint: if True, applies sum_j c_j W_j^T
    """
    if c.shape[-1] != spec.K:
        raise ValueError(f"Expected c last dim {spec.K}, got {c.shape[-1]}")
    if c.ndim not in (1, 2):
        raise ValueError(f"Expected c of shape [K] or [n_blocks, K], got {tuple(c.shape)}")
    d = x.shape[-1]
    blk = spec.block_size
    n_full = d // blk
    main_d = n_full * blk
    if n_full == 0:
        return torch.zeros_like(x)
    per_block = c.ndim == 2
    if per_block and c.shape[0] != n_full:
        raise ValueError(f"Per-block c has {c.shape[0]} blocks, expected n_full={n_full} for d={d}, blk={blk}")

    x_blk = x[..., :main_d].reshape(*x.shape[:-1], n_full, blk)
    c_cast = c.to(device=x.device, dtype=x.dtype)
    if spec.kind == "diagonal" and spec.diag_signs is not None:
        # O(K*blk) single vectorized diagonal contraction!
        # [K] @ [K, blk] -> [blk]  OR  [n_full, K] @ [K, blk] -> [n_full, blk]
        d_vec = torch.matmul(c_cast, spec.diag_signs.to(device=x.device, dtype=x.dtype))
        acc = x_blk * d_vec
    elif spec.dense_W is not None:
        # Batched contraction for blk <= 128 (bit-exact to implicit roll+phase!)
        W_all = spec.dense_W.to(device=x.device, dtype=x.dtype)  # [K, blk, blk]
        if not per_block:
            W_lin = torch.tensordot(c_cast, W_all, dims=([-1], [0]))  # [blk, blk]
            acc = torch.matmul(x_blk, W_lin if adjoint else W_lin.T)
        else:
            W_lin = torch.einsum("gk,krc->grc", c_cast, W_all)  # [n_full, blk, blk]
            if adjoint:
                acc = torch.einsum("...gr,grc->...gc", x_blk, W_lin)
            else:
                acc = torch.einsum("...gc,grc->...gr", x_blk, W_lin)
    else:
        acc = torch.zeros_like(x_blk)
        for j in range(spec.K):
            w_x = _apply_single_blocks(x_blk, j, spec, adjoint=adjoint)
            coeff = c_cast[:, j].unsqueeze(-1) if per_block else c_cast[j]
            acc = acc + coeff * w_x

    if main_d == d:
        return acc.reshape_as(x)
    out = torch.zeros_like(x)
    out[..., :main_d] = acc.reshape(*x.shape[:-1], main_d)
    return out


def apply_A(x: torch.Tensor, c: torch.Tensor, spec: OperatorBasisSpec, adjoint: bool = False) -> torch.Tensor:
    """Apply A(c) = I + sum_j c_j W_j (or A(c)^T = I + sum_j c_j W_j^T)."""
    return x + apply_weyl(x, c, spec, adjoint=adjoint)


def apply_B(
    x: torch.Tensor,
    c: torch.Tensor,
    spec: OperatorBasisSpec,
    eps: float = 1e-4,
    delta: Optional[float] = None,
) -> torch.Tensor:
    """Apply SPD preconditioner B(c) = (A(c)^T A(c) + eps * I) / (1 + eps) without materializing B."""
    c_use = project_l1_ball(c, delta) if delta is not None else c
    ax = apply_A(x, c_use, spec, adjoint=False)
    atax = apply_A(ax, c_use, spec, adjoint=True)
    return (atax + eps * x) / (1.0 + eps)


def dense_A_matrix(c: torch.Tensor, spec: OperatorBasisSpec, d: int) -> torch.Tensor:
    """Materialize dense [d, d] matrix A(c) (reference / testing only!)."""
    eye = torch.eye(d, device=c.device, dtype=c.dtype)
    # apply_A acts on rows as x @ A^T -> output rows are (A e_i)^T -> transpose gives A
    return apply_A(eye, c, spec, adjoint=False).T


def dense_B_matrix(
    c: torch.Tensor,
    spec: OperatorBasisSpec,
    d: int,
    eps: float = 1e-4,
    delta: Optional[float] = None,
) -> torch.Tensor:
    """Materialize dense [d, d] SPD matrix B(c) (reference / testing only!)."""
    c_use = project_l1_ball(c, delta) if delta is not None else c
    A = dense_A_matrix(c_use, spec, d)
    eye = torch.eye(d, device=c.device, dtype=c.dtype)
    return (A.T @ A + eps * eye) / (1.0 + eps)
