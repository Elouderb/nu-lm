"""RGOA v2 Multi-Tensor Batched Triton Kernels (2 Launches/Step for Entire Model!).

Two fused 1-pass Triton kernels eliminating Python per-tensor kernel dispatch AND adding
Two-Sided Kronecker Weyl Preconditioning (`B_left @ U @ B_right`) at ZERO extra HBM traffic:

  1. `_fused_rgoa_multitensor_flat_kernel`:
       Packs ALL non-Weyl flat tensors (norms, biases, small linears, sparse embeddings) into
       ONE single Triton launch using O(1) cached `(blk_tid, blk_off)` lookup tables!
  2. `_fused_rgoa_multitensor_weyl_2d_kernel`:
       Packs ALL 2D Weyl matrices (with `R % 32 == 0 and C % 32 == 0`) into ONE single Triton
       launch operating on `[32, 32]` register tiles:
         - Single coalesced HBM load of `p, g, v1, v2`
         - TRI-9 1-division Kingma-Ba rewrite + BF16-nearest `v1` + BF16-SR `v2` (`4.0 B/param`)
         - Two-Sided Kronecker SPD preconditioning `tl.dot(B_L, tl.dot(u, B_R))` in Ampere TF32
           Tensor Cores purely in registers (ZERO extra HBM reads/writes!)

Total kernel launches for an entire 250-tensor RON-v5 or Transformer model: **2 launches/step**!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON_V2 = True
except Exception:
    HAS_TRITON_V2 = False


if HAS_TRITON_V2:

    @triton.jit
    def _sr_bf16_v2(x_f32, rng_u):
        bits = x_f32.to(tl.uint32, bitcast=True)
        dither = (rng_u * 65536.0).to(tl.uint32) & 0xFFFF
        rounded_bits = (bits + dither) & 0xFFFF0000
        return rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

    @triton.jit
    def _fused_rgoa_multitensor_flat_kernel(
        p_ptrs_ptr,
        g_ptrs_ptr,
        v1_ptrs_ptr,
        v2_ptrs_ptr,
        sizes_ptr,
        wd_flags_ptr,
        blk_tid_ptr,
        blk_off_ptr,
        lr_eff,
        wd_mult_2d,
        b1,
        one_m_b1,
        b2,
        one_m_b2,
        eps_eff,
        rng_seed,
        NESTEROV: tl.constexpr,
        BF16_SR_STATE: tl.constexpr,
        P_IS_BF16: tl.constexpr,
        G_IS_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tid = tl.load(blk_tid_ptr + pid)
        base_off = tl.load(blk_off_ptr + pid)
        n_elem = tl.load(sizes_ptr + tid)
        has_wd = tl.load(wd_flags_ptr + tid)
        wd_m = tl.where(has_wd != 0, wd_mult_2d, 1.0)

        p_raw = tl.load(p_ptrs_ptr + tid)
        g_raw = tl.load(g_ptrs_ptr + tid)
        v1_raw = tl.load(v1_ptrs_ptr + tid)
        v2_raw = tl.load(v2_ptrs_ptr + tid)

        if P_IS_BF16:
            p_base = p_raw.to(tl.pointer_type(tl.bfloat16))
        else:
            p_base = p_raw.to(tl.pointer_type(tl.float32))
        if G_IS_BF16:
            g_base = g_raw.to(tl.pointer_type(tl.bfloat16))
        else:
            g_base = g_raw.to(tl.pointer_type(tl.float32))
        if BF16_SR_STATE:
            v1_base = v1_raw.to(tl.pointer_type(tl.bfloat16))
            v2_base = v2_raw.to(tl.pointer_type(tl.bfloat16))
        else:
            v1_base = v1_raw.to(tl.pointer_type(tl.float32))
            v2_base = v2_raw.to(tl.pointer_type(tl.float32))

        offs = base_off + tl.arange(0, BLOCK)
        mask = offs < n_elem

        p_val = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
        g_val = tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
        v1_val = tl.load(v1_base + offs, mask=mask, other=0.0).to(tl.float32)
        v2_val = tl.load(v2_base + offs, mask=mask, other=0.0).to(tl.float32)

        v1_new = b1 * v1_val + one_m_b1 * g_val
        v2_new = b2 * v2_val + one_m_b2 * (g_val * g_val)

        if BF16_SR_STATE:
            tl.store(v1_base + offs, v1_new.to(tl.bfloat16), mask=mask)
            u_rand = tl.rand(rng_seed + tid * 40503, offs)
            tl.store(v2_base + offs, _sr_bf16_v2(v2_new, u_rand), mask=mask)
        else:
            tl.store(v1_base + offs, v1_new, mask=mask)
            tl.store(v2_base + offs, v2_new, mask=mask)

        if NESTEROV:
            d_raw = b1 * v1_new + one_m_b1 * g_val
        else:
            d_raw = v1_new

        denom = tl.sqrt(v2_new) + eps_eff
        p_new = p_val * wd_m - lr_eff * (d_raw / denom)
        if P_IS_BF16:
            u_rand_p = tl.rand(rng_seed + tid * 65537 + 1337, offs)
            tl.store(p_base + offs, _sr_bf16_v2(p_new, u_rand_p), mask=mask)
        else:
            tl.store(p_base + offs, p_new, mask=mask)

    @triton.jit
    def _fused_rgoa_multitensor_weyl_2d_kernel(
        p_ptrs_ptr,
        g_ptrs_ptr,
        v1_ptrs_ptr,
        v2_ptrs_ptr,
        mat_C_ptr,
        active_flags_ptr,
        B_right_stack_ptr,
        B_left_stack_ptr,
        tile_mid_ptr,
        tile_r0_ptr,
        tile_c0_ptr,
        lr_eff,
        wd_mult_2d,
        b1,
        one_m_b1,
        b2,
        one_m_b2,
        eps_eff,
        rng_seed,
        NESTEROV: tl.constexpr,
        USE_LEFT: tl.constexpr,
        BF16_SR_STATE: tl.constexpr,
        IEEE_DOT: tl.constexpr,
        P_IS_BF16: tl.constexpr,
        G_IS_BF16: tl.constexpr,
        BLK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        mid = tl.load(tile_mid_ptr + pid)
        r0 = tl.load(tile_r0_ptr + pid)
        c0 = tl.load(tile_c0_ptr + pid)
        C_stride = tl.load(mat_C_ptr + mid)
        is_active = tl.load(active_flags_ptr + mid)

        p_raw = tl.load(p_ptrs_ptr + mid)
        g_raw = tl.load(g_ptrs_ptr + mid)
        v1_raw = tl.load(v1_ptrs_ptr + mid)
        v2_raw = tl.load(v2_ptrs_ptr + mid)

        if P_IS_BF16:
            p_base = p_raw.to(tl.pointer_type(tl.bfloat16))
        else:
            p_base = p_raw.to(tl.pointer_type(tl.float32))
        if G_IS_BF16:
            g_base = g_raw.to(tl.pointer_type(tl.bfloat16))
        else:
            g_base = g_raw.to(tl.pointer_type(tl.float32))
        if BF16_SR_STATE:
            v1_base = v1_raw.to(tl.pointer_type(tl.bfloat16))
            v2_base = v2_raw.to(tl.pointer_type(tl.bfloat16))
        else:
            v1_base = v1_raw.to(tl.pointer_type(tl.float32))
            v2_base = v2_raw.to(tl.pointer_type(tl.float32))

        ar = tl.arange(0, BLK)
        offs = (r0 + ar[:, None]) * C_stride + (c0 + ar[None, :])

        # Single coalesced [32, 32] tile load
        p_val = tl.load(p_base + offs).to(tl.float32)
        g_val = tl.load(g_base + offs).to(tl.float32)
        v1_val = tl.load(v1_base + offs).to(tl.float32)
        v2_val = tl.load(v2_base + offs).to(tl.float32)

        v1_new = b1 * v1_val + one_m_b1 * g_val
        v2_new = b2 * v2_val + one_m_b2 * (g_val * g_val)

        if BF16_SR_STATE:
            tl.store(v1_base + offs, v1_new.to(tl.bfloat16))
            u_rand = tl.rand(rng_seed + mid * 40503, offs)
            tl.store(v2_base + offs, _sr_bf16_v2(v2_new, u_rand))
        else:
            tl.store(v1_base + offs, v1_new)
            tl.store(v2_base + offs, v2_new)

        if NESTEROV:
            d_raw = b1 * v1_new + one_m_b1 * g_val
        else:
            d_raw = v1_new

        denom = tl.sqrt(v2_new) + eps_eff

        if is_active != 0:
            m_inv_sqrt = tl.rsqrt(denom)
            u = d_raw * m_inv_sqrt  # [BLK, BLK]
            b_offs = mid * (BLK * BLK) + ar[:, None] * BLK + ar[None, :]
            B_R = tl.load(B_right_stack_ptr + b_offs).to(tl.float32)
            if IEEE_DOT:
                u = tl.dot(u, B_R, input_precision="ieee")
            else:
                u = tl.dot(u, B_R, input_precision="tf32")
            if USE_LEFT:
                B_L = tl.load(B_left_stack_ptr + b_offs).to(tl.float32)
                if IEEE_DOT:
                    u = tl.dot(B_L, u, input_precision="ieee")
                else:
                    u = tl.dot(B_L, u, input_precision="tf32")
            upd = u * m_inv_sqrt
        else:
            upd = d_raw / denom

        p_new = p_val * wd_mult_2d - lr_eff * upd
        if P_IS_BF16:
            u_rand_p = tl.rand(rng_seed + mid * 65537 + 1337, offs)
            tl.store(p_base + offs, _sr_bf16_v2(p_new, u_rand_p))
        else:
            tl.store(p_base + offs, p_new)


class MultiTensorFlatCache:
    """Cached GPU pointer/block lookup tables for 1-launch flat parameter updates."""

    def __init__(self) -> None:
        self.sig: Optional[Tuple[int, ...]] = None
        self.p_ptrs: Optional[torch.Tensor] = None
        self.v1_ptrs: Optional[torch.Tensor] = None
        self.v2_ptrs: Optional[torch.Tensor] = None
        self.sizes: Optional[torch.Tensor] = None
        self.wd_flags: Optional[torch.Tensor] = None
        self.blk_tid: Optional[torch.Tensor] = None
        self.blk_off: Optional[torch.Tensor] = None
        self.total_blocks: int = 0
        self.block_size: int = 1024

    def launch(
        self,
        items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]],
        lr: float,
        wd: float,
        b1: float,
        b2: float,
        step: int,
        eps_r: float,
        nesterov: bool,
        bf16_sr_state: bool,
        rng_seed: int,
    ) -> None:
        if not items:
            return
        dev = items[0][0].device
        p_is_bf16 = items[0][0].dtype == torch.bfloat16
        g_is_bf16 = items[0][1].dtype == torch.bfloat16

        sig = tuple(
            x
            for p, _, v1, v2, wdf in items
            for x in (p.data_ptr(), v1.data_ptr(), v2.data_ptr(), p.numel(), wdf)
        )
        if self.sig != sig:
            BLK = self.block_size
            p_ptrs = [p.data_ptr() for p, _, _, _, _ in items]
            v1_ptrs = [v1.data_ptr() for _, _, v1, _, _ in items]
            v2_ptrs = [v2.data_ptr() for _, _, _, v2, _ in items]
            sizes = [p.numel() for p, _, _, _, _ in items]
            wd_flags = [wdf for _, _, _, _, wdf in items]
            tids: List[int] = []
            offs: List[int] = []
            for tid, n in enumerate(sizes):
                nb = (n + BLK - 1) // BLK
                for bi in range(nb):
                    tids.append(tid)
                    offs.append(bi * BLK)
            self.p_ptrs = torch.tensor(p_ptrs, dtype=torch.int64, device=dev)
            self.v1_ptrs = torch.tensor(v1_ptrs, dtype=torch.int64, device=dev)
            self.v2_ptrs = torch.tensor(v2_ptrs, dtype=torch.int64, device=dev)
            self.sizes = torch.tensor(sizes, dtype=torch.int32, device=dev)
            self.wd_flags = torch.tensor(wd_flags, dtype=torch.int32, device=dev)
            self.blk_tid = torch.tensor(tids, dtype=torch.int32, device=dev)
            self.blk_off = torch.tensor(offs, dtype=torch.int32, device=dev)
            self.total_blocks = len(tids)
            self.sig = sig

        g_ptrs = torch.tensor([g.data_ptr() for _, g, _, _, _ in items], dtype=torch.int64, device=dev)
        wd_mult_2d = 1.0 - lr * wd
        bc1 = 1.0 - (b1 ** step)
        sqrt_bc2 = (1.0 - (b2 ** step)) ** 0.5
        lr_eff = float(lr) * sqrt_bc2 / bc1
        eps_eff = float(eps_r) * sqrt_bc2

        _fused_rgoa_multitensor_flat_kernel[(self.total_blocks,)](
            self.p_ptrs,
            g_ptrs,
            self.v1_ptrs,
            self.v2_ptrs,
            self.sizes,
            self.wd_flags,
            self.blk_tid,
            self.blk_off,
            float(lr_eff),
            float(wd_mult_2d),
            float(b1),
            float(1.0 - b1),
            float(b2),
            float(1.0 - b2),
            float(eps_eff),
            int(rng_seed),
            NESTEROV=nesterov,
            BF16_SR_STATE=bf16_sr_state,
            P_IS_BF16=p_is_bf16,
            G_IS_BF16=g_is_bf16,
            BLOCK=self.block_size,
            num_warps=4,
        )


class MultiTensorWeyl2DCache:
    """Cached GPU tile/pointer tables for 1-launch batched 2D Kronecker Weyl updates."""

    def __init__(self, blk: int = 32) -> None:
        self.blk = blk
        self.sig: Optional[Tuple[int, ...]] = None
        self.p_ptrs: Optional[torch.Tensor] = None
        self.v1_ptrs: Optional[torch.Tensor] = None
        self.v2_ptrs: Optional[torch.Tensor] = None
        self.mat_C: Optional[torch.Tensor] = None
        self.tile_mid: Optional[torch.Tensor] = None
        self.tile_r0: Optional[torch.Tensor] = None
        self.tile_c0: Optional[torch.Tensor] = None
        self.total_tiles: int = 0

    def launch(
        self,
        items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]],
        B_right_stack: torch.Tensor,
        B_left_stack: torch.Tensor,
        active_flags: torch.Tensor,
        lr: float,
        wd: float,
        b1: float,
        b2: float,
        step: int,
        eps_r: float,
        nesterov: bool,
        use_left: bool,
        bf16_sr_state: bool,
        ieee_dot: bool,
        rng_seed: int,
    ) -> None:
        if not items:
            return
        dev = items[0][0].device
        p_is_bf16 = items[0][0].dtype == torch.bfloat16
        g_is_bf16 = items[0][1].dtype == torch.bfloat16

        sig = tuple(
            x
            for p, _, v1, v2, R, C in items
            for x in (p.data_ptr(), v1.data_ptr(), v2.data_ptr(), R, C)
        )
        if self.sig != sig:
            BLK = self.blk
            p_ptrs = [p.data_ptr() for p, _, _, _, _, _ in items]
            v1_ptrs = [v1.data_ptr() for _, _, v1, _, _, _ in items]
            v2_ptrs = [v2.data_ptr() for _, _, _, v2, _, _ in items]
            mat_C = [C for _, _, _, _, _, C in items]
            mids: List[int] = []
            r0s: List[int] = []
            c0s: List[int] = []
            for mid, (_, _, _, _, R, C) in enumerate(items):
                nR = R // BLK
                nC = C // BLK
                for ri in range(nR):
                    for ci in range(nC):
                        mids.append(mid)
                        r0s.append(ri * BLK)
                        c0s.append(ci * BLK)
            self.p_ptrs = torch.tensor(p_ptrs, dtype=torch.int64, device=dev)
            self.v1_ptrs = torch.tensor(v1_ptrs, dtype=torch.int64, device=dev)
            self.v2_ptrs = torch.tensor(v2_ptrs, dtype=torch.int64, device=dev)
            self.mat_C = torch.tensor(mat_C, dtype=torch.int32, device=dev)
            self.tile_mid = torch.tensor(mids, dtype=torch.int32, device=dev)
            self.tile_r0 = torch.tensor(r0s, dtype=torch.int32, device=dev)
            self.tile_c0 = torch.tensor(c0s, dtype=torch.int32, device=dev)
            self.total_tiles = len(mids)
            self.sig = sig

        g_ptrs = torch.tensor([g.data_ptr() for _, g, _, _, _, _ in items], dtype=torch.int64, device=dev)
        wd_mult_2d = 1.0 - lr * wd
        bc1 = 1.0 - (b1 ** step)
        sqrt_bc2 = (1.0 - (b2 ** step)) ** 0.5
        lr_eff = float(lr) * sqrt_bc2 / bc1
        eps_eff = float(eps_r) * sqrt_bc2

        _fused_rgoa_multitensor_weyl_2d_kernel[(self.total_tiles,)](
            self.p_ptrs,
            g_ptrs,
            self.v1_ptrs,
            self.v2_ptrs,
            self.mat_C,
            active_flags,
            B_right_stack.contiguous(),
            B_left_stack.contiguous(),
            self.tile_mid,
            self.tile_r0,
            self.tile_c0,
            float(lr_eff),
            float(wd_mult_2d),
            float(b1),
            float(1.0 - b1),
            float(b2),
            float(1.0 - b2),
            float(eps_eff),
            int(rng_seed),
            NESTEROV=nesterov,
            USE_LEFT=use_left,
            BF16_SR_STATE=bf16_sr_state,
            IEEE_DOT=ieee_dot,
            P_IS_BF16=p_is_bf16,
            G_IS_BF16=g_is_bf16,
            BLK=self.blk,
            num_warps=8 if self.blk >= 64 else 4,
        )
