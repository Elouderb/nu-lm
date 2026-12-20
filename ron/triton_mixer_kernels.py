"""Fused Triton Forward + Backward Kernels for `RON-v5.5` Sequence Mixers (`Mixer_QuadMLA`).

Provides two high-ROI, 100% CUDA-Graph safe, atomic-free Triton fusions:
  1. **1-Launch Register-Resident Inter-Chunk Affine Scan (`fused_affine_scan_right` / `_left`)**:
       - Replaces the N-step Python `for n in range(N)` matmul loops + `torch.stack` copies in
         `GDAMixer` (`S_{n+1} = S_n @ A_n + D_n`) and `KDAMixer` (`S_{n+1} = A_n @ S_n + D_n`).
       - Keeps the `[DH, DH]` (`DH <= 64`) head state completely resident in SRAM/registers across
         all N chunks, and computes `dA_n` directly inside the SAME 1-launch backward kernel!
  2. **O(T * (W + N_c)) Flash-Style Multi-Resolution Sliding-Conv CSA (`fused_mres_csa_attn`)**:
       - Replaces `MultiResSlidingConvCSA`'s O(T^2) `[B, H, T, T + N_c]` logit materialization,
         mask allocations, FP32 softmax copy, `repeat_interleave`, and 3 value matmuls with
         native-GQA FlashAttention over ONLY the causal local band `0 <= t - j < local_w` plus
         causal coarse blocks `t >= c_ends[c]` with learnable per-(head, coarse-key) bias.
       - Zero `[B, H, T, T]` allocation (scales cleanly to 8K context!), zero atomics!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON_MIXER = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON_MIXER = False


if HAS_TRITON_MIXER:

    # =========================================================================
    # 1. 1-Launch Register-Resident Inter-Chunk Affine Scan (GDA Right / KDA Left)
    # =========================================================================

    @triton.jit
    def _affine_scan_fwd_kernel(
        A_ptr,
        D_ptr,
        S0_ptr,
        S_all_ptr,
        S_last_ptr,
        N_chunks,
        stride_bh_n,
        stride_n,
        stride_bh_s,
        IS_RIGHT: tl.constexpr,
        DH: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ar = tl.arange(0, DH)
        mat_offs = ar[:, None] * DH + ar[None, :]

        S = tl.load(S0_ptr + bh * stride_bh_s + mat_offs).to(tl.float32)

        base_ad = bh * stride_bh_n
        for n in range(N_chunks):
            off_n = base_ad + n * stride_n + mat_offs
            tl.store(S_all_ptr + off_n, S)
            A_n = tl.load(A_ptr + off_n).to(tl.float32)
            D_n = tl.load(D_ptr + off_n).to(tl.float32)
            if IS_RIGHT:
                S = tl.dot(S, A_n, input_precision="tf32") + D_n
            else:
                S = tl.dot(A_n, S, input_precision="tf32") + D_n

        tl.store(S_last_ptr + bh * stride_bh_s + mat_offs, S)

    @triton.jit
    def _affine_scan_bwd_kernel(
        A_ptr,
        S_all_ptr,
        dS_all_ptr,
        dS_last_ptr,
        dA_ptr,
        dD_ptr,
        dS0_ptr,
        N_chunks,
        stride_bh_n,
        stride_n,
        stride_bh_s,
        HAS_DS_ALL: tl.constexpr,
        HAS_DS_LAST: tl.constexpr,
        IS_RIGHT: tl.constexpr,
        DH: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ar = tl.arange(0, DH)
        mat_offs = ar[:, None] * DH + ar[None, :]
        mat_offs_T = ar[None, :] * DH + ar[:, None]

        if HAS_DS_LAST:
            dS = tl.load(dS_last_ptr + bh * stride_bh_s + mat_offs).to(tl.float32)
        else:
            dS = tl.zeros((DH, DH), dtype=tl.float32)

        base_ad = bh * stride_bh_n
        for rev_i in range(N_chunks):
            n = N_chunks - 1 - rev_i
            off_n = base_ad + n * stride_n + mat_offs
            off_n_T = base_ad + n * stride_n + mat_offs_T

            # dD_n = dS_{n+1}
            tl.store(dD_ptr + off_n, dS)

            # Compute dA_n directly in-kernel using S_all[n]!
            #   Right (S_{n+1} = S_n @ A_n + D_n): dA_n = S_n^T @ dS_{n+1},  dS_n = dS_{n+1} @ A_n^T + dS_all[n]
            #   Left  (S_{n+1} = A_n @ S_n + D_n): dA_n = dS_{n+1} @ S_n^T,  dS_n = A_n^T @ dS_{n+1} + dS_all[n]
            S_n_T = tl.load(S_all_ptr + off_n_T).to(tl.float32)
            A_n_T = tl.load(A_ptr + off_n_T).to(tl.float32)
            if IS_RIGHT:
                dA_n = tl.dot(S_n_T, dS, input_precision="tf32")
                dS = tl.dot(dS, A_n_T, input_precision="tf32")
            else:
                dA_n = tl.dot(dS, S_n_T, input_precision="tf32")
                dS = tl.dot(A_n_T, dS, input_precision="tf32")

            tl.store(dA_ptr + off_n, dA_n)
            if HAS_DS_ALL:
                dS = dS + tl.load(dS_all_ptr + off_n).to(tl.float32)

        tl.store(dS0_ptr + bh * stride_bh_s + mat_offs, dS)

    # =========================================================================
    # 2. O(T * (W + N_c)) Native-GQA Flash Attention for MultiResSlidingConvCSA
    # =========================================================================

    @triton.jit
    def _mres_csa_fwd_kernel(
        Q_ptr,
        Kf_ptr,
        Vf_ptr,
        Kc_ptr,
        Vc_ptr,
        C_ends_ptr,
        C_bias_ptr,
        O_ptr,
        LSE_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_cb, stride_ch, stride_cn, stride_cd,
        stride_bh_bias,
        T,
        N_c,
        LOCAL_W: tl.constexpr,
        H_Q: tl.constexpr,
        REP: tl.constexpr,
        INV_S: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        HD: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        h = pid_bh % H_Q
        h_kv = h // REP

        q_start = pid_q * BLOCK_Q
        offs_q = q_start + tl.arange(0, BLOCK_Q)
        offs_d = tl.arange(0, HD)
        q_mask = offs_q < T

        q_ptrs = Q_ptr + b * stride_qb + h * stride_qh + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q_sc = (q * INV_S).to(tl.bfloat16)

        m_i = tl.full((BLOCK_Q,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_Q, HD), dtype=tl.float32)

        # 1. Local causal sliding band: ONLY j in [max(0, q_start - LOCAL_W + 1), min(T, q_start + BLOCK_Q))!
        j_lo = tl.maximum(0, q_start - LOCAL_W + 1)
        j_lo = (j_lo // BLOCK_KV) * BLOCK_KV
        j_hi = tl.minimum(T, q_start + BLOCK_Q)

        kf_base = Kf_ptr + b * stride_kb + h_kv * stride_kh
        vf_base = Vf_ptr + b * stride_kb + h_kv * stride_kh

        for j0 in range(j_lo, j_hi, BLOCK_KV):
            offs_k = j0 + tl.arange(0, BLOCK_KV)
            k_mask = offs_k < T
            k = tl.load(kf_base + offs_k[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)
            v = tl.load(vf_base + offs_k[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)

            scores = tl.dot(q_sc, tl.trans(k))  # [BLOCK_Q, BLOCK_KV] fp32
            diff = offs_q[:, None] - offs_k[None, :]
            valid = q_mask[:, None] & k_mask[None, :] & (diff >= 0) & (diff < LOCAL_W)
            scores = tl.where(valid, scores, -1.0e30)

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        # 2. Coarse multi-resolution causal summaries: valid when offs_q >= c_ends[c]
        kc_base = Kc_ptr + b * stride_cb + h_kv * stride_ch
        vc_base = Vc_ptr + b * stride_cb + h_kv * stride_ch
        bias_base = C_bias_ptr + h * stride_bh_bias

        for c0 in range(0, N_c, BLOCK_KV):
            offs_c = c0 + tl.arange(0, BLOCK_KV)
            c_mask = offs_c < N_c
            c_ends = tl.load(C_ends_ptr + offs_c, mask=c_mask, other=T + 1)
            c_bias = tl.load(bias_base + offs_c, mask=c_mask, other=0.0).to(tl.float32)

            k = tl.load(kc_base + offs_c[:, None] * stride_cn + offs_d[None, :] * stride_cd, mask=c_mask[:, None], other=0.0).to(tl.bfloat16)
            v = tl.load(vc_base + offs_c[:, None] * stride_cn + offs_d[None, :] * stride_cd, mask=c_mask[:, None], other=0.0).to(tl.bfloat16)

            scores = tl.dot(q_sc, tl.trans(k)) + c_bias[None, :]
            valid = q_mask[:, None] & c_mask[None, :] & (offs_q[:, None] >= c_ends[None, :])
            scores = tl.where(valid, scores, -1.0e30)

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        l_safe = tl.maximum(l_i, 1e-12)
        out = acc / l_safe[:, None]
        lse = m_i + tl.log(l_safe)

        o_ptrs = O_ptr + b * stride_qb + h * stride_qh + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=q_mask[:, None])
        tl.store(LSE_ptr + pid_bh * T + offs_q, lse, mask=q_mask)

    @triton.jit
    def _mres_csa_bwd_dq_kernel(
        Q_ptr,
        Kf_ptr,
        Vf_ptr,
        Kc_ptr,
        Vc_ptr,
        C_ends_ptr,
        C_bias_ptr,
        dO_ptr,
        LSE_ptr,
        D_ptr,
        dQ_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_cb, stride_ch, stride_cn, stride_cd,
        stride_bh_bias,
        T,
        N_c,
        LOCAL_W: tl.constexpr,
        H_Q: tl.constexpr,
        REP: tl.constexpr,
        INV_S: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        HD: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        h = pid_bh % H_Q
        h_kv = h // REP

        q_start = pid_q * BLOCK_Q
        offs_q = q_start + tl.arange(0, BLOCK_Q)
        offs_d = tl.arange(0, HD)
        q_mask = offs_q < T

        q_base = b * stride_qb + h * stride_qh + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd
        q = tl.load(Q_ptr + q_base, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q_sc = (q * INV_S).to(tl.bfloat16)
        do = tl.load(dO_ptr + q_base, mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
        lse = tl.load(LSE_ptr + pid_bh * T + offs_q, mask=q_mask, other=0.0).to(tl.float32)
        Di = tl.load(D_ptr + pid_bh * T + offs_q, mask=q_mask, other=0.0).to(tl.float32)

        dq = tl.zeros((BLOCK_Q, HD), dtype=tl.float32)

        # 1. Local band contribution to dQ
        j_lo = tl.maximum(0, q_start - LOCAL_W + 1)
        j_lo = (j_lo // BLOCK_KV) * BLOCK_KV
        j_hi = tl.minimum(T, q_start + BLOCK_Q)
        kf_base = Kf_ptr + b * stride_kb + h_kv * stride_kh
        vf_base = Vf_ptr + b * stride_kb + h_kv * stride_kh

        for j0 in range(j_lo, j_hi, BLOCK_KV):
            offs_k = j0 + tl.arange(0, BLOCK_KV)
            k_mask = offs_k < T
            k = tl.load(kf_base + offs_k[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)
            v = tl.load(vf_base + offs_k[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)

            scores = tl.dot(q_sc, tl.trans(k))
            diff = offs_q[:, None] - offs_k[None, :]
            valid = q_mask[:, None] & k_mask[None, :] & (diff >= 0) & (diff < LOCAL_W)
            p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - Di[:, None])
            dq = dq + tl.dot(ds.to(tl.bfloat16), k)

        # 2. Coarse blocks contribution to dQ
        kc_base = Kc_ptr + b * stride_cb + h_kv * stride_ch
        vc_base = Vc_ptr + b * stride_cb + h_kv * stride_ch
        bias_base = C_bias_ptr + h * stride_bh_bias

        for c0 in range(0, N_c, BLOCK_KV):
            offs_c = c0 + tl.arange(0, BLOCK_KV)
            c_mask = offs_c < N_c
            c_ends = tl.load(C_ends_ptr + offs_c, mask=c_mask, other=T + 1)
            c_bias = tl.load(bias_base + offs_c, mask=c_mask, other=0.0).to(tl.float32)

            k = tl.load(kc_base + offs_c[:, None] * stride_cn + offs_d[None, :] * stride_cd, mask=c_mask[:, None], other=0.0).to(tl.bfloat16)
            v = tl.load(vc_base + offs_c[:, None] * stride_cn + offs_d[None, :] * stride_cd, mask=c_mask[:, None], other=0.0).to(tl.bfloat16)

            scores = tl.dot(q_sc, tl.trans(k)) + c_bias[None, :]
            valid = q_mask[:, None] & c_mask[None, :] & (offs_q[:, None] >= c_ends[None, :])
            p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - Di[:, None])
            dq = dq + tl.dot(ds.to(tl.bfloat16), k)

        tl.store(dQ_ptr + q_base, (dq * INV_S).to(dQ_ptr.dtype.element_ty), mask=q_mask[:, None])

    @triton.jit
    def _mres_csa_bwd_dkv_local_kernel(
        Q_ptr,
        Kf_ptr,
        Vf_ptr,
        dO_ptr,
        LSE_ptr,
        D_ptr,
        dKf_ptr,
        dVf_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        T,
        LOCAL_W: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        REP: tl.constexpr,
        INV_S: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        HD: tl.constexpr,
    ):
        pid_kv = tl.program_id(0)
        pid_bhkv = tl.program_id(1)
        b = pid_bhkv // H_KV
        h_kv = pid_bhkv % H_KV

        j_start = pid_kv * BLOCK_KV
        offs_k = j_start + tl.arange(0, BLOCK_KV)
        offs_d = tl.arange(0, HD)
        k_mask = offs_k < T

        kv_base = b * stride_kb + h_kv * stride_kh + offs_k[:, None] * stride_kt + offs_d[None, :] * stride_kd
        k = tl.load(Kf_ptr + kv_base, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)
        v = tl.load(Vf_ptr + kv_base, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)

        dk = tl.zeros((BLOCK_KV, HD), dtype=tl.float32)
        dv = tl.zeros((BLOCK_KV, HD), dtype=tl.float32)

        # ONLY queries i in [j_start, min(T, j_start + BLOCK_KV + LOCAL_W - 1)) can attend to this local block!
        q_lo = (j_start // BLOCK_Q) * BLOCK_Q
        q_hi = tl.minimum(T, j_start + BLOCK_KV + LOCAL_W - 1)

        for r_idx in range(REP):
            h = h_kv * REP + r_idx
            pid_bh = b * H_Q + h
            q_head_base = b * stride_qb + h * stride_qh

            for i0 in range(q_lo, q_hi, BLOCK_Q):
                offs_q = i0 + tl.arange(0, BLOCK_Q)
                q_mask = offs_q < T
                q_offs = q_head_base + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd

                q = tl.load(Q_ptr + q_offs, mask=q_mask[:, None], other=0.0).to(tl.float32)
                q_sc = (q * INV_S).to(tl.bfloat16)
                do = tl.load(dO_ptr + q_offs, mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
                lse = tl.load(LSE_ptr + pid_bh * T + offs_q, mask=q_mask, other=0.0).to(tl.float32)
                Di = tl.load(D_ptr + pid_bh * T + offs_q, mask=q_mask, other=0.0).to(tl.float32)

                scores = tl.dot(q_sc, tl.trans(k))  # [BLOCK_Q, BLOCK_KV]
                diff = offs_q[:, None] - offs_k[None, :]
                valid = q_mask[:, None] & k_mask[None, :] & (diff >= 0) & (diff < LOCAL_W)
                p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - Di[:, None])

                dv = dv + tl.dot(tl.trans(p.to(tl.bfloat16)), do)
                dk = dk + tl.dot(tl.trans(ds.to(tl.bfloat16)), q_sc)

        tl.store(dKf_ptr + kv_base, dk.to(dKf_ptr.dtype.element_ty), mask=k_mask[:, None])
        tl.store(dVf_ptr + kv_base, dv.to(dVf_ptr.dtype.element_ty), mask=k_mask[:, None])

    @triton.jit
    def _mres_csa_bwd_dkv_coarse_kernel(
        Q_ptr,
        Kc_ptr,
        Vc_ptr,
        C_ends_ptr,
        C_bias_ptr,
        dO_ptr,
        LSE_ptr,
        D_ptr,
        dKc_ptr,
        dVc_ptr,
        dBias_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_cb, stride_ch, stride_cn, stride_cd,
        stride_bh_bias,
        T,
        N_c,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        REP: tl.constexpr,
        INV_S: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        HD: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_bhkv = tl.program_id(1)
        b = pid_bhkv // H_KV
        h_kv = pid_bhkv % H_KV

        c_start = pid_c * BLOCK_KV
        offs_c = c_start + tl.arange(0, BLOCK_KV)
        offs_d = tl.arange(0, HD)
        c_mask = offs_c < N_c

        c_ends = tl.load(C_ends_ptr + offs_c, mask=c_mask, other=T + 1)
        c_base = b * stride_cb + h_kv * stride_ch + offs_c[:, None] * stride_cn + offs_d[None, :] * stride_cd
        k = tl.load(Kc_ptr + c_base, mask=c_mask[:, None], other=0.0).to(tl.bfloat16)
        v = tl.load(Vc_ptr + c_base, mask=c_mask[:, None], other=0.0).to(tl.bfloat16)

        dk = tl.zeros((BLOCK_KV, HD), dtype=tl.float32)
        dv = tl.zeros((BLOCK_KV, HD), dtype=tl.float32)

        for r_idx in range(REP):
            h = h_kv * REP + r_idx
            pid_bh = b * H_Q + h
            q_head_base = b * stride_qb + h * stride_qh
            c_bias = tl.load(C_bias_ptr + h * stride_bh_bias + offs_c, mask=c_mask, other=0.0).to(tl.float32)
            db_acc = tl.zeros((BLOCK_KV,), dtype=tl.float32)

            for i0 in range(0, T, BLOCK_Q):
                offs_q = i0 + tl.arange(0, BLOCK_Q)
                q_mask = offs_q < T
                q_offs = q_head_base + offs_q[:, None] * stride_qt + offs_d[None, :] * stride_qd

                q = tl.load(Q_ptr + q_offs, mask=q_mask[:, None], other=0.0).to(tl.float32)
                q_sc = (q * INV_S).to(tl.bfloat16)
                do = tl.load(dO_ptr + q_offs, mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
                lse = tl.load(LSE_ptr + pid_bh * T + offs_q, mask=q_mask, other=0.0).to(tl.float32)
                Di = tl.load(D_ptr + pid_bh * T + offs_q, mask=q_mask, other=0.0).to(tl.float32)

                scores = tl.dot(q_sc, tl.trans(k)) + c_bias[None, :]
                valid = q_mask[:, None] & c_mask[None, :] & (offs_q[:, None] >= c_ends[None, :])
                p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - Di[:, None])

                dv = dv + tl.dot(tl.trans(p.to(tl.bfloat16)), do)
                dk = dk + tl.dot(tl.trans(ds.to(tl.bfloat16)), q_sc)
                db_acc = db_acc + tl.sum(ds, axis=0)

            tl.store(dBias_ptr + pid_bh * N_c + offs_c, db_acc, mask=c_mask)

        tl.store(dKc_ptr + c_base, dk.to(dKc_ptr.dtype.element_ty), mask=c_mask[:, None])
        tl.store(dVc_ptr + c_base, dv.to(dVc_ptr.dtype.element_ty), mask=c_mask[:, None])


# =============================================================================
# Autograd Wrappers
# =============================================================================


class _FusedAffineScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A: torch.Tensor, D: torch.Tensor, S0: torch.Tensor, is_right: bool):
        B, H, N, Dh, _ = A.shape
        Af = A.float().contiguous()
        Df = D.float().contiguous()
        Sf = S0.float().contiguous()
        S_all = torch.empty_like(Af)
        S_last = torch.empty_like(Sf)

        BH = B * H
        _affine_scan_fwd_kernel[(BH,)](
            Af, Df, Sf, S_all, S_last,
            N,
            N * Dh * Dh,
            Dh * Dh,
            Dh * Dh,
            IS_RIGHT=is_right,
            DH=Dh,
            num_warps=4 if Dh <= 32 else 8,
        )
        ctx.save_for_backward(Af, S_all)
        ctx.is_right = is_right
        ctx.dh = Dh
        return S_all, S_last

    @staticmethod
    def backward(ctx, dS_all: Optional[torch.Tensor], dS_last: Optional[torch.Tensor]):
        Af, S_all = ctx.saved_tensors
        B, H, N, Dh, _ = Af.shape
        BH = B * H
        has_all = dS_all is not None
        has_last = dS_last is not None
        dS_all_c = dS_all.float().contiguous() if has_all else S_all  # dummy ptr unused when HAS_DS_ALL=False
        dS_last_c = dS_last.float().contiguous() if has_last else Af[:, :, 0]

        dA = torch.empty_like(Af)
        dD = torch.empty_like(Af)
        dS0 = torch.empty((B, H, Dh, Dh), device=Af.device, dtype=torch.float32)

        _affine_scan_bwd_kernel[(BH,)](
            Af, S_all, dS_all_c, dS_last_c, dA, dD, dS0,
            N,
            N * Dh * Dh,
            Dh * Dh,
            Dh * Dh,
            HAS_DS_ALL=has_all,
            HAS_DS_LAST=has_last,
            IS_RIGHT=ctx.is_right,
            DH=Dh,
            num_warps=4 if Dh <= 32 else 8,
        )
        return dA, dD, dS0, None


def affine_scan_fwd_raw(
    A: torch.Tensor, D: torch.Tensor, S0: torch.Tensor, is_right: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Raw (no-autograd) 1-launch Triton affine scan forward for custom analytical backwards."""
    B, H, N, Dh, _ = A.shape
    BH = B * H
    Af = A.float().contiguous()
    Df = D.float().contiguous()
    Sf = S0.float().contiguous()
    S_all = torch.empty_like(Af)
    S_last = torch.empty((B, H, Dh, Dh), device=Af.device, dtype=torch.float32)
    _affine_scan_fwd_kernel[(BH,)](
        Af, Df, Sf, S_all, S_last,
        N,
        N * Dh * Dh,
        Dh * Dh,
        Dh * Dh,
        IS_RIGHT=is_right,
        DH=Dh,
        num_warps=4 if Dh <= 32 else 8,
    )
    return S_all, S_last


def affine_scan_bwd_raw(
    A: torch.Tensor,
    S_all: torch.Tensor,
    dS_all: Optional[torch.Tensor],
    dS_last: Optional[torch.Tensor],
    is_right: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Raw (no-autograd) 1-launch Triton affine scan backward for custom analytical backwards."""
    Af = A.float().contiguous()
    Sf = S_all.float().contiguous()
    B, H, N, Dh, _ = Af.shape
    BH = B * H
    has_all = dS_all is not None
    has_last = dS_last is not None
    dS_all_c = dS_all.float().contiguous() if has_all else Sf
    dS_last_c = dS_last.float().contiguous() if has_last else Af[:, :, 0]
    dA = torch.empty_like(Af)
    dD = torch.empty_like(Af)
    dS0 = torch.empty((B, H, Dh, Dh), device=Af.device, dtype=torch.float32)
    _affine_scan_bwd_kernel[(BH,)](
        Af, Sf, dS_all_c, dS_last_c, dA, dD, dS0,
        N,
        N * Dh * Dh,
        Dh * Dh,
        Dh * Dh,
        HAS_DS_ALL=has_all,
        HAS_DS_LAST=has_last,
        IS_RIGHT=is_right,
        DH=Dh,
        num_warps=4 if Dh <= 32 else 8,
    )
    return dA, dD, dS0


def fused_affine_scan_right(A: torch.Tensor, D: torch.Tensor, S0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-launch Triton right affine scan `S_{n+1} = S_n @ A_n + D_n` (for `GDAMixer`)."""
    Dh = int(A.shape[-1])
    if HAS_TRITON_MIXER and A.is_cuda and Dh in (32, 64) and A.shape[-2] == Dh:
        return _FusedAffineScanFn.apply(A, D, S0, True)
    from .gda import _HoistedRightAffineScanFn
    return _HoistedRightAffineScanFn.apply(A, D, S0)


def fused_affine_scan_left(A: torch.Tensor, D: torch.Tensor, S0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-launch Triton left affine scan `S_{n+1} = A_n @ S_n + D_n` (for `KDAMixer`)."""
    Dh = int(A.shape[-1])
    if HAS_TRITON_MIXER and A.is_cuda and Dh in (32, 64) and A.shape[-2] == Dh:
        return _FusedAffineScanFn.apply(A, D, S0, False)
    from .mixers import _HoistedLeftAffineScanFn
    return _HoistedLeftAffineScanFn.apply(A, D, S0)


class _FusedMultiResCSAAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,         # [B, H, T, HD]
        k_f: torch.Tensor,       # [B, Hkv, T, HD]
        v_f: torch.Tensor,       # [B, Hkv, T, HD]
        k_c: torch.Tensor,       # [B, Hkv, N_c, HD]
        v_c: torch.Tensor,       # [B, Hkv, N_c, HD]
        c_ends: torch.Tensor,    # [N_c] int32
        c_bias: torch.Tensor,    # [H, N_c] fp32
        local_w: int,
    ) -> torch.Tensor:
        B, H, T, HD = q.shape
        Hkv = k_f.shape[1]
        N_c = k_c.shape[2]
        rep = H // Hkv
        inv_s = 1.0 / math.sqrt(float(HD))

        q_c = q.contiguous()
        kf_c = k_f.contiguous()
        vf_c = v_f.contiguous()
        kc_c = k_c.contiguous()
        vc_c = v_c.contiguous()
        ce_c = c_ends.to(torch.int32).contiguous()
        cb_c = c_bias.float().contiguous()

        out = torch.empty_like(q_c)
        lse = torch.empty((B * H, T), device=q.device, dtype=torch.float32)

        BLOCK_Q = 32
        BLOCK_KV = 16
        grid = (triton.cdiv(T, BLOCK_Q), B * H)
        _mres_csa_fwd_kernel[grid](
            q_c, kf_c, vf_c, kc_c, vc_c, ce_c, cb_c, out, lse,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kf_c.stride(0), kf_c.stride(1), kf_c.stride(2), kf_c.stride(3),
            kc_c.stride(0), kc_c.stride(1), kc_c.stride(2), kc_c.stride(3),
            cb_c.stride(0),
            T, N_c,
            LOCAL_W=local_w, H_Q=H, REP=rep, INV_S=inv_s,
            BLOCK_Q=BLOCK_Q, BLOCK_KV=BLOCK_KV, HD=HD,
            num_warps=4,
        )
        ctx.save_for_backward(q_c, kf_c, vf_c, kc_c, vc_c, ce_c, cb_c, out, lse)
        ctx.local_w = local_w
        ctx.cb_dtype = c_bias.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, kf_c, vf_c, kc_c, vc_c, ce_c, cb_c, out, lse = ctx.saved_tensors
        B, H, T, HD = q_c.shape
        Hkv = kf_c.shape[1]
        N_c = kc_c.shape[2]
        rep = H // Hkv
        inv_s = 1.0 / math.sqrt(float(HD))
        do_c = grad_out.contiguous()

        # Precompute D_i = sum_d (dO * O) in 1 lightweight op
        D_vec = (do_c.float() * out.float()).sum(dim=-1).reshape(B * H, T).contiguous()

        dq = torch.empty_like(q_c)
        dkf = torch.empty_like(kf_c)
        dvf = torch.empty_like(vf_c)
        dkc = torch.empty_like(kc_c)
        dvc = torch.empty_like(vc_c)
        dbias_bh = torch.empty((B, H, N_c), device=q_c.device, dtype=torch.float32)

        BLOCK_Q = 32
        BLOCK_KV = 16

        _mres_csa_bwd_dq_kernel[(triton.cdiv(T, BLOCK_Q), B * H)](
            q_c, kf_c, vf_c, kc_c, vc_c, ce_c, cb_c, do_c, lse, D_vec, dq,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kf_c.stride(0), kf_c.stride(1), kf_c.stride(2), kf_c.stride(3),
            kc_c.stride(0), kc_c.stride(1), kc_c.stride(2), kc_c.stride(3),
            cb_c.stride(0),
            T, N_c,
            LOCAL_W=ctx.local_w, H_Q=H, REP=rep, INV_S=inv_s,
            BLOCK_Q=BLOCK_Q, BLOCK_KV=BLOCK_KV, HD=HD,
            num_warps=4,
        )

        _mres_csa_bwd_dkv_local_kernel[(triton.cdiv(T, BLOCK_KV), B * Hkv)](
            q_c, kf_c, vf_c, do_c, lse, D_vec, dkf, dvf,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kf_c.stride(0), kf_c.stride(1), kf_c.stride(2), kf_c.stride(3),
            T,
            LOCAL_W=ctx.local_w, H_Q=H, H_KV=Hkv, REP=rep, INV_S=inv_s,
            BLOCK_Q=BLOCK_Q, BLOCK_KV=BLOCK_KV, HD=HD,
            num_warps=4,
        )

        _mres_csa_bwd_dkv_coarse_kernel[(triton.cdiv(N_c, BLOCK_KV), B * Hkv)](
            q_c, kc_c, vc_c, ce_c, cb_c, do_c, lse, D_vec, dkc, dvc, dbias_bh,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kc_c.stride(0), kc_c.stride(1), kc_c.stride(2), kc_c.stride(3),
            cb_c.stride(0),
            T, N_c,
            H_Q=H, H_KV=Hkv, REP=rep, INV_S=inv_s,
            BLOCK_Q=BLOCK_Q, BLOCK_KV=BLOCK_KV, HD=HD,
            num_warps=4,
        )

        dbias = dbias_bh.sum(dim=0).to(ctx.cb_dtype)
        return dq, dkf, dvf, dkc, dvc, None, dbias, None


def fused_mres_csa_attn(
    q: torch.Tensor,
    k_f: torch.Tensor,
    v_f: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    c_ends: torch.Tensor,
    c_bias: torch.Tensor,
    local_w: int,
) -> torch.Tensor:
    """Fused O(T*(W+N_c)) native-GQA FlashAttention for `MultiResSlidingConvCSA`."""
    return _FusedMultiResCSAAttnFn.apply(q, k_f, v_f, k_c, v_c, c_ends, c_bias, local_w)
