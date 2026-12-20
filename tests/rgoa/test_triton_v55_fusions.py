"""Unit tests for all 3 RON-v5.5 forward/backward Triton fusions:
  1. `triton_res_kernel.py`    : Halley-exp fused PhiQHyperopResidual backward parity (<1e-5 FP32)
  2. `triton_mixer_kernels.py` : 1-launch Right/Left Affine Scan (GDA/KDA) + Native-GQA MultiResCSA FlashAttention
  3. `triton_ternary_basis.py` : FusedBasisProjectedTernaryLinearFn (blk=4, blk=8, and d_in=9600 1792-scale shape!)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ron.gda import _HoistedRightAffineScanFn
from ron.heisenberg import _BasisProjectedTernaryLinearFn, build_basis_matrices
from ron.mixers import _HoistedLeftAffineScanFn
from ron.phi_q import phi_q, phi_q_inv_log
from ron.triton_mixer_kernels import (
    fused_affine_scan_left,
    fused_affine_scan_right,
    fused_mres_csa_attn,
)
from ron.triton_res_kernel import fused_phiq_hyperop_res_logits
from ron.triton_ternary_basis import FusedBasisProjectedTernaryLinearFn


def test_phiq_halley_exp_bwd_parity() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available")
        return
    dev = torch.device("cuda")
    torch.manual_seed(0)
    h = torch.randn(2, 64, 128, device=dev, requires_grad=True)
    d = torch.randn(2, 64, 128, device=dev, requires_grad=True)
    ql = torch.randn(128, device=dev, requires_grad=True)
    qd = torch.randn(2, 64, 128, device=dev, requires_grad=True)
    g = torch.tensor([0.7], device=dev, requires_grad=True)
    go = torch.randn_like(h)

    o1 = fused_phiq_hyperop_res_logits(h, d, ql, qd, g, True)
    o1.backward(go)
    g1 = [t.grad.clone() for t in (h, d, ql, qd, g)]
    for t in (h, d, ql, qd, g):
        t.grad = None

    q = torch.sigmoid(ql + qd) * 0.94 + 0.03
    df = g * d
    u = F.softplus(h) + 0.05
    v = F.softplus(-h) + 0.05
    pp = 1.0 + F.softplus(df) - math.log(2.0)
    pn = 1.0 + F.softplus(-df) - math.log(2.0)
    o2 = h + (phi_q_inv_log(phi_q(u, q) + phi_q(pp, q), q) - phi_q_inv_log(phi_q(u, q) + (1.0 - q), q)) - (
        phi_q_inv_log(phi_q(v, q) + phi_q(pn, q), q) - phi_q_inv_log(phi_q(v, q) + (1.0 - q), q)
    )
    o2.backward(go)
    g2 = [t.grad.clone() for t in (h, d, ql, qd, g)]

    fwd_err = float((o1 - o2).abs().max().item())
    bwd_rel = max(float((a - b).abs().max().item()) / max(float(b.abs().max().item()), 1.0) for a, b in zip(g1, g2))
    assert fwd_err < 1e-5 and bwd_rel < 1e-5, f"PhiQ mismatch: fwd={fwd_err}, bwd_rel={bwd_rel}"
    print(f"[PASS] test_phiq_halley_exp_bwd_parity (fwd={fwd_err:.2e}, bwd_rel={bwd_rel:.2e})")


def test_triton_affine_scans_and_mres_csa() -> None:
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    torch.manual_seed(1)

    # 1. Contractive Right (GDA) & Left (KDA) Affine Scans
    U = torch.randn(1, 8, 16, 64, 64, device=dev)
    Q, _ = torch.linalg.qr(U)
    A = 0.92 * Q
    D = torch.randn(1, 8, 16, 64, 64, device=dev) * 0.05
    S0 = torch.randn(1, 8, 64, 64, device=dev) * 0.1
    ga = torch.randn_like(A)
    gl = torch.randn_like(S0)

    for tag, fn_f, fn_r in (
        ("Right", fused_affine_scan_right, _HoistedRightAffineScanFn.apply),
        ("Left", fused_affine_scan_left, _HoistedLeftAffineScanFn.apply),
    ):
        A1, D1, S1 = [t.clone().requires_grad_(True) for t in (A, D, S0)]
        A2, D2, S2 = [t.clone().requires_grad_(True) for t in (A, D, S0)]
        sa1, sl1 = fn_f(A1, D1, S1)
        ((sa1 * ga).sum() + (sl1 * gl).sum()).backward()
        sa2, sl2 = fn_r(A2, D2, S2)
        ((sa2 * ga).sum() + (sl2 * gl).sum()).backward()
        rel_sa = float(((sa1 - sa2).norm() / sa2.norm()).item())
        rel_dA = float(((A1.grad - A2.grad).norm() / A2.grad.norm()).item())
        rel_dD = float(((D1.grad - D2.grad).norm() / D2.grad.norm()).item())
        assert rel_sa < 1e-2 and rel_dA < 1e-2 and rel_dD < 1e-2, f"{tag} scan err: {rel_sa}, {rel_dA}, {rel_dD}"
        print(f"[PASS] test_affine_scan_{tag} (rel_sa={rel_sa:.2e}, rel_dA={rel_dA:.2e}, rel_dD={rel_dD:.2e})")

    # 2. Native-GQA MultiResCSA FlashAttention (T=256, local_w=16, strides=(8,16))
    T = 256
    q = torch.randn(1, 8, T, 64, device=dev, dtype=torch.bfloat16)
    kf = torch.randn(1, 2, T, 64, device=dev, dtype=torch.bfloat16)
    vf = torch.randn(1, 2, T, 64, device=dev, dtype=torch.bfloat16)
    kc = torch.randn(1, 2, 48, 64, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(1, 2, 48, 64, device=dev, dtype=torch.bfloat16)
    ce = torch.cat([(torch.arange(32, device=dev) + 1) * 8 - 1, (torch.arange(16, device=dev) + 1) * 16 - 1]).to(torch.int32)
    cb = torch.randn(8, 48, device=dev) * 0.2
    go = torch.randn_like(q)

    t1 = [t.clone().requires_grad_(True) for t in (q, kf, vf, kc, vc, cb)]
    o1 = fused_mres_csa_attn(t1[0], t1[1], t1[2], t1[3], t1[4], ce, t1[5], 16)
    o1.backward(go)

    t2 = [t.clone().requires_grad_(True) for t in (q, kf, vf, kc, vc, cb)]
    pos = torch.arange(T, device=dev)
    diff = pos[:, None] - pos[None, :]
    lmask = (diff >= 0) & (diff < 16)
    cmask = pos[:, None] >= ce[None, :]
    kfg = t2[1].repeat_interleave(4, 1)
    vfg = t2[2].repeat_interleave(4, 1)
    kcg = t2[3].repeat_interleave(4, 1)
    vcg = t2[4].repeat_interleave(4, 1)
    ll = (torch.matmul(t2[0].float(), kfg.float().transpose(-1, -2)) / 8.0).masked_fill(~lmask, float("-inf"))
    cl = (torch.matmul(t2[0].float(), kcg.float().transpose(-1, -2)) / 8.0 + t2[5][None, :, None, :]).masked_fill(~cmask, float("-inf"))
    att = torch.softmax(torch.cat([ll, cl], dim=-1), dim=-1)
    o2 = (torch.matmul(att[..., :T], vfg.float()) + torch.matmul(att[..., T:], vcg.float())).to(torch.bfloat16)
    o2.backward(go)

    fe = float((o1.float() - o2.float()).abs().max().item())
    be = max(float(((a.grad.float() - b.grad.float()).norm() / (b.grad.float().norm() + 1e-8)).item()) for a, b in zip(t1, t2))
    assert fe < 2e-2 and be < 1.5e-2, f"MResCSA mismatch: fwd={fe}, rel_bwd={be}"
    print(f"[PASS] test_mres_csa_flash_attn (fwd_max={fe:.2e}, max_rel_bwd={be:.2e})")


def test_fused_basis_projected_ternary() -> None:
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    torch.manual_seed(2)

    # Test blk=4, blk=8, AND 1792-scale w_down (d_in=9600 -> BLOCK_D=16384)!
    for tag, d_in, d_out, N, K in (
        ("blk4_quat", 512, 1344, 2, 4),
        ("blk8_weyl", 512, 2688, 4, 8),
        ("blk8_1792_wdn", 9600, 1792, 4, 8),
    ):
        blk = 2 * N
        g_in, g_out = d_in // blk, d_out // blk
        basis = build_basis_matrices(N, K, kind="weyl" if N == 4 else "hamilton", seed=42, dtype=torch.float32).to(dev)
        bflat = basis.reshape(K, blk * blk).contiguous()
        M_rows = 128 if d_in <= 2688 else 64
        x0 = torch.randn(1, M_rows, d_in, device=dev, dtype=torch.bfloat16)
        B0 = torch.randn(g_out, K, g_in, device=dev) * 0.05
        is0 = torch.randn(g_in, device=dev) * 0.2 + 1.0
        os0 = torch.randn(g_out, device=dev) * 0.2 + 1.0
        go = torch.randn(1, M_rows, d_out, device=dev, dtype=torch.bfloat16)

        t1 = [t.clone().requires_grad_(True) for t in (x0, B0, is0, os0)]
        t2 = [t.clone().requires_grad_(True) for t in (x0, B0, is0, os0)]
        y1 = FusedBasisProjectedTernaryLinearFn.apply(*t1, bflat, blk)
        y1.backward(go)
        y2 = _BasisProjectedTernaryLinearFn.apply(*t2, bflat, blk)
        y2.backward(go)

        rel_f = float(((y1.float() - y2.float()).norm() / (y2.float().norm() + 1e-8)).item())
        rel_b = max(float(((a.grad.float() - b.grad.float()).norm() / (b.grad.float().norm() + 1e-8)).item()) for a, b in zip(t1, t2))
        assert rel_f < 1.5e-2 and rel_b < 1.5e-2, f"{tag} mismatch: rel_f={rel_f}, rel_b={rel_b}"
        print(f"[PASS] test_fused_ternary_{tag} (rel_fwd={rel_f:.2e}, max_rel_bwd={rel_b:.2e})")


def test_phiq_fused_delta_scale() -> None:
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    torch.manual_seed(7)
    B, T, D = 2, 64, 512
    h0 = torch.randn(B, T, D, device=dev, dtype=torch.bfloat16)
    d0 = torch.randn(B, T, D, device=dev, dtype=torch.bfloat16)
    ql0 = torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.5
    qd0 = torch.randn(B, T, D, device=dev, dtype=torch.bfloat16) * 0.3
    g0 = torch.tensor([[0.7]], device=dev, dtype=torch.bfloat16)
    sc0 = torch.rand(B, T, device=dev, dtype=torch.bfloat16) + 0.5
    go = torch.randn(B, T, D, device=dev, dtype=torch.bfloat16)

    t1 = [t.clone().requires_grad_(True) for t in (h0, d0, ql0, qd0, g0, sc0)]
    y1 = fused_phiq_hyperop_res_logits(t1[0], t1[1] * t1[5].unsqueeze(-1), t1[2], t1[3], t1[4], True)
    y1.backward(go)

    t2 = [t.clone().requires_grad_(True) for t in (h0, d0, ql0, qd0, g0, sc0)]
    y2 = fused_phiq_hyperop_res_logits(t2[0], t2[1], t2[2], t2[3], t2[4], True, delta_scale=t2[5])
    y2.backward(go)

    rel_f = float((y1.float() - y2.float()).abs().max().item() / max(y1.float().abs().max().item(), 1e-6))
    rel_b = max(
        float((a.grad.float() - b.grad.float()).abs().max().item() / max(a.grad.float().abs().max().item(), 1e-6))
        for a, b in zip(t1, t2)
    )
    assert rel_f < 1e-2 and rel_b < 1.5e-2, f"PhiQ fused scale mismatch: fwd={rel_f}, bwd={rel_b}"
    print(f"[PASS] test_phiq_fused_delta_scale (rel_fwd={rel_f:.2e}, max_rel_bwd={rel_b:.2e})")


def test_fast_kda_and_gda_analytical_bwd() -> None:
    if not torch.cuda.is_available():
        return
    from ron.gda import GDAMixer, _FastGDAChunkFn, _gda_chunk_parallel_impl, compute_gda_step_operators
    from ron.mixers import _FastKDAChunkFn, _kda_chunk_parallel_impl

    dev = torch.device("cuda")
    B, H, Dh = 2, 4, 64

    # 1. Exact FP32 & BF16 parity for _FastKDAChunkFn (including padded T=100)
    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for T in (128, 100):
            torch.manual_seed(11)
            q = F.normalize(torch.randn(B, H, T, Dh, device=dev, dtype=dt).float(), dim=-1).to(dt)
            k = F.normalize(torch.randn(B, H, T, Dh, device=dev, dtype=dt).float(), dim=-1).to(dt)
            v = torch.randn(B, H, T, Dh, device=dev, dtype=dt)
            la = -torch.rand(B, H, T, device=dev, dtype=torch.float32) * 0.15
            be = torch.rand(B, H, T, device=dev, dtype=torch.float32) * 0.6
            go = torch.randn(B, H, T, Dh, device=dev, dtype=dt)
            gS = torch.randn(B, H, Dh, Dh, device=dev, dtype=dt)

            t1 = [x.clone().requires_grad_(True) for x in (q, k, v, la, be)]
            y1, S1 = _kda_chunk_parallel_impl(*t1, 64, None)
            (y1 * go).sum().add((S1 * gS).sum()).backward()

            t2 = [x.clone().requires_grad_(True) for x in (q, k, v, la, be)]
            y2, S2 = _FastKDAChunkFn.apply(*t2, 64)
            (y2 * go).sum().add((S2 * gS).sum()).backward()

            fe = max(
                float((y1.float() - y2.float()).abs().max().item() / max(y1.float().abs().max().item(), 1e-6)),
                float((S1.float() - S2.float()).abs().max().item() / max(S1.float().abs().max().item(), 1e-6)),
            )
            be_err = max(
                float((a.grad.float() - b.grad.float()).abs().max().item() / max(a.grad.float().abs().max().item(), 1e-6))
                for a, b in zip(t1, t2)
            )
            assert fe < tol and be_err < tol, f"FastKDA ({dt}, T={T}) mismatch: fwd={fe}, bwd={be_err}"
    print("[PASS] test_fast_kda_analytical_bwd (FP32 exact + BF16 Tensor Core, padded & aligned)")

    # 2. Exact FP32 & BF16 parity for _FastGDAChunkFn (including padded T=100)
    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for T in (128, 100):
            torch.manual_seed(13)
            gda = GDAMixer(H * Dh, n_heads=H, chunk_size=32).to(device=dev, dtype=dt)
            x = torch.randn(B, T, H * Dh, device=dev, dtype=dt)
            with torch.no_grad():
                q, k, v, a, b, eta, gamma, delta = gda._project(x)
                alpha, Q, W, k_tilde = compute_gda_step_operators(k, a, b, eta, gamma, delta)
            go = torch.randn(B, H, T, Dh, device=dev, dtype=dt)
            gS = torch.randn(B, H, Dh, Dh, device=dev, dtype=dt)

            t1 = [z.detach().clone().requires_grad_(True) for z in (q, v, alpha, Q, W, k_tilde)]
            y1, S1 = _gda_chunk_parallel_impl(*t1, 32, None)
            (y1 * go).sum().add((S1 * gS).sum()).backward()

            t2 = [z.detach().clone().requires_grad_(True) for z in (q, v, alpha, Q, W, k_tilde)]
            y2, S2 = _FastGDAChunkFn.apply(*t2, 32)
            (y2 * go).sum().add((S2 * gS).sum()).backward()

            fe = max(
                float((y1.float() - y2.float()).abs().max().item() / max(y1.float().abs().max().item(), 1e-6)),
                float((S1.float() - S2.float()).abs().max().item() / max(S1.float().abs().max().item(), 1e-6)),
            )
            be_err = max(
                float((a.grad.float() - b.grad.float()).abs().max().item() / max(a.grad.float().abs().max().item(), 1e-6))
                for a, b in zip(t1, t2)
            )
            assert fe < tol and be_err < tol, f"FastGDA ({dt}, T={T}) mismatch: fwd={fe}, bwd={be_err}"
    print("[PASS] test_fast_gda_analytical_bwd (FP32 exact + BF16 Tensor Core, padded & aligned)")


def test_cached_ternary_and_chunked_ce() -> None:
    if not torch.cuda.is_available():
        return
    from ron.heisenberg import StructuredTernaryLinear, enable_ternary_cache, refresh_ternary_cache
    from ron.model import _ChunkedLinearCrossEntropyFn

    dev = torch.device("cuda")
    torch.manual_seed(17)

    # 1. Bit-exact parity of per-step cached ternary linear (including CUDA-Graphed refresh)
    lin = StructuredTernaryLinear(512, 2688, N=4, K=8, kind="weyl", max_visits=2).to(device=dev, dtype=torch.bfloat16)
    x0 = torch.randn(2, 128, 512, device=dev, dtype=torch.bfloat16)
    go = torch.randn(2, 128, 2688, device=dev, dtype=torch.bfloat16)

    x1 = x0.clone().requires_grad_(True)
    y1 = lin(x1, visit_idx=1)
    y1.backward(go)
    g1 = [x1.grad.clone(), lin.B_ternary.grad.clone(), lin.in_scale.grad.clone(), lin.out_scale.grad.clone()]

    lin.zero_grad()
    n_c = enable_ternary_cache(lin, dtype=torch.bfloat16, use_cudagraph=True)
    assert n_c == 1
    refresh_ternary_cache(lin)
    x2 = x0.clone().requires_grad_(True)
    y2 = lin(x2, visit_idx=1)
    y2.backward(go)
    g2 = [x2.grad.clone(), lin.B_ternary.grad.clone(), lin.in_scale.grad.clone(), lin.out_scale.grad.clone()]

    fe = float((y1.float() - y2.float()).abs().max().item())
    be = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(g1, g2))
    assert fe < 1e-5 and be < 1e-5, f"CachedTernary mismatch: fwd={fe}, bwd={be}"
    print(f"[PASS] test_cached_ternary_linear (fwd={fe:.2e}, bwd={be:.2e})")

    # 2. Exact parity of _ChunkedLinearCrossEntropyFn (including ignore_index=-100)
    h0 = torch.randn(2, 512, 512, device=dev, dtype=torch.bfloat16)
    w0 = torch.randn(4096, 512, device=dev, dtype=torch.bfloat16)
    t = torch.randint(0, 4096, (2, 512), device=dev)
    t[0, :7] = -100

    h1, w1 = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    l1 = F.cross_entropy(F.linear(h1, w1).float().view(-1, 4096), t.view(-1), ignore_index=-100)
    l1.backward()

    h2, w2 = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    l2 = _ChunkedLinearCrossEntropyFn.apply(h2, w2, t, 256)
    l2.backward()

    le = float((l1 - l2).abs().item() / max(abs(float(l1.item())), 1e-6))
    dh_e = float((h1.grad.float() - h2.grad.float()).abs().max().item() / max(h1.grad.float().abs().max().item(), 1e-6))
    dw_e = float((w1.grad.float() - w2.grad.float()).abs().max().item() / max(w1.grad.float().abs().max().item(), 1e-6))
    assert le < 1e-4 and dh_e < 2e-2 and dw_e < 2e-2, f"ChunkedCE mismatch: l={le}, dh={dh_e}, dw={dw_e}"
    print(f"[PASS] test_chunked_linear_ce (loss={le:.2e}, dh={dh_e:.2e}, dw={dw_e:.2e})")


if __name__ == "__main__":
    test_phiq_halley_exp_bwd_parity()
    test_phiq_fused_delta_scale()
    test_triton_affine_scans_and_mres_csa()
    test_fused_basis_projected_ternary()
    test_fast_kda_and_gda_analytical_bwd()
    test_cached_ternary_and_chunked_ce()
    print("ALL test_triton_v55_fusions.py PASSED!")
