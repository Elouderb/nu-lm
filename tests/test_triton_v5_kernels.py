"""Exact FP32 forward/backward parity + CUDA Graph + throughput benchmark for RON-v5 Fused Triton Kernels!"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from ron.dynamic_bridge import build_canonical_bridges_8x8
from ron.gda import _small_matrix_exp
from ron.heisenberg import (
    StructuredTernaryLinear,
    _quantize_ternary_ste,
    apply_block_inv_transform,
    apply_block_transform,
    build_unitary_transform_matrix,
)
from ron.hetero_moe import AlgebraicTernaryLinear
from ron.phi_q import phi_q
from ron.triton_gda_kernels import fused_gda_vanloan3x3
from ron.triton_v5_kernels import (
    HAS_TRITON,
    fused_alg4_out,
    fused_alg4_prep,
    fused_bridge8_add_rmsnorm,
    fused_herm_phiq_gate,
    fused_ternary_ste,
)
from ron.triton_weyl_kernels import fused_dft4_dual_swiglu, fused_weyl8_out, fused_weyl8_prep


def test_alg4_prep_and_out() -> None:
    assert HAS_TRITON and torch.cuda.is_available()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, T, D_in, D_hid = 2, 32, 512, 672

    for kind in ("hamilton", "split_quat", "hermitian"):
        # 1. Input-side prep (w_gate / w_up: g_in <= g_out)
        lin_up = AlgebraicTernaryLinear(D_in, D_hid, kind=kind, N=2, K=4, seed=7).to(dev)
        x_ref = torch.randn(B, T, D_in, device=dev, requires_grad=True)
        x_tri = x_ref.detach().clone().requires_grad_(True)
        s_ref = lin_up.in_scale[0].detach().clone().requires_grad_(True)
        s_tri = lin_up.in_scale[0].detach().clone().requires_grad_(True)

        # Eager reference (exact lines 264-289 of heisenberg.py)
        xn = F.rms_norm(x_ref, (D_in,), eps=1e-6).reshape(B, T, D_in // 4, 4)
        xs = xn * s_ref.unsqueeze(-1)
        xb_ref = torch.matmul(xs, lin_up.basis_T_flat).reshape(B, T, D_in // 4, 4, 4).permute(0, 1, 4, 3, 2).reshape(B, T, 4, D_in)

        xb_tri = fused_alg4_prep(x_tri, s_tri, kind)
        fwd_err = (xb_ref - xb_tri).abs().max().item()
        assert fwd_err < 1e-5, f"alg4_prep fwd {kind}: {fwd_err}"

        go = torch.randn_like(xb_ref)
        (xb_ref * go).sum().backward()
        (xb_tri * go).sum().backward()
        dx_err = (x_ref.grad - x_tri.grad).abs().max().item()
        ds_err = (s_ref.grad - s_tri.grad).abs().max().item()
        assert max(dx_err, ds_err) < 1e-4, f"alg4_prep bwd {kind}: dx={dx_err}, ds={ds_err}"

        # 2. Output-side fold (w_down: g_out < g_in)
        lin_dn = AlgebraicTernaryLinear(D_hid, D_in, kind=kind, N=2, K=4, seed=13).to(dev)
        zb_ref = torch.randn(B, T, 4, D_in, device=dev, requires_grad=True)
        zb_tri = zb_ref.detach().clone().requires_grad_(True)
        so_ref = lin_dn.out_scale[0].detach().clone().requires_grad_(True)
        so_tri = lin_dn.out_scale[0].detach().clone().requires_grad_(True)

        g_out = D_in // 4
        zb_e = zb_ref.reshape(B, T, 4, g_out, 4).permute(0, 1, 3, 4, 2).reshape(B, T, g_out, 16)
        y_ref = (torch.matmul(zb_e, lin_dn.basis_out_flat) * so_ref.unsqueeze(-1)).reshape(B, T, D_in)
        y_tri = fused_alg4_out(zb_tri, so_tri, kind)
        o_fwd = (y_ref - y_tri).abs().max().item()
        assert o_fwd < 1e-5, f"alg4_out fwd {kind}: {o_fwd}"

        gy = torch.randn_like(y_ref)
        (y_ref * gy).sum().backward()
        (y_tri * gy).sum().backward()
        dzb_err = (zb_ref.grad - zb_tri.grad).abs().max().item()
        dso_err = (so_ref.grad - so_tri.grad).abs().max().item()
        assert max(dzb_err, dso_err) < 1e-4, f"alg4_out bwd {kind}: dzb={dzb_err}, dso={dso_err}"
        print(
            f"[PASS] alg4 {kind:10s}: prep fwd={fwd_err:.1e} dx={dx_err:.1e} ds={ds_err:.1e} | "
            f"out fwd={o_fwd:.1e} dzb={dzb_err:.1e} dso={dso_err:.1e}",
            flush=True,
        )


def test_herm_phiq_gate() -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda")
    B, T, H = 2, 32, 672
    u_r = torch.randn(B, T, H, device=dev, requires_grad=True)
    h_r = torch.randn(B, T, H, device=dev, requires_grad=True)
    ql_r = torch.randn(H // 4, device=dev, requires_grad=True)
    u_t = u_r.detach().clone().requires_grad_(True)
    h_t = h_r.detach().clone().requires_grad_(True)
    ql_t = ql_r.detach().clone().requires_grad_(True)

    q = (torch.sigmoid(ql_r) * 0.90 + 0.05).repeat_interleave(4)
    su = F.silu(u_r)
    add_b = 0.5 * (su + F.silu(h_r))
    mul_b = su * h_r
    env = 1.0 + su.abs() + h_r.abs()
    curv = torch.sigmoid(phi_q(env, q) - env)
    w = (q + 0.25 * curv).clamp(0.0, 1.0)
    y_r = (1.0 - w) * add_b + w * mul_b

    y_t = fused_herm_phiq_gate(u_t, h_t, ql_t)
    fwd = (y_r - y_t).abs().max().item()
    assert fwd < 1e-5, f"herm_phiq fwd: {fwd}"

    gy = torch.randn_like(y_r)
    (y_r * gy).sum().backward()
    (y_t * gy).sum().backward()
    du = (u_r.grad - u_t.grad).abs().max().item()
    dh = (h_r.grad - h_t.grad).abs().max().item()
    dq = (ql_r.grad - ql_t.grad).abs().max().item()
    assert max(du, dh, dq) < 1e-4, f"herm_phiq bwd: du={du}, dh={dh}, dq={dq}"
    print(f"[PASS] herm_phiq_gate: fwd={fwd:.1e} du={du:.1e} dh={dh:.1e} dql={dq:.1e}", flush=True)


def test_bridge8_add_rmsnorm() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    B, T, D = 2, 32, 512
    bridges = build_canonical_bridges_8x8(torch.float32).to(dev)
    for adj in (False, True):
        for scalar_sc in (True, False):
            z_r = torch.randn(B, T, D, device=dev, requires_grad=True)
            x_r = torch.randn(B, T, D, device=dev, requires_grad=True)
            p = F.softmax(torch.randn(B, T, 5, device=dev), dim=-1)
            B_r = torch.einsum("btk,krc->btrc", p, bridges).detach().clone().requires_grad_(True)
            sc_r = (
                torch.tensor(0.35, device=dev, requires_grad=True)
                if scalar_sc
                else torch.sigmoid(torch.randn(B, T, 1, device=dev)).detach().clone().requires_grad_(True)
            )

            z_t = z_r.detach().clone().requires_grad_(True)
            x_t = x_r.detach().clone().requires_grad_(True)
            B_t = B_r.detach().clone().requires_grad_(True)
            sc_t = sc_r.detach().clone().requires_grad_(True)

            m = B_r if adj else B_r.transpose(-1, -2)
            zb = torch.matmul(z_r.view(B, T, D // 8, 8), m).view(B, T, D)
            y_r = F.rms_norm(x_r + sc_r * zb, (D,), eps=1e-6)
            y_t = fused_bridge8_add_rmsnorm(z_t, x_t, B_t, sc_t, adjoint=adj)

            fwd = (y_r - y_t).abs().max().item()
            assert fwd < 1e-5, f"bridge8 fwd adj={adj} sc={scalar_sc}: {fwd}"

            gy = torch.randn_like(y_r)
            (y_r * gy).sum().backward()
            (y_t * gy).sum().backward()
            dz = (z_r.grad - z_t.grad).abs().max().item()
            dx = (x_r.grad - x_t.grad).abs().max().item()
            dB = (B_r.grad - B_t.grad).abs().max().item()
            dsc = (sc_r.grad - sc_t.grad).abs().max().item()
            assert max(dz, dx, dB, dsc) < 1e-4, f"bridge8 bwd adj={adj} sc={scalar_sc}: dz={dz}, dx={dx}, dB={dB}, dsc={dsc}"
            print(
                f"[PASS] bridge8 (adj={str(adj):5s}, scalar={str(scalar_sc):5s}): "
                f"fwd={fwd:.1e} dz={dz:.1e} dx={dx:.1e} dB={dB:.1e} dsc={dsc:.1e}",
                flush=True,
            )


def test_gda_vanloan3x3_and_weyl8_and_ternary() -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")

    # 1. GDA Van Loan 3x3 single-loop Triton kernel
    B, H, T = 1, 8, 64
    Omega = torch.randn(B, H, T, 3, 3, device=dev)
    Omega = 0.35 * (Omega - Omega.transpose(-1, -2))
    eta_r = (torch.rand(B, H, T, device=dev) * 6.0 + 0.1).requires_grad_(True)
    gam_r = (torch.rand(B, H, T, device=dev) * 3.5 + 0.01).requires_grad_(True)
    dt_r = (torch.rand(B, H, T, device=dev) * 1.8 + 0.05).requires_grad_(True)
    e1 = torch.zeros(3, 3, device=dev)
    e1[0, 0] = 1.0
    M_r = (Omega - eta_r.detach().unsqueeze(-1).unsqueeze(-1) * e1).requires_grad_(True)
    M_t, eta_t, gam_t, dt_t = [t.detach().clone().requires_grad_(True) for t in (M_r, eta_r, gam_r, dt_r)]

    I3 = torch.eye(3, device=dev)
    al_r = torch.exp(-(gam_r * dt_r).clamp(max=20.0))
    A4 = torch.zeros(B, H, T, 4, 4, device=dev)
    A4[..., :3, :3] = dt_r.unsqueeze(-1).unsqueeze(-1) * (M_r - gam_r.unsqueeze(-1).unsqueeze(-1) * I3)
    A4[..., 3, 0] = dt_r
    W_r = _small_matrix_exp(dt_r.unsqueeze(-1).unsqueeze(-1) * M_r) - I3
    cf_r = eta_r.unsqueeze(-1) * _small_matrix_exp(A4)[..., 3, :3]
    al_t, W_t, cf_t = fused_gda_vanloan3x3(M_t, eta_t, gam_t, dt_t)
    assert max((al_r - al_t).abs().max().item(), (W_r - W_t).abs().max().item(), (cf_r - cf_t).abs().max().item()) < 2e-5
    ga, gw, gc = torch.randn_like(al_r), torch.randn_like(W_r), torch.randn_like(cf_r)
    ((al_r * ga).sum() + (W_r * gw).sum() + (cf_r * gc).sum()).backward()
    ((al_t * ga).sum() + (W_t * gw).sum() + (cf_t * gc).sum()).backward()
    assert max(
        (M_r.grad - M_t.grad).abs().max().item(),
        (eta_r.grad - eta_t.grad).abs().max().item(),
        (gam_r.grad - gam_t.grad).abs().max().item(),
        (dt_r.grad - dt_t.grad).abs().max().item(),
    ) < 1e-4
    print(f"[PASS] gda_vanloan3x3: W={(W_r-W_t).abs().max().item():.1e} dM={(M_r.grad-M_t.grad).abs().max().item():.1e}", flush=True)

    # 2. Weyl N=4 K=8 prep/out + DFT-4 Dual SwiGLU + Ternary STE
    D_in, D_hid = 512, 1344
    lin_up = StructuredTernaryLinear(D_in, 2 * D_hid, N=4, K=8, kind="weyl", seed=7).to(dev)
    x_r = torch.randn(2, 16, D_in, device=dev, requires_grad=True)
    x_t = x_r.detach().clone().requires_grad_(True)
    s_r = lin_up.in_scale[0].detach().clone().requires_grad_(True)
    s_t = lin_up.in_scale[0].detach().clone().requires_grad_(True)
    xb_r = (
        torch.matmul(F.rms_norm(x_r, (D_in,), eps=1e-6).reshape(2, 16, D_in // 8, 8) * s_r.unsqueeze(-1), lin_up.basis_T_flat)
        .reshape(2, 16, D_in // 8, 8, 8)
        .permute(0, 1, 4, 3, 2)
        .reshape(2, 16, 8, D_in)
    )
    xb_t = fused_weyl8_prep(x_t, s_t)
    assert (xb_r - xb_t).abs().max().item() < 1e-5
    go = torch.randn_like(xb_r)
    (xb_r * go).sum().backward()
    (xb_t * go).sum().backward()
    assert max((x_r.grad - x_t.grad).abs().max().item(), (s_r.grad - s_t.grad).abs().max().item()) < 1e-4

    lin_dn = StructuredTernaryLinear(D_hid, D_in, N=4, K=8, kind="weyl", seed=13).to(dev)
    zb_r = torch.randn(2, 16, 8, D_in, device=dev, requires_grad=True)
    zb_t = zb_r.detach().clone().requires_grad_(True)
    so_r = lin_dn.out_scale[0].detach().clone().requires_grad_(True)
    so_t = lin_dn.out_scale[0].detach().clone().requires_grad_(True)
    y_r = (
        torch.matmul(zb_r.reshape(2, 16, 8, D_in // 8, 8).permute(0, 1, 3, 4, 2).reshape(2, 16, D_in // 8, 64), lin_dn.basis_out_flat)
        * so_r.unsqueeze(-1)
    ).reshape(2, 16, D_in)
    y_t = fused_weyl8_out(zb_t, so_t)
    assert (y_r - y_t).abs().max().item() < 1e-5
    gy = torch.randn_like(y_r)
    (y_r * gy).sum().backward()
    (y_t * gy).sum().backward()
    assert max((zb_r.grad - zb_t.grad).abs().max().item(), (so_r.grad - so_t.grad).abs().max().item()) < 1e-4

    F_mat = build_unitary_transform_matrix(4, "dft").to(dev)
    uh_r = torch.randn(2, 16, 2 * D_hid, device=dev, requires_grad=True)
    uh_t = uh_r.detach().clone().requires_grad_(True)
    u, h = uh_r.chunk(2, dim=-1)
    u1, u2 = u.chunk(2, dim=-1)
    h1, h2 = h.chunk(2, dim=-1)
    g_r = torch.cat(
        (F.silu(u1) * h1, apply_block_inv_transform(F.silu(apply_block_transform(u2, F_mat)) * apply_block_transform(h2, F_mat), F_mat)),
        dim=-1,
    )
    g_t = fused_dft4_dual_swiglu(uh_t)
    assert (g_r - g_t).abs().max().item() < 1e-5
    gg = torch.randn_like(g_r)
    (g_r * gg).sum().backward()
    (g_t * gg).sum().backward()
    assert (uh_r.grad - uh_t.grad).abs().max().item() < 1e-4

    w_r = torch.randn(168, 4, 128, device=dev, requires_grad=True)
    w_t = w_r.detach().clone().requires_grad_(True)
    q_r = _quantize_ternary_ste(w_r)
    q_t = fused_ternary_ste(w_t, torch.float32)
    assert (q_r - q_t).abs().max().item() < 1e-5
    gq = torch.randn_like(q_r)
    (q_r * gq).sum().backward()
    (q_t * gq).sum().backward()
    assert (w_r.grad - w_t.grad).abs().max().item() == 0.0
    print("[PASS] weyl8_prep/out + dft4_dual_swiglu + ternary_ste exact parity!", flush=True)


if __name__ == "__main__":
    test_alg4_prep_and_out()
    test_herm_phiq_gate()
    test_bridge8_add_rmsnorm()
    test_gda_vanloan3x3_and_weyl8_and_ternary()
    print("\nALL RON-V5 TRITON KERNEL PARITY GATES PASSED!", flush=True)


def bench_fused_ron_v5_d512() -> None:
    from benchmarks.eval_round49_d512_championship import build_model, _make_opt

    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    m = build_model("post_transformer_120u", dev)
    s = m.honest_summary()
    print(
        f"\n[RON-v5 d=512 12->24] Params={s['trainable_params']/1e6:.2f}M | "
        f"Deployed={s['deployed_mb']:.2f} MB | FFN={s['ffn_deployed_mb']:.2f} MB",
        flush=True,
    )

    m.eval()
    x1 = torch.randint(0, 49152, (1, 32), device=dev)
    x2 = x1.clone()
    x2[:, 16:] = torch.randint(0, 49152, (1, 16), device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l1, _, _ = m(x1)
        l2, _, _ = m(x2)
    ce = (l1[:, :16] - l2[:, :16]).abs().max().item()
    print(f"[PASS] Full 12->24 Fused Causality={ce:.2e}", flush=True)
    assert ce < 1e-3

    m.train()
    opt = _make_opt(m, 1e-3)
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    sx = torch.randint(0, 49152, (1, 512), device=dev)
    sy = torch.randint(0, 49152, (1, 512), device=dev)
    st = torch.cuda.Stream(dev)
    st.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(st):
        for _ in range(3):
            opt.zero_grad(set_to_none=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = m(sx, sy, sync_stats=False)
                (loss * 0.125).backward()
    torch.cuda.current_stream(dev).wait_stream(st)
    torch.cuda.synchronize(dev)

    cg = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=False)
    with torch.cuda.graph(cg):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss_g, _ = m(sx, sy, sync_stats=False)
            (loss_g * 0.125).backward()
    torch.cuda.synchronize(dev)
    print("[PASS] Fused RON-v5 CUDA Graph captured cleanly!", flush=True)

    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    steps = 25
    for _ in range(steps):
        opt.zero_grad(set_to_none=False)
        for _ in range(8):
            cg.replay()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    toks = steps * 8 * 512
    peak = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
    print(
        f"[BENCH] FUSED RON-v5 d=512 12->24: {toks/dt:.1f} tok/s "
        f"(vs 2043.0 unfused R49-3 -> {toks/dt/2043.0:.2f}x!) | Peak VRAM={peak:.1f} MB (vs 867 MB)",
        flush=True,
    )
