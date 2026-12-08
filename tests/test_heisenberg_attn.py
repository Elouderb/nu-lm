"""CPU verification tests for Round 37 Heisenberg GQA & Heisenberg MultiRes Sliding-Conv CSA."""

from __future__ import annotations

import torch

from ron.heisenberg_attn import HeisenbergGQAMixer, HeisenbergMultiResCSA
from ron.mixers import CausalSDPAMixer, build_rope_cache


def test_heisenberg_gqa_identity_causality_and_grads() -> None:
    torch.manual_seed(0)
    B, T, D, H, Hkv = 2, 24, 64, 4, 2  # head_dim=16 (divisible by 2N=8)
    cos, sin = build_rope_cache(T, D // H, torch.device("cpu"), torch.float32)

    # 1. Exact recovery of vanilla CausalSDPAMixer when haa_alpha=0!
    base = CausalSDPAMixer(D, H, n_kv_heads=Hkv)
    hgqa = HeisenbergGQAMixer(D, H, n_kv_heads=Hkv, mode="token_gated", N=4, K=8)
    kv_dim = Hkv * (D // H)
    with torch.no_grad():
        qw, kw, vw = base.qkv.weight.split([D, kv_dim, kv_dim], dim=0)
        hgqa.q_proj.weight.copy_(qw)
        hgqa.k_proj.weight.copy_(kw)
        hgqa.v_proj.weight.copy_(vw)
        hgqa.o_proj.weight.copy_(base.o_proj.weight)
        hgqa.haa_alpha.zero_()
    x = torch.randn(B, T, D)
    y0, _ = base(x, cos=cos, sin=sin)
    y1, _ = hgqa(x, cos=cos, sin=sin)
    err = (y0 - y1).abs().max().item()
    assert err < 1e-6, f"HeisenbergGQA(alpha=0) != CausalSDPA: {err}"
    print(f"[PASS] HeisenbergGQAMixer(alpha=0) == CausalSDPAMixer: max_err={err:.2e}")

    # 2. Causality=0.00e+00 & finite grads across ALL 4 GQA modes!
    for mode, dk in (("group_diverse", "weyl"), ("token_gated", "weyl"), ("token_gated", "rand_perm"), ("phiq_weyl", "weyl")):
        m = HeisenbergGQAMixer(D, H, n_kv_heads=Hkv, mode=mode, N=4, K=8, dict_kind=dk)
        if m.local_conv is not None:
            with torch.no_grad():
                m.local_conv.weight.normal_(std=0.05)
        x1 = torch.randn(B, T, D, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, T // 2 :] = torch.randn(B, T - T // 2, D)
        o1, _ = m(x1, cos=cos, sin=sin)
        o2, _ = m(x2, cos=cos, sin=sin)
        c_err = (o1[:, : T // 2] - o2[:, : T // 2]).abs().max().item()
        assert c_err < 1e-6, f"GQA({mode}) causality={c_err}"
        o1.sum().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {mode}.{n}"
        print(f"[PASS] HeisenbergGQAMixer({mode:13s}, {dk:9s}) causality={c_err:.2e} & grads finite")


def test_heisenberg_mres_csa_causality_and_grads() -> None:
    torch.manual_seed(1)
    B, T, D, H, Hkv = 2, 32, 64, 4, 2
    cos, sin = build_rope_cache(T, D // H, torch.device("cpu"), torch.float32)

    for haa_mode, K in (("explicit_local", 4), ("token_gated", 8)):
        m = HeisenbergMultiResCSA(D, H, n_kv_heads=Hkv, local_w=8, strides=(4, 8), haa_mode=haa_mode, N=4, K=K)
        with torch.no_grad():
            m.k_fine2.weight.normal_(std=0.05)
            m.k_fine4.weight.normal_(std=0.05)
        x1 = torch.randn(B, T, D, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, T // 2 :] = torch.randn(B, T - T // 2, D)
        o1, _ = m(x1, cos=cos, sin=sin)
        o2, _ = m(x2, cos=cos, sin=sin)
        c_err = (o1[:, : T // 2] - o2[:, : T // 2]).abs().max().item()
        assert c_err < 1e-6, f"CSA({haa_mode}) causality={c_err}"
        o1.sum().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad CSA({haa_mode}).{n}"
        print(f"[PASS] HeisenbergMultiResCSA({haa_mode:14s}, K={K}) causality={c_err:.2e} & grads finite")


if __name__ == "__main__":
    test_heisenberg_gqa_identity_causality_and_grads()
    test_heisenberg_mres_csa_causality_and_grads()
    print("\nALL ROUND 37 HEISENBERG GQA & CSA VERIFICATION TESTS PASSED!")
