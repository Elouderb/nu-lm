"""Verification & budget audit for the 24-layer Bookend GQA RON architecture.

Checks:
1. Exact 24-layer topology:
   - 4 Full Attention GQA layers at [0, 11, 12, 23]
   - 10 Coupled Mamba-3 -> CSA layers on remaining even layers [2, 4, 6, 8, 10, 14, 16, 18, 20, 22]
   - 10 Coupled KDA -> DSA layers on remaining odd layers  [1, 3, 5, 7, 9, 13, 15, 17, 19, 21]
   - 6 Engram injections on first 6 even layers [0, 2, 4, 6, 8, 10]
2. Exact parameter & deployed-MB audit for candidate 24L widths (d=512, 1024, 1152, 1280).
3. Backward compatibility: n_kv_heads=None matches legacy MHA qkv layout bit-for-bit.
4. Real CUDA BF16 forward/backward + finite grads on 24L 500M scale (with grad_checkpoint)
   AND strict 0.00e+00 future-token causality + CUDA Graph capture compatibility on 24L small.
"""

import torch

from ron.mixers import (
    CausalSDPAMixer,
    CausalSWASDPAMixer,
    CoupledKDADSAMixer,
    CoupledMamba3CSAMixer,
)
from ron.model import RONConfig, RONModel


EXPECTED_GQA = [0, 11, 12, 23]
EXPECTED_CSA_MAMBA3 = [2, 4, 6, 8, 10, 14, 16, 18, 20, 22]
EXPECTED_KDA_DSA = [1, 3, 5, 7, 9, 13, 15, 17, 19, 21]
EXPECTED_ENGRAM = [0, 2, 4, 6, 8, 10]


def verify_topology(model: RONModel, expected_kv_heads: int) -> None:
    assert len(model.blocks) == 24, f"Expected 24 layers, got {len(model.blocks)}"
    gqa_layers, csa_mamba_layers, kda_dsa_layers, engram_layers = [], [], [], []
    for idx, blk in enumerate(model.blocks):
        if isinstance(blk.mixer, CausalSDPAMixer):
            assert blk.mixer.n_kv_heads == expected_kv_heads, (
                f"Layer {idx}: expected n_kv_heads={expected_kv_heads}, got {blk.mixer.n_kv_heads}"
            )
            gqa_layers.append(idx)
        elif isinstance(blk.mixer, CoupledMamba3CSAMixer):
            csa_mamba_layers.append(idx)
        elif isinstance(blk.mixer, CoupledKDADSAMixer):
            kda_dsa_layers.append(idx)
        else:
            raise AssertionError(f"Unexpected mixer at layer {idx}: {type(blk.mixer)}")
        if blk.engram_inj is not None:
            engram_layers.append(idx)

    assert gqa_layers == EXPECTED_GQA, f"GQA mismatch: {gqa_layers} != {EXPECTED_GQA}"
    assert csa_mamba_layers == EXPECTED_CSA_MAMBA3, (
        f"CSA+Mamba3 mismatch: {csa_mamba_layers} != {EXPECTED_CSA_MAMBA3}"
    )
    assert kda_dsa_layers == EXPECTED_KDA_DSA, (
        f"KDA+DSA mismatch: {kda_dsa_layers} != {EXPECTED_KDA_DSA}"
    )
    assert engram_layers == EXPECTED_ENGRAM, (
        f"Engram mismatch: {engram_layers} != {EXPECTED_ENGRAM}"
    )


def verify_mha_compat() -> None:
    """Ensure CausalSDPAMixer & CausalSWASDPAMixer with n_kv_heads=None keep exact 3*D qkv layout."""
    torch.manual_seed(0)
    m = CausalSDPAMixer(256, 4)
    assert m.qkv.weight.shape == (768, 256)
    assert m.n_kv_heads == 4
    swa = CausalSWASDPAMixer(256, 4, window=64)
    assert swa.qkv.weight.shape == (768, 256)
    assert swa.n_kv_heads == 4

    # Verify split matches legacy reshape(B, T, 3, H, Dh).unbind(2) bit-for-bit
    x = torch.randn(2, 16, 256)
    qkv = m.qkv(x)
    q1, k1, v1 = qkv.split([256, 256, 256], dim=-1)
    q2, k2, v2 = qkv.reshape(2, 16, 3, 4, 64).unbind(dim=2)
    assert torch.equal(q1.reshape(2, 16, 4, 64), q2)
    assert torch.equal(k1.reshape(2, 16, 4, 64), k2)
    assert torch.equal(v1.reshape(2, 16, 4, 64), v2)
    print("[PASS] MHA checkpoint layout backward compatibility: bit-for-bit identical")


def audit_widths() -> None:
    print("\n=== 24-Layer Bookend GQA Width & Parameter Budget Audit (SmolLM2 49,152 vocab) ===")
    candidates = [
        ("24L-small (local)", 512, 8, 2, 65536),
        ("24L-d1024 (4:1 GQA)", 1024, 16, 4, 262144),
        ("24L-d1152 (3:1 GQA)", 1152, 18, 6, 262144),
        ("24L-d1280 (5:1 GQA)", 1280, 20, 4, 262144),
    ]
    for label, d, nh, nkv, eng_sz in candidates:
        cfg = RONConfig(
            vocab_size=49152,
            d_model=d,
            n_layers=24,
            n_heads=nh,
            n_kv_heads=nkv,
            max_seq_len=2048,
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=eng_sz,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
        )
        m = RONModel(cfg)
        verify_topology(m, expected_kv_heads=nkv)
        s = m.honest_summary()

        cfg_dense = RONConfig(**{**cfg.__dict__, "ffn_op": "dense"})
        sd = RONModel(cfg_dense).honest_summary()

        gqa_ratio = nh // nkv
        print(
            f"  {label:22s} | d={d:4d} h={cfg.ffn_hidden_dim():4d} H={nh:2d}/{nkv} ({gqa_ratio}:1) "
            f"| params={s['trainable_params']/1e6:6.1f}M "
            f"| BitNet={s['deployed_mb']:6.1f} MB (FFN {s['ffn_deployed_mb']:5.1f} MB, Eng {s['engram_table_mb']:4.1f} MB) "
            f"| Dense={sd['deployed_mb']:6.1f} MB ({sd['deployed_mb']/s['deployed_mb']:.2f}x)"
        )
        del m


def test_gpu_causality_and_cudagraph() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 1. Strict 0.00e+00 causality & CUDA Graph capture on 24L small (d=384, H=6, Hkv=2)
    cfg_small = RONConfig(
        vocab_size=49152,
        d_model=384,
        n_layers=24,
        n_heads=6,
        n_kv_heads=2,
        max_seq_len=256,
        ffn_op="ternary_158",
        mixer_type="ron_v2_bookend_gqa",
        local_window=12,
        combiner_phiq=True,
        use_engram=True,
        engram_tensorized=False,
        engram_dim=64,
        engram_table_size=8192,
        engram_lean_gate=True,
        engram_layers=[0, 2, 4, 6, 8, 10],
        routing_mode="static",
    )
    model = RONModel(cfg_small).to(device).eval()
    verify_topology(model, expected_kv_heads=2)

    # Causality check: mutate tokens [64:] and confirm logits[:, :64] change by exact 0.00e+00
    x1 = torch.randint(0, 49152, (2, 128), device=device)
    x2 = x1.clone()
    x2[:, 64:] = torch.randint(0, 49152, (2, 64), device=device)
    with torch.no_grad():
        l1, _, _ = model(x1)
        l2, _, _ = model(x2)
    max_diff = (l1[:, :64] - l2[:, :64]).abs().max().item()
    assert max_diff == 0.0, f"Causality violation! max_diff={max_diff:.3e}"
    print(f"[PASS] 24L Bookend GQA strict causality: max_diff = {max_diff:.2e}")

    # Also check CausalSWASDPAMixer with GQA both T <= window and T > window
    swa_gqa = CausalSWASDPAMixer(384, 6, window=32, n_kv_heads=2).to(device=device, dtype=torch.bfloat16).eval()
    cos, sin = model._get_rope(64, device, torch.bfloat16)
    h1 = torch.randn(2, 64, 384, device=device, dtype=torch.bfloat16)
    h2 = h1.clone()
    h2[:, 40:, :] = torch.randn(2, 24, 384, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        o1, _ = swa_gqa(h1, cos, sin)
        o2, _ = swa_gqa(h2, cos, sin)
    swa_diff = (o1[:, :40] - o2[:, :40]).abs().max().item()
    assert swa_diff == 0.0, f"SWA-GQA causality violation: {swa_diff:.3e}"
    print(f"[PASS] CausalSWASDPAMixer GQA (T>W) causality: max_diff = {swa_diff:.2e}")

    # CUDA Graph capture test for training forward+backward with enable_gqa=True!
    model.train()
    static_x = torch.randint(0, 49152, (2, 128), device=device)
    static_y = torch.randint(0, 49152, (2, 128), device=device)
    # Warmup on side stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(static_x, targets=static_y, sync_stats=False)
            loss.backward()
    torch.cuda.current_stream().wait_stream(s)
    model.zero_grad(set_to_none=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, g_loss, _ = model(static_x, targets=static_y, sync_stats=False)
        g_loss.backward()
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(g_loss).item(), "Non-finite loss in CUDA Graph replay!"
    print(f"[PASS] 24L Bookend GQA CUDA Graph capture & replay: loss={g_loss.item():.4f}")

    del model, g, s, swa_gqa
    torch.cuda.empty_cache()

    # 2. Full 24L 500M-scale BF16 forward+backward with grad_checkpoint on 8 GB RTX 3070
    torch.cuda.reset_peak_memory_stats(device)
    cfg_500m = RONConfig(
        vocab_size=49152,
        d_model=1280,
        n_layers=24,
        n_heads=20,
        n_kv_heads=4,
        max_seq_len=2048,
        ffn_op="ternary_158",
        mixer_type="ron_v2_bookend_gqa",
        local_window=12,
        combiner_phiq=True,
        use_engram=True,
        engram_tensorized=False,
        engram_dim=64,
        engram_table_size=262144,
        engram_lean_gate=True,
        engram_layers=[0, 2, 4, 6, 8, 10],
        routing_mode="static",
        grad_checkpoint=True,
    )
    m500 = RONModel(cfg_500m).to(device=device, dtype=torch.bfloat16)
    verify_topology(m500, expected_kv_heads=4)

    x_big = torch.randint(0, 49152, (1, 1024), device=device)
    y_big = torch.randint(0, 49152, (1, 1024), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, loss_big, _ = m500(x_big, targets=y_big)
    loss_big.backward()
    torch.cuda.synchronize()

    n_grad = 0
    for name, p in m500.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        n_grad += 1

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    print(
        f"[PASS] 24L 500M BF16 fwd+bwd (T=1024, grad_ckpt): loss={loss_big.item():.4f}, "
        f"all {n_grad}/{n_grad} param grads finite, peak VRAM={peak_mb:.1f} MB"
    )


    from train import get_preset
    for pname, exp_kv in [("ron_v2_24l_small", 2), ("ron_v2_24l_460m", 6), ("ron_v2_24l_500m", 4)]:
        pcfg = get_preset(pname, seq_len=512, d_model=512, n_layers=8, n_heads=8, bpw=0.25)
        pcfg.vocab_size = 49152
        pm = RONModel(pcfg)
        verify_topology(pm, expected_kv_heads=exp_kv)
        del pm
    print("[PASS] train.py presets verified: ron_v2_24l_small, ron_v2_24l_460m, ron_v2_24l_500m")


if __name__ == "__main__":
    verify_mha_compat()
    audit_widths()
    test_gpu_causality_and_cudagraph()
    print("\nALL 24L BOOKEND GQA CHECKS PASSED.")
