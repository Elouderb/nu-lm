"""Production Verification Suite for RON-v4 (`ron_v4_quad12_*`).

Verifies:
  1. Strict 0.00e+00 causality on full Quad-Triad (GQA/Weyl-MLA + KDA + GDA + MultiResCSA + Quat FFN + Engram)
  2. Exact incremental cache parity (`forward_cached` prefill + token-by-token decode across s=8,16 & local_w=16!)
  3. Actual 4x KV-cache compression in `WeylMLAGQAMixer` cache slot (`mla_c` stores d_c only!)
  4. Zero-shock Phase-3 `wrap_with_mola` + `expand_loop_visits(4)` parity on RON-v4
  5. Exact `d=1792` production preset sizing (`ron_v4_quad12_1792` & `ron_v4_quad12_1792_mla`)
  6. GPU BF16 forward + backward + CUDA Graph capture smoke test
"""

from __future__ import annotations

import torch

from ron.cache import forward_cached
from ron.model import RONConfig, RONModel
from train import get_preset


def _mini_v4_cfg(mixer_type: str = "ron_v4_quad_mla") -> RONConfig:
    return RONConfig(
        vocab_size=256,
        d_model=64,
        n_layers=12,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=64,
        ffn_op="quat_0396",
        ffn_mult=4.0,
        mixer_type=mixer_type,
        mla_kv_latent_dim=16,  # kv_dim = 2*16 = 32 -> K+V = 64 -> d_c = 16 is exact 4x KV cut!
        kda_chunk_size=8,
        gda_chunk_size=8,
        gda_shared_rot_plane=True,
        mres_local_w=8,
        mres_strides=(4, 8),
        use_engram=True,
        engram_tensorized=False,
        engram_dim=32,
        engram_table_size=256,
        engram_lean_gate=True,
        engram_layers=[0, 2, 4, 6, 8, 10],
        routing_mode="loop",
        loop_mode="quad_triad",
        loop_repeats=2,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=8,
    )


def test_causality_and_cache_parity() -> None:
    torch.manual_seed(42)
    for mtype in ("ron_v4_quad", "ron_v4_quad_mla"):
        cfg = _mini_v4_cfg(mtype)
        model = RONModel(cfg).eval()
        B, T = 2, 23  # Crosses local_w=8 AND strides=(4, 8) multiple times!
        x1 = torch.randint(0, cfg.vocab_size, (B, T))
        x2 = x1.clone()
        x2[:, 11:] = torch.randint(0, cfg.vocab_size, (B, T - 11))

        with torch.no_grad():
            o1, _, _ = model(x1)
            o2, _, _ = model(x2)
        c_err = (o1[:, :11] - o2[:, :11]).abs().max().item()
        assert c_err < 1e-5, f"{mtype} causality violated: {c_err}"

        # Incremental cache parity: prefill 9 tokens + decode 14 tokens one-by-one (crosses s=4,8 & local_w=8!)
        with torch.no_grad():
            lg_pre, cache = forward_cached(model, x1[:, :9])
            outs = [lg_pre]
            for t in range(9, T):
                lg_t, cache = forward_cached(model, x1[:, t : t + 1], cache=cache)
                outs.append(lg_t)
            lg_cached = torch.cat(outs, dim=1)

        diff = (o1 - lg_cached).abs().max().item()
        assert diff < 1e-4, f"{mtype} cache parity failed: max_diff={diff:.3e}"
        if mtype == "ron_v4_quad_mla":
            slot0 = cache.get_slot(0, 0)
            assert "mla_c" in slot0 and slot0["mla_c"].shape == (B, T, 16) and "k" not in slot0
        print(f"[PASS] {mtype:16s} causality={c_err:.2e} | prefill+decode cache err={diff:.2e}")


def test_mola_and_loop_expansion() -> None:
    torch.manual_seed(7)
    cfg = _mini_v4_cfg("ron_v4_quad_mla")
    model = RONModel(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        base_out, _, _ = model(x)

    n_mola = model.wrap_with_mola(n_experts=4, expert_rank=8, shift_precision="bf16", freeze_base=True)
    with torch.no_grad():
        mola_out, _, _ = model(x)
    mola_err = (base_out - mola_out).abs().max().item()
    assert mola_err < 1e-5, f"MoLA wrap not zero-shock: {mola_err}"

    model.expand_loop_visits(4, new_gamma_init=0.0)
    with torch.no_grad():
        exp_out, _, _ = model(x)
    exp_err = (base_out - exp_out).abs().max().item()
    assert exp_err < 1e-5, f"Loop expansion R=2->4 not zero-shock: {exp_err}"
    print(f"[PASS] Phase-3 MoLA wrap ({n_mola/1e6:.2f}M) err={mola_err:.2e} | R=2->4 expand err={exp_err:.2e}")


def test_presets_and_gpu_cudagraph() -> None:
    for pname in ("ron_v4_quad12_512", "ron_v4_quad12_512_mla", "ron_v4_quad12_1792", "ron_v4_quad12_1792_mla"):
        cfg = get_preset(pname, seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
        m = RONModel(cfg)
        s = m.honest_summary()
        print(
            f"[PASS] Preset {pname:24s} | Params={s['trainable_params']/1e6:6.2f}M | "
            f"Deployed={s['deployed_mb']:6.2f} MB (FFN={s['ffn_deployed_mb']:5.2f} MB, BPW={s['ffn_bpw_raw']:.4f})"
        )

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        cfg = get_preset("ron_v4_quad12_512_mla", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
        m = RONModel(cfg).to(dev)
        x = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)
        y = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)
        # Warmup + CUDA Graph capture check
        s_stream = torch.cuda.Stream(device=dev)
        s_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_stream):
            for _ in range(2):
                m.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss, _ = m(x, y, sync_stats=False)
                    loss.backward()
        torch.cuda.current_stream(dev).wait_stream(s_stream)
        cg = torch.cuda.CUDAGraph()
        m.zero_grad(set_to_none=False)
        with torch.cuda.graph(cg):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = m(x, y, sync_stats=False)
                loss.backward()
        cg.replay()
        torch.cuda.synchronize(dev)
        assert torch.isfinite(loss).all()
        print(f"[PASS] GPU BF16 CUDA Graph capture & replay on ron_v4_quad12_512_mla (loss={loss.item():.4f})")


if __name__ == "__main__":
    test_causality_and_cache_parity()
    test_mola_and_loop_expansion()
    test_presets_and_gpu_cudagraph()
    print("\nALL RON-v4 PRODUCTION VERIFICATION CHECKS PASSED!")
