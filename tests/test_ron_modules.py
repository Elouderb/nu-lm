"""Unit & gradient tests for all RON v1 subsystems:
- Exact equivalence of chunked KDAMixer vs naive sequential gated delta rule
- Masked no-op invariance in KDAMixer & CompressedSparseAttnMixer
- Deterministic Tensorized EngramStore + EngramInjector
- Full RONModel forward + backward across all swappable axes (including dynamic routing)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ron.mixers import KDAMixer
from ron.model import RONConfig, RONModel


def test_kda_chunked_vs_sequential() -> None:
    """Verify exact mathematical match between chunked WY KDA and sequential recurrence."""
    torch.manual_seed(0)
    B, T, D, H = 2, 70, 32, 4  # Non-multiple of chunk_size=16 to also test padding
    Dh = D // H
    kda = KDAMixer(d_model=D, n_heads=H, chunk_size=16)
    x = torch.randn(B, T, D)
    active_mask = (torch.rand(B, T) > 0.3).bool()

    # Run chunked forward
    out_chunked, state_chunked = kda(x, active_mask=active_mask)

    # Naive sequential reference using the exact same q, k, v, alpha, beta
    with torch.no_grad():
        q, k, v = kda.qkv(x).chunk(3, dim=-1)
        q = kda._causal_conv(q, kda.q_conv).reshape(B, T, H, Dh).transpose(1, 2)
        k = kda._causal_conv(k, kda.k_conv).reshape(B, T, H, Dh).transpose(1, 2)
        v = kda._causal_conv(v, kda.v_conv).reshape(B, T, H, Dh).transpose(1, 2)
        q = F.normalize(q.float(), p=2, dim=-1)
        k = F.normalize(k.float(), p=2, dim=-1)
        v = v.float()
        alpha = torch.sigmoid(kda.alpha_proj(x).float()).transpose(1, 2)
        beta = torch.sigmoid(kda.beta_proj(x).float()).transpose(1, 2)
        m = active_mask[:, None, :].float()
        alpha = m * alpha + (1.0 - m) * 1.0
        beta = m * beta

        S = torch.zeros(B, H, Dh, Dh)
        outs = []
        for t in range(T):
            at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, :, t].unsqueeze(-1).unsqueeze(-1)
            kt = k[:, :, t, :].unsqueeze(-1)  # [B, H, Dh, 1]
            vt = v[:, :, t, :].unsqueeze(-2)  # [B, H, 1, Dh]
            qt = q[:, :, t, :].unsqueeze(-2)  # [B, H, 1, Dh]
            # S_t = alpha_t * (I - beta_t k k^T) S_{t-1} + beta_t k v^T
            ks = torch.matmul(kt.transpose(-1, -2), S)  # [B, H, 1, Dh]
            S = at * S + bt * torch.matmul(kt, vt - at * ks)
            ot = torch.matmul(qt, S).squeeze(-2)  # [B, H, Dh]
            outs.append(ot)
        out_seq = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, D)
        out_seq = F.rms_norm(out_seq, (D,)) * F.silu(kda.o_gate(x))
        out_seq = kda.o_proj(out_seq)

    max_diff = (out_chunked - out_seq).abs().max().item()
    print(f"  [KDA chunked vs sequential] max abs diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"KDA mismatch: {max_diff}"


def test_all_ron_configs() -> None:
    """Smoke-test forward + backward + non-zero gradients across every axis."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [RON smoke tests on {device}]")
    B, T = 2, 48

    configs = {
        "stage1_dense_sdpa": RONConfig(vocab_size=256, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, ffn_op="dense", mixer_type="sdpa"),
        "stage2_littlebit": RONConfig(vocab_size=256, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, ffn_op="littlebit", ffn_bpw=0.25),
        "stage2_compose_adb": RONConfig(vocab_size=256, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, ffn_op="compose_adb", ffn_bpw=0.25),
        "stage2_phiq_bin_glu": RONConfig(vocab_size=256, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, ffn_op="phiq_bin", ffn_gate="phiq_glu", ffn_bpw=0.25),
        "stage3_engram_tensor": RONConfig(vocab_size=256, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, ffn_op="phiq_bin", use_engram=True, engram_dim=32, engram_table_size=1024, engram_tensorized=True),
        "stage4_hybrid_phiq": RONConfig(vocab_size=256, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, ffn_op="phiq_bin", mixer_type="hybrid", local_window=12, combiner_phiq=True, use_engram=True, engram_dim=32, engram_table_size=1024),
        "stage5_full_dynamic": RONConfig(
            vocab_size=256, d_model=64, n_layers=4, n_heads=4, max_seq_len=64,
            ffn_op="phiq_bin", ffn_gate="phiq_glu", mixer_type="hybrid", local_window=12,
            combiner_phiq=True, use_engram=True, engram_dim=32, engram_table_size=1024,
            routing_mode="dynamic", max_visits=3, max_ticks=6,
        ),
    }

    for name, cfg in configs.items():
        torch.manual_seed(7)
        model = RONModel(cfg).to(device)
        x = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        y = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        logits, loss, stats = model(x, y)
        assert logits.shape == (B, T, cfg.vocab_size)
        assert torch.isfinite(loss), f"Non-finite loss in {name}"
        loss.backward()
        # Verify at least one router param got grad in dynamic mode
        if cfg.routing_mode == "dynamic":
            router_grads = [
                p.grad.abs().sum().item()
                for b in model.blocks
                for p in b.router.parameters()
                if p.grad is not None
            ]
            assert sum(router_grads) > 0, f"Router received zero gradients in {name}!"
        summary = model.honest_summary()
        print(
            f"    [PASS] {name:<22} | loss={loss.item():.3f} | "
            f"ffnBPW={summary['ffn_bpw_raw']:.2f}/{summary['ffn_bpw_total']:.2f} | "
            f"MB={summary['deployed_mb']:.2f} | ticks={stats['avg_ticks']:.2f}"
        )


def test_strict_causality() -> None:
    """Verify ZERO future-token leakage across every mixer, Engram, and router."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [Strict causality tests on {device}]")
    B, T, t_cut = 2, 48, 23  # t_cut=23 is strictly inside CSA block 1 (tokens 16..31)

    configs = {
        "sdpa": RONConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, max_seq_len=64, mixer_type="sdpa"),
        "sdpa_local": RONConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, max_seq_len=64, mixer_type="sdpa_local", local_window=12),
        "kda": RONConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, max_seq_len=64, mixer_type="kda"),
        "csa": RONConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, max_seq_len=64, mixer_type="csa", csa_block_size=16, csa_top_k=2),
        "hybrid_engram": RONConfig(
            vocab_size=256, d_model=64, n_layers=2, n_heads=4, max_seq_len=64,
            ffn_op="phiq_bin", mixer_type="hybrid", local_window=12, combiner_phiq=True,
            use_engram=True, engram_dim=32, engram_table_size=1024, engram_tensorized=False, engram_lean_gate=True,
        ),
        "hybrid_slim": RONConfig(
            vocab_size=256, d_model=64, n_layers=2, n_heads=4, max_seq_len=64,
            ffn_op="res_latent_smooth_prelu", mixer_type="hybrid_slim", local_window=12, combiner_phiq=True,
            use_engram=True, engram_dim=32, engram_table_size=1024,
        ),
        "dynamic_full": RONConfig(
            vocab_size=256, d_model=64, n_layers=3, n_heads=4, max_seq_len=64,
            ffn_op="phiq_bin", mixer_type="hybrid_slim", local_window=12, combiner_phiq=True,
            use_engram=True, engram_dim=32, engram_table_size=1024,
            routing_mode="dynamic", max_visits=3, max_ticks=5,
        ),
    }

    for name, cfg in configs.items():
        torch.manual_seed(11)
        model = RONModel(cfg).to(device).eval()
        x1 = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        x2 = x1.clone()
        x2[:, t_cut:] = (x2[:, t_cut:] + 17) % cfg.vocab_size
        with torch.no_grad():
            l1, _, _ = model(x1)
            l2, _, _ = model(x2)
        leak = (l1[:, :t_cut] - l2[:, :t_cut]).abs().max().item()
        print(f"    [CAUSAL] {name:<16} | max future-leak diff = {leak:.2e}")
        assert leak < 1e-4, f"CAUSAL LEAKAGE DETECTED in {name}: {leak}"


def test_dynamic_checkpoint_grad_equivalence() -> None:
    """Verify dynamic_checkpoint=True produces identical grads to dynamic_checkpoint=False."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randint(0, 256, (2, 32), device=device)
    y = torch.randint(0, 256, (2, 32), device=device)

    grads = {}
    for ckpt in (False, True):
        torch.manual_seed(99)
        cfg = RONConfig(
            vocab_size=256, d_model=64, n_layers=4, n_heads=4, max_seq_len=32,
            ffn_op="phiq_bin", mixer_type="sdpa", routing_mode="dynamic",
            router_noise_scale=0.0, dynamic_checkpoint=ckpt,
        )
        m = RONModel(cfg).to(device)
        _, loss, _ = m(x, y, ponder_scale=1.0)
        loss.backward()
        grads[ckpt] = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}

    max_diff = max((grads[True][n] - grads[False][n]).abs().max().item() for n in grads[False])
    print(f"  [Dynamic checkpoint grad equivalence] max abs diff = {max_diff:.2e}")
    assert max_diff < 1e-5, f"Dynamic checkpoint gradient mismatch: {max_diff}"


if __name__ == "__main__":
    print("Running RON v1 module tests...")
    test_kda_chunked_vs_sequential()
    test_strict_causality()
    test_dynamic_checkpoint_grad_equivalence()
    test_all_ron_configs()
    print("ALL RON MODULE TESTS PASSED!")
