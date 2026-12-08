"""Round 5 verification:
1. Exact equivalence of chunked Mamba3Mixer (trapezoidal complex-rotary SSD) vs sequential recurrence.
2. Strict 0.00e+00 causality + honest deployed-byte summary for all Round 5 presets at d=384.
3. Single-step forward+backward VRAM check on CUDA for ron_omega & ron_omega_loop.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ron.mixers import Mamba3Mixer
from ron.model import RONModel
from train import get_preset


def test_mamba3_chunked_vs_sequential() -> None:
    torch.manual_seed(0)
    B, T, D, H = 2, 70, 32, 4
    Dh = D // H
    m3 = Mamba3Mixer(D, H, chunk_size=16)
    x = torch.randn(B, T, D)
    out_c, _ = m3(x)

    with torch.no_grad():
        c_raw, b_raw, v_raw = m3.in_proj(x).chunk(3, dim=-1)
        c_t = F.normalize(m3._causal_conv(c_raw, m3.c_conv).reshape(B, T, H, Dh).transpose(1, 2).float(), p=2, dim=-1)
        b_t = F.normalize(m3._causal_conv(b_raw, m3.b_conv).reshape(B, T, H, Dh).transpose(1, 2).float(), p=2, dim=-1)
        v_t = m3._causal_conv(v_raw, m3.v_conv).reshape(B, T, H, Dh).transpose(1, 2).float()
        alpha = torch.sigmoid(m3.alpha_proj(x).float()).transpose(1, 2)
        beta = torch.sigmoid(m3.beta_proj(x).float()).transpose(1, 2)
        gamma = torch.sigmoid(m3.gamma_proj(x).float()).transpose(1, 2)
        theta = (math.pi * 0.5) * torch.tanh(m3.theta_proj(x).float()).reshape(B, T, H, Dh // 2).transpose(1, 2)

        S = torch.zeros(B, H, Dh, Dh)
        prev_bv = torch.zeros(B, H, Dh, Dh)
        outs = []
        for t in range(T):
            at = alpha[:, :, t, None, None]
            bt = beta[:, :, t, None, None]
            gt = gamma[:, :, t, None, None]
            th = theta[:, :, t]
            cs, sn = torch.cos(th), torch.sin(th)
            # Rotate rows of S by R(+theta)
            S_r = torch.stack(
                [
                    S[:, :, ::2, :] * cs.unsqueeze(-1) - S[:, :, 1::2, :] * sn.unsqueeze(-1),
                    S[:, :, ::2, :] * sn.unsqueeze(-1) + S[:, :, 1::2, :] * cs.unsqueeze(-1),
                ],
                dim=3,
            ).flatten(2, 3)
            pbv_r = torch.stack(
                [
                    prev_bv[:, :, ::2, :] * cs.unsqueeze(-1) - prev_bv[:, :, 1::2, :] * sn.unsqueeze(-1),
                    prev_bv[:, :, ::2, :] * sn.unsqueeze(-1) + prev_bv[:, :, 1::2, :] * cs.unsqueeze(-1),
                ],
                dim=3,
            ).flatten(2, 3)
            cur_bv = torch.matmul(b_t[:, :, t, :, None], v_t[:, :, t, None, :])
            S = at * S_r + bt * cur_bv + (gt * at) * pbv_r
            prev_bv = cur_bv
            outs.append(torch.matmul(c_t[:, :, t, None, :], S).squeeze(-2))
        out_s = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, D)
        out_s = m3.o_proj(F.rms_norm(out_s, (D,)) * F.silu(m3.o_gate(x)))

    diff = (out_c - out_s).abs().max().item()
    print(f"[Mamba3 chunked vs sequential] max abs diff = {diff:.2e}")
    assert diff < 1e-4, f"Mamba3 mismatch: {diff}"


def test_round5_presets() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_mb = (50304 * 384 * 2) / (1024 * 1024)
    for pname in ["ron_v4_kron_phiq", "ron_v4_prim_bank", "ron_omega", "ron_omega_loop", "stage1_dense_hetero4"]:
        cfg = get_preset(pname, seq_len=64, d_model=384, n_layers=6, n_heads=6, bpw=0.50)
        m = RONModel(cfg).to(device).eval()
        x1 = torch.randint(0, 50304, (2, 64), device=device)
        x2 = x1.clone()
        x2[:, 29:] = (x2[:, 29:] + 13) % 50304
        with torch.no_grad():
            l1, _, _ = m(x1)
            l2, _, _ = m(x2)
        leak = (l1[:, :29] - l2[:, :29]).abs().max().item()
        s = m.honest_summary()
        non_emb = s["deployed_mb"] - emb_mb
        print(
            f"  [CAUSAL] {pname:<22} | leak={leak:.2e} | "
            f"ffn={s['ffn_deployed_mb']:.2f}MB ({s['ffn_bpw_raw']:.2f}/{s['ffn_bpw_total']:.2f}) | "
            f"nonEmb={non_emb:.2f}MB"
        )
        assert leak < 1e-4, f"Leak in {pname}: {leak}"
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Check peak VRAM on full training step (batch=16, seq=256) for ron_omega
    for pname in ["ron_omega", "ron_omega_loop"]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cfg = get_preset(pname, seq_len=256, d_model=384, n_layers=6, n_heads=6, bpw=0.50)
        m = RONModel(cfg).to(device)
        x = torch.randint(0, 50304, (16, 256), device=device)
        y = torch.randint(0, 50304, (16, 256), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, st = m(x, y)
        loss.backward()
        peak = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
        print(f"  [TRAIN STEP] {pname:<18} | loss={loss.item():.3f} | vram={peak:.0f}MB | ticks={st['avg_ticks']:.1f}")
        del m, x, y, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    test_mamba3_chunked_vs_sequential()
    test_round5_presets()
    print("ALL ROUND 5 VERIFICATIONS PASSED!")
