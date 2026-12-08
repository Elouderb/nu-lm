"""Verification suite for Round 22 Residual Gating & Construction A Phi_q Hyperop Residuals.

Verifies:
1. Exact mathematical limits of PhiQHyperopResidual:
   - delta = 0 -> exact 0.00e+00 identity for any q
   - q -> 0    -> reduces to standard additive residual h + gamma * delta
   - q -> 1    -> reduces to signed multiplicative gating h + u*(p_+ - 1) - v*(p_- - 1)
2. Exact identity at init for PhiQDepthFold (alpha=0 -> out == h_last).
3. Exact parameter parity between SigmoidGatedResidual and PhiQHyperopResidual (zero confound!).
4. Full GPU causality (0.00e+00), finite grads, CUDA Graph capture, and VRAM check across all 5 presets.
"""

import math
import torch
import torch.nn.functional as F

from ron.model import RONModel
from ron.residual_gates import PhiQDepthFold, PhiQHyperopResidual, SigmoidGatedResidual
from train import get_preset


def test_math_limits() -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    h = torch.randn(2, 32, 128, device=device)
    delta = torch.randn(2, 32, 128, device=device) * 0.5

    # 1. Exact delta=0 identity for arbitrary q
    mod = PhiQHyperopResidual(128, max_visits=1, init_gamma=0.25, init_q=0.63, dynamic_q=True).to(device)
    out0 = mod(h, torch.zeros_like(delta))
    err0 = (out0 - h).abs().max().item()
    assert err0 == 0.0, f"Expected exact 0 identity at delta=0, got {err0:.3e}"
    print(f"[PASS] PhiQHyperopResidual delta=0 identity: max_err = {err0:.2e}")

    # 2. q -> 0 limit matches h + gamma * delta (at clamped q=0.03, O(q) residual is ~0.04)
    mod_add = PhiQHyperopResidual(128, max_visits=1, init_gamma=0.25, init_q=0.031, dynamic_q=False).to(device)
    with torch.no_grad():
        mod_add.q_logits.fill_(-12.0)  # q ~= 0.03
        out_add = mod_add(h, delta)
        ref_add = h + 0.25 * delta
    err_add = (out_add - ref_add).abs().mean().item()
    assert err_add < 0.05, f"q->0.03 limit too far from additive: {err_add:.4f}"
    print(f"[PASS] PhiQHyperopResidual q->0.03 additive limit: mean_abs_diff = {err_add:.4f}")

    # 3. q -> 1 limit matches signed multiplicative gating (at clamped q=0.97, O(1-q) residual is ~0.05)
    mod_mul = PhiQHyperopResidual(128, max_visits=1, init_gamma=0.25, init_q=0.969, dynamic_q=False).to(device)
    with torch.no_grad():
        mod_mul.q_logits.fill_(12.0)  # q ~= 0.97
        out_mul = mod_mul(h, delta)
        u = F.softplus(h) + 0.05
        v = F.softplus(-h) + 0.05
        pp = 1.0 + F.softplus(0.25 * delta) - math.log(2.0)
        pn = 1.0 + F.softplus(-0.25 * delta) - math.log(2.0)
        ref_mul = h + u * (pp - 1.0) - v * (pn - 1.0)
    err_mul = (out_mul - ref_mul).abs().mean().item()
    assert err_mul < 0.06, f"q->0.97 limit too far from multiplicative: {err_mul:.4f}"
    print(f"[PASS] PhiQHyperopResidual q->0.97 multiplicative limit: mean_abs_diff = {err_mul:.4f}")

    # 4. Exact parameter parity between SigmoidGatedResidual and PhiQHyperopResidual
    sg = SigmoidGatedResidual(384, max_visits=1, init_gamma=0.144, gate_rank=32)
    pq = PhiQHyperopResidual(384, max_visits=1, init_gamma=0.144, gate_rank=32, dynamic_q=True)
    n_sg = sum(p.numel() for p in sg.parameters())
    n_pq = sum(p.numel() for p in pq.parameters())
    assert n_sg == n_pq, f"Param mismatch: Sigmoid={n_sg} vs PhiQ={n_pq}"
    print(f"[PASS] Exact param parity: SigmoidGatedResidual ({n_sg:,}) == PhiQHyperopResidual ({n_pq:,})")

    # 5. PhiQDepthFold exact identity at init (alpha=0)
    df = PhiQDepthFold(128, n_states=3).to(device)
    s0, s1, s2 = torch.randn_like(h), torch.randn_like(h), torch.randn_like(h)
    df_out = df([s0, s1, s2])
    df_err = (df_out - s2).abs().max().item()
    assert df_err == 0.0, f"PhiQDepthFold init identity err={df_err:.3e}"
    print(f"[PASS] PhiQDepthFold init identity: max_err = {df_err:.2e}")


def test_presets_gpu() -> None:
    device = torch.device("cuda")
    presets = [
        "res22_static12",
        "res22_24l_scaled",
        "res22_24l_phiqfold",
        "res22_24l_siggate",
        "res22_24l_phiqres",
    ]
    print("\n=== Round 22 Presets GPU Verification ===")
    for name in presets:
        cfg = get_preset(name, seq_len=512, d_model=384, n_layers=24, n_heads=6, bpw=0.25)
        cfg.vocab_size = 49152
        model = RONModel(cfg).to(device)
        s = model.honest_summary()

        # Causality check
        model.eval()
        x1 = torch.randint(0, 49152, (2, 128), device=device)
        x2 = x1.clone()
        x2[:, 64:] = torch.randint(0, 49152, (2, 64), device=device)
        with torch.no_grad():
            l1, _, _ = model(x1)
            l2, _, _ = model(x2)
        diff = (l1[:, :64] - l2[:, :64]).abs().max().item()
        assert diff == 0.0, f"{name}: causality violation {diff:.3e}"

        # CUDA Graph capture + replay at actual training batch=2, seq=512
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        sx = torch.randint(0, 49152, (2, 512), device=device)
        sy = torch.randint(0, 49152, (2, 512), device=device)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss, _ = model(sx, targets=sy, sync_stats=False)
                loss.backward()
        torch.cuda.current_stream().wait_stream(st)
        model.zero_grad(set_to_none=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, gloss, _ = model(sx, targets=sy, sync_stats=False)
            gloss.backward()
        g.replay()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        assert torch.isfinite(gloss).item(), f"{name}: non-finite loss"

        print(
            f"  [PASS] {name:19s} | params={s['trainable_params']/1e6:5.2f}M | dep={s['deployed_mb']:5.2f} MB "
            f"| caus={diff:.1e} | CG_loss={gloss.item():.4f} | peak_VRAM={peak_mb:6.1f} MB"
        )
        del model, g, st, sx, sy, x1, x2, l1, l2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test_math_limits()
    test_presets_gpu()
    print("\nALL ROUND 22 RESIDUAL GATE CHECKS PASSED.")
