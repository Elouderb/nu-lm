"""Rigorous mathematical & systems verification of Reversible Phi_q Logic Gate FFN."""

from __future__ import annotations

import torch

from ron.logic_gates import ReversiblePhiQLogicLayer, phiq_tnorm, phiq_xor
from ron.model import RONModel
from train import get_preset


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    # 1. Construction A Phi_q t-norm endpoints + associativity + finite-diff grad check
    a = torch.rand(64, device=dev) * 0.8 + 0.1
    b = torch.rand(64, device=dev) * 0.8 + 0.1
    c = torch.rand(64, device=dev) * 0.8 + 0.1

    t_prod = phiq_tnorm(a, b, torch.tensor(1.0, device=dev))
    err_prod = float((t_prod - a * b).abs().max().item())
    assert err_prod < 1e-5, f"q=1 product mismatch: {err_prod}"

    t_luk = phiq_tnorm(a, b, torch.tensor(0.02, device=dev))
    err_luk = float((t_luk - (a + b - 1.0).clamp(min=0.0)).abs().max().item())
    assert err_luk < 0.05, f"q->0 Lukasiewicz mismatch: {err_luk}"

    for qv in [0.25, 0.50, 0.75]:
        q = torch.tensor(qv, device=dev)
        lhs = phiq_tnorm(phiq_tnorm(a, b, q), c, q)
        rhs = phiq_tnorm(a, phiq_tnorm(b, c, q), q)
        assoc_err = float((lhs - rhs).abs().max().item())
        assert assoc_err < 1e-4, f"Associativity failed at q={qv}: {assoc_err}"

    # Finite-difference check for (da, db, dq) at q=0.45
    eps = 1e-4
    a_g = a[:16].detach().clone().requires_grad_(True)
    b_g = b[:16].detach().clone().requires_grad_(True)
    q_g = torch.tensor(0.45, device=dev, requires_grad=True)
    w_rand = torch.randn(16, device=dev)
    out = (phiq_tnorm(a_g, b_g, q_g) * w_rand).sum()
    da, db, dq = torch.autograd.grad(out, (a_g, b_g, q_g))

    with torch.no_grad():
        fd_a = torch.zeros_like(a_g)
        fd_b = torch.zeros_like(b_g)
        for i in range(16):
            ap, am = a_g.detach().clone(), a_g.detach().clone()
            ap[i] += eps
            am[i] -= eps
            fd_a[i] = ((phiq_tnorm(ap, b_g.detach(), q_g.detach()) - phiq_tnorm(am, b_g.detach(), q_g.detach())) * w_rand).sum() / (2 * eps)
            bp, bm = b_g.detach().clone(), b_g.detach().clone()
            bp[i] += eps
            bm[i] -= eps
            fd_b[i] = ((phiq_tnorm(a_g.detach(), bp, q_g.detach()) - phiq_tnorm(a_g.detach(), bm, q_g.detach())) * w_rand).sum() / (2 * eps)
        fd_q = ((phiq_tnorm(a_g.detach(), b_g.detach(), q_g.detach() + eps) - phiq_tnorm(a_g.detach(), b_g.detach(), q_g.detach() - eps)) * w_rand).sum() / (2 * eps)

    err_da = float((da - fd_a).abs().max().item())
    err_db = float((db - fd_b).abs().max().item())
    err_dq = float((dq - fd_q).abs().item())
    assert err_da < 1e-3 and err_db < 1e-3 and err_dq < 5e-3, f"Grad err: da={err_da}, db={err_db}, dq={err_dq}"
    print(f"[PASS] Phi_q t-norm: prod_err={err_prod:.2e} | luk_err={err_luk:.3f} | assoc<1e-4 | grad_err=(da:{err_da:.2e}, db:{err_db:.2e}, dq:{err_dq:.2e})")

    # 2. Exact discrete bit-for-bit Fredkin reversibility check
    for triadic in [False, True]:
        layer = ReversiblePhiQLogicLayer(width=128, triadic=triadic, discrete_ste=True, init_q=0.5, seed=7).to(dev)
        u0 = torch.randint(0, 2, (4, 64), device=dev).float()
        v0 = torch.randint(0, 2, (4, 64), device=dev).float()
        with torch.no_grad():
            u1, v1 = layer(u0, v0)
            # Reversal: u0 = v1 XOR g(u1) because u1 == v0 and v1 == u0 XOR g(v0)!
            # Simply swap and apply the exact same layer: layer(v1, u1) -> (u1, v1 XOR g(u1)) = (v0, u0)!
            v_rec, u_rec = layer(v1, u1)
        rev_err = float(max((u_rec - u0).abs().max().item(), (v_rec - v0).abs().max().item()))
        assert rev_err < 1e-5, f"Reversibility failed (triadic={triadic}): {rev_err}"
        print(f"[PASS] Fredkin exact discrete reversibility (triadic={str(triadic):<5}): max err = {rev_err:.2e}")

    # 3. Full RONModel gradient health + causality + exact MB/BPW accounting
    presets = [
        "ron_v2_assistant",
        "ron_v2_logic_pure",
        "ron_v2_logic_triadic",
        "ron_v2_logic_hybrid",
        "ron_v2_logic_hybrid_q1",
    ]
    print("\nExact MB / BPW Accounting (d=512, 8L, same ron_v2_3to1 + 8M Engram):")
    print(f"  {'Preset':<26} | {'Params(M)':>9} | {'FFN MB':>7} | {'FFN BPW':>11} | {'Total MB':>8} | {'GradNorm':>9} | {'Causality':>9}")
    print("  " + "-" * 96)
    for p in presets:
        cfg = get_preset(p, seq_len=512, d_model=512, n_layers=8, n_heads=8, bpw=0.5)
        model = RONModel(cfg).to(dev)
        s = model.honest_summary()

        x = torch.randint(0, cfg.vocab_size, (2, 64), device=dev)
        y = torch.randint(0, cfg.vocab_size, (2, 64), device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        loss.backward()
        ffn_gnorms = []
        for name, param in model.named_parameters():
            if "ffn" in name and param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad in {p}: {name}"
                ffn_gnorms.append(float(param.grad.float().norm().item()))
        mean_gn = sum(ffn_gnorms) / max(len(ffn_gnorms), 1)
        assert mean_gn > 1e-6, f"Vanishing FFN grad in {p}: {mean_gn}"

        # Zero-leakage causality check
        model.eval()
        x2 = x.clone()
        x2[:, 32:] = (x2[:, 32:] + 13) % cfg.vocab_size
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1, _, _ = model(x, sync_stats=False)
            l2, _, _ = model(x2, sync_stats=False)
        leak = float((l1[:, :32] - l2[:, :32]).abs().max().item())
        assert leak == 0.0, f"Causality leak in {p}: {leak}"

        bpw_s = f"{s['ffn_bpw_raw']:.2f}/{s['ffn_bpw_total']:.2f}"
        print(
            f"  {p:<26} | {s['trainable_params']/1e6:9.2f} | {s['ffn_deployed_mb']:7.2f} | "
            f"{bpw_s:>11} | {s['deployed_mb']:8.2f} | {mean_gn:9.4f} | {leak:9.2e}"
        )
        del model
        torch.cuda.empty_cache()

    print("\n[ALL LOGIC-GATE CHECKS PASSED]")


if __name__ == "__main__":
    main()
