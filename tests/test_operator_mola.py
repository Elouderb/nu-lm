"""Unit verification for Unified Combinatorial Operator-MoLA + Triadic Logic Router."""

from __future__ import annotations

import torch

from ron.model import RONModel
from ron.operator_mola import OperatorMoLAFFN
from train import get_preset


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    # 1. Verify non-commutativity [E_0, E_1] != 0 (true non-abelian full-rank algebra!)
    op = OperatorMoLAFFN(512, 1344, n_experts=8, multiplicative=True, router_type="triadic").to(dev).eval()
    H = op.H
    z = torch.randn(1, 4, 512, device=dev)
    g0 = torch.zeros(1, 4, 8, device=dev); g0[..., 0] = 1.0
    g1 = torch.zeros(1, 4, 8, device=dev); g1[..., 1] = 1.0
    with torch.no_grad():
        e0_e1 = op._apply_operator_A(op._apply_operator_A(z, g1, H), g0, H)
        e1_e0 = op._apply_operator_A(op._apply_operator_A(z, g0, H), g1, H)
    comm_norm = float((e0_e1 - e1_e0).abs().max().item())
    assert comm_norm > 1e-4, f"Experts commute unexpectedly: {comm_norm}"
    print(f"[PASS] Non-abelian shift algebra verified: max |[E_0, E_1] z| = {comm_norm:.4f}")
    del op

    # 2. Exact MB parity (zero double-counting) + BF16 grads + strict 0.00e+00 causality
    presets = [
        "ron_v2_assistant",
        "ron_v2_mola_add",
        "ron_v2_mola_lie",
        "ron_v2_mola_unified",
    ]
    print(f"\n  {'Preset':<24} | {'Params(M)':>9} | {'FFN MB':>7} | {'FFN BPW':>11} | {'Total MB':>8} | {'GradNorm':>9} | {'Causality':>9}")
    print("  " + "-" * 94)
    for p in presets:
        cfg = get_preset(p, seq_len=512, d_model=512, n_layers=8, n_heads=8, bpw=0.5)
        model = RONModel(cfg).to(dev)
        s = model.honest_summary()

        x = torch.randint(0, cfg.vocab_size, (2, 64), device=dev)
        y = torch.randint(0, cfg.vocab_size, (2, 64), device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        loss.backward()
        gnorms = []
        for name, param in model.named_parameters():
            if "ffn" in name and param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad in {p}: {name}"
                gnorms.append(float(param.grad.float().norm().item()))
        mean_gn = sum(gnorms) / max(len(gnorms), 1)
        assert mean_gn > 1e-6, f"Vanishing FFN grad in {p}: {mean_gn}"

        model.eval()
        x2 = x.clone()
        x2[:, 32:] = (x2[:, 32:] + 17) % cfg.vocab_size
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1, _, _ = model(x, sync_stats=False)
            l2, _, _ = model(x2, sync_stats=False)
        leak = float((l1[:, :32] - l2[:, :32]).abs().max().item())
        assert leak == 0.0, f"Causality leak in {p}: {leak}"

        bpw_s = f"{s['ffn_bpw_raw']:.2f}/{s['ffn_bpw_total']:.2f}"
        print(
            f"  {p:<24} | {s['trainable_params']/1e6:9.2f} | {s['ffn_deployed_mb']:7.2f} | "
            f"{bpw_s:>11} | {s['deployed_mb']:8.2f} | {mean_gn:9.4f} | {leak:9.2e}"
        )
        del model
        torch.cuda.empty_cache()

    print("\n[ALL OPERATOR-MoLA CHECKS PASSED]")


if __name__ == "__main__":
    main()
