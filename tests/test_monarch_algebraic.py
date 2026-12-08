"""Unit verification for full-rank MonarchAlgebraicLinear operators & MB parity."""

from __future__ import annotations

import torch

from ron.model import RONModel
from ron.operators import MonarchAlgebraicLinear, _sylvester_hadamard
from train import get_preset


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Sylvester-Hadamard orthonormality
    H = _sylvester_hadamard(32)
    err_orth = float((H.T @ H - torch.eye(32)).abs().max().item())
    assert err_orth < 1e-6, f"Hadamard not orthonormal: {err_orth}"
    print(f"[PASS] Sylvester-Hadamard(32) orthonormality max err: {err_orth:.2e}")

    # 2. Exact full-rank check on linear Monarch (512 -> 1344 and 1344 -> 512)
    for (din, dout) in [(512, 1344), (1344, 512)]:
        op = MonarchAlgebraicLinear(din, dout, target_blocks=32, use_phiq=False, use_hadamard=False).eval()
        eye = torch.eye(din)
        with torch.no_grad():
            W_eff = op(eye)  # [din, dout]
        rank = int(torch.linalg.matrix_rank(W_eff).item())
        exp_rank = min(din, dout)
        assert rank == exp_rank, f"Expected full rank {exp_rank}, got {rank}"
        print(f"[PASS] Monarch({din} -> {dout}) exact rank = {rank}/{exp_rank} (b_in={op.b_in}, b_out={op.b_out})")

    # 3. Forward/backward + zero-leakage causality + exact MB/BPW accounting
    presets = [
        "ron_v2_assistant",
        "ron_v2_monarch",
        "ron_v2_monarch_phiq",
        "ron_v2_hadamard_monarch_phiq",
        "ron_v2_monarch_ternary_phiq",
    ]
    print("\nExact MB / BPW Accounting (d=512, 8L, h=1344, same ron_v2_3to1 + 8M Engram):")
    print(f"  {'Preset':<30} | {'Params(M)':>9} | {'FFN MB':>7} | {'FFN BPW':>11} | {'Total MB':>8} | {'Causality':>9}")
    print("  " + "-" * 88)
    for p in presets:
        cfg = get_preset(p, seq_len=512, d_model=512, n_layers=8, n_heads=8, bpw=0.5)
        model = RONModel(cfg).to(dev)
        s = model.honest_summary()

        # Forward + backward grad check in BF16
        x = torch.randint(0, cfg.vocab_size, (2, 64), device=dev)
        y = torch.randint(0, cfg.vocab_size, (2, 64), device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        loss.backward()
        grad_ok = all(
            (param.grad is not None and torch.isfinite(param.grad).all())
            for name, param in model.named_parameters()
            if "ffn" in name and param.requires_grad
        )
        assert grad_ok, f"Bad FFN grad in {p}"

        # Strict causality check (perturb future token 32 -> check logits[0..31])
        model.eval()
        x2 = x.clone()
        x2[:, 32:] = (x2[:, 32:] + 7) % cfg.vocab_size
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1, _, _ = model(x, sync_stats=False)
            l2, _, _ = model(x2, sync_stats=False)
        leak = float((l1[:, :32] - l2[:, :32]).abs().max().item())
        assert leak == 0.0, f"Causality leak in {p}: {leak}"

        bpw_s = f"{s['ffn_bpw_raw']:.2f}/{s['ffn_bpw_total']:.2f}"
        print(
            f"  {p:<30} | {s['trainable_params']/1e6:9.2f} | {s['ffn_deployed_mb']:7.2f} | "
            f"{bpw_s:>11} | {s['deployed_mb']:8.2f} | {leak:9.2e}"
        )
        del model
        torch.cuda.empty_cache()

    print("\n[ALL CHECKS PASSED]")


if __name__ == "__main__":
    main()
