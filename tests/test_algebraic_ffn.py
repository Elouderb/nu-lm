"""Unit verification for pure-algebraic zero-multiply Deep Walsh-Hadamard FFNs."""

from __future__ import annotations

import torch

from ron.model import RONModel
from train import get_preset


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    presets = [
        "ron_v2_hadamard_spline",
        "ron_v2_wh_logic_deep",
        "ron_v2_wh_spline_6",
        "ron_v2_wh_gated_6",
        "ron_v2_wh_gated_12",
        "ron_v2_assistant",
    ]
    print(f"  {'Preset':<24} | {'Params(M)':>9} | {'FFN MB':>7} | {'FFN BPW':>11} | {'Total MB':>8} | {'GradNorm':>9} | {'Causality':>9}")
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
        x2[:, 32:] = (x2[:, 32:] + 19) % cfg.vocab_size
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

    print("\n[ALL PURE-ALGEBRAIC FFN CHECKS PASSED]")


if __name__ == "__main__":
    main()
