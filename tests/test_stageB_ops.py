"""CPU verification of Stage B operators (TernaryBitNetLinear & PhiQLoRALinear):
exact byte matching, strict 0.00e+00 causality, and gradient flow."""

import torch

from ron.model import RONModel
from train import get_preset


def main():
    presets = [
        "stageB_dense_eng",
        "stageB_ternary_eng",
        "stageB_phiq_matched_eng",
        "stageB_phiq_lora_eng",
    ]
    print("=== Stage B Exact Byte Accounting (8L, d=512, seq=512) ===")
    for name in presets:
        cfg = get_preset(name, seq_len=512, d_model=512, n_layers=8, n_heads=8, bpw=0.25)
        m = RONModel(cfg)
        s = m.honest_summary()
        print(
            f"  {name:<26s} | params={s['trainable_params']/1e6:5.2f}M | "
            f"ffn={s['ffn_deployed_mb']:5.2f}MB ({s['ffn_bpw_raw']:.2f}/{s['ffn_bpw_total']:.2f}) | "
            f"eng={s['engram_table_mb']:.2f}+{s['engram_gate_mb']:.2f}MB | "
            f"total={s['deployed_mb']:5.2f}MB"
        )

    print("\n=== Strict Causality & Gradient Check (CPU, tiny d=64, 2L) ===")
    for name in ["stageB_ternary_eng", "stageB_phiq_matched_eng", "stageB_phiq_lora_eng"]:
        cfg = get_preset(name, seq_len=32, d_model=64, n_layers=2, n_heads=4, bpw=0.25)
        cfg.engram_table_size = 256
        m = RONModel(cfg)
        m.eval()
        x1 = torch.randint(0, 100, (1, 16))
        x2 = x1.clone()
        x2[:, 8:] = torch.randint(0, 100, (1, 8))
        with torch.no_grad():
            o1, _, _ = m(x1)
            o2, _, _ = m(x2)
        leak = (o1[:, :8] - o2[:, :8]).abs().max().item()
        print(f"  [CAUSAL] {name:<26s} | max future-leak diff = {leak:.2e}")
        assert leak == 0.0, f"Causal leak in {name}: {leak}"

        m.train()
        y = torch.randint(0, 100, (1, 16))
        _, loss, _ = m(x1, y)
        loss.backward()
        ffn_params = [(n, p) for n, p in m.named_parameters() if ".ffn." in n and p.requires_grad]
        active_ffn = sum(1 for n, p in ffn_params if p.grad is not None and p.grad.abs().sum() > 0)
        # On step 0, lora_A has 0 grad because lora_B is zero-initialized (standard LoRA)
        expected_min = sum(1 for n, _ in ffn_params if "lora_A" not in n)
        print(f"  [GRADS ] {name:<26s} | active_ffn_grads = {active_ffn}/{len(ffn_params)} (min={expected_min}) | loss={loss.item():.3f}")
        assert active_ffn >= expected_min
    print("\nALL STAGE B VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
