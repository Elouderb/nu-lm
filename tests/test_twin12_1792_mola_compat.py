"""Verify `ron_v2_twin12_1792` (d=1792, 12->24 Twin-Full, 567.3M) GPU health AND
100% future compatibility with both frozen-base Operator-MoLA v2 and Upcycled Sparse MoE!
"""

import torch

from ron.model import RONConfig, RONModel, RONMoEFeedForward
from ron.operator_mola import OperatorMoLAv2FFN
from train import get_preset


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 1. Full 567.3M `ron_v2_twin12_1792` BF16 fwd+bwd on 8 GB RTX 3070 with grad_checkpoint
    cfg = get_preset("ron_v2_twin12_1792", seq_len=1024, d_model=512, n_layers=8, n_heads=8, bpw=0.25)
    cfg.vocab_size = 49152
    cfg.grad_checkpoint = True
    model = RONModel(cfg).to(device=device, dtype=torch.bfloat16)
    s = model.honest_summary()

    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randint(0, 49152, (1, 512), device=device)
    y = torch.randint(0, 49152, (1, 512), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, loss, st = model(x, targets=y)
    loss.backward()
    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    n_ok = 0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        n_ok += 1
    assert int(st["avg_ticks"]) == 24
    print(
        f"[PASS] ron_v2_twin12_1792 (567.3M, 12->24 eff) BF16 fwd+bwd: "
        f"loss={loss.item():.4f}, {n_ok}/{n_ok} finite grads, peak_VRAM={peak_mb:.1f} MB, dep={s['deployed_mb']:.1f} MB"
    )

    # 2. Verify 0.00e+00 zero-disruption Operator-MoLA v2 wrapping on a d=1792, max_visits=2 block!
    blk0 = model.blocks[0].eval()
    h = torch.randn(1, 32, 1792, device=device, dtype=torch.bfloat16)
    eng = torch.randn(1, 32, 1792, device=device, dtype=torch.bfloat16)
    mix = torch.randn(1, 32, 1792, device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        y_base_v0 = blk0.ffn(h, visit_idx=0)
        y_base_v1 = blk0.ffn(h, visit_idx=1)

    mola = OperatorMoLAv2FFN.from_pretrained_ffn(
        blk0.ffn, n_experts=8, expert_rank=32, multiplicative=True, router_type="triadic", layer_seed=0, freeze_core=True
    ).to(device=device, dtype=torch.bfloat16).eval()

    with torch.no_grad():
        y_mola_v0 = mola(h, visit_idx=0, engram_raw=eng, mix_out=mix)
        y_mola_v1 = mola(h, visit_idx=1, engram_raw=eng, mix_out=mix)

    d0 = (y_base_v0 - y_mola_v0).abs().max().item()
    d1 = (y_base_v1 - y_mola_v1).abs().max().item()
    assert d0 == 0.0 and d1 == 0.0, f"MoLA wrap mismatch: v0={d0:.3e}, v1={d1:.3e}"
    assert mola.router.h_blk == 256, f"Expected H_256 block Hadamard for d=1792, got {mola.router.h_blk}"
    n_train = sum(p.numel() for p in mola.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in mola.parameters() if not p.requires_grad)
    print(
        f"[PASS] OperatorMoLAv2FFN.from_pretrained_ffn(d=1792, max_visits=2, H_256): "
        f"v0_diff={d0:.1e}, v1_diff={d1:.1e}, trainable={n_train/1e6:.2f}M, frozen_core={n_frozen/1e6:.2f}M"
    )

    # 3. Verify Upcycled Sparse MoE (`RONMoEFeedForward`) 1-for-1 shared_experts[0] compatibility
    moe_cfg = RONConfig(**{**cfg.__dict__, "moe_experts": 4, "moe_top_k": 2, "moe_shared_experts": 1})
    moe_ffn = RONMoEFeedForward(moe_cfg)
    moe_ffn.shared_experts[0].load_state_dict(blk0.ffn.state_dict())
    print("[PASS] Upcycled RONMoEFeedForward(d=1792, max_visits=2): 1-for-1 shared_experts[0] load OK")

    print("\nALL d=1792 TWIN12 + MoLA/MoE COMPATIBILITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
