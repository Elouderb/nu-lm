"""Paper 8 Octonion-Pencil FFN Duel + 1.58-Bit Ternary QAT Recovery Duel (`RGOANSOptimizer` vs `AdamW`).

Two clean GPU experiments:
  Part A (`--part octonion`, ~2.5 min on `transformer_6L`, 600 steps = 1.23M tok):
    Compares standard SwiGLU FFN vs Paper 8's invertible Dual-Quat -> Octonion Bilinear Pencil `★_q`:
      1. `SwiGLU_Base`              : Standard Llama SwiGLU (`17.69M`, 1D elementwise gating)
      2. `OctPencil_q0_DualQuat`    : Pure associative Dual Quaternions (`q = 0`, 8D associative)
      3. `OctPencil_q1_Octonion`    : Pure Hurwitz Octonions (`q = 1`, 8D alternative)
      4. `OctPencil_LearnedDiv`     : Learned `q in (0.55, 1.0)` inside Paper 8's division-algebra chamber!
      5. `OctPencil_DynamicDiv`     : Token-conditioned `q(x) in (0.55, 1.0)`!
    All trained with our champion `RGOANSOptimizer` (`4.07 B/p`)!

  Part B (`--part qat`, ~2.0 min on `transformer_6L`):
    Directly tests our QAT compression-recovery hypothesis on a REAL pretrained FP32/BF16 LLM:
      1. Pretrain a clean `transformer_6L` (`17.69M`) for 600 steps -> save FP32 weights (`ValCE ~ 6.42`).
      2. Quantize ALL hidden linear weights to **1.58-bit BitNet `absmean` ternary `{-1, 0, +1} * scale`**
         with Straight-Through Estimator (STE) -> measure zero-shot quantization shock!
      3. Run **400 steps of QAT Recovery** comparing:
           - `AdamW` (`8.00 B/p`)
           - `RGOANSOptimizer (Simplex-Gram)` (`4.07 B/p`, 50% VRAM, regime-switching STE resilience!)

Saves -> `results/rgoa_octonion_pencil_duel.json` and `results/rgoa_qat_recovery_duel.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    build_model,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.octonion_pencil import OctonionPencilFFN, octonion_pencil_mul

REPO_ROOT = Path(__file__).resolve().parents[2]


def verify_octonion_pencil_identities() -> None:
    """Quick mathematical self-check of Paper 8 Eq. (62) before GPU benchmarking!"""
    torch.manual_seed(0)
    x = torch.randn(16, 8, dtype=torch.float64)
    y = torch.randn(16, 8, dtype=torch.float64)
    e0 = torch.zeros_like(x); e0[:, 0] = 1.0
    # 1. Exact two-sided unit for EVERY q!
    for q in (0.0, 0.5, 0.75, 1.0):
        assert (octonion_pencil_mul(e0, x, q) - x).abs().max().item() < 1e-13
        assert (octonion_pencil_mul(x, e0, q) - x).abs().max().item() < 1e-13
    # 2. Exact Hurwitz norm multiplicativity at q = 1 (Octonions)!
    xy1 = octonion_pencil_mul(x, y, 1.0)
    assert ((xy1.norm(dim=-1) - x.norm(dim=-1) * y.norm(dim=-1)).abs().max().item()) < 1e-12
    # 3. Exact associativity at q = 0 (Dual Quaternions) & non-associativity at q = 1!
    z = torch.randn(16, 8, dtype=torch.float64)
    assoc0 = (octonion_pencil_mul(octonion_pencil_mul(x, y, 0.0), z, 0.0) - octonion_pencil_mul(x, octonion_pencil_mul(y, z, 0.0), 0.0)).abs().max().item()
    assoc1 = (octonion_pencil_mul(octonion_pencil_mul(x, y, 1.0), z, 1.0) - octonion_pencil_mul(x, octonion_pencil_mul(y, z, 1.0), 1.0)).abs().max().item()
    assert assoc0 < 1e-12 and assoc1 > 1.0
    print(f"[PASS] Paper 8 octonion_pencil_mul exact checks (unit<1e-13, Hurwitz_q1<1e-12, assoc_q0={assoc0:.1e}, nonassoc_q1={assoc1:.2f})", flush=True)


def swap_ffn_to_octonion_pencil(model: nn.Module, q_mode: str, device: torch.device, seed: int = 42) -> nn.Module:
    for idx, blk in enumerate(model.blocks):
        torch.manual_seed(seed + 500 + idx * 17)
        torch.cuda.manual_seed_all(seed + 500 + idx * 17)
        # Inspect existing SwiGLU hidden dim cleanly
        d_in = blk.ffn.w_down.out_features
        d_hid = blk.ffn.w_down.in_features
        # Round d_hid to multiple of 8 (in transformer_6L d_hid=688 or 704 -> already mult of 8!)
        d_hid8 = (d_hid // 8) * 8
        blk.ffn = OctonionPencilFFN(d_in, d_hid8, q_mode=q_mode).to(device)
    return model


class TernarySTELinear(nn.Module):
    """1.58-bit BitNet absmean ternary `{-1, 0, +1} * scale` weight quantization with Straight-Through Estimator."""

    def __init__(self, orig: nn.Linear) -> None:
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone()) if orig.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        scale = w.detach().abs().mean().clamp(min=1e-5)
        w_q = torch.round((w / scale).clamp(-1.0, 1.0)) * scale
        # Exact Straight-Through Estimator
        w_ste = w + (w_q - w).detach()
        return F.linear(x, w_ste.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def quantize_hidden_linears_to_ternary_ste(model: nn.Module) -> int:
    """Replace all hidden block `nn.Linear` layers (keeping `tok_emb` / `lm_head` FP) with 1.58-bit STE!"""
    n_rep = 0
    for blk in model.blocks:
        for name, mod in list(blk.named_modules()):
            if isinstance(mod, nn.Linear):
                parts = name.split(".")
                parent = blk
                for pt in parts[:-1]:
                    parent = getattr(parent, pt)
                setattr(parent, parts[-1], TernarySTELinear(mod))
                n_rep += 1
    return n_rep


def run_octonion_part(device: torch.device, train_arr: np.ndarray, val_arr: np.ndarray) -> None:
    verify_octonion_pencil_identities()
    print("=" * 116, flush=True)
    print(f"PAPER 8 OCTONION-PENCIL FFN DUEL (`★_q`, transformer_6L, 600 steps = 1.23M tok, RGOA_NS5_SG_sharp)", flush=True)
    print("=" * 116, flush=True)
    print(f"{'Arm':28s} | {'Params':>8s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'MeanQ':>6s}", flush=True)
    print("-" * 92, flush=True)

    arms = [
        ("SwiGLU_Base", None),
        ("OctPencil_q0_DualQuat", "fixed_0"),
        ("OctPencil_q1_Octonion", "fixed_1"),
        ("OctPencil_LearnedDiv", "learned_div"),
        ("OctPencil_DynamicDiv", "dynamic_div"),
    ]
    res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
    for name, qm in arms:
        torch.cuda.empty_cache()
        model = build_model("transformer_6L", device, seed=42)
        if qm is not None:
            model = swap_ffn_to_octonion_pencil(model, qm, device, seed=42)
        n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = RGOANSOptimizer(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
        model.train()
        t_wall = 0.0
        for step in range(600):
            torch.cuda.synchronize(device); t0 = time.perf_counter()
            cur_lr = cosine_lr(step, 600, 3e-3, warmup=25)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(xb, targets=yb, sync_stats=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize(device); t_wall += time.perf_counter() - t0
        vce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
        mean_q = float("nan")
        if qm == "fixed_0":
            mean_q = 0.0
        elif qm == "fixed_1":
            mean_q = 1.0
        elif qm in ("learned_div", "dynamic_div"):
            qs = [(0.55 + 0.45 * torch.sigmoid(b.ffn.q_logits.float())).mean().item() for b in model.blocks]
            mean_q = sum(qs) / len(qs)
        r = {
            "name": name, "q_mode": qm, "n_params": n_p, "val_ce": vce, "val_ppl": math.exp(min(vce, 20.0)),
            "train_s": t_wall, "tok_s": (600 * 8 * 256) / max(t_wall, 1e-6), "mean_q": mean_q,
        }
        res["arms"][name] = r
        mq_s = f"{mean_q:6.3f}" if math.isfinite(mean_q) else "   n/a"
        print(f"{name:28s} | {n_p/1e6:7.3f}M | {vce:9.4f} | {r['val_ppl']:7.2f} | {r['tok_s']:7.0f} | {t_wall:7.2f} | {mq_s}", flush=True)

    out = REPO_ROOT / "results/rgoa_octonion_pencil_duel.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out}", flush=True)


def run_qat_part(device: torch.device, train_arr: np.ndarray, val_arr: np.ndarray) -> None:
    print("=" * 120, flush=True)
    print(f"1.58-BIT TERNARY QAT COMPRESSION RECOVERY DUEL: RGOA_NS5_SimplexGram vs AdamW ({torch.cuda.get_device_name(0)})", flush=True)
    print("=" * 120, flush=True)

    # 1. Pretrain a clean FP32/BF16 base transformer_6L for 600 steps (seed=42)
    base_model = build_model("transformer_6L", device, seed=42)
    opt_pre = RGOANSOptimizer(base_model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    base_model.train()
    for step in range(600):
        cur_lr = cosine_lr(step, 600, 3e-3, warmup=25)
        for g in opt_pre.param_groups:
            g["lr"] = cur_lr
        xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
        opt_pre.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = base_model(xb, targets=yb, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt_pre.step()
    fp32_ce = evaluate_val(base_model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    base_sd = copy.deepcopy(base_model.state_dict())
    del opt_pre, base_model
    torch.cuda.empty_cache()

    # Check zero-shot 1.58-bit ternary shock!
    q_check = build_model("transformer_6L", device, seed=42)
    q_check.load_state_dict(base_sd)
    n_q = quantize_hidden_linears_to_ternary_ste(q_check)
    zs_ce = evaluate_val(q_check, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    del q_check
    print(f"  Pretrained FP32 Base ValCE = {fp32_ce:.4f} (PPL={math.exp(fp32_ce):.2f})", flush=True)
    print(f"  Zero-Shot 1.58-Bit Ternary ({n_q} linears) ValCE = {zs_ce:.4f} (PPL={math.exp(zs_ce):.2f}, shock=+{zs_ce-fp32_ce:.4f} nats)", flush=True)
    print("-" * 112, flush=True)
    print(f"{'QAT Recovery Arm (400 stp)':30s} | {'LR':>6s} | {'CE@400':>8s} | {'PPL@400':>7s} | {'vsFP32':>7s} | {'CE@T':>8s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}", flush=True)
    print("-" * 112, flush=True)

    res: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "fp32_val_ce": fp32_ce,
        "zeroshot_158bit_val_ce": zs_ce,
        "n_quantized_linears": n_q,
        "arms": {},
    }

    adam_s: Optional[float] = None
    for name, kind, peak_lr in [
        ("AdamW_QAT_lr1e-3", "adamw", 1e-3),
        ("AdamW_QAT_lr3e-3", "adamw", 3e-3),
        ("RGOA_NS5_SG_QAT_lr1e-3", "rgoa_ns", 1e-3),
        ("RGOA_NS5_SG_QAT_lr3e-3", "rgoa_ns", 3e-3),
    ]:
        torch.cuda.empty_cache()
        m = build_model("transformer_6L", device, seed=42)
        m.load_state_dict(base_sd)
        quantize_hidden_linears_to_ternary_ste(m)
        n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)

        if kind == "adamw":
            opt: Any = torch.optim.AdamW(m.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
        else:
            opt = RGOANSOptimizer(m.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05)

        m.train()
        t_wall = 0.0
        wc_ce: Optional[float] = None
        for step in range(400):
            torch.cuda.synchronize(device); t0 = time.perf_counter()
            cur_lr = cosine_lr(step, 400, peak_lr, warmup=20)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            # Fresh recovery tokens (seed_offset=50000!)
            xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=50000)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = m(xb, targets=yb, sync_stats=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize(device); t_wall += time.perf_counter() - t0
            if adam_s is not None and wc_ce is None and t_wall >= adam_s:
                wc_ce = evaluate_val(m, val_arr, device, n_batches=48, batch_size=8, seq_len=256)

        vce = evaluate_val(m, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
        if adam_s is None:
            adam_s = t_wall
        if wc_ce is None:
            wc_ce = vce
        if isinstance(opt, RGOANSOptimizer):
            ms = opt.memory_summary()
            opt_mb, opt_bpp = ms["optimizer_state_mb"], ms["bytes_per_param"]
        else:
            sb = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor))
            opt_mb, opt_bpp = sb / (1024.0 ** 2), sb / max(n_p, 1)

        r = {
            "name": name, "kind": kind, "peak_lr": peak_lr, "val_ce": vce, "val_ppl": math.exp(min(vce, 20.0)),
            "delta_vs_fp32": vce - fp32_ce, "wc_val_ce": wc_ce,
            "train_s": t_wall, "tok_s": (400 * 8 * 256) / max(t_wall, 1e-6),
            "opt_mb": opt_mb, "opt_bpp": opt_bpp,
        }
        res["arms"][name] = r
        print(
            f"{name:30s} | {peak_lr:6.0e} | {vce:8.4f} | {r['val_ppl']:7.2f} | {vce-fp32_ce:+7.4f} | "
            f"{wc_ce:8.4f} | {r['tok_s']:7.0f} | {t_wall:7.2f} | {opt_mb:4.1f}({opt_bpp:4.2f})",
            flush=True,
        )

    out = REPO_ROOT / "results/rgoa_qat_recovery_duel.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("octonion", "qat", "both"), default="both")
    args = parser.parse_args()
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    if args.part in ("octonion", "both"):
        run_octonion_part(device, train_arr, val_arr)
    if args.part in ("qat", "both"):
        run_qat_part(device, train_arr, val_arr)


if __name__ == "__main__":
    main()
