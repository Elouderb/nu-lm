"""Master Verification Suite for RGOA v2.5 (`RGOANSOptimizer`):
  1. Bulletproof LR sweep (`AdamW` vs `Muon (TF32)` vs `RGOA_NS5`) on `transformer_6L` (`600 steps = 1.23M tok`)
  2. Tuning sweep on `RGOA_NS5` (`ns_cadence=32` wall-clock win, `damp=0.10 / blend=1.0`, `Simplex-Gram` `m=4`)
  3. Full `RON-v5` (`d=256, 4L x 2`) head-to-head with `RGOA_NS5` covering all 43 2D+3D `B_ternary` weights!

Saves -> `results/rgoa_v25_master_transformer.json` and `results/rgoa_v25_master_ron.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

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


class MuonHybridOptimizer:
    """Standard Keller-Jordan Muon (K=5 quintic NS orthogonalization in FP32/TF32 per TRI-36)
    on hidden 2D weight matrices + PyTorch C++ fused AdamW on embeddings & 1D params.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.02,
        adam_lr: float = 3e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
    ) -> None:
        muon_params: List[torch.nn.Parameter] = []
        adam_params: List[torch.nn.Parameter] = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and p.shape[0] < 16384 and p.numel() >= 16384:
                muon_params.append(p)
            else:
                adam_params.append(p)
        self.muon_params = muon_params
        self.adam_params = adam_params
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.bufs = {p: torch.zeros_like(p, dtype=torch.float32) for p in muon_params}
        self.adam = torch.optim.AdamW(adam_params, lr=adam_lr, betas=(0.9, 0.95), weight_decay=weight_decay, fused=True)
        self.param_groups = [{"lr": muon_lr}]

    def set_lr_scale(self, scale: float) -> None:
        self.cur_muon_lr = self.muon_lr * scale
        for g in self.adam.param_groups:
            g["lr"] = self.adam_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        a, b, c = 3.4445, -4.7750, 2.0315
        lr = getattr(self, "cur_muon_lr", self.muon_lr)
        mu = self.momentum
        wd = self.weight_decay
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.bufs[p]
            buf.mul_(mu).add_(g)
            # Nesterov lookahead
            u = g + mu * buf
            # Standard Muon quintic NS in FP32/TF32 (avoiding bf16 8x orthogonality stall per TRI-36!)
            transposed = u.shape[0] > u.shape[1]
            X = u.T if transposed else u
            X = X / (X.norm() + 1e-7)
            for _ in range(self.ns_steps):
                A = X @ X.T
                B = b * A + c * (A @ A)
                X = a * X + B @ X
            if transposed:
                X = X.T
            # Standard Muon rectangular RMS scaling: sqrt(max(1, rows/cols))
            scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
            p.data.mul_(1.0 - lr * wd)
            p.data.add_(X.to(p.dtype), alpha=-lr * scale)

    def state_bytes(self) -> int:
        b = sum(v.numel() * v.element_size() for v in self.bufs.values())
        b += sum(v.numel() * v.element_size() for st in self.adam.state.values() for v in st.values() if isinstance(v, torch.Tensor))
        return b


def run_config(
    arch: str,
    name: str,
    kind: str,
    peak_lr: float,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    extra = extra or {}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(arch, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if kind == "adamw":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif kind == "muon":
        opt = MuonHybridOptimizer(model, muon_lr=peak_lr, adam_lr=float(extra.get("adam_lr", 3e-3)), weight_decay=0.1, ns_steps=5)
    elif kind == "rgoa_ns":
        opt = RGOANSOptimizer(
            model.parameters(),
            lr=peak_lr,
            betas=(0.9, 0.95),
            nesterov=True,
            weight_decay=0.1,
            min_weyl_numel=16384,
            max_weyl_dim0=16384,
            gram_beta=float(extra.get("gram_beta", 0.9)),
            ns_cadence=int(extra.get("ns_cadence", 16)),
            ns_iters=int(extra.get("ns_iters", 6)),
            ns_damping=float(extra.get("ns_damping", 0.20)),
            inv_fourth=bool(extra.get("inv_fourth", False)),
            two_sided=True,
            blend_alpha=float(extra.get("blend_alpha", 0.75)),
            use_simplex_gram=bool(extra.get("use_simplex_gram", False)),
            n_simplex_slots=int(extra.get("n_simplex_slots", 4)),
            bf16_sr_state=True,
        )
    else:
        raise ValueError(kind)

    model.train()
    train_wall_s = 0.0
    wc_snap: Optional[Dict[str, float]] = None

    for step in range(max_steps):
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()

        cur_lr = cosine_lr(step, max_steps, peak_lr, warmup=25)
        if kind == "muon":
            opt.set_lr_scale(cur_lr / max(peak_lr, 1e-12))
        else:
            for g in opt.param_groups:
                g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - ts0

        if match_wall_s is not None and wc_snap is None and train_wall_s >= match_wall_s:
            vce_w = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
            wc_snap = {"step": float(step + 1), "train_s": train_wall_s, "val_ce": vce_w, "val_ppl": math.exp(min(vce_w, 20.0))}

    vce_f = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    if wc_snap is None:
        wc_snap = {"step": float(max_steps), "train_s": train_wall_s, "val_ce": vce_f, "val_ppl": math.exp(min(vce_f, 20.0))}

    if isinstance(opt, RGOANSOptimizer):
        ms = opt.memory_summary()
        opt_mb, opt_bpp = ms["optimizer_state_mb"], ms["bytes_per_param"]
    elif isinstance(opt, MuonHybridOptimizer):
        sb = opt.state_bytes()
        opt_mb, opt_bpp = sb / (1024.0 ** 2), sb / max(n_params, 1)
    else:
        sb = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor))
        opt_mb, opt_bpp = sb / (1024.0 ** 2), sb / max(n_params, 1)

    return {
        "name": name,
        "kind": kind,
        "peak_lr": peak_lr,
        "extra": extra,
        "val_ce": vce_f,
        "val_ppl": math.exp(min(vce_f, 20.0)),
        "wc_val_ce": wc_snap["val_ce"],
        "wc_val_ppl": wc_snap["val_ppl"],
        "wc_step": int(wc_snap["step"]),
        "train_s": train_wall_s,
        "tok_s": (max_steps * 8 * 256) / max(train_wall_s, 1e-6),
        "opt_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("transformer", "ron"), required=True)
    parser.add_argument("--best-adam-lr", type=float, default=3e-3)
    parser.add_argument("--best-ns-lr", type=float, default=3e-3)
    parser.add_argument("--ns-cadence", type=int, default=32)
    parser.add_argument("--ns-damping", type=float, default=0.10)
    parser.add_argument("--blend-alpha", type=float, default=1.0)
    parser.add_argument("--use-simplex-gram", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    # Warm up Triton kernels + model
    p1 = torch.nn.Parameter(torch.randn(128, 4, 32, device=device))
    p2 = torch.nn.Parameter(torch.randn(128, device=device))
    o = RGOANSOptimizer([p1, p2], lr=1e-3, min_weyl_numel=64, ns_cadence=2, use_simplex_gram=True, bf16_sr_state=True)
    for _ in range(3):
        p1.grad = torch.randn_like(p1); p2.grad = torch.randn_like(p2); o.step()
    del p1, p2, o

    arch = "transformer_6L" if args.part == "transformer" else "ron_v5_256"
    m_tmp = build_model(arch, device, seed=0)
    xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
    l0.backward(); del m_tmp, l0; torch.cuda.empty_cache()

    print("=" * 130, flush=True)
    print(f"RGOA v2.5 MASTER SUITE — PART: {args.part.upper()} ({torch.cuda.get_device_name(0)}, 600 steps = 1.23M tok)", flush=True)
    print("=" * 130, flush=True)
    print(f"{'Arm':32s} | {'LR':>6s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'ValCE@T':>8s} | {'Stp@T':>5s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}", flush=True)
    print("-" * 120, flush=True)

    results: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "part": args.part, "arms": {}}

    if args.part == "transformer":
        # Phase 1: Fair LR sweeps for AdamW, Muon(TF32), and RGOA_NS5
        sweep = [
            ("AdamW_lr1e-3", "adamw", 1e-3, {}),
            ("AdamW_lr3e-3", "adamw", 3e-3, {}),
            ("AdamW_lr6e-3", "adamw", 6e-3, {}),
            ("AdamW_lr1e-2", "adamw", 1e-2, {}),
            ("MuonTF32_lr0.01", "muon", 0.01, {"adam_lr": 3e-3}),
            ("MuonTF32_lr0.02", "muon", 0.02, {"adam_lr": 3e-3}),
            ("MuonTF32_lr0.04", "muon", 0.04, {"adam_lr": 6e-3}),
            ("RGOA_NS5_lr3e-3_c16", "rgoa_ns", 3e-3, {"ns_cadence": 16, "ns_damping": 0.20, "blend_alpha": 0.75}),
            ("RGOA_NS5_lr6e-3_c16", "rgoa_ns", 6e-3, {"ns_cadence": 16, "ns_damping": 0.20, "blend_alpha": 0.75}),
            ("RGOA_NS5_lr1e-2_c16", "rgoa_ns", 1e-2, {"ns_cadence": 16, "ns_damping": 0.20, "blend_alpha": 0.75}),
        ]
        adam_s: Optional[float] = None
        best_ns_lr = 3e-3
        best_ns_ce = 999.0
        for name, kind, lr, ext in sweep:
            r = run_config(arch, name, kind, lr, 600, train_arr, val_arr, device, match_wall_s=adam_s, extra=ext)
            if name == "AdamW_lr3e-3":
                adam_s = r["train_s"]
            if kind == "rgoa_ns" and r["val_ce"] < best_ns_ce:
                best_ns_ce = r["val_ce"]
                best_ns_lr = lr
            results["arms"][name] = r
            print(
                f"{name:32s} | {lr:6.0e} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:8.4f} | "
                f"{r['wc_step']:5d} | {r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )

        # Phase 2: Tuning sweep at best RGOA_NS5 LR!
        print("-" * 120, flush=True)
        print(f"--- Tuning RGOA_NS5 at best_lr={best_ns_lr:.0e} (cadence=32 wall-clock, sharp damp/blend, Simplex-Gram) ---", flush=True)
        tune = [
            (f"RGOA_NS5_c32_b075", "rgoa_ns", best_ns_lr, {"ns_cadence": 32, "ns_damping": 0.20, "blend_alpha": 0.75}),
            (f"RGOA_NS5_c32_sharp", "rgoa_ns", best_ns_lr, {"ns_cadence": 32, "ns_damping": 0.10, "blend_alpha": 1.00}),
            (f"RGOA_NS5_c32_SimplexGram", "rgoa_ns", best_ns_lr, {"ns_cadence": 32, "ns_damping": 0.15, "blend_alpha": 0.85, "use_simplex_gram": True}),
        ]
        for name, kind, lr, ext in tune:
            r = run_config(arch, name, kind, lr, 600, train_arr, val_arr, device, match_wall_s=adam_s, extra=ext)
            results["arms"][name] = r
            print(
                f"{name:32s} | {lr:6.0e} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:8.4f} | "
                f"{r['wc_step']:5d} | {r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )
        out_path = Path(__file__).resolve().parents[2] / "results/rgoa_v25_master_transformer.json"
    else:
        stage8c = json.loads(Path(__file__).resolve().parents[2] / "results/rgoa_stage8c_wallclock_close.json".read_text())["archs"]["ron_v5_256"]
        adam_ref = stage8c["AdamW"]
        adam_s = float(adam_ref["train_s"])
        results["refs"] = {"AdamW_3e-3": adam_ref, "RGOAv1_3e-3": stage8c["RGOA_BF16SR_Fast"]}
        print(
            f"{'RONv5_AdamW_lr3e-3(ref)':32s} | {3e-3:6.0e} | {adam_ref['val_ce']:9.4f} | {adam_ref['val_ppl']:7.2f} | "
            f"{adam_ref['wc_val_ce']:8.4f} | {adam_ref['wc_step']:5d} | {adam_ref['tok_s']:7.0f} | {adam_ref['train_s']:7.2f} | "
            f"{adam_ref['opt_mb']:4.1f}({adam_ref['opt_bpp']:4.2f})",
            flush=True,
        )
        ron_arms = [
            ("RONv5_RGOA_NS5_lr3e-3", "rgoa_ns", 3e-3, {
                "ns_cadence": args.ns_cadence, "ns_damping": args.ns_damping,
                "blend_alpha": args.blend_alpha, "use_simplex_gram": args.use_simplex_gram,
            }),
        ]
        if abs(args.best_ns_lr - 3e-3) > 1e-6:
            ron_arms.append((f"RONv5_RGOA_NS5_bestLR", "rgoa_ns", args.best_ns_lr, {
                "ns_cadence": args.ns_cadence, "ns_damping": args.ns_damping,
                "blend_alpha": args.blend_alpha, "use_simplex_gram": args.use_simplex_gram,
            }))
        if abs(args.best_adam_lr - 3e-3) > 1e-6:
            ron_arms.append((f"RONv5_AdamW_bestLR", "adamw", args.best_adam_lr, {}))
        for name, kind, lr, ext in ron_arms:
            r = run_config(arch, name, kind, lr, 600, train_arr, val_arr, device, match_wall_s=adam_s, extra=ext)
            results["arms"][name] = r
            print(
                f"{name:32s} | {lr:6.0e} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['wc_val_ce']:8.4f} | "
                f"{r['wc_step']:5d} | {r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )
        out_path = Path(__file__).resolve().parents[2] / "results/rgoa_v25_master_ron.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
