"""Stacked GPU LM Duel: Algebraic Triad Mixer (KDA + Simplex + (s,q) Split-GDA) + BasisProj + RGOA_BF16SR_Fast.

Evaluates our new `AlgebraicTriadMixer` stacked with every verified optimization from this session:
  - Exact Basis-Projected Ternary Backward Cut (`ron/heisenberg.py`, promoted & bit-exact)
  - 1-pass TRI-9 Triton 4.01 B/p `RGOA_BF16SR_Fast` optimizer (`optimizers/rgoa/optimizer.py`)
  - 4L x 2 loops = 8 effective layers `RON-v5` (`d=256`, `edu_pilot`, 600 steps = 1.23M tokens, BF16)

Arms (identical seed=42, identical batch stream, peak_lr=3e-3, warmup=25):
  1. `RONv5_Base + AdamW`             : Baseline RON-v5 (`ron_v4_quad_mla`) + PyTorch C++ fused AdamW (8.00 B/p)
  2. `RONv5_Base + RGOA_BF16SR`       : Baseline RON-v5 + `RGOA_BF16SR_Fast` (4.01 B/p)
  3. `Triad_Add(L1) + RGOA_BF16SR`    : Swap L1 mixer -> `AlgebraicTriadMixer(combine_mode="additive")` (control!)
  4. `Triad_Alg(L1) + RGOA_BF16SR`    : Swap L1 mixer -> `AlgebraicTriadMixer(combine_mode="algebraic")` (full!)
  5. `Triad_Alg(L1,2) + RGOA_BF16SR`  : Swap BOTH non-MLA mixers (L1 & L2) -> `AlgebraicTriadMixer(combine_mode="algebraic")`!

Also captures post-training diagnostics of `AlgebraicTriadMixer` (branch router probabilities,
Simplex focus sharpness `p_max` / entropy, `(s,q)` mean `q_t`, bridge & bilinear scales).

Saves -> `results/rgoa_triad_mixer_duel.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from optimizers.rgoa.optimizer import RGOAOptimizer
from ron.triad_mixer import AlgebraicTriadMixer

OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_triad_mixer_duel.json"


def build_triad_variant(
    variant: str,
    device: torch.device,
    seed: int = 42,
) -> Tuple[torch.nn.Module, List[int]]:
    """Build `ron_v5_256` and cleanly swap designated non-MLA mixer slots with `AlgebraicTriadMixer`."""
    model = build_model("ron_v5_256", device, seed=seed)
    swapped: List[int] = []

    if variant == "base":
        return model, swapped

    if variant == "triad_add_L1":
        slots, mode = [1], "additive"
    elif variant == "triad_alg_L1":
        slots, mode = [1], "algebraic"
    elif variant == "triad_alg_L12":
        slots, mode = [1, 2], "algebraic"
    else:
        raise ValueError(f"Unknown variant: {variant!r}")

    for idx in slots:
        torch.manual_seed(seed + 1000 + idx * 31)
        torch.cuda.manual_seed_all(seed + 1000 + idx * 31)
        blk = model.blocks[idx]
        assert not getattr(blk, "_decoupled_q", False), f"Layer {idx} uses decoupled Q MLA; do not overwrite!"
        blk.mixer = AlgebraicTriadMixer(
            d_model=256,
            n_heads=4,
            chunk_size_kda=32,
            chunk_size_gda=16,
            n_simplex_slots=4,
            combine_mode=mode,
            use_sq_split=True,
            shared_rot_plane=True,
            dropout=0.0,
        ).to(device)
        swapped.append(idx)

    return model, swapped


@torch.no_grad()
def collect_triad_diagnostics(
    model: torch.nn.Module,
    swapped: List[int],
    val_arr: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    if not swapped:
        return {}
    model.eval()
    xb, _ = get_batch(val_arr, 0, 8, 256, device, seed_offset=999999)
    # Feed normalized token embeddings directly as representative latent input (exact scale matching RMSNorm(h)!)
    h0 = torch.nn.functional.rms_norm(model.tok_emb(xb), (256,))
    out: Dict[str, Any] = {}
    for idx in swapped:
        m = model.blocks[idx].mixer
        if isinstance(m, AlgebraicTriadMixer):
            out[f"L{idx}"] = m.diagnostics(h0)
    model.train()
    return out


def run_arm(
    name: str,
    variant: str,
    opt_kind: str,
    peak_lr: float,
    max_steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: Optional[float] = None,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model, swapped = build_triad_variant(variant, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    secant_cadence = 0
    if opt_kind == "AdamW":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif opt_kind == "RGOA_BF16SR_Fast":
        secant_cadence = 32
        opt = RGOAOptimizer(
            model.parameters(),
            lr=peak_lr,
            betas=(0.9, 0.95),
            nesterov=True,
            weight_decay=0.1,
            rms_norm_mode="coord",
            block_size=32,
            K=8,
            r_key=10,
            delta=0.5,
            alpha_mem=0.7,
            min_weyl_numel=16384,
            max_weyl_dim0=16384,
            key_cadence=32,
            disable_weyl=False,
            use_triton=True,
            bf16_sr_state=True,
        )
    else:
        raise ValueError(opt_kind)

    model.train()
    train_wall_s = 0.0
    grad_evals = 0
    extra_evals = 0
    wc_snap: Optional[Dict[str, float]] = None

    for step in range(max_steps):
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()

        cur_lr = cosine_lr(step, max_steps, peak_lr, warmup=25)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        grad_evals += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        is_rgoa = isinstance(opt, RGOAOptimizer)
        do_secant = is_rgoa and secant_cadence > 0 and ((step + 1) % secant_cadence == 0)

        if is_rgoa:
            opt.step(capture_secant=do_secant)
        else:
            opt.step()

        if do_secant:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss2, _ = model(xb, targets=yb, sync_stats=False)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.secant_update()
            extra_evals += 1

        torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - ts0

        if match_wall_s is not None and wc_snap is None and train_wall_s >= match_wall_s:
            vce_w = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
            wc_snap = {
                "step": float(step + 1),
                "train_s": train_wall_s,
                "val_ce": vce_w,
                "val_ppl": math.exp(min(vce_w, 20.0)),
            }

    vce_f = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    if wc_snap is None:
        wc_snap = {
            "step": float(max_steps),
            "train_s": train_wall_s,
            "val_ce": vce_f,
            "val_ppl": math.exp(min(vce_f, 20.0)),
        }

    diag = collect_triad_diagnostics(model, swapped, val_arr, device)

    if isinstance(opt, RGOAOptimizer):
        msum = opt.memory_summary()
        opt_mb, opt_bpp = msum["optimizer_state_mb"], msum["bytes_per_param"]
    else:
        st_b = sum(
            v.numel() * v.element_size()
            for st in opt.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        opt_mb, opt_bpp = st_b / (1024.0 ** 2), st_b / max(n_params, 1)

    return {
        "name": name,
        "variant": variant,
        "optimizer": opt_kind,
        "n_params": n_params,
        "val_ce": vce_f,
        "val_ppl": math.exp(min(vce_f, 20.0)),
        "wc_val_ce": wc_snap["val_ce"],
        "wc_val_ppl": wc_snap["val_ppl"],
        "wc_step": int(wc_snap["step"]),
        "train_s": train_wall_s,
        "tok_s": (max_steps * 8 * 256) / max(train_wall_s, 1e-6),
        "grad_evals": grad_evals,
        "extra_evals": extra_evals,
        "opt_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "triad_diag": diag,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick-profile", action="store_true", help="Time 15 fwd+bwd steps per variant and exit.")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    if args.quick_profile:
        print("=== Quick 15-step BF16 fwd+bwd profile (B=8, T=256, RON-v5 d=256 4Lx2) ===", flush=True)
        xb, yb = get_batch(train_arr, 0, 8, 256, device)
        for var in ("base", "triad_add_L1", "triad_alg_L1", "triad_alg_L12"):
            m, _ = build_triad_variant(var, device, seed=42)
            n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
            for _ in range(3):
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, l, _ = m(xb, targets=yb, sync_stats=False)
                l.backward()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(15):
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, l, _ = m(xb, targets=yb, sync_stats=False)
                l.backward()
            torch.cuda.synchronize(device)
            dt = (time.perf_counter() - t0) / 15.0
            print(f"  {var:15s} | params={n_p/1e6:7.3f}M | {dt*1000:6.1f} ms/step | {2048/dt:7.0f} tok/s | est 600stp={dt*600:5.1f}s", flush=True)
            del m
            torch.cuda.empty_cache()
        return

    # Warm up Triton kernels + model forward/backward before timing!
    for var in ("base", "triad_alg_L1"):
        m_tmp, _ = build_triad_variant(var, device, seed=0)
        xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
        l0.backward()
        del m_tmp, l0
    p = torch.nn.Parameter(torch.randn(128, 128, device=device, dtype=torch.float32))
    o = RGOAOptimizer([p], lr=1e-3, disable_weyl=False, use_triton=True, bf16_sr_state=True, min_weyl_numel=64)
    p.grad = torch.randn_like(p); o.step(capture_secant=True)
    p.grad = torch.randn_like(p); o.secant_update()
    p.grad = torch.randn_like(p); o.step()
    del p, o
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    max_steps = args.steps
    # Load exact Stage-8C RONv5_Base+AdamW reference (same seed=42, edu_pilot, 600 steps, peak_lr=3e-3!)
    stage8c_path = Path(__file__).resolve().parents[2] / "results/rgoa_stage8c_wallclock_close.json"
    adam_ref: Optional[Dict[str, Any]] = None
    if max_steps == 600 and stage8c_path.exists():
        adam_ref = json.loads(stage8c_path.read_text())["archs"]["ron_v5_256"]["AdamW"]

    arms = [
        ("RONv5_Base+RGOA_4B", "base", "RGOA_BF16SR_Fast"),
        ("Triad_Add(L1)+RGOA", "triad_add_L1", "RGOA_BF16SR_Fast"),
        ("Triad_Alg(L1)+RGOA", "triad_alg_L1", "RGOA_BF16SR_Fast"),
        ("Triad_Alg(L1,2)+RGOA", "triad_alg_L12", "RGOA_BF16SR_Fast"),
    ]
    if adam_ref is None:
        arms.insert(0, ("RONv5_Base+AdamW", "base", "AdamW"))

    print("=" * 136, flush=True)
    print(
        f"ALGEBRAIC TRIAD MIXER (KDA + Simplex + (s,q) Split-GDA) STACKED GPU LM DUEL "
        f"({torch.cuda.get_device_name(0)}, RON-v5 d=256 4Lx2, {max_steps} steps = {max_steps*2048/1e6:.2f}M tok)",
        flush=True,
    )
    print("=" * 136, flush=True)
    print(
        f"{'Arm':22s} | {'Params':>9s} | {'ValCE@End':>9s} | {'PPL@End':>7s} | {'ValCE@T':>8s} | "
        f"{'Stp@T':>5s} | {'Tok/s':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s} | {'OptMB(B/p)':>11s}",
        flush=True,
    )
    print("-" * 124, flush=True)

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "max_steps": max_steps,
        "arms": {},
    }
    adam_s: Optional[float] = None
    if adam_ref is not None:
        adam_s = float(adam_ref["train_s"])
        results["arms"]["RONv5_Base+AdamW_ref"] = adam_ref
        print(
            f"{'RONv5_Base+AdamW(ref)':22s} | {15.533:8.3f}M | {adam_ref['val_ce']:9.4f} | {adam_ref['val_ppl']:7.2f} | "
            f"{adam_ref['wc_val_ce']:8.4f} | {adam_ref['wc_step']:5d} | {adam_ref['tok_s']:6.0f} | {adam_ref['train_s']:7.2f} | "
            f"{adam_ref['peak_vram_mb']:6.1f} | {adam_ref['opt_mb']:4.1f}({adam_ref['opt_bpp']:4.2f})",
            flush=True,
        )

    for name, variant, opt_kind in arms:
        r = run_arm(
            name=name,
            variant=variant,
            opt_kind=opt_kind,
            peak_lr=3e-3,
            max_steps=max_steps,
            train_arr=train_arr,
            val_arr=val_arr,
            device=device,
            match_wall_s=adam_s,
        )
        if adam_s is None:
            adam_s = r["train_s"]
        results["arms"][name] = r
        print(
            f"{name:22s} | {r['n_params']/1e6:8.3f}M | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | "
            f"{r['wc_val_ce']:8.4f} | {r['wc_step']:5d} | {r['tok_s']:6.0f} | {r['train_s']:7.2f} | "
            f"{r['peak_vram_mb']:6.1f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
            flush=True,
        )

    print("\n--- Post-Training Algebraic Triad Mixer Diagnostics ---", flush=True)
    for name, r in results["arms"].items():
        if r.get("triad_diag"):
            print(f"  {name}: {json.dumps(r['triad_diag'])}", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
