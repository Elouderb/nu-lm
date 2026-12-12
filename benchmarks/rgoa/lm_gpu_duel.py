"""Stage 8 GPU Language Modeling Duel: RGOAOptimizer vs AdamW on Transformer & RON-v5 (Section 8 & 10).

Trains two real GPU language models on `edu_pilot` GPT-2 tokens (`B=8, T=256`, 400 steps = 819K tokens)
with IDENTICAL data order, IDENTICAL initialization seeds, BF16 autocast, cosine LR schedule, and
separately tuned peak LR per optimizer arm:
  1. Small Conventional Dense Llama-style Transformer (`d=256, 6L, SwiGLU + RoPE + SDPA`)
  2. Matched `RON-v5` Post-Transformer 120U (`d=256, 4L x 2 loops = 8 effective layers`, Weyl+Quat+Split+Herm+GDA+MLA)

Optimizer arms compared:
  - `AdamW`          : Standard LLM baseline (`betas=(0.9, 0.95)`, `wd=0.1`, `8.0 B/param`)
  - `RGOA_Full`      : Per-tensor Weyl B(c_p) + GDA memory + Nesterov + coord RMS (`8.0 B/param`, secant every 16 steps)
  - `RGOA_Lite_4B`   : Half-VRAM RGOA (`rms_norm_mode="tensor"`, `4.0 B/param` — 50% less optimizer VRAM than AdamW!)
  - `RGOA_SelfApply` : `RGOA_Full` + periodic `Direct_MatchedParam` self-applied probe step every 32 steps

Reports honest Val CE / Val PPL, end-to-end tok/s, total grad+probe evaluations, peak GPU VRAM (MB),
and persistent optimizer bytes/param -> `results/rgoa_stage8_lm_gpu_duel.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from optimizers.rgoa.optimizer import RGOAOptimizer
from ron.model import RONConfig, RONModel

TRAIN_BIN = Path(__file__).resolve().parents[2] / "data/edu_pilot/train.bin"
VAL_BIN = Path(__file__).resolve().parents[2] / "data/edu_pilot/val.bin"
OUT_JSON = Path(__file__).resolve().parents[2] / "results/rgoa_stage8_lm_gpu_duel.json"


def load_memmap(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(arr: np.ndarray, step: int, batch_size: int, seq_len: int, device: torch.device, seed_offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic identical-order batch sampler across all optimizer arms."""
    rng = np.random.default_rng(100000 + seed_offset + step)
    max_start = len(arr) - seq_len - 2
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int64)
    y_np = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    return torch.from_numpy(x_np).to(device, non_blocking=True), torch.from_numpy(y_np).to(device, non_blocking=True)


def build_model(arch: str, device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if arch == "transformer_6L":
        cfg = RONConfig(
            vocab_size=50304,
            d_model=256,
            n_layers=6,
            n_heads=4,
            max_seq_len=256,
            block_type="standard",
            ffn_op="dense",
            ffn_gate="swiglu",
            mixer_type="sdpa",
            use_engram=False,
            routing_mode="static",
        )
    elif arch == "ron_v5_256":
        cfg = RONConfig(
            vocab_size=50304,
            d_model=256,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=256,
            block_type="post_transformer_120u",
            v5_h_weyl=1024,
            v5_h_herm=320,
            v5_h_quad=640,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=32,
            kda_chunk_size=32,
            gda_chunk_size=16,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=False,
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=16,
        )
    else:
        raise ValueError(f"Unknown arch: {arch!r}")
    return RONModel(cfg).to(device)


@torch.no_grad()
def evaluate_val(model: RONModel, val_arr: np.ndarray, device: torch.device, n_batches: int = 32, batch_size: int = 8, seq_len: int = 256) -> float:
    model.eval()
    tot_loss = 0.0
    for i in range(n_batches):
        xb, yb = get_batch(val_arr, i, batch_size, seq_len, device, seed_offset=999999)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        tot_loss += float(loss.item())
    model.train()
    return tot_loss / n_batches


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup: int = 20) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total_steps - warmup, 1))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def run_arm(
    arch: str,
    arm: str,
    peak_lr: float,
    steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    seq_len: int = 256,
    secant_cadence: int = 16,
    meta_cadence: int = 32,
    val_batches: int = 32,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(arch, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if arm == "AdamW":
        opt: Any = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.1)
    elif arm == "RGOA_Full":
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            enable_self_apply=False,
        )
    elif arm == "RGOA_Lite_4B":
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="tensor", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            enable_self_apply=False,
        )
    elif arm == "RGOA_SelfApply":
        opt = RGOAOptimizer(
            model.parameters(), lr=peak_lr, betas=(0.9, 0.95), nesterov=True, weight_decay=0.1,
            rms_norm_mode="coord", block_size=32, K=8, r_key=10, delta=0.5, alpha_mem=0.7,
            enable_self_apply=True, meta_lr=0.05,
        )
    else:
        raise ValueError(arm)

    model.train()
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    grad_evals = 0
    extra_evals = 0
    val_curve: List[Tuple[int, float, float]] = []

    for step in range(steps):
        cur_lr = cosine_lr(step, steps, peak_lr, warmup=min(20, steps // 5))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        xb, yb = get_batch(train_arr, step, batch_size, seq_len, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        if not torch.isfinite(loss):
            return {"val_ce": 99.0, "val_ppl": 1e9, "tok_s": 0.0, "peak_vram_mb": 0.0, "opt_bpp": 0.0, "diverged": True}

        loss.backward()
        grad_evals += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        is_rgoa = isinstance(opt, RGOAOptimizer)
        do_secant = is_rgoa and ((step + 1) % secant_cadence == 0)
        do_meta = is_rgoa and opt.enable_self_apply and ((step + 1) % meta_cadence == 0)

        # Optional self-applied meta probe BEFORE committing step (uses pre-step snapshot & independent batch B!)
        if do_meta:
            xb_p, yb_p = get_batch(train_arr, step, batch_size, seq_len, device, seed_offset=500000)

            def probe_fn(tparams: Dict[str, torch.Tensor]) -> torch.Tensor:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, lp, _ = functional_call(model, tparams, (xb_p,), {"targets": yb_p, "sync_stats": False})
                    return lp

            opt.self_apply_meta_step(model, probe_fn)
            extra_evals += 1

        if is_rgoa:
            opt.step(capture_secant=do_secant)
        else:
            opt.step()

        # Zero-snapshot same-batch secant backward!
        if do_secant:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss2, _ = model(xb, targets=yb, sync_stats=False)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.secant_update()
            extra_evals += 1

        if (step + 1) in (steps // 2, steps):
            torch.cuda.synchronize(device)
            el = time.perf_counter() - t0
            v_ce = evaluate_val(model, val_arr, device, n_batches=val_batches, batch_size=batch_size, seq_len=seq_len)
            val_curve.append((step + 1, el, v_ce))

    torch.cuda.synchronize(device)
    total_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    if isinstance(opt, RGOAOptimizer):
        msum = opt.memory_summary()
        opt_mb = msum["optimizer_state_mb"]
        opt_bpp = msum["bytes_per_param"]
        sec_acc = opt.secant_tensors_accepted
        lr_mult = opt._last_lr_mult
    else:
        st_bytes = sum(
            v.numel() * v.element_size()
            for st in opt.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        opt_mb = st_bytes / (1024.0 * 1024.0)
        opt_bpp = st_bytes / max(n_params, 1)
        sec_acc = 0
        lr_mult = 1.0

    final_ce = val_curve[-1][2]
    total_tokens = steps * batch_size * seq_len
    return {
        "peak_lr": peak_lr,
        "params_m": n_params / 1e6,
        "val_ce": final_ce,
        "val_ppl": math.exp(min(final_ce, 20.0)),
        "mid_ce": val_curve[0][2],
        "tok_s": total_tokens / max(total_s, 1e-6),
        "wall_s": total_s,
        "grad_evals": grad_evals,
        "extra_evals": extra_evals,
        "peak_vram_mb": peak_vram_mb,
        "opt_state_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "secant_acc": sec_acc,
        "final_lr_mult": lr_mult,
        "diverged": False,
    }


def main() -> None:
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    tune_steps = 80
    full_steps = 400
    lr_grids = {
        "AdamW": [3e-4, 1e-3, 3e-3],
        "RGOA_Full": [3e-4, 1e-3, 3e-3],
        "RGOA_Lite_4B": [1e-3, 3e-3, 1e-2],
        "RGOA_SelfApply": [3e-4, 1e-3, 3e-3],
    }

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "train_tokens_per_run": full_steps * 8 * 256,
        "full_steps": full_steps,
        "archs": {},
    }

    print("=" * 124)
    print(f"RGOA STAGE 8 GPU LM DUEL on {torch.cuda.get_device_name(0)} (edu_pilot, 400 steps = 819K tok, BF16, LR tuned on 80-step screen)")
    print("=" * 124)

    for arch in ("transformer_6L", "ron_v5_256"):
        print(f"\n=== Architecture: {arch} ===", flush=True)
        print(
            f"{'Arm':16s} | {'BestLR':>7s} | {'ValCE':>7s} | {'ValPPL':>8s} | {'Tok/s':>8s} | "
            f"{'Grads+Ext':>10s} | {'PeakVRAM':>9s} | {'OptMB(B/p)':>12s}",
            flush=True,
        )
        print("-" * 102, flush=True)
        arch_res: Dict[str, Any] = {}
        for arm in ("AdamW", "RGOA_Full", "RGOA_Lite_4B", "RGOA_SelfApply"):
            # Quick clean 80-step LR screen on held-out val
            best_lr = lr_grids[arm][0]
            best_ce = 99.0
            for lr in lr_grids[arm]:
                tr = run_arm(arch, arm, lr, tune_steps, train_arr, val_arr, device, val_batches=16)
                if tr["val_ce"] < best_ce:
                    best_ce = tr["val_ce"]
                    best_lr = lr
            # Full 400-step evaluation with tuned LR!
            res = run_arm(arch, arm, best_lr, full_steps, train_arr, val_arr, device, val_batches=32)
            arch_res[arm] = res
            print(
                f"{arm:16s} | {best_lr:7.4f} | {res['val_ce']:7.4f} | {res['val_ppl']:8.2f} | "
                f"{res['tok_s']:8.0f} | {res['grad_evals']:4d}+{res['extra_evals']:<5d} | "
                f"{res['peak_vram_mb']:7.1f}MB | {res['opt_state_mb']:5.1f}({res['opt_bpp']:4.2f})",
                flush=True,
            )
        results["archs"][arch] = arch_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
