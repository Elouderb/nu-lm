"""6-Layer Linear-Attention GPU Duel: Standard `KDAMixer` vs `PhiQKDAMixer` (3 New `Phi_q` Continuities).

Clean 4-arm ablation on pure 6-layer `d=256` LM (`600 steps = 1.23M tok`, `RGOANSOptimizer`):
  1. `Pure6L_KDA_Base`             : Standard `KDAMixer`
  2. `Pure6L_PhiQKDA_EraseRank`    : + Continuous Additive <-> Overwrite rank `beta_erase = q_kda(x) * beta_write`
  3. `Pure6L_PhiQKDA_Erase+Out`    : + Fused 1-launch `CenterGaugeOddPhiQResidual` continuous output gate
  4. `Pure6L_PhiQKDA_Full`         : + Construction A `Phi_q`-deformed sub-exponential intra-chunk decay

Saves -> `results/rgoa_phiq_kda_duel.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.model import RONConfig, RONModel
from ron.phiq_kda import PhiQKDAMixer

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_kda_arm(mode: str, device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=50257,
        d_model=256,
        n_layers=6,
        n_heads=4,
        max_seq_len=256,
        mixer_type="kda",
        kda_chunk_size=32,
        ffn_op="dense",
        routing_mode="static",
        use_engram=False,
    )
    model = RONModel(cfg).to(device)
    if mode == "base":
        return model
    flags = {
        "erase":     (True, False, False),
        "erase_out": (True, True,  False),
        "full":      (True, True,  True),
    }[mode]
    for idx, blk in enumerate(model.blocks):
        torch.manual_seed(seed + 400 + idx * 17)
        torch.cuda.manual_seed_all(seed + 400 + idx * 17)
        blk.mixer = PhiQKDAMixer(
            256, 4, chunk_size=32, decouple_erase=flags[0], phiq_out_gate=flags[1], phiq_decay=flags[2]
        ).to(device)
    return model


def run_arm(
    name: str,
    mode: str,
    steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_kda_arm(mode, device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = RGOANSOptimizer(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    model.train()
    train_s = 0.0
    for step in range(steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        cur_lr = cosine_lr(step, steps, 3e-3, warmup=25)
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
        train_s += time.perf_counter() - t0

    vce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    diags = [blk.mixer.last_diag for blk in model.blocks if isinstance(blk.mixer, PhiQKDAMixer) and blk.mixer.last_diag]
    return {
        "name": name,
        "mode": mode,
        "n_params": n_params,
        "val_ce": vce,
        "val_ppl": math.exp(min(vce, 20.0)),
        "train_s": train_s,
        "tok_s": (steps * 8 * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        "diag_layers": diags[:2],
    }


def main() -> None:
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    steps = 600

    print("=" * 116)
    print(f"PHIQ-KDA 6-LAYER LINEAR-ATTENTION DUEL (d=256, {steps} steps, RGOANS)")
    print("=" * 116)
    print(f"{'Arm':<28} | {'Params':>8} | {'ValCE':>9} | {'PPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6} | {'dCE':>8}")
    print("-" * 116)

    results = []
    base_ce = None
    for name, mode in [
        ("Pure6L_KDA_Base",          "base"),
        ("Pure6L_PhiQKDA_EraseRank", "erase"),
        ("Pure6L_PhiQKDA_Erase+Out", "erase_out"),
        ("Pure6L_PhiQKDA_Full",      "full"),
    ]:
        r = run_arm(name, mode, steps, train_arr, val_arr, device)
        if base_ce is None:
            base_ce = r["val_ce"]
        r["delta_ce"] = r["val_ce"] - base_ce
        results.append(r)
        print(
            f"{name:<28} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>9.4f} | "
            f"{r['val_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | "
            f"{r['peak_vram_mb']:>6.1f} | {r['delta_ce']:>+8.4f}",
            flush=True,
        )
        if r["diag_layers"]:
            print(f"   diag(L0,L1): {r['diag_layers']}", flush=True)

    out_path = REPO_ROOT / "results/rgoa_phiq_kda_duel.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"steps": steps, "results": results}, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
