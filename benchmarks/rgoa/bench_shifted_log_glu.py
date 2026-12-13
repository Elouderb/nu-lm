"""GPU Duel: Fused Triton `s = -1` Shifted-Log GLU (`LANG-55`, `OPT-59`) vs `s = 1` PhiQ-GLU vs `SwiGLU` vs `Octonion-SwiGLU`.

Tests on `transformer_6L` (`d=256`, 600 steps = 1.23M tok, `RGOANSOptimizer`) and evaluates BOTH:
  1. In-domain `edu_pilot` validation CE / PPL
  2. Held-out **OOD Python code** validation CE / PPL (local `ron/*.py` + `optimizers/*.py` tokenized
     with GPT-2 BPE — directly checking `LANG-55`'s `-0.146` OOD Python win at real GPU scale!)

Saves -> `results/rgoa_shifted_log_glu_duel.json`.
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

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_ood_python_tokens() -> np.ndarray:
    """Tokenize held-out local Python source files (`ron/` + `optimizers/`) with GPT-2 for exact OOD code eval."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    py_files = sorted(list((REPO_ROOT / "ron").glob("*.py")) + list((REPO_ROOT / "optimizers" / "rgoa").glob("*.py")))
    ids = []
    for pf in py_files[:25]:
        txt = pf.read_text(encoding="utf-8", errors="ignore")
        ids.extend(enc.encode(txt, disallowed_special=()))
        ids.append(enc.eot_token)
    return np.asarray(ids, dtype=np.uint16)


def build_gate_model(gate: str, device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=50257,
        d_model=256,
        n_layers=6,
        n_heads=4,
        max_seq_len=256,
        mixer_type="sdpa",
        ffn_op="dense",
        ffn_gate=gate,
        routing_mode="static",
        use_engram=False,
    )
    return RONModel(cfg).to(device)


def run_arm(
    name: str,
    gate: str,
    steps: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    ood_py_arr: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_gate_model(gate, device, seed=42)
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

    val_ce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
    py_ce = evaluate_val(model, ood_py_arr, device, n_batches=32, batch_size=8, seq_len=256)
    return {
        "name": name,
        "gate": gate,
        "n_params": n_params,
        "val_ce": val_ce,
        "val_ppl": math.exp(min(val_ce, 20.0)),
        "ood_py_ce": py_ce,
        "ood_py_ppl": math.exp(min(py_ce, 20.0)),
        "train_s": train_s,
        "tok_s": (steps * 8 * 256) / max(train_s, 1e-6),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def main() -> None:
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    ood_py_arr = build_ood_python_tokens()
    steps = 600

    print("=" * 124)
    print(f"FUSED s=-1 SHIFTED-LOG GLU DUEL (transformer_6L, {steps} steps, RGOANS | OOD Python tokens={len(ood_py_arr):,})")
    print("=" * 124)
    print(f"{'Arm':<24} | {'Params':>8} | {'ValCE':>8} | {'PPL':>7} | {'OOD_PyCE':>8} | {'PyPPL':>7} | {'Tok/s':>7} | {'Time(s)':>7} | {'PeakMB':>6}")
    print("-" * 124)

    arms = [
        ("SwiGLU_Base",           "swiglu"),
        ("PhiQ_s1_3Halley_GLU",   "phiq_glu"),
        ("Fused_ShiftedLog_s-1",  "shifted_log_glu"),
        ("Fused_Octonion_SwiGLU", "octonion_swiglu"),
    ]
    results = []
    for name, gate in arms:
        r = run_arm(name, gate, steps, train_arr, val_arr, ood_py_arr, device)
        results.append(r)
        print(
            f"{name:<24} | {r['n_params']/1e6:>7.3f}M | {r['val_ce']:>8.4f} | {r['val_ppl']:>7.2f} | "
            f"{r['ood_py_ce']:>8.4f} | {r['ood_py_ppl']:>7.2f} | {r['tok_s']:>7.0f} | {r['train_s']:>7.2f} | {r['peak_vram_mb']:>6.1f}",
            flush=True,
        )

    out_path = REPO_ROOT / "results/rgoa_shifted_log_glu_duel.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"steps": steps, "ood_py_tokens": int(len(ood_py_arr)), "results": results}, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
