"""Round 52 — RON-v5 FFN-Width Efficiency Screen (d=512, 12->24 Quad-Triad + Weyl-MLA)!

Tests whether scaling our tiny 2.48 MB (d=512) / 29.73 MB (d=1792) 4-Algebra Quartet FFN buys
meaningful CE/PPL improvement WITHOUT blowing up compute — now powered by the full RON-v5 Triton v2
suite (fused GDA Van Loan 3x3 + C=32 GDA + C=64 KDA + Weyl8 prep/out + DFT4 dual SwiGLU + Ternary STE)!

Exact apples-to-apples vs R49-3 (`5.5642` CE / `260.92` PPL, `51.49M`, `76.9 MB` / `2.48 MB` FFN,
`engram_table_size=32768`, `seed=42`, 800 steps x 4,096 = 3.28M tok, Det65k R1/R2 sweep):
  - Arm 1 (`r52_1_v5_ffn_1p5x_uniform`): Weyl/Herm/Quat/Split = 2016 / 1008 / 1008 / 1008 (+50% FFN, ~3.72 MB)
  - Arm 2 (`r52_2_v5_ffn_2x_asym`)     : Weyl/Herm/Quat/Split = 2688 /  672 / 1344 / 1344 (+75% FFN, ~4.34 MB,
                                         keeps the 2x-executed Herm+PhiQ at 1.0x while doubling 1x experts!)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ron.model import RONModel
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round52_ffn_width_screen_summary.json")


@torch.no_grad()
def det_val_ce(
    model: RONModel,
    val_tokens: np.ndarray,
    seq_len: int = 512,
    n_seqs: int = 128,
    device: torch.device = torch.device("cuda"),
) -> float:
    model.eval()
    total_loss, total_toks = 0.0, 0
    for start in range(0, n_seqs, 4):
        end = min(start + 4, n_seqs)
        x = torch.from_numpy(
            np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(start, end)])
        ).to(device)
        y = torch.from_numpy(
            np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(start, end)])
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    return total_loss / max(total_toks, 1)


def build_v5_width_model(h_weyl: int, h_herm: int, h_quad: int, device: torch.device) -> RONModel:
    cfg = get_preset("ron_v5_post120u_512", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=0.32)
    cfg.engram_table_size = 32768  # Exact R49-3 apples-to-apples parity!
    cfg.v5_h_weyl = h_weyl
    cfg.v5_h_herm = h_herm
    cfg.v5_h_quad = h_quad
    return RONModel(cfg).to(device)


def _make_opt(model: RONModel, lr: float) -> torch.optim.Optimizer:
    tern, eng, dec, nodec = [], [], [], []
    for n, p in model.named_parameters():
        if "B_ternary" in n:
            tern.append(p)
        elif "engram_store" in n:
            eng.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    return torch.optim.AdamW(
        [
            {"params": dec, "lr": lr, "weight_decay": 0.1, "lr_mult": 1.0},
            {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0},
            {"params": eng, "lr": lr * 2.0, "weight_decay": 0.0, "lr_mult": 2.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )


def _grab_diag(model: RONModel, layer_idx: int = 6) -> Dict[str, object]:
    blk = model.blocks[layer_idx]
    if hasattr(blk, "last_diag") and blk.last_diag:
        return dict(blk.last_diag)
    return {}


def run_arm(
    name: str,
    h_weyl: int,
    h_herm: int,
    h_quad: int,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 800,
    bs: int = 1,
    grad_accum: int = 8,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(
        f"\n{'='*106}\n[ROUND 52] {name} | Weyl={h_weyl} / Herm={h_herm} / Quat={h_quad} / Split={h_quad} | d=512, 12->24\n{'='*106}",
        flush=True,
    )
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_v5_width_model(h_weyl, h_herm, h_quad, device)
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(Op/FFN: {s['ffn_deployed_mb']:.2f} MB, BPW={s['ffn_bpw_raw']:.4f})",
        flush=True,
    )

    # Causality quick check
    model.eval()
    c1 = torch.randint(0, 49152, (1, 32), device=device)
    c2 = c1.clone()
    c2[:, 16:] = torch.randint(0, 49152, (1, 16), device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l1, _, _ = model(c1)
        l2, _, _ = model(c2)
    c_err = (l1[:, :16] - l2[:, :16]).abs().max().item()
    assert c_err < 1e-3, f"Causality failed on {name}: {c_err}"
    print(f"  [PASS] Causality={c_err:.2e}", flush=True)

    opt = _make_opt(model, lr)
    model.train()
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    static_x = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    static_y = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    scale = 1.0 / grad_accum
    cg = None
    static_ce = None
    try:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_w, _ = model(static_x, static_y, sync_stats=False)
                    (loss_w * scale).backward()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        cg = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(cg):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss_g, stats_g = model(static_x, static_y, sync_stats=False)
                (loss_g * scale).backward()
        static_ce = stats_g["ce_tensor"]
        torch.cuda.synchronize(device)
        print("  [accel] CUDA Graph captured cleanly!", flush=True)
    except Exception as exc:
        cg = None
        print(f"  [accel] CUDA Graph skipped ({type(exc).__name__}: {str(exc)[:100]}); running eager BF16", flush=True)
        del model, opt
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        model = build_v5_width_model(h_weyl, h_herm, h_quad, device)
        opt = _make_opt(model, lr)
        model.train()

    torch.cuda.reset_peak_memory_stats(device)
    rng = np.random.default_rng(42)
    hi_off = len(train_tokens) - seq_len - 2
    t0 = time.perf_counter()
    toks = 0
    warmup = 40

    for step in range(1, steps + 1):
        if step <= warmup:
            base_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            base_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]

        opt.zero_grad(set_to_none=False)
        ce_acc = 0.0
        for _ in range(grad_accum):
            offs = rng.integers(0, hi_off, size=bs)
            bx = np.stack([train_tokens[o : o + seq_len].astype(np.int64) for o in offs])
            by = np.stack([train_tokens[o + 1 : o + 1 + seq_len].astype(np.int64) for o in offs])
            if cg is not None:
                static_x.copy_(torch.from_numpy(bx), non_blocking=True)
                static_y.copy_(torch.from_numpy(by), non_blocking=True)
                cg.replay()
                if step % 200 == 0 or step == 1:
                    ce_acc += float(static_ce.item()) * scale
            else:
                x = torch.from_numpy(bx).to(device, non_blocking=True)
                y = torch.from_numpy(by).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_e, st_e = model(x, y, sync_stats=False)
                    (loss_e * scale).backward()
                if step % 200 == 0 or step == 1:
                    ce_acc += float(st_e["ce_tensor"].item()) * scale
            toks += bs * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"  step {step:3d}/{steps} | train_ce={ce_acc:.4f} | {toks/max(dt,1e-6):.0f} tok/s | {dt:.1f}s", flush=True)

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    r_sweep = {}
    visit_diags = {}
    for r_eval in (1, 2):
        model.cfg.loop_repeats = r_eval
        r_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
        visit_diags[f"v{r_eval-1}"] = _grab_diag(model, layer_idx=6)
    model.cfg.loop_repeats = 2
    ce = r_sweep["R2"]
    ppl = round(math.exp(min(ce, 20.0)), 2)

    print(f"  [Layer-6 Visit-0 Diag] {visit_diags['v0']}", flush=True)
    print(f"  [Layer-6 Visit-1 Diag] {visit_diags['v1']}", flush=True)
    print(
        f"  [DONE] Det65k CE={ce:.4f} (PPL={ppl:.2f}) | Sweep={r_sweep} | "
        f"Params={s['trainable_params']/1e6:.2f}M | Deployed={s['deployed_mb']:.2f} MB (FFN={s['ffn_deployed_mb']:.2f} MB) | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "widths": {"weyl": h_weyl, "herm": h_herm, "quat": h_quad, "split": h_quad},
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "det65k_ce": ce,
        "det65k_ppl": ppl,
        "r_sweep": r_sweep,
        "visit_diags_l6": visit_diags,
        "tok_s": round(toks / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "cuda_graph": cg is not None,
    }
    del cg, model, opt, static_x, static_y, static_ce
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    ref_r49_3 = {"ce": 5.5642, "ppl": 260.92, "ffn_mb": 2.48, "tok_s_v5_k2": 3114.2}

    results: List[Dict[str, object]] = []
    for name, hw, hh, hq in (
        ("r52_1_v5_ffn_1p5x_uniform", 2016, 1008, 1008),
        ("r52_2_v5_ffn_2x_asym", 2688, 672, 1344),
    ):
        results.append(run_arm(name, hw, hh, hq, train_tokens, val_tokens, device=device))
        OUT_JSON.write_text(json.dumps({"ref_r49_3": ref_r49_3, "arms": results}, indent=2))

    print("\n" + "=" * 124)
    print(f"ROUND 52 FFN-WIDTH EFFICIENCY SCREEN — vs R49-3 1.0x FFN (CE={ref_r49_3['ce']}, PPL={ref_r49_3['ppl']}, 2.48 MB FFN, 3,114 tok/s)")
    print("=" * 124)
    print(
        f"{'Arm':28s} | {'Widths (W/H/Q/S)':19s} | {'Tot/FFN MB':11s} | {'Det65k CE':9s} | {'vs 1.0x':8s} | "
        f"{'PPL':6s} | {'Tok/s':6s} | {'VRAM':6s} | {'Sweep'}"
    )
    print("-" * 124)
    for r in results:
        w = r["widths"]
        ws = f"{w['weyl']}/{w['herm']}/{w['quat']}/{w['split']}"
        print(
            f"{r['arm']:28s} | {ws:19s} | {r['deployed_mb']:5.1f}/{r['ffn_mb']:5.2f} | "
            f"{r['det65k_ce']:9.4f} | {r['det65k_ce']-ref_r49_3['ce']:+8.4f} | "
            f"{r['det65k_ppl']:6.2f} | {r['tok_s']:6.0f} | {r['peak_vram_mb']:5.0f}M | "
            f"R1={r['r_sweep']['R1']:.4f} R2={r['r_sweep']['R2']:.4f}"
        )
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
