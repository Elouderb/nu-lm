"""Round 28B — Real 24-Effective-Layer Scale-Up Test (d=512, 12->24 Twin-Full, 800 steps, CUDA-Graphed).

Strict apples-to-apples comparison against our Round 24 champion `res24_twin12_d512_r2`:
  - Base Ref (R24): BitNet b1.58 (1.585 BPW, h=1344) | 65.46M params | 5.6469 Det65k CE (283.4 PPL)

Tests 3 algebraic sub-bit FFN replacements on the EXACT same 12->24 Twin-Full Bookend GQA +
Coupled KDA-DSA + Coupled Mamba3-CSA + Engram + Fused Triton PhiQHyperopResidual backbone:
  1. r28b_quat_halfmb : Quaternion 0.396-BPW (h=2688, 2x width -> HALF FFN bytes, ~53M params!)
  2. r28b_quat_isomb  : Quaternion 0.396-BPW (h=5376, 4x width -> EXACT ISO-MB & ISO-PARAM ~65.5M!)
  3. r28b_oct_halfmb  : Octonion   0.198-BPW (h=5376, 4x width -> HALF FFN bytes, ~53M params!)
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

from ron.complex_ffn import OctonionTernaryFFN, QuaternionTernaryFFN
from ron.model import RONConfig, RONModel
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round28b_scaleup_d512_summary.json")


@torch.no_grad()
def det_val_ce(model: RONModel, val_tokens: np.ndarray, seq_len: int = 512, n_seqs: int = 128, device: torch.device = torch.device("cuda")) -> float:
    model.eval()
    total_loss, total_toks = 0.0, 0
    for start in range(0, n_seqs, 4):
        end = min(start + 4, n_seqs)
        x = torch.from_numpy(np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(start, end)])).to(device)
        y = torch.from_numpy(np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(start, end)])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    return total_loss / max(total_toks, 1)


def build_model(ffn_kind: str, h_dim: int, device: torch.device) -> RONModel:
    # Exact same cfg as Round 24 `res24_twin12_d512_r2`
    cfg = get_preset("res24_twin12_d512_r2", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
    cfg.vocab_size = 49152
    model = RONModel(cfg)
    for blk in model.blocks:
        if ffn_kind == "quat":
            blk.ffn = QuaternionTernaryFFN(cfg.d_model, hidden_dim=h_dim, act="coord_silu", max_visits=cfg.max_visits)
        elif ffn_kind == "oct":
            blk.ffn = OctonionTernaryFFN(cfg.d_model, hidden_dim=h_dim, max_visits=cfg.max_visits)
        else:
            raise ValueError(ffn_kind)
    return model.to(device)


def run_arm(
    name: str,
    ffn_kind: str,
    h_dim: int,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 800,
    bs: int = 2,
    grad_accum: int = 4,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*90}\n[SCALE-UP ARM] {name} (kind={ffn_kind}, h={h_dim}, d=512, 12->24 Twin-Full)\n{'='*90}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(ffn_kind, h_dim, device)
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(FFN: {s['ffn_deployed_mb']:.2f} MB, raw BPW={s['ffn_bpw_raw']:.4f})",
        flush=True,
    )

    # Exact train.py optimizer groups: BitNet/Algebraic B_ternary 3x LR / 0 wd, Engram 2x LR / 0 wd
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
    opt = torch.optim.AdamW(
        [
            {"params": dec, "lr": lr, "weight_decay": 0.1, "lr_mult": 1.0},
            {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0},
            {"params": eng, "lr": lr * 2.0, "weight_decay": 0.0, "lr_mult": 2.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    # Capture CUDA Graph (exact train.py pattern)
    model.train()
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    static_x = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    static_y = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    scale = 1.0 / grad_accum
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
    torch.cuda.reset_peak_memory_stats(device)
    print("  [accel] CUDA Graph captured!", flush=True)

    # Match Round 24 data sampling seed & budget (800 steps x 4,096 tok = 3.28M tok)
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
            static_x.copy_(torch.from_numpy(bx), non_blocking=True)
            static_y.copy_(torch.from_numpy(by), non_blocking=True)
            cg.replay()
            if step % 200 == 0 or step == 1:
                ce_acc += float(static_ce.item()) * scale
            toks += bs * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"  step {step:3d}/{steps} | train_ce={ce_acc:.4f} | {toks/max(dt,1e-6):.0f} tok/s | {dt:.1f}s", flush=True)

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    # Eval at R=1 and R=2
    r_sweep = {}
    for r_eval in (1, 2):
        model.cfg.loop_repeats = r_eval
        r_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
    model.cfg.loop_repeats = 2
    ce = r_sweep["R2"]
    ppl = round(math.exp(min(ce, 20.0)), 2)

    print(
        f"  [DONE] Det65k CE={ce:.4f} (PPL={ppl:.2f}) | Sweep={r_sweep} | "
        f"Deployed={s['deployed_mb']:.1f} MB (FFN {s['ffn_deployed_mb']:.2f} MB) | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "ffn_kind": ffn_kind,
        "h_dim": h_dim,
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "ffn_bpw_raw": round(s["ffn_bpw_raw"], 4),
        "det65k_ce": ce,
        "det65k_ppl": ppl,
        "r_sweep": r_sweep,
        "tok_s": round(toks / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
    }
    del cg, model, opt, static_x, static_y, static_ce
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        ("r28b_quat_halfmb", "quat", 2688),   # 0.396 BPW, 2x width -> HALF FFN bytes!
        ("r28b_quat_isomb", "quat", 5376),    # 0.396 BPW, 4x width -> EXACT ISO-MB & ISO-PARAM!
        ("r28b_oct_halfmb", "oct", 5376),     # 0.198 BPW, 4x width -> HALF FFN bytes!
    ]
    results: List[Dict[str, object]] = [run_arm(n, k, h, train_tokens, val_tokens, device=device) for n, k, h in arms]

    ref_ce = 5.6469  # Round 24 res24_twin12_d512_r2 (65.46M, BitNet h=1344, 1.585 BPW)
    print("\n" + "=" * 110)
    print("ROUND 28B SCALE-UP SUMMARY (vs Round 24 Champion `res24_twin12_d512_r2`: 65.46M | 5.6469 CE | 283.4 PPL)")
    print("=" * 110)
    print(f"{'Arm':18s} | {'BPW':6s} | {'Params':6s} | {'Tot/FFN MB':11s} | {'Det65k CE':9s} | {'Delta':7s} | {'PPL':6s} | {'Tok/s':6s} | {'Sweep'}")
    print("-" * 110)
    for r in results:
        d = r["det65k_ce"] - ref_ce
        print(
            f"{r['arm']:18s} | {r['ffn_bpw_raw']:6.4f} | {r['params_m']:5.2f}M | "
            f"{r['deployed_mb']:5.1f}/{r['ffn_mb']:5.2f} | {r['det65k_ce']:9.4f} | "
            f"{d:+7.4f} | {r['det65k_ppl']:6.2f} | {r['tok_s']:6.0f} | R1={r['r_sweep']['R1']:.4f} R2={r['r_sweep']['R2']:.4f}"
        )

    OUT_JSON.write_text(json.dumps({"ref_r24_ce": ref_ce, "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
