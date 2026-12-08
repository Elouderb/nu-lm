"""Round 34 — Missing 2x2 Control: R31 Winning Quad-Triad Topology with BitNet b1.58 FFN (h=1344, 4.88 MB).

Completes the exact 2x2 decomposition at d=512, 12->24, 800 steps (Det65k Val CE):
  - R24  (Twin-6 Coupled Mixers + BitNet 1.585-BPW h=1344, 4.88 MB FFN) : 5.6469 (65.46M)
  - R28B (Twin-6 Coupled Mixers + Quat   0.396-BPW h=2688, 2.45 MB FFN) : 5.6585 (53.00M, 4,454 tok/s)
  - R31  (Quad-Triad KDA/GDA/MRes + Quat 0.396-BPW h=2688, 2.45 MB FFN) : 5.5938 (51.26M, 3,856 tok/s)
  - R34  (Quad-Triad KDA/GDA/MRes + BitNet 1.585   h=1344, 4.88 MB FFN) : THIS RUN!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ron.gda import GDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer
from ron.model import RONModel
from ron.rog_primitives import MultiResSlidingConvCSA
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round34_quad3_bitnet_ctrl_summary.json")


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


def build_quad3_bitnet(device: torch.device) -> RONModel:
    cfg = get_preset("res24_twin12_d512_r2", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
    cfg.vocab_size = 49152
    cfg.loop_mode = "quad_triad"

    model = RONModel(cfg)
    D, H, Hkv = cfg.d_model, cfg.n_heads, cfg.n_kv_heads or 2

    # Keep blk.ffn untouched (exact R24 BitNet b1.58 h=1344, 4.88 MB FFN)!
    # Replace ONLY mixers with R31's winning Quad-Triad KDA/GDA/MultiResCSA stack:
    for i, blk in enumerate(model.blocks):
        pos = i % 3
        triad = i // 3
        if pos == 0:
            blk.mixer = CausalSDPAMixer(D, H, n_kv_heads=Hkv)
        elif pos == 1:
            if triad % 2 == 0:
                blk.mixer = KDAMixer(D, H, chunk_size=32)
            else:
                blk.mixer = GDAMixer(D, H, chunk_size=16, mode="joint", shared_rot_plane=True)
        else:
            blk.mixer = MultiResSlidingConvCSA(D, H, n_kv_heads=Hkv, local_w=16, strides=(8, 16))

    return model.to(device)


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    steps, bs, grad_accum, seq_len, lr = 800, 2, 4, 512, 1e-3
    print("=" * 94)
    print("[ROUND 34 — 2x2 CONTROL] r34_quad3_kda_gda_bitnet (R31 Quad-Triad + R24 BitNet h=1344)")
    print("=" * 94, flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_quad3_bitnet(device)
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(FFN: {s['ffn_deployed_mb']:.2f} MB, BPW={s['ffn_bpw_raw']:.4f}) | loop_mode={model.cfg.loop_mode}",
        flush=True,
    )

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
    print("  [accel] CUDA Graph captured cleanly!", flush=True)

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

    r_sweep = {}
    for r_eval in (1, 2):
        model.cfg.loop_repeats = r_eval
        r_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
    model.cfg.loop_repeats = 2
    ce = r_sweep["R2"]
    ppl = round(math.exp(min(ce, 20.0)), 2)

    print(
        f"  [DONE] Det65k CE={ce:.4f} (PPL={ppl:.2f}) | Sweep={r_sweep} | "
        f"Params={s['trainable_params']/1e6:.2f}M | Deployed={s['deployed_mb']:.1f} MB (FFN={s['ffn_deployed_mb']:.2f} MB) | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/elapsed:.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )

    print("\n" + "=" * 104)
    print("COMPLETE 2x2 MATRIX (d=512, 12->24, 800 steps, Det65k Val CE)")
    print("=" * 104)
    print(f"  Twin-6 Coupled  + BitNet 1.585 (4.88 MB FFN, 65.46M) : 5.6469 (283.4 PPL)")
    print(f"  Twin-6 Coupled  + Quat   0.396 (2.45 MB FFN, 53.00M) : 5.6585 (286.7 PPL) | 4,454 tok/s")
    print(f"  Quad-3 KDA/GDA  + Quat   0.396 (2.45 MB FFN, 51.26M) : 5.5938 (268.8 PPL) | 3,856 tok/s")
    print(f"  Quad-3 KDA/GDA  + BitNet 1.585 ({s['ffn_deployed_mb']:.2f} MB FFN, {s['trainable_params']/1e6:.2f}M) : {ce:.4f} ({ppl:.1f} PPL) | {toks/elapsed:.0f} tok/s")

    res = {
        "arm": "r34_quad3_kda_gda_bitnet",
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "det65k_ce": ce,
        "det65k_ppl": ppl,
        "r_sweep": r_sweep,
        "tok_s": round(toks / elapsed, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
