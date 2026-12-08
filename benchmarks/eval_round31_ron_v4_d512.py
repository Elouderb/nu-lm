"""Round 31 — RON-v4 Real 24-Effective-Layer Scale-Up Shootout (d=512, 12->24, 800 steps)!

Strict apples-to-apples comparison against our Round 24 champion `res24_twin12_d512_r2`:
  - Ref (R24): Twin-Full 2x6 | CoupledKDA-DSA + CoupledMamba3-CSA | BitNet 1.585-BPW h=1344
               65.46M params | 82.4 MB deployed (4.88 MB FFN) | 5.6469 Det65k CE (283.4 PPL)
  - Ref (R28B): Same R24 mixers + Quaternion 0.396-BPW h=2688
               53.00M params | 79.8 MB deployed (2.45 MB FFN) | 5.6585 Det65k CE (286.7 PPL)

Tests 3 full-width zero-split RON-v4 topologies (all with Quaternion 0.396-BPW h=2688,
2.45 MB FFN, Engram, and Fused Triton PhiQHyperopResidual):
  1. r31_twin6_kda_gda_mres : Twin-Full (2 groups of 6, R=2):
         [GQA, KDA, MultiResCSA, GDA, MultiResCSA, GQA] x2 -> [same] x2
  2. r31_quad3_gda_mres     : Quad-Triad (4 groups of 3, R=2):
         4 independent looped triads of [GQA -> GDA -> MultiResCSA] x2
  3. r31_quad3_kda_gda_mres : Quad-Triad Hybrid (4 groups of 3, R=2):
         Alternating [GQA -> KDA -> MultiResCSA] x2 and [GQA -> GDA -> MultiResCSA] x2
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

from ron.complex_ffn import QuaternionTernaryFFN
from ron.gda import GDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer
from ron.model import RONModel
from ron.rog_primitives import MultiResSlidingConvCSA
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round31_ron_v4_d512_summary.json")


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


def build_ron_v4(topo: str, device: torch.device) -> RONModel:
    cfg = get_preset("res24_twin12_d512_r2", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
    cfg.vocab_size = 49152
    if topo.startswith("quad3"):
        cfg.loop_mode = "quad_triad"
    else:
        cfg.loop_mode = "twin_full"

    model = RONModel(cfg)
    D, H, Hkv = cfg.d_model, cfg.n_heads, cfg.n_kv_heads or 2

    for i, blk in enumerate(model.blocks):
        # All 3 arms use Quaternion 0.396-BPW (h=2688, 2x width -> HALF FFN bytes = 2.45 MB!)
        blk.ffn = QuaternionTernaryFFN(D, hidden_dim=2688, act="coord_silu", max_visits=cfg.max_visits)

        if topo == "twin6_kda_gda_mres":
            # Each 6-layer half: [0:GQA, 1:KDA, 2:MultiResCSA, 3:GDA, 4:MultiResCSA, 5:GQA]
            pos = i % 6
            if pos in (0, 5):
                blk.mixer = CausalSDPAMixer(D, H, n_kv_heads=Hkv)
            elif pos == 1:
                blk.mixer = KDAMixer(D, H, chunk_size=32)
            elif pos == 3:
                blk.mixer = GDAMixer(D, H, chunk_size=16, mode="joint", shared_rot_plane=True)
            else:
                blk.mixer = MultiResSlidingConvCSA(D, H, n_kv_heads=Hkv, local_w=16, strides=(8, 16))
        elif topo == "quad3_gda_mres":
            # 4 independent triads of 3: [GQA -> GDA -> MultiResCSA]
            pos = i % 3
            if pos == 0:
                blk.mixer = CausalSDPAMixer(D, H, n_kv_heads=Hkv)
            elif pos == 1:
                blk.mixer = GDAMixer(D, H, chunk_size=16, mode="joint", shared_rot_plane=True)
            else:
                blk.mixer = MultiResSlidingConvCSA(D, H, n_kv_heads=Hkv, local_w=16, strides=(8, 16))
        elif topo == "quad3_kda_gda_mres":
            # 4 independent triads of 3 alternating KDA (triads 0,2) and GDA (triads 1,3)!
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
        else:
            raise ValueError(topo)

    return model.to(device)


def run_arm(
    name: str,
    topo: str,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 800,
    bs: int = 2,
    grad_accum: int = 4,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*92}\n[RON-v4 ARM] {name} (topo={topo}, d=512, 12->24, Quat 0.396-BPW h=2688)\n{'='*92}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_ron_v4(topo, device)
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

    # Try CUDA Graph capture; cleanly fall back to eager if matrix_exp/solve_triangular rejects capture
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
        # Re-initialize model & opt cleanly after failed capture attempt
        del model, opt
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        model = build_ron_v4(topo, device)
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
    for r_eval in (1, 2):
        model.cfg.loop_repeats = r_eval
        r_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
    model.cfg.loop_repeats = 2
    ce = r_sweep["R2"]
    ppl = round(math.exp(min(ce, 20.0)), 2)

    print(
        f"  [DONE] Det65k CE={ce:.4f} (PPL={ppl:.2f}) | Sweep={r_sweep} | "
        f"Params={s['trainable_params']/1e6:.2f}M | Deployed={s['deployed_mb']:.1f} MB | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "topo": topo,
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "det65k_ce": ce,
        "det65k_ppl": ppl,
        "r_sweep": r_sweep,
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

    arms = [
        ("r31_twin6_kda_gda_mres", "twin6_kda_gda_mres"),
        ("r31_quad3_gda_mres", "quad3_gda_mres"),
        ("r31_quad3_kda_gda_mres", "quad3_kda_gda_mres"),
    ]
    results: List[Dict[str, object]] = [run_arm(n, t, train_tokens, val_tokens, device=device) for n, t in arms]

    ref_r24 = 5.6469  # Round 24 champion (65.46M, BitNet 1.585-BPW, CoupledKDA-DSA + CoupledMamba3-CSA)
    ref_28b = 5.6585  # Round 28B (53.00M, Quat 0.396-BPW, same R24 coupled mixers)
    print("\n" + "=" * 112)
    print(f"ROUND 31 SUMMARY — RON-v4 Full-Width Topologies vs R24 Champion ({ref_r24}, 65.5M) & R28B ({ref_28b}, 53.0M)")
    print("=" * 112)
    print(f"{'Arm':24s} | {'Params':6s} | {'Tot/FFN MB':11s} | {'Det65k CE':9s} | {'vs R24':7s} | {'vs 28B':7s} | {'PPL':6s} | {'Tok/s':6s} | {'Sweep'}")
    print("-" * 112)
    for r in results:
        print(
            f"{r['arm']:24s} | {r['params_m']:5.2f}M | {r['deployed_mb']:5.1f}/{r['ffn_mb']:5.2f} | "
            f"{r['det65k_ce']:9.4f} | {r['det65k_ce']-ref_r24:+7.4f} | {r['det65k_ce']-ref_28b:+7.4f} | "
            f"{r['det65k_ppl']:6.2f} | {r['tok_s']:6.0f} | R1={r['r_sweep']['R1']:.4f} R2={r['r_sweep']['R2']:.4f}"
        )

    OUT_JSON.write_text(json.dumps({"ref_r24": ref_r24, "ref_28b": ref_28b, "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
