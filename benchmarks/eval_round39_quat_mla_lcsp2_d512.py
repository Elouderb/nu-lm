"""Round 39 — Pairing Our All-Time d=512 Champion (Quaternion 0.396, 5.5938) with Weyl-MLA & LCSP2!

Exact apples-to-apples test on `d=512, 12->24` Quad-Triad (`quad3_kda_gda_mres`, 800 steps, 3.28M tok, seed=42):
  - Ref R31 ALL-TIME #1 (`r31_quad3_kda_gda_mres`):
      Quad-Triad KDA/GDA/MultiResCSA + Quaternion 0.396-BPW h=2688 + BF16 GQA
      51.26M params | 76.5 MB deployed (2.45 MB FFN) | Det65k CE = 5.5938 (268.8 PPL) | 3,856 tok/s
  - Ref R38B-4 (`r38b_4_weyl_n4_dft_lcsp3_mla`):
      Weyl-MLA beat full BF16 GQA by -0.0189 nats (5.6018 vs 5.6207) at 4x smaller GQA KV cache!

2 Targeted Arms:
  1. r39_1_quat_weyl_mla       : Exact R31 champion + Weyl-MLA (d_c=64 -> 4x smaller GQA KV cache!)
  2. r39_2_quat_weyl_mla_lcsp2 : Arm 1 + 1-exp BCH LCSP2 (beat Quat coord_silu by -0.0106 at d=256!)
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
from ron.compressed_attn import WeylMLAGQAMixer
from ron.gda import GDAMixer
from ron.lcsp import LCSPTernaryFFN
from ron.mixers import KDAMixer
from ron.model import RONModel
from ron.rog_primitives import MultiResSlidingConvCSA
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round39_quat_mla_lcsp2_d512_summary.json")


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


def build_model(use_lcsp2: bool, device: torch.device) -> RONModel:
    cfg = get_preset("res24_twin12_d512_r2", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
    cfg.vocab_size = 49152
    cfg.loop_mode = "quad_triad"

    model = RONModel(cfg)
    D, H, Hkv = cfg.d_model, cfg.n_heads, cfg.n_kv_heads or 2
    mv = cfg.max_visits

    for i, blk in enumerate(model.blocks):
        if use_lcsp2:
            blk.ffn = LCSPTernaryFFN(
                D,
                hidden_dim=2688,
                mode="lcsp2",
                op_kind="quat",
                basis_mode="none",
                phase_groups=16,
                max_visits=mv,
            )
        else:
            blk.ffn = QuaternionTernaryFFN(D, hidden_dim=2688, act="coord_silu", max_visits=mv)

        pos = i % 3
        triad = i // 3
        if pos == 0:
            blk.mixer = WeylMLAGQAMixer(D, H, n_kv_heads=Hkv, kv_latent_dim=64, N=4, K=8)
        elif pos == 1:
            if triad % 2 == 0:
                blk.mixer = KDAMixer(D, H, chunk_size=32)
            else:
                blk.mixer = GDAMixer(D, H, chunk_size=16, mode="joint", shared_rot_plane=True)
        else:
            blk.mixer = MultiResSlidingConvCSA(D, H, n_kv_heads=Hkv, local_w=16, strides=(8, 16))

    return model.to(device)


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


def run_arm(
    name: str,
    use_lcsp2: bool,
    bs: int,
    grad_accum: int,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 800,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*96}\n[ROUND 39] {name} | quat h=2688 | weyl_mla=True | lcsp2={use_lcsp2} | bs={bs}x{grad_accum}\n{'='*96}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(use_lcsp2, device)
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(Op/FFN: {s['ffn_deployed_mb']:.2f} MB, BPW={s['ffn_bpw_raw']:.4f}) | loop_mode={model.cfg.loop_mode}",
        flush=True,
    )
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
        model = build_model(use_lcsp2, device)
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
                if step % 100 == 0 or step == 1:
                    ce_acc += float(static_ce.item()) * scale
            else:
                x = torch.from_numpy(bx).to(device, non_blocking=True)
                y = torch.from_numpy(by).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_e, st_e = model(x, y, sync_stats=False)
                    (loss_e * scale).backward()
                if step % 100 == 0 or step == 1:
                    ce_acc += float(st_e["ce_tensor"].item()) * scale
            toks += bs * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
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

    lcsp_diag = {}
    if isinstance(model.blocks[0].ffn, LCSPTernaryFFN):
        diags = [b.ffn.last_diag for b in model.blocks if getattr(b.ffn, "last_diag", None)]
        if diags:
            lcsp_diag = {k: round(float(np.mean([d[k] for d in diags if k in d])), 4) for k in diags[0]}
            print(f"  [LCSP2 diag] {lcsp_diag}", flush=True)

    print(
        f"  [DONE] Det65k CE={ce:.4f} (PPL={ppl:.2f}) | Sweep={r_sweep} | "
        f"Params={s['trainable_params']/1e6:.2f}M | Deployed={s['deployed_mb']:.2f} MB (FFN={s['ffn_deployed_mb']:.2f} MB) | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "use_lcsp2": use_lcsp2,
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "det65k_ce": ce,
        "det65k_ppl": ppl,
        "r_sweep": r_sweep,
        "lcsp_diag": lcsp_diag,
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

    ref_r31 = 5.5938  # All-time d=512 #1 (Quat 0.396 + BF16 GQA, 51.26M, 76.5 MB, 3,856 tok/s)
    ref_r24 = 5.6469  # Round 24 RON-v3 champion (65.46M, 82.4 MB)

    results: List[Dict[str, object]] = []
    for name, use_lcsp2, bs, ga in (
        ("r39_1_quat_weyl_mla", False, 2, 4),
        ("r39_2_quat_weyl_mla_lcsp2", True, 1, 8),
    ):
        r = run_arm(name, use_lcsp2, bs, ga, train_tokens, val_tokens, device=device)
        results.append(r)
        OUT_JSON.write_text(json.dumps({"ref_r31": ref_r31, "ref_r24": ref_r24, "arms": results}, indent=2))

    print("\n" + "=" * 116)
    print(f"ROUND 39 SUMMARY — Quat 0.396 + Weyl-MLA (+ LCSP2) vs R31 Champion ({ref_r31}, 51.26M) & R24 ({ref_r24}, 65.46M)")
    print("=" * 116)
    print(
        f"{'Arm':28s} | {'Params':6s} | {'Tot/FFN MB':11s} | {'Det65k CE':9s} | {'vs R31':7s} | {'vs R24':7s} | "
        f"{'PPL':6s} | {'Tok/s':6s} | {'Sweep'}"
    )
    print("-" * 116)
    for r in results:
        print(
            f"{r['arm']:28s} | {r['params_m']:5.2f}M | {r['deployed_mb']:5.1f}/{r['ffn_mb']:5.2f} | "
            f"{r['det65k_ce']:9.4f} | {r['det65k_ce']-ref_r31:+7.4f} | {r['det65k_ce']-ref_r24:+7.4f} | "
            f"{r['det65k_ppl']:6.2f} | {r['tok_s']:6.0f} | R1={r['r_sweep']['R1']:.4f} R2={r['r_sweep']['R2']:.4f}"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
