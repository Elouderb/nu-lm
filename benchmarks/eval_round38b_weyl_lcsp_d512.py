"""Round 38B — Scaling Weyl N=4/N=8 + Block-DFT + LCSP3 (+ Weyl-MLA) to d=512, 12->24 Quad-Triad (800 steps)!

Exact apples-to-apples shootout against our all-time d=512, 12->24 champion:
  - Ref R31 (`r31_quad3_kda_gda_mres`): Quad-Triad 4x[GQA -> KDA/GDA -> MultiResCSA] x 2
      Quaternion 0.396-BPW h=2688 | 51.26M params | 76.5 MB deployed (2.45 MB FFN)
      Det65k CE = 5.5938 (268.8 PPL) | R1=5.6847 -> R2=5.5938 | 3,856 tok/s
  - Ref R24 (`res24_twin12_d512_r2`): Twin-6 | BitNet 1.585-BPW h=1344
      65.46M params | 82.4 MB deployed (4.88 MB FFN) | Det65k CE = 5.6469 (283.4 PPL)

4 Arms (all on the exact same `quad3_kda_gda_mres` 12->24 backbone, seed=42, lr=1e-3, 800 steps, CUDA-Graphed):
  1. r38b_1_weyl_n4_h5376         : Weyl N=4, K=8 (0.198-BPW, h=5376, exact 2.45 MB FFN, coord_silu)
  2. r38b_2_weyl_n4_dft_lcsp3     : Weyl N=4, K=8 + Block-DFT + LCSP3 (h=5376, 2.45 MB FFN — our d=256 #1!)
  3. r38b_3_weyl_n8_h5376         : Weyl N=8, K=16 (0.099-BPW, h=5376, ONLY 1.22 MB FFN!)
  4. r38b_4_weyl_n4_dft_lcsp3_mla : Arm 2 + Weyl-MLA GQA (d_c=64 -> 4x smaller GQA KV cache!)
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

from ron.compressed_attn import WeylMLAGQAMixer
from ron.gda import GDAMixer
from ron.heisenberg import HeisenbergDualDomainFFN
from ron.lcsp import LCSPTernaryFFN
from ron.mixers import CausalSDPAMixer, KDAMixer
from ron.model import RONModel
from ron.rog_primitives import MultiResSlidingConvCSA
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round38b_weyl_lcsp_d512_summary.json")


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


def build_ron_v45(arm_cfg: Dict[str, object], device: torch.device) -> RONModel:
    cfg = get_preset("res24_twin12_d512_r2", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
    cfg.vocab_size = 49152
    cfg.loop_mode = "quad_triad"

    model = RONModel(cfg)
    D, H, Hkv = cfg.d_model, cfg.n_heads, cfg.n_kv_heads or 2
    mv = cfg.max_visits

    ffn_kind = str(arm_cfg["ffn_kind"])
    use_mla = bool(arm_cfg.get("use_mla", False))

    for i, blk in enumerate(model.blocks):
        if ffn_kind == "weyl_n4":
            blk.ffn = HeisenbergDualDomainFFN(
                D, hidden_dim=5376, op_kind="weyl", N=4, K=8, basis_mode="none", seed=42 + i * 17, max_visits=mv
            )
        elif ffn_kind == "weyl_n4_dft_lcsp3":
            blk.ffn = LCSPTernaryFFN(
                D,
                hidden_dim=5376,
                mode="lcsp3",
                op_kind="weyl",
                N=4,
                K=8,
                basis_mode="dft",
                phase_groups=16,
                max_visits=mv,
            )
        elif ffn_kind == "weyl_n8":
            blk.ffn = HeisenbergDualDomainFFN(
                D, hidden_dim=5376, op_kind="weyl", N=8, K=16, basis_mode="none", seed=42 + i * 17, max_visits=mv
            )
        else:
            raise ValueError(ffn_kind)

        # Exact Round 31 #1 Quad-Triad Hybrid: 4 independent triads of [GQA -> KDA/GDA -> MultiResCSA]
        pos = i % 3
        triad = i // 3
        if pos == 0:
            if use_mla:
                blk.mixer = WeylMLAGQAMixer(D, H, n_kv_heads=Hkv, kv_latent_dim=64, N=4, K=8)
            else:
                blk.mixer = CausalSDPAMixer(D, H, n_kv_heads=Hkv)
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
    arm_cfg: Dict[str, object],
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 800,
    bs: int = 1,
    grad_accum: int = 8,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    name = str(arm_cfg["name"])
    print(f"\n{'='*96}\n[ROUND 38B] {name} | ffn={arm_cfg['ffn_kind']} | mla={arm_cfg.get('use_mla', False)}\n{'='*96}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_ron_v45(arm_cfg, device)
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
        model = build_ron_v45(arm_cfg, device)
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
            lcsp_diag = {
                k: round(float(np.mean([d[k] for d in diags if k in d])), 4)
                for k in diags[0]
            }
            print(f"  [LCSP diag] {lcsp_diag}", flush=True)

    print(
        f"  [DONE] Det65k CE={ce:.4f} (PPL={ppl:.2f}) | Sweep={r_sweep} | "
        f"Params={s['trainable_params']/1e6:.2f}M | Deployed={s['deployed_mb']:.2f} MB (FFN={s['ffn_deployed_mb']:.2f} MB) | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "ffn_kind": arm_cfg["ffn_kind"],
        "use_mla": bool(arm_cfg.get("use_mla", False)),
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "ffn_bpw": round(s["ffn_bpw_raw"], 4),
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

    arms: List[Dict[str, object]] = [
        {"name": "r38b_1_weyl_n4_h5376", "ffn_kind": "weyl_n4", "use_mla": False},
        {"name": "r38b_2_weyl_n4_dft_lcsp3", "ffn_kind": "weyl_n4_dft_lcsp3", "use_mla": False},
        {"name": "r38b_3_weyl_n8_h5376", "ffn_kind": "weyl_n8", "use_mla": False},
        {"name": "r38b_4_weyl_n4_dft_lcsp3_mla", "ffn_kind": "weyl_n4_dft_lcsp3", "use_mla": True},
    ]

    ref_r31 = 5.5938  # All-time d=512 #1 (Quad-Triad KDA/GDA/MultiResCSA + Quat 0.396 h=2688, 51.26M, 2.45 MB FFN)
    ref_r24 = 5.6469  # Round 24 Twin-6 BitNet 1.585 h=1344 (65.46M, 4.88 MB FFN)

    results: List[Dict[str, object]] = []
    for cfg in arms:
        r = run_arm(cfg, train_tokens, val_tokens, device=device)
        results.append(r)
        # Checkpoint partial JSON after every arm so nothing is ever lost
        OUT_JSON.write_text(json.dumps({"ref_r31": ref_r31, "ref_r24": ref_r24, "arms": results}, indent=2))

    print("\n" + "=" * 120)
    print(f"ROUND 38B SUMMARY — d=512, 12->24 Quad-Triad vs R31 Champion ({ref_r31}, 51.26M) & R24 ({ref_r24}, 65.46M)")
    print("=" * 120)
    print(
        f"{'Arm':30s} | {'Params':6s} | {'Tot/FFN MB':11s} | {'Det65k CE':9s} | {'vs R31':7s} | {'vs R24':7s} | "
        f"{'PPL':6s} | {'Tok/s':6s} | {'Sweep'}"
    )
    print("-" * 120)
    for r in results:
        print(
            f"{r['arm']:30s} | {r['params_m']:5.2f}M | {r['deployed_mb']:5.1f}/{r['ffn_mb']:5.2f} | "
            f"{r['det65k_ce']:9.4f} | {r['det65k_ce']-ref_r31:+7.4f} | {r['det65k_ce']-ref_r24:+7.4f} | "
            f"{r['det65k_ppl']:6.2f} | {r['tok_s']:6.0f} | R1={r['r_sweep']['R1']:.4f} R2={r['r_sweep']['R2']:.4f}"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
