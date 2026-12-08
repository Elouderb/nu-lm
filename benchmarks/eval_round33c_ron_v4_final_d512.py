"""Round 33C — Final H100 Release Candidate Shootout (d=512, 12->24, 800 steps, CUDA-Graphed)!

Strict apples-to-apples comparison against our ALL-TIME champions:
  - Ref (R24): Twin-Full 2x6 | BitNet 1.585-BPW h=1344 | Coupled KDA-DSA + Mamba3-CSA
               65.46M params | 82.4 MB (4.88 MB FFN) | 5.6469 Det65k CE (283.41 PPL)
  - Ref (R31): Quad-Triad 4x3 | Quat 0.396-BPW h=2688 | Alternating GQA -> KDA/GDA -> MultiResCSA
               51.26M params | 76.5 MB (2.45 MB FFN) | 5.5938 Det65k CE (268.75 PPL) | 3,856 tok/s

Tests 2 Full-Stack Unified Quad-Triad candidates replacing BOTH KDA & GDA with ONE solid
latent mechanism — Symmetric Strang SJ-GDA (q=0.5, lam=0.5, per-channel multi-timescale D_t,
learned per-head rho, causal k=4 Q/K/V conv, factored zero-6D chunk-parallel Block-WY):
  1. r33c_quad3_sjgda_unified    : 4 x [GQA -> SJ-GDA(q=0.5, lam=0.5, ms-init) -> MultiResCSA] x 2
                                   + Quat 0.396-BPW (h=2688, coord_silu) + PhiQ + Lean Engram
  2. r33c_quad3_sjgda_engram_csa : Same Unified Quad-Triad + MultiResCSA(engram_kv=True) + Engram(k=2,4 conv)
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
from ron.engram import EngramInjector
from ron.fc_gda import HyperGDAMixer
from ron.mixers import CausalSDPAMixer
from ron.model import RONModel
from ron.rog_primitives import MultiResSlidingConvCSA
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round33c_ron_v4_final_d512_summary.json")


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


def _patch_engram_csa_forward(blk) -> None:
    """Pass `engram_raw` into `MultiResSlidingConvCSA(engram_kv=True)` cleanly without touching core RONBlock."""
    orig_fwd = blk.forward

    def fwd_with_engram(h, cos, sin, engram_raw=None, active_mask=None, state=None, visit_idx=0):
        if blk.engram_inj is not None and engram_raw is not None:
            if blk.engram_visit_limit is None or visit_idx < blk.engram_visit_limit:
                h = h + blk.engram_inj(h, engram_raw, visit_idx=visit_idx)
        norm1 = F.rms_norm(h, (blk.d_model,))
        if isinstance(blk.mixer, MultiResSlidingConvCSA) and blk.mixer.engram_kv:
            mix_out, state = blk.mixer(norm1, cos=cos, sin=sin, active_mask=active_mask, state=state, engram_raw=engram_raw)
        else:
            mix_out, state = blk.mixer(norm1, cos=cos, sin=sin, active_mask=active_mask, state=state)
        if blk.mix_res_gate is not None:
            h = blk.mix_res_gate(h, mix_out, visit_idx=visit_idx)
        else:
            h = h + mix_out
        norm2 = F.rms_norm(h, (blk.d_model,))
        ffn_out = blk.ffn(norm2, visit_idx=visit_idx)
        if blk.ffn_res_gate is not None:
            h = blk.ffn_res_gate(h, ffn_out, visit_idx=visit_idx)
        else:
            h = h + ffn_out
        return h, state

    blk.forward = fwd_with_engram


def build_ron_v4_final(engram_csa: bool, device: torch.device) -> RONModel:
    cfg = get_preset("res24_twin12_d512_r2", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
    cfg.vocab_size = 49152
    cfg.loop_mode = "quad_triad"

    model = RONModel(cfg)
    D, H, Hkv = cfg.d_model, cfg.n_heads, cfg.n_kv_heads or 2

    for i, blk in enumerate(model.blocks):
        blk.ffn = QuaternionTernaryFFN(D, hidden_dim=2688, act="coord_silu", max_visits=cfg.max_visits)
        pos = i % 3
        if pos == 0:
            blk.mixer = CausalSDPAMixer(D, H, n_kv_heads=Hkv)
        elif pos == 1:
            # UNIFIED LATENT MECHANISM: Symmetric Strang SJ-GDA (q=0.5, lam=0.5, per-channel multi-timescale D_t, learned rho)
            blk.mixer = HyperGDAMixer(
                D,
                H,
                chunk_size=16,
                variant="sj_gda",
                use_short_conv=True,
                conv_kernel=4,
                channel_decay=True,
                rho_mode="learned_head",
                lam_mode="fixed_half",
                q_mode="fixed_half",
                shared_rot_plane=True,
                multiscale_decay_init=True,
            )
        else:
            blk.mixer = MultiResSlidingConvCSA(
                D, H, n_kv_heads=Hkv, local_w=16, strides=(8, 16), engram_kv=engram_csa
            )

        if engram_csa and blk.engram_inj is not None:
            blk.engram_inj = EngramInjector(
                D, D, lean=True, gate_mode="scalar", multi_conv=True, max_visits=cfg.max_visits
            )
        if engram_csa:
            _patch_engram_csa_forward(blk)

    return model.to(device)


def run_arm(
    name: str,
    engram_csa: bool,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 800,
    bs: int = 2,
    grad_accum: int = 4,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*94}\n[RON-v4 FINAL] {name} (Quad-Triad Unified SJ-GDA q=0.5,lam=0.5 | engram_csa={engram_csa})\n{'='*94}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_ron_v4_final(engram_csa, device)
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(FFN: {s['ffn_deployed_mb']:.2f} MB, BPW={s['ffn_bpw_raw']:.4f}) | loop_mode={model.cfg.loop_mode}",
        flush=True,
    )

    def _make_opt(m: RONModel):
        tern, eng, dec, nodec = [], [], [], []
        for n, p in m.named_parameters():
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

    opt = _make_opt(model)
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
        model = build_ron_v4_final(engram_csa, device)
        opt = _make_opt(model)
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

    # Collect unified SJ-GDA gate diagnostics
    hgs = [b.mixer for b in model.blocks if isinstance(b.mixer, HyperGDAMixer) and b.mixer.last_stats]
    diag = {k: round(float(np.mean([m.last_stats[k] for m in hgs])), 4) for k in hgs[0].last_stats} if hgs else {}
    print(
        f"  [DONE] Det65k CE={ce:.4f} (PPL={ppl:.2f}) | Sweep={r_sweep} | diag={diag}\n"
        f"         Params={s['trainable_params']/1e6:.2f}M | Deployed={s['deployed_mb']:.1f} MB | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "engram_csa": engram_csa,
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "det65k_ce": ce,
        "det65k_ppl": ppl,
        "r_sweep": r_sweep,
        "diag": diag,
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
        ("r33c_quad3_sjgda_unified", False),
        ("r33c_quad3_sjgda_engram_csa", True),
    ]
    results: List[Dict[str, object]] = [run_arm(n, ec, train_tokens, val_tokens, device=device) for n, ec in arms]

    ref_r24 = 5.6469
    ref_r31 = 5.5938
    print("\n" + "=" * 114)
    print(f"ROUND 33C SUMMARY — Unified RON-v4 Full-Stack Quad-Triad vs R24 ({ref_r24}) & R31 Quad-Triad ({ref_r31})")
    print("=" * 114)
    print(f"{'Arm':28s} | {'Params':6s} | {'Tot/FFN MB':11s} | {'Det65k CE':9s} | {'vs R31':7s} | {'vs R24':7s} | {'PPL':6s} | {'Tok/s':6s} | {'Sweep'}")
    print("-" * 114)
    for r in results:
        print(
            f"{r['arm']:28s} | {r['params_m']:5.2f}M | {r['deployed_mb']:5.1f}/{r['ffn_mb']:5.2f} | "
            f"{r['det65k_ce']:9.4f} | {r['det65k_ce']-ref_r31:+7.4f} | {r['det65k_ce']-ref_r24:+7.4f} | "
            f"{r['det65k_ppl']:6.2f} | {r['tok_s']:6.0f} | R1={r['r_sweep']['R1']:.4f} R2={r['r_sweep']['R2']:.4f}"
        )

    OUT_JSON.write_text(json.dumps({"ref_r24": ref_r24, "ref_r31": ref_r31, "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
