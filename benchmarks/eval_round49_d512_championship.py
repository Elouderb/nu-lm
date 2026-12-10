"""Round 49 — d=512, 12->24 Quad-Triad + Weyl-MLA Championship Scale-Up!

Exact apples-to-apples shootout (800 steps, 3.28M tok, bs=1 x grad_accum=8, seed=42, Det65k R1/R2 sweep)
against our all-time d=512, 12->24 champion:
  - Ref R42-2 ALL-TIME #1 (`seq_bridge_4op_mla`):  5.5705 (262.6 PPL) | 51.64M | 77.2 MB (2.50 MB FFN) | 2,536 tok/s
  - Ref R31 (`Monolithic Quat 0.396` + BF16 GQA):  5.5938 (268.8 PPL) | 51.26M | 76.5 MB (2.45 MB FFN) | 3,856 tok/s
  - Ref R39-1 (`Monolithic Quat` + Weyl-MLA):      5.5973 (269.7 PPL) | 50.87M | 75.7 MB (2.45 MB FFN) | 4,009 tok/s
  - Ref R24 RON-v3 (`Twin-6` + BitNet 1.585):      5.6469 (283.4 PPL) | 65.46M | 82.4 MB (4.88 MB FFN)

3 Exact Iso-MB (2.50 MB FFN, 4x KV cut) Challengers — our top 3 d=256 photo-finish winners:
  1. r49_1_120U_spatial_mla          : R44_3 (`6.4087`) Pure-Spatial 120U Reciprocal Pair FFN
  2. r49_2_cascade_temporal_mla      : R44_1 (`6.4105`) 1-Way 4-Algebra Cascade + Causal I1-FFL Temporal Bridges
  3. r49_3_post_transformer_120u_mla : R48B_1 (`6.4095`) TRUE POST-TRANSFORMER Unified Coupled 120U Quad-Triad Block
                                       (NO separate Attn -> FFN! Herm+PhiQ steers Steerable Weyl-MLA / KDA / GDA / CSA!)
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

from ron.gauge_attention import PostTransformer120UQuadBlock
from ron.model import RONModel
from ron.motif_bridge import MotifCascadeFFN, Reciprocal120UCascadeFFN
from train import get_preset

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round49_d512_championship_summary.json")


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


def build_model(arm_kind: str, device: torch.device) -> RONModel:
    # Exact same base config & engram table size as R31 / R39-1 / R42-2 (5.5705) for strict parity!
    cfg = get_preset("res24_twin12_d512_r2", seq_len=512, d_model=512, n_layers=12, n_heads=8, bpw=1.58)
    cfg.vocab_size = 49152
    cfg.loop_mode = "quad_triad"
    cfg.mixer_type = "ron_v4_quad_mla"
    cfg.mla_kv_latent_dim = 64

    model = RONModel(cfg)
    D = cfg.d_model
    mv = cfg.max_visits

    for i, blk in enumerate(model.blocks):
        seed = 42 + i * 37
        if arm_kind == "120u_spatial":
            blk.ffn = Reciprocal120UCascadeFFN(D, h_weyl=1344, h_quad=672, seed=seed, max_visits=mv)
        elif arm_kind == "cascade_temporal":
            blk.ffn = MotifCascadeFFN(
                D,
                [("weyl_dft", 1344), ("hermitian_phiq", 672), ("split_quat", 672), ("quat", 672)],
                temporal_mode="motif",
                include_wht=False,
                seed=seed,
                max_visits=mv,
            )
        elif arm_kind == "post_transformer_120u":
            model.blocks[i] = PostTransformer120UQuadBlock(
                d_model=D,
                n_heads=cfg.n_heads,
                layer_idx=i,
                n_layers=cfg.n_layers,
                n_kv_heads=cfg.n_kv_heads,
                mla_kv_latent_dim=cfg.mla_kv_latent_dim,
                h_weyl=1344,
                h_quad=672,
                max_visits=mv,
                engram_inj=blk.engram_inj,
                engram_visit_limit=blk.engram_visit_limit,
                mixer_inner=blk.mixer,
                pass2_init=cfg.loop_pass2_init,
            )
        else:
            raise ValueError(arm_kind)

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


def _grab_diag(model: RONModel, layer_idx: int = 6) -> Dict[str, object]:
    blk = model.blocks[layer_idx]
    if hasattr(blk, "last_diag") and blk.last_diag:
        return dict(blk.last_diag)
    ffn = getattr(blk, "ffn", None)
    if ffn is not None and hasattr(ffn, "last_diag") and ffn.last_diag:
        return dict(ffn.last_diag)
    return {}


def _verify_causality(device: torch.device) -> None:
    torch.manual_seed(0)
    max_ce = 0.0
    for kind in ("120u_spatial", "cascade_temporal", "post_transformer_120u"):
        m = build_model(kind, device).eval()
        x1 = torch.randint(0, 49152, (1, 32), device=device)
        x2 = x1.clone()
        x2[:, 16:] = torch.randint(0, 49152, (1, 16), device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1, _, _ = m(x1)
            l2, _, _ = m(x2)
        ce = (l1[:, :16] - l2[:, :16]).abs().max().item()
        max_ce = max(max_ce, ce)
        assert ce < 1e-3, f"{kind} d=512 causality failed: {ce}"
        del m
        torch.cuda.empty_cache()
    print(f"[PASS] Round 49 d=512 Gates: 3/3 full 12->24 Quad-Triad causality={max_ce:.2e}", flush=True)


def run_arm(
    name: str,
    arm_kind: str,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 800,
    bs: int = 1,
    grad_accum: int = 8,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*102}\n[ROUND 49] {name} | kind={arm_kind} | d=512, 12->24 Quad-Triad + Weyl-MLA\n{'='*102}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(arm_kind, device)
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(Op/FFN: {s['ffn_deployed_mb']:.2f} MB, BPW={s['ffn_bpw_raw']:.4f})",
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
        model = build_model(arm_kind, device)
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
        "kind": arm_kind,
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
    _verify_causality(device)
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    ref_r42 = 5.5705  # All-time d=512 #1 (r42_2_seq_bridge_4op_mla, 51.64M, 2.50 MB FFN, 2,536 tok/s)
    ref_r31 = 5.5938  # Monolithic Quat 0.396 + BF16 GQA
    ref_r24 = 5.6469  # RON-v3 BitNet (65.46M)

    results: List[Dict[str, object]] = []
    for name, kind in (
        ("r49_1_120U_spatial_mla", "120u_spatial"),
        ("r49_2_cascade_temporal_mla", "cascade_temporal"),
        ("r49_3_post_transformer_120u_mla", "post_transformer_120u"),
    ):
        results.append(run_arm(name, kind, train_tokens, val_tokens, device=device))
        OUT_JSON.write_text(
            json.dumps({"ref_r42_2": ref_r42, "ref_r31": ref_r31, "ref_r24": ref_r24, "arms": results}, indent=2)
        )

    print("\n" + "=" * 124)
    print(f"ROUND 49 CHAMPIONSHIP — d=512, 12->24 Quad-Triad + Weyl-MLA vs ALL-TIME #1 (R42-2={ref_r42} | R31={ref_r31} | R24={ref_r24})")
    print("=" * 124)
    print(
        f"{'Arm':32s} | {'Params':6s} | {'Tot/FFN MB':11s} | {'Det65k CE':9s} | {'vs R42-2':8s} | {'vs R31':7s} | "
        f"{'PPL':6s} | {'Tok/s':6s} | {'Sweep'}"
    )
    print("-" * 124)
    for r in results:
        print(
            f"{r['arm']:32s} | {r['params_m']:5.2f}M | {r['deployed_mb']:5.1f}/{r['ffn_mb']:5.2f} | "
            f"{r['det65k_ce']:9.4f} | {r['det65k_ce']-ref_r42:+8.4f} | {r['det65k_ce']-ref_r31:+7.4f} | "
            f"{r['det65k_ppl']:6.2f} | {r['tok_s']:6.0f} | R1={r['r_sweep']['R1']:.4f} R2={r['r_sweep']['R2']:.4f}"
        )
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
