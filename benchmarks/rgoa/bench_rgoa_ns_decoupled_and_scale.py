"""Decoupled Hidden-vs-Embedding LR Sweep + Horizon (2000 steps) & Scale (d=512 RON-v5) Verification.

Tests:
  Part 1 (`--part decoupled`, ~2.5 min):
    Decouples `embed_lr = 3e-3` from `hidden_lr` on 2D/3D matrices in `RGOANSOptimizer`
    (`use_simplex_gram=True, ns_cadence=32`) vs fair `AdamW_Decoupled` & `Muon (TF32)` on
    `transformer_6L` (`600 steps = 1.23M tokens`, `edu_pilot`, BF16).

  Part 2 (`--part scale`, ~9 min):
    A. Longer Horizon (`2,000 steps = 4.10M tokens`, 3.3x longer!) on `transformer_6L`:
       `AdamW` vs `Muon (TF32)` vs `RGOA_NS5_SimplexGram (decoupled)` (logged at 600/1200/2000 + equal wall-clock).
    B. Larger Scale `RON-v5` (`d=512, 8L x 2 loops = 16 eff. layers`, ~40M params, `B=4, T=256`, `300 steps`):
       `AdamW` vs `RGOA_NS5_SimplexGram (decoupled)` covering all 86 2D/3D `B_ternary` + mixer matrices!

Saves -> `results/rgoa_v25_decoupled_lr.json` and `results/rgoa_v25_scale_horizon.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from benchmarks.rgoa.bench_rgoa_ns_master import MuonHybridOptimizer
from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    build_model,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer
from ron.model import RONConfig, RONModel

REPO_ROOT = Path(__file__).resolve().parents[2]


def split_embed_and_hidden_params(model: torch.nn.Module) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    """Separate 2D/3D hidden matrices (Kronecker-eligible) from embeddings & 1D norms/biases."""
    emb_and_1d: List[torch.nn.Parameter] = []
    hidden_mat: List[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        is_hid = (
            p.ndim >= 2
            and p.shape[0] < 16384
            and p.shape[0] >= 32
            and (p.shape[0] % 32 == 0)
            and ((p.numel() // p.shape[0]) >= 32)
            and ((p.numel() // p.shape[0]) % 32 == 0)
            and p.numel() >= 16384
        )
        if is_hid:
            hidden_mat.append(p)
        else:
            emb_and_1d.append(p)
    return emb_and_1d, hidden_mat


def build_ron_v5_512(device: torch.device, seed: int = 42) -> RONModel:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = RONConfig(
        vocab_size=50304,
        d_model=512,
        n_layers=8,
        n_heads=8,
        n_kv_heads=4,
        max_seq_len=256,
        block_type="post_transformer_120u",
        v5_h_weyl=1536,
        v5_h_herm=512,
        v5_h_quad=1024,
        mixer_type="ron_v4_quad_mla",
        mla_kv_latent_dim=64,
        kda_chunk_size=32,
        gda_chunk_size=16,
        gda_shared_rot_plane=True,
        mres_local_w=16,
        mres_strides=(8, 16),
        use_engram=False,
        routing_mode="loop",
        loop_mode="quad_triad",
        loop_repeats=2,
        loop_pass2_init=1.0,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=16,
    )
    return RONModel(cfg).to(device)


def run_arm(
    model_fn,
    name: str,
    kind: str,
    embed_lr: float,
    hidden_lr: float,
    max_steps: int,
    batch_size: int,
    seq_len: int,
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    device: torch.device,
    match_wall_s: Optional[float] = None,
    eval_milestones: Tuple[int, ...] = (),
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    extra = extra or {}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = model_fn(device, seed=42)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    emb_p, hid_p = split_embed_and_hidden_params(model)
    param_groups = [
        {"params": emb_p, "lr": embed_lr},
        {"params": hid_p, "lr": hidden_lr},
    ]

    if kind == "adamw":
        opt: Any = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    elif kind == "muon":
        opt = MuonHybridOptimizer(model, muon_lr=hidden_lr, adam_lr=embed_lr, weight_decay=0.1, ns_steps=5)
    elif kind == "rgoa_ns":
        opt = RGOANSOptimizer(
            param_groups,
            betas=(0.9, 0.95),
            nesterov=True,
            weight_decay=0.1,
            min_weyl_numel=16384,
            max_weyl_dim0=16384,
            gram_beta=float(extra.get("gram_beta", 0.9)),
            ns_cadence=int(extra.get("ns_cadence", 32)),
            ns_iters=int(extra.get("ns_iters", 6)),
            ns_damping=float(extra.get("ns_damping", 0.15)),
            inv_fourth=False,
            two_sided=True,
            blend_alpha=float(extra.get("blend_alpha", 0.85)),
            use_simplex_gram=bool(extra.get("use_simplex_gram", True)),
            n_simplex_slots=4,
            bf16_sr_state=True,
        )
    else:
        raise ValueError(kind)

    model.train()
    train_wall_s = 0.0
    wc_snap: Optional[Dict[str, float]] = None
    milestones: Dict[str, float] = {}
    warmup = max(25, max_steps // 25)

    for step in range(max_steps):
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()

        scale = cosine_lr(step, max_steps, 1.0, warmup=warmup)
        if kind == "muon":
            opt.set_lr_scale(scale)
        else:
            opt.param_groups[0]["lr"] = embed_lr * scale
            opt.param_groups[1]["lr"] = hidden_lr * scale

        xb, yb = get_batch(train_arr, step, batch_size, seq_len, device, seed_offset=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(xb, targets=yb, sync_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - ts0

        if (step + 1) in eval_milestones:
            vce_m = evaluate_val(model, val_arr, device, n_batches=48, batch_size=batch_size, seq_len=seq_len)
            milestones[str(step + 1)] = vce_m

        if match_wall_s is not None and wc_snap is None and train_wall_s >= match_wall_s:
            vce_w = evaluate_val(model, val_arr, device, n_batches=48, batch_size=batch_size, seq_len=seq_len)
            wc_snap = {"step": float(step + 1), "train_s": train_wall_s, "val_ce": vce_w, "val_ppl": math.exp(min(vce_w, 20.0))}

    vce_f = evaluate_val(model, val_arr, device, n_batches=48, batch_size=batch_size, seq_len=seq_len)
    if wc_snap is None:
        wc_snap = {"step": float(max_steps), "train_s": train_wall_s, "val_ce": vce_f, "val_ppl": math.exp(min(vce_f, 20.0))}

    if isinstance(opt, RGOANSOptimizer):
        ms = opt.memory_summary()
        opt_mb, opt_bpp = ms["optimizer_state_mb"], ms["bytes_per_param"]
    elif isinstance(opt, MuonHybridOptimizer):
        sb = opt.state_bytes()
        opt_mb, opt_bpp = sb / (1024.0 ** 2), sb / max(n_params, 1)
    else:
        sb = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor))
        opt_mb, opt_bpp = sb / (1024.0 ** 2), sb / max(n_params, 1)

    return {
        "name": name,
        "kind": kind,
        "n_params": n_params,
        "embed_lr": embed_lr,
        "hidden_lr": hidden_lr,
        "val_ce": vce_f,
        "val_ppl": math.exp(min(vce_f, 20.0)),
        "wc_val_ce": wc_snap["val_ce"],
        "wc_val_ppl": wc_snap["val_ppl"],
        "wc_step": int(wc_snap["step"]),
        "milestones": milestones,
        "train_s": train_wall_s,
        "tok_s": (max_steps * batch_size * seq_len) / max(train_wall_s, 1e-6),
        "opt_mb": opt_mb,
        "opt_bpp": opt_bpp,
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("decoupled", "scale"), required=True)
    parser.add_argument("--best-hid-lr", type=float, default=1.0e-2)
    parser.add_argument("--best-damp", type=float, default=0.15)
    parser.add_argument("--best-blend", type=float, default=0.85)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)

    # Warmup Triton
    p1 = torch.nn.Parameter(torch.randn(128, 4, 32, device=device))
    p2 = torch.nn.Parameter(torch.randn(128, device=device))
    o = RGOANSOptimizer([{"params": [p2], "lr": 1e-3}, {"params": [p1], "lr": 2e-3}], min_weyl_numel=64, ns_cadence=2, use_simplex_gram=True, bf16_sr_state=True)
    for _ in range(3):
        p1.grad = torch.randn_like(p1); p2.grad = torch.randn_like(p2); o.step()
    del p1, p2, o; torch.cuda.empty_cache()

    t6_fn = lambda dev, seed=42: build_model("transformer_6L", dev, seed=seed)

    if args.part == "decoupled":
        m_tmp = t6_fn(device, seed=0)
        xb0, yb0 = get_batch(train_arr, 0, 8, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
        l0.backward(); del m_tmp, l0; torch.cuda.empty_cache()

        print("=" * 134, flush=True)
        print(f"PART 1: DECOUPLED HIDDEN-VS-EMBEDDING LR DUEL (transformer_6L, 600 steps = 1.23M tok, {torch.cuda.get_device_name(0)})", flush=True)
        print("=" * 134, flush=True)
        print(f"{'Arm':32s} | {'EmbLR':>6s} | {'HidLR':>6s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'ValCE@T':>8s} | {'Stp@T':>5s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}", flush=True)
        print("-" * 128, flush=True)

        arms = [
            ("AdamW_3e-3", "adamw", 3e-3, 3e-3, {}),
            ("AdamW_Decoupled_1e-2", "adamw", 3e-3, 1.0e-2, {}),
            ("MuonTF32_0.02", "muon", 3e-3, 2.0e-2, {}),
            ("RGOA_NS5_SG_hid3e-3", "rgoa_ns", 3e-3, 3.0e-3, {"ns_damping": 0.15, "blend_alpha": 0.85}),
            ("RGOA_NS5_SG_hid6e-3", "rgoa_ns", 3e-3, 6.0e-3, {"ns_damping": 0.15, "blend_alpha": 0.85}),
            ("RGOA_NS5_SG_hid1e-2", "rgoa_ns", 3e-3, 1.0e-2, {"ns_damping": 0.15, "blend_alpha": 0.85}),
            ("RGOA_NS5_SG_hid1.5e-2", "rgoa_ns", 3e-3, 1.5e-2, {"ns_damping": 0.15, "blend_alpha": 0.85}),
            ("RGOA_NS5_SG_hid2e-2", "rgoa_ns", 3e-3, 2.0e-2, {"ns_damping": 0.15, "blend_alpha": 0.85}),
        ]
        res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
        adam_s: Optional[float] = None
        best_hid_lr, best_ce = 3e-3, 999.0
        for name, kind, elr, hlr, ext in arms:
            r = run_arm(t6_fn, name, kind, elr, hlr, 600, 8, 256, train_arr, val_arr, device, match_wall_s=adam_s, extra=ext)
            if name == "AdamW_3e-3":
                adam_s = r["train_s"]
            if kind == "rgoa_ns" and r["val_ce"] < best_ce:
                best_ce, best_hid_lr = r["val_ce"], hlr
            res["arms"][name] = r
            print(
                f"{name:32s} | {elr:6.0e} | {hlr:6.1e} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | "
                f"{r['wc_val_ce']:8.4f} | {r['wc_step']:5d} | {r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )

        # Test sharp damp=0.05, blend=1.0 at best decoupled hid_lr!
        r_sh = run_arm(
            t6_fn, f"RGOA_NS5_SG_sharp_{best_hid_lr:.0e}", "rgoa_ns", 3e-3, best_hid_lr, 600, 8, 256,
            train_arr, val_arr, device, match_wall_s=adam_s, extra={"ns_damping": 0.05, "blend_alpha": 1.0},
        )
        res["arms"][r_sh["name"]] = r_sh
        print(
            f"{r_sh['name']:32s} | {3e-3:6.0e} | {best_hid_lr:6.1e} | {r_sh['val_ce']:9.4f} | {r_sh['val_ppl']:7.2f} | "
            f"{r_sh['wc_val_ce']:8.4f} | {r_sh['wc_step']:5d} | {r_sh['tok_s']:7.0f} | {r_sh['train_s']:7.2f} | {r_sh['opt_mb']:4.1f}({r_sh['opt_bpp']:4.2f})",
            flush=True,
        )
        out_p = REPO_ROOT / "results/rgoa_v25_decoupled_lr.json"
        out_p.write_text(json.dumps(res, indent=2))
        print(f"\nSaved -> {out_p}", flush=True)
    else:
        res = {"gpu": torch.cuda.get_device_name(0), "horizon_2000": {}, "ron_v5_512": {}}
        ext_best = {"ns_cadence": 32, "ns_damping": args.best_damp, "blend_alpha": args.best_blend, "use_simplex_gram": True}

        print("=" * 134, flush=True)
        print(f"PART 2A: LONGER HORIZON (transformer_6L, 2,000 steps = 4.10M tok, {torch.cuda.get_device_name(0)})", flush=True)
        print("=" * 134, flush=True)
        print(f"{'Arm':32s} | {'CE@600':>7s} | {'CE@1200':>7s} | {'CE@2000':>7s} | {'PPL@2k':>7s} | {'CE@T':>7s} | {'Stp@T':>5s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}", flush=True)
        print("-" * 126, flush=True)

        adam_s_h: Optional[float] = None
        for name, kind, elr, hlr in [
            ("AdamW_3e-3", "adamw", 3e-3, 3e-3),
            ("MuonTF32_0.02", "muon", 3e-3, 2.0e-2),
            ("RGOA_NS5_SG_Decoupled", "rgoa_ns", 3e-3, args.best_hid_lr),
        ]:
            r = run_arm(
                t6_fn, name, kind, elr, hlr, 2000, 8, 256, train_arr, val_arr, device,
                match_wall_s=adam_s_h, eval_milestones=(600, 1200), extra=ext_best,
            )
            if name == "AdamW_3e-3":
                adam_s_h = r["train_s"]
            res["horizon_2000"][name] = r
            m6 = r["milestones"].get("600", float("nan"))
            m12 = r["milestones"].get("1200", float("nan"))
            print(
                f"{name:32s} | {m6:7.4f} | {m12:7.4f} | {r['val_ce']:7.4f} | {r['val_ppl']:7.2f} | "
                f"{r['wc_val_ce']:7.4f} | {r['wc_step']:5d} | {r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )

        print("\n" + "=" * 134, flush=True)
        print(f"PART 2B: LARGER SCALE RON-v5 (d=512, 8L x 2 = 16 eff. layers, B=4 T=256, 250 steps, {torch.cuda.get_device_name(0)})", flush=True)
        print("=" * 134, flush=True)
        print(f"{'Arm':32s} | {'Params':>8s} | {'ValCE@250':>9s} | {'PPL@250':>7s} | {'CE@T':>7s} | {'Stp@T':>5s} | {'Tok/s':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s} | {'OptMB(B/p)':>11s}", flush=True)
        print("-" * 126, flush=True)

        # Warmup d=512 RON-v5
        m_tmp = build_ron_v5_512(device, seed=0)
        xb0, yb0 = get_batch(train_arr, 0, 4, 256, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, l0, _ = m_tmp(xb0, targets=yb0, sync_stats=False)
        l0.backward(); del m_tmp, l0; torch.cuda.empty_cache()

        adam_s_r: Optional[float] = None
        ratio = args.best_hid_lr / 3e-3
        for name, kind, elr, hlr in [
            ("RONv5_512_AdamW_2e-3", "adamw", 2e-3, 2e-3),
            ("RONv5_512_RGOA_NS5_SG", "rgoa_ns", 2e-3, 2e-3 * ratio),
        ]:
            r = run_arm(
                build_ron_v5_512, name, kind, elr, hlr, 250, 4, 256, train_arr, val_arr, device,
                match_wall_s=adam_s_r, extra=ext_best,
            )
            if adam_s_r is None:
                adam_s_r = r["train_s"]
            res["ron_v5_512"][name] = r
            print(
                f"{name:32s} | {r['n_params']/1e6:7.2f}M | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | "
                f"{r['wc_val_ce']:7.4f} | {r['wc_step']:5d} | {r['tok_s']:6.0f} | {r['train_s']:7.2f} | "
                f"{r['peak_vram_mb']:6.1f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})",
                flush=True,
            )

        out_p = REPO_ROOT / "results/rgoa_v25_scale_horizon.json"
        out_p.write_text(json.dumps(res, indent=2))
        print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
