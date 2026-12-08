"""Round 25 — Controlled Phase 3 Fractional Phi_q Operator-MoLA Multi-Loop Shootout (R=2 vs R=4).

CUDA-Graph accelerated on RTX 3070 (~4-5 min total for all 4 arms!).

Tests the hypothesis: once a pretrained R=2 Twin-Full backbone is wrapped with fractional
Phi_q OperatorMoLAv2FFN (16 experts, SharpTriadicLogicRouter with per-visit biases), does
expanding R=2 -> R=4 (zero-shock pass 3-4 init) beat staying at R=2 — and do visits 2 & 3
actually select DIFFERENT expert combinations than visits 0 & 1?

All 4 arms start from the EXACT SAME pretrained checkpoint (`res24_twin12_d512_r2_s42.pt`,
Det65k CE = 5.6469) and see the EXACT SAME 400-step fresh token stream (1.64M unseen tokens
from `data/edu_35m_smollm2/train.bin` offset >= 10M, 4,096 tok/step).
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ron.model import RONConfig, RONModel
from ron.operator_mola import OperatorMoLAv2FFN
from ron.residual_gates import PhiQHyperopResidual

BASE_CKPT = Path(r"D:\another_llm\checkpoints\round24_loops\res24_twin12_d512_r2_s42.pt")
TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round25_mola_loops_summary.json")


def load_base(device: torch.device) -> RONModel:
    ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cfg = RONConfig(**ckpt["cfg"])
    model = RONModel(cfg).to(device)
    sd = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt.get("model")))
    model.load_state_dict(sd)
    return model


@torch.no_grad()
def det_val_ce(
    model: RONModel,
    val_tokens: np.ndarray,
    seq_len: int = 512,
    n_seqs: int = 128,
    device: torch.device = torch.device("cuda"),
) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    bs = 4
    for start in range(0, n_seqs, bs):
        end = min(start + bs, n_seqs)
        xs, ys = [], []
        for idx in range(start, end):
            off = idx * seq_len
            xs.append(val_tokens[off : off + seq_len].astype(np.int64))
            ys.append(val_tokens[off + 1 : off + 1 + seq_len].astype(np.int64))
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    return total_loss / max(total_toks, 1)


@torch.no_grad()
def measure_per_visit_routing(
    model: RONModel,
    val_tokens: np.ndarray,
    seq_len: int = 512,
    n_seqs: int = 16,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    """Capture actual router gate vectors g_e(x) per visit across validation tokens."""
    model.eval()
    visit_gates: Dict[int, List[torch.Tensor]] = defaultdict(list)
    hooks = []

    for blk in model.blocks:
        if isinstance(blk.ffn, OperatorMoLAv2FFN):
            def _make_hook():
                def _hook(_mod, args, kwargs, out):
                    v = int(kwargs.get("visit_idx", 0))
                    visit_gates[v].append(out.detach().float().cpu())
                return _hook
            hooks.append(blk.ffn.router.register_forward_hook(_make_hook(), with_kwargs=True))

    if not hooks:
        return {}

    bs = 4
    for start in range(0, n_seqs, bs):
        end = min(start + bs, n_seqs)
        xs = [val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(start, end)]
        x = torch.from_numpy(np.stack(xs)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model(x)

    for h in hooks:
        h.remove()

    per_visit_flat: Dict[int, torch.Tensor] = {}
    tok_stds: Dict[str, float] = {}
    mean_mag: Dict[str, float] = {}
    for v in sorted(visit_gates.keys()):
        cat = torch.cat([t.reshape(-1, t.shape[-1]) for t in visit_gates[v]], dim=0)
        per_visit_flat[v] = cat
        tok_stds[f"v{v}"] = round(float(cat.std(dim=0).mean().item()), 4)
        mean_mag[f"v{v}"] = round(float(cat.abs().mean().item()), 4)

    pair_cos: Dict[str, float] = {}
    pair_l1: Dict[str, float] = {}
    vs = sorted(per_visit_flat.keys())
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            vi, vj = vs[i], vs[j]
            a, b = per_visit_flat[vi], per_visit_flat[vj]
            cos = F.cosine_similarity(a, b, dim=-1).mean().item()
            l1 = (a - b).abs().mean().item()
            pair_cos[f"v{vi}_v{vj}"] = round(float(cos), 4)
            pair_l1[f"v{vi}_v{vj}"] = round(float(l1), 4)

    return {
        "tok_std": tok_stds,
        "mean_abs_gate": mean_mag,
        "pair_cos": pair_cos,
        "pair_l1": pair_l1,
    }


def visit_gamma_q_summary(model: RONModel) -> Dict[str, List[float]]:
    R = model.cfg.loop_repeats
    g_mix, g_ffn, q_ffn = [], [], []
    for v in range(R):
        gm = [b.mix_res_gate.gamma[v].item() for b in model.blocks if isinstance(b.mix_res_gate, PhiQHyperopResidual)]
        gf = [b.ffn_res_gate.gamma[v].item() for b in model.blocks if isinstance(b.ffn_res_gate, PhiQHyperopResidual)]
        qf = [
            (torch.sigmoid(b.ffn_res_gate.q_logits[v]) * 0.94 + 0.03).mean().item()
            for b in model.blocks
            if isinstance(b.ffn_res_gate, PhiQHyperopResidual)
        ]
        g_mix.append(round(float(np.mean(gm)), 4))
        g_ffn.append(round(float(np.mean(gf)), 4))
        q_ffn.append(round(float(np.mean(qf)), 3))
    return {"gamma_mix": g_mix, "gamma_ffn": g_ffn, "q_ffn": q_ffn}


def build_optimizer(model: RONModel, lr: float, is_full_base: bool) -> torch.optim.Optimizer:
    if not is_full_base:
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "W_shift" in n:
                decay.append(p)
            else:
                no_decay.append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": 0.01, "lr_mult": 1.0})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0})
        return torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)

    # Full base: match train.py param groups (BitNet 3x LR / 0 wd, Engram 2x LR / 0 wd)
    tern, eng, dec, nodec = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "B_ternary" in n:
            tern.append(p)
        elif "engram_store" in n:
            eng.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    groups = []
    if dec:
        groups.append({"params": dec, "lr": lr, "weight_decay": 0.05, "lr_mult": 1.0})
    if nodec:
        groups.append({"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0})
    if tern:
        groups.append({"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0})
    if eng:
        groups.append({"params": eng, "lr": lr * 2.0, "weight_decay": 0.0, "lr_mult": 2.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)


def run_arm(
    name: str,
    mode: str,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 400,
    seq_len: int = 512,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*90}\n[ARM] {name} (mode={mode})\n{'='*90}", flush=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = load_base(device)

    probe_x = torch.from_numpy(val_tokens[: 2 * seq_len].reshape(2, seq_len).astype(np.int64)).to(device)
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_before, _, _ = model(probe_x)

    if mode == "base_r2_cont":
        lr = 3e-4
        dual_depth = False
        bs, grad_accum = 2, 4  # 4,096 tok/step
    elif mode == "mola_r2":
        model.wrap_with_mola(n_experts=16, expert_rank=32, shift_precision="bf16", freeze_base=True, router_max_visits=2)
        for blk in model.blocks:
            for g in (blk.mix_res_gate, blk.ffn_res_gate):
                if g is not None:
                    for p in g.parameters():
                        p.requires_grad_(True)
        model.to(device)
        lr = 8e-4
        dual_depth = False
        bs, grad_accum = 2, 4  # 4,096 tok/step
    elif mode in ("mola_r4", "mola_r4_dual"):
        model.wrap_with_mola(n_experts=16, expert_rank=32, shift_precision="bf16", freeze_base=True, router_max_visits=4)
        model.expand_loop_visits(new_repeats=4, new_gamma_init=0.0, unfreeze_res_gates=True)
        model.to(device)
        lr = 8e-4
        dual_depth = (mode == "mola_r4_dual")
        bs, grad_accum = 1, 8  # 4,096 tok/step -> fits cleanly in 8GB WITH CUDA Graph!
    else:
        raise ValueError(mode)

    model.cfg.grad_checkpoint = False
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_after, _, _ = model(probe_x)
    step0_diff = float((logits_before - logits_after).abs().max().item())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total: {total_params/1e6:.2f}M | Trainable: {train_params/1e6:.2f}M | Step-0 diff: {step0_diff:.2e} | bs={bs}x{grad_accum}", flush=True)

    opt_params = [p for p in model.parameters() if p.requires_grad]
    opt = build_optimizer(model, lr=lr, is_full_base=(mode == "base_r2_cont"))

    # Capture CUDA Graph for 1 micro-step (exact pattern from train.py!)
    model.train()
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    static_x = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    static_y = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    scale = 1.0 / grad_accum

    def _micro_fwd_bwd():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if dual_depth:
                model.cfg.loop_repeats = 2
                _, loss_r2, st_r2 = model(static_x, static_y, sync_stats=False)
                model.cfg.loop_repeats = 4
                _, loss_r4, st_r4 = model(static_x, static_y, sync_stats=False)
                ((0.5 * loss_r2 + 0.5 * loss_r4) * scale).backward()
                return st_r4["ce_tensor"]
            else:
                _, loss_g, st_g = model(static_x, static_y, sync_stats=False)
                (loss_g * scale).backward()
                return st_g["ce_tensor"]

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=False)
            _micro_fwd_bwd()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    cg = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=False)
    with torch.cuda.graph(cg):
        static_ce = _micro_fwd_bwd()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    print("  [accel] CUDA Graph captured!", flush=True)

    # Identical 4,096-token step stream across all arms regardless of bs/grad_accum split!
    rng = np.random.default_rng(1234)
    lo_off = 10_000_000
    hi_off = len(train_tokens) - seq_len - 2

    t0 = time.perf_counter()
    toks_processed = 0
    for step in range(1, steps + 1):
        if step <= 20:
            base_lr = lr * (step / 20.0)
        else:
            prog = (step - 20) / max(steps - 20, 1)
            base_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]

        # Sample 8 sequences per step identically across ALL arms!
        step_offs = rng.integers(lo_off, hi_off, size=8)
        opt.zero_grad(set_to_none=False)
        ce_acc = 0.0
        for g in range(grad_accum):
            sub = step_offs[g * bs : (g + 1) * bs]
            bx = np.stack([train_tokens[o : o + seq_len].astype(np.int64) for o in sub])
            by = np.stack([train_tokens[o + 1 : o + 1 + seq_len].astype(np.int64) for o in sub])
            static_x.copy_(torch.from_numpy(bx), non_blocking=True)
            static_y.copy_(torch.from_numpy(by), non_blocking=True)
            cg.replay()
            if step % 100 == 0 or step == 1:
                ce_acc += float(static_ce.item()) * scale
            toks_processed += bs * seq_len

        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
        opt.step()

        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"  step {step:3d}/{steps} | train_ce={ce_acc:.4f} | lr={base_lr:.2e} | {toks_processed/max(dt,1e-6):.0f} tok/s | {dt:.1f}s", flush=True)

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    orig_r = model.cfg.loop_repeats
    r_sweep: Dict[str, float] = {}
    for r_eval in range(1, orig_r + 1):
        model.cfg.loop_repeats = r_eval
        r_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=device), 4)
    model.cfg.loop_repeats = orig_r

    routing = measure_per_visit_routing(model, val_tokens, seq_len=512, n_seqs=16, device=device)
    vgq = visit_gamma_q_summary(model)

    final_ce = r_sweep[f"R{orig_r}"]
    final_ppl = round(math.exp(min(final_ce, 20.0)), 2)
    print(f"  [DONE] Det65k CE={final_ce:.4f} (PPL={final_ppl:.2f}) | Sweep={r_sweep} | Peak VRAM={peak_mb:.0f} MB | {elapsed:.1f}s")
    print(f"         Gamma/Q : {vgq}")
    if routing:
        print(f"         Routing : tok_std={routing['tok_std']} | pair_cos={routing['pair_cos']} | pair_l1={routing['pair_l1']}")

    res = {
        "arm": name,
        "mode": mode,
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params_m": round(train_params / 1e6, 2),
        "step0_diff": step0_diff,
        "final_ce": final_ce,
        "final_ppl": final_ppl,
        "r_sweep": r_sweep,
        "tok_s": round(toks_processed / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "gamma_q": vgq,
        "routing": routing,
    }
    del cg, model, opt, static_x, static_y, static_ce
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    m0 = load_base(device)
    base_ce = det_val_ce(m0, val_tokens, seq_len=512, n_seqs=128, device=device)
    print(f"[BASELINE] res24_twin12_d512_r2_s42.pt -> Det65k CE = {base_ce:.4f} (PPL = {math.exp(base_ce):.2f})", flush=True)
    del m0
    torch.cuda.empty_cache()

    arms = [
        ("arm0_base_r2_cont", "base_r2_cont"),
        ("arm1_mola_r2", "mola_r2"),
        ("arm2_mola_r4", "mola_r4"),
        ("arm3_mola_r4_dual", "mola_r4_dual"),
    ]
    results = []
    for name, mode in arms:
        results.append(run_arm(name, mode, train_tokens, val_tokens, steps=400, seq_len=512, device=device))

    print("\n" + "=" * 112)
    print(f"ROUND 25 SUMMARY (Base Checkpoint Det65k CE = {base_ce:.4f} | +400 fresh steps = 1.64M unseen tokens)")
    print("=" * 112)
    print(f"{'Arm':20s} | {'Tot/Trn M':11s} | {'Step0Diff':9s} | {'Final CE':8s} | {'Delta':8s} | {'PPL':6s} | {'Tok/s':6s} | {'R Sweep'}")
    print("-" * 112)
    for r in results:
        delta = r["final_ce"] - base_ce
        sw = " ".join(f"{k}={v:.4f}" for k, v in r["r_sweep"].items())
        print(
            f"{r['arm']:20s} | {r['total_params_m']:5.1f}/{r['trainable_params_m']:5.1f} | "
            f"{r['step0_diff']:9.2e} | {r['final_ce']:8.4f} | {delta:+8.4f} | {r['final_ppl']:6.2f} | {r['tok_s']:6.0f} | {sw}"
        )

    OUT_JSON.write_text(json.dumps({"base_ce": round(base_ce, 4), "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
