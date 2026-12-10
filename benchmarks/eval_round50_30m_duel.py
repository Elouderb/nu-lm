"""Round 50 — The 30M-Token Head-to-Head Proof Duel: Locked Fused RON-v5 vs. Matched Barebones BF16 Llamas!

Exact apples-to-apples single-pass pretraining on SmolLM2 FineWeb-Edu (`edu_35m_smollm2`, vocab=49,152,
seq_len=512, eff_bs=8 -> 4,096 tok/step, 7,324 steps = 30.00M strictly non-overlapping tokens, seed=42):

  1. llama_iso_param_bf16     : Barebones BF16 Llama (d=512, L=8, H=8, Hkv=4, h=1472 SwiGLU)
                                -> 51.49M params (EXACT ISO-PARAM vs RON-v5), 98.2 MB deployed, 32.9 MB FFN!
  2. llama_24l_iso_depth_bf16 : Barebones BF16 Llama (d=512, L=24, H=8, Hkv=4, h=1408 SwiGLU)
                                -> 100.3M params (2x params!), 191.3 MB (2.5x MB!), 99.0 MB FFN (40x FFN bytes!)
  3. ron_v5_post120u_mla      : Locked Fused RON-v5 Post-Transformer `120U` (d=512, 12->24 Quad-Triad + Weyl-MLA)
                                -> 51.49M params, 76.90 MB deployed, 2.48 MB FFN, 4x GQA KV cut!

Evaluates `Det65k` CE/PPL at 7 exact checkpoints: 3.28M, 6.55M, 10.0M, 15.0M, 20.0M, 25.0M, 30.0M tokens,
saves the 30M RON-v5 checkpoint, and runs a zero-disruption `R=2 -> R=4` (12->48 eff. layers) 500-step
curriculum expansion verification at the end!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.eval_round49_d512_championship import build_model as build_ron_v5_base
from ron.mixers import CausalSDPAMixer, build_rope_cache

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round50_30m_duel_summary.json")
CKPT_V5 = Path(r"D:\another_llm\results\ron_v5_d512_30m.pt")

EVAL_STEPS = (800, 1600, 2441, 3662, 4883, 6104, 7324)


# ==============================================================================
# Clean Barebones BF16 Llama Baseline (Zero Tricks — Standard RMSNorm + RoPE + GQA + SwiGLU)
# ==============================================================================


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.attn = CausalSDPAMixer(d_model, n_heads, n_kv_heads=n_kv_heads)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.norm1_w = nn.Parameter(torch.ones(d_model))
        self.norm2_w = nn.Parameter(torch.ones(d_model))

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1 = F.rms_norm(h, (self.d_model,), self.norm1_w)
        a_out, _ = self.attn(x1, cos=cos, sin=sin)
        h = h + a_out
        x2 = F.rms_norm(h, (self.d_model,), self.norm2_w)
        u, v = self.w_gate_up(x2).chunk(2, dim=-1)
        return h + self.w_down(F.silu(u) * v)


class BarebonesLlama(nn.Module):
    def __init__(
        self,
        vocab_size: int = 49152,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        n_kv_heads: int = 4,
        hidden_dim: int = 1472,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([LlamaBlock(d_model, n_heads, n_kv_heads, hidden_dim) for _ in range(n_layers)])
        self.final_norm_w = nn.Parameter(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        # Standard GPT/Llama residual output scaling 1/sqrt(2L)
        rstd = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, std=rstd)
            nn.init.normal_(blk.w_down.weight, std=rstd)

    def honest_summary(self) -> Dict[str, float]:
        tot_p = sum(p.numel() for p in self.parameters())
        ffn_p = self.n_layers * (3 * self.d_model * self.hidden_dim)
        return {
            "trainable_params": float(tot_p),
            "deployed_mb": float(tot_p * 2) / (1024 * 1024),
            "ffn_deployed_mb": float(ffn_p * 2) / (1024 * 1024),
            "ffn_bpw_raw": 16.0,
        }

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None, sync_stats: bool = True):
        B, T = x.shape
        h = self.tok_emb(x)
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].dtype != h.dtype:
            self._rope = build_rope_cache(T, self.d_model // self.n_heads, h.device, h.dtype)
        cos, sin = self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]
        for blk in self.blocks:
            h = blk(h, cos, sin)
        logits = self.lm_head(F.rms_norm(h, (self.d_model,), self.final_norm_w))
        loss = None
        stats: Dict[str, object] = {}
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if not sync_stats:
                stats["ce_tensor"] = loss.detach()
            else:
                stats["ce_loss"] = float(loss.detach().item())
        return logits, loss, stats


@torch.no_grad()
def det_val_ce(
    model: nn.Module,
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
    model.train()
    return total_loss / max(total_toks, 1)


def _make_opt(model: nn.Module, lr: float, is_ron: bool) -> torch.optim.Optimizer:
    tern, eng, dec, nodec = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_ron and "B_ternary" in n:
            tern.append(p)
        elif is_ron and "engram_store" in n:
            eng.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    groups = [
        {"params": dec, "lr": lr, "weight_decay": 0.1, "lr_mult": 1.0},
        {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if tern:
        groups.append({"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0})
    if eng:
        groups.append({"params": eng, "lr": lr * 2.0, "weight_decay": 0.0, "lr_mult": 2.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)


def _expand_ron_v5_loops_2_to_4(model: nn.Module) -> float:
    """Zero-disruption R=2 -> R=4 expansion on PostTransformer120UQuadBlock!

    Duplicates visit-1 parameters into visits 2..3 for all visit-conditioned modules,
    and initializes `out_res.gamma[2:4] = 0.0` so initial R=4 output matches R=2 to 0.00e+00!
    """
    dev = next(model.parameters()).device

    def _expand_param(p: nn.Parameter, zero_new: bool = False) -> nn.Parameter:
        old = p.data
        new_t = torch.cat((old, old[-1:].expand(2, *old.shape[1:]).clone()), dim=0)
        if zero_new:
            new_t[2:].zero_()
        return nn.Parameter(new_t.to(device=dev, dtype=old.dtype), requires_grad=True)

    for blk in model.blocks:
        blk.max_visits = 4
        blk.alphas = _expand_param(blk.alphas)
        blk.visit_bias = _expand_param(blk.visit_bias)
        # Bridges
        for br in (blk.b_entry, blk.b_exit, blk.edge_mf, blk.edge_hq):
            br.max_visits = 4
            br.visit_bias = _expand_param(br.visit_bias)
        # Algebraic heads & sub-bit linears
        for head in (blk.e_weyl, blk.e_herm, blk.e_quat, blk.e_split):
            head.max_visits = 4
            if head.q_logit is not None:
                head.q_logit = _expand_param(head.q_logit)
            for lin in (head.w_gate_up, head.w_gate, head.w_up, head.w_down):
                if lin is not None:
                    lin.max_visits = 4
                    lin.in_scale = _expand_param(lin.in_scale)
                    lin.out_scale = _expand_param(lin.out_scale)
        # Composition gates
        for g in blk.comp_gates:
            g.max_visits = 4
            g.q_logits = _expand_param(g.q_logits)
            g.gamma = _expand_param(g.gamma)
        # Outer block residual: ZERO init on new visits 2..3 -> EXACT 0.00e+00 disruption!
        blk.out_res.max_visits = 4
        blk.out_res.q_logits = _expand_param(blk.out_res.q_logits)
        blk.out_res.gamma = _expand_param(blk.out_res.gamma, zero_new=True)

    model.cfg.max_visits = 4
    # Verify exact 0.00e+00 disruption R=2 vs R=4 before any finetuning!
    model.eval()
    x_chk = torch.randint(0, 49152, (1, 64), device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model.cfg.loop_repeats = 2
        l2, _, _ = model(x_chk)
        model.cfg.loop_repeats = 4
        l4, _, _ = model(x_chk)
    disrupt = (l2 - l4).abs().max().item()
    model.train()
    return disrupt


def build_arm(arm_kind: str, device: torch.device) -> Tuple[nn.Module, bool, int]:
    """Returns (model, is_ron, optimal_micro_bs)."""
    if arm_kind == "llama_iso_param":
        m = BarebonesLlama(vocab_size=49152, d_model=512, n_layers=8, n_heads=8, n_kv_heads=4, hidden_dim=1472).to(device)
        return m, False, 4
    if arm_kind == "llama_24l":
        m = BarebonesLlama(vocab_size=49152, d_model=512, n_layers=24, n_heads=8, n_kv_heads=4, hidden_dim=1408).to(device)
        return m, False, 2
    if arm_kind == "ron_v5_post120u":
        m = build_ron_v5_base("post_transformer_120u", device)
        return m, True, 1
    raise ValueError(arm_kind)


RON_V5_BS = 1  # Proven fastest on 8 GB RTX 3070 (2,605 tok/s, 839 MB VRAM, zero WDDM spill!)


def run_arm(
    name: str,
    arm_kind: str,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    chunk_order: np.ndarray,
    steps: int = 7324,
    seq_len: int = 512,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*106}\n[ROUND 50 · 30M DUEL] {name} | kind={arm_kind} | steps={steps} (30.00M tokens)\n{'='*106}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model, is_ron, bs = build_arm(arm_kind, device)
    if is_ron:
        bs = RON_V5_BS
    grad_accum = 8 // bs
    s = model.honest_summary()
    print(
        f"  Params: {s['trainable_params']/1e6:.2f}M | Deployed: {s['deployed_mb']:.2f} MB "
        f"(FFN: {s['ffn_deployed_mb']:.2f} MB) | bs={bs} x ga={grad_accum} (4096 tok/step)",
        flush=True,
    )
    opt = _make_opt(model, lr, is_ron=is_ron)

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
        model, is_ron, _ = build_arm(arm_kind, device)
        opt = _make_opt(model, lr, is_ron=is_ron)
        model.train()

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    toks = 0
    warmup = 100
    cursor = 0
    curve: List[Dict[str, object]] = []
    eval_set = set(EVAL_STEPS)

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
        want_log = (step in eval_set) or (step == 1)
        for _ in range(grad_accum):
            c_ids = chunk_order[cursor : cursor + bs]
            cursor += bs
            bx = np.stack([train_tokens[c * seq_len : (c + 1) * seq_len].astype(np.int64) for c in c_ids])
            by = np.stack([train_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1].astype(np.int64) for c in c_ids])
            if cg is not None:
                static_x.copy_(torch.from_numpy(bx), non_blocking=True)
                static_y.copy_(torch.from_numpy(by), non_blocking=True)
                cg.replay()
                if want_log:
                    ce_acc += float(static_ce.item()) * scale
            else:
                x = torch.from_numpy(bx).to(device, non_blocking=True)
                y = torch.from_numpy(by).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_e, st_e = model(x, y, sync_stats=False)
                    (loss_e * scale).backward()
                if want_log:
                    ce_acc += float(st_e["ce_tensor"].item()) * scale
            toks += bs * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1:
            dt = time.perf_counter() - t0
            print(f"  step    1/{steps} | train_ce={ce_acc:.4f} | {toks/max(dt,1e-6):.0f} tok/s", flush=True)
        elif step in eval_set:
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            val_ce = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
            val_ppl = round(math.exp(min(val_ce, 20.0)), 2)
            tok_m = round(toks / 1e6, 2)
            curve.append({"step": step, "tokens_m": tok_m, "val_ce": val_ce, "val_ppl": val_ppl, "tok_s": round(toks / max(dt, 1e-6), 1)})
            print(
                f"  step {step:4d}/{steps} ({tok_m:5.2f}M tok) | train_ce={ce_acc:.4f} | "
                f"Det65k CE={val_ce:.4f} (PPL={val_ppl:6.2f}) | {toks/max(dt,1e-6):.0f} tok/s | {dt/60:.1f}m",
                flush=True,
            )

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    final_ce = float(curve[-1]["val_ce"])
    final_ppl = float(curve[-1]["val_ppl"])

    r_sweep: Dict[str, float] = {}
    r2_to_r4_info: Dict[str, object] = {}
    if is_ron:
        for r_eval in (1, 2):
            model.cfg.loop_repeats = r_eval
            r_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
        model.cfg.loop_repeats = 2
        torch.save({"model": model.state_dict(), "val_ce": final_ce, "r_sweep": r_sweep}, CKPT_V5)
        print(f"  [SAVED] 30M RON-v5 checkpoint -> {CKPT_V5} | R-sweep={r_sweep}", flush=True)

        # Quick Zero-Disruption R=2 -> R=4 (12->48 eff. layers!) 500-step (2.05M tok) expansion proof!
        del cg, opt, static_x, static_y, static_ce
        torch.cuda.empty_cache()
        disrupt = _expand_ron_v5_loops_2_to_4(model)
        ce_before = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
        print(f"  [R=2->4 EXPAND] Disruption={disrupt:.2e} | Pre-FT R4 CE={ce_before:.4f} (vs R2={r_sweep['R2']:.4f})", flush=True)
        opt_r4 = _make_opt(model, lr * 0.25, is_ron=True)
        model.train()
        r4_steps = 500
        r4_bs = 1
        r4_ga = 8
        t_r4 = time.perf_counter()
        for s4 in range(1, r4_steps + 1):
            prog = s4 / r4_steps
            cur_lr = (lr * 0.25) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt_r4.param_groups:
                pg["lr"] = cur_lr * pg["lr_mult"]
            opt_r4.zero_grad(set_to_none=True)
            for _ in range(r4_ga):
                c_ids = chunk_order[cursor : cursor + r4_bs]
                cursor += r4_bs
                x = torch.from_numpy(
                    np.stack([train_tokens[c * seq_len : (c + 1) * seq_len].astype(np.int64) for c in c_ids])
                ).to(device, non_blocking=True)
                y = torch.from_numpy(
                    np.stack([train_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1].astype(np.int64) for c in c_ids])
                ).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss_4, _ = model(x, y, sync_stats=False)
                    (loss_4 / r4_ga).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_r4.step()
            if s4 in (250, 500):
                ce_s4 = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
                print(
                    f"    [R=4 FT] step {s4:3d}/{r4_steps} | Det65k CE={ce_s4:.4f} (PPL={math.exp(ce_s4):.2f}) | "
                    f"{(time.perf_counter()-t_r4)/60:.1f}m",
                    flush=True,
                )
        r4_sweep = {}
        for r_eval in (1, 2, 3, 4):
            model.cfg.loop_repeats = r_eval
            r4_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device), 4)
        r2_to_r4_info = {
            "disruption": round(disrupt, 6),
            "pre_ft_r4_ce": ce_before,
            "post_500step_sweep": r4_sweep,
            "post_r4_ppl": round(math.exp(r4_sweep["R4"]), 2),
        }
        print(f"  [R=2->4 DONE] Sweep={r4_sweep} | R4 PPL={r2_to_r4_info['post_r4_ppl']}", flush=True)
        del opt_r4
    else:
        del cg, opt, static_x, static_y, static_ce

    res = {
        "arm": name,
        "kind": arm_kind,
        "params_m": round(s["trainable_params"] / 1e6, 2),
        "deployed_mb": round(s["deployed_mb"], 2),
        "ffn_mb": round(s["ffn_deployed_mb"], 2),
        "final_ce": final_ce,
        "final_ppl": final_ppl,
        "curve": curve,
        "r_sweep": r_sweep,
        "r2_to_r4": r2_to_r4_info,
        "tok_s": round(toks / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_min": round(elapsed / 60.0, 2),
    }
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    # Deterministic strictly non-overlapping shuffled 512-token chunks (35M / 512 = 68,359 chunks; 30M needs 58,592 + 4,000 for R4!)
    n_chunks = (len(train_tokens) - 2) // 512
    rng = np.random.default_rng(42)
    chunk_order = rng.permutation(n_chunks)

    results: List[Dict[str, object]] = []
    for name, kind in (
        ("llama_iso_param_bf16", "llama_iso_param"),
        ("llama_24l_iso_depth_bf16", "llama_24l"),
        ("ron_v5_post120u_mla", "ron_v5_post120u"),
    ):
        results.append(run_arm(name, kind, train_tokens, val_tokens, chunk_order, device=device))
        OUT_JSON.write_text(json.dumps({"eval_steps": list(EVAL_STEPS), "arms": results}, indent=2))

    print("\n" + "=" * 124)
    print("ROUND 50 SUMMARY — 30M-TOKEN HEAD-TO-HEAD DUEL (SmolLM2 FineWeb-Edu, Det65k)")
    print("=" * 124)
    print(f"{'Arm':28s} | {'Params':7s} | {'Tot/FFN MB':12s} | {'3.3M CE':7s} | {'10M CE':7s} | {'20M CE':7s} | {'30M CE':7s} | {'30M PPL':7s} | {'Tok/s':6s}")
    print("-" * 124)
    for r in results:
        c = {pt["step"]: pt["val_ce"] for pt in r["curve"]}
        print(
            f"{r['arm']:28s} | {r['params_m']:6.2f}M | {r['deployed_mb']:5.1f}/{r['ffn_mb']:6.2f} | "
            f"{c.get(800, 0):7.4f} | {c.get(2441, 0):7.4f} | {c.get(4883, 0):7.4f} | "
            f"{r['final_ce']:7.4f} | {r['final_ppl']:7.2f} | {r['tok_s']:6.0f}"
        )
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
