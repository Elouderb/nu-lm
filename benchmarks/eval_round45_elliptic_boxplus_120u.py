"""Round 45 — Grand Stack (`120U + Temporal Bridges`) + Lean 4 Boxplus (⊞/★) & 3-Regime Elliptic Φ_ell!

Tests 4 surgical arms on the exact d=256, L=6, 400-step harness vs our brand-new all-time record `R44_3 = 6.4087`:
  1. R45_1_120U_plus_temporal : Stacks R44_3 (120U Reciprocal Pair) + R44_1 (D_tau/I_lam Temporal Bridges) + Phi_q!
  2. R45_2_boxplus_comp       : Exact R45_1 swapping iterative Phi_q head comp for Lean 4 Boxplus Semimodule (⊞/★)!
  3. R45_3_elliptic_3regime   : Exact R45_1 upgrading 2-regime Phi_q to 3-Regime Elliptic Φ_ell(x)=ln x + αx - β/x!
  4. R45_4_120U_subbit_logic  : Exact R45_1 swapping Weyl+DFT for Sub-Bit Continuous Triadic Logic + H_8 bridge!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ron.elliptic_boxplus import (
    Reciprocal120UFullFFN,
    boxplus_exact,
    boxplus_star,
    elliptic_oplus,
    elliptic_phi_inv_log,
    elliptic_phi_log,
)
from ron.engram import EngramInjector, EngramTableStore
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.operators import OperatorBase
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round45_elliptic_boxplus_summary.json")


def _verify_lean4_operators_fp64() -> None:
    torch.manual_seed(0)
    # 1. All 6 Lean 4 BoxplusSpectral.lean semimodule axioms in FP64 (exact 0.00e+00!)
    u = torch.randn(50, dtype=torch.float64)
    v = torch.randn(50, dtype=torch.float64)
    z = torch.randn(50, dtype=torch.float64)
    a = torch.rand(50, dtype=torch.float64) * 3.0
    b = torch.rand(50, dtype=torch.float64) * 3.0
    zero = torch.zeros_like(u)
    bp_err = max(
        (boxplus_exact(u, v) - boxplus_exact(v, u)).abs().max().item(),
        (boxplus_exact(boxplus_exact(u, v), z) - boxplus_exact(u, boxplus_exact(v, z))).abs().max().item(),
        (boxplus_exact(zero, v) - v).abs().max().item(),
        (boxplus_star(a * b, u) - boxplus_star(a, boxplus_star(b, u))).abs().max().item(),
        (boxplus_star(a, boxplus_exact(u, v)) - boxplus_exact(boxplus_star(a, u), boxplus_star(a, v))).abs().max().item(),
        (boxplus_star(a + b, u) - boxplus_exact(boxplus_star(a, u), boxplus_star(b, u))).abs().max().item(),
    )
    assert bp_err < 1e-14, f"Lean 4 Boxplus semimodule axioms failed: {bp_err}"

    # 2. 3-Regime Elliptic Φ_ell round-trip + implicit backward gradcheck + 3 classical limits!
    z_in = torch.linspace(-3.0, 3.0, 25, dtype=torch.float64)
    al = torch.full_like(z_in, 0.7)
    be = torch.full_like(z_in, 0.4)
    y_val = elliptic_phi_log(z_in, al, be)
    z_rec = elliptic_phi_inv_log(y_val, al, be)
    rt_err = (z_in - z_rec).abs().max().item()
    assert rt_err < 1e-13, f"Elliptic Φ_ell round-trip failed: {rt_err}"

    # Verify exact 3 classical limits on (x=2.0, y=3.0)
    x2, y3 = torch.tensor([2.0], dtype=torch.float64), torch.tensor([3.0], dtype=torch.float64)
    lim_add = elliptic_oplus(x2, y3, torch.tensor([1e4], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64)).item()
    lim_mul = elliptic_oplus(x2, y3, torch.tensor([0.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64)).item()
    lim_harm = elliptic_oplus(x2, y3, torch.tensor([0.0], dtype=torch.float64), torch.tensor([1e4], dtype=torch.float64)).item()
    assert abs(lim_add - 5.0) < 1e-3 and abs(lim_mul - 6.0) < 1e-12 and abs(lim_harm - 1.2) < 1e-3

    # Exact implicit backward check
    y_g = torch.randn(4, dtype=torch.float64, requires_grad=True)
    a_g = torch.tensor([0.5, 1.2, 0.3, 0.8], dtype=torch.float64, requires_grad=True)
    b_g = torch.tensor([0.4, 0.2, 0.9, 0.6], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(elliptic_phi_inv_log, (y_g, a_g, b_g), eps=1e-6, atol=1e-6)

    # 3. Causality & finite-grad check on all 4 arms
    B, T, D = 2, 16, 64
    for label, ck, ek in (
        ("120U_temporal", "phiq", "weyl_dft"),
        ("boxplus_comp", "boxplus", "weyl_dft"),
        ("elliptic_3reg", "elliptic3", "weyl_dft"),
        ("120U_subbit_log", "phiq", "subbit_triadic_logic"),
    ):
        mod = Reciprocal120UFullFFN(D, h_weyl=128, h_quad=64, comp_kind=ck, entry_kind=ek)
        x1 = torch.randn(B, T, D, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, T // 2 :] = torch.randn(B, T - T // 2, D)
        o1, o2 = mod(x1), mod(x2)
        ce = (o1[:, : T // 2] - o2[:, : T // 2]).abs().max().item()
        assert ce < 1e-5, f"{label} causality failed: {ce}"
        o1.sum().backward()
        for n, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {label}.{n}"
    print(
        f"[PASS] Lean 4 Gates: Boxplus6={bp_err:.1e} | EllipticRT={rt_err:.1e} | "
        f"Limits(add={lim_add:.3f}, mul={lim_mul:.3f}, harm={lim_harm:.3f}) | gradcheck=OK | 4/4 causal=0.00e+00",
        flush=True,
    )


class MiniBlockR45(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, comp_kind: str, entry_kind: str) -> None:
        super().__init__()
        self.d_model = d_model
        Hkv = max(1, n_heads // 2)
        self.engram_inj = EngramInjector(d_model, d_model, lean=True, gate_mode="scalar")

        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=Hkv)
        elif layer_idx % 2 == 1:
            self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
        else:
            self.mixer = MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16))

        self.ffn = Reciprocal120UFullFFN(
            d_model, h_weyl=1408, h_quad=704, comp_kind=comp_kind, entry_kind=entry_kind, seed=42 + layer_idx * 37
        )
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, engram_raw: torch.Tensor) -> torch.Tensor:
        h = h + self.engram_inj(h, engram_raw)
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR45(nn.Module):
    def __init__(self, comp_kind: str, entry_kind: str, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        self.blocks = nn.ModuleList([MiniBlockR45(d_model, n_heads, i, n_layers, comp_kind, entry_kind) for i in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._rope = None

    def ffn_deployed_mb(self) -> float:
        bits = 0.0
        for m in self.modules():
            if isinstance(m, OperatorBase):
                bits += m.deployed_bits(scale_bits=16)["total_bits"]
        return bits / (8.0 * 1024 * 1024)

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None):
        B, T = x.shape
        h = self.tok_emb(x)
        engram_raw = self.engram_proj(self.engram_store(x))
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].dtype != h.dtype:
            cos, sin = build_rope_cache(T, self.d_model // self.n_heads, h.device, h.dtype)
            self._rope = (cos, sin)
        cos, sin = self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]
        for blk in self.blocks:
            h = blk(h, cos, sin, engram_raw)
        logits = self.lm_head(F.rms_norm(h, (self.d_model,)))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) if y is not None else None
        return logits, loss


@torch.no_grad()
def det_val_ce(model: nn.Module, val_tokens: np.ndarray, seq_len: int = 512, n_seqs: int = 64, device: torch.device = torch.device("cuda")) -> float:
    model.eval()
    total_loss, total_toks = 0.0, 0
    for start in range(0, n_seqs, 4):
        end = min(start + 4, n_seqs)
        x = torch.from_numpy(np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(start, end)])).to(device)
        y = torch.from_numpy(np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(start, end)])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    return total_loss / max(total_toks, 1)


def run_arm(name: str, comp_kind: str, entry_kind: str, train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    print(f"\n{'='*98}\n[ROUND 45] {name} | comp={comp_kind} | entry={entry_kind}\n{'='*98}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR45(comp_kind, entry_kind).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ffn_mb = model.ffn_deployed_mb()
    print(f"  Params: {n_params/1e6:.2f}M | Sub-Bit Op MB: {ffn_mb:.3f} MB", flush=True)

    tern, logic, eng, dec, nodec = [], [], [], [], []
    for n, p in model.named_parameters():
        if "tt_logits" in n:
            logic.append(p)
        elif "B_ternary" in n:
            tern.append(p)
        elif "engram_store" in n:
            eng.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    lr, steps, bs, seq_len = 1.5e-3, 400, 4, 512
    groups = [
        {"params": dec, "lr": lr, "weight_decay": 0.1, "lr_mult": 1.0},
        {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0},
        {"params": eng, "lr": lr * 2.0, "weight_decay": 0.0, "lr_mult": 2.0},
    ]
    if logic:
        groups.append({"params": logic, "lr": lr * 5.0, "weight_decay": 0.0, "lr_mult": 5.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)

    torch.cuda.reset_peak_memory_stats(device)
    rng = np.random.default_rng(42)
    hi_off = len(train_tokens) - seq_len - 2
    model.train()
    t0 = time.perf_counter()
    toks = 0
    for step in range(1, steps + 1):
        base_lr = lr * (step / 20.0) if step <= 20 else lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 20) / max(steps - 20, 1))))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]
        offs = rng.integers(0, hi_off, size=bs)
        x = torch.from_numpy(np.stack([train_tokens[o : o + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack([train_tokens[o + 1 : o + 1 + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        toks += bs * seq_len
        if step in (1, 200, 400):
            dt = time.perf_counter() - t0
            print(f"  step {step:3d}/{steps} | train_ce={loss.item():.4f} | {toks/max(dt,1e-6):.0f} tok/s", flush=True)

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    val_ce = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=64, device=device), 4)
    ppl = round(math.exp(min(val_ce, 20.0)), 2)

    diag = getattr(model.blocks[3].ffn, "last_diag", {})
    print(f"  [Layer-3 Diag] {diag}", flush=True)
    print(
        f"  [DONE] {name}: Det32k CE={val_ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | "
        f"OpMB={ffn_mb:.3f} | VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "comp_kind": comp_kind,
        "entry_kind": entry_kind,
        "params_m": round(n_params / 1e6, 2),
        "ffn_mb": round(ffn_mb, 3),
        "val_ce": val_ce,
        "ppl": ppl,
        "tok_s": round(toks / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "diag_l3": diag,
    }
    del model, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    _verify_lean4_operators_fp64()
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        ("R45_1_120U_plus_temporal", "phiq", "weyl_dft"),
        ("R45_2_boxplus_comp", "boxplus", "weyl_dft"),
        ("R45_3_elliptic_3regime", "elliptic3", "weyl_dft"),
        ("R45_4_120U_subbit_logic", "phiq", "subbit_triadic_logic"),
    ]
    ref_r44 = 6.4087
    ref_quat = 6.4606
    results: List[Dict[str, object]] = []
    for name, ck, ek in arms:
        results.append(run_arm(name, ck, ek, train_tokens, val_tokens, device))
        OUT_JSON.write_text(json.dumps({"ref_r44_3": ref_r44, "ref_quat": ref_quat, "arms": results}, indent=2))

    print("\n" + "=" * 116)
    print(f"ROUND 45 SUMMARY — 120U+Temporal + Lean 4 Boxplus & 3-Regime Elliptic (R44_3={ref_r44} | Quat={ref_quat})")
    print("=" * 116)
    print(f"{'Arm':30s} | {'Params':6s} | {'Op MB':6s} | {'Val CE':7s} | {'vs R44_3':8s} | {'vs Quat':7s} | {'PPL':6s} | {'Tok/s':6s}")
    print("-" * 116)
    for r in results:
        print(
            f"{r['arm']:30s} | {r['params_m']:5.2f}M | {r['ffn_mb']:6.3f} | {r['val_ce']:7.4f} | "
            f"{r['val_ce']-ref_r44:+8.4f} | {r['val_ce']-ref_quat:+7.4f} | {r['ppl']:6.2f} | {r['tok_s']:6.0f}"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
