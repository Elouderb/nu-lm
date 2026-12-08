"""Round 38A — Fast 6-Minute Compressed GQA & MultiResCSA Screen (d=256, L=6, 400 steps)!

Tests 4 compression-driven attention upgrades on our #1 `Weyl N=4, K=8` FFN (`ref = 6.4442`, 19.54M, 9,526 tok/s):
  1. R38A_1_weyl_proj_gqa   : 0.198-BPW Weyl N=4, K=8 q/k/v/o in GQA (80x smaller GQA weights!)
  2. R38A_2_weyl_mla_gqa    : Weyl-MLA GQA (single compressed KV latent -> 4x smaller KV cache + 0.198-BPW K/V up!)
  3. R38A_3_proto_traj_csa  : Prototype + Weyl-Trajectory coarse s=8,16 pyramid in MultiResCSA (video-comp analog!)
  4. R38A_4_weyl_proj_both  : 0.198-BPW Weyl N=4, K=8 q/k/v/o on BOTH GQA AND MultiResCSA!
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

from ron.compressed_attn import PrototypeTrajectoryCSA, WeylCompressedGQAMixer, WeylMLAGQAMixer
from ron.engram import EngramInjector, EngramTableStore
from ron.heisenberg import HeisenbergDualDomainFFN
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round38a_compressed_attn_summary.json")


class MiniBlockR38A(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, gqa_kind: str, csa_kind: str) -> None:
        super().__init__()
        self.d_model = d_model
        Hkv = max(1, n_heads // 2)
        self.engram_inj = EngramInjector(d_model, d_model, lean=True, gate_mode="scalar")

        if layer_idx == 0 or layer_idx == n_layers - 1:
            if gqa_kind == "vanilla":
                self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=Hkv)
            elif gqa_kind == "weyl_proj":
                self.mixer = WeylCompressedGQAMixer(d_model, n_heads, n_kv_heads=Hkv, N=4, K=8)
            elif gqa_kind == "weyl_mla":
                self.mixer = WeylMLAGQAMixer(d_model, n_heads, n_kv_heads=Hkv, kv_latent_dim=64, N=4, K=8)
            else:
                raise ValueError(gqa_kind)
        elif layer_idx % 2 == 1:
            self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
        else:
            if csa_kind == "vanilla":
                self.mixer = MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16))
            elif csa_kind == "proto_traj":
                self.mixer = PrototypeTrajectoryCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16), use_proto_coarse=True, weyl_projs=False)
            elif csa_kind == "weyl_proj":
                self.mixer = PrototypeTrajectoryCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16), use_proto_coarse=False, weyl_projs=True)
            else:
                raise ValueError(csa_kind)

        self.ffn = HeisenbergDualDomainFFN(d_model, hidden_dim=5632, op_kind="weyl", N=4, K=8, basis_mode="none", seed=42 + layer_idx * 17)
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, engram_raw: torch.Tensor) -> torch.Tensor:
        h = h + self.engram_inj(h, engram_raw)
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR38A(nn.Module):
    def __init__(self, gqa_kind: str, csa_kind: str, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        self.blocks = nn.ModuleList([MiniBlockR38A(d_model, n_heads, i, n_layers, gqa_kind, csa_kind) for i in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._rope = None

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


def _quick_cpu_causality_check() -> None:
    torch.manual_seed(0)
    B, T, D, H, Hkv = 2, 24, 64, 4, 2
    cos, sin = build_rope_cache(T, D // H, torch.device("cpu"), torch.float32)
    for label, mod in (
        ("WeylCompressedGQA", WeylCompressedGQAMixer(D, H, Hkv)),
        ("WeylMLAGQA", WeylMLAGQAMixer(D, H, Hkv, kv_latent_dim=16)),
        ("PrototypeTrajectoryCSA", PrototypeTrajectoryCSA(D, H, Hkv, local_w=8, strides=(4, 8), use_proto_coarse=True)),
        ("WeylCompressedCSA", PrototypeTrajectoryCSA(D, H, Hkv, local_w=8, strides=(4, 8), use_proto_coarse=False, weyl_projs=True)),
    ):
        x1 = torch.randn(B, T, D, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, T // 2 :] = torch.randn(B, T - T // 2, D)
        o1, _ = mod(x1, cos=cos, sin=sin)
        o2, _ = mod(x2, cos=cos, sin=sin)
        ce = (o1[:, : T // 2] - o2[:, : T // 2]).abs().max().item()
        assert ce < 1e-5, f"{label} causality failed: {ce}"
        o1.sum().backward()
        for n, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {label}.{n}"
        print(f"[PASS] {label:22s} causality={ce:.2e} & grads finite", flush=True)


def run_arm(name: str, gqa_kind: str, csa_kind: str, train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    print(f"\n{'='*92}\n[ARM] {name} | gqa={gqa_kind} | csa={csa_kind}\n{'='*92}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR38A(gqa_kind, csa_kind).to(device)
    n_params = sum(p.numel() for p in model.parameters())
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
    lr, steps, bs, seq_len = 1.5e-3, 400, 4, 512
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
    ce = det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=64, device=device)
    ppl = round(math.exp(min(ce, 20.0)), 2)

    extra: Dict[str, float] = {}
    if csa_kind == "proto_traj":
        csas = [b.mixer for b in model.blocks if isinstance(b.mixer, PrototypeTrajectoryCSA) and b.mixer.k_codec is not None]
        if csas:
            extra["k_recon_r2"] = round(float(np.mean([c.k_codec.last_recon_r2 for c in csas])), 4)
            extra["v_recon_r2"] = round(float(np.mean([c.v_codec.last_recon_r2 for c in csas])), 4)
            extra["res_gate"] = round(float(np.mean([torch.sigmoid(c.k_codec.res_gate).item() for c in csas])), 4)
            print(f"  [proto_traj diag] {extra}", flush=True)

    print(
        f"  [DONE] {name}: Det32k CE={ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | "
        f"VRAM={peak_mb:.0f} MB | {toks/elapsed:.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return {
        "arm": name,
        "params_m": round(n_params / 1e6, 2),
        "val_ce": round(ce, 4),
        "val_ppl": ppl,
        "tok_s": round(toks / elapsed, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
        **extra,
    }


def main() -> None:
    _quick_cpu_causality_check()
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        ("R38A_1_weyl_proj_gqa", "weyl_proj", "vanilla"),
        ("R38A_2_weyl_mla_gqa", "weyl_mla", "vanilla"),
        ("R38A_3_proto_traj_csa", "vanilla", "proto_traj"),
        ("R38A_4_weyl_proj_both", "weyl_proj", "weyl_proj"),
    ]
    results = [run_arm(n, g, c, train_tokens, val_tokens, device) for n, g, c in arms]

    ref = 6.4442  # R36_3_weyl_n4 (19.54M, 9,526 tok/s, BF16 GQA + BF16 MultiResCSA)
    print("\n" + "=" * 102)
    print(f"ROUND 38A SUMMARY — Compression-Driven GQA & MultiResCSA (ref BF16 attn + Weyl FFN = {ref})")
    print("=" * 102)
    print(f"{'Arm':24s} | {'Params':6s} | {'Val CE':7s} | {'vs Ref':7s} | {'PPL':6s} | {'Tok/s':6s} | {'VRAM':6s}")
    print("-" * 102)
    for r in results:
        print(
            f"{r['arm']:24s} | {r['params_m']:5.2f}M | {r['val_ce']:7.4f} | {r['val_ce']-ref:+7.4f} | "
            f"{r['val_ppl']:6.2f} | {r['tok_s']:6.0f} | {r['peak_vram_mb']:5.0f}M"
        )
    OUT_JSON.write_text(json.dumps({"ref_weyl_n4": ref, "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
