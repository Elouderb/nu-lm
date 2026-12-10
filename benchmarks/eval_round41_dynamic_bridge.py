"""Round 41 — Dynamic Bridged Composition Algebra Shootout (d=256, L=6, 400 steps, Exact 0.645 MB Iso-MB)!

Directly tests against Round 40's #1 `R40_3_hetero_4op_phiq_comp = 6.4246` (which tied our all-time d=256 record!):
  0. R41_0_ctrl_homo_4quat_phiq  : Exact 2x2 Control — 4x Quaternion + identical Phi_q composition (0.646 MB)
  1. R41_1_bridged_phiq_moo      : R40_3 4-algebra bank + per-head dynamic 8x8 bridge -> Phi_q composition
  2. R41_2_seq_bridge_pipeline   : Sequential bridged cascade (Weyl+DFT -> B1 -> Herm+PhiQ -> B2 -> SplitQuat -> B3 -> Quat)
  3. R41_3_dynamic_order_program : Full Dynamic Composition Algebra — 2-stage dynamic (Op1 -> Bridge -> Op2) program
                                   reusing the exact same 0.645 MB 4-algebra bank!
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

from ron.dynamic_bridge import (
    BRIDGE_NAMES,
    BridgedPhiQMoOFFN,
    DynamicAlgebraicProgramFFN,
    SequentialBridgePipelineFFN,
    build_canonical_bridges_8x8,
)
from ron.engram import EngramInjector, EngramTableStore
from ron.hetero_moe import HeteroAlgebraicMoOFFN
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.operators import OperatorBase
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round41_dynamic_bridge_summary.json")


def _verify_bridges_fp64() -> None:
    B = build_canonical_bridges_8x8(torch.float64)
    I8 = torch.eye(8, dtype=torch.float64)
    # 1. Every canonical bridge must be strictly orthogonal B^T B == I_8
    orth_err = max((B[k].T @ B[k] - I8).abs().max().item() for k in range(5))
    # 2. Cartan J^2 == -I_8
    j_err = (B[1] @ B[1] + I8).abs().max().item()
    # 3. Metaplectic DFT * DFT_inv == I_8
    dft_err = (B[2] @ B[3] - I8).abs().max().item()
    # 4. Wick W^2 == I_8
    w_err = (B[4] @ B[4] - I8).abs().max().item()
    assert orth_err < 1e-14 and j_err == 0.0 and dft_err < 1e-14 and w_err == 0.0
    print(f"[PASS] FP64 Bridge Gates: orth={orth_err:.2e} | J^2=-I:{j_err:.1e} | F*F_inv=I:{dft_err:.2e} | W^2=I:{w_err:.1e}", flush=True)


class MiniBlockR41(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, arm_kind: str) -> None:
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

        seed = 42 + layer_idx * 37
        bank = [("quat", 704), ("split_quat", 704), ("weyl_dft", 1408), ("hermitian_phiq", 704)]
        cascade = [("weyl_dft", 1408), ("hermitian_phiq", 704), ("split_quat", 704), ("quat", 704)]

        if arm_kind == "ctrl_homo_4quat_phiq":
            self.ffn: nn.Module = HeteroAlgebraicMoOFFN(
                d_model, [("quat", 704)] * 4, comp_mode="phiq", seed=seed
            )
        elif arm_kind == "bridged_phiq_moo":
            self.ffn = BridgedPhiQMoOFFN(d_model, bank, seed=seed)
        elif arm_kind == "seq_bridge_pipeline":
            self.ffn = SequentialBridgePipelineFFN(d_model, cascade, seed=seed)
        elif arm_kind == "dynamic_order_program":
            self.ffn = DynamicAlgebraicProgramFFN(d_model, bank, seed=seed)
        else:
            raise ValueError(arm_kind)

        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, engram_raw: torch.Tensor) -> torch.Tensor:
        h = h + self.engram_inj(h, engram_raw)
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR41(nn.Module):
    def __init__(self, arm_kind: str, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        self.blocks = nn.ModuleList([MiniBlockR41(d_model, n_heads, i, n_layers, arm_kind) for i in range(n_layers)])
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


def run_arm(name: str, arm_kind: str, train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    print(f"\n{'='*96}\n[ROUND 41] {name} | kind={arm_kind}\n{'='*96}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR41(arm_kind).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ffn_mb = model.ffn_deployed_mb()
    print(f"  Params: {n_params/1e6:.2f}M | FFN Deployed: {ffn_mb:.3f} MB", flush=True)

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
    val_ce = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=64, device=device), 4)
    ppl = round(math.exp(min(val_ce, 20.0)), 2)

    diag = {}
    if hasattr(model.blocks[3].ffn, "last_diag") and model.blocks[3].ffn.last_diag:
        diag = model.blocks[3].ffn.last_diag
        print(f"  [Layer-3 Diag] {diag}", flush=True)
    elif hasattr(model.blocks[3].ffn, "last_routing_diag") and model.blocks[3].ffn.last_routing_diag:
        diag = model.blocks[3].ffn.last_routing_diag
        print(f"  [Layer-3 Diag] {diag}", flush=True)

    print(
        f"  [DONE] {name}: Det32k CE={val_ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | "
        f"FFN={ffn_mb:.3f} MB | VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "kind": arm_kind,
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
    _verify_bridges_fp64()
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        ("R41_0_ctrl_homo_4quat_phiq", "ctrl_homo_4quat_phiq"),
        ("R41_1_bridged_phiq_moo", "bridged_phiq_moo"),
        ("R41_2_seq_bridge_pipeline", "seq_bridge_pipeline"),
        ("R41_3_dynamic_order_program", "dynamic_order_program"),
    ]
    ref_r40 = 6.4246
    ref_quat = 6.4606
    results: List[Dict[str, object]] = []
    for name, kind in arms:
        results.append(run_arm(name, kind, train_tokens, val_tokens, device))
        OUT_JSON.write_text(json.dumps({"ref_r40_3": ref_r40, "ref_quat": ref_quat, "arms": results}, indent=2))

    ref_ctrl = results[0]["val_ce"]
    print("\n" + "=" * 116)
    print(f"ROUND 41 SUMMARY — Dynamic Bridged Composition Algebra (R40_3={ref_r40} | Ctrl 4Quat+PhiQ={ref_ctrl:.4f} | Quat={ref_quat})")
    print("=" * 116)
    print(f"{'Arm':30s} | {'Params':6s} | {'FFN MB':6s} | {'Val CE':7s} | {'vs R40_3':8s} | {'vs Ctrl':7s} | {'PPL':6s} | {'Tok/s':6s}")
    print("-" * 116)
    for r in results:
        print(
            f"{r['arm']:30s} | {r['params_m']:5.2f}M | {r['ffn_mb']:6.3f} | {r['val_ce']:7.4f} | "
            f"{r['val_ce']-ref_r40:+8.4f} | {r['val_ce']-ref_ctrl:+7.4f} | {r['ppl']:6.2f} | {r['tok_s']:6.0f}"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
