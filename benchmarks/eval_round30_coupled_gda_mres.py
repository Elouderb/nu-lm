"""Round 30 — Sneak-Peek Coupled GDA -> Multi-Resolution Sliding-Conv CSA Shootout!

Tests our verified `CoupledGDAMultiResCSAMixer` (GDA sneak-peek -> Multi-Res Sliding-Conv CSA
+ Local-12 Construction A Phi_q Combiner) directly against our current flagship coupled mixers
(`CoupledKDA-DSA` + `CoupledMamba3-CSA`) on `edu_35m_smollm2` (d=256, L=6, 400 steps = 819K tok,
all on our winning Quaternion 0.396-BPW FFN h=2816 [0.64 MB]):

  0. R30_0_flagship_ctrl   : CoupledKDA-DSA (odd) + CoupledMamba3-CSA (even)  [exact current flagship!]
  1. R30_1_kda_gdamres     : Plain KDA (odd)      + CoupledGDA-MultiResCSA (even)
  2. R30_2_all_gdamres     : Pure CoupledGDA-MultiResCSA on ALL interior layers {1, 2, 3, 4}
  3. R30_3_kdadsa_gdamres  : CoupledKDA-DSA (odd) + CoupledGDA-MultiResCSA (even) [upgraded flagship!]
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ron.complex_ffn import QuaternionTernaryFFN
from ron.mixers import (
    CausalSDPAMixer,
    CoupledKDADSAMixer,
    CoupledMamba3CSAMixer,
    DSAMixer,
    KDAMixer,
    build_rope_cache,
)
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import CoupledGDAMultiResCSAMixer

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round30_coupled_gda_mres_summary.json")


class MiniBlockR30(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, topo: str) -> None:
        super().__init__()
        self.d_model = d_model
        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
        elif topo == "flagship_ctrl":
            if layer_idx % 2 == 1:
                self.mixer = CoupledKDADSAMixer(d_model, n_heads, chunk_size=16, local_window=12, combiner_phiq=True)
            else:
                self.mixer = CoupledMamba3CSAMixer(d_model, n_heads, chunk_size=16, csa_block_size=16, csa_top_k=4, local_window=12, combiner_phiq=True)
        elif topo == "kda_gdamres":
            if layer_idx % 2 == 1:
                self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
            else:
                self.mixer = CoupledGDAMultiResCSAMixer(d_model, n_heads, chunk_size=16, local_w=16, strides=(8, 16), local_window=12, combiner_phiq=True)
        elif topo == "all_gdamres":
            self.mixer = CoupledGDAMultiResCSAMixer(d_model, n_heads, chunk_size=16, local_w=16, strides=(8, 16), local_window=12, combiner_phiq=True)
        elif topo == "kdadsa_gdamres":
            if layer_idx % 2 == 1:
                self.mixer = CoupledKDADSAMixer(d_model, n_heads, chunk_size=16, local_window=12, combiner_phiq=True)
            else:
                self.mixer = CoupledGDAMultiResCSAMixer(d_model, n_heads, chunk_size=16, local_w=16, strides=(8, 16), local_window=12, combiner_phiq=True)
        else:
            raise ValueError(topo)

        self.ffn = QuaternionTernaryFFN(d_model, hidden_dim=2816, act="coord_silu")
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR30(nn.Module):
    def __init__(self, topo: str, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([MiniBlockR30(d_model, n_heads, i, n_layers, topo) for i in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._rope = None

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None):
        B, T = x.shape
        h = self.tok_emb(x)
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].dtype != h.dtype:
            cos, sin = build_rope_cache(T, self.d_model // self.n_heads, h.device, h.dtype)
            self._rope = (cos, sin)
        cos, sin = self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]
        for blk in self.blocks:
            h = blk(h, cos, sin)
        logits = self.lm_head(F.rms_norm(h, (self.d_model,)))
        if y is None:
            return logits, None, None
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        aux = ce.new_zeros(())
        for m in self.modules():
            if isinstance(m, DSAMixer) and m.last_aux_loss is not None:
                aux = aux + m.last_aux_loss
        return logits, ce + aux, ce


@torch.no_grad()
def det_val_ce(model: MiniRONR30, val_tokens: np.ndarray, seq_len: int = 256, n_seqs: int = 128, device: torch.device = torch.device("cuda")) -> float:
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    for s in range(0, n_seqs, 8):
        e = min(s + 8, n_seqs)
        x = torch.from_numpy(np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(s, e)])).to(device)
        y = torch.from_numpy(np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(s, e)])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_toks += int(y.numel())
    return tot_loss / max(tot_toks, 1)


def run_arm(name: str, topo: str, train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    print(f"\n{'='*86}\n[ARM] {name} (topo={topo}, FFN=Quaternion 0.396-BPW h=2816)\n{'='*86}", flush=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = MiniRONR30(topo).to(device)
    tot_p = sum(p.numel() for p in model.parameters())
    print(f"  Params: {tot_p/1e6:.2f}M", flush=True)

    lr = 1e-3
    tern, dec, nodec = [], [], []
    for n, p in model.named_parameters():
        if "B_ternary" in n:
            tern.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": dec, "lr": lr, "weight_decay": 0.05, "lr_mult": 1.0},
            {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    steps, bs, grad_accum, seq_len = 400, 4, 2, 256
    rng = np.random.default_rng(42)
    hi_off = len(train_tokens) - seq_len - 2
    t0 = time.perf_counter()
    toks = 0
    model.train()

    for step in range(1, steps + 1):
        base_lr = lr * (step / 25.0) if step <= 25 else lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 25) / (steps - 25))))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]
        opt.zero_grad(set_to_none=True)
        ce_v = 0.0
        for _ in range(grad_accum):
            offs = rng.integers(0, hi_off, size=bs)
            x = torch.from_numpy(np.stack([train_tokens[o : o + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack([train_tokens[o + 1 : o + 1 + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, ce = model(x, y)
                (loss / grad_accum).backward()
            ce_v += float(ce.item()) / grad_accum
            toks += bs * seq_len
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"  step {step:3d}/{steps} | train_ce={ce_v:.4f} | {toks/max(dt,1e-6):.0f} tok/s | {dt:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    val_ce = det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device)
    val_ppl = math.exp(min(val_ce, 20.0))
    print(f"  [DONE] Det32k Val CE={val_ce:.4f} (PPL={val_ppl:.2f}) | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s", flush=True)
    res = {"arm": name, "topo": topo, "params_m": round(tot_p / 1e6, 2), "val_ce": round(val_ce, 4), "val_ppl": round(val_ppl, 2), "tok_s": round(toks / max(elapsed, 1e-6), 1), "elapsed_s": round(elapsed, 1)}
    del model, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        ("R30_0_flagship_ctrl", "flagship_ctrl"),
        ("R30_1_kda_gdamres", "kda_gdamres"),
        ("R30_2_all_gdamres", "all_gdamres"),
        ("R30_3_kdadsa_gdamres", "kdadsa_gdamres"),
    ]
    results: List[Dict[str, object]] = [run_arm(n, t, train_tokens, val_tokens, device) for n, t in arms]

    ctrl_ce = results[0]["val_ce"]
    print("\n" + "=" * 98)
    print("ROUND 30 SUMMARY — Coupled GDA -> Multi-Res Sliding-Conv CSA (vs R26 BitNet=6.5318 | R29 #1=6.4907)")
    print("=" * 98)
    print(f"{'Arm':22s} | {'Params':6s} | {'Val CE':7s} | {'vs Ctrl':7s} | {'vs BitNet':9s} | {'PPL':6s} | {'Tok/s':6s}")
    print("-" * 98)
    for r in results:
        print(
            f"{r['arm']:22s} | {r['params_m']:5.2f}M | {r['val_ce']:7.4f} | "
            f"{r['val_ce']-ctrl_ce:+7.4f} | {r['val_ce']-6.5318:+9.4f} | {r['val_ppl']:6.2f} | {r['tok_s']:6.0f}"
        )

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
