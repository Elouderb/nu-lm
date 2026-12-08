"""Round 29 — Controlled Ablation of All 5 New Mechanisms (Apples-to-Apples vs Round 27/28A Champions!).

Baselines on exact same `edu_35m_smollm2` (d=256, L=6, 400 steps = 819K tok, 0.64 MB FFN):
  - Ref R26 BitNet b1.58 (h=704)        : 6.5318 (686.6 PPL)
  - Ref R27 Quaternion 0.396 (h=2816)   : 6.4935 (660.8 PPL)  [KDA + Mamba-3]
  - Ref R28A Joint GDA + Quat (h=2816)  : 6.5107 (672.3 PPL)  [Joint GDA]

Part A — Language Modeling (5 isolated surgical arms on Quaternion 0.396-BPW h=2816):
  1. R29_1_pyramid_quat   : + MultiScaleInputPyramid (k=2,4,8) on tok_emb [vs 6.4935]
  2. R29_2_mres_csa_quat  : Alternating KDA + MultiResSlidingConvCSA (fine k=2,4 + coarse s=8,16) [vs 6.4935]
  3. R29_3_rog_prot_gda   : ROG Observer-Quotient Protected GDA [vs 6.5107]
  4. R29_4_rog_clock_gda  : ROG Defect-Driven Clock GDA         [vs 6.5107]
  5. R29_5_strip2_quat    : Fixed Paper-3 Second Strip M_q(1+softplus(|h|), b(u)) [vs 6.4935]

Part B — High-Interference Protected-Key Recall Probe (ZERO Softmax Attention):
  4 early anchor KV pairs -> 32 noisy distractor writes -> query the 4 early anchors!
  Compares: KDA vs Plain GDA vs ROG Protected-GDA vs ROG Defect-Clock-GDA.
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
from ron.gda import GDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer, Mamba3Mixer, build_rope_cache
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import (
    MultiResSlidingConvCSA,
    MultiScaleInputPyramid,
    ROGEnhancedGDAMixer,
    Strip2HyperopSwiGLUFFN,
)

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round29_rog_multiscale_summary.json")


class MiniBlockR29(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, mixer_kind: str, ffn_kind: str) -> None:
        super().__init__()
        self.d_model = d_model
        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
        elif mixer_kind == "kda_m3":
            self.mixer = KDAMixer(d_model, n_heads, chunk_size=16) if (layer_idx % 2 == 1) else Mamba3Mixer(d_model, n_heads, chunk_size=16)
        elif mixer_kind == "kda_mres_csa":
            self.mixer = KDAMixer(d_model, n_heads, chunk_size=16) if (layer_idx % 2 == 1) else MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=max(1, n_heads // 2), local_w=16, strides=(8, 16))
        elif mixer_kind == "rog_prot_gda":
            self.mixer = ROGEnhancedGDAMixer(d_model, n_heads, chunk_size=16, use_protection=True, use_defect_clock=False, shared_rot_plane=True)
        elif mixer_kind == "rog_clock_gda":
            self.mixer = ROGEnhancedGDAMixer(d_model, n_heads, chunk_size=16, use_protection=False, use_defect_clock=True, shared_rot_plane=True)
        else:
            raise ValueError(mixer_kind)

        if ffn_kind == "quat":
            self.ffn = QuaternionTernaryFFN(d_model, hidden_dim=2816, act="coord_silu")
        elif ffn_kind == "strip2_quat":
            self.ffn = Strip2HyperopSwiGLUFFN(d_model, hidden_dim=2816, ffn_kind="quat")
        else:
            raise ValueError(ffn_kind)

        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR29(nn.Module):
    def __init__(self, mixer_kind: str, ffn_kind: str, use_pyramid: bool = False, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.pyramid = MultiScaleInputPyramid(d_model, kernels=(2, 4, 8)) if use_pyramid else None
        self.blocks = nn.ModuleList([MiniBlockR29(d_model, n_heads, i, n_layers, mixer_kind, ffn_kind) for i in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._rope = None

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None):
        B, T = x.shape
        h = self.tok_emb(x)
        if self.pyramid is not None:
            h = self.pyramid(h)
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].dtype != h.dtype:
            cos, sin = build_rope_cache(T, self.d_model // self.n_heads, h.device, h.dtype)
            self._rope = (cos, sin)
        cos, sin = self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]
        for blk in self.blocks:
            h = blk(h, cos, sin)
        logits = self.lm_head(F.rms_norm(h, (self.d_model,)))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) if y is not None else None
        return logits, loss


@torch.no_grad()
def det_val_ce(model: MiniRONR29, val_tokens: np.ndarray, seq_len: int = 256, n_seqs: int = 128, device: torch.device = torch.device("cuda")) -> float:
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    for s in range(0, n_seqs, 8):
        e = min(s + 8, n_seqs)
        x = torch.from_numpy(np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(s, e)])).to(device)
        y = torch.from_numpy(np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(s, e)])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_toks += int(y.numel())
    return tot_loss / max(tot_toks, 1)


def run_lm_arm(name: str, mixer_kind: str, ffn_kind: str, use_pyramid: bool, train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    print(f"\n{'='*86}\n[LM ARM] {name} (mixer={mixer_kind}, ffn={ffn_kind}, pyramid={use_pyramid})\n{'='*86}", flush=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = MiniRONR29(mixer_kind, ffn_kind, use_pyramid=use_pyramid).to(device)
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
        loss_v = 0.0
        for _ in range(grad_accum):
            offs = rng.integers(0, hi_off, size=bs)
            x = torch.from_numpy(np.stack([train_tokens[o : o + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack([train_tokens[o + 1 : o + 1 + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                (loss / grad_accum).backward()
            loss_v += float(loss.item()) / grad_accum
            toks += bs * seq_len
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"  step {step:3d}/{steps} | train_ce={loss_v:.4f} | {toks/max(dt,1e-6):.0f} tok/s | {dt:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    val_ce = det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device)
    val_ppl = math.exp(min(val_ce, 20.0))
    print(f"  [DONE] Det32k Val CE={val_ce:.4f} (PPL={val_ppl:.2f}) | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s", flush=True)
    res = {"arm": name, "params_m": round(tot_p / 1e6, 2), "val_ce": round(val_ce, 4), "val_ppl": round(val_ppl, 2), "tok_s": round(toks / max(elapsed, 1e-6), 1), "elapsed_s": round(elapsed, 1)}
    del model, opt
    torch.cuda.empty_cache()
    return res


# Part B: High-Interference Protected-Key Recall Probe (4 early anchors -> 32 noisy writes -> recall 4 anchors!)
def sample_protected_recall_batch(bs: int, rng: np.random.Generator, n_anchors: int = 4, n_distract: int = 32):
    # Anchor keys: 0..3, Distractor keys: 4..19 (16 keys), Values: 20..35 (16 vals), SEP=36
    T = 2 * n_anchors + 2 * n_distract + 1 + n_anchors
    xs = np.zeros((bs, T), dtype=np.int64)
    ys = np.full((bs, T), -100, dtype=np.int64)
    for b in range(bs):
        anc_vals = rng.integers(0, 16, size=n_anchors)
        pos = 0
        for k in range(n_anchors):
            xs[b, pos] = k
            xs[b, pos + 1] = 20 + anc_vals[k]
            pos += 2
        # Bombard with 32 distractor KV writes on keys 4..19!
        for _ in range(n_distract):
            dk = int(rng.integers(4, 20))
            dv = int(rng.integers(0, 16))
            xs[b, pos] = dk
            xs[b, pos + 1] = 20 + dv
            pos += 2
        xs[b, pos] = 36
        pos += 1
        order = rng.permutation(n_anchors)
        for qi, ak in enumerate(order):
            xs[b, pos + qi] = ak
            ys[b, pos + qi] = anc_vals[ak]
    return xs, ys


class ProtectedRecallProbe(nn.Module):
    def __init__(self, mixer_kind: str, d_model: int = 64, n_layers: int = 2, n_heads: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(37, d_model)
        self.mixers = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for _ in range(n_layers):
            if mixer_kind == "kda":
                m = KDAMixer(d_model, n_heads, chunk_size=16)
            elif mixer_kind == "gda_plain":
                m = GDAMixer(d_model, n_heads, chunk_size=16, mode="joint", shared_rot_plane=False)
            elif mixer_kind == "gda_prot":
                m = ROGEnhancedGDAMixer(d_model, n_heads, chunk_size=16, use_protection=True, use_defect_clock=False)
            elif mixer_kind == "gda_clock":
                m = ROGEnhancedGDAMixer(d_model, n_heads, chunk_size=16, use_protection=False, use_defect_clock=True)
            else:
                raise ValueError(mixer_kind)
            self.mixers.append(m)
            self.ffns.append(nn.Sequential(nn.Linear(d_model, 128, bias=False), nn.SiLU(), nn.Linear(128, d_model, bias=False)))
        self.head = nn.Linear(d_model, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for m, f in zip(self.mixers, self.ffns):
            mo, _ = m(F.rms_norm(h, (self.d_model,)))
            h = h + mo
            h = h + f(F.rms_norm(h, (self.d_model,)))
        return self.head(F.rms_norm(h, (self.d_model,)))


def run_protected_recall_probe(device: torch.device) -> Dict[str, float]:
    print("\n" + "=" * 86 + "\n[PART B] High-Interference Protected-Key Recall (4 anchors -> 32 distractors -> recall)\n" + "=" * 86, flush=True)
    out: Dict[str, float] = {}
    for mk in ("kda", "gda_plain", "gda_prot", "gda_clock"):
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = ProtectedRecallProbe(mk, d_model=64, n_layers=2, n_heads=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        for _ in range(500):
            bx, by = sample_protected_recall_batch(64, rng)
            x, y = torch.from_numpy(bx).to(device), torch.from_numpy(by).to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x).reshape(-1, 16), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        ev_rng = np.random.default_rng(9999)
        with torch.no_grad():
            bx, by = sample_protected_recall_batch(512, ev_rng)
            x, y = torch.from_numpy(bx).to(device), torch.from_numpy(by).to(device)
            preds = model(x).argmax(dim=-1)
            mask = y != -100
            acc = float((preds[mask] == y[mask]).float().mean().item()) * 100.0
        out[mk] = round(acc, 1)
        print(f"  {mk:12s} | anchor recall acc = {acc:5.1f}%", flush=True)
        del model, opt
        torch.cuda.empty_cache()
    return out


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    # Already completed cleanly in first half of Round 29:
    lm_res = [
        {"arm": "R29_1_pyramid_quat", "params_m": 17.80, "val_ce": 6.5040, "val_ppl": 667.83, "tok_s": 4697.0, "elapsed_s": 174.4},
        {"arm": "R29_2_mres_csa_quat", "params_m": 17.41, "val_ce": 6.4907, "val_ppl": 658.97, "tok_s": 5133.0, "elapsed_s": 159.6},
    ]
    arms = [
        ("R29_3_rog_prot_gda", "rog_prot_gda", "quat", False),
        ("R29_4_rog_clock_gda", "rog_clock_gda", "quat", False),
        ("R29_5_strip2_quat", "kda_m3", "strip2_quat", False),
    ]
    lm_res.extend([run_lm_arm(n, mk, fk, pyr, train_tokens, val_tokens, device) for n, mk, fk, pyr in arms])
    prot_res = run_protected_recall_probe(device)

    print("\n" + "=" * 96)
    print("ROUND 29 SUMMARY (Refs: BitNet=6.5318 | Quat+KDA/M3=6.4935 | Quat+GDA=6.5107)")
    print("=" * 96)
    for r in lm_res:
        print(
            f"  {r['arm']:22s} | {r['params_m']:5.2f}M | CE={r['val_ce']:6.4f} "
            f"(vs Quat {r['val_ce']-6.4935:+7.4f} | vs GDA {r['val_ce']-6.5107:+7.4f}) | PPL={r['val_ppl']:6.2f}"
        )
    print("\nPart B — Protected-Key Recall Accuracy (%):")
    print("  " + " | ".join(f"{k}={v:.1f}%" for k, v in prot_res.items()))

    OUT_JSON.write_text(json.dumps({"lm": lm_res, "protected_recall": prot_res}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
