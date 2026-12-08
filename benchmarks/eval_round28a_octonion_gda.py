"""Round 28A — Completing Hurwitz's Division-Algebra Ladder (O: 0.198 BPW), Champion GDA+Quat Combo,
and 1,500-Step S_4 Non-Abelian Permutation State-Tracking Probe!

Apples-to-apples with Round 26 & 27 (`edu_35m_smollm2`, d=256, L=6, 400 steps = 819K tok):
  Ref R26 A_ctrl_bitnet  : R (1.585 BPW, h=704,  0.63 MB) -> 6.5318 (686.6 PPL)
  Ref R26 B_cx_coord     : C (0.792 BPW, h=1408, 0.64 MB) -> 6.5193 (678.1 PPL)
  Ref R26 G_gda_bitnet   : Joint GDA + BitNet    0.63 MB  -> 6.5205 (678.9 PPL)
  Ref R27 R27_5_quat_iso : H (0.396 BPW, h=2816, 0.64 MB) -> 6.4935 (660.8 PPL)

Part 1 — LM Arms:
  1. R28_1_oct_qtrmb    : O (0.198 BPW, h=1408, 0.16 MB — 4x smaller FFN than BitNet!)
  2. R28_2_oct_halfmb   : O (0.198 BPW, h=2816, 0.32 MB — 2x smaller FFN than BitNet!)
  3. R28_3_oct_isomb    : O (0.198 BPW, h=5632, 0.64 MB — 8x width at exact ISO-MB!)
  4. R28_4_gda_quat_hlf : Joint GDA + H (0.396 BPW, h=1408, 0.32 MB — Half-MB Champion!)
  5. R28_5_gda_quat_iso : Joint GDA + H (0.396 BPW, h=2816, 0.64 MB — Full Iso-MB Champion!)

Part 2 — 1,500-Step S_4 Non-Abelian Permutation Composition (seq_len=12, 2L d=128 pure recurrent):
  kda vs mamba3 vs gda_split (Exp E) vs gda_joint (Exp G)
"""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ron.complex_ffn import OctonionTernaryFFN, QuaternionTernaryFFN
from ron.gda import GDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer, Mamba3Mixer, build_rope_cache
from ron.residual_gates import PhiQHyperopResidual

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round28a_octonion_gda_summary.json")


class MiniBlockR28(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, mixer_kind: str, ffn_cfg: dict) -> None:
        super().__init__()
        self.d_model = d_model
        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
        elif mixer_kind == "gda_joint":
            self.mixer = GDAMixer(d_model, n_heads, chunk_size=16, mode="joint", shared_rot_plane=True)
        else:
            self.mixer = KDAMixer(d_model, n_heads, chunk_size=16) if (layer_idx % 2 == 1) else Mamba3Mixer(d_model, n_heads, chunk_size=16)

        if ffn_cfg["kind"] == "quat":
            self.ffn = QuaternionTernaryFFN(d_model, hidden_dim=ffn_cfg["h"], act="coord_silu")
        elif ffn_cfg["kind"] == "oct":
            self.ffn = OctonionTernaryFFN(d_model, hidden_dim=ffn_cfg["h"])
        else:
            raise ValueError(ffn_cfg)

        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR28(nn.Module):
    def __init__(self, mixer_kind: str, ffn_cfg: dict, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([MiniBlockR28(d_model, n_heads, i, n_layers, mixer_kind, ffn_cfg) for i in range(n_layers)])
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
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) if y is not None else None
        return logits, loss

    def ffn_deployed_mb(self) -> float:
        bits = 0.0
        for blk in self.blocks:
            for mod in (blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
                bits += mod.deployed_bits(scale_bits=16)["total_bits"]
        return bits / (8.0 * 1024 * 1024)


@torch.no_grad()
def det_val_ce(model: MiniRONR28, val_tokens: np.ndarray, seq_len: int = 256, n_seqs: int = 128, device: torch.device = torch.device("cuda")) -> float:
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


def run_lm_arm(name: str, mixer_kind: str, ffn_cfg: dict, train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    print(f"\n{'='*86}\n[LM ARM] {name} (mixer={mixer_kind}, ffn={ffn_cfg})\n{'='*86}", flush=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = MiniRONR28(mixer_kind, ffn_cfg).to(device)
    tot_p = sum(p.numel() for p in model.parameters())
    ffn_mb = model.ffn_deployed_mb()
    print(f"  Params: {tot_p/1e6:.2f}M | FFN deployed: {ffn_mb:.2f} MB", flush=True)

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
    print(f"  [DONE] Det32k Val CE={val_ce:.4f} (PPL={val_ppl:.2f}) | FFN={ffn_mb:.2f} MB | {elapsed:.1f}s", flush=True)
    res = {"arm": name, "mixer": mixer_kind, "params_m": round(tot_p / 1e6, 2), "ffn_mb": round(ffn_mb, 2), "val_ce": round(val_ce, 4), "val_ppl": round(val_ppl, 2), "tok_s": round(toks / max(elapsed, 1e-6), 1), "elapsed_s": round(elapsed, 1)}
    del model, opt
    torch.cuda.empty_cache()
    return res


def _make_s4_table():
    perms = list(itertools.permutations(range(4)))
    p2i = {p: i for i, p in enumerate(perms)}
    mul = np.zeros((24, 24), dtype=np.int64)
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            mul[i, j] = p2i[tuple(a[b[k]] for k in range(4))]
    return mul


S4_MUL = _make_s4_table()


def sample_s4_batch(bs: int, seq_len: int, rng: np.random.Generator):
    xs = rng.integers(0, 24, size=(bs, seq_len), dtype=np.int64)
    ys = np.zeros_like(xs)
    state = np.zeros(bs, dtype=np.int64)
    for t in range(seq_len):
        state = S4_MUL[state, xs[:, t]]
        ys[:, t] = state
    return xs, ys


class PureRecurrentS4(nn.Module):
    def __init__(self, mixer_kind: str, d_model: int = 128, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(24, d_model)
        self.mixers = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for _ in range(n_layers):
            if mixer_kind == "kda":
                m = KDAMixer(d_model, n_heads, chunk_size=12)
            elif mixer_kind == "mamba3":
                m = Mamba3Mixer(d_model, n_heads, chunk_size=12)
            elif mixer_kind == "gda_split":
                m = GDAMixer(d_model, n_heads, chunk_size=12, mode="split", shared_rot_plane=False)
            elif mixer_kind == "gda_joint":
                m = GDAMixer(d_model, n_heads, chunk_size=12, mode="joint", shared_rot_plane=False)
            else:
                raise ValueError(mixer_kind)
            self.mixers.append(m)
            self.ffns.append(nn.Sequential(nn.Linear(d_model, 256, bias=False), nn.SiLU(), nn.Linear(256, d_model, bias=False)))
        self.head = nn.Linear(d_model, 24, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for m, f in zip(self.mixers, self.ffns):
            mo, _ = m(F.rms_norm(h, (self.d_model,)))
            h = h + mo
            h = h + f(F.rms_norm(h, (self.d_model,)))
        return self.head(F.rms_norm(h, (self.d_model,)))


def run_s4_probe(device: torch.device) -> Dict[str, Dict[str, float]]:
    print("\n" + "=" * 86 + "\n[PART 2] 1,500-Step Non-Abelian S_4 Permutation Composition (L=12, 2L d=128)\n" + "=" * 86, flush=True)
    out: Dict[str, Dict[str, float]] = {}
    for mk in ("kda", "mamba3", "gda_split", "gda_joint"):
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = PureRecurrentS4(mk, d_model=128, n_layers=2, n_heads=4).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        for step in range(1, 1501):
            bx, by = sample_s4_batch(64, 12, rng)
            x, y = torch.from_numpy(bx).to(device), torch.from_numpy(by).to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x).reshape(-1, 24), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        ev_rng = np.random.default_rng(9999)
        with torch.no_grad():
            bx, by = sample_s4_batch(512, 12, ev_rng)
            x, y = torch.from_numpy(bx).to(device), torch.from_numpy(by).to(device)
            preds = model(x).argmax(dim=-1)
            acc_all = float((preds == y).float().mean().item()) * 100.0
            acc_last = float((preds[:, -1] == y[:, -1]).float().mean().item()) * 100.0
        dt = time.perf_counter() - t0
        out[mk] = {"all_acc": round(acc_all, 1), "step12_acc": round(acc_last, 1), "sec": round(dt, 1)}
        print(f"  {mk:10s} | all-pos acc={acc_all:5.1f}% | step-12 acc={acc_last:5.1f}% | {dt:.1f}s", flush=True)
        del model, opt
        torch.cuda.empty_cache()
    return out


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        ("R28_1_oct_qtrmb", "kda_m3", {"kind": "oct", "h": 1408}),
        ("R28_2_oct_halfmb", "kda_m3", {"kind": "oct", "h": 2816}),
        ("R28_3_oct_isomb", "kda_m3", {"kind": "oct", "h": 5632}),
        ("R28_4_gda_quat_hlf", "gda_joint", {"kind": "quat", "h": 1408}),
        ("R28_5_gda_quat_iso", "gda_joint", {"kind": "quat", "h": 2816}),
    ]
    lm_res = [run_lm_arm(n, mk, cfg, train_tokens, val_tokens, device) for n, mk, cfg in arms]
    s4_res = run_s4_probe(device)

    print("\n" + "=" * 96)
    print("ROUND 28A SUMMARY (Refs: BitNet=6.5318 [0.63M] | Complex=6.5193 | GDA+Bit=6.5205 | Quat=6.4935)")
    print("=" * 96)
    for r in lm_res:
        print(
            f"  {r['arm']:20s} | {r['params_m']:5.2f}M | FFN={r['ffn_mb']:4.2f} MB | "
            f"CE={r['val_ce']:6.4f} (vs BitNet {r['val_ce']-6.5318:+7.4f}) | PPL={r['val_ppl']:6.2f} | {r['tok_s']:5.0f} tok/s"
        )
    print("\nPart 2 — 1,500-Step S_4 Non-Abelian Permutation Composition (L=12):")
    for mk, d in s4_res.items():
        print(f"  {mk:10s} -> all={d['all_acc']:5.1f}% | step-12={d['step12_acc']:5.1f}%")

    OUT_JSON.write_text(json.dumps({"lm": lm_res, "s4": s4_res}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
