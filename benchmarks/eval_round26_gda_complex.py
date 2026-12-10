"""Round 26 — Fast Small-Scale Ablation of Geometric Ternary FFNs (A-E) & Geodesic Delta Attention (G-J).

Follows `docs/design/geometric_ternary_ffn_handoff.md` Section 9 directly on `edu_35m_smollm2`
(d=256, L=6, bookend Full-GQA on layers {0, 5}, recurrent mixers on layers {1, 2, 3, 4},
400 steps x 2,048 tok/step = 819K tokens, ~30s/arm -> ~5 min total on RTX 3070!):

  Part 1 — Geometric Ternary FFN Isolation (identical KDA+Mamba-3 mixers, STRICT ISO-MB FFN):
    A_ctrl_bitnet   : Unstructured BitNet b1.58 SwiGLU (h=704,  1.585 BPW) — Control
    B_cx_coord      : Complex Gaussian Ternary (h=1408, 0.792 BPW) + coord SiLU   — isolates weight structure
    C_cx_radial     : Complex Gaussian Ternary (h=1408, 0.792 BPW) + U(1) modSiLU — isolates radial activation
    C2_roots8_rad   : Complex 8th-roots + 0    (h=1408, 0.792 BPW) + U(1) modSiLU — tests uniform |z|=1
    C3_cx_phiq      : Complex Gaussian Ternary (h=1408, 0.792 BPW) + U(1) modPhiQ — Construction A on |z|>0
    D1_dual_rad     : Dual algebra (kappa=0)   (h=1408, 0.792 BPW) + radial modSiLU
    D2_hyp_rad      : Hyperbolic   (kappa=+1)  (h=1408, 0.792 BPW) + radial modSiLU
    E_learn_kappa   : Learned bounded kappa    (h=1408, 0.792 BPW) + radial modSiLU

  Part 2 — Geodesic Delta Attention & Combined Bridge (G, J, H):
    G_gda_bitnet    : Joint GDA ODE (Exp G)          + BitNet b1.58 (h=704) — isolates GDA vs KDA+Mamba-3
    J_split_bitnet  : Split Rot+Delta (Exp E)        + BitNet b1.58 (h=704) — isolates noncommutative BCH!
    H_gda_cx_rad    : Joint GDA ODE + Complex radial (h=1408, 0.792 BPW)    — combined attention + FFN!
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

from ron.complex_ffn import GeometricTernaryFFN
from ron.gda import GDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer, Mamba3Mixer, build_rope_cache
from ron.operators import TernaryBitNetLinear
from ron.residual_gates import PhiQHyperopResidual

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round26_gda_complex_summary.json")


class BitNetSwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = TernaryBitNetLinear(d_model, hidden_dim, max_visits=1)
        self.w_up = TernaryBitNetLinear(d_model, hidden_dim, max_visits=1)
        self.w_down = TernaryBitNetLinear(hidden_dim, d_model, max_visits=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MiniBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, mixer_kind: str, ffn_cfg: dict) -> None:
        super().__init__()
        self.d_model = d_model
        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
        elif mixer_kind == "kda_m3":
            self.mixer = KDAMixer(d_model, n_heads, chunk_size=16) if (layer_idx % 2 == 1) else Mamba3Mixer(d_model, n_heads, chunk_size=16)
        elif mixer_kind == "gda_split":
            self.mixer = GDAMixer(d_model, n_heads, chunk_size=16, mode="split", shared_rot_plane=True)
        elif mixer_kind == "gda_joint":
            self.mixer = GDAMixer(d_model, n_heads, chunk_size=16, mode="joint", shared_rot_plane=True)
        else:
            raise ValueError(mixer_kind)

        kind = ffn_cfg["kind"]
        if kind == "bitnet":
            self.ffn = BitNetSwiGLUFFN(d_model, hidden_dim=ffn_cfg["h"])
        elif kind == "geom":
            self.ffn = GeometricTernaryFFN(
                d_model,
                hidden_dim=ffn_cfg["h"],
                alphabet=ffn_cfg.get("alphabet", "gaussian"),
                kappa=ffn_cfg.get("kappa", -1.0),
                learn_kappa=ffn_cfg.get("learn_kappa", False),
                act=ffn_cfg.get("act", "mod_silu"),
            )
        else:
            raise ValueError(kind)

        depth_scale = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=depth_scale, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=depth_scale, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        h = self.ffn_res(h, f_out, visit_idx=0)
        return h


class MiniRON(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, mixer_kind: str, ffn_cfg: dict) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([MiniBlock(d_model, n_heads, i, n_layers, mixer_kind, ffn_cfg) for i in range(n_layers)])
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

    def kappa_summary(self) -> str:
        ks = []
        for blk in self.blocks:
            for mod in (blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
                if getattr(mod, "kappa_logit", None) is not None:
                    ks.append(torch.tanh(mod.kappa_logit.detach().float()))
        if not ks:
            return ""
        all_k = torch.cat(ks)
        return f"kappa mean={all_k.mean():.3f} std={all_k.std():.3f} [{all_k.min():.2f},{all_k.max():.2f}]"


@torch.no_grad()
def det_val_ce(model: MiniRON, val_tokens: np.ndarray, seq_len: int = 256, n_seqs: int = 128, device: torch.device = torch.device("cuda")) -> float:
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    bs = 8
    for s in range(0, n_seqs, bs):
        e = min(s + bs, n_seqs)
        xs = np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(s, e)])
        ys = np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(s, e)])
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_toks += int(y.numel())
    return tot_loss / max(tot_toks, 1)


def run_arm(
    name: str,
    mixer_kind: str,
    ffn_cfg: dict,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 400,
    bs: int = 4,
    grad_accum: int = 2,
    seq_len: int = 256,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*86}\n[ARM] {name} (mixer={mixer_kind}, ffn={ffn_cfg})\n{'='*86}", flush=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = MiniRON(vocab_size=49152, d_model=256, n_layers=6, n_heads=4, mixer_kind=mixer_kind, ffn_cfg=ffn_cfg).to(device)
    tot_p = sum(p.numel() for p in model.parameters())
    ffn_mb = model.ffn_deployed_mb()
    print(f"  Params: {tot_p/1e6:.2f}M | FFN deployed: {ffn_mb:.2f} MB", flush=True)

    tern, dec, nodec = [], [], []
    for n, p in model.named_parameters():
        if "B_ternary" in n:
            tern.append(p)
        elif p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n:
            dec.append(p)
        else:
            nodec.append(p)
    groups = [
        {"params": dec, "lr": lr, "weight_decay": 0.05, "lr_mult": 1.0},
        {"params": nodec, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": tern, "lr": lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)

    rng = np.random.default_rng(42)
    hi_off = len(train_tokens) - seq_len - 2
    t0 = time.perf_counter()
    toks = 0
    model.train()

    for step in range(1, steps + 1):
        if step <= 25:
            base_lr = lr * (step / 25.0)
        else:
            prog = (step - 25) / max(steps - 25, 1)
            base_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"]

        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            offs = rng.integers(0, hi_off, size=bs)
            x = torch.from_numpy(np.stack([train_tokens[o : o + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
            y = torch.from_numpy(np.stack([train_tokens[o + 1 : o + 1 + seq_len].astype(np.int64) for o in offs])).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                (loss / grad_accum).backward()
            loss_val += float(loss.item()) / grad_accum
            toks += bs * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"  step {step:3d}/{steps} | train_ce={loss_val:.4f} | {toks/max(dt,1e-6):.0f} tok/s | {dt:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    val_ce = det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=128, device=device)
    val_ppl = math.exp(min(val_ce, 20.0))
    ksum = model.kappa_summary()
    print(f"  [DONE] Det32k Val CE={val_ce:.4f} (PPL={val_ppl:.2f}) | FFN={ffn_mb:.2f} MB | {elapsed:.1f}s {ksum}", flush=True)

    res = {
        "arm": name,
        "mixer": mixer_kind,
        "ffn": ffn_cfg,
        "params_m": round(tot_p / 1e6, 2),
        "ffn_mb": round(ffn_mb, 2),
        "val_ce": round(val_ce, 4),
        "val_ppl": round(val_ppl, 2),
        "tok_s": round(toks / max(elapsed, 1e-6), 1),
        "elapsed_s": round(elapsed, 1),
        "kappa_summary": ksum,
    }
    del model, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        # Part 1: FFN Geometry Isolation (strict iso-MB: BitNet h=704 == Geometric h=1408!)
        ("A_ctrl_bitnet", "kda_m3", {"kind": "bitnet", "h": 704}),
        ("B_cx_coord", "kda_m3", {"kind": "geom", "h": 1408, "alphabet": "gaussian", "kappa": -1.0, "act": "coord_silu"}),
        ("C_cx_radial", "kda_m3", {"kind": "geom", "h": 1408, "alphabet": "gaussian", "kappa": -1.0, "act": "mod_silu"}),
        ("C2_roots8_rad", "kda_m3", {"kind": "geom", "h": 1408, "alphabet": "roots8", "kappa": -1.0, "act": "mod_silu"}),
        ("C3_cx_phiq", "kda_m3", {"kind": "geom", "h": 1408, "alphabet": "gaussian", "kappa": -1.0, "act": "mod_phiq"}),
        ("D1_dual_rad", "kda_m3", {"kind": "geom", "h": 1408, "alphabet": "gaussian", "kappa": 0.0, "act": "mod_silu"}),
        ("D2_hyp_rad", "kda_m3", {"kind": "geom", "h": 1408, "alphabet": "gaussian", "kappa": 1.0, "act": "mod_silu"}),
        ("E_learn_kappa", "kda_m3", {"kind": "geom", "h": 1408, "alphabet": "gaussian", "kappa": -0.5, "learn_kappa": True, "act": "mod_silu"}),
        # Part 2: Geodesic Delta Attention (G vs J split vs H combined)
        ("G_gda_bitnet", "gda_joint", {"kind": "bitnet", "h": 704}),
        ("J_split_bitnet", "gda_split", {"kind": "bitnet", "h": 704}),
        ("H_gda_cx_rad", "gda_joint", {"kind": "geom", "h": 1408, "alphabet": "gaussian", "kappa": -1.0, "act": "mod_silu"}),
    ]
    results: List[Dict[str, object]] = []
    for name, mk, fcfg in arms:
        results.append(run_arm(name, mk, fcfg, train_tokens, val_tokens, steps=400, device=device))

    base_ce = results[0]["val_ce"]
    print("\n" + "=" * 102)
    print("ROUND 26 SUMMARY — Geometric Ternary FFNs (A-E) & Geodesic Delta Attention (G, J, H) [d=256, L=6, ISO-MB]")
    print("=" * 102)
    print(f"{'Arm':16s} | {'Params':6s} | {'FFN MB':6s} | {'Val CE':7s} | {'Delta':7s} | {'PPL':6s} | {'Tok/s':6s} | {'Notes'}")
    print("-" * 102)
    for r in results:
        d = r["val_ce"] - base_ce
        print(
            f"{r['arm']:16s} | {r['params_m']:5.2f}M | {r['ffn_mb']:6.2f} | {r['val_ce']:7.4f} | "
            f"{d:+7.4f} | {r['val_ppl']:6.2f} | {r['tok_s']:6.0f} | {r['kappa_summary']}"
        )

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
