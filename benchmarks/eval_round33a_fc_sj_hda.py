"""Round 33A — Controlled Experiment Matrix for Hyperoperation-Integrated KDA/GDA (FC-GDA, SJ-GDA, HDA-A/B).

Strict apples-to-apples `d=256, L=6, 400 steps = 819K tok` on `edu_35m_smollm2` with fixed:
  - Quaternion 0.396-BPW FFN (`h=2816`, `coord_silu`, 0.64 MB FFN)
  - Bookend GQA (layers 0, 5) + MultiResSlidingConvCSA (layers 2, 4) + Candidate Recurrent Mixer (layers 1, 3)
  - Lean EngramTableStore (table_size=16384, scalar gate) + Fused Triton PhiQHyperopResidual

Tests ALL Section 7 arms + short-conv control + eval-time gate interventions on learned SJ-GDA!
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

from ron.complex_ffn import QuaternionTernaryFFN
from ron.engram import EngramInjector, EngramTableStore
from ron.fc_gda import HyperGDAMixer
from ron.gda import GDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round33a_fc_sj_hda_summary.json")


def _make_recurrent_mixer(kind: str, d_model: int, n_heads: int, layer_idx: int) -> nn.Module:
    if kind == "kda_ctrl":
        return KDAMixer(d_model, n_heads, chunk_size=16)
    if kind == "gda_orig":
        return GDAMixer(d_model, n_heads, chunk_size=16, mode="joint", shared_rot_plane=True)
    if kind == "gda_conv":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="fc_gda",
            use_short_conv=True, channel_decay=False, rho_mode="fixed_1", lam_mode="fixed_1", q_mode="fixed_1",
        )
    if kind == "alt_kda_gda":
        if layer_idx == 1:
            return KDAMixer(d_model, n_heads, chunk_size=16)
        return GDAMixer(d_model, n_heads, chunk_size=16, mode="joint", shared_rot_plane=True)
    if kind == "fcgda_ch_fixrot":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="fc_gda",
            use_short_conv=True, channel_decay=True, rho_mode="fixed_1", lam_mode="fixed_1", q_mode="fixed_1",
        )
    if kind == "fcgda_learn_rho":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="fc_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="fixed_1", q_mode="fixed_1",
        )
    if kind == "fcgda_learn_rholam":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="fc_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="learned_head", q_mode="fixed_1",
        )
    if kind == "sjgda_split_q0":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="sj_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="fixed_1", q_mode="fixed_0",
        )
    if kind == "sjgda_mid_q05":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="sj_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="fixed_half", q_mode="fixed_half",
        )
    if kind == "sjgda_learn_q":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="sj_gda",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="learned_head", q_mode="learned_head",
        )
    if kind == "hda_a_learn_kap":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="hda_a",
            use_short_conv=True, channel_decay=True, rho_mode="fixed_1", lam_mode="fixed_1", q_mode="fixed_1",
            kappa_mode="learned_head",
        )
    if kind == "hda_b_spectral":
        return HyperGDAMixer(
            d_model, n_heads, chunk_size=16, variant="hda_b",
            use_short_conv=True, channel_decay=True, rho_mode="learned_head", lam_mode="fixed_1",
            kappa_mode="learned_head",
        )
    raise ValueError(f"Unknown mixer kind: {kind!r}")


class MiniBlockR33(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, mixer_kind: str) -> None:
        super().__init__()
        self.d_model = d_model
        self.engram_inj = EngramInjector(d_model, d_model, lean=True, gate_mode="scalar")
        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
        elif layer_idx % 2 == 1:
            self.mixer = _make_recurrent_mixer(mixer_kind, d_model, n_heads, layer_idx)
        else:
            self.mixer = MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=max(1, n_heads // 2), local_w=16, strides=(8, 16))
        self.ffn = QuaternionTernaryFFN(d_model, hidden_dim=2816, act="coord_silu")
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        engram_raw: torch.Tensor,
        override_q: Optional[float] = None,
        override_rho: Optional[float] = None,
    ) -> torch.Tensor:
        h = h + self.engram_inj(h, engram_raw)
        norm1 = F.rms_norm(h, (self.d_model,))
        if isinstance(self.mixer, HyperGDAMixer) and (override_q is not None or override_rho is not None):
            m_out, _ = self.mixer(norm1, cos=cos, sin=sin, override_q=override_q, override_rho=override_rho)
        else:
            m_out, _ = self.mixer(norm1, cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR33(nn.Module):
    def __init__(self, mixer_kind: str, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        self.blocks = nn.ModuleList([MiniBlockR33(d_model, n_heads, i, n_layers, mixer_kind) for i in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._rope = None

    def forward(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        override_q: Optional[float] = None,
        override_rho: Optional[float] = None,
    ):
        B, T = x.shape
        h = self.tok_emb(x)
        engram_raw = self.engram_proj(self.engram_store(x))
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].dtype != h.dtype:
            cos, sin = build_rope_cache(T, self.d_model // self.n_heads, h.device, h.dtype)
            self._rope = (cos, sin)
        cos, sin = self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]
        for blk in self.blocks:
            h = blk(h, cos, sin, engram_raw, override_q=override_q, override_rho=override_rho)
        logits = self.lm_head(F.rms_norm(h, (self.d_model,)))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) if y is not None else None
        return logits, loss


@torch.no_grad()
def det_val_ce(
    model: MiniRONR33,
    val_tokens: np.ndarray,
    seq_len: int = 512,
    n_seqs: int = 64,
    device: torch.device = torch.device("cuda"),
    override_q: Optional[float] = None,
    override_rho: Optional[float] = None,
) -> float:
    model.eval()
    total_loss, total_toks = 0.0, 0
    for start in range(0, n_seqs, 4):
        end = min(start + 4, n_seqs)
        x = torch.from_numpy(np.stack([val_tokens[i * seq_len : (i + 1) * seq_len].astype(np.int64) for i in range(start, end)])).to(device)
        y = torch.from_numpy(np.stack([val_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1].astype(np.int64) for i in range(start, end)])).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, override_q=override_q, override_rho=override_rho)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    return total_loss / max(total_toks, 1)


def run_arm(
    name: str,
    mixer_kind: str,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 400,
    bs: int = 4,
    seq_len: int = 512,
    lr: float = 1.5e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*90}\n[ARM] {name} (mixer_kind={mixer_kind})\n{'='*90}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR33(mixer_kind).to(device)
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

    # Collect Section 7 gate & state diagnostics
    diag: Dict[str, float] = {}
    hg_mixers = [b.mixer for b in model.blocks if isinstance(b.mixer, HyperGDAMixer)]
    if hg_mixers and hg_mixers[0].last_stats:
        for k in hg_mixers[0].last_stats:
            diag[k] = round(float(np.mean([m.last_stats[k] for m in hg_mixers])), 4)
        print(f"  [diag] {diag}", flush=True)

    # Eval-time interventions on learned SJ-GDA (Section 4 & 7: verify learned gates are load-bearing!)
    interventions: Dict[str, float] = {}
    if mixer_kind == "sjgda_learn_q":
        interventions["force_q0"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=64, device=device, override_q=0.0), 4)
        interventions["force_q1"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=64, device=device, override_q=1.0), 4)
        interventions["force_rho0"] = round(det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=64, device=device, override_rho=0.0), 4)
        print(f"  [interventions] base={ce:.4f} | {interventions}", flush=True)

    print(
        f"  [DONE] {name}: Det32k CE={ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | "
        f"Peak VRAM={peak_mb:.0f} MB | {toks/elapsed:.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return {
        "arm": name,
        "mixer_kind": mixer_kind,
        "params_m": round(n_params / 1e6, 2),
        "val_ce": round(ce, 4),
        "val_ppl": ppl,
        "tok_s": round(toks / elapsed, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "diag": diag,
        "interventions": interventions,
    }


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        ("A_kda_ctrl", "kda_ctrl"),
        ("B_gda_orig", "gda_orig"),
        ("B2_gda_conv", "gda_conv"),
        ("C_alt_kda_gda", "alt_kda_gda"),
        ("D_fcgda_ch_fixrot", "fcgda_ch_fixrot"),
        ("E_fcgda_learn_rho", "fcgda_learn_rho"),
        ("F_fcgda_learn_rholam", "fcgda_learn_rholam"),
        ("G_sjgda_split_q0", "sjgda_split_q0"),
        ("H_sjgda_mid_q05", "sjgda_mid_q05"),
        ("I_sjgda_learn_q", "sjgda_learn_q"),
        ("J_hda_a_learn_kap", "hda_a_learn_kap"),
        ("K_hda_b_spectral", "hda_b_spectral"),
    ]
    results = [run_arm(n, k, train_tokens, val_tokens, device=device) for n, k in arms]

    ref_a = results[0]["val_ce"]
    ref_c = results[3]["val_ce"]
    print("\n" + "=" * 110)
    print(f"ROUND 33A SUMMARY — Hyperoperation KDA/GDA Matrix (ref KDA={ref_a:.4f}, Alt KDA/GDA={ref_c:.4f})")
    print("=" * 110)
    print(f"{'Arm':22s} | {'Params':6s} | {'Val CE':7s} | {'vs KDA':7s} | {'vs Alt':7s} | {'PPL':6s} | {'Tok/s':6s} | {'VRAM':6s}")
    print("-" * 110)
    for r in results:
        print(
            f"{r['arm']:22s} | {r['params_m']:5.2f}M | {r['val_ce']:7.4f} | {r['val_ce']-ref_a:+7.4f} | "
            f"{r['val_ce']-ref_c:+7.4f} | {r['val_ppl']:6.2f} | {r['tok_s']:6.0f} | {r['peak_vram_mb']:5.0f}M"
        )

    OUT_JSON.write_text(json.dumps({"arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
