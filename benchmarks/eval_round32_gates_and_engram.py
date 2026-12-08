"""Round 32 — Two-Part Fast Ablation (d=256, L=6, 400 steps = 819K tok, Quat 0.396-BPW h=2816):

Part A — Signed Geometric SwiGLU & Learned Symmetry Breaking (No Engram, apples-to-apples vs R29_2 = 6.4907):
  1. R32A_1_signed_geom     : Exact right-SU(2)-equivariant Signed Inner-Product SwiGLU: SiLU(|u| cos(theta)) * h
  2. R32A_2_hamilton_swiglu : Exact right-SU(2)-equivariant Full-DOF Hamilton SwiGLU: SiLU(u * conj(h) / |h|) * h
  3. R32A_3_sym_break       : Learned per-quaternion symmetry breaking: (1-lam)*hamilton + lam*coord (logs learned lam!)

Part B — Geometric & Multi-Resolution Engram Upgrades (with shared EngramTableStore + lean EngramInjector):
  1. R32B_0_engram_ctrl        : Baseline lean scalar sigmoid Engram on KDA + MultiResSlidingConvCSA
  2. R32B_1_engram_quat_signed : Per-Quaternion Signed Gate (D/4=64 gates instead of 1 global scalar!)
  3. R32B_2_engram_quat_ham    : Context-Rotated Hamilton-Product Engram (tanh(h * conj(k) / |h||k|) * v)
  4. R32B_3_engram_mres_csa    : Per-Quaternion Signed Engram + k=2,4 Multi-Conv + Engram-Enriched CSA K/V
  5. R32B_4_engram_gda_ctrl    : Baseline lean scalar Engram on GDA + MultiResSlidingConvCSA
  6. R32B_5_engram_gda_clock   : Engram-Anchored ROG Reconciliation-Defect Clock in GDA + MultiResSlidingConvCSA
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
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA, ROGEnhancedGDAMixer

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round32_gates_and_engram_summary.json")


class MiniBlockR32(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        n_layers: int,
        mixer_kind: str,
        ffn_act: str,
        use_engram: bool = False,
        engram_gate: str = "scalar",
        engram_multi_conv: bool = False,
        csa_engram_kv: bool = False,
        gda_engram_clock: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.engram_inj = (
            EngramInjector(
                d_model, d_model, lean=True, gate_mode=engram_gate, multi_conv=engram_multi_conv
            )
            if use_engram
            else None
        )

        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
            self.mixer_takes_engram = False
        elif layer_idx % 2 == 1:
            if mixer_kind == "kda_mres":
                self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
                self.mixer_takes_engram = False
            elif mixer_kind == "gda_mres":
                self.mixer = ROGEnhancedGDAMixer(
                    d_model,
                    n_heads,
                    chunk_size=16,
                    use_protection=False,
                    use_defect_clock=False,
                    shared_rot_plane=True,
                    engram_clock=gda_engram_clock,
                )
                self.mixer_takes_engram = gda_engram_clock
            else:
                raise ValueError(mixer_kind)
        else:
            self.mixer = MultiResSlidingConvCSA(
                d_model,
                n_heads,
                n_kv_heads=max(1, n_heads // 2),
                local_w=16,
                strides=(8, 16),
                engram_kv=csa_engram_kv,
            )
            self.mixer_takes_engram = csa_engram_kv

        self.ffn = QuaternionTernaryFFN(d_model, hidden_dim=2816, act=ffn_act)
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        engram_raw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.engram_inj is not None and engram_raw is not None:
            h = h + self.engram_inj(h, engram_raw)
        norm1 = F.rms_norm(h, (self.d_model,))
        if self.mixer_takes_engram:
            m_out, _ = self.mixer(norm1, cos=cos, sin=sin, engram_raw=engram_raw)
        else:
            m_out, _ = self.mixer(norm1, cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR32(nn.Module):
    def __init__(
        self,
        mixer_kind: str = "kda_mres",
        ffn_act: str = "coord_silu",
        use_engram: bool = False,
        engram_gate: str = "scalar",
        engram_multi_conv: bool = False,
        csa_engram_kv: bool = False,
        gda_engram_clock: bool = False,
        vocab_size: int = 49152,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        if use_engram:
            self.engram_store = EngramTableStore(
                engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False
            )
            self.engram_proj = nn.Linear(128, d_model, bias=False)
        else:
            self.engram_store = None
            self.engram_proj = None

        self.blocks = nn.ModuleList(
            [
                MiniBlockR32(
                    d_model,
                    n_heads,
                    i,
                    n_layers,
                    mixer_kind=mixer_kind,
                    ffn_act=ffn_act,
                    use_engram=use_engram,
                    engram_gate=engram_gate,
                    engram_multi_conv=engram_multi_conv,
                    csa_engram_kv=csa_engram_kv,
                    gda_engram_clock=gda_engram_clock,
                )
                for i in range(n_layers)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._rope = None

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None):
        B, T = x.shape
        h = self.tok_emb(x)
        engram_raw = self.engram_proj(self.engram_store(x)) if self.engram_store is not None else None
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].dtype != h.dtype:
            cos, sin = build_rope_cache(T, self.d_model // self.n_heads, h.device, h.dtype)
            self._rope = (cos, sin)
        cos, sin = self._rope[0][:, :, :T, :], self._rope[1][:, :, :T, :]
        for blk in self.blocks:
            h = blk(h, cos, sin, engram_raw=engram_raw)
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


def run_arm(
    name: str,
    kw: Dict[str, object],
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 400,
    bs: int = 4,
    seq_len: int = 512,
    lr: float = 1.5e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*86}\n[ARM] {name} | {kw}\n{'='*86}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR32(**kw).to(device)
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
    ce = det_val_ce(model, val_tokens, seq_len=seq_len, n_seqs=64, device=device)
    ppl = round(math.exp(min(ce, 20.0)), 2)

    extra: Dict[str, object] = {}
    if kw.get("ffn_act") == "sym_break":
        lams = torch.cat([torch.sigmoid(b.ffn.sym_break_logit.detach().float()) for b in model.blocks])
        extra["sym_break_lam"] = {
            "mean": round(float(lams.mean()), 4),
            "min": round(float(lams.min()), 4),
            "max": round(float(lams.max()), 4),
        }
        print(f"  [sym_break] learned lambda (0=Hamilton, 1=Coord): {extra['sym_break_lam']}", flush=True)

    print(f"  [DONE] {name}: Det32k CE={ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | {toks/elapsed:.0f} tok/s | {elapsed:.1f}s", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return {
        "arm": name,
        "params_m": round(n_params / 1e6, 2),
        "val_ce": round(ce, 4),
        "val_ppl": ppl,
        "tok_s": round(toks / elapsed, 1),
        "elapsed_s": round(elapsed, 1),
        **extra,
    }


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        # Part A: Signed Geometric SwiGLU & Learned Symmetry Breaking (vs R29_2 coord_silu = 6.4907)
        ("R32A_1_signed_geom", dict(mixer_kind="kda_mres", ffn_act="signed_geom", use_engram=False)),
        ("R32A_2_hamilton_swiglu", dict(mixer_kind="kda_mres", ffn_act="hamilton_swiglu", use_engram=False)),
        ("R32A_3_sym_break", dict(mixer_kind="kda_mres", ffn_act="sym_break", use_engram=False)),
        # Part B: Geometric & Multi-Res Engram Shootout
        ("R32B_0_engram_ctrl", dict(mixer_kind="kda_mres", ffn_act="coord_silu", use_engram=True, engram_gate="scalar")),
        ("R32B_1_engram_quat_signed", dict(mixer_kind="kda_mres", ffn_act="coord_silu", use_engram=True, engram_gate="quat_signed")),
        ("R32B_2_engram_quat_ham", dict(mixer_kind="kda_mres", ffn_act="coord_silu", use_engram=True, engram_gate="quat_hamilton")),
        ("R32B_3_engram_mres_csa", dict(mixer_kind="kda_mres", ffn_act="coord_silu", use_engram=True, engram_gate="quat_signed", engram_multi_conv=True, csa_engram_kv=True)),
        ("R32B_4_engram_gda_ctrl", dict(mixer_kind="gda_mres", ffn_act="coord_silu", use_engram=True, engram_gate="scalar", gda_engram_clock=False)),
        ("R32B_5_engram_gda_clock", dict(mixer_kind="gda_mres", ffn_act="coord_silu", use_engram=True, engram_gate="scalar", gda_engram_clock=True)),
    ]

    results: List[Dict[str, object]] = [run_arm(n, kw, train_tokens, val_tokens, device=device) for n, kw in arms]

    ref_r29 = 6.4907
    print("\n" + "=" * 96)
    print(f"ROUND 32 SUMMARY — Part A (Geometric Gates vs R29_2={ref_r29}) & Part B (Engram Upgrades)")
    print("=" * 96)
    for r in results:
        print(
            f"  {r['arm']:26s} | {r['params_m']:5.2f}M | CE={r['val_ce']:.4f} ({r['val_ce']-ref_r29:+.4f} vs R29_2) "
            f"| PPL={r['val_ppl']:6.2f} | {r['tok_s']:6.0f} tok/s"
        )

    OUT_JSON.write_text(json.dumps({"ref_r29_2": ref_r29, "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
