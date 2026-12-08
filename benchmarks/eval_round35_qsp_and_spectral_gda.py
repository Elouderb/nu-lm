"""Round 35 — Two-Part Controlled Shootout (d=256, L=6, 400 steps = 819K tok, Quat 0.396-BPW h=2816 + Engram):

Part A — Spectral GDA & ROG Defect-Clock Mixers (fixed Quat coord_silu FFN + MultiResCSA + Engram):
  - Ref R33A: A_kda_ctrl = 6.4606 (7,944 tok/s) | H_sjgda_mid_q05 = 6.4520 (5,339 tok/s)
  1. R35A_1_spec_gda          : Full-rank block-2x2 SpectralGDA (lam=0.5, multiscale D_t, 16x16 Block-WY!)
  2. R35A_2_spec_gda_rog      : SpectralGDA + ROG Defect-Driven Clock (modulates theta & beta via live velocity defect!)
  3. R35A_3_alt_kda_specgda   : Alternating KDA (layer 1) / SpectralGDA (layer 3)
  4. R35A_4_alt_kda_sjgda_rog : Alternating KDA / SJ-GDA(q=0.5, lam=0.5)

Part B — Classical Quaternionic Signal Processing (QSP / QnSP) FFNs (Section 8 Priority Matrix, fixed KDA + MultiResCSA + Engram):
  - Ref Baseline (Arm A): coord_silu = 6.4606 (19.54M, 7,944 tok/s)
  1. R35B_B_chebyshev_L4   : Learned Chebyshev degree-4 scalar activation (essential non-geometric control!)
  2. R35B_C_scalar_qsp_L4  : Scalar QSP degree-4 activation g = alpha * Re(q_4(tanh(u/tau))) + b
  3. R35B_E_quat_qsp_L4    : Left-SU(2)-equivariant Quaternion QSP + signed amplitude SiLU(p) * (h * q_4(s))
  4. R35B_K_direct_ham     : Chain-free single SU(2) rotation SiLU(u0) * (h * exp_imag(u1, u2, u3))
  5. R35B_F_euler_qnsp     : 4-DOF Multivariate Euler QnSP (all 4 coords of u, 3 noncommuting axes + phases)
  6. R35B_F2_euler_qnsp_res: Separate residual SwiGLU + gated Euler QnSP (never conflated with direct replacement!)
  7. R35B_H_sj_qnsp_learn  : Split-Joint QnSP U_lam = exp((1-lam)A) exp(lam(A+B)) exp((1-lam)B), learned lam
  8. R35B_L_rog_comp       : Section 5 Complementary squared-coordinate ROG QSP routing (p = q0^2 + q3^2)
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

from ron.engram import EngramInjector, EngramTableStore
from ron.fc_gda import HyperGDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.qsp_ffn import QSPQuaternionTernaryFFN
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA
from ron.spectral_gda import SpectralGDAMixer

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round35_qsp_and_spectral_gda_summary.json")


class MiniBlockR35(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, mixer_kind: str, ffn_mode: str) -> None:
        super().__init__()
        self.d_model = d_model
        self.engram_inj = EngramInjector(d_model, d_model, lean=True, gate_mode="scalar")

        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
        elif layer_idx % 2 == 1:
            if mixer_kind == "kda":
                self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
            elif mixer_kind == "spec_gda":
                self.mixer = SpectralGDAMixer(d_model, n_heads, chunk_size=16, lam=0.5, use_rog_clock=False, multiscale_decay_init=True)
            elif mixer_kind == "spec_gda_rog":
                self.mixer = SpectralGDAMixer(d_model, n_heads, chunk_size=16, lam=0.5, use_rog_clock=True, multiscale_decay_init=True)
            elif mixer_kind == "alt_kda_specgda":
                if layer_idx == 1:
                    self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
                else:
                    self.mixer = SpectralGDAMixer(d_model, n_heads, chunk_size=16, lam=0.5, use_rog_clock=False, multiscale_decay_init=True)
            elif mixer_kind == "alt_kda_sjgda":
                if layer_idx == 1:
                    self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
                else:
                    self.mixer = HyperGDAMixer(
                        d_model, n_heads, chunk_size=16, variant="sj_gda",
                        use_short_conv=True, channel_decay=True, rho_mode="learned_head",
                        lam_mode="fixed_half", q_mode="fixed_half", shared_rot_plane=True,
                        multiscale_decay_init=True,
                    )
            else:
                raise ValueError(mixer_kind)
        else:
            self.mixer = MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=max(1, n_heads // 2), local_w=16, strides=(8, 16))

        sj_mode = "learned" if ffn_mode == "sj_qnsp" else "fixed_half"
        self.ffn = QSPQuaternionTernaryFFN(
            d_model, hidden_dim=2816, mode=ffn_mode, depth=4, phase_groups=16, sj_lam_mode=sj_mode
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


class MiniRONR35(nn.Module):
    def __init__(self, mixer_kind: str, ffn_mode: str, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        self.blocks = nn.ModuleList([MiniBlockR35(d_model, n_heads, i, n_layers, mixer_kind, ffn_mode) for i in range(n_layers)])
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


def run_arm(
    name: str,
    mixer_kind: str,
    ffn_mode: str,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 400,
    bs: int = 4,
    seq_len: int = 512,
    lr: float = 1.5e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*92}\n[ARM] {name} (mixer={mixer_kind}, ffn={ffn_mode})\n{'='*92}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR35(mixer_kind, ffn_mode).to(device)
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

    diag: Dict[str, float] = {}
    if ffn_mode == "sj_qnsp":
        ds = [b.ffn.last_diag for b in model.blocks if b.ffn.last_diag]
        if ds:
            diag = {k: round(float(np.mean([d[k] for d in ds])), 4) for k in ds[0]}
            print(f"  [sj_qnsp diag] {diag}", flush=True)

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
        "ffn_mode": ffn_mode,
        "params_m": round(n_params / 1e6, 2),
        "val_ce": round(ce, 4),
        "val_ppl": ppl,
        "tok_s": round(toks / elapsed, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "diag": diag,
    }


def main() -> None:
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    arms = [
        # Part A: SpectralGDA & ROG Clock Mixers (fixed Quat coord_silu FFN)
        ("R35A_1_spec_gda", "spec_gda", "coord_silu"),
        ("R35A_2_spec_gda_rog", "spec_gda_rog", "coord_silu"),
        ("R35A_3_alt_kda_specgda", "alt_kda_specgda", "coord_silu"),
        ("R35A_4_alt_kda_sjgda", "alt_kda_sjgda", "coord_silu"),
        # Part B: QSP / QnSP / Chebyshev FFN Matrix (fixed KDA + MultiResCSA + Engram)
        ("R35B_B_chebyshev_L4", "kda", "chebyshev"),
        ("R35B_C_scalar_qsp_L4", "kda", "scalar_qsp"),
        ("R35B_E_quat_qsp_L4", "kda", "quat_qsp"),
        ("R35B_K_direct_ham", "kda", "direct_ham"),
        ("R35B_F_euler_qnsp", "kda", "euler_qnsp"),
        ("R35B_F2_euler_qnsp_res", "kda", "euler_qnsp_res"),
        ("R35B_H_sj_qnsp_learn", "kda", "sj_qnsp"),
        ("R35B_L_rog_comp", "kda", "rog_comp"),
    ]
    results = [run_arm(n, m, f, train_tokens, val_tokens, device=device) for n, m, f in arms]

    ref_kda = 6.4606
    ref_sj = 6.4520
    print("\n" + "=" * 112)
    print(f"ROUND 35 SUMMARY — Part A (SpectralGDA/ROG) & Part B (QSP/QnSP FFNs) vs KDA ({ref_kda}) & SJ-GDA ({ref_sj})")
    print("=" * 112)
    print(f"{'Arm':24s} | {'Params':6s} | {'Val CE':7s} | {'vs KDA':7s} | {'vs SJ':7s} | {'PPL':6s} | {'Tok/s':6s} | {'VRAM':6s}")
    print("-" * 112)
    for r in results:
        print(
            f"{r['arm']:24s} | {r['params_m']:5.2f}M | {r['val_ce']:7.4f} | {r['val_ce']-ref_kda:+7.4f} | "
            f"{r['val_ce']-ref_sj:+7.4f} | {r['val_ppl']:6.2f} | {r['tok_s']:6.0f} | {r['peak_vram_mb']:5.0f}M"
        )

    OUT_JSON.write_text(json.dumps({"ref_kda": ref_kda, "ref_sjgda": ref_sj, "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
