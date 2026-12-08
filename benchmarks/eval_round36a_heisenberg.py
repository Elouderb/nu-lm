"""Round 36A — Finite Heisenberg Neural Computation Matrix (d=256, L=6, 400 steps = 819K tok, Lean Engram).

Strict apples-to-apples against our established control `A_kda_ctrl = 6.4606` (Quat 0.396-BPW h=2816,
KDA + MultiResSlidingConvCSA + Lean Engram, 19.54M params, 7,944 tok/s):

Part 1 — Sparse Ternary Weyl FFNs & Random Signed-Permutation Controls (Section 5 & 9):
  1. R36_1_randperm4_0396       : Random signed-perm 4x4 (0.396 BPW, h=2816) [vs Quat 6.4606!]
  2. R36_2_weyl_n4_0198_isow    : Weyl N=4, K=8 (0.198 BPW, HALF FFN bytes, h=2816)
  3. R36_3_weyl_n4_0198_isomb   : Weyl N=4, K=8 (0.198 BPW, iso-MB 0.64 MB FFN, h=5632)
  4. R36_4_randperm8_0198_isomb : Random signed-perm 8x8 (0.198 BPW, iso-MB h=5632) [vs R36_3!]
  5. R36_5_weyl_n8_0099_isow    : Weyl N=8, K=16 (0.099 BPW, QUARTER FFN bytes, h=2816)

Part 2 — Dual-Domain Rung-3 Conjugation Basis Controls (0 extra params, matched width h=2816):
  6. R36_6_quat_dft             : Quaternion + Block-DFT (N=4)
  7. R36_7_quat_wht             : Quaternion + Walsh-Hadamard (8x8)
  8. R36_8_quat_randorth        : Quaternion + Fixed Random Orthogonal (8x8)
  9. R36_9_weyl_n4_dft          : Weyl N=4, K=8 (h=2816) + Block-DFT (shared algebra!)

Part 3 — Fixed-State Recurrent HAA Readout & Shared-Dictionary Synergy (Arms I, J, K, L):
  10. R36_10_haa_token          : Recurrent HAA (token-gated, 0 extra reads) + Quat FFN
  11. R36_11_haa_memory         : Recurrent HAA (memory-conditioned, phase-aware) + Quat FFN
  12. R36_12_haa_shared_weyl    : Recurrent HAA (memory) + Weyl N=4 FFN + SHARED Weyl ctx dict (Arm K)
  13. R36_13_haa_unrel_dict     : Recurrent HAA (memory) + Weyl N=4 FFN + UNRELATED rand dict (Arm L)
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
from ron.heisenberg import HeisenbergDualDomainFFN, RecurrentHAAKDAMixer
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round36a_heisenberg_summary.json")


class MiniBlockR36(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        n_layers: int,
        haa_mode: str,
        ffn_kw: Dict[str, object],
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.engram_inj = EngramInjector(d_model, d_model, lean=True, gate_mode="scalar")

        if layer_idx == 0 or layer_idx == n_layers - 1:
            self.mixer = CausalSDPAMixer(d_model, n_heads, n_kv_heads=max(1, n_heads // 2))
            self.is_haa = False
        elif layer_idx % 2 == 1:
            if haa_mode == "none":
                self.mixer = KDAMixer(d_model, n_heads, chunk_size=16)
                self.is_haa = False
            else:
                self.mixer = RecurrentHAAKDAMixer(d_model, n_heads, chunk_size=16, N=4, K=8, haa_mode=haa_mode)
                self.is_haa = True
        else:
            self.mixer = MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=max(1, n_heads // 2), local_w=16, strides=(8, 16))
            self.is_haa = False

        # Only pass ctx_weyl_kind into layers that actually have HAA readout!
        fk = dict(ffn_kw)
        if not self.is_haa:
            fk["ctx_weyl_kind"] = "none"
        self.ffn = HeisenbergDualDomainFFN(d_model, **fk, seed=42 + layer_idx * 17)
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, engram_raw: torch.Tensor) -> torch.Tensor:
        h = h + self.engram_inj(h, engram_raw)
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        haa_w = self.mixer.last_haa_weights if self.is_haa else None
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)), haa_weights=haa_w)
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR36(nn.Module):
    def __init__(self, haa_mode: str, ffn_kw: Dict[str, object], vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        self.blocks = nn.ModuleList([MiniBlockR36(d_model, n_heads, i, n_layers, haa_mode, ffn_kw) for i in range(n_layers)])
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
    haa_mode: str,
    ffn_kw: Dict[str, object],
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    steps: int = 400,
    bs: int = 4,
    seq_len: int = 512,
    lr: float = 1.5e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    print(f"\n{'='*94}\n[ARM] {name} | haa={haa_mode} | ffn={ffn_kw}\n{'='*94}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR36(haa_mode, ffn_kw).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # Compute exact FFN deployed MB
    ffn_bits = 0.0
    for blk in model.blocks:
        for lin in (blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
            ffn_bits += lin.deployed_bits()["total_bits"]
    ffn_mb = ffn_bits / (8.0 * 1024 * 1024)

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
    haas = [b.mixer for b in model.blocks if isinstance(b.mixer, RecurrentHAAKDAMixer) and b.mixer.last_diag]
    if haas:
        diag = {k: round(float(np.mean([m.last_diag[k] for m in haas])), 4) for k in haas[0].last_diag}
        print(f"  [HAA diag] {diag}", flush=True)

    print(
        f"  [DONE] {name}: Det32k CE={ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | FFN={ffn_mb:.2f} MB | "
        f"VRAM={peak_mb:.0f} MB | {toks/elapsed:.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return {
        "arm": name,
        "params_m": round(n_params / 1e6, 2),
        "ffn_mb": round(ffn_mb, 3),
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
        # Part 1: Structured Ternary FFNs & Random Signed-Perm Controls (vs Quat 0.396 = 6.4606, 0.64 MB FFN)
        ("R36_1_randperm4_0396", "none", dict(hidden_dim=2816, op_kind="rand_perm", N=2, K=4, basis_mode="none")),
        ("R36_2_weyl_n4_0198_isow", "none", dict(hidden_dim=2816, op_kind="weyl", N=4, K=8, basis_mode="none")),
        ("R36_3_weyl_n4_0198_isomb", "none", dict(hidden_dim=5632, op_kind="weyl", N=4, K=8, basis_mode="none")),
        ("R36_4_randperm8_0198_iso", "none", dict(hidden_dim=5632, op_kind="rand_perm", N=4, K=8, basis_mode="none")),
        ("R36_5_weyl_n8_0099_isow", "none", dict(hidden_dim=2816, op_kind="weyl", N=8, K=16, basis_mode="none")),
        # Part 2: Dual-Domain Conjugation Basis Controls (0 extra params!)
        ("R36_6_quat_dft", "none", dict(hidden_dim=2816, op_kind="quat", basis_mode="dft", basis_N=4)),
        ("R36_7_quat_wht", "none", dict(hidden_dim=2816, op_kind="quat", basis_mode="wht", basis_N=4)),
        ("R36_8_quat_randorth", "none", dict(hidden_dim=2816, op_kind="quat", basis_mode="rand_orth", basis_N=4)),
        ("R36_9_weyl_n4_dft", "none", dict(hidden_dim=2816, op_kind="weyl", N=4, K=8, basis_mode="dft", basis_N=4)),
        # Part 3: Fixed-State Recurrent HAA Readout & Shared-Dictionary Synergy (Arms I, J, K, L)
        ("R36_10_haa_token", "token", dict(hidden_dim=2816, op_kind="quat", basis_mode="none")),
        ("R36_11_haa_memory", "memory", dict(hidden_dim=2816, op_kind="quat", basis_mode="none")),
        ("R36_12_haa_shared_weyl", "memory", dict(hidden_dim=2816, op_kind="weyl", N=4, K=8, basis_mode="none", ctx_weyl_kind="weyl")),
        ("R36_13_haa_unrel_dict", "memory", dict(hidden_dim=2816, op_kind="weyl", N=4, K=8, basis_mode="none", ctx_weyl_kind="rand_perm")),
    ]

    results = [run_arm(n, h, f, train_tokens, val_tokens, device=device) for n, h, f in arms]
    ref = 6.4606
    print("\n" + "=" * 110)
    print(f"ROUND 36A SUMMARY — Finite Heisenberg Weyl / Dual-Domain / Recurrent HAA (ref Quat+KDA = {ref})")
    print("=" * 110)
    print(f"{'Arm':26s} | {'Params':6s} | {'FFN MB':6s} | {'Val CE':7s} | {'vs Ref':7s} | {'PPL':6s} | {'Tok/s':6s} | {'VRAM':6s}")
    print("-" * 110)
    for r in results:
        print(
            f"{r['arm']:26s} | {r['params_m']:5.2f}M | {r['ffn_mb']:6.2f} | {r['val_ce']:7.4f} | "
            f"{r['val_ce']-ref:+7.4f} | {r['val_ppl']:6.2f} | {r['tok_s']:6.0f} | {r['peak_vram_mb']:5.0f}M"
        )

    OUT_JSON.write_text(json.dumps({"ref_quat_kda": ref, "arms": results}, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
