"""Round 47 — 4-Arm Grand Algebraic Synthesis Screen (All 5 Algebras + Targeted Clash Bridges, d=256, L=6)!

Directly tests against our all-time d=256 record `R44_3_120U_reciprocal_pair = 6.4087` (0.645 MB FFN):
  1. R47_1_120U_clean_hybrid       : 4 Algebras — 1-way I1-FFL temporal bridges (`D_tau`, `I_lam`) on Entry/Exit
                                     + PURE SPATIAL Primate-PFC Adjoint `(B, B^T) + SLN` on `Herm <-> Quat` loop!
  2. R47_2_5alg_grand_120U         : ALL 5 ALGEBRAS TOGETHER (`Weyl+DFT`, `Herm+PhiQ`, `Quat`, `Split-Quat`,
                                     `SubBitContinuousTriadicLogic`) at exact iso-MB (0.645 MB), with `H_wht`
                                     Walsh-Hadamard clash bridge into Triadic Logic!
  3. R47_3_5alg_seidel_clique300_a2: ALL 5 ALGEBRAS + Serial Gauss-Seidel Curved Gauge `300`-Clique (`H -> Q -> S`)
                                     + exact `EllipticChar` A_2 zero-trace conservation (`dH + dQ + dS == 0`)
                                     + 1-way `D_tau/I_lam` + `H_wht` Triadic Logic!
  4. R47_4_5alg_grand_120U_ellip3  : ALL 5 ALGEBRAS + Lean 4 3-Regime Elliptic `Phi_ell` composition
                                     (Additive <-> Multiplicative <-> Harmonic)!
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
from ron.grand_synthesis import Grand120UHybridFFN, GrandSeidelClique300FFN
from ron.mixers import CausalSDPAMixer, KDAMixer, build_rope_cache
from ron.operators import OperatorBase
from ron.pfc_clique import elliptic_a2_trace_project
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round47_grand_synthesis_summary.json")


def _make_ffn(arm_cfg: Dict[str, object], d_model: int, seed: int) -> nn.Module:
    kind = str(arm_cfg["kind"])
    if kind == "120u_hybrid":
        return Grand120UHybridFFN(
            d_model,
            h_weyl=int(arm_cfg["h_weyl"]),
            h_quad=int(arm_cfg["h_quad"]),
            use_logic=bool(arm_cfg["use_logic"]),
            comp_kind=str(arm_cfg["comp_kind"]),
            seed=seed,
        )
    if kind == "seidel_300":
        return GrandSeidelClique300FFN(
            d_model,
            h_weyl=int(arm_cfg["h_weyl"]),
            h_quad=int(arm_cfg["h_quad"]),
            comp_kind=str(arm_cfg["comp_kind"]),
            seed=seed,
        )
    raise ValueError(kind)


def _verify_grand_synthesis_gates(arms: List[Dict[str, object]]) -> None:
    torch.manual_seed(0)
    # 1. Exact FP64 EllipticChar A2 zero-trace invariant
    a, b, c = [torch.randn(2, 5, 16, dtype=torch.float64) for _ in range(3)]
    g2 = torch.ones(16, dtype=torch.float64)
    pH, pQ, pS = elliptic_a2_trace_project(a, b, c, g2)
    tr_err = (pH + pQ + pS).abs().max().item()
    assert tr_err < 1e-14, f"Elliptic A2 trace failed: {tr_err}"

    # 2. Strict causality + finite grads on all 4 arms (tiny D=64)
    B, T, D = 2, 16, 64
    max_causal = 0.0
    for arm in arms:
        tiny_cfg = dict(arm)
        tiny_cfg["h_weyl"] = 128
        tiny_cfg["h_quad"] = 64
        mod = _make_ffn(tiny_cfg, D, seed=11)
        x1 = torch.randn(B, T, D, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, T // 2 :] = torch.randn(B, T - T // 2, D)
        o1, o2 = mod(x1), mod(x2)
        ce = (o1[:, : T // 2] - o2[:, : T // 2]).abs().max().item()
        max_causal = max(max_causal, ce)
        assert ce < 1e-5, f"{arm['name']} causality failed: {ce}"
        o1.sum().backward()
        for n, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {arm['name']}.{n}"

    # 3. Verify iso-MB across all 4 arms at full d=256, L=6
    mbs = []
    for arm in arms:
        m = MiniRONR47(arm)
        mb = m.ffn_deployed_mb()
        mbs.append(f"{arm['name']}={mb:.3f}MB")
        assert mb <= 0.660, f"Iso-MB exceeded on {arm['name']}: {mb:.3f} MB"
        del m
    print(
        f"[PASS] Round 47 Gates: A2_trace={tr_err:.1e} | 4/4 causal={max_causal:.2e} & grads finite | Iso-MB: {', '.join(mbs)}",
        flush=True,
    )


class MiniBlockR47(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int, n_layers: int, arm_cfg: Dict[str, object]) -> None:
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

        self.ffn = _make_ffn(arm_cfg, d_model, seed=42 + layer_idx * 37)
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, engram_raw: torch.Tensor) -> torch.Tensor:
        h = h + self.engram_inj(h, engram_raw)
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR47(nn.Module):
    def __init__(self, arm_cfg: Dict[str, object], vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        self.blocks = nn.ModuleList([MiniBlockR47(d_model, n_heads, i, n_layers, arm_cfg) for i in range(n_layers)])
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


def run_arm(arm_cfg: Dict[str, object], train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    name = str(arm_cfg["name"])
    print(f"\n{'='*102}\n[ROUND 47] {name} | cfg={arm_cfg}\n{'='*102}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR47(arm_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ffn_mb = model.ffn_deployed_mb()
    print(f"  Params: {n_params/1e6:.2f}M | Sub-Bit Op MB: {ffn_mb:.3f} MB", flush=True)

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

    diag = getattr(model.blocks[3].ffn, "last_diag", {})
    print(f"  [Layer-3 Diag] {diag}", flush=True)
    print(
        f"  [DONE] {name}: Det32k CE={val_ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | "
        f"OpMB={ffn_mb:.3f} | VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "cfg": arm_cfg,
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
    arms: List[Dict[str, object]] = [
        {
            "name": "R47_1_120U_clean_hybrid",
            "kind": "120u_hybrid",
            "h_weyl": 1408,
            "h_quad": 704,
            "use_logic": False,
            "comp_kind": "phiq",
        },
        {
            "name": "R47_2_5alg_grand_120U",
            "kind": "120u_hybrid",
            "h_weyl": 1344,
            "h_quad": 656,
            "use_logic": True,
            "comp_kind": "phiq",
        },
        {
            "name": "R47_3_5alg_seidel_clique300_a2",
            "kind": "seidel_300",
            "h_weyl": 1344,
            "h_quad": 656,
            "use_logic": True,
            "comp_kind": "phiq",
        },
        {
            "name": "R47_4_5alg_grand_120U_ellip3",
            "kind": "120u_hybrid",
            "h_weyl": 1344,
            "h_quad": 656,
            "use_logic": True,
            "comp_kind": "elliptic3",
        },
    ]

    _verify_grand_synthesis_gates(arms)
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    ref_r44 = 6.4087
    ref_quat = 6.4606
    results: List[Dict[str, object]] = []
    for arm in arms:
        results.append(run_arm(arm, train_tokens, val_tokens, device))
        OUT_JSON.write_text(json.dumps({"ref_r44_3": ref_r44, "ref_quat": ref_quat, "arms": results}, indent=2))

    print("\n" + "=" * 116)
    print(f"ROUND 47 SUMMARY — 4-Arm Grand Algebraic Synthesis vs All-Time d=256 #1 (R44_3={ref_r44} | Quat={ref_quat})")
    print("=" * 116)
    print(f"{'Arm':32s} | {'Params':6s} | {'Op MB':6s} | {'Val CE':7s} | {'vs R44_3':8s} | {'vs Quat':7s} | {'PPL':6s} | {'Tok/s':6s} | {'VRAM'}")
    print("-" * 116)
    for r in results:
        print(
            f"{str(r['arm']):32s} | {r['params_m']:5.2f}M | {r['ffn_mb']:6.3f} | "
            f"{r['val_ce']:7.4f} | {r['val_ce']-ref_r44:+8.4f} | {r['val_ce']-ref_quat:+7.4f} | "
            f"{r['ppl']:6.2f} | {r['tok_s']:6.0f} | {r['peak_vram_mb']:4.0f}MB"
        )
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
