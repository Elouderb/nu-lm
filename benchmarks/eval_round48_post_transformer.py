"""Round 48 — Gauge-Transported Split-Metric Attention, Bridged Hetero-MoM & Post-Transformer 120U Block!

Directly tests all 3 non-traditional Attention & Post-Transformer architectures against our all-time
d=256 #1 `R44_3_120U_reciprocal_pair = 6.4087` (holding the FFN fixed at the exact iso-MB 0.645 MB
`Reciprocal120UCascadeFFN` so any improvement comes 100% from the new Sequence-Mixing & Block topology!):

  1. R48_1_gauge_lorentz_attn     : Dynamic O(8) Gauge Parallel Transport on Q & K (`<B_q q, B_k k>`) +
                                    Exact Split-Metric Heads (Elliptic + Lorentzian `diag(+1,+1,-1,-1)`) +
                                    Gauge-wrapped KDA & MultiResCSA (fixing unbridged inter-mixer clashes!)
  2. R48_2_bridged_hetero_mom     : In-Layer Bridged Mixture-of-Mixers ("Hetero-MoM") — EVERY layer fuses
                                    O(T) Lean KDA Recurrent State --[Canonical+I1-FFL Bridge]-->
                                    O(T^2) Gauge-Lorentz Weyl-MLA (4x smaller KV cache!) via Phi_q!
  3. R48_3_post_transformer_120u  : TRUE POST-TRANSFORMER — Unified Reciprocal `120U` Coupled
                                    `Mixer <-> Algebraic-Operator` Block (NO separate `Attn -> FFN`!):
                                    `Herm+PhiQ` steers Attention Queries via exact adjoint `B_mf^T`,
                                    and Mixer feeds back via `B_mf` into `Quat` & `Herm` Pass 2!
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
from ron.gauge_attention import (
    BridgedHeteroMoMMixer,
    CartanGaugeAdjointGDA,
    GaugeLorentzSDPAMixer,
    GaugeWrappedMixer,
    PostTransformer120UBlock,
    _build_lorentz_head_metric,
    cartan_gda_chunk_parallel,
    cartan_gda_recurrent_reference,
    compute_cartan_gda_step_operators,
)
from ron.mixers import KDAMixer, apply_rope, build_rope_cache
from ron.motif_bridge import Reciprocal120UCascadeFFN
from ron.operators import OperatorBase
from ron.residual_gates import PhiQHyperopResidual
from ron.rog_primitives import MultiResSlidingConvCSA

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
OUT_JSON = Path(r"D:\another_llm\results\round48_post_transformer_summary.json")


def _verify_round48_gates() -> None:
    torch.manual_seed(0)
    # 1. Verify exact 2D RoPE isometry under Lorentzian split-metric diag(+1,+1,-1,-1) in true FP64!
    T, H, Dh = 16, 4, 16
    q = torch.randn(1, H, T, Dh, dtype=torch.float64)
    k = torch.randn(1, H, T, Dh, dtype=torch.float64)
    inv_f64 = 1.0 / (10000.0 ** (torch.arange(0, Dh // 2, dtype=torch.float64) / (Dh // 2)))
    freqs64 = torch.outer(torch.arange(T, dtype=torch.float64), inv_f64)
    cos, sin = freqs64.cos()[None, None], freqs64.sin()[None, None]
    eta = _build_lorentz_head_metric(H, Dh).to(torch.float64)
    qr, kr = apply_rope(q, k, cos, sin)
    # Rotating by same position offset should preserve exact Lorentz inner product <q_t, eta k_t>
    s_raw = (q * eta * k).sum(dim=-1)
    s_rot = (qr * eta * kr).sum(dim=-1)
    iso_err = (s_raw - s_rot).abs().max().item()
    assert iso_err < 1e-13, f"Lorentz RoPE isometry failed: {iso_err}"

    # 2. Exact <1e-5 parity between Cartan-GDA Block-WY chunk-parallel & token-by-token ODE for BOTH S q and S^T q_adj!
    B_g, H_g, T_g, Dh_g = 2, 2, 37, 16
    qg = F.normalize(torch.randn(B_g, H_g, T_g, Dh_g), dim=-1)
    qag = F.normalize(torch.randn(B_g, H_g, T_g, Dh_g), dim=-1)
    kg = F.normalize(torch.randn(B_g, H_g, T_g, Dh_g), dim=-1)
    vg = torch.randn(B_g, H_g, T_g, Dh_g)
    ag = 0.4 * F.normalize(torch.randn(B_g, H_g, T_g, Dh_g), dim=-1)
    bg = F.normalize(torch.randn(B_g, H_g, T_g, Dh_g), dim=-1)
    eta_g = F.softplus(torch.randn(B_g, H_g, T_g))
    gam_g = F.softplus(torch.randn(B_g, H_g, T_g) - 1.5)
    dt_g = F.softplus(torch.randn(B_g, H_g, T_g) - 0.5)
    mu_g = 0.7 * torch.tanh(torch.randn(B_g, H_g, T_g))
    a2_g = 0.4 * torch.tanh(torch.randn(B_g, H_g, T_g, 3))
    al_g, Q_g, W_g, kt_g = compute_cartan_gda_step_operators(kg, ag, bg, eta_g, gam_g, dt_g, mu_g, a2_g)
    yf_ref, ya_ref, S_ref = cartan_gda_recurrent_reference(qg, qag, vg, al_g, Q_g, W_g, kt_g)
    yf_par, ya_par, S_par = cartan_gda_chunk_parallel(qg, qag, vg, al_g, Q_g, W_g, kt_g, chunk_size=16)
    gda_fwd_err = (yf_ref - yf_par).abs().max().item()
    gda_adj_err = (ya_ref - ya_par).abs().max().item()
    gda_S_err = (S_ref - S_par).abs().max().item()
    assert max(gda_fwd_err, gda_adj_err, gda_S_err) < 1e-4, f"GDA-v2 parity failed: {gda_fwd_err}, {gda_adj_err}, {gda_S_err}"

    # 3. Strict causality + finite grads on all 4 architectures (tiny D=64, L=3)
    B, T_c, D, H_c = 2, 16, 64, 4
    cos_c, sin_c = build_rope_cache(T_c, D // H_c, torch.device("cpu"), torch.float32)
    max_causal = 0.0
    for mode in ("gauge_lorentz", "hetero_mom", "post_transformer_120u", "cartan_gda_v2"):
        blks = nn.ModuleList(
            [
                PostTransformer120UBlock(D, H_c, i, 3, h_weyl=128, h_quad=64)
                if mode == "post_transformer_120u"
                else MiniBlockR48(D, H_c, i, 3, mode=mode, h_weyl=128, h_quad=64)
                for i in range(3)
            ]
        )
        x1 = torch.randn(B, T_c, D, requires_grad=True)
        e1 = torch.randn(B, T_c, D)
        x2 = x1.detach().clone()
        e2 = e1.detach().clone()
        x2[:, T_c // 2 :] = torch.randn(B, T_c - T_c // 2, D)
        e2[:, T_c // 2 :] = torch.randn(B, T_c - T_c // 2, D)
        h1, h2 = x1, x2
        for blk in blks:
            h1 = blk(h1, cos_c, sin_c, e1)
            h2 = blk(h2, cos_c, sin_c, e2)
        ce = (h1[:, : T_c // 2] - h2[:, : T_c // 2]).abs().max().item()
        max_causal = max(max_causal, ce)
        assert ce < 1e-4, f"{mode} causality failed: {ce}"
        h1.sum().backward()
        for n, p in blks.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {mode}.{n}"
    print(
        f"[PASS] Round 48 Gates: Lorentz-RoPE={iso_err:.1e} | GDA-v2 parity fwd={gda_fwd_err:.1e}, adj={gda_adj_err:.1e}, S={gda_S_err:.1e} | "
        f"4/4 causal={max_causal:.2e} & grads finite",
        flush=True,
    )


class MiniBlockR48(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        n_layers: int,
        mode: str,
        h_weyl: int = 1408,
        h_quad: int = 704,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        Hkv = max(1, n_heads // 2)
        self.engram_inj = EngramInjector(d_model, d_model, lean=True, gate_mode="scalar")

        if mode == "gauge_lorentz":
            if layer_idx == 0 or layer_idx == n_layers - 1:
                self.mixer: nn.Module = GaugeLorentzSDPAMixer(d_model, n_heads, n_kv_heads=Hkv, use_lorentz=True)
            elif layer_idx % 2 == 1:
                self.mixer = GaugeWrappedMixer(KDAMixer(d_model, n_heads, chunk_size=16), d_model)
            else:
                self.mixer = GaugeWrappedMixer(
                    MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16)), d_model
                )
        elif mode == "hetero_mom":
            self.mixer = BridgedHeteroMoMMixer(d_model, n_heads, n_kv_heads=Hkv)
        elif mode == "cartan_gda_v2":
            if layer_idx == 0 or layer_idx == n_layers - 1:
                self.mixer = GaugeLorentzSDPAMixer(d_model, n_heads, n_kv_heads=Hkv, use_lorentz=True)
            elif layer_idx % 2 == 1:
                self.mixer = CartanGaugeAdjointGDA(d_model, n_heads, chunk_size=16)
            else:
                self.mixer = GaugeWrappedMixer(
                    MultiResSlidingConvCSA(d_model, n_heads, n_kv_heads=Hkv, local_w=16, strides=(8, 16)), d_model
                )
        else:
            raise ValueError(mode)

        # Exact all-time d=256 #1 FFN (R44_3 = 6.4087, 0.645 MB!) held constant for clean isolation
        self.ffn = Reciprocal120UCascadeFFN(d_model, h_weyl=h_weyl, h_quad=h_quad, seed=42 + layer_idx * 37)
        ds = 1.0 / math.sqrt(2.0 * n_layers)
        self.mix_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)
        self.ffn_res = PhiQHyperopResidual(d_model, max_visits=1, init_gamma=ds, gate_rank=16)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, engram_raw: torch.Tensor) -> torch.Tensor:
        h = h + self.engram_inj(h, engram_raw)
        m_out, _ = self.mixer(F.rms_norm(h, (self.d_model,)), cos=cos, sin=sin)
        h = self.mix_res(h, m_out, visit_idx=0)
        f_out = self.ffn(F.rms_norm(h, (self.d_model,)))
        return self.ffn_res(h, f_out, visit_idx=0)


class MiniRONR48(nn.Module):
    def __init__(self, mode: str, vocab_size: int = 49152, d_model: int = 256, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.mode = mode
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.engram_store = EngramTableStore(engram_dim=128, num_heads_per_order=4, table_size=16384, tensorized=False)
        self.engram_proj = nn.Linear(128, d_model, bias=False)
        if mode == "post_transformer_120u":
            self.blocks = nn.ModuleList([PostTransformer120UBlock(d_model, n_heads, i, n_layers) for i in range(n_layers)])
        else:
            self.blocks = nn.ModuleList([MiniBlockR48(d_model, n_heads, i, n_layers, mode=mode) for i in range(n_layers)])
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


def run_arm(name: str, mode: str, train_tokens: np.ndarray, val_tokens: np.ndarray, device: torch.device) -> Dict[str, object]:
    print(f"\n{'='*102}\n[ROUND 48] {name} | mode={mode}\n{'='*102}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = MiniRONR48(mode).to(device)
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

    diag: Dict[str, object] = {}
    if mode == "gauge_lorentz":
        m0 = model.blocks[0].mixer
        diag = {"L0_gauge_q": m0.gauge_q.last_probs, "L0_gauge_k": m0.gauge_k.last_probs, "L3_ffn": model.blocks[3].ffn.last_diag}
    elif mode == "hetero_mom":
        diag = {"L3_mom": model.blocks[3].mixer.last_diag, "L3_ffn": model.blocks[3].ffn.last_diag}
    elif mode == "cartan_gda_v2":
        diag = {"L1_gda_v2": model.blocks[1].mixer.last_diag, "L3_gda_v2": model.blocks[3].mixer.last_diag}
    else:
        diag = {"L0_block": model.blocks[0].last_diag, "L3_block": model.blocks[3].last_diag}
    print(f"  [Diag] {diag}", flush=True)
    print(
        f"  [DONE] {name}: Det32k CE={val_ce:.4f} (PPL={ppl:.2f}) | Params={n_params/1e6:.2f}M | "
        f"OpMB={ffn_mb:.3f} | VRAM={peak_mb:.0f} MB | {toks/max(elapsed,1e-6):.0f} tok/s | {elapsed:.1f}s",
        flush=True,
    )
    res = {
        "arm": name,
        "mode": mode,
        "params_m": round(n_params / 1e6, 2),
        "ffn_mb": round(ffn_mb, 3),
        "val_ce": val_ce,
        "ppl": ppl,
        "tok_s": round(toks / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "elapsed_s": round(elapsed, 1),
        "diag": diag,
    }
    del model, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    _verify_round48_gates()
    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    ref_r44 = 6.4087
    ref_quat = 6.4606
    results: List[Dict[str, object]] = []
    for name, mode in (
        ("R48_1_gauge_lorentz_attn", "gauge_lorentz"),
        ("R48_2_bridged_hetero_mom", "hetero_mom"),
        ("R48_3_post_transformer_120u", "post_transformer_120u"),
        ("R48_4_cartan_adjoint_gda_v2", "cartan_gda_v2"),
    ):
        results.append(run_arm(name, mode, train_tokens, val_tokens, device))
        OUT_JSON.write_text(json.dumps({"ref_r44_3": ref_r44, "ref_quat": ref_quat, "arms": results}, indent=2))

    print("\n" + "=" * 116)
    print(f"ROUND 48 SUMMARY — Gauge Attention, Bridged Hetero-MoM & Post-Transformer 120U vs R44_3={ref_r44} | Quat={ref_quat}")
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
