"""Fast, lean training & ablation harness for RON v1 on single GPU (e.g. RTX 3070).

Auto-downloads and tokenizes a compact LM dataset into uint16 memmaps on first run:
- `--dataset wikitext2`   (~2.4M tokens, factual Wikipedia — fast & great for Engrams)
- `--dataset shakespeare` (~300K tokens, instant smoke pilot)
- `--dataset tinystories` (~20M-token slice of TinyStories — great for 15-50M LM pilots)
- `--data-dir <path>`     (bring your own train.bin / val.bin uint16 memmaps)

Usage examples:
  python train.py --preset stage1_dense --steps 300
  python train.py --preset stage2_phiq --steps 300
  python train.py --preset stage5_full --steps 300
  python train.py --sweep --steps 250
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import tiktoken
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ron.model import RONConfig, RONModel

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")


# ---------------------------------------------------------------------------
# Fast zero-bottleneck dataset prep (uint16 GPT-2 BPE memmaps)
# ---------------------------------------------------------------------------

def _download_text(urls: List[str], timeout: int = 30) -> str:
    last_err = None
    for url in urls:
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to download dataset from {urls}: {last_err}")


def prepare_dataset(name: str, data_root: Path) -> Tuple[Path, Path]:
    ds_dir = data_root / name
    train_bin = ds_dir / "train.bin"
    val_bin = ds_dir / "val.bin"
    if train_bin.exists() and val_bin.exists():
        return train_bin, val_bin

    ds_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    print(f"[data] Preparing '{name}' into {ds_dir} ...")

    if name == "shakespeare":
        text = _download_text([
            "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        ])
        n = len(text)
        train_ids = enc.encode_ordinary(text[: int(n * 0.9)])
        val_ids = enc.encode_ordinary(text[int(n * 0.9) :])
    elif name == "wikitext2":
        train_txt = _download_text([
            "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train.txt",
        ])
        val_txt = _download_text([
            "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/valid.txt",
        ])
        train_ids = enc.encode_ordinary(train_txt)
        val_ids = enc.encode_ordinary(val_txt)
    elif name == "tinystories":
        # Stream ~15 MB slice of TinyStoriesV2-GPT4-valid + train for quick local iteration
        val_url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
        train_url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
        print("  downloading TinyStories valid (~22 MB)...")
        val_txt = _download_text([val_url], timeout=90)
        print("  streaming first ~40 MB of TinyStories train...")
        r = requests.get(train_url, stream=True, timeout=90)
        r.raise_for_status()
        chunks = []
        got = 0
        limit = 40 * 1024 * 1024
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                chunks.append(chunk)
                got += len(chunk)
                if got >= limit:
                    break
        r.close()
        train_txt = b"".join(chunks).decode("utf-8", errors="ignore")
        train_ids = enc.encode_ordinary(train_txt)
        val_ids = enc.encode_ordinary(val_txt[: 4 * 1024 * 1024])
    else:
        raise ValueError(f"Unknown dataset '{name}'. Use wikitext2, tinystories, shakespeare, or --data-dir.")

    np.array(train_ids, dtype=np.uint16).tofile(train_bin)
    np.array(val_ids, dtype=np.uint16).tofile(val_bin)
    print(f"[data] Saved {len(train_ids):,} train tokens & {len(val_ids):,} val tokens.")
    return train_bin, val_bin


class MemmapLoader:
    """Zero-copy uint16 memmap loader supporting BOTH single `train.bin` AND multi-shard `train_0000.bin`..."""

    def __init__(self, path: Path, seq_len: int, batch_size: int, device: torch.device) -> None:
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device

        if path.exists():
            shard_paths = [path]
        else:
            shard_paths = sorted(path.parent.glob(f"{path.stem}_*.bin"))
            shard_paths = [p for p in shard_paths if not p.stem.endswith("_mask")]
        assert shard_paths, f"No dataset file found at {path} or {path.parent / (path.stem + '_*.bin')}"

        self.shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths]
        self.masks = []
        for p in shard_paths:
            mp = p.with_name(p.stem + "_mask.bin")
            self.masks.append(np.memmap(mp, dtype=np.uint8, mode="r") if mp.exists() else None)
        self.max_starts = [len(s) - seq_len - 1 for s in self.shards]
        assert all(m > 0 for m in self.max_starts), f"Shard in {path.parent} too short for seq_len={seq_len}"

        weights = np.array(self.max_starts, dtype=np.float64)
        self.shard_probs = weights / weights.sum()
        self.data = self.shards[0]
        self.mask = self.masks[0]
        self.max_start = self.max_starts[0]

    def sample_batch(self, rng: Optional[np.random.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(self.shards) == 1:
            if rng is None:
                ix = np.random.randint(0, self.max_start, size=self.batch_size)
            else:
                ix = rng.integers(0, self.max_start, size=self.batch_size)
            x = np.stack([self.data[i : i + self.seq_len] for i in ix]).astype(np.int64)
            y = np.stack([self.data[i + 1 : i + 1 + self.seq_len] for i in ix]).astype(np.int64)
            if self.mask is not None:
                m = np.stack([self.mask[i + 1 : i + 1 + self.seq_len] for i in ix])
                y = np.where(m > 0, y, -100)
        else:
            xs, ys = [], []
            for _ in range(self.batch_size):
                if rng is None:
                    si = int(np.random.choice(len(self.shards), p=self.shard_probs))
                    off = int(np.random.randint(0, self.max_starts[si]))
                else:
                    si = int(rng.choice(len(self.shards), p=self.shard_probs))
                    off = int(rng.integers(0, self.max_starts[si]))
                sh = self.shards[si]
                xs.append(sh[off : off + self.seq_len])
                yv = sh[off + 1 : off + 1 + self.seq_len].astype(np.int64)
                if self.masks[si] is not None:
                    mv = self.masks[si][off + 1 : off + 1 + self.seq_len]
                    yv = np.where(mv > 0, yv, -100)
                ys.append(yv)
            x = np.stack(xs).astype(np.int64)
            y = np.stack(ys).astype(np.int64)
        xt = torch.from_numpy(x).to(self.device, non_blocking=True)
        yt = torch.from_numpy(y).to(self.device, non_blocking=True)
        return xt, yt


# ---------------------------------------------------------------------------
# Stage 1-5 Ablation Presets (sized cleanly for fast 8GB RTX 3070 iteration)
# ---------------------------------------------------------------------------

def get_preset(name: str, seq_len: int, d_model: int, n_layers: int, n_heads: int, bpw: float) -> RONConfig:
    base = dict(
        vocab_size=50304,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=seq_len,
        ffn_bpw=bpw,
        max_ticks=n_layers + 2,
    )
    # Byte-matched FFN BPW when giving Engram's ~0.63 MB back to the binary FFN:
    # 0.63 MB = 5.28M bits across 6*3*256*704 = 3.24M nominal FFN weights -> +1.63 BPW -> ~1.88 BPW
    base_hi_bpw = {**base, "ffn_bpw": 1.88}
    presets = {
        "stage1_dense": RONConfig(**base, ffn_op="dense", mixer_type="sdpa"),
        "stage1_dense_octonion": RONConfig(**base, ffn_op="dense", ffn_gate="octonion_swiglu", mixer_type="sdpa"),
        "stage1_dense_engram": RONConfig(**base, ffn_op="dense", mixer_type="sdpa", use_engram=True),
        "stage1_dense_hybrid_slim": RONConfig(**base, ffn_op="dense", mixer_type="hybrid_slim", local_window=12, combiner_phiq=True),
        "stage2_littlebit": RONConfig(**base, ffn_op="littlebit", mixer_type="sdpa"),
        "stage2_resbin": RONConfig(**base, ffn_op="resbin", mixer_type="sdpa"),
        "stage2_compose_ab": RONConfig(**base, ffn_op="compose_ab", mixer_type="sdpa"),
        "stage2_res_silu": RONConfig(**base, ffn_op="res_latent_silu", mixer_type="sdpa"),
        "stage2_res_leaky": RONConfig(**base, ffn_op="res_latent_leaky", mixer_type="sdpa"),
        "stage2_res_prelu": RONConfig(**base, ffn_op="res_latent_prelu", mixer_type="sdpa"),
        "stage2_res_smooth_prelu": RONConfig(**base, ffn_op="res_latent_smooth_prelu", mixer_type="sdpa"),
        "stage2_phiq_bin": RONConfig(**base, ffn_op="phiq_bin", mixer_type="sdpa"),
        "stage2_phiq_frozen": RONConfig(**base, ffn_op="phiq_frozen", mixer_type="sdpa"),
        "stage2_phiq_lut": RONConfig(**base, ffn_op="phiq_lut", mixer_type="sdpa"),
        "stage2_phiq_full": RONConfig(**base, ffn_op="phiq_bin", ffn_gate="phiq_glu", mixer_type="sdpa"),
        "stage3_engram": RONConfig(**base, ffn_op="phiq_bin", mixer_type="sdpa", use_engram=True, engram_tensorized=True, engram_dim=128, engram_table_size=65536, engram_lean_gate=False),
        "stage3_engram_direct": RONConfig(**base, ffn_op="phiq_bin", mixer_type="sdpa", use_engram=True, engram_tensorized=False, engram_dim=64, engram_table_size=8192, engram_lean_gate=True),
        "stage3_ffn_matched": RONConfig(**base_hi_bpw, ffn_op="phiq_bin", mixer_type="sdpa", use_engram=False),
        "stage4_sdpa_local": RONConfig(**base, ffn_op="phiq_bin", mixer_type="sdpa_local", local_window=12),
        "stage4_kda_only": RONConfig(**base, ffn_op="phiq_bin", mixer_type="kda"),
        "stage4_csa_only": RONConfig(**base, ffn_op="phiq_bin", mixer_type="csa"),
        "stage4_hybrid": RONConfig(**base, ffn_op="phiq_bin", mixer_type="hybrid", local_window=12, combiner_phiq=True, use_engram=True),
        "stage4_hybrid_slim_plain": RONConfig(**base, ffn_op="phiq_bin", mixer_type="hybrid_slim", local_window=12, combiner_phiq=False, use_engram=False),
        "stage4_hybrid_slim_noeng": RONConfig(**base, ffn_op="phiq_bin", mixer_type="hybrid_slim", local_window=12, combiner_phiq=True, use_engram=False),
        "stage4_hybrid_slim": RONConfig(**base, ffn_op="phiq_bin", mixer_type="hybrid_slim", local_window=12, combiner_phiq=True, use_engram=True),
        "stage5_loop_sdpa": RONConfig(**base, ffn_op="phiq_lut", mixer_type="sdpa", use_engram=False, routing_mode="loop", loop_repeats=2),
        "stage5_dynamic_sdpa": RONConfig(**base, ffn_op="phiq_bin", mixer_type="sdpa", use_engram=False, routing_mode="dynamic", ponder_weight=0.02),
        # Stacked RON v2 presets (combining ALL proven winners: fast PhiQ_LUT + hybrid_slim + direct Engram + optional sync loop)
        "ron_v2_stacked": RONConfig(
            **base,
            ffn_op="phiq_lut",
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_stacked_loop": RONConfig(
            **base,
            ffn_op="phiq_lut",
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="loop",
            loop_repeats=2,
        ),
        # Round 4 RON-MoE presets: 8x PhiQ_LUT binary experts (Top-2 active) + direct Engram
        # At d=384, all 8 experts combined fit in ~3.84 MB (3.5x smaller than 1 dense BF16 FFN!)
        "ron_v3_moe_sdpa": RONConfig(
            **base,
            ffn_op="phiq_lut",
            moe_experts=8,
            moe_top_k=2,
            moe_lb_weight=0.01,
            mixer_type="sdpa",
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v3_moe": RONConfig(
            **base,
            ffn_op="phiq_lut",
            moe_experts=8,
            moe_top_k=2,
            moe_lb_weight=0.01,
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # DeepSeek-style Sub-Bit MoE: 1 always-on shared PhiQ_LUT expert (100% token
        # coverage -> fast binary STE convergence!) + 4 routed experts (Top-1 active)
        "ron_v3_dsmoe": RONConfig(
            **base,
            ffn_op="phiq_lut",
            moe_experts=4,
            moe_top_k=1,
            moe_shared_experts=1,
            moe_lb_weight=0.01,
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Higher-BPW sweet spot: 1.50 BPW PhiQ_LUT (~9.4x smaller FFN than BF16) +
        # vectorized hybrid_slim + 2 MB direct Engram (~10.7 MB non-emb vs 20.2 MB dense!)
        "ron_v2_stacked_1.5bpw": RONConfig(
            **{**base, "ffn_bpw": 1.50},
            ffn_op="phiq_lut",
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Round 5: Full-stack original RON presets
        "ron_v4_kron_phiq": RONConfig(
            **base,
            ffn_op="kron_phiq",
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v4_prim_bank": RONConfig(
            **base,
            ffn_op="prim_bank",
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # RON-Omega: EVERY original idea stacked together!
        # SharedPrimitiveBank (8 batched PhiQ_LUT primitives Top-4 + Kron2L full-rank bulk)
        # + 4-Mixer Heterogeneous Spine (Even: KDA+CSA, Odd: Mamba3+DSA, all + Local12 Phi_q)
        # + Direct Multi-Hash Engram
        "ron_omega": RONConfig(
            **base,
            ffn_op="prim_bank",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_omega_loop": RONConfig(
            **base,
            ffn_op="prim_bank",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=16384,
            engram_lean_gate=True,
            routing_mode="loop",
            loop_repeats=2,
        ),
        "stage1_dense_hetero4": RONConfig(
            **base,
            ffn_op="dense",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
        ),
        # Round 6 (Path A — Trading Precision for Width & Depth, strictly pure RON!):
        # Both are STRICTLY SMALLER than stage1_dense (57.09 MB total / 20.23 MB non-emb)!
        "ron_wide_ffn": RONConfig(
            **{**base, "ffn_mult": 8.0, "ffn_bpw": 0.75},  # 3x wider FFN (h=3072 at d=384)!
            ffn_op="phiq_lut",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,  # 4.00 MB pure direct lookup table + 0.05 MB lean gate
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_wide_deep": RONConfig(
            **{**base, "n_layers": 8, "ffn_mult": 5.3334, "ffn_bpw": 0.75},  # 8L (+33% depth) & 2x wider FFN (h=2048)!
            ffn_op="phiq_lut",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,  # 4.00 MB pure direct lookup table + 0.05 MB lean gate
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_wide_10L": RONConfig(
            **{**base, "n_layers": 10, "ffn_mult": 5.3334, "ffn_bpw": 0.75},  # 10L (+67% depth) & 2x wider FFN (h=2048), still < 56 MB total!
            ffn_op="phiq_lut",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,  # 4.00 MB pure direct lookup table + 0.05 MB lean gate
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Assistant-scale FineWeb-Edu / Cosmopedia calibration presets (designed for d=512-768, seq=512-1024)
        "dense_matched_small": RONConfig(
            **{**base, "ffn_mult": 1.75},
            ffn_op="dense",
            mixer_type="sdpa",
        ),
        "ron_assist_0.75bpw": RONConfig(
            **{**base, "n_layers": max(n_layers, 10), "ffn_mult": 4.0, "ffn_bpw": 0.75},
            ffn_op="phiq_lut",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,  # 8.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_assist_1.25bpw": RONConfig(
            **{**base, "n_layers": max(n_layers, 10), "ffn_mult": 4.0, "ffn_bpw": 1.25},
            ffn_op="phiq_lut",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,  # 8.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_assist_1.5bpw": RONConfig(
            **{**base, "n_layers": max(n_layers, 10), "ffn_mult": 4.0, "ffn_bpw": 1.50},
            ffn_op="phiq_lut",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,  # 8.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Stage B: Strictly matched-layer (8L), matched-mixer (hetero4_slim), matched-Engram (8 MB)
        # FFN Showdown — isolates FFN operator compression cleanly at equal deployed MB (~3.1 MB FFN)!
        "stageB_dense_eng": RONConfig(
            **base,
            ffn_op="dense",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "stageB_ternary_eng": RONConfig(
            **base,
            ffn_op="ternary_158",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "stageB_phiq_matched_eng": RONConfig(
            **{**base, "ffn_mult": 4.0, "ffn_bpw": 1.00},  # Wide h=2048 PhiQ_LUT matched to ~3.2 MB FFN!
            ffn_op="phiq_lut",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "stageB_phiq_lora_eng": RONConfig(
            **{**base, "ffn_bpw": 0.50},  # 0.50 BPW PhiQ_LUT + rank-16 FP16 LoRA matched to ~3.4 MB FFN!
            ffn_op="phiq_lut_lora",
            mixer_type="hetero4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Stage C: Zero-SDPA Latent-Guided Coupled Spine (Even: KDA->DSA, Odd: Mamba-3->CSA)
        # Indexers/selectors peek directly into the paired linear/SSM latent space!
        "stageC_coupled_dense_eng": RONConfig(
            **base,
            ffn_op="dense",
            mixer_type="coupled4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "stageC_coupled_ternary_eng": RONConfig(
            **base,
            ffn_op="ternary_158",
            mixer_type="coupled4_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # RON-v2 Assistant (Evidence-backed culmination of Rounds 1-11):
        # 3:1 Hybrid Spine (3x Coupled KDA->DSA / Mamba3->CSA + Local12 Phi_q : 1x exact SWA-SDPA)
        # + Full-Rank BitNet b1.58 Ternary FFN (10x smaller FFN at +0.069 nats flat!)
        # + 8 MB Direct Multi-Hash Engram Store + Lean Shared Gate
        "ron_v2_assistant": RONConfig(
            **base,
            ffn_op="ternary_158",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_assistant_dense": RONConfig(
            **base,
            ffn_op="dense",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Full-Rank Algebraic Matrix-Product FFN Showdown presets (same ron_v2_3to1 spine + 8M Engram!)
        "ron_v2_monarch": RONConfig(
            **base,
            ffn_op="monarch",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_monarch_phiq": RONConfig(
            **base,
            ffn_op="monarch_phiq",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_hadamard_monarch_phiq": RONConfig(
            **base,
            ffn_op="hadamard_monarch_phiq",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_monarch_ternary_phiq": RONConfig(
            **base,
            ffn_op="monarch_ternary_phiq",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Reversible Construction A (Phi_q) Differentiable Logic Gate FFN Presets
        "ron_v2_no_ffn": RONConfig(
            **base,
            ffn_op="none",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Operator-MoLA v2 (Rank-32 Ternary Shift Experts + Sharp Triadic Reversible Logic Router)
        "ron_v2_mola2_bitnet_add": RONConfig(
            **base,
            ffn_op="mola2_bitnet_add",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_mola2_bitnet_lie": RONConfig(
            **base,
            ffn_op="mola2_bitnet_lie",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_mola2_bitnet_unified": RONConfig(
            **base,
            ffn_op="mola2_bitnet_unified",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_mola2_whlogic_unified": RONConfig(
            **base,
            ffn_op="mola2_whlogic_unified",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Unified Combinatorial Operator-MoLA + Triadic Reversible Phi_q Logic Router presets
        "ron_v2_mola_add": RONConfig(
            **base,
            ffn_op="mola_add",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_mola_lie": RONConfig(
            **base,
            ffn_op="mola_lie",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_mola_unified": RONConfig(
            **base,
            ffn_op="mola_unified",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_wh_spline_6": RONConfig(
            **base,
            ffn_op="wh_spline_6",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_wh_gated_6": RONConfig(
            **base,
            ffn_op="wh_gated_6",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_wh_gated_12": RONConfig(
            **base,
            ffn_op="wh_gated_12",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_wh_logic_deep": RONConfig(
            **base,
            ffn_op="wh_logic_deep",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_hadamard_spline": RONConfig(
            **base,
            ffn_op="hadamard_spline",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_logic_nonrev": RONConfig(
            **base,
            ffn_op="logic_nonrev",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_logic_pure": RONConfig(
            **base,
            ffn_op="logic_pure",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_logic_triadic": RONConfig(
            **base,
            ffn_op="logic_triadic",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_logic_hybrid": RONConfig(
            **base,
            ffn_op="logic_hybrid",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_logic_hybrid_q1": RONConfig(
            **base,
            ffn_op="logic_hybrid_q1",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # Tier-2 / Tier-3 Cloud Assistant Presets (SmolLM-135M & 320M class!)
        "ron_v2_135m": RONConfig(
            **{**base, "d_model": 768, "n_layers": 12, "n_heads": 12, "max_seq_len": max(seq_len, 1024)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=131072,  # 16.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_320m": RONConfig(
            **{**base, "d_model": 1024, "n_layers": 16, "n_heads": 16, "max_seq_len": max(seq_len, 2048)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_500m": RONConfig(
            **{**base, "d_model": 1280, "n_layers": 20, "n_heads": 20, "max_seq_len": max(seq_len, 2048)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            routing_mode="static",
        ),
        "ron_v2_500m_dense": RONConfig(
            **{**base, "d_model": 1280, "n_layers": 20, "n_heads": 20, "max_seq_len": max(seq_len, 2048)},
            ffn_op="dense",
            mixer_type="ron_v2_3to1",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            routing_mode="static",
        ),
        # 24-Layer Bookend + Mid-Sync GQA Hybrid Presets:
        # - 4 Full Causal GQA layers at [0, 11, 12, 23] (first, middle 2, last)
        # - 10 Coupled Mamba-3 -> CSA layers on remaining even layers [2, 4, 6, 8, 10, 14, 16, 18, 20, 22]
        # - 10 Coupled KDA -> DSA layers on remaining odd layers  [1, 3, 5, 7, 9, 13, 15, 17, 19, 21]
        # - 6 Engram injections on first 6 even layers [0, 2, 4, 6, 8, 10]
        "ron_v2_24l_small": RONConfig(
            **{**base, "d_model": 512, "n_layers": 24, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,  # 8.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        "ron_v2_24l_460m": RONConfig(
            **{**base, "d_model": 1152, "n_layers": 24, "n_heads": 18, "n_kv_heads": 6, "max_seq_len": max(seq_len, 2048)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        "ron_v2_24l_500m": RONConfig(
            **{**base, "d_model": 1280, "n_layers": 24, "n_heads": 20, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        "ron_v2_24l_500m_dense": RONConfig(
            **{**base, "d_model": 1280, "n_layers": 24, "n_heads": 20, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            ffn_op="dense",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        # Twin-Half + Bookend GQA Looped 500M-Class Presets (12 phys -> 24 eff at wider d=1536, OR 24 phys -> 48 eff at d=1280)
        "ron_v2_twin12_500m": RONConfig(
            **{**base, "d_model": 1536, "n_layers": 12, "n_heads": 24, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        "ron_v2_twin12_1792": RONConfig(
            **{**base, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        "ron_v2_twin12_2048": RONConfig(
            **{**base, "d_model": 2048, "n_layers": 12, "n_heads": 32, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        # =========================================================================
        # RON-v4 Flagship Production Presets (Verified Rounds 31–39):
        # Quad-Triad 4x[GQA/Weyl-MLA -> KDA/GDA -> MultiResSlidingConvCSA] x 2
        # + Visit-Conditioned Quaternion 0.396-BPW FFN (2x width at HALF FFN bytes!)
        # + Direct Multi-Hash Engram + Fused Triton Phi_q Hyperoperation Residuals
        # =========================================================================
        "ron_v4_quad12_512": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="quat_0396",
            ffn_mult=5.25,  # h = 2688 (2x BitNet width, 2.45 MB FFN total)
            mixer_type="ron_v4_quad",
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        "ron_v4_quad12_512_mla": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="quat_0396",
            ffn_mult=5.25,  # h = 2688 (2.45 MB FFN)
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=64,  # 4x smaller GQA KV cache (4,009 tok/s, 5.5973 CE)
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        "ron_v4_quad12_1792": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            ffn_op="quat_0396",
            ffn_mult=5.3572,  # h = 9600 (2x BitNet width, ONLY 29.6 MB FFN -> 477.1 MB total deployed!)
            mixer_type="ron_v4_quad",
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        "ron_v4_quad12_1792_mla": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            ffn_op="quat_0396",
            ffn_mult=5.3572,  # h = 9600 (29.6 MB FFN -> 471.9 MB total deployed!)
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=128,  # 4x smaller GQA KV cache (28x smaller than MHA!)
            kda_chunk_size=32,
            gda_chunk_size=16,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        # =========================================================================
        # RON-v5 Post-Transformer Flagship Production Presets (Rounds 40–52 Verified):
        # Unified Primate-PFC `120U` Spatio-Temporal Coupled Quad-Triad Block
        # (`Weyl+DFT -> [Herm+PhiQ <-> Steerable Weyl-MLA/KDA/GDA/CSA -> Quat] -> Split-Quat`)
        # + Round 52 2.0x Asymmetric FFN (2x Weyl/Quat/Split, 1x Herm+PhiQ steering hub!)
        # + Full Triton v5/GDA/Weyl8/PhiQ Suite (1.40x faster than unfused 1.0x R49-3!) + 0.00e+00 R=2->4!
        # Round 52 d=512 #1: 5.5443 CE (255.78 PPL, -5.14 PPL vs 1.0x!) | Round 50 30M Duel: beats 8L & 24L BF16 Llama!
        # =========================================================================
        "ron_v5_post120u_512": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            block_type="post_transformer_120u",
            v5_h_weyl=2688,
            v5_h_herm=672,   # Lean 1.0x steering hub (executed 2x/block)
            v5_h_quad=1344,  # 2.0x Quat + Split-Quat (executed 1x/block -> 4.30 MB FFN, 5.5443 CE / 255.78 PPL!)
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=64,  # 4x smaller GQA KV cache
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        "ron_v5_post120u_1792": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            block_type="post_transformer_120u",
            v5_h_weyl=9600,
            v5_h_herm=2400,  # Lean 1.0x Herm+PhiQ reciprocal hub (2x/block)
            v5_h_quad=4800,  # 21,600 total nominal width across 4 algebras in ~51.5 MB FFN (~495 MB deployed!)
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=128,  # 4x smaller GQA KV cache (28x smaller than MHA!)
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,  # 32.00 MB direct multi-hash Engram table
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
        ),
        # RON-v5 + 1-launch Fused 8D Hurwitz Octonion-SwiGLU on Quat/Split heads (non-depth regime: -0.0075 nats, -40 MB VRAM, 0 extra params)
        "ron_v5_post120u_512_oct": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            block_type="post_transformer_120u",
            v5_h_weyl=2688,
            v5_h_herm=672,
            v5_h_quad=1344,
            v5_octonion_gate=True,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=64,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        # RON-v5.6 Flagship Champion (9-Arm Macro-Loop Duel Winner):
        # 2x Looped Mid-CSA Hex-6 Macro-Blocks: [MLA -> GDA -> KDA -> CSA -> KDA -> KDA] x 2 (12 -> 24 eff. layers)
        # Beats Quad-Triad by -8.9 PPL, -0.024 Mean BPB, -0.055 Math BPB, -0.020 OOD Python BPB, & better CopyGain
        # while cutting long-context KV cache in HALF (1.75 vs 3.50 KB/tok @ d=1792, ~56x smaller than 24L MHA)!
        "ron_v56_hex6d_512": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            block_type="post_transformer_120u",
            v5_h_weyl=2688,
            v5_h_herm=672,
            v5_h_quad=1344,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=64,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="macro_loop",
            macro_block_pattern=("mla", "gda", "kda", "csa", "kda", "kda"),
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
            depth_trajectory_mode="causal_nilp8",
        ),
        "ron_v56_hex6d_1792": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            block_type="post_transformer_120u",
            v5_h_weyl=9600,
            v5_h_herm=2400,
            v5_h_quad=4800,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=128,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="macro_loop",
            macro_block_pattern=("mla", "gda", "kda", "csa", "kda", "kda"),
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
            depth_trajectory_mode="causal_nilp8",
        ),
        # RON-v5.6 4-GDA Co-Champion Sibling: [MLA -> GDA -> KDA -> CSA -> GDA -> KDA] x 2 (best Mean BPB 2.7517, best CopyGain -0.1059)
        "ron_v56_hex6c_512": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            block_type="post_transformer_120u",
            v5_h_weyl=2688,
            v5_h_herm=672,
            v5_h_quad=1344,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=64,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="macro_loop",
            macro_block_pattern=("mla", "gda", "kda", "csa", "gda", "kda"),
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
            depth_trajectory_mode="causal_nilp8",
        ),
        "ron_v56_hex6c_1792": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            block_type="post_transformer_120u",
            v5_h_weyl=9600,
            v5_h_herm=2400,
            v5_h_quad=4800,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=128,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="macro_loop",
            macro_block_pattern=("mla", "gda", "kda", "csa", "gda", "kda"),
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
            depth_trajectory_mode="causal_nilp8",
        ),
        # RON-v5.5 Quad-Triad Reference: RON-v5 + 5D 1-Launch Nilpotent (I - Q(K))^-1 Causal Macro-Depth (75.50 PPL @ 30M tokens)
        # Note: v5_octonion_gate stays False inside causal_nilp8 (stack verification: 6.1620 vs 6.1702 with octonion stacked).
        "ron_v55_post120u_512": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            block_type="post_transformer_120u",
            v5_h_weyl=2688,
            v5_h_herm=672,
            v5_h_quad=1344,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=64,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
            depth_trajectory_mode="causal_nilp8",
        ),
        "ron_v55_post120u_1792": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            block_type="post_transformer_120u",
            v5_h_weyl=9600,
            v5_h_herm=2400,
            v5_h_quad=4800,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=128,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
            depth_trajectory_mode="causal_nilp8",
        ),
        # Backwards-compatible aliases upgraded from causal_kgram -> 4-way Pareto dominant causal_nilp8
        "ron_v5_post120u_512_depth": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            block_type="post_transformer_120u",
            v5_h_weyl=2688,
            v5_h_herm=672,
            v5_h_quad=1344,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=64,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=65536,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
            depth_trajectory_mode="causal_nilp8",
        ),
        "ron_v5_post120u_1792_depth": RONConfig(
            **{**base, "vocab_size": 49152, "d_model": 1792, "n_layers": 12, "n_heads": 28, "n_kv_heads": 4, "max_seq_len": max(seq_len, 2048)},
            block_type="post_transformer_120u",
            v5_h_weyl=9600,
            v5_h_herm=2400,
            v5_h_quad=4800,
            mixer_type="ron_v4_quad_mla",
            mla_kv_latent_dim=128,
            kda_chunk_size=64,
            gda_chunk_size=32,
            gda_shared_rot_plane=True,
            mres_local_w=16,
            mres_strides=(8, 16),
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=262144,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="quad_triad",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=64,
            depth_trajectory_mode="causal_nilp8",
        ),
        # Round 21: 24-Layer Bookend GQA Looping Topology Shootout (d=384, H=6/2 3:1 GQA, 4 MB Engram)
        # Compares Static 24L vs Micro-Loop (12L->24), Full-Core Loop (14L->26),
        # Iso-Compute Twin-Half Loop (14L->24), Upper Reasoning Loop (24L->36), and Deep Twin-Half Loop (24L->44).
        "loop24_static": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
        ),
        "loop24_micro12": RONConfig(
            **{**base, "d_model": 384, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="micro",
            loop_repeats=2,
            max_visits=2,
        ),
        "loop24_full14": RONConfig(
            **{**base, "d_model": 384, "n_layers": 14, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="middle",
            loop_repeats=2,
            max_visits=2,
        ),
        "loop24_twin14": RONConfig(
            **{**base, "d_model": 384, "n_layers": 14, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin",
            loop_repeats=2,
            max_visits=2,
        ),
        "loop24_upper24": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="upper",
            loop_repeats=2,
            max_visits=2,
        ),
        "loop24_twin24": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin",
            loop_repeats=2,
            max_visits=2,
        ),
        "loop24_twin24_damped": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin",
            loop_repeats=2,
            loop_pass2_init=0.1,
            max_visits=2,
        ),
        "loop24_twinfull12": RONConfig(
            **{**base, "d_model": 384, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=0.1,
            max_visits=2,
        ),
        "loop24_twinfull24": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=0.1,
            max_visits=2,
        ),
        # Round 22: 24-Layer Depth-Stabilization & Construction A (Phi_q) Residual Gating Shootout
        "res22_static12": RONConfig(
            **{**base, "d_model": 384, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="plain",
        ),
        "res22_24l_scaled": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="scaled",
        ),
        "res22_24l_phiqfold": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="phiq_depthfold",
        ),
        "res22_24l_siggate": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="sigmoid_gate",
            residual_gate_rank=32,
        ),
        "res22_24l_phiqres": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="static",
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        # Round 23: Clean check of Twin-Half + Bookend GQA (`twin_full`) with proper 1/sqrt(2*L_eff) scaling on BOTH passes!
        "res23_twinfull12_scaled": RONConfig(
            **{**base, "d_model": 384, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="scaled",
        ),
        "res23_twinfull24_scaled": RONConfig(
            **{**base, "d_model": 384, "n_layers": 24, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="scaled",
        ),
        "res23_twinfull12_phiq": RONConfig(
            **{**base, "d_model": 384, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        # Round 24: Width-vs-Depth (iso-param d=512 12L Twin-Full vs d=384 24L Static) + Deep Loop Sweep (R=2, 4, 8)
        "res24_twin12_d512_r2": RONConfig(
            **{**base, "d_model": 512, "n_layers": 12, "n_heads": 8, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=2,
            loop_pass2_init=1.0,
            max_visits=2,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        "res24_twin12_r4_phiq": RONConfig(
            **{**base, "d_model": 384, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=4,
            loop_pass2_init=1.0,
            max_visits=4,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        "res24_twin12_r8_phiq": RONConfig(
            **{**base, "d_model": 384, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2, "max_seq_len": max(seq_len, 512)},
            ffn_op="ternary_158",
            mixer_type="ron_v2_bookend_gqa",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            engram_tensorized=False,
            engram_dim=64,
            engram_table_size=32768,
            engram_lean_gate=True,
            engram_layers=[0, 2, 4, 6, 8, 10],
            routing_mode="loop",
            loop_mode="twin_full",
            loop_repeats=8,
            loop_pass2_init=1.0,
            max_visits=8,
            residual_mode="phiq_hyperop",
            residual_gate_rank=32,
        ),
        "stage5_full": RONConfig(
            **base,
            ffn_op="phiq_bin",
            ffn_gate="phiq_glu",
            mixer_type="hybrid_slim",
            local_window=12,
            combiner_phiq=True,
            use_engram=True,
            routing_mode="dynamic",
            ponder_weight=0.02,
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(presets.keys())}")
    return presets[name]


@torch.no_grad()
def inspect_learned_slopes(model: RONModel) -> Dict[str, float]:
    """Summarize learned negative/positive slopes for PhiQ / PReLU / SmoothPReLU."""
    from ron.operators import PhiQBinaryLinear, ResLatentPReLULinear, ResLatentSmoothPReLULinear

    neg_all, pos_all, qin_all, qout_all = [], [], [], []
    for m in model.modules():
        if isinstance(m, PhiQBinaryLinear) and m.transitions is not None:
            for tr in m.transitions:
                qi, qo = tr.get_ranks(0)
                qin_all.append(qi.detach().float().reshape(-1))
                qout_all.append(qo.detach().float().reshape(-1))
                neg_all.append((qo / qi).detach().float().reshape(-1))
                pos_all.append(((1.0 - qo) / (1.0 - qi)).detach().float().reshape(-1))
        elif isinstance(m, (ResLatentPReLULinear, ResLatentSmoothPReLULinear)):
            neg_all.append(m.neg_slope[0].detach().float().reshape(-1))
            pos_all.append(m.pos_slope[0].detach().float().reshape(-1))

    if not neg_all:
        return {}
    neg = torch.cat(neg_all)
    pos = torch.cat(pos_all)
    info = {
        "slope_neg_mean": float(neg.mean().item()),
        "slope_neg_std": float(neg.std().item()),
        "slope_pos_mean": float(pos.mean().item()),
        "slope_pos_std": float(pos.std().item()),
    }
    if qin_all:
        qi = torch.cat(qin_all)
        qo = torch.cat(qout_all)
        info["q_in_mean"] = float(qi.mean().item())
        info["q_in_std"] = float(qi.std().item())
        info["q_out_mean"] = float(qo.mean().item())
        info["q_out_std"] = float(qo.std().item())
    return info


@torch.no_grad()
def evaluate(model: RONModel, val_loader: MemmapLoader, eval_batches: int, amp_dtype: Optional[torch.dtype]) -> Tuple[float, Dict[str, float]]:
    model.eval()
    rng = np.random.default_rng(12345)
    ce_losses = []
    tick_vals = []
    for _ in range(eval_batches):
        x, y = val_loader.sample_batch(rng=rng)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, _, stats = model(x, y, return_logits=False)
        else:
            _, _, stats = model(x, y, return_logits=False)
        ce_losses.append(stats["ce_loss"])
        tick_vals.append(stats["avg_ticks"])
    model.train()
    mean_ce = float(np.mean(ce_losses))
    return mean_ce, {"val_ce": mean_ce, "val_ppl": math.exp(min(mean_ce, 20.0)), "val_ticks": float(np.mean(tick_vals))}


def run_experiment(
    name: str,
    cfg: RONConfig,
    train_bin: Path,
    val_bin: Path,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    eval_every: int,
    eval_batches: int,
    device: torch.device,
    seed: int = 42,
    use_compile: bool = False,
    use_cudagraph: bool = False,
    min_lr_ratio: float = 0.1,
    schedule: str = "cosine",
    decay_frac: float = 0.10,
    save_dir: Optional[Path] = None,
    save_every: int = 0,
    save_opt: bool = False,
    resume_ckpt: Optional[Path] = None,
    resume_full_train: bool = False,
    tokenizer_name: str = "gpt2",
    wrap_mola: bool = False,
    mola_experts: int = 8,
    mola_rank: int = 64,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
    ddp_local_rank: int = 0,
    optimizer_name: str = "adamw",
    use_bf16_params: bool = False,
    use_ternary_cache: bool = False,
) -> Dict[str, float]:
    is_main = ddp_rank == 0
    torch.manual_seed(seed + 1000 * ddp_rank)
    np.random.seed(seed + 1000 * ddp_rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 1000 * ddp_rank)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    raw_model = RONModel(cfg).to(device)
    loaded_ckpt = None
    wrapped_mola_meta = None
    if resume_ckpt is not None:
        loaded_ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        if loaded_ckpt.get("wrapped_mola") is not None:
            wm = loaded_ckpt["wrapped_mola"]
            raw_model.wrap_with_mola(
                n_experts=wm["n_experts"], expert_rank=wm["expert_rank"],
                shift_precision=wm.get("shift_precision", "bf16"), freeze_base=False,
            )
            raw_model = raw_model.to(device)
            wrapped_mola_meta = wm
        raw_model.load_state_dict(loaded_ckpt["model_state_dict"])
        mode_tag = "resume-train" if resume_full_train else "resume-weights"
        if is_main:
            print(f"  [{mode_tag}] Loaded {resume_ckpt} (step={loaded_ckpt.get('step', '?')}, val_ce={loaded_ckpt.get('val_ce', 0):.3f})")
    if wrap_mola and wrapped_mola_meta is None:
        n_mola = raw_model.wrap_with_mola(
            n_experts=mola_experts, expert_rank=mola_rank, shift_precision="bf16", freeze_base=True
        )
        raw_model = raw_model.to(device)
        wrapped_mola_meta = {"n_experts": mola_experts, "expert_rank": mola_rank, "shift_precision": "bf16"}
        if is_main:
            print(f"  [mola] Wrapped frozen base with BF16 OperatorMoLAv2FFN (M={mola_experts}, r={mola_rank}, trainable={n_mola/1e6:.2f}M)")
    summary = raw_model.honest_summary()
    bf16_active = bool(use_bf16_params and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if bf16_active:
        raw_model = raw_model.to(device=device, dtype=torch.bfloat16)
    n_cached_tern = 0
    if use_ternary_cache and device.type == "cuda":
        from ron.heisenberg import enable_ternary_cache

        n_cached_tern = enable_ternary_cache(
            raw_model,
            dtype=torch.bfloat16 if (bf16_active or torch.cuda.is_bf16_supported()) else torch.float32,
            use_cudagraph=(ddp_world_size == 1),
        )
    model: nn.Module = torch.compile(raw_model) if (use_compile and device.type == "cuda") else raw_model
    if ddp_world_size > 1:
        model = DDP(model, device_ids=[ddp_local_rank], find_unused_parameters=False)

    # Use higher LR (zero weight decay) for binary shadow weights & discrete logic-gate logits
    bin_params, logic_params, other_params = [], [], []
    for pname, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("tt_logits", "q_logit")):
            logic_params.append(p)
        elif any(k in pname for k in ("B_i", "B_o", "B_mid", "B_lat", "B_ternary", ".U.", ".V.", "A_factors", "B_factors")):
            bin_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": lr, "weight_decay": 0.05})
    if bin_params:
        param_groups.append({"params": bin_params, "lr": lr * 3.0, "weight_decay": 0.0})
    if logic_params:
        param_groups.append({"params": logic_params, "lr": lr * 15.0, "weight_decay": 0.0})

    if optimizer_name == "rgoa_ns" and device.type == "cuda":
        from optimizers.rgoa.rgoa_ns import RGOANSOptimizer

        opt: torch.optim.Optimizer = RGOANSOptimizer(param_groups, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    if n_cached_tern > 0:
        from ron.heisenberg import refresh_ternary_cache

        if hasattr(opt, "register_post_step_hook"):
            opt.register_post_step_hook(lambda m=raw_model: refresh_ternary_cache(m))
    warmup = max(10, min(steps // 10, 500))
    decay_steps = int(round(steps * max(0.0, min(decay_frac, 0.9))))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "wsd":
            # Warmup -> Stable (1.0x LR) -> Decay (linear/cosine cooldown over final decay_frac)
            if decay_steps <= 0 or step < (steps - decay_steps):
                return 1.0
            d_prog = (step - (steps - decay_steps)) / max(1, decay_steps)
            return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, d_prog)))
        prog = (step - warmup) / max(1, steps - warmup)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    start_step = 0
    best_val_ce = float("inf")
    if resume_full_train and loaded_ckpt is not None:
        if "optimizer_state_dict" in loaded_ckpt:
            opt.load_state_dict(loaded_ckpt["optimizer_state_dict"])
            print(f"  [resume-train] Restored {optimizer_name} optimizer state cleanly.")
        start_step = int(loaded_ckpt.get("step", 0))
        best_val_ce = float(loaded_ckpt.get("best_val_ce", loaded_ckpt.get("val_ce", float("inf"))))
        if "rng_seed_offset" in loaded_ckpt:
            np.random.seed(seed + int(loaded_ckpt["rng_seed_offset"]))
            torch.manual_seed(seed + int(loaded_ckpt["rng_seed_offset"]))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult, last_epoch=start_step - 1 if start_step > 0 else -1)

    amp_dtype = None
    if device.type == "cuda" and not bf16_active:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    train_loader = MemmapLoader(train_bin, cfg.max_seq_len, batch_size, device)
    val_loader = MemmapLoader(val_bin, cfg.max_seq_len, batch_size, device)

    eng_str = (
        f" | eng={summary['engram_table_mb']:.2f}+{summary['engram_gate_mb']:.2f}MB"
        if cfg.use_engram
        else ""
    )
    moe_str = f" | moe={cfg.moe_experts}xT{cfg.moe_top_k}" if cfg.moe_experts > 1 else ""
    depth_str = f" | depth={cfg.depth_trajectory_mode}" if cfg.depth_trajectory_mode != "none" else ""
    gate_str = f" | gate={cfg.ffn_gate}" if cfg.ffn_gate != "swiglu" else ""
    v5_oct_str = " | v5_oct=1" if cfg.v5_octonion_gate else ""
    if is_main:
        print(f"\n=== [{name}] params={summary['trainable_params']/1e6:.2f}M | "
              f"deployed={summary['deployed_mb']:.2f}MB (ffn={summary['ffn_deployed_mb']:.2f}MB) | "
              f"ffnBPW={summary['ffn_bpw_raw']:.2f}/{summary['ffn_bpw_total']:.2f}{moe_str}{eng_str}{depth_str}{gate_str}{v5_oct_str} | "
              f"mixer={cfg.mixer_type} | route={cfg.routing_mode} | world={ddp_world_size} ===")

    tokens_per_step = batch_size * grad_accum * cfg.max_seq_len * ddp_world_size
    last_stats: Dict[str, float] = {}
    ponder_warmup = max(1, steps // 4)

    # Optional CUDA Graph capture for fwd+bwd (single-GPU fast path; DDP uses eager/compile + no_sync)
    can_graph = (
        use_cudagraph
        and ddp_world_size == 1
        and device.type == "cuda"
        and cfg.routing_mode in ("static", "loop")
        and cfg.moe_experts <= 1
        and not cfg.grad_checkpoint
    )
    cg = None
    static_x = None
    static_y = None
    static_ce = None
    if can_graph:
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
        static_x = torch.zeros((batch_size, cfg.max_seq_len), dtype=torch.long, device=device)
        static_y = torch.zeros((batch_size, cfg.max_seq_len), dtype=torch.long, device=device)
        scale = 1.0 / grad_accum
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        _, loss_w, stats_w = model(static_x, static_y, sync_stats=False, return_logits=False)
                        (loss_w * scale).backward()
                else:
                    _, loss_w, stats_w = model(static_x, static_y, sync_stats=False, return_logits=False)
                    (loss_w * scale).backward()
                del loss_w, stats_w
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        cg = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(cg):
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss_g, stats_g = model(static_x, static_y, sync_stats=False, return_logits=False)
                    (loss_g * scale).backward()
            else:
                _, loss_g, stats_g = model(static_x, static_y, sync_stats=False, return_logits=False)
                (loss_g * scale).backward()
        static_ce = stats_g["ce_tensor"]
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        print(
            f"  [accel] CUDA Graph captured (fwd+bwd + fused Triton + {optimizer_name} | "
            f"bf16_params={bf16_active}, ternary_cache={n_cached_tern}, chunked_ce=True)"
        )

    t_start = time.perf_counter()
    curve: List[Dict[str, float]] = []
    ckpt_path = None
    latest_ckpt_path = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / f"{name}_s{seed}.pt"
        latest_ckpt_path = save_dir / f"{name}_s{seed}_latest.pt"

    def _save_ckpt(target_path: Optional[Path], step_idx: int, val_ce: float, val_ppl: float, include_opt: bool = False) -> None:
        if target_path is None or not is_main:
            return
        payload = {
            "preset": name,
            "tokenizer": tokenizer_name,
            "seed": seed,
            "step": step_idx,
            "val_ce": val_ce,
            "val_ppl": val_ppl,
            "best_val_ce": best_val_ce,
            "rng_seed_offset": step_idx,
            "cfg": asdict(cfg),
            "summary": summary,
            "wrapped_mola": wrapped_mola_meta,
            "model_state_dict": raw_model.state_dict(),
        }
        if include_opt:
            payload["optimizer_state_dict"] = opt.state_dict()
        torch.save(payload, target_path)

    steps_run = 0
    for step in range(start_step + 1, steps + 1):
        steps_run += 1
        need_log = (step % eval_every == 0 or step == steps)
        step_ce = 0.0
        if cg is not None:
            opt.zero_grad(set_to_none=False)
            for _ in range(grad_accum):
                x, y = train_loader.sample_batch()
                static_x.copy_(x)
                static_y.copy_(y)
                cg.replay()
                if need_log:
                    step_ce += float(static_ce.item()) / grad_accum
        else:
            opt.zero_grad(set_to_none=True)
            ponder_scale = min(1.0, max(0.0, (step - ponder_warmup // 2) / float(ponder_warmup)))
            for ga_i in range(grad_accum):
                x, y = train_loader.sample_batch()
                sync_ctx = model.no_sync() if (ddp_world_size > 1 and ga_i < grad_accum - 1) else nullcontext()
                with sync_ctx:
                    if amp_dtype is not None:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            _, loss, stats = model(x, y, ponder_scale=ponder_scale, sync_stats=need_log, return_logits=False)
                            loss = loss / grad_accum
                    else:
                        _, loss, stats = model(x, y, ponder_scale=ponder_scale, sync_stats=need_log, return_logits=False)
                        loss = loss / grad_accum
                    loss.backward()
                if need_log:
                    step_ce += stats.get("ce_loss", 0.0) / grad_accum
                    last_stats = stats

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if n_cached_tern > 0 and not hasattr(opt, "register_post_step_hook"):
            from ron.heisenberg import refresh_ternary_cache

            refresh_ternary_cache(raw_model)
        sched.step()

        if need_log:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            tok_s = (steps_run * tokens_per_step) / max(elapsed, 1e-6)
            _, vstats = evaluate(raw_model, val_loader, eval_batches, amp_dtype)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
            extra = ""
            if "moe_max_load" in last_stats:
                extra += f" | moe_max={last_stats['moe_max_load']:.2f}"
            if cfg.routing_mode == "dynamic":
                eh = last_stats.get("exit_hist", [])
                extra += (
                    f" | ticks={last_stats.get('avg_ticks', 0):.2f} "
                    f"loop={last_stats.get('loop_back_rate', 0):.2f} "
                    f"skip={last_stats.get('skip_rate', 0):.2f} "
                    f"exits={eh}"
                )
            cur_lr = opt.param_groups[0]["lr"]
            if is_main:
                print(
                    f"  step {step:4d}/{steps} | lr={cur_lr:.2e} | train_ce={step_ce:.3f} | "
                    f"val_ce={vstats['val_ce']:.3f} (ppl={vstats['val_ppl']:6.1f}) | "
                    f"{tok_s:7.0f} tok/s | vram={peak_mb:5.0f}MB{extra}",
                    flush=True,
                )
            curve.append({
                "step": step,
                "tokens": step * tokens_per_step,
                "lr": float(cur_lr),
                "train_ce": float(step_ce),
                "val_ce": float(vstats["val_ce"]),
                "val_ppl": float(vstats["val_ppl"]),
                "tok_s": float(tok_s),
            })
            if ckpt_path is not None and vstats["val_ce"] < best_val_ce:
                best_val_ce = vstats["val_ce"]
                _save_ckpt(ckpt_path, step, vstats["val_ce"], vstats["val_ppl"], include_opt=save_opt)
            if latest_ckpt_path is not None and (save_every > 0 and step % save_every == 0):
                _save_ckpt(latest_ckpt_path, step, vstats["val_ce"], vstats["val_ppl"], include_opt=True)
        elif latest_ckpt_path is not None and (save_every > 0 and step % save_every == 0):
            _save_ckpt(latest_ckpt_path, step, best_val_ce, math.exp(min(best_val_ce, 20.0)), include_opt=True)

    elapsed = time.perf_counter() - t_start
    tok_s = (max(steps_run, 1) * tokens_per_step) / max(elapsed, 1e-6)
    _, final_v = evaluate(raw_model, val_loader, eval_batches, amp_dtype)
    if ckpt_path is not None and final_v["val_ce"] <= best_val_ce:
        best_val_ce = final_v["val_ce"]
        _save_ckpt(ckpt_path, steps, final_v["val_ce"], final_v["val_ppl"], include_opt=save_opt)
    if latest_ckpt_path is not None and (save_every > 0 or save_opt):
        _save_ckpt(latest_ckpt_path, steps, final_v["val_ce"], final_v["val_ppl"], include_opt=True)
    if ckpt_path is not None and is_main:
        print(f"  [ckpt] Saved best checkpoint (val_ce={best_val_ce:.3f}) -> {ckpt_path}")
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    slope_info = inspect_learned_slopes(raw_model)
    if slope_info:
        q_str = (
            f" | q_in={slope_info['q_in_mean']:.3f}±{slope_info['q_in_std']:.3f} "
            f"q_out={slope_info['q_out_mean']:.3f}±{slope_info['q_out_std']:.3f}"
            if "q_in_mean" in slope_info
            else ""
        )
        print(
            f"  [slopes] neg={slope_info['slope_neg_mean']:.3f}±{slope_info['slope_neg_std']:.3f} | "
            f"pos={slope_info['slope_pos_mean']:.3f}±{slope_info['slope_pos_std']:.3f}{q_str}"
        )

    result = {
        "name": name,
        "seed": seed,
        "val_ce": final_v["val_ce"],
        "val_ppl": final_v["val_ppl"],
        "val_ticks": final_v["val_ticks"],
        "tok_s": tok_s,
        "peak_vram_mb": peak_mb,
        "wall_s": elapsed,
        "curve": curve,
        **slope_info,
        **summary,
    }
    del cg, static_x, static_y, static_ce, model, raw_model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="RON v1 fast training & ablation runner")
    parser.add_argument("--preset", type=str, default="stage1_dense")
    parser.add_argument("--sweep", action="store_true", help="Run core Stage 1-5 ablation sweep")
    parser.add_argument("--dataset", type=str, default="wikitext2", choices=["wikitext2", "tinystories", "shakespeare"])
    parser.add_argument("--data-dir", type=str, default=None, help="Optional dir with custom train.bin & val.bin")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--bpw", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "rgoa_ns"], help="Optimizer: fused AdamW or RGOANSOptimizer (4.07 B/p Kronecker NS-6 + Simplex-Gram)")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated seeds, e.g. 42,43,44")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (Inductor + Triton)")
    parser.add_argument("--cudagraph", action="store_true", help="Capture fwd+bwd in a CUDA Graph (4-5.5x faster on Windows)")
    parser.add_argument("--bf16-params", action="store_true", help="Store model params in native BF16 with FP32 master sync in RGOA-NS (halves DDP grad traffic, eliminates autocast casts)")
    parser.add_argument("--ternary-cache", action="store_true", help="Cache expanded ternary W_exp_raw per optimizer step (eliminates 87-97% of ternary expansions across visits & grad_accum)")
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable block-level gradient checkpointing (saves VRAM for d>=512)")
    parser.add_argument("--resume", type=str, default=None, help="Load model weights only from .pt checkpoint (for mid-train/SFT)")
    parser.add_argument("--resume-train", type=str, default=None, help="Crash-safe resume: restores weights, AdamW state, and exact step")
    parser.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "wsd"], help="LR schedule: cosine or WSD (Warmup-Stable-Decay)")
    parser.add_argument("--decay-frac", type=float, default=0.10, help="WSD final cooldown fraction (0.0 = stay flat for open-ended pretrain)")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Final LR ratio (e.g. 0.01 for cooldown)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save best/latest model checkpoints (.pt)")
    parser.add_argument("--save-every", type=int, default=0, help="Save crash-safe _latest.pt (with optimizer) every N steps")
    parser.add_argument("--save-opt", action="store_true", help="Include AdamW optimizer state in saved checkpoints")
    parser.add_argument("--tokenizer", type=str, default=None, choices=["gpt2", "smollm2", "ron_hankel_v3"], help="Override tokenizer (auto-detected from data-dir/meta.json)")
    parser.add_argument("--rope-base", type=float, default=None, help="Override RoPE theta base (e.g. 500000 for 8K extension)")
    parser.add_argument("--depth-trajectory-mode", type=str, default=None, choices=["none", "causal_kgram", "causal_nilp8"], help="Override Causal Macro-Depth mode (causal_nilp8 = promoted 5D 1-launch nilpotent resolver)")
    parser.add_argument("--macro-block-pattern", type=str, default=None, help="Optional comma-separated macro-loop mixer pattern (e.g. mla,gda,kda,csa,kda,kda); sets loop_mode=macro_loop")
    parser.add_argument("--ffn-gate", type=str, default=None, choices=["swiglu", "phiq_glu", "octonion_swiglu", "shifted_log_glu"], help="Override standard FFN gate (octonion_swiglu = 1-launch fused 8D Hurwitz Octonion-SwiGLU)")
    parser.add_argument("--v5-octonion-gate", action="store_true", help="Enable 1-launch fused 8D Hurwitz Octonion-SwiGLU on RON-v5 Quat/Split heads (best on non-depth RON-v5)")
    parser.add_argument("--wrap-mola", action="store_true", help="Phase 3: freeze resumed base & wrap FFNs in BF16 OperatorMoLAv2FFN")
    parser.add_argument("--mola-experts", type=int, default=8)
    parser.add_argument("--mola-rank", type=int, default=64)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    ddp_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp_rank = int(os.environ.get("RANK", "0"))
    ddp_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = ddp_rank == 0
    if ddp_world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(ddp_local_rank)
            device = torch.device("cuda", ddp_local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    ds_label = args.data_dir if args.data_dir else args.dataset
    if is_main:
        print(f"RON Trainer | device={device} | world={ddp_world_size} | dataset={ds_label}")
        if device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(device)}")

    data_meta = {}
    if args.data_dir:
        train_bin = Path(args.data_dir) / "train.bin"
        val_bin = Path(args.data_dir) / "val.bin"
        meta_file = Path(args.data_dir) / "meta.json"
        if meta_file.exists():
            data_meta = json.loads(meta_file.read_text())
    else:
        train_bin, val_bin = prepare_dataset(args.dataset, ROOT / "data")

    tokenizer_name = args.tokenizer or data_meta.get("tokenizer", "gpt2")
    meta_vocab = data_meta.get("vocab_size")
    if meta_vocab is None and tokenizer_name in ("smollm2", "ron_hankel_v3"):
        meta_vocab = 49152
    if tokenizer_name != "gpt2":
        print(f"Tokenizer: {tokenizer_name} (vocab_size={meta_vocab})")

    preset_list = (
        [
            "stage1_dense",
            "stage1_dense_engram",
            "stage2_littlebit",
            "stage2_compose_ab",
            "stage2_res_silu",
            "stage2_res_leaky",
            "stage2_res_prelu",
            "stage2_res_smooth_prelu",
            "stage2_phiq_bin",
            "stage3_engram",
            "stage3_ffn_matched",
            "stage4_hybrid_slim",
            "stage5_dynamic_sdpa",
            "stage5_full",
        ]
        if args.sweep
        else [p.strip() for p in args.preset.split(",") if p.strip()]
    )
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    results = []
    for pname in preset_list:
        for seed in seed_list:
            resume_path = args.resume_train or args.resume
            if resume_path:
                ckpt_meta = torch.load(resume_path, map_location="cpu", weights_only=False)
                cfg = RONConfig(**ckpt_meta["cfg"])
                cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
            else:
                cfg = get_preset(pname, args.seq_len, args.d_model, args.n_layers, args.n_heads, args.bpw)
                if meta_vocab is not None:
                    cfg.vocab_size = int(meta_vocab)
                elif tokenizer_name == "gpt2" and cfg.vocab_size < 50257:
                    cfg.vocab_size = 50304
                if args.depth_trajectory_mode is not None:
                    cfg.depth_trajectory_mode = args.depth_trajectory_mode
                if args.macro_block_pattern is not None:
                    cfg.loop_mode = "macro_loop"
                    cfg.macro_block_pattern = tuple(s.strip().lower() for s in args.macro_block_pattern.split(",") if s.strip())
                if args.ffn_gate is not None:
                    cfg.ffn_gate = args.ffn_gate
                if args.v5_octonion_gate:
                    cfg.v5_octonion_gate = True
            if args.grad_ckpt:
                cfg.grad_checkpoint = True
            if args.rope_base is not None:
                cfg.rope_base = float(args.rope_base)
            res = run_experiment(
                pname,
                cfg,
                train_bin,
                val_bin,
                steps=args.steps,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                eval_every=args.eval_every,
                eval_batches=args.eval_batches,
                device=device,
                seed=seed,
                use_compile=args.compile,
                use_cudagraph=args.cudagraph,
                min_lr_ratio=args.min_lr_ratio,
                schedule=args.schedule,
                decay_frac=args.decay_frac,
                save_dir=Path(args.save_dir) if args.save_dir else None,
                save_every=args.save_every,
                save_opt=args.save_opt,
                resume_ckpt=Path(resume_path) if resume_path else None,
                resume_full_train=bool(args.resume_train),
                tokenizer_name=tokenizer_name,
                wrap_mola=args.wrap_mola,
                mola_experts=args.mola_experts,
                mola_rank=args.mola_rank,
                ddp_rank=ddp_rank,
                ddp_world_size=ddp_world_size,
                ddp_local_rank=ddp_local_rank,
                optimizer_name=args.optimizer,
                use_bf16_params=args.bf16_params,
                use_ternary_cache=args.ternary_cache,
            )
            results.append(res)

    if is_main and len(results) > 1:
        print("\n" + "=" * 116)
        print("ABLATION SUMMARY")
        print("=" * 116)
        print(f"{'Preset':<24} | {'seed':>4} | {'valCE':>6} | {'valPPL':>7} | {'ffnBPW':>11} | {'DepMB':>6} | {'tok/s':>7} | {'wall_s':>6} | {'ticks':>5}")
        print("-" * 116)
        for r in results:
            bpw_s = f"{r['ffn_bpw_raw']:.2f}/{r['ffn_bpw_total']:.2f}"
            print(
                f"{r['name']:<24} | {r['seed']:4d} | {r['val_ce']:6.3f} | {r['val_ppl']:7.1f} | {bpw_s:>11} | "
                f"{r['deployed_mb']:6.2f} | {r['tok_s']:7.0f} | {r['wall_s']:6.1f} | {r['val_ticks']:5.2f}"
            )

    if is_main and args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved results to {out_path}")

    if ddp_world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
