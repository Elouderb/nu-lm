"""Zero-shot length extrapolation & long-context efficiency test on Stage A 30M checkpoints.

Evaluates `stage1_dense` (8L SDPA) vs `stage1_dense_hetero4` (8L KDA+CSA / Mamba3+DSA + Local12 Phi_q),
both trained at seq_len=512 on FineWeb-Edu + Cosmopedia, on held-out val.bin at
seq_len = 512, 1024, 2048, and 4096 WITHOUT retraining.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ron.model import RONConfig, RONModel


@torch.no_grad()
def eval_at_lengths(ckpt_path: Path, val_data: np.memmap, lengths=(512, 1024, 2048, 4096)):
    device = torch.device("cuda")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = RONConfig(**ckpt["cfg"])
    model = RONModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    name = ckpt.get("preset", ckpt_path.stem)

    results = {}
    for seq_len in lengths:
        rng = np.random.default_rng(12345)
        n_batches = max(2, 16384 // seq_len)  # fixed ~16,384 val tokens per length!
        bs = 1
        max_start = len(val_data) - seq_len - 1
        losses = []
        losses_second_half = []

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        # Warmup 1 pass
        ix0 = int(rng.integers(0, max_start))
        x0 = torch.from_numpy(val_data[ix0 : ix0 + seq_len].astype(np.int64))[None, :].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model(x0, sync_stats=False)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_batches):
            ix = int(rng.integers(0, max_start))
            x = torch.from_numpy(val_data[ix : ix + seq_len].astype(np.int64))[None, :].to(device)
            y = torch.from_numpy(val_data[ix + 1 : ix + 1 + seq_len].astype(np.int64))[None, :].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, _ = model(x, sync_stats=False)
            ce_full = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
            half = seq_len // 2
            ce_tail = F.cross_entropy(logits[:, half:, :].reshape(-1, logits.size(-1)), y[:, half:].reshape(-1)).item()
            losses.append(ce_full)
            losses_second_half.append(ce_tail)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_batches
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        mean_ce = float(np.mean(losses))
        tail_ce = float(np.mean(losses_second_half))
        results[seq_len] = (mean_ce, math.exp(min(mean_ce, 20.0)), tail_ce, dt_ms, vram_mb)
        print(
            f"  [{name:<22s}] seq={seq_len:4d} | full_ce={mean_ce:6.3f} (ppl={math.exp(min(mean_ce,20)):7.1f}) | "
            f"tail_ce={tail_ce:6.3f} | {dt_ms:6.1f} ms/fwd | vram={vram_mb:5.0f} MB"
        )
    del model
    torch.cuda.empty_cache()
    return results


def main():
    val_data = np.memmap(Path(r"D:\another_llm\data\edu_pilot\val.bin"), dtype=np.uint16, mode="r")
    print("=== Zero-Shot Length Extrapolation (trained at seq_len=512, 30M tokens) ===")
    r_sdpa = eval_at_lengths(Path(r"D:\another_llm\checkpoints\stageA_30m\stage1_dense_s42.pt"), val_data)
    r_het = eval_at_lengths(Path(r"D:\another_llm\checkpoints\stageA_30m\stage1_dense_hetero4_s42.pt"), val_data)

    print("\n=== Delta (hetero4 - sdpa; negative = hetero4 wins!) ===")
    for L in (512, 1024, 2048, 4096):
        d_full = r_het[L][0] - r_sdpa[L][0]
        d_tail = r_het[L][2] - r_sdpa[L][2]
        print(f"  seq={L:4d} | d_full_ce={d_full:+.3f} | d_tail_ce={d_tail:+.3f} | ppl: {r_het[L][1]:7.1f} vs {r_sdpa[L][1]:7.1f}")


if __name__ == "__main__":
    main()
