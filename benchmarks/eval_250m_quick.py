"""Quick apples-to-apples eval + live generation sanity check for 250M RON-v2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import tiktoken
import torch

from generate import load_checkpoint


@torch.no_grad()
def eval_bin(model, bin_path: Path, device: torch.device, n_batches: int = 32, bs: int = 4, sl: int = 512) -> float:
    val = np.memmap(bin_path, dtype=np.uint16, mode="r")
    tot = 0.0
    for b in range(n_batches):
        xs, ys = [], []
        for i in range(bs):
            s = (b * bs + i) * (sl + 1)
            c = val[s : s + sl + 1].astype(np.int64)
            xs.append(c[:-1])
            ys.append(c[1:])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        tot += float(loss.item())
    return tot / n_batches


@torch.no_grad()
def sample_prompt(model, enc, prompt: str, device: torch.device, max_new: int = 100) -> str:
    ids = enc.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x, sync_stats=False)
        nxt = int(logits[0, -1].argmax().item())
        if nxt == enc.eot_token:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return prompt + enc.decode(out)


def main() -> None:
    dev = torch.device("cuda")
    m250, _ = load_checkpoint(Path(r"D:\another_llm\checkpoints\ron_v2_250m\ron_v2_assistant_s42.pt"), dev)
    m30, _ = load_checkpoint(Path(r"D:\another_llm\checkpoints\ron_v2_30m\ron_v2_assistant_s42.pt"), dev)

    ce_30_pilot = eval_bin(m30, Path(r"D:\another_llm\data\edu_pilot\val.bin"), dev)
    ce_250_pilot = eval_bin(m250, Path(r"D:\another_llm\data\edu_pilot\val.bin"), dev)
    ce_250_250val = eval_bin(m250, Path(r"D:\another_llm\data\edu_250m\val.bin"), dev)

    print(f"Apples-to-apples edu_pilot/val.bin (65k tok):")
    print(f"  ron_v2_assistant ( 30M tok): CE={ce_30_pilot:.4f} | PPL={math.exp(ce_30_pilot):.2f}")
    print(f"  ron_v2_assistant (250M tok): CE={ce_250_pilot:.4f} | PPL={math.exp(ce_250_pilot):.2f} (dCE={ce_250_pilot - ce_30_pilot:+.4f})")
    print(f"Held-out edu_250m/val.bin (65k tok, 3-way w/ Python):")
    print(f"  ron_v2_assistant (250M tok): CE={ce_250_250val:.4f} | PPL={math.exp(ce_250_250val):.2f}")

    enc = tiktoken.get_encoding("gpt2")
    prompts = [
        "Photosynthesis is the biological process by which plants",
        "In computer science, a hash table is a data structure that",
        'def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number."""\n',
    ]
    for p in prompts:
        print("\n" + "=" * 72)
        print(sample_prompt(m250, enc, p, dev, max_new=96))


if __name__ == "__main__":
    main()
