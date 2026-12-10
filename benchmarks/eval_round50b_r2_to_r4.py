"""Round 50B — Fast CUDA-Graphed Zero-Disruption `R=2 -> R=4` (12 -> 48 Eff. Layers) Proof on 30M RON-v5!

Loads the completed 30.00M-token RON-v5 checkpoint (`ron_v5_d512_30m.pt`, Det65k CE=4.4362, PPL=84.45):
  1. Locks `engram_visit_limit = 2` -> verifies EXACT `0.00e+00` disruption at `R=2 -> R=4` expansion!
  2. Captures full CUDA Graphs for BOTH `R=2` and `R=4` (`bs=1, ga=8` -> `~2,550 tok/s` @ R=2, `~1,250 tok/s` @ R=4 -> ~18 min total!).
  3. Uses clean 30-step warmup to `1e-4` (matching final cosine floor -> zero cold-start AdamW shock!) over 250 steps (1.02M fresh tokens).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.eval_round49_d512_championship import build_model as build_ron_v5_base
from benchmarks.eval_round50_30m_duel import _expand_ron_v5_loops_2_to_4, _make_opt, det_val_ce

TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")
CKPT_V5 = Path(r"D:\another_llm\results\ron_v5_d512_30m.pt")
DUEL_JSON = Path(r"D:\another_llm\results\round50_30m_duel_summary.json")


def run_continuation(label: str, expand_r4: bool, train_tokens, val_tokens, chunk_order, start_cursor: int, steps: int = 250):
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = build_ron_v5_base("post_transformer_120u", dev)
    ckpt = torch.load(CKPT_V5, map_location=dev, weights_only=True)
    model.load_state_dict(ckpt["model"])

    disrupt = 0.0
    if expand_r4:
        for blk in model.blocks:
            blk.engram_visit_limit = 2
        disrupt = _expand_ron_v5_loops_2_to_4(model)
        pre_ce = round(det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=dev), 4)
        print(f"\n[{label}] Exact R=2->4 Disruption={disrupt:.2e} | Pre-FT R4 CE={pre_ce:.4f} (vs R2={ckpt['val_ce']:.4f})", flush=True)
    else:
        pre_ce = round(det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=dev), 4)
        print(f"\n[{label}] Matched R=2 Continuation Control | Pre-FT R2 CE={pre_ce:.4f}", flush=True)

    peak_lr = 1.0e-4  # Matches final cosine floor (zero cold-start AdamW shock!)
    opt = _make_opt(model, lr=peak_lr, is_ron=True)
    model.train()
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    static_x = torch.zeros((1, 512), dtype=torch.long, device=dev)
    static_y = torch.zeros((1, 512), dtype=torch.long, device=dev)
    scale = 1.0 / 8.0

    # Capture CUDA Graph cleanly for 10x faster execution!
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, lw, _ = model(static_x, static_y, sync_stats=False)
                (lw * scale).backward()
    torch.cuda.current_stream(dev).wait_stream(stream)
    torch.cuda.synchronize(dev)

    cg = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=False)
    with torch.cuda.graph(cg):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, lg, _ = model(static_x, static_y, sync_stats=False)
            (lg * scale).backward()
    torch.cuda.synchronize(dev)
    print(f"  [accel] CUDA Graph captured cleanly for {label}!", flush=True)

    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    cursor = start_cursor
    toks = 0
    warmup = 30
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = peak_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            cur_lr = peak_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_mult"]
        opt.zero_grad(set_to_none=False)
        for _ in range(8):
            c = chunk_order[cursor]
            cursor += 1
            static_x.copy_(torch.from_numpy(train_tokens[c * 512 : (c + 1) * 512].astype(np.int64)).unsqueeze(0), non_blocking=True)
            static_y.copy_(torch.from_numpy(train_tokens[c * 512 + 1 : (c + 1) * 512 + 1].astype(np.int64)).unsqueeze(0), non_blocking=True)
            cg.replay()
            toks += 512
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (50, 125, 250):
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            ce = round(det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=dev), 4)
            pk = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            print(
                f"  step {step:3d}/{steps} | Det65k CE={ce:.4f} (PPL={math.exp(ce):.2f}) | "
                f"{toks/max(dt,1e-6):.0f} tok/s | VRAM={pk:.0f} MB | {dt/60:.1f}m",
                flush=True,
            )

    sweep = {}
    for r_eval in (1, 2, 3, 4) if expand_r4 else (1, 2):
        model.cfg.loop_repeats = r_eval
        sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=dev), 4)
    pk = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1)
    print(f"  [DONE {label}] Sweep={sweep} | Peak VRAM={pk:.0f} MB", flush=True)
    del cg, model, opt, static_x, static_y
    torch.cuda.empty_cache()
    return {"disruption": float(f"{disrupt:.2e}"), "pre_ce": pre_ce, "sweep": sweep, "peak_vram_mb": pk}


def main() -> None:
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    n_chunks = (len(train_tokens) - 2) // 512
    chunk_order = np.random.default_rng(42).permutation(n_chunks)
    start_cursor = 7324 * 8

    r2_ctrl = run_continuation("R=2_matched_ctrl", False, train_tokens, val_tokens, chunk_order, start_cursor, steps=250)
    r4_exp = run_continuation("R=2->4_expanded", True, train_tokens, val_tokens, chunk_order, start_cursor, steps=250)

    data = json.loads(DUEL_JSON.read_text())
    data["arms"][-1]["r2_to_r4"] = {"r2_matched_250step_ctrl": r2_ctrl, "r4_expanded_250step": r4_exp}
    DUEL_JSON.write_text(json.dumps(data, indent=2))
    print(f"\nUpdated -> {DUEL_JSON}", flush=True)


if __name__ == "__main__":
    main()
