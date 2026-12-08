"""Deterministic 65,536-token eval + deep internal post-mortem for Round 18 Operator-MoLA v2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from generate import load_checkpoint
from ron.operator_mola import OperatorMoLAv2FFN, SharpTriadicLogicRouter


@torch.no_grad()
def eval_and_probe(ckpt_path: Path, val: np.ndarray, dev: torch.device, n_batches: int = 32, bs: int = 4, sl: int = 512) -> float:
    model, ckpt = load_checkpoint(ckpt_path, dev)

    # 1. Exact deterministic 65,536-token CE
    tot = 0.0
    for b in range(n_batches):
        xs, ys = [], []
        for i in range(bs):
            s = (b * bs + i) * (sl + 1)
            c = val[s : s + sl + 1].astype(np.int64)
            xs.append(c[:-1])
            ys.append(c[1:])
        x = torch.from_numpy(np.stack(xs)).to(dev)
        y = torch.from_numpy(np.stack(ys)).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y, sync_stats=False)
        tot += float(loss.item())
    ce = tot / n_batches
    print(f"\n[{ckpt_path.stem:<30}] Det65k CE = {ce:.4f} (PPL {math.exp(ce):.2f}) | train_log_val={ckpt.get('val_ce', 0):.4f}")

    mola_blocks = [blk.ffn for blk in model.blocks if isinstance(blk.ffn, OperatorMoLAv2FFN)]
    if not mola_blocks:
        del model
        torch.cuda.empty_cache()
        return ce

    gate_logs = [[] for _ in mola_blocks]
    hooks = []
    for idx, ffn in enumerate(mola_blocks):
        def _mk(i):
            def _hk(_mod, _inp, out):
                gate_logs[i].append(out.detach().float().cpu())
            return _hk
        hooks.append(ffn.router.register_forward_hook(_mk(idx)))

    for b in range(4):
        xs = []
        for i in range(bs):
            s = (b * bs + i) * (sl + 1)
            xs.append(val[s : s + sl].astype(np.int64))
        x = torch.from_numpy(np.stack(xs)).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model(x, sync_stats=False)

    for h in hooks:
        h.remove()

    rank_rms = [float(f.shift_rank_scale.detach().float().pow(2).mean().sqrt().item()) for f in mola_blocks]
    betas = [float(f.res_beta.detach().item()) for f in mola_blocks]
    alphas = [float(f.lie_alpha.detach().item()) for f in mola_blocks if f.lie_alpha is not None]

    mean_active_per_tok = []
    tok_std_all = []
    expert_means_l0 = None
    for idx, gl in enumerate(gate_logs):
        G = torch.cat(gl, dim=0).reshape(-1, mola_blocks[idx].n_experts)
        mean_active_per_tok.append(float((G > 0.5).float().sum(dim=-1).mean().item()))
        tok_std_all.append(float(G.std(dim=0).mean().item()))
        if idx == 0:
            expert_means_l0 = [round(float(v), 3) for v in G.mean(dim=0).tolist()]

    print(f"  shift_rank_scale RMS (init=0.124): mean={np.mean(rank_rms):.4f} | res_beta (init=0.35): mean={np.mean(betas):.4f} [{np.min(betas):.3f}, {np.max(betas):.3f}]")
    if alphas:
        print(f"  learned lie_alpha    (init=0.500): mean={np.mean(alphas):.4f} [{np.min(alphas):.4f}, {np.max(alphas):.4f}]")
    print(f"  router active (>0.5)/tok={np.mean(mean_active_per_tok):.2f}/8 | selectivity std={np.mean(tok_std_all):.4f} | L0 gate means={expert_means_l0}")

    if isinstance(mola_blocks[0].router, SharpTriadicLogicRouter):
        qs = [float(l.get_q().detach().item()) for f in mola_blocks for l in f.router.logic_layers]
        bits = [int((l.tt_logits.detach() > 0).sum().item()) for f in mola_blocks for l in f.router.logic_layers]
        tot_b = sum(l.tt_logits.numel() for f in mola_blocks for l in f.router.logic_layers)
        print(f"  SharpTriadicRouter: learned q mean={np.mean(qs):.4f} [{np.min(qs):.4f}, {np.max(qs):.4f}] | active 1-bits={100*sum(bits)/tot_b:.2f}%")

    del model
    torch.cuda.empty_cache()
    return ce


def main() -> None:
    dev = torch.device("cuda")
    val = np.memmap(r"D:\another_llm\data\edu_pilot\val.bin", dtype=np.uint16, mode="r")
    paths = [
        Path(r"D:\another_llm\checkpoints\round15_logic\ron_v2_no_ffn_s42.pt"),
        Path(r"D:\another_llm\checkpoints\round16_algebraic\ron_v2_wh_logic_deep_s42.pt"),
        Path(r"D:\another_llm\checkpoints\round18_mola2\ron_v2_mola2_whlogic_unified_s42.pt"),
        Path(r"D:\another_llm\checkpoints\round15_logic\ron_v2_assistant_s42.pt"),
        Path(r"D:\another_llm\checkpoints\round18_mola2\ron_v2_mola2_bitnet_add_s42.pt"),
        Path(r"D:\another_llm\checkpoints\round18_mola2\ron_v2_mola2_bitnet_lie_s42.pt"),
        Path(r"D:\another_llm\checkpoints\round18_mola2\ron_v2_mola2_bitnet_unified_s42.pt"),
    ]
    for p in paths:
        eval_and_probe(p, val, dev)


if __name__ == "__main__":
    main()
