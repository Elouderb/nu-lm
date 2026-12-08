"""Deterministic 65,536-token evaluation for Round 23 Scaled `twin_full` vs Round 22 Static `24L`."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ron.model import RONConfig, RONModel

R22_CKPT = Path(r"D:\another_llm\checkpoints\round22_res24")
R23_CKPT = Path(r"D:\another_llm\checkpoints\round23_twin_scaled")
RES_DIR = Path(r"D:\another_llm\results")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")

RUNS = [
    ("res22_static12", R22_CKPT, "round22_res22_static12.json"),
    ("res22_24l_scaled", R22_CKPT, "round22_res22_24l_scaled.json"),
    ("res22_24l_phiqres", R22_CKPT, "round22_res22_24l_phiqres.json"),
    ("res23_twinfull12_scaled", R23_CKPT, "round23_res23_twinfull12_scaled.json"),
    ("res23_twinfull24_scaled", R23_CKPT, "round23_res23_twinfull24_scaled.json"),
]


@torch.no_grad()
def det_val_ce(model: RONModel, val_tokens: np.ndarray, seq_len: int = 512, n_seqs: int = 128, device: torch.device = torch.device("cuda")) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    bs = 4
    for start in range(0, n_seqs, bs):
        end = min(start + bs, n_seqs)
        xs, ys = [], []
        for idx in range(start, end):
            off = idx * seq_len
            xs.append(val_tokens[off : off + seq_len].astype(np.int64))
            ys.append(val_tokens[off + 1 : off + 1 + seq_len].astype(np.int64))
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(y.numel())
    return total_loss / max(total_toks, 1)


def main() -> None:
    device = torch.device("cuda")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    print(
        f"{'Preset':24s} | {'Phys/Eff':8s} | {'Params':6s} | {'MB':6s} | {'Tok/s':7s} | "
        f"{'Det65k CE':9s} | {'PPL':6s} | {'R=1 CE':7s} | {'v0/v1 Mix':11s} | {'v0/v1 FFN':11s}"
    )
    print("-" * 124)

    for name, cdir, jname in RUNS:
        ckpt_path = cdir / f"{name}_s42.pt"
        json_path = RES_DIR / jname
        if not ckpt_path.exists():
            print(f"{name:24s} | MISSING")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = RONConfig(**ckpt["cfg"])
        model = RONModel(cfg).to(device)
        sd = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt.get("model")))
        model.load_state_dict(sd)
        s = model.honest_summary()

        tok_s = 0.0
        eff = cfg.effective_layers()
        if json_path.exists():
            jr = json.loads(json_path.read_text())[0]
            tok_s = float(jr.get("tok_s", 0.0))

        ce = det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=device)
        ppl = math.exp(min(ce, 20.0))

        if cfg.routing_mode == "loop":
            orig_r = model.cfg.loop_repeats
            model.cfg.loop_repeats = 1
            ce_r1 = det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=device)
            model.cfg.loop_repeats = orig_r
            v0m = np.mean([blk.visit_mix_scale[0].item() for blk in model.blocks])
            v1m = np.mean([blk.visit_mix_scale[1].item() for blk in model.blocks])
            v0f = np.mean([blk.visit_ffn_scale[0].item() for blk in model.blocks])
            v1f = np.mean([blk.visit_ffn_scale[1].item() for blk in model.blocks])
            r1_str = f"{ce_r1:7.4f}"
            vm_str = f"{v0m:.3f}/{v1m:.3f}"
            vf_str = f"{v0f:.3f}/{v1f:.3f}"
        else:
            r1_str = "   —   "
            vm_str = "     —     "
            vf_str = "     —     "

        pe_str = f"{cfg.n_layers:2d}/{eff:2d}"
        print(
            f"{name:24s} | {pe_str:8s} | {s['trainable_params']/1e6:5.2f}M | {s['deployed_mb']:5.2f} | "
            f"{tok_s:7.0f} | {ce:9.4f} | {ppl:6.1f} | {r1_str} | {vm_str:11s} | {vf_str:11s}"
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
