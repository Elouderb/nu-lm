"""Deterministic 65,536-token validation + learned visit-scale + R=1/R=2 test-time eval
for all Round 21 looping checkpoints on edu_35m_smollm2.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ron.model import RONConfig, RONModel

CKPT_DIR = Path(r"D:\another_llm\checkpoints\round21_loop24")
RES_DIR = Path(r"D:\another_llm\results")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")

PRESETS = [
    "loop24_static",
    "loop24_micro12",
    "loop24_full14",
    "loop24_twin14",
    "loop24_twinfull12",
    "loop24_upper24",
    "loop24_twin24",
    "loop24_twin24_damped",
    "loop24_twinfull24",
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
        f"{'Preset':21s} | {'Phys/Eff':8s} | {'Params':6s} | {'MB':6s} | {'TrainTok/s':10s} | "
        f"{'Det65k CE':9s} | {'PPL':6s} | {'R=1 CE':7s} | {'v0/v1 Mix':11s} | {'v0/v1 FFN':11s}"
    )
    print("-" * 124)

    out_rows = []
    for name in PRESETS:
        ckpt_path = CKPT_DIR / f"{name}_s42.pt"
        json_path = RES_DIR / f"round21_{name}.json"
        if not ckpt_path.exists():
            print(f"{name:21s} | MISSING")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = RONConfig(**ckpt["cfg"])
        model = RONModel(cfg).to(device)
        state_dict = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt.get("model")))
        model.load_state_dict(state_dict)
        s = model.honest_summary()

        tok_s = 0.0
        eff_ticks = float(cfg.n_layers)
        if json_path.exists():
            jr = json.loads(json_path.read_text())[0]
            tok_s = float(jr.get("tok_s", 0.0))
            eff_ticks = float(jr.get("val_ticks", cfg.n_layers))

        ce_r2 = det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=device)
        ppl_r2 = math.exp(min(ce_r2, 20.0))

        # Test zero-shot R=1 speed mode on looped models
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
            vm_str = f"{v0m:.2f}/{v1m:.2f}"
            vf_str = f"{v0f:.2f}/{v1f:.2f}"
        else:
            ce_r1 = ce_r2
            r1_str = "   —   "
            vm_str = "     —     "
            vf_str = "     —     "

        pe_str = f"{cfg.n_layers:2d}/{int(eff_ticks):2d}"
        print(
            f"{name:21s} | {pe_str:8s} | {s['trainable_params']/1e6:5.1f}M | {s['deployed_mb']:5.1f} | "
            f"{tok_s:10.0f} | {ce_r2:9.4f} | {ppl_r2:6.1f} | {r1_str} | {vm_str:11s} | {vf_str:11s}"
        )
        out_rows.append({
            "preset": name,
            "phys_layers": cfg.n_layers,
            "eff_layers": int(eff_ticks),
            "params_m": round(s["trainable_params"] / 1e6, 2),
            "deployed_mb": round(s["deployed_mb"], 2),
            "tok_s": round(tok_s, 1),
            "det65k_ce": round(ce_r2, 4),
            "det65k_ppl": round(ppl_r2, 2),
            "r1_ce": round(ce_r1, 4),
        })
        del model
        torch.cuda.empty_cache()

    out_path = RES_DIR / "round21_loop24_summary.json"
    out_path.write_text(json.dumps(out_rows, indent=2))
    print(f"\nSaved summary -> {out_path}")


if __name__ == "__main__":
    main()
