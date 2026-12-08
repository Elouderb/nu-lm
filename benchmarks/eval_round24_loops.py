"""Deterministic 65,536-token evaluation + test-time depth sweep (R_eval = 1, 2, 4, 8)
+ per-visit gamma & Phi_q diagnostics for Round 24 (Wide Twin-Full + R=2/4/8 Deep Loops).
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ron.model import RONConfig, RONModel
from ron.residual_gates import PhiQHyperopResidual

R22_CKPT = Path(r"D:\another_llm\checkpoints\round22_res24")
R23_CKPT = Path(r"D:\another_llm\checkpoints\round23_twin_scaled")
R24_CKPT = Path(r"D:\another_llm\checkpoints\round24_loops")
RES_DIR = Path(r"D:\another_llm\results")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")

RUNS = [
    ("res22_24l_scaled", R22_CKPT, "round22_res22_24l_scaled.json"),
    ("res22_24l_phiqres", R22_CKPT, "round22_res22_24l_phiqres.json"),
    ("res23_twinfull12_scaled", R23_CKPT, "round23_res23_twinfull12_scaled.json"),
    ("res23_twinfull12_phiq", R24_CKPT, "round24_res23_twinfull12_phiq.json"),
    ("res24_twin12_d512_r2", R24_CKPT, "round24_res24_twin12_d512_r2.json"),
    ("res24_twin12_r4_phiq", R24_CKPT, "round24_res24_twin12_r4_phiq.json"),
    ("res24_twin12_r8_phiq", R24_CKPT, "round24_res24_twin12_r8_phiq.json"),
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


def visit_profile(model: RONModel) -> str:
    cfg = model.cfg
    if cfg.routing_mode != "loop":
        return "static"
    R = cfg.loop_repeats
    g_mix = []
    q_mix = []
    for v in range(R):
        gm_v, qm_v = [], []
        for blk in model.blocks:
            if isinstance(blk.mix_res_gate, PhiQHyperopResidual):
                gm_v.append(blk.mix_res_gate.gamma[v].item())
                qm_v.append((torch.sigmoid(blk.mix_res_gate.q_logits[v]) * 0.94 + 0.03).mean().item())
            elif blk.visit_mix_scale is not None:
                gm_v.append(blk.visit_mix_scale[v].item())
        g_mix.append(f"{np.mean(gm_v):.3f}")
        if qm_v:
            q_mix.append(f"{np.mean(qm_v):.2f}")
    s = "gam=[" + ",".join(g_mix) + "]"
    if q_mix:
        s += " q=[" + ",".join(q_mix) + "]"
    return s


def main() -> None:
    device = torch.device("cuda")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    print(
        f"{'Preset':24s} | {'d':4s} | {'Phys/Eff':8s} | {'Params':6s} | {'MB':6s} | {'Tok/s':6s} | "
        f"{'Det65k CE':9s} | {'PPL':6s} | {'Test-Time R Sweep'}"
    )
    print("-" * 124)

    rows = []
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
        if json_path.exists():
            jr = json.loads(json_path.read_text())[0]
            tok_s = float(jr.get("tok_s", 0.0))

        ce = det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=device)
        ppl = math.exp(min(ce, 20.0))

        r_sweep = {}
        if cfg.routing_mode == "loop":
            orig_r = model.cfg.loop_repeats
            for r_eval in [1, 2, 4, 8]:
                if r_eval <= orig_r:
                    model.cfg.loop_repeats = r_eval
                    r_sweep[f"R{r_eval}"] = round(det_val_ce(model, val_tokens, seq_len=512, n_seqs=128, device=device), 4)
            model.cfg.loop_repeats = orig_r
            sweep_str = " ".join(f"{k}={v:.4f}" for k, v in r_sweep.items())
        else:
            sweep_str = "static"

        pe_str = f"{cfg.n_layers:2d}/{cfg.effective_layers():2d}"
        print(
            f"{name:24s} | {cfg.d_model:4d} | {pe_str:8s} | {s['trainable_params']/1e6:5.2f}M | "
            f"{s['deployed_mb']:5.2f} | {tok_s:6.0f} | {ce:9.4f} | {ppl:6.1f} | {sweep_str}"
        )
        vp = visit_profile(model)
        if vp != "static":
            print(f"    -> {vp}")

        rows.append({
            "preset": name,
            "d_model": cfg.d_model,
            "phys_layers": cfg.n_layers,
            "eff_layers": cfg.effective_layers(),
            "params_m": round(s["trainable_params"] / 1e6, 2),
            "deployed_mb": round(s["deployed_mb"], 2),
            "tok_s": round(tok_s, 1),
            "det65k_ce": round(ce, 4),
            "det65k_ppl": round(ppl, 2),
            "r_sweep": r_sweep,
            "visit_profile": vp,
        })
        del model
        torch.cuda.empty_cache()

    out_path = RES_DIR / "round24_loops_summary.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved summary -> {out_path}")


if __name__ == "__main__":
    main()
