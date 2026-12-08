"""Deterministic 65,536-token validation + learned residual scale / sigmoid gate / Phi_q rank diagnostics
for Round 22 (24-Layer Depth-Stabilization & Hyperoperation Residual Gating) on edu_35m_smollm2.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ron.model import RONConfig, RONModel
from ron.residual_gates import PhiQHyperopResidual, SigmoidGatedResidual

CKPT_DIR = Path(r"D:\another_llm\checkpoints\round22_res24")
R21_CKPT_DIR = Path(r"D:\another_llm\checkpoints\round21_loop24")
RES_DIR = Path(r"D:\another_llm\results")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")

RUNS = [
    ("loop24_static", R21_CKPT_DIR, "round21_loop24_static.json"),
    ("res22_static12", CKPT_DIR, "round22_res22_static12.json"),
    ("res22_24l_scaled", CKPT_DIR, "round22_res22_24l_scaled.json"),
    ("res22_24l_phiqfold", CKPT_DIR, "round22_res22_24l_phiqfold.json"),
    ("res22_24l_siggate", CKPT_DIR, "round22_res22_24l_siggate.json"),
    ("res22_24l_phiqres", CKPT_DIR, "round22_res22_24l_phiqres.json"),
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


def inspect_res_params(model: RONModel) -> str:
    gammas = []
    qs = []
    gs = []
    for blk in model.blocks:
        if blk.visit_mix_scale is not None:
            gammas.append(blk.visit_mix_scale.detach().mean().item())
            gammas.append(blk.visit_ffn_scale.detach().mean().item())
        for mod in (blk.mix_res_gate, blk.ffn_res_gate):
            if isinstance(mod, SigmoidGatedResidual):
                gammas.append(mod.gamma.detach().mean().item())
                gs.append(torch.sigmoid(mod.gate_bias.detach()).mean().item())
            elif isinstance(mod, PhiQHyperopResidual):
                gammas.append(mod.gamma.detach().mean().item())
                q = torch.sigmoid(mod.q_logits.detach()) * 0.94 + 0.03
                qs.append(q.cpu().numpy().ravel())
    parts = []
    if gammas:
        parts.append(f"gam={np.mean(gammas):.3f}")
    if gs:
        parts.append(f"g={np.mean(gs):.3f}")
    if qs:
        qa = np.concatenate(qs)
        parts.append(f"q={qa.mean():.3f}±{qa.std():.3f}")
    if model.depth_fold_mid is not None:
        a1 = model.depth_fold_mid.alpha.detach().abs().mean().item()
        a2 = model.depth_fold_end.alpha.detach().abs().mean().item()
        q1 = (torch.sigmoid(model.depth_fold_mid.q_logits.detach()) * 0.94 + 0.03).mean().item()
        q2 = (torch.sigmoid(model.depth_fold_end.q_logits.detach()) * 0.94 + 0.03).mean().item()
        parts.append(f"df_a={a1:.2f}/{a2:.2f} df_q={q1:.2f}/{q2:.2f}")
    return ", ".join(parts) if parts else "plain (1.0)"


def main() -> None:
    device = torch.device("cuda")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    print(
        f"{'Preset':20s} | {'Layers':6s} | {'Params':6s} | {'MB':6s} | {'TrainTok/s':10s} | "
        f"{'Det65k CE':9s} | {'PPL':6s} | {'Residual Diagnostics'}"
    )
    print("-" * 116)

    out_rows = []
    for name, cdir, jname in RUNS:
        ckpt_path = cdir / f"{name}_s42.pt"
        json_path = RES_DIR / jname
        if not ckpt_path.exists():
            print(f"{name:20s} | MISSING")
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
        diag = inspect_res_params(model)

        print(
            f"{name:20s} | {cfg.n_layers:6d} | {s['trainable_params']/1e6:5.2f}M | {s['deployed_mb']:5.2f} | "
            f"{tok_s:10.0f} | {ce:9.4f} | {ppl:6.1f} | {diag}"
        )
        out_rows.append({
            "preset": name,
            "n_layers": cfg.n_layers,
            "params_m": round(s["trainable_params"] / 1e6, 2),
            "deployed_mb": round(s["deployed_mb"], 2),
            "tok_s": round(tok_s, 1),
            "det65k_ce": round(ce, 4),
            "det65k_ppl": round(ppl, 2),
            "diagnostics": diag,
        })
        del model
        torch.cuda.empty_cache()

    out_path = RES_DIR / "round22_res24_summary.json"
    out_path.write_text(json.dumps(out_rows, indent=2))
    print(f"\nSaved summary -> {out_path}")


if __name__ == "__main__":
    main()
