"""Bridges #2 & #3 GPU LM Verification:
  - Bridge #2 (`--part bridge2`, ~1.5 min on `transformer_6L`, 600 steps):
      Tests Paper 8 §4 (`weyl_operators.tex` Thm. 1 & 3) exact `SPD_32` `Phi_q` Lie-group Gram EMA
      (`spd_q in {0.0 [Euclidean baseline], 0.5 [Paper 8 interior Phi_0.5], 1.0 [Log-Euclidean geodesic]}`)
      inside `RGOA_NS5_SimplexGram`!
  - Bridge #3 (`--part bridge3`, ~8.5 min on `RON-v5 d=256 4Lx2`, 600 steps):
      Tests `CausalWhiteKeyKDAMixer` (strictly causal lower-triangular Cholesky intra-chunk key
      whitening, `0.00e+00` causality leak, zero extra params, full width!) on `RON-v5` L1,
      optionally stacked with any winning Bridge #1 upgrades!

Saves -> `results/rgoa_bridge2_spd_gram.json` and `results/rgoa_bridge3_white_kda.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from benchmarks.rgoa.lm_gpu_duel import (
    TRAIN_BIN,
    VAL_BIN,
    build_model,
    cosine_lr,
    evaluate_val,
    get_batch,
    load_memmap,
)
from optimizers.rgoa.rgoa_ns import RGOANSOptimizer, coupled_ns_inv_sqrt_batched
from optimizers.rgoa.rgoa_v2 import _simplex_focus_route_batched
from optimizers.rgoa.triton_rgoa_v2 import HAS_TRITON_V2, MultiTensorFlatCache, MultiTensorWeyl2DCache
from ron.bridge_upgrades import (
    CausalWhiteKeyKDAMixer,
    CenterGaugeOddPhiQResidual,
    O8OrthogonalAdjointEdge,
    O8OrthogonalExtendedBridge,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _phi_q_eigvals(lam: torch.Tensor, q: float) -> torch.Tensor:
    """Scalar Paper 8 `Phi_q(lam) = (1 - q) * lam + q * ln(lam)` on positive eigenvalues."""
    l_cl = lam.clamp(min=1e-5)
    if q >= 0.9999:
        return torch.log(l_cl)
    if q <= 1e-4:
        return l_cl
    return (1.0 - q) * l_cl + q * torch.log(l_cl)


def _phi_q_inv_eigvals(y: torch.Tensor, q: float) -> torch.Tensor:
    """Exact inverse `Phi_q^{-1}(y) > 0` via 3 scale-free Halley steps in log-space `r = ln(x)`."""
    if q >= 0.9999:
        return torch.exp(y.clamp(min=-12.0, max=12.0))
    if q <= 1e-4:
        return y.clamp(min=1e-5)
    omq = 1.0 - q
    log_alpha = math.log(omq / q)
    s_over_q = y / q
    ell = log_alpha + s_over_q
    sig_ell = torch.sigmoid(ell.clamp(min=-40.0, max=0.0))
    r_low = s_over_q - sig_ell
    r_high = torch.log(1.0 + ell.clamp(min=0.0)) - log_alpha
    r = torch.where(ell <= 0.0, r_low, r_high)
    for _ in range(3):
        t = omq * torch.exp(r.clamp(min=-20.0, max=20.0))
        g = t + q * r - y
        gp = t + q
        denom = (gp - 0.5 * g * (t / gp)).clamp(min=1e-12)
        r = r - g / denom
    return torch.exp(r.clamp(min=-12.0, max=12.0))


def spd_phiq_forward(C: torch.Tensor, q: float, floor_eps: float = 0.02) -> torch.Tensor:
    """Map batched `[M, d, d]` SPD matrices into Paper 8 `Phi_q(C)` Lie-algebra coordinates!"""
    M, d, _ = C.shape
    eye = torch.eye(d, device=C.device, dtype=torch.float32).unsqueeze(0)
    Cs = 0.5 * (C.float() + C.float().transpose(-1, -2))
    tr = torch.diagonal(Cs, dim1=-2, dim2=-1).sum(dim=-1).clamp(min=1e-12)
    Cn = Cs * (float(d) / tr).view(M, 1, 1)
    C_reg = (1.0 - floor_eps) * Cn + floor_eps * eye
    evals, evecs = torch.linalg.eigh(C_reg)
    phi_ev = _phi_q_eigvals(evals, q)
    return torch.matmul(evecs * phi_ev.unsqueeze(-2), evecs.transpose(-1, -2))


def spd_phiq_inv_to_precond(Phi_C: torch.Tensor, q: float, damping: float = 0.05) -> torch.Tensor:
    """Map `Phi_q`-averaged `[M, d, d]` matrix back via `C = Phi_q^{-1}(Phi_C)` -> `((1-d)C + d I)^{-1/2}`!"""
    M, d, _ = Phi_C.shape
    Ys = 0.5 * (Phi_C.float() + Phi_C.float().transpose(-1, -2))
    evals_y, evecs = torch.linalg.eigh(Ys)
    lam_c = _phi_q_inv_eigvals(evals_y, q)  # [M, d] > 0
    # Trace-normalize reconstructed SPD matrix to mean eigenvalue 1.0 (exact LR invariance!)
    lam_n = lam_c * (float(d) / lam_c.sum(dim=-1, keepdim=True).clamp(min=1e-12))
    lam_t = (1.0 - damping) * lam_n + damping
    inv_sqrt = torch.rsqrt(lam_t)
    inv_sqrt = inv_sqrt * (float(d) / inv_sqrt.sum(dim=-1, keepdim=True).clamp(min=1e-12))
    B = torch.matmul(evecs * inv_sqrt.unsqueeze(-2), evecs.transpose(-1, -2))
    B = 0.5 * (B + B.transpose(-1, -2))
    eye = torch.eye(d, device=Phi_C.device, dtype=torch.float32).unsqueeze(0)
    finite_m = torch.isfinite(B).all(dim=-1).all(dim=-1).view(M, 1, 1)
    return torch.where(finite_m, B, eye.expand(M, d, d))


class RGOASPDPhiQOptimizer(RGOANSOptimizer):
    """Subclass of `RGOANSOptimizer` replacing Euclidean Gram EMA with Paper 8 `SPD_32` `Phi_q` Lie-group EMA!"""

    def __init__(self, params, spd_q: float = 1.0, **kwargs) -> None:
        super().__init__(params, **kwargs)
        self.spd_q = float(spd_q)

    def _get_or_init_bank(self, key, M: int, blk: int, use_simplex_gram: bool, n_slots: int, device: torch.device):
        bank = self._banks.get(key)
        if bank is not None and bank["M"] == M:
            return bank
        eye_stk = torch.eye(blk, device=device, dtype=torch.float32).unsqueeze(0).expand(M, blk, blk).contiguous()
        # Note: Phi_q(I) = (1 - q) * I!
        phi_I = (1.0 - self.spd_q) * eye_stk
        bank = {
            "M": M,
            "B_R": eye_stk.clone(),
            "B_L": eye_stk.clone(),
            "active": torch.zeros(M, dtype=torch.int32, device=device),
            "initialized": False,
        }
        if use_simplex_gram:
            phi_s = phi_I.unsqueeze(1).expand(M, n_slots, blk, blk).contiguous()
            bank["C_R_slots"] = phi_s.clone()
            bank["C_L_slots"] = phi_s.clone()
            bank["U_all"] = torch.zeros(M, n_slots, blk, device=device, dtype=torch.float32)
            bank["used_all"] = torch.zeros(M, n_slots, device=device, dtype=torch.float32)
        else:
            bank["C_R"] = phi_I.clone()
            bank["C_L"] = phi_I.clone()
        self._banks[key] = bank
        return bank

    @torch.no_grad()
    def step(self, closure=None):
        if self.spd_q <= 1e-4:
            return super().step(closure=closure)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.global_step += 1

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            b1, b2 = float(group["betas"][0]), float(group["betas"][1])
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            eps_r = float(group["eps_rms"])
            blk = int(group["block_size"])
            gram_beta = float(group["gram_beta"])
            ns_cadence = max(int(group["ns_cadence"]), 1)
            ns_damping = float(group["ns_damping"])
            two_sided = bool(group["two_sided"])
            blend_alpha = float(group["blend_alpha"])
            bf16_sr = bool(group["bf16_sr_state"])
            ieee_dot = bool(group["ieee_dot"])
            use_simplex_gram = bool(group["use_simplex_gram"])
            n_slots = int(group["n_simplex_slots"])

            flat_buckets: Dict[Tuple[torch.dtype, torch.dtype], List] = {}
            kron_buckets: Dict[Tuple[torch.dtype, torch.dtype], List] = {}
            step_common: Optional[int] = None
            for p in group["params"]:
                if p.grad is None:
                    continue
                is_kron = self._is_kron_param(p, group)
                g_det = p.grad.detach()
                st = self._init_param_state(p, group)
                st["step"] += 1
                if step_common is None:
                    step_common = int(st["step"])
                key_dt = (p.dtype, g_det.dtype)
                if is_kron:
                    kron_buckets.setdefault(key_dt, []).append((p, g_det, st))
                else:
                    wdf = 1 if (wd != 0.0 and p.ndim >= 2) else 0
                    flat_buckets.setdefault(key_dt, []).append((p.data, g_det, st["v1"], st["v2"], wdf))

            t_now = step_common or self.global_step
            rng_base = (self.global_step * 2654435761 + g_idx * 1000003) & 0x7FFFFFFF

            for (p_dt, g_dt), items in flat_buckets.items():
                ck = (g_idx, p_dt, g_dt)
                cache = self._flat_caches.get(ck) or MultiTensorFlatCache()
                self._flat_caches[ck] = cache
                cache.launch(items, lr=lr, wd=wd, b1=b1, b2=b2, step=t_now, eps_r=eps_r, nesterov=nesterov, bf16_sr_state=bf16_sr, rng_seed=rng_base)

            do_ns = (t_now in (2, 6, 12)) or ((t_now % ns_cadence) == 0)
            for (p_dt, g_dt), k_list in kron_buckets.items():
                dev = k_list[0][0].device
                wk = (g_idx, p_dt, g_dt)
                M = len(k_list)
                bank = self._get_or_init_bank(wk, M, blk, use_simplex_gram, n_slots, dev)

                if do_ns:
                    self.ns_refreshes_done += 1
                    bc2 = 1.0 - (b2 ** t_now)
                    GR_list, GL_list = [], []
                    for p, g_det, st in k_list:
                        R = int(p.shape[0]); C = int(p.numel() // R)
                        nR, nC = R // blk, C // blk
                        gf = g_det.float().view(R, C)
                        v2_est = b2 * st["v2"].float().view(R, C) + (1.0 - b2) * (gf * gf)
                        mis = torch.rsqrt((v2_est / bc2).sqrt().add_(eps_r))
                        U_t = (gf * mis).view(nR, blk, nC, blk).permute(0, 2, 1, 3).reshape(nR * nC, blk, blk)
                        U_col = U_t.reshape(-1, blk)
                        gr = torch.matmul(U_col.T, U_col)
                        GR_list.append(gr * (float(blk) / torch.diagonal(gr).sum().clamp(min=1e-12)))
                        if two_sided:
                            U_row = U_t.transpose(1, 2).reshape(-1, blk)
                            gl = torch.matmul(U_row.T, U_row)
                            GL_list.append(gl * (float(blk) / torch.diagonal(gl).sum().clamp(min=1e-12)))

                    GR_all = torch.stack(GR_list, dim=0)
                    Phi_GR = spd_phiq_forward(GR_all, self.spd_q)
                    Phi_GL = spd_phiq_forward(torch.stack(GL_list, dim=0), self.spd_q) if two_sided else None

                    if use_simplex_gram:
                        diag_k = torch.diagonal(GR_all, dim1=-2, dim2=-1) - 1.0
                        K_all = diag_k / torch.linalg.vector_norm(diag_k, dim=-1, keepdim=True).clamp(min=1e-12)
                        p_foc = _simplex_focus_route_batched(K_all, bank["U_all"], bank["used_all"], self._simplex_cfg)
                        beta_slot = (p_foc * gram_beta + (1.0 - p_foc) * 0.995).view(M, n_slots, 1, 1)
                        used_mask = bank["used_all"] > 0.5
                        newly_used = (~used_mask) & (p_foc >= 0.5)
                        nu4 = newly_used.view(M, n_slots, 1, 1)

                        CR_ema = beta_slot * bank["C_R_slots"] + (1.0 - beta_slot) * Phi_GR.unsqueeze(1)
                        bank["C_R_slots"] = torch.where(nu4, Phi_GR.unsqueeze(1).expand_as(CR_ema), CR_ema)
                        Phi_R_eff = torch.einsum("ms,msab->mab", p_foc, bank["C_R_slots"])

                        Phi_L_eff = None
                        if two_sided and Phi_GL is not None:
                            CL_ema = beta_slot * bank["C_L_slots"] + (1.0 - beta_slot) * Phi_GL.unsqueeze(1)
                            bank["C_L_slots"] = torch.where(nu4, Phi_GL.unsqueeze(1).expand_as(CL_ema), CL_ema)
                            Phi_L_eff = torch.einsum("ms,msab->mab", p_foc, bank["C_L_slots"])

                        eta = (self._simplex_cfg.proto_lr * p_foc).unsqueeze(-1)
                        k_exp = K_all.unsqueeze(1).expand_as(bank["U_all"])
                        u_raw = (1.0 - eta) * bank["U_all"] + eta * k_exp
                        u_ema = u_raw / torch.linalg.vector_norm(u_raw, dim=-1, keepdim=True).clamp(min=1e-12)
                        bank["U_all"] = torch.where(newly_used.unsqueeze(-1), k_exp, torch.where((used_mask & (p_foc > 1e-6)).unsqueeze(-1), u_ema, bank["U_all"]))
                        bank["used_all"] = torch.where(newly_used, torch.ones_like(bank["used_all"]), bank["used_all"])
                    else:
                        if not bank["initialized"]:
                            bank["C_R"].copy_(Phi_GR)
                            if two_sided and Phi_GL is not None:
                                bank["C_L"].copy_(Phi_GL)
                            bank["initialized"] = True
                        else:
                            bank["C_R"].mul_(gram_beta).add_(Phi_GR, alpha=1.0 - gram_beta)
                            if two_sided and Phi_GL is not None:
                                bank["C_L"].mul_(gram_beta).add_(Phi_GL, alpha=1.0 - gram_beta)
                        Phi_R_eff = bank["C_R"]
                        Phi_L_eff = bank["C_L"] if two_sided else None

                    eye = torch.eye(blk, device=dev, dtype=torch.float32).unsqueeze(0)
                    B_R_raw = spd_phiq_inv_to_precond(Phi_R_eff, self.spd_q, damping=ns_damping)
                    bank["B_R"] = (1.0 - blend_alpha) * eye + blend_alpha * B_R_raw
                    if two_sided and Phi_L_eff is not None:
                        B_L_raw = spd_phiq_inv_to_precond(Phi_L_eff, self.spd_q, damping=ns_damping)
                        bank["B_L"] = (1.0 - blend_alpha) * eye + blend_alpha * B_L_raw
                    bank["active"].fill_(1)

                launch_items = [(p.data, g_det, st["v1"], st["v2"], int(p.shape[0]), int(p.numel() // p.shape[0])) for p, g_det, st in k_list]
                wcache = self._weyl_caches.get(wk) or MultiTensorWeyl2DCache(blk=blk)
                self._weyl_caches[wk] = wcache
                wcache.launch(
                    launch_items, B_right_stack=bank["B_R"], B_left_stack=bank["B_L"], active_flags=bank["active"],
                    lr=lr, wd=wd, b1=b1, b2=b2, step=t_now, eps_r=eps_r, nesterov=nesterov, use_left=two_sided,
                    bf16_sr_state=bf16_sr, ieee_dot=ieee_dot, rng_seed=(rng_base ^ 0x517CC1B7) & 0x7FFFFFFF,
                )
        return loss


def run_bridge2(device: torch.device, train_arr: np.ndarray, val_arr: np.ndarray) -> None:
    print("=" * 114, flush=True)
    print(f"BRIDGE #2 DUEL: PAPER 8 SPD_32 Phi_q LIE-GROUP GRAM EMA (transformer_6L, 600 steps, {torch.cuda.get_device_name(0)})", flush=True)
    print("=" * 114, flush=True)
    print(f"{'Arm':32s} | {'spd_q':>5s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'Tok/s':>7s} | {'Time(s)':>7s} | {'OptMB(B/p)':>11s}", flush=True)
    print("-" * 100, flush=True)

    res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
    for name, sq in [
        ("RGOA_NS5_SG_Euclid(q=0.0)", 0.0),
        ("RGOA_SPD_PhiQ_SG(q=0.5)", 0.5),
        ("RGOA_SPD_LogEuclid_SG(q=1.0)", 1.0),
    ]:
        torch.cuda.empty_cache()
        model = build_model("transformer_6L", device, seed=42)
        opt = RGOASPDPhiQOptimizer(model.parameters(), spd_q=sq, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
        model.train()
        t_wall = 0.0
        for step in range(600):
            torch.cuda.synchronize(device); t0 = time.perf_counter()
            cur_lr = cosine_lr(step, 600, 3e-3, warmup=25)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(xb, targets=yb, sync_stats=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize(device); t_wall += time.perf_counter() - t0
        vce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
        ms = opt.memory_summary()
        r = {
            "name": name, "spd_q": sq, "val_ce": vce, "val_ppl": math.exp(min(vce, 20.0)),
            "train_s": t_wall, "tok_s": (600 * 8 * 256) / max(t_wall, 1e-6),
            "opt_mb": ms["optimizer_state_mb"], "opt_bpp": ms["bytes_per_param"],
        }
        res["arms"][name] = r
        print(f"{name:32s} | {sq:5.2f} | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['tok_s']:7.0f} | {r['train_s']:7.2f} | {r['opt_mb']:4.1f}({r['opt_bpp']:4.2f})", flush=True)

    out = REPO_ROOT / "results/rgoa_bridge2_spd_gram.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out}", flush=True)


def run_bridge3(device: torch.device, train_arr: np.ndarray, val_arr: np.ndarray, spd_q: float = 0.0) -> None:
    print("=" * 114, flush=True)
    print(f"BRIDGE #3 DUEL: FULL-WIDTH CAUSAL CHOLESKY WHITE-KEY KDA (RON-v5 d=256 4Lx2, 600 steps, spd_q={spd_q})", flush=True)
    print("=" * 114, flush=True)
    print(f"{'Arm':32s} | {'Params':>8s} | {'ValCE@600':>9s} | {'PPL@600':>7s} | {'Tok/s':>6s} | {'Time(s)':>7s} | {'PeakMB':>6s}", flush=True)
    print("-" * 96, flush=True)

    res: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "spd_q": spd_q, "arms": {}}
    for name, w_alpha in [
        ("RONv5_WhiteKeyKDA(a=0.50)", 0.50),
        ("RONv5_WhiteKeyKDA(a=1.00)", 1.00),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_model("ron_v5_256", device, seed=42)
        old_kda = model.blocks[1].mixer
        new_kda = CausalWhiteKeyKDAMixer(256, 4, chunk_size=32, whiten_alpha=w_alpha).to(device)
        new_kda.load_state_dict(old_kda.state_dict())  # EXACT same initialization!
        model.blocks[1].mixer = new_kda

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = RGOASPDPhiQOptimizer(model.parameters(), spd_q=spd_q, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
        model.train()
        t_wall = 0.0
        for step in range(600):
            torch.cuda.synchronize(device); t0 = time.perf_counter()
            cur_lr = cosine_lr(step, 600, 3e-3, warmup=25)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            xb, yb = get_batch(train_arr, step, 8, 256, device, seed_offset=0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(xb, targets=yb, sync_stats=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize(device); t_wall += time.perf_counter() - t0
        vce = evaluate_val(model, val_arr, device, n_batches=48, batch_size=8, seq_len=256)
        r = {
            "name": name, "whiten_alpha": w_alpha, "n_params": n_params,
            "val_ce": vce, "val_ppl": math.exp(min(vce, 20.0)),
            "train_s": t_wall, "tok_s": (600 * 8 * 256) / max(t_wall, 1e-6),
            "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        }
        res["arms"][name] = r
        print(f"{name:32s} | {n_params/1e6:7.3f}M | {r['val_ce']:9.4f} | {r['val_ppl']:7.2f} | {r['tok_s']:6.0f} | {r['train_s']:7.2f} | {r['peak_vram_mb']:6.1f}", flush=True)

    out = REPO_ROOT / "results/rgoa_bridge3_white_kda.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("bridge2", "bridge3"), required=True)
    parser.add_argument("--spd-q", type=float, default=0.0)
    args = parser.parse_args()
    device = torch.device("cuda")
    train_arr = load_memmap(TRAIN_BIN)
    val_arr = load_memmap(VAL_BIN)
    if args.part == "bridge2":
        run_bridge2(device, train_arr, val_arr)
    else:
        run_bridge3(device, train_arr, val_arr, spd_q=args.spd_q)


if __name__ == "__main__":
    main()
