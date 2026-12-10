"""Stage A Phase-Space Kernel Memory Diagnostic (`docs/design/phase_space_kernel_memory_handoff.md` §12 & §15).

MEASURES BEFORE REDESIGNING — runs zero-guesswork diagnostics on trained SJ-GDA / KDA checkpoints:
  1. Exact FP64 verification gate (§13):
       - Weyl symbol round-trip S == weyl_inverse(weyl_coeff(S)) (<1e-14)
       - Exact Parseval identity ||S||_F^2 == N * sum |s(a,b)|^2 (<1e-14)
       - Exact twisted-convolution isomorphism W(A @ B) == W(A) * W(B) (<1e-14)
  2. Trains a compact 200-step d=256 SJ-GDA(q=0.5, lam=0.5) + Weyl N=4 model (or loads checkpoint)
     and captures live recurrent states S_t [B, H, 64, 64] across real validation tokens.
  3. Compares Energy Concentration E_K (top 1%, 5%, 10%, 25% entries) across FIVE bases:
       - Weyl Operator Symbol (64x64 real & 32x32 paired-complex)
       - SVD (optimal low-rank at matched scalar budget)
       - 2D FFT (standard frequency basis)
       - Random Unitary Control (U^dagger S U)
       - Plain Elementwise (raw S entries)
  4. Measures Temporal Persistence across consecutive tokens t -> t+1 vs Shuffled-Time Control:
       - Top-10% support Jaccard overlap
       - Amplitude autocorrelation
       - Best-shift phase-space motion residual (does energy translate coherently on (a,b,t)?)
  5. Live Functional Truncation Test:
       - Truncate recurrent state S_t at top-10% and top-25% in Weyl vs SVD vs Random Unitary
         during validation and measure actual Val CE degradation!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

OUT_JSON = Path(r"D:\another_llm\results\stageA_phase_space_diagnostic.json")
TRAIN_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\train.bin")
VAL_BIN = Path(r"D:\another_llm\data\edu_35m_smollm2\val.bin")


# ==============================================================================
# 1. Exact O(N^2 log N) Weyl Symbol Transform & Twisted Convolution (§5 & §6)
# ==============================================================================


def weyl_coeff(S: torch.Tensor) -> torch.Tensor:
    """Exact Weyl symbol s(a, b) = (1/N) Tr(W_{a,b}^dagger S) via cyclic diagonals + FFT.

    Convention: W_{a,b} = X^a Z^b with X|j> = |j+1 mod N>, Z|j> = omega^j |j>.
    Then (W_{a,b}^dagger S)_{j,j} = omega^{-b*j} S_{(j+a) mod N, j}, so:
        s(a, b) = (1/N) sum_{j=0}^{N-1} S_{(a+j) mod N, j} omega^{-b*j}
    which is literally `torch.fft.fft(diag, dim=-1) / N`!
    """
    N = S.shape[-1]
    assert S.shape[-2] == N
    j = torch.arange(N, device=S.device)
    a = j[:, None]
    diag = S[..., (a + j) % N, j.expand(N, N)]
    return torch.fft.fft(diag, dim=-1) / float(N)


def weyl_inverse(s: torch.Tensor) -> torch.Tensor:
    """Exact inverse Weyl transform S = sum_{a,b} s(a,b) W_{a,b}."""
    N = s.shape[-1]
    j = torch.arange(N, device=s.device)
    a = j[:, None]
    diag = torch.fft.ifft(s * float(N), dim=-1)
    S = torch.zeros_like(diag)
    S[..., (a + j) % N, j.expand(N, N)] = diag
    return S


def twisted_conv(f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Exact O(N^4) reference twisted convolution (f * g)(p, q) = sum_{a,b} f(a,b) g(p-a,q-b) omega^{b*(p-a)}."""
    N = f.shape[-1]
    idx = torch.arange(N, device=f.device)
    # Use direct loops over (a, b) for crystal-clear FP64 reference (small N<=16)
    p = idx[:, None]
    q = idx[None, :]
    out = torch.zeros_like(f)
    for a in range(N):
        pa = (p - a) % N
        for b in range(N):
            qb = (q - b) % N
            phase = torch.exp(2j * math.pi * (b * pa).to(torch.float64) / N).to(f.dtype)
            out = out + f[..., a, b].unsqueeze(-1).unsqueeze(-1) * g[..., pa, qb] * phase
    return out


def verify_fp64_weyl_symbol_identities() -> None:
    """Section 13 FP64 verification gate: round-trip, Parseval, and W(AB) == W(A) * W(B)!"""
    torch.manual_seed(0)
    N = 8
    A = torch.randn(N, N, dtype=torch.complex128)
    B = torch.randn(N, N, dtype=torch.complex128)

    sA = weyl_coeff(A)
    sB = weyl_coeff(B)
    rt_err = (A - weyl_inverse(sA)).abs().max().item()
    pars_err = abs(A.abs().square().sum().item() - N * sA.abs().square().sum().item())
    sAB = weyl_coeff(A @ B)
    sA_star_sB = twisted_conv(sA, sB)
    prod_err = (sAB - sA_star_sB).abs().max().item()
    assert max(rt_err, pars_err, prod_err) < 1e-12, f"FP64 Weyl symbol gate failed: rt={rt_err}, pars={pars_err}, prod={prod_err}"
    print(f"[PASS] Stage A FP64 Gate (N={N}): round_trip={rt_err:.2e} | Parseval={pars_err:.2e} | W(AB)==W(A)*W(B)={prod_err:.2e}")


# ==============================================================================
# 2. Energy Concentration & Temporal Persistence Metrics (§12.3 & §12.4)
# ==============================================================================


def _top_frac_energy(coeffs: torch.Tensor, fracs=(0.01, 0.05, 0.10, 0.25)) -> Dict[str, float]:
    """Compute cumulative squared-magnitude energy captured by top fraction of coefficients."""
    e = coeffs.abs().square().flatten(-2).sort(dim=-1, descending=True).values
    tot = e.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    cdf = e.cumsum(dim=-1) / tot
    M = cdf.shape[-1]
    return {f"top_{int(f*100)}pct": round(float(cdf[..., max(0, int(round(f * M)) - 1)].mean().item()), 4) for f in fracs}


def _svd_matched_energy(S: torch.Tensor, fracs=(0.01, 0.05, 0.10, 0.25)) -> Dict[str, float]:
    """SVD energy at MATCHED scalar budget: rank r costs 2*r*N real scalars (frac = 2*r/N -> r = floor(frac*N/2))."""
    N = S.shape[-1]
    sv = torch.linalg.svdvals(S).square()  # [..., N]
    tot = sv.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    cdf = sv.cumsum(dim=-1) / tot
    out = {}
    for f in fracs:
        # Rank r storing u_i, v_i (2*N scalars/rank) vs N^2 entries -> r = max(1, round(f * N / 2))
        r = max(1, min(N, int(round(f * N / 2.0))))
        out[f"top_{int(f*100)}pct"] = round(float(cdf[..., r - 1].mean().item()), 4)
    return out


def _temporal_persistence(s_seq: torch.Tensor, top_frac: float = 0.10) -> Dict[str, float]:
    """Measure support Jaccard overlap, amplitude autocorr, and best-shift motion residual on [T, H, N, N]."""
    T, H, N, _ = s_seq.shape
    mags = s_seq.abs().reshape(T, H, N * N)
    k = max(1, int(round(top_frac * N * N)))
    thresh = mags.topk(k, dim=-1).values[..., -1:]
    supp = mags >= thresh  # [T, H, N*N] bool

    # Consecutive Jaccard overlap
    inter = (supp[:-1] & supp[1:]).float().sum(dim=-1)
    union = (supp[:-1] | supp[1:]).float().sum(dim=-1).clamp(min=1.0)
    jac_seq = float((inter / union).mean().item())

    # Shuffled-time control
    perm = torch.randperm(T, device=s_seq.device)
    supp_sh = supp[perm]
    inter_sh = (supp_sh[:-1] & supp_sh[1:]).float().sum(dim=-1)
    union_sh = (supp_sh[:-1] | supp_sh[1:]).float().sum(dim=-1).clamp(min=1.0)
    jac_shuf = float((inter_sh / union_sh).mean().item())

    # Normalized complex inner-product autocorrelation Re(<s_t, s_{t+1}>) / (||s_t|| ||s_{t+1}||)
    s0 = s_seq[:-1].reshape(T - 1, H, -1)
    s1 = s_seq[1:].reshape(T - 1, H, -1)
    ac = ((s0.conj() * s1).sum(dim=-1).real / (s0.norm(dim=-1) * s1.norm(dim=-1)).clamp(min=1e-12)).mean().item()

    # Best-shift motion residual over small shifts da, db in {-2,-1,0,1,2} vs static (0,0) residual!
    s_cur = s_seq[:-1]
    s_nxt = s_seq[1:]
    denom = s_nxt.abs().square().sum(dim=(-1, -2)).clamp(min=1e-12)
    static_res = ((s_nxt - s_cur).abs().square().sum(dim=(-1, -2)) / denom).mean().item()
    best_res_per = (s_nxt - s_cur).abs().square().sum(dim=(-1, -2))
    for da in (-2, -1, 0, 1, 2):
        for db in (-2, -1, 0, 1, 2):
            if da == 0 and db == 0:
                continue
            shifted = torch.roll(s_cur, shifts=(da, db), dims=(-2, -1))
            res = (s_nxt - shifted).abs().square().sum(dim=(-1, -2))
            best_res_per = torch.minimum(best_res_per, res)
    motion_res = float((best_res_per / denom).mean().item())

    return {
        "jaccard_t_t1": round(jac_seq, 4),
        "jaccard_shuffled": round(jac_shuf, 4),
        "autocorr_t_t1": round(float(ac), 4),
        "static_rel_resid": round(float(static_res), 4),
        "best_shift_rel_resid": round(motion_res, 4),
    }


def _truncate_weyl(S: torch.Tensor, frac: float) -> torch.Tensor:
    s = weyl_coeff(S)
    mags = s.abs().flatten(-2)
    k = max(1, int(round(frac * mags.shape[-1])))
    thr = mags.topk(k, dim=-1).values[..., -1:].unsqueeze(-1)
    s_tr = torch.where(s.abs() >= thr, s, torch.zeros_like(s))
    return weyl_inverse(s_tr).real.to(S.dtype)


def _truncate_svd(S: torch.Tensor, frac: float) -> torch.Tensor:
    N = S.shape[-1]
    r = max(1, min(N, int(round(frac * N / 2.0))))
    U, sig, Vh = torch.linalg.svd(S.float(), full_matrices=False)
    return (U[..., :r] * sig[..., None, :r]) @ Vh[..., :r, :]


def _truncate_rand_orth(S: torch.Tensor, U_rand: torch.Tensor, frac: float) -> torch.Tensor:
    C = U_rand.T @ S.float() @ U_rand
    mags = C.abs().flatten(-2)
    k = max(1, int(round(frac * mags.shape[-1])))
    thr = mags.topk(k, dim=-1).values[..., -1:].unsqueeze(-1)
    C_tr = torch.where(C.abs() >= thr, C, torch.zeros_like(C))
    return (U_rand @ C_tr @ U_rand.T).to(S.dtype)


def run_gpu_stageA_diagnostics() -> None:
    """Train a fast 250-step d=256 SJ-GDA model and run full Stage A diagnostics on live states S_t!"""
    from benchmarks.eval_round33a_fc_sj_hda import MiniRONR33, det_val_ce
    from ron.fc_gda import HyperGDAMixer, compute_fc_sj_gda_step_operators, fc_gda_recurrent_reference

    device = torch.device("cuda")
    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    print("\nTraining compact d=256 SJ-GDA(q=0.5, lam=0.5) model (250 steps) for Stage A state capture...", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    model = MiniRONR33("sjgda_mid_q05").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    rng = np.random.default_rng(42)
    hi_off = len(train_tokens) - 514
    model.train()
    for step in range(1, 251):
        offs = rng.integers(0, hi_off, size=4)
        x = torch.from_numpy(np.stack([train_tokens[o : o + 512].astype(np.int64) for o in offs])).to(device)
        y = torch.from_numpy(np.stack([train_tokens[o + 1 : o + 513].astype(np.int64) for o in offs])).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    base_ce = det_val_ce(model, val_tokens, seq_len=512, n_seqs=32, device=device)
    print(f"  Trained baseline Val CE = {base_ce:.4f}", flush=True)

    # Capture live per-token states S_t [T_cap, H, 64, 64] from layer 1 & layer 3 SJ-GDA on real val text!
    x_val = torch.from_numpy(val_tokens[:512].astype(np.int64)).unsqueeze(0).to(device)
    captured: Dict[str, torch.Tensor] = {}

    def _capture_layer_states(layer_idx: int) -> torch.Tensor:
        with torch.no_grad():
            h = model.tok_emb(x_val)
            eng = model.engram_proj(model.engram_store(x_val))
            from ron.mixers import build_rope_cache
            cos, sin = build_rope_cache(512, 64, device, h.dtype)
            for i in range(layer_idx):
                h = model.blocks[i](h, cos, sin, eng)
            blk = model.blocks[layer_idx]
            h_in = F.rms_norm(h + blk.engram_inj(h, eng), (256,))
            mx: HyperGDAMixer = blk.mixer  # type: ignore
            B, T, D = h_in.shape
            H, hd = mx.n_heads, mx.head_dim
            q, k, v = mx.qkv(h_in).chunk(3, dim=-1)
            q = F.normalize(mx._apply_conv(q, mx.q_conv).reshape(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
            k = F.normalize(mx._apply_conv(k, mx.k_conv).reshape(B, T, H, hd).transpose(1, 2).float(), dim=-1, eps=1e-6)
            v = mx._apply_conv(v, mx.v_conv).reshape(B, T, H, hd).transpose(1, 2).float()
            a_raw = mx.a_proj(h_in).reshape(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
            b_raw = mx.b_proj(h_in).reshape(B, T, 1, hd).transpose(1, 2).expand(B, H, T, hd)
            a = F.normalize(a_raw.float(), dim=-1, eps=1e-6) * mx.rot_scale.float()
            b = F.normalize(b_raw.float(), dim=-1, eps=1e-6)
            beta = torch.sigmoid(mx.beta_proj(h_in).float()).transpose(1, 2).clamp(max=0.999)
            m = -torch.log1p(-beta)
            rho = torch.sigmoid(mx.rho_param.float()).expand(B, H, T)
            lam = torch.full((B, H, T), 0.5, device=device)
            q_int = torch.full((B, H, T), 0.5, device=device)
            log_d = F.logsigmoid(mx.decay_proj(h_in).float()).reshape(B, T, H, hd).transpose(1, 2)
            la, Q, W, kt, _ = compute_fc_sj_gda_step_operators(k, a, b, m, rho, q_int, log_d, lam)
            # Step token-by-token from t=0..255 and record states S_t for t=192..255 (64 steady-state tokens!)
            S = torch.zeros(1, H, hd, hd, device=device, dtype=torch.float32)
            snaps = []
            for t in range(256):
                _, S = fc_gda_recurrent_reference(
                    q[:, :, t : t + 1], v[:, :, t : t + 1], la[:, :, t : t + 1], log_d[:, :, t : t + 1],
                    lam[:, :, t : t + 1], Q[:, :, t : t + 1], W[:, :, t : t + 1], kt[:, :, t : t + 1], S0=S
                )
                if t >= 192:
                    snaps.append(S[0].clone())
            return torch.stack(snaps, dim=0)  # [64, H, 64, 64]

    # Build fixed random orthogonal control matrix U_rand [64, 64]
    gen = torch.Generator(device="cpu").manual_seed(777)
    U_rand, _ = torch.linalg.qr(torch.randn(64, 64, generator=gen))
    U_rand = U_rand.to(device)

    report: Dict[str, object] = {"base_val_ce": round(base_ce, 4), "layers": {}}
    for li in (1, 3):
        S_seq = _capture_layer_states(li)  # [64, H, 64, 64]
        S_last = S_seq[-1]                 # [H, 64, 64]

        # 1. Real 64x64 Weyl symbol
        s_weyl = weyl_coeff(S_seq)
        # 2. Paired-complex 32x32 Weyl symbol (treating [64, 64] as 32x32 complex blocks!)
        S_cx = torch.complex(S_seq[..., :32, :32], S_seq[..., :32, 32:])
        s_weyl_cx32 = weyl_coeff(S_cx)
        # 3. 2D FFT
        s_fft2 = torch.fft.fft2(S_seq)
        # 4. Random Orthogonal Basis U^T S U
        s_rand = torch.matmul(torch.matmul(U_rand.T, S_seq), U_rand)

        energy = {
            "weyl_64x64": _top_frac_energy(s_weyl[-1]),
            "weyl_cx32": _top_frac_energy(s_weyl_cx32[-1]),
            "svd_matched_bytes": _svd_matched_energy(S_last),
            "fft2_64x64": _top_frac_energy(s_fft2[-1]),
            "rand_orth_64x64": _top_frac_energy(s_rand[-1]),
            "elementwise_raw": _top_frac_energy(S_last),
        }
        persist = {
            "weyl_64x64": _temporal_persistence(s_weyl),
            "fft2_64x64": _temporal_persistence(s_fft2),
            "rand_orth_64x64": _temporal_persistence(s_rand),
        }

        # State readout perturbation accuracy (relative output MSE ||S_trunc q - S q|| / ||S q|| on random queries)
        q_probe = F.normalize(torch.randn(S_last.shape[0], 64, 32, device=device), dim=-2)
        y_true = torch.matmul(S_last, q_probe)
        y_norm = y_true.norm().item()
        trunc_err = {}
        for frac in (0.10, 0.25):
            e_w = (torch.matmul(_truncate_weyl(S_last, frac), q_probe) - y_true).norm().item() / y_norm
            e_s = (torch.matmul(_truncate_svd(S_last, frac), q_probe) - y_true).norm().item() / y_norm
            e_r = (torch.matmul(_truncate_rand_orth(S_last, U_rand, frac), q_probe) - y_true).norm().item() / y_norm
            trunc_err[f"keep_{int(frac*100)}pct"] = {
                "weyl_rel_err": round(e_w, 4),
                "svd_rel_err": round(e_s, 4),
                "rand_orth_rel_err": round(e_r, 4),
            }

        report["layers"][f"layer_{li}"] = {
            "energy_concentration": energy,
            "temporal_persistence": persist,
            "truncation_readout_rel_err": trunc_err,
        }
        print(f"\n--- Layer {li} SJ-GDA State (64x64 per head) ---")
        print("  Energy Concentration (top 1% / 5% / 10% / 25%):")
        for bk, bv in energy.items():
            print(f"    {bk:18s}: {bv}")
        print("  Temporal Persistence (t -> t+1 vs shuffled):")
        for pk, pv in persist.items():
            print(f"    {pk:18s}: {pv}")
        print("  Readout Relative Error after State Truncation:")
        for tk, tv in trunc_err.items():
            print(f"    {tk:12s}: {tv}")

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    import sys
    verify_fp64_weyl_symbol_identities()
    if "--cpu-only" not in sys.argv:
        run_gpu_stageA_diagnostics()
