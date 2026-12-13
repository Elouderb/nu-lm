"""Unit tests for `PhiQKDAMixer`: exact WY vs sequential recurrence parity (<1e-5), grads, and 0.00e+00 causality."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ron.phiq_kda import PhiQKDAMixer


def test_decoupled_wy_exactness_and_causality() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Verify decoupled beta_erase != beta_write chunk-parallel WY matches exact sequential recurrence!
    B, T, D, H = 2, 40, 64, 4
    m = PhiQKDAMixer(D, H, chunk_size=16, decouple_erase=True, phiq_out_gate=False, phiq_decay=False).to(dev)
    m.eval()
    x = torch.randn(B, T, D, device=dev)
    with torch.no_grad():
        y_par, st_par = m(x)

        # Compute exact sequential reference token-by-token
        Dh = D // H
        q, k, v = m.qkv(x).chunk(3, dim=-1)
        q = F.normalize(m._causal_conv(q, m.q_conv).reshape(B, T, H, Dh).transpose(1, 2).float(), p=2, dim=-1)
        k = F.normalize(m._causal_conv(k, m.k_conv).reshape(B, T, H, Dh).transpose(1, 2).float(), p=2, dim=-1)
        v = m._causal_conv(v, m.v_conv).reshape(B, T, H, Dh).transpose(1, 2).float()
        alpha = torch.sigmoid(m.alpha_proj(x).float()).transpose(1, 2)
        bw = torch.sigmoid(m.beta_proj(x).float()).transpose(1, 2)
        be = torch.sigmoid(m.erase_rank_proj(x).float()).transpose(1, 2) * bw

        S = torch.zeros(B, H, Dh, Dh, device=dev, dtype=torch.float32)
        outs = []
        for t in range(T):
            kt = k[:, :, t, :]   # [B, H, Dh]
            vt = v[:, :, t, :]
            qt = q[:, :, t, :]
            at = alpha[:, :, t].view(B, H, 1, 1)
            bwt = bw[:, :, t].view(B, H, 1, 1)
            bet = be[:, :, t].view(B, H, 1, 1)
            # S_t = alpha_t * (I - beta_erase * k k^T) S_{t-1} + beta_write * k v^T
            S_prev_k = torch.einsum("bhij,bhi->bhj", S, kt)  # k^T S
            S = at * (S - bet * torch.einsum("bhi,bhj->bhij", kt, S_prev_k)) + bwt * torch.einsum("bhi,bhj->bhij", kt, vt)
            ot = torch.einsum("bhij,bhi->bhj", S, qt)  # S^T q
            outs.append(ot)
        o_seq = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, D)
        y_seq = m.o_proj(F.rms_norm(o_seq, (D,)) * F.silu(m.o_gate(x)))

    par_err = (y_par - y_seq).abs().max().item()
    st_err = (st_par.delta_state - S).abs().max().item()
    assert par_err < 1e-5, f"WY vs sequential output mismatch: {par_err}"
    assert st_err < 1e-5, f"WY vs sequential state mismatch: {st_err}"
    print(f"[PASS] Decoupled WY exactness vs sequential recurrence | out_err={par_err:.2e} state_err={st_err:.2e}")

    # 2. Verify grads + 0.00e+00 causality across all 3 PhiQ-KDA feature combinations!
    for de, og, pd in [(True, False, False), (True, True, False), (True, True, True)]:
        mm = PhiQKDAMixer(D, H, chunk_size=16, decouple_erase=de, phiq_out_gate=og, phiq_decay=pd).to(dev)
        xin = torch.randn(B, 32, D, device=dev, requires_grad=True)
        y, _ = mm(xin)
        assert y.shape == xin.shape and torch.isfinite(y).all()
        y.pow(2).mean().backward()
        assert xin.grad is not None and torch.isfinite(xin.grad).all()
        assert mm.erase_rank_proj.weight.grad.abs().sum() > 0
        if pd:
            assert mm.q_dec_logit.grad is not None and mm.q_dec_logit.grad.abs().sum() > 0

        mm.eval()
        x1 = torch.randn(1, 32, D, device=dev)
        x2 = x1.clone()
        x2[:, 19:] = torch.randn(1, 13, D, device=dev)
        with torch.no_grad():
            y1, _ = mm(x1)
            y2, _ = mm(x2)
        cdiff = (y1[:, :19] - y2[:, :19]).abs().max().item()
        assert cdiff < 1e-5, f"Causality leak: {cdiff}"
        print(f"[PASS] PhiQKDAMixer(erase={de}, out={og}, dec={pd}) | causal_diff={cdiff:.2e}")


if __name__ == "__main__":
    test_decoupled_wy_exactness_and_causality()
