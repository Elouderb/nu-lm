"""CPU unit tests for Round 32: Signed Geometric SwiGLU, Full-DOF Hamilton SwiGLU,
Learned Symmetry Breaking, Geometric Engram Injectors, and Engram->CSA/GDA hooks."""

from __future__ import annotations

import torch

from ron.complex_ffn import QuaternionTernaryFFN, _quat_mul
from ron.engram import EngramInjector, EngramTableStore
from ron.rog_primitives import MultiResSlidingConvCSA, ROGEnhancedGDAMixer


def _right_su2_rotate(x: torch.Tensor, r_unit: torch.Tensor) -> torch.Tensor:
    q = x.reshape(*x.shape[:-1], x.shape[-1] // 4, 4)
    return _quat_mul(q, r_unit).reshape_as(x)


def test_su2_equivariance_and_grads() -> None:
    torch.manual_seed(0)
    B, T, D, H = 2, 8, 32, 64
    x = torch.randn(B, T, D, requires_grad=True)
    r = torch.tensor([0.37, -0.52, 0.61, 0.46914816])
    r = r / r.norm()

    for act in ("signed_geom", "hamilton_swiglu"):
        ffn = QuaternionTernaryFFN(D, H, act=act)
        y1 = _right_su2_rotate(ffn(x), r)
        y2 = ffn(_right_su2_rotate(x, r))
        err = (y1 - y2).abs().max().item()
        assert err < 1e-5, f"{act} violated right-SU(2) equivariance: max_err={err}"
        y2.sum().backward()
        for n, p in ffn.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {act}.{n}"
        print(f"[PASS] QuaternionTernaryFFN({act:15s}) exact right-SU(2) equivariance: max_err={err:.2e}")

    # Confirm sym_break blends cleanly and breaks SU(2) as expected (lam=0.5)
    ffn_sb = QuaternionTernaryFFN(D, H, act="sym_break")
    y_sb = ffn_sb(x)
    y_sb.sum().backward()
    assert ffn_sb.sym_break_logit.grad is not None and torch.isfinite(ffn_sb.sym_break_logit.grad).all()
    print("[PASS] QuaternionTernaryFFN(sym_break) forward + grad OK")


def test_engram_modes_causality_and_grads() -> None:
    torch.manual_seed(1)
    B, T, D = 2, 16, 32
    ids1 = torch.randint(0, 1000, (B, T))
    ids2 = ids1.clone()
    ids2[:, T // 2 :] = torch.randint(0, 1000, (B, T - T // 2))

    store = EngramTableStore(engram_dim=32, num_heads_per_order=4, table_size=256, tensorized=False)
    e1 = store(ids1)
    e2 = store(ids2)
    assert (e1[:, : T // 2] - e2[:, : T // 2]).abs().max().item() == 0.0

    h1 = torch.randn(B, T, D, requires_grad=True)
    h2 = h1.detach().clone()
    h2[:, T // 2 :] = torch.randn(B, T - T // 2, D)

    for mode in ("scalar", "quat_signed", "quat_hamilton"):
        for mc in (False, True):
            inj = EngramInjector(D, D, lean=True, gate_mode=mode, multi_conv=mc, max_visits=2)
            # Perturb conv weights slightly to verify causal padding (not just zero-init)
            if mc:
                with torch.no_grad():
                    inj.dw_conv2.weight.normal_(std=0.05)
                    inj.dw_conv4.weight.normal_(std=0.05)
            o1 = inj(h1, e1, visit_idx=0)
            o2 = inj(h2, e2, visit_idx=0)
            c_err = (o1[:, : T // 2] - o2[:, : T // 2]).abs().max().item()
            assert c_err < 1e-6, f"Engram({mode}, mc={mc}) causality error={c_err}"
            o1.sum().backward(retain_graph=True)
            for n, p in inj.named_parameters():
                if n == "gate_scale":
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                else:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {mode}.{n}"
            inj.zero_grad()
            print(f"[PASS] EngramInjector(mode={mode:13s}, multi_conv={str(mc):5s}) causality={c_err:.2e} & grads finite")


def test_engram_csa_and_gda_hooks() -> None:
    torch.manual_seed(2)
    B, T, D, H = 2, 32, 32, 4
    x1 = torch.randn(B, T, D, requires_grad=True)
    e1 = torch.randn(B, T, D)
    x2 = x1.detach().clone()
    e2 = e1.clone()
    x2[:, T // 2 :] = torch.randn(B, T - T // 2, D)
    e2[:, T // 2 :] = torch.randn(B, T - T // 2, D)

    csa = MultiResSlidingConvCSA(D, H, n_kv_heads=2, local_w=8, strides=(4, 8), engram_kv=True)
    with torch.no_grad():
        csa.engram_k_proj.weight.normal_(std=0.05)
        csa.engram_v_proj.weight.normal_(std=0.05)
    y1, _ = csa(x1, engram_raw=e1)
    y2, _ = csa(x2, engram_raw=e2)
    c_csa = (y1[:, : T // 2] - y2[:, : T // 2]).abs().max().item()
    assert c_csa < 1e-6, f"Engram-CSA causality failed: {c_csa}"
    y1.sum().backward()
    assert csa.engram_k_proj.weight.grad is not None and csa.engram_k_proj.weight.grad.abs().sum() > 0
    print(f"[PASS] MultiResSlidingConvCSA(engram_kv=True) causality={c_csa:.2e} & grads non-zero")

    x1_g = torch.randn(B, T, D, requires_grad=True)
    x2_g = x1_g.detach().clone()
    x2_g[:, T // 2 :] = torch.randn(B, T - T // 2, D)
    gda = ROGEnhancedGDAMixer(D, H, chunk_size=8, use_defect_clock=False, shared_rot_plane=True, engram_clock=True)
    with torch.no_grad():
        gda.engram_clock_gain.fill_(0.5)
    yg1, _ = gda(x1_g, engram_raw=e1)
    yg2, _ = gda(x2_g, engram_raw=e2)
    c_gda = (yg1[:, : T // 2] - yg2[:, : T // 2]).abs().max().item()
    assert c_gda < 1e-5, f"Engram-GDA causality failed: {c_gda}"
    yg1.sum().backward()
    assert gda.engram_clock_gain.grad is not None and torch.isfinite(gda.engram_clock_gain.grad).all()
    print(f"[PASS] ROGEnhancedGDAMixer(engram_clock=True) causality={c_gda:.2e} & grads finite")


if __name__ == "__main__":
    test_su2_equivariance_and_grads()
    test_engram_modes_causality_and_grads()
    test_engram_csa_and_gda_hooks()
    print("\nALL ROUND 32 CPU VERIFICATION TESTS PASSED!")
