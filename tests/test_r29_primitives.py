"""CPU verification of all 5 Round 29 primitives (`ron/rog_primitives.py`)."""

import torch
from ron.rog_primitives import (
    MultiResSlidingConvCSA,
    MultiScaleInputPyramid,
    ROGEnhancedGDAMixer,
    Strip2HyperopSwiGLUFFN,
    strip2_mq_shifted,
)
from ron.mixers import build_rope_cache

torch.manual_seed(0)
B, T, D = 2, 32, 64

def check_causality(mod, name, needs_rope=False):
    x1 = torch.randn(B, T, D, requires_grad=True)
    cos, sin = build_rope_cache(T, D // 4, x1.device, x1.dtype)
    out1 = mod(x1, cos=cos, sin=sin)[0] if needs_rope else mod(x1)
    out1.pow(2).mean().backward()
    assert torch.isfinite(out1).all() and torch.isfinite(x1.grad).all(), f"{name}: non-finite grad"
    x2 = x1.detach().clone()
    x2[:, 17:, :] = torch.randn_like(x2[:, 17:, :])
    with torch.no_grad():
        ya = mod(x1.detach(), cos=cos, sin=sin)[0] if needs_rope else mod(x1.detach())
        yb = mod(x2, cos=cos, sin=sin)[0] if needs_rope else mod(x2)
    err = (ya[:, :17] - yb[:, :17]).abs().max().item()
    assert err == 0.0, f"{name} causality violated: {err}"
    print(f"[PASS] {name:28s}: causality={err:.2e}, finite grads")

check_causality(MultiScaleInputPyramid(D), "MultiScaleInputPyramid", needs_rope=False)
check_causality(MultiResSlidingConvCSA(D, n_heads=4, n_kv_heads=2), "MultiResSlidingConvCSA", needs_rope=True)
check_causality(ROGEnhancedGDAMixer(D, n_heads=4, use_protection=True), "ROG ProtectedGDAMixer", needs_rope=True)
check_causality(ROGEnhancedGDAMixer(D, n_heads=4, use_defect_clock=True), "ROG DefectClockGDAMixer", needs_rope=True)
check_causality(Strip2HyperopSwiGLUFFN(D, hidden_dim=128, ffn_kind="quat"), "Strip2HyperopSwiGLUFFN", needs_rope=False)

# Exact Paper-3 Strip-2 fixed identity check: M_q(a, 1) == a for ALL q in (0.05..0.95)!
a = torch.linspace(1.2, 5.0, 20)
b1 = torch.ones_like(a)
for qv in (0.1, 0.5, 0.9):
    y = strip2_mq_shifted(a, b1, torch.full_like(a, qv))
    id_err = (y - a).abs().max().item()
    assert id_err < 1e-5, f"Strip-2 identity failed at q={qv}: {id_err}"
print("[PASS] Paper-3 Strip-2 fixed identity M_q(a, 1) == a verified (<1e-5) across q in {0.1, 0.5, 0.9}!")
print("\nALL ROUND 29 PRIMITIVE CPU TESTS PASSED!")
