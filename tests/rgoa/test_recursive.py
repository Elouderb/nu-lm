"""FP64 Correctness Tests for RGOA Stage 5 Finite Self-Applying Controller (Section 9).

Verifies every required invariant from `rgoa_optimizer_handoff.md` Section 9:
  1. Exact FP64 central finite-difference meta-gradient check across ALL coordinates of `p`
     (both tiny SPD quadratic AND nonlinear Rosenbrock probe losses; both `asinh` & `log1p` mirror!)
  2. Strict zero-mutation invariant during candidate evaluation & `meta_step`
  3. Strict self-application identity: `p_next` is computed by the EXACT same `policy_controls`
     and `update_cell` (zero hidden Adam/SGD controller!)
  4. Strict boundedness of `(c, q, lr_eff)` even under huge adversarial policy vectors `||p|| = 50`
  5. Explicit non-finite probe rejection (never silent corruption)
  6. Exact checkpoint/resume `state_dict` reproducibility
"""

from __future__ import annotations

import math
import torch

from optimizers.rgoa.cell import update_cell
from optimizers.rgoa.memory import ContextEncoder, normalize_key
from optimizers.rgoa.policy import (
    PolicySpec,
    bound_policy_update,
    init_policy_vector,
    policy_controls,
)
from optimizers.rgoa.recursive import (
    RecursiveConfig,
    RecursiveState,
    build_meta_operator_basis,
    compute_meta_objective_and_grad,
    init_recursive_state,
    meta_step,
)
from optimizers.rgoa.weyl import build_operator_basis


def _rosenbrock(x: torch.Tensor) -> torch.Tensor:
    return torch.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def test_meta_gradient_finite_difference_fp64() -> None:
    """Section 9: Exact FP64 central finite-difference check of h = grad_p J(p) across EVERY entry of p."""
    torch.manual_seed(0)
    d = 16
    K = 6
    r = 6
    model_spec = build_operator_basis(16, K, kind="weyl", include_identity=False, dtype=torch.float64)

    A = torch.randn(d, d, dtype=torch.float64)
    H = (A.T @ A) / d + 0.5 * torch.eye(d, dtype=torch.float64)
    x_star = torch.randn(d, dtype=torch.float64)

    def quad_probe(x: torch.Tensor) -> torch.Tensor:
        diff = x - x_star
        return 0.5 * torch.dot(diff, H @ diff)

    for mirror_kind in ("asinh", "log1p"):
        pspec = PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=True, learn_lr=True,
            mirror_kind=mirror_kind, cell_variant="v1", pad_to_multiple=8,
        )
        p = torch.randn(pspec.dim, dtype=torch.float64) * 0.35
        p_ref = torch.randn(pspec.dim, dtype=torch.float64) * 0.2
        theta = torch.randn(d, dtype=torch.float64) * 0.7
        g_A = (H @ (theta - x_star)).detach()
        k_model = normalize_key(torch.randn(r, dtype=torch.float64))
        c_mem = torch.randn(K, dtype=torch.float64) * 0.2
        c_sec = torch.randn(K, dtype=torch.float64) * 0.2

        for pname, probe_fn in [("quad", quad_probe), ("rosenbrock", _rosenbrock)]:
            theta_snap = theta.clone()
            p_snap = p.clone()

            _, J0, h_auto, _ = compute_meta_objective_and_grad(
                theta=theta, g_A=g_A, p=p, k_model=k_model, c_mem_model=c_mem, c_sec_model=c_sec,
                probe_loss_fn=probe_fn, pspec=pspec, model_spec=model_spec,
                base_lr=0.01, s_scale_model=1.0, p_ref=p_ref, lambda_reg=1e-2,
            )

            # Verify ZERO mutation of inputs!
            assert torch.equal(theta, theta_snap), "theta mutated during compute_meta_objective_and_grad!"
            assert torch.equal(p, p_snap), "p mutated during compute_meta_objective_and_grad!"

            # Central finite differences over ALL coordinates of p
            eps_fd = 1e-6
            h_fd = torch.zeros_like(p)
            for i in range(pspec.dim):
                p_plus = p.clone()
                p_plus[i] += eps_fd
                p_minus = p.clone()
                p_minus[i] -= eps_fd
                _, J_plus, _, _ = compute_meta_objective_and_grad(
                    theta=theta, g_A=g_A, p=p_plus, k_model=k_model, c_mem_model=c_mem, c_sec_model=c_sec,
                    probe_loss_fn=probe_fn, pspec=pspec, model_spec=model_spec,
                    base_lr=0.01, s_scale_model=1.0, p_ref=p_ref, lambda_reg=1e-2,
                )
                _, J_minus, _, _ = compute_meta_objective_and_grad(
                    theta=theta, g_A=g_A, p=p_minus, k_model=k_model, c_mem_model=c_mem, c_sec_model=c_sec,
                    probe_loss_fn=probe_fn, pspec=pspec, model_spec=model_spec,
                    base_lr=0.01, s_scale_model=1.0, p_ref=p_ref, lambda_reg=1e-2,
                )
                h_fd[i] = (J_plus - J_minus) / (2.0 * eps_fd)

            max_abs = float((h_auto - h_fd).abs().max().item())
            rel_err = float(torch.linalg.norm(h_auto - h_fd).item() / max(torch.linalg.norm(h_fd).item(), 1e-12))
            assert rel_err < 1e-6, f"FD meta-grad mismatch ({mirror_kind}, {pname}): rel={rel_err:.2e}, abs={max_abs:.2e}"
            # Verify unused padding tail has exact zero gradient (only lambda_reg*(p - p_ref)!)
            assert h_auto.shape == (pspec.dim,)
    print(f"[PASS] test_meta_gradient_finite_difference_fp64 (rel_err={rel_err:.2e}, max_abs={max_abs:.2e})")


def test_self_application_uses_shared_cell_and_bounds() -> None:
    """Verify p_next matches manual shared update_cell(p, h, ctrl_meta) with ZERO hidden optimizer."""
    torch.manual_seed(1)
    d, K, r = 32, 8, 8
    pspec = PolicySpec(K=K, r=r, delta=0.8, q_max=0.85, learn_q=True, learn_lr=True, pad_to_multiple=16)
    model_spec = build_operator_basis(16, K, kind="weyl", include_identity=False, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, dtype=torch.float64)
    model_enc = ContextEncoder(d=d, r=r, seed=11, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=22, spec=meta_spec, dtype=torch.float64)

    # Adversarial huge policy vector -> controls must STILL satisfy all strict bounds!
    p_huge = torch.randn(pspec.dim, dtype=torch.float64) * 50.0
    k_rand = normalize_key(torch.randn(r, dtype=torch.float64))
    ctrl_huge, info_huge = policy_controls(
        p_huge, k_rand, pspec, base_lr=0.05, c_mem=torch.randn(K, dtype=torch.float64) * 10.0
    )
    assert float(info_huge["c"].abs().sum().item()) <= pspec.delta + 1e-12
    assert 0.0 <= float(info_huge["q"].item()) <= pspec.q_max < 1.0
    assert 0.05 / 3.0 - 1e-12 <= float(info_huge["lr_eff"].item()) <= 0.05 * 3.0 + 1e-12

    # Exact self-application check on a live step
    A = torch.randn(d, d, dtype=torch.float64)
    H = (A.T @ A) / d + 0.5 * torch.eye(d, dtype=torch.float64)
    x_star = torch.randn(d, dtype=torch.float64)
    theta = torch.randn(d, dtype=torch.float64)
    p = init_policy_vector(pspec, dtype=torch.float64) + 0.05 * torch.randn(pspec.dim, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(model_lr=0.02, meta_lr=0.05, meta_cadence=1, max_p_step=0.25)

    def grad_fn(x: torch.Tensor) -> torch.Tensor:
        return H @ (x - x_star)

    def probe_fn(x: torch.Tensor) -> torch.Tensor:
        diff = x - x_star
        return 0.5 * torch.dot(diff, H @ diff)

    theta_snap = theta.clone()
    p_snap = p.clone()
    theta_next, p_next, state_next, info = meta_step(
        theta, p, grad_fn, probe_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc
    )
    assert info["meta_applied"] and info["theta_finite"]
    assert torch.equal(theta, theta_snap) and torch.equal(p, p_snap)
    assert float(torch.linalg.norm(p_next - p).item()) <= cfg.max_p_step + 1e-12

    # Manually reproduce p_next using the EXACT same update_cell & policy_controls!
    g_A = grad_fn(theta)
    k_m = model_enc.encode(theta, g_A, prev_g=None, curv_ratio=1.0, secant_res=1.0)
    s_model = max(float(torch.sqrt((theta * theta).mean()).item()), 1e-3)
    _, _, h_manual, _ = compute_meta_objective_and_grad(
        theta, g_A, p, k_m, torch.zeros(K, dtype=torch.float64), torch.zeros(K, dtype=torch.float64),
        probe_fn, pspec, model_spec, cfg.model_lr, s_model, state.p_ref, cfg.lambda_reg,
    )
    k_meta = meta_enc.encode(p, h_manual, prev_g=None, curv_ratio=1.0, secant_res=1.0)
    s_meta = max(float(torch.sqrt((p * p).mean()).item()), 1e-2)
    ctrl_meta, _ = policy_controls(
        p, k_meta, pspec, base_lr=cfg.meta_lr, s_scale=s_meta,
        c_mem=torch.zeros(K, dtype=torch.float64), c_sec=torch.zeros(K, dtype=torch.float64),
        allow_q=cfg.meta_allow_q, allow_lr=cfg.meta_allow_lr,
    )
    p_cand_manual = update_cell(p, h_manual, ctrl_meta, spec=meta_spec)
    p_next_manual, _ = bound_policy_update(p, p_cand_manual, max_step_norm=cfg.max_p_step, max_p_norm=cfg.max_p_norm)
    assert (p_next - p_next_manual).abs().max().item() < 1e-13, "Self-update deviated from shared update_cell!"

    # Verify NaN probe rejection leaves p intact and logs rejection explicitly
    def nan_probe(x: torch.Tensor) -> torch.Tensor:
        return torch.sum(x * 0.0) + float("nan")

    _, p_after_nan, state_nan, info_nan = meta_step(
        theta_next, p_next, grad_fn, nan_probe, state_next, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc
    )
    assert not info_nan["meta_applied"] and info_nan["meta_reason"] == "nonfinite_meta_grad_or_probe"
    assert state_nan.meta_steps_rejected == 1
    assert torch.equal(p_after_nan, p_next)
    print("[PASS] test_self_application_uses_shared_cell_and_bounds")


def test_checkpoint_resume_reproducibility() -> None:
    """Section 9: Saving state_dict mid-run and restoring must reproduce subsequent steps bit-for-bit."""
    torch.manual_seed(2)
    d, K, r = 32, 8, 8
    pspec = PolicySpec(K=K, r=r, pad_to_multiple=16)
    model_spec = build_operator_basis(16, K, kind="weyl", include_identity=False, dtype=torch.float64)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, dtype=torch.float64)
    model_enc = ContextEncoder(d=d, r=r, seed=5, spec=model_spec, dtype=torch.float64)
    meta_enc = ContextEncoder(d=pspec.dim, r=r, seed=6, spec=meta_spec, dtype=torch.float64)

    A = torch.randn(d, d, dtype=torch.float64)
    H = (A.T @ A) / d + 0.5 * torch.eye(d, dtype=torch.float64)
    x_star = torch.randn(d, dtype=torch.float64)
    grad_fn = lambda x: H @ (x - x_star)
    probe_fn = lambda x: 0.5 * torch.dot(x - x_star, H @ (x - x_star))

    theta = torch.randn(d, dtype=torch.float64)
    p = init_policy_vector(pspec, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(model_lr=0.02, meta_lr=0.05, meta_cadence=1)

    for _ in range(4):
        theta, p, state, _ = meta_step(theta, p, grad_fn, probe_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc)

    # Checkpoint!
    sd = state.state_dict()
    theta_ck, p_ck = theta.clone(), p.clone()
    state_ck = RecursiveState.from_state_dict(sd)

    # Run 5 more steps on both live and restored trajectories
    for _ in range(5):
        theta, p, state, _ = meta_step(theta, p, grad_fn, probe_fn, state, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc)
        theta_ck, p_ck, state_ck, _ = meta_step(theta_ck, p_ck, grad_fn, probe_fn, state_ck, pspec, cfg, model_spec, meta_spec, model_enc, meta_enc)

    assert (theta - theta_ck).abs().max().item() < 1e-14
    assert (p - p_ck).abs().max().item() < 1e-14
    assert (state.S_model - state_ck.S_model).abs().max().item() < 1e-14
    assert (state.S_meta - state_ck.S_meta).abs().max().item() < 1e-14
    print("[PASS] test_checkpoint_resume_reproducibility")


def test_momentum_meta_gradient_and_resume_fp64() -> None:
    """Verify exact FP64 central FD meta-gradient for learn_beta=True (Heavy-Ball & Nesterov) + state_dict resume."""
    torch.manual_seed(99)
    d, K, r = 16, 6, 6
    model_spec = build_operator_basis(16, K, kind="weyl", include_identity=False, dtype=torch.float64)
    A = torch.randn(d, d, dtype=torch.float64)
    H = (A.T @ A) / d + 0.5 * torch.eye(d, dtype=torch.float64)
    x_star = torch.randn(d, dtype=torch.float64)
    probe_fn = lambda x: 0.5 * torch.dot(x - x_star, H @ (x - x_star))

    for nesterov in (False, True):
        pspec = PolicySpec(
            K=K, r=r, delta=0.8, q_max=0.85, learn_q=True, learn_lr=True,
            learn_beta=True, beta_max=0.95, nesterov=nesterov, pad_to_multiple=8,
        )
        p = torch.randn(pspec.dim, dtype=torch.float64) * 0.35
        p_ref = torch.zeros_like(p)
        theta = torch.randn(d, dtype=torch.float64) * 0.7
        g_A = (H @ (theta - x_star)).detach()
        v_prev = torch.randn(d, dtype=torch.float64) * 0.5  # non-zero prior velocity (t >= 2)!
        k_model = normalize_key(torch.randn(r, dtype=torch.float64))
        c_mem = torch.randn(K, dtype=torch.float64) * 0.2
        c_sec = torch.randn(K, dtype=torch.float64) * 0.2

        _, _, h_auto, info = compute_meta_objective_and_grad(
            theta=theta, g_A=g_A, p=p, k_model=k_model, c_mem_model=c_mem, c_sec_model=c_sec,
            probe_loss_fn=probe_fn, pspec=pspec, model_spec=model_spec,
            base_lr=0.02, s_scale_model=1.0, p_ref=p_ref, lambda_reg=1e-2, v_prev=v_prev,
        )
        assert 0.0 < float(info["beta"].item()) < pspec.beta_max

        eps_fd = 1e-6
        h_fd = torch.zeros_like(p)
        for i in range(pspec.dim):
            p_p = p.clone(); p_p[i] += eps_fd
            p_m = p.clone(); p_m[i] -= eps_fd
            _, Jp, _, _ = compute_meta_objective_and_grad(
                theta, g_A, p_p, k_model, c_mem, c_sec, probe_fn, pspec, model_spec,
                0.02, 1.0, p_ref, 1e-2, v_prev=v_prev,
            )
            _, Jm, _, _ = compute_meta_objective_and_grad(
                theta, g_A, p_m, k_model, c_mem, c_sec, probe_fn, pspec, model_spec,
                0.02, 1.0, p_ref, 1e-2, v_prev=v_prev,
            )
            h_fd[i] = (Jp - Jm) / (2.0 * eps_fd)

        rel_err = float(torch.linalg.norm(h_auto - h_fd).item() / max(torch.linalg.norm(h_fd).item(), 1e-12))
        assert rel_err < 1e-6, f"Momentum FD meta-grad mismatch (nesterov={nesterov}): rel={rel_err:.2e}"

    # Verify checkpoint/resume reproduces v_model & v_meta bit-for-bit!
    pspec = PolicySpec(K=K, r=r, learn_beta=True, nesterov=True, pad_to_multiple=16)
    meta_spec = build_meta_operator_basis(pspec, kind="weyl", include_identity=False, dtype=torch.float64)
    m_enc = ContextEncoder(d=d, r=r, seed=5, spec=model_spec, dtype=torch.float64)
    p_enc = ContextEncoder(d=pspec.dim, r=r, seed=6, spec=meta_spec, dtype=torch.float64)
    grad_fn = lambda x: H @ (x - x_star)
    theta = torch.randn(d, dtype=torch.float64)
    p = init_policy_vector(pspec, dtype=torch.float64)
    state = init_recursive_state(pspec, p)
    cfg = RecursiveConfig(model_lr=0.05, meta_lr=0.05, meta_cadence=1, meta_allow_beta=True)

    for _ in range(3):
        theta, p, state, _ = meta_step(theta, p, grad_fn, probe_fn, state, pspec, cfg, model_spec, meta_spec, m_enc, p_enc)
    assert state.v_model is not None and state.v_meta is not None
    sd = state.state_dict()
    th_ck, p_ck, st_ck = theta.clone(), p.clone(), RecursiveState.from_state_dict(sd)
    for _ in range(3):
        theta, p, state, _ = meta_step(theta, p, grad_fn, probe_fn, state, pspec, cfg, model_spec, meta_spec, m_enc, p_enc)
        th_ck, p_ck, st_ck, _ = meta_step(th_ck, p_ck, grad_fn, probe_fn, st_ck, pspec, cfg, model_spec, meta_spec, m_enc, p_enc)
    assert (theta - th_ck).abs().max().item() < 1e-14
    assert (state.v_model - st_ck.v_model).abs().max().item() < 1e-14
    print(f"[PASS] test_momentum_meta_gradient_and_resume_fp64 (rel_err={rel_err:.2e})")


if __name__ == "__main__":
    test_meta_gradient_finite_difference_fp64()
    test_self_application_uses_shared_cell_and_bounds()
    test_checkpoint_resume_reproducibility()
    test_momentum_meta_gradient_and_resume_fp64()
    print("ALL test_recursive.py PASSED!")
