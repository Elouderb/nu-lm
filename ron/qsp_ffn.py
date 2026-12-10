"""Classical Quaternionic Signal Processing FFNs (QSP, Multivariate QnSP, Split-Joint QnSP, Chebyshev Control).

Implements the prioritized mechanisms from `docs/design/qsp_quaternionic_ffn_handoff.md` on top of
`QuaternionTernaryLinear` (0.3962 raw BPW):
  - `chebyshev`     (Arm B): Learned degree-L Chebyshev polynomial scalar activation (essential control)
  - `scalar_qsp`    (Arm C): Per-coordinate degree-L QSP scalar activation g = alpha * Re(q_L(s)) + b
  - `quat_qsp`      (Arm E): Left-SU(2)-equivariant Quaternion QSP + signed amplitude a=SiLU(p), a*(h * q_L(s))
  - `euler_qnsp`    (Arm F): 4-DOF Multivariate Euler QnSP using ALL 4 coords of u=(u0, u1, u2, u3):
                               amplitude = SiLU(u0), q = r(phi0) * e^{u1 i} * r(phi1) * e^{u2 j} * r(phi2) * e^{u3 k} * r(phi3)
                             Preserves all 4 independent DOFs of u with ZERO extra linear projection matrices!
  - `euler_qnsp_res`(Arm F2): Separate residual SwiGLU + gated QnSP test (never conflated with direct replacement)
  - `direct_ham`    (Arm K): Direct chain-free SU(2) gate: SiLU(u0) * (h * exp_imag(u1, u2, u3))
  - `sj_qnsp`       (Arm H): Split-Joint QnSP: U_lam = exp((1-lam)*A) * exp(lam*(A+B)) * exp((1-lam)*B)
                             with A=(u1,u2,0), B=(0,u2_b,u3) -> exact commutator [A, B] = 2 (A x B)!
  - `rog_comp`      (Arm L): Section 5 complementary squared-coordinate readout p = q0^2 + q3^2, 1-p = q1^2 + q2^2

Supports visit-conditioned phase banks (`max_visits > 1`) so looped RON blocks can execute
distinct geometric signal-processing programs across Pass 1 vs Pass 2 for ~144 scalars!
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_ffn import QuaternionTernaryLinear


def hamilton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact scalar-first Hamilton product a * b on last dim = 4 (i*j = k)."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def phase_quat(phi: torch.Tensor) -> torch.Tensor:
    """Unit quaternion r(phi) = cos(phi) + k * sin(phi)."""
    z = torch.zeros_like(phi)
    return torch.stack((phi.cos(), z, z, phi.sin()), dim=-1)


def axis_rot_quat(theta: torch.Tensor, axis: int) -> torch.Tensor:
    """Unit quaternion exp(theta * e_axis) for axis in {0: i, 1: j, 2: k}."""
    c = theta.cos()
    s = theta.sin()
    z = torch.zeros_like(theta)
    if axis == 0:
        return torch.stack((c, s, z, z), dim=-1)
    if axis == 1:
        return torch.stack((c, z, s, z), dim=-1)
    if axis == 2:
        return torch.stack((c, z, z, s), dim=-1)
    raise ValueError(f"axis must be 0, 1, or 2, got {axis}")


def exp_imag(v: torch.Tensor) -> torch.Tensor:
    """Exact exponential of pure imaginary quaternion v in R^3 -> unit quaternion [..., 4].

    Uses torch.sinc(t / pi) = sin(t) / t (smooth and singularity-free at t=0!).
    """
    t = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cat((t.cos(), torch.sinc(t / math.pi) * v), dim=-1)


def qsp_quaternion(signal: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """Exact degree-L Quaternion QSP chain in FP32/FP64 (smooth sech via logaddexp).

    Args:
        signal: [...] pre-tanh real signal
        phases: [..., L+1] phase angles broadcastable to signal.shape + (L+1,)
    Returns:
        unit quaternion [..., 4] with Re(q) = T_L(tanh(signal)) when phases == 0!
    """
    x = signal.tanh()
    # Smooth sech(signal) = 2 * exp(-logaddexp(signal, -signal)), zero cusp at 0, safe at |s| >> 1!
    sech = torch.exp(-torch.logaddexp(signal, -signal)) * 2.0
    z = torch.zeros_like(x)
    w = torch.stack((x, sech, z, z), dim=-1)
    q = phase_quat(phases[..., 0]).expand_as(w)
    for j in range(1, phases.shape[-1]):
        q = hamilton(hamilton(q, w), phase_quat(phases[..., j]))
    return q


def split_joint_quat(a: torch.Tensor, b: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Split-Joint SU(2) composition U_lam = exp((1-lam)*a) * exp(lam*(a+b)) * exp((1-lam)*b)."""
    oml = 1.0 - lam
    return hamilton(
        hamilton(exp_imag(oml * a), exp_imag(lam * (a + b))),
        exp_imag(oml * b),
    )


def chebyshev_eval(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """Evaluate sum_{k=0}^L coeffs[..., k] * T_k(x) via exact 3-term Chebyshev recurrence."""
    L = coeffs.shape[-1] - 1
    t_prev = torch.ones_like(x)
    out = coeffs[..., 0] * t_prev
    if L == 0:
        return out
    t_curr = x
    out = out + coeffs[..., 1] * t_curr
    for k in range(2, L + 1):
        t_next = 2.0 * x * t_curr - t_prev
        out = out + coeffs[..., k] * t_next
        t_prev, t_curr = t_curr, t_next
    return out


class QSPQuaternionTernaryFFN(nn.Module):
    """Quaternion Ternary FFN (0.3962 BPW) with QSP / QnSP / Chebyshev / Split-Joint Gates."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        mode: str = "coord_silu",
        depth: int = 4,
        phase_groups: int = 16,
        sj_lam_mode: str = "fixed_half",
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        hidden_dim = ((hidden_dim + 3) // 4) * 4
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.q_hid = hidden_dim // 4
        self.mode = mode
        self.depth = depth
        self.phase_groups = min(phase_groups, self.q_hid)
        self.sj_lam_mode = sj_lam_mode
        self.max_visits = max_visits

        self.w_gate = QuaternionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
        self.w_up = QuaternionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
        self.w_down = QuaternionTernaryLinear(hidden_dim, d_model, max_visits=max_visits)

        # Shared group mapping so phase/polynomial params stay tiny (e.g. 16 groups -> ~80-144 scalars!)
        G = self.phase_groups
        self.register_buffer("q_group_idx", torch.arange(self.q_hid) % G, persistent=False)
        self.register_buffer("c_group_idx", torch.arange(self.hidden_dim) % G, persistent=False)

        # Mode-specific compact instruction parameters (visit-conditioned for looped RON!)
        if mode == "chebyshev":
            # Degree-L Chebyshev coefficients initialized close to SiLU(2*x)/2 on [-1, 1]
            c_init = torch.zeros(max_visits, G, depth + 1)
            c_init[..., 0] = 0.25
            c_init[..., 1] = 0.50
            if depth >= 2:
                c_init[..., 2] = 0.20
            self.cheb_coeffs = nn.Parameter(c_init)
            self.sig_scale = nn.Parameter(torch.full((max_visits, G), 0.5))
            self.sig_bias = nn.Parameter(torch.zeros(max_visits, G))
            self.out_scale = nn.Parameter(torch.full((max_visits, G), 2.0))
        elif mode in ("scalar_qsp", "quat_qsp", "rog_comp"):
            self.phases = nn.Parameter(torch.randn(max_visits, G, depth + 1) * 0.25)
            self.sig_scale = nn.Parameter(torch.full((max_visits, G), 0.5))
            self.sig_bias = nn.Parameter(torch.zeros(max_visits, G))
            if mode == "scalar_qsp":
                self.out_scale = nn.Parameter(torch.ones(max_visits, G))
                self.out_bias = nn.Parameter(torch.zeros(max_visits, G))
            else:
                self.register_parameter("out_scale", None)
                self.register_parameter("out_bias", None)
        elif mode in ("euler_qnsp", "euler_qnsp_res"):
            # 4 phase angles interleaving 3 Euler SU(2) rotations (r0 * e^{u1 i} * r1 * e^{u2 j} * r2 * e^{u3 k} * r3)
            self.phases = nn.Parameter(torch.zeros(max_visits, G, 4))
            self.rot_gain = nn.Parameter(torch.full((max_visits, G, 3), 0.35))
            if mode == "euler_qnsp_res":
                # Small nonzero init for residual QnSP branch (Section 3C!)
                self.res_alpha = nn.Parameter(torch.full((max_visits, G), 0.15))
        elif mode == "direct_ham":
            self.rot_gain = nn.Parameter(torch.full((max_visits, G, 3), 0.35))
        elif mode == "sj_qnsp":
            self.rot_gain = nn.Parameter(torch.full((max_visits, G, 4), 0.35))
            if sj_lam_mode == "learned":
                self.sj_lam_logit = nn.Parameter(torch.zeros(max_visits, G))  # starts at 0.5!
            else:
                self.register_parameter("sj_lam_logit", None)
        elif mode != "coord_silu":
            raise ValueError(f"Unknown QSPQuaternionTernaryFFN mode: {mode!r}")

        self.last_diag: Dict[str, float] = {}

    def _get_sj_lam(self, v: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if self.sj_lam_mode == "fixed_0":
            return torch.zeros(self.q_hid, 1, device=device, dtype=dtype)
        if self.sj_lam_mode == "fixed_1":
            return torch.ones(self.q_hid, 1, device=device, dtype=dtype)
        if self.sj_lam_mode == "fixed_half":
            return torch.full((self.q_hid, 1), 0.5, device=device, dtype=dtype)
        if self.sj_lam_mode == "learned" and self.sj_lam_logit is not None:
            return torch.sigmoid(self.sj_lam_logit[v][self.q_group_idx]).to(dtype).unsqueeze(-1)
        raise ValueError(f"Unknown sj_lam_mode: {self.sj_lam_mode!r}")

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        u = self.w_gate(x, visit_idx=visit_idx)
        h = self.w_up(x, visit_idx=visit_idx)

        if self.mode == "coord_silu":
            return self.w_down(F.silu(u) * h, visit_idx=visit_idx)

        if self.mode == "chebyshev":
            u32 = u.float()
            sc = self.sig_scale[v][self.c_group_idx].float()
            sb = self.sig_bias[v][self.c_group_idx].float()
            os = self.out_scale[v][self.c_group_idx].float()
            cf = self.cheb_coeffs[v][self.c_group_idx].float()  # [H, L+1]
            s = torch.tanh(sc * u32 + sb)
            g = os * chebyshev_eval(s, cf)
            return self.w_down((g.to(h.dtype) * h), visit_idx=visit_idx)

        if self.mode == "scalar_qsp":
            u32 = u.float()
            sc = self.sig_scale[v][self.c_group_idx].float()
            sb = self.sig_bias[v][self.c_group_idx].float()
            os = self.out_scale[v][self.c_group_idx].float()
            ob = self.out_bias[v][self.c_group_idx].float()
            ph = self.phases[v][self.c_group_idx].float()       # [H, L+1]
            q = qsp_quaternion(sc * u32 + sb, ph)               # [..., H, 4]
            g = os * q[..., 0] + ob
            return self.w_down((g.to(h.dtype) * h), visit_idx=visit_idx)

        # Reshape into quaternion blocks [..., q_hid, 4]
        uq = u.float().reshape(*u.shape[:-1], self.q_hid, 4)
        hq = h.float().reshape(*h.shape[:-1], self.q_hid, 4)

        if self.mode == "quat_qsp":
            # Section 3B: Exact Left-SU(2)-equivariant Quaternion QSP + signed amplitude!
            hm = torch.sqrt(hq.pow(2).sum(dim=-1) + 1e-6)
            p = (hq * uq).sum(dim=-1) / hm                      # [..., q_hid]
            sc = self.sig_scale[v][self.q_group_idx].float()
            sb = self.sig_bias[v][self.q_group_idx].float()
            ph = self.phases[v][self.q_group_idx].float()       # [q_hid, L+1]
            q = qsp_quaternion(sc * p + sb, ph)                 # [..., q_hid, 4]
            amp = F.silu(p).unsqueeze(-1)
            yq = amp * hamilton(hq, q)
            return self.w_down(yq.to(h.dtype).reshape_as(h), visit_idx=visit_idx)

        if self.mode == "rog_comp":
            # Section 5: Complementary squared-coordinate QSP readout routing between h and u-modulated h!
            hm = torch.sqrt(hq.pow(2).sum(dim=-1) + 1e-6)
            p_sig = (hq * uq).sum(dim=-1) / hm
            sc = self.sig_scale[v][self.q_group_idx].float()
            sb = self.sig_bias[v][self.q_group_idx].float()
            ph = self.phases[v][self.q_group_idx].float()
            q = qsp_quaternion(sc * p_sig + sb, ph)
            prob = q[..., 0].pow(2) + q[..., 3].pow(2)          # in [0, 1], exact complementary pair!
            y_coord = F.silu(uq) * hq
            y_rot = F.silu(p_sig).unsqueeze(-1) * hamilton(hq, q)
            yq = prob.unsqueeze(-1) * y_coord + (1.0 - prob).unsqueeze(-1) * y_rot
            return self.w_down(yq.to(h.dtype).reshape_as(h), visit_idx=visit_idx)

        if self.mode in ("euler_qnsp", "euler_qnsp_res"):
            # 4-DOF Multivariate Euler QnSP: uses ALL 4 coords (u0=amp, u1/u2/u3=noncommuting SU(2) angles!)
            u0, u1, u2, u3 = uq.unbind(dim=-1)
            rg = self.rot_gain[v][self.q_group_idx].float()     # [q_hid, 3]
            ph = self.phases[v][self.q_group_idx].float()       # [q_hid, 4]
            q = phase_quat(ph[..., 0]).expand_as(hq)
            q = hamilton(hamilton(q, axis_rot_quat(torch.tanh(rg[..., 0] * u1) * math.pi, 0)), phase_quat(ph[..., 1]))
            q = hamilton(hamilton(q, axis_rot_quat(torch.tanh(rg[..., 1] * u2) * math.pi, 1)), phase_quat(ph[..., 2]))
            q = hamilton(hamilton(q, axis_rot_quat(torch.tanh(rg[..., 2] * u3) * math.pi, 2)), phase_quat(ph[..., 3]))
            y_qnsp = F.silu(u0).unsqueeze(-1) * hamilton(hq, q)
            if self.mode == "euler_qnsp_res":
                ra = self.res_alpha[v][self.q_group_idx].float().unsqueeze(-1)
                yq = (F.silu(uq) * hq) + ra * y_qnsp
            else:
                yq = y_qnsp
            return self.w_down(yq.to(h.dtype).reshape_as(h), visit_idx=visit_idx)

        if self.mode == "direct_ham":
            # Arm K: Chain-free single SU(2) rotation exp_imag(u1, u2, u3) + SiLU(u0) amplitude!
            u0 = uq[..., 0]
            rg = self.rot_gain[v][self.q_group_idx].float()     # [q_hid, 3]
            v_imag = torch.tanh(rg * uq[..., 1:]) * math.pi
            q = exp_imag(v_imag)
            yq = F.silu(u0).unsqueeze(-1) * hamilton(hq, q)
            return self.w_down(yq.to(h.dtype).reshape_as(h), visit_idx=visit_idx)

        if self.mode == "sj_qnsp":
            # Arm H: Split-Joint QnSP U_lam = exp((1-lam)*A) * exp(lam*(A+B)) * exp((1-lam)*B)
            # Noncommuting imaginary generators A=(g0*u1, g1*u2, 0), B=(0, g2*u2, g3*u3) -> [A, B] != 0!
            u0, u1, u2, u3 = uq.unbind(dim=-1)
            rg = self.rot_gain[v][self.q_group_idx].float()     # [q_hid, 4]
            z = torch.zeros_like(u1)
            A = torch.stack((torch.tanh(rg[..., 0] * u1) * 1.5, torch.tanh(rg[..., 1] * u2) * 1.5, z), dim=-1)
            B = torch.stack((z, torch.tanh(rg[..., 2] * u2) * 1.5, torch.tanh(rg[..., 3] * u3) * 1.5), dim=-1)
            lam = self._get_sj_lam(v, uq.dtype, uq.device)
            q = split_joint_quat(A, B, lam)
            if not self.training:
                with torch.no_grad():
                    comm = 2.0 * torch.linalg.cross(A, B, dim=-1).norm(dim=-1).mean().item()
                    self.last_diag = {"lam_mean": float(lam.mean().item()), "comm_norm": round(comm, 4)}
            yq = F.silu(u0).unsqueeze(-1) * hamilton(hq, q)
            return self.w_down(yq.to(h.dtype).reshape_as(h), visit_idx=visit_idx)

        raise ValueError(f"Unhandled mode: {self.mode!r}")
