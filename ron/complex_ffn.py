"""Generalized Geometric Ternary FFNs (Complex, Dual, Split-Complex / Hyperbolic, 0.70–0.79 BPW).

Implements the exact algebraic hierarchy from `docs/design/geometric_ternary_ffn_handoff.md`:

  Algebra A_kappa = R[j] / (j^2 - kappa):
      (a + b j)(x + y j) = (a x + kappa b y) + (b x + a y) j
      M_kappa(a, b) = [[a, kappa * b], [b, a]]

    - kappa = -1 : Complex numbers       (circular rotation, exact U(1) symmetry)
    - kappa =  0 : Dual numbers          (parabolic shear)
    - kappa = +1 : Split-complex numbers (hyperbolic boost, indefinite norm x^2 - y^2)
    - learned    : Bounded kappa in [-1, +1] via tanh per output pair

Supports:
  - Alphabets:
      * "gaussian"   : a, b in {-1, 0, +1}  (9 states, 0.7925 raw BPW)
      * "roots8"     : {0} U {exp(i*k*pi/4)} (9 states, 0.7925 raw BPW, uniform |z|=1 for kappa=-1)
      * "eisenstein" : {0} U {exp(i*k*pi/3)} (7 states, 0.7018 raw BPW, uniform |z|=1 for kappa=-1)
  - Paired RMSNorm & pair-tied scales (guarantees EXACT U(1) global phase equivariance f(e^{i*theta} z) = e^{i*theta} f(z)!)
  - Nonlinearities:
      * "coord_silu" : Standard coordinate-wise SwiGLU (Row B control — isolates weight structure)
      * "mod_silu"   : Phase-equivariant radial SwiGLU h * SiLU(|u|) (Row C — preserves U(1) phase!)
      * "mod_phiq"   : Construction A Phi_q amplitude modulation on |u|, |h| in R_{>0}
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .operators import OperatorBase
from .phi_q import phi_q, phi_q_inv_log


def _quantize_pair_ste(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    alphabet: str = "gaussian",
) -> tuple[torch.Tensor, torch.Tensor]:
    """AbsMean ternary / polar-root quantization with straight-through estimator (STE)."""
    if alphabet == "gaussian":
        gamma = (w_a.detach().abs().mean() + w_b.detach().abs().mean()).mul(0.5).clamp(min=1e-6)
        qa = (w_a / gamma).round().clamp(-1.0, 1.0) * gamma
        qb = (w_b / gamma).round().clamp(-1.0, 1.0) * gamma
        return w_a + (qa - w_a).detach(), w_b + (qb - w_b).detach()

    mag = torch.sqrt(w_a * w_a + w_b * w_b + 1e-12)
    gamma = mag.detach().mean().clamp(min=1e-6)
    nonzero = (mag >= 0.5 * gamma).to(w_a.dtype)
    angle = torch.atan2(w_b, w_a)

    if alphabet == "roots8":
        step = math.pi / 4.0
    elif alphabet == "eisenstein":
        step = math.pi / 3.0
    elif alphabet == "roots4":
        step = math.pi / 2.0
    else:
        raise ValueError(f"Unknown alphabet: {alphabet!r}")

    q_angle = torch.round(angle / step) * step
    qa = (nonzero * gamma) * torch.cos(q_angle)
    qb = (nonzero * gamma) * torch.sin(q_angle)
    return w_a + (qa - w_a).detach(), w_b + (qb - w_b).detach()


def _alphabet_bpw(alphabet: str) -> float:
    n_states = {"gaussian": 9, "roots8": 9, "eisenstein": 7, "roots4": 5}[alphabet]
    return math.log2(n_states) / 4.0


def paired_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact U(1)-invariant paired RMSNorm: normalizes using pair energies |z_j|^2 = x_r^2 + x_i^2.

    For any global phase rotation R(theta) acting on all pairs (x_{2j}, x_{2j+1}):
        |R(theta) z_j|^2 == |z_j|^2  =>  paired_rms_norm(R(theta) x) == R(theta) paired_rms_norm(x)!
    (Note: ordinary global RMSNorm over all D dims is ALREADY U(1)-invariant because
    sum_j (x_r^2 + x_i^2) == ||x||_2^2! The key requirement is pair-tied gain scales!)
    """
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


class GeometricTernaryLinear(OperatorBase):
    """Structured 2x2 algebraic ternary projection in A_kappa = R[j]/(j^2 - kappa).

    Maps paired real channels R^{2*c_in} -> R^{2*c_out} via:
        y_r = A x_r + kappa * (B x_i)
        y_i = B x_r + A x_i

    Uses pair-tied input/output RMSNorm scales so kappa=-1 is EXACTLY globally U(1)-equivariant!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        alphabet: str = "gaussian",
        kappa: float = -1.0,
        learn_kappa: bool = False,
        max_visits: int = 1,
    ) -> None:
        super().__init__(in_features, out_features)
        assert in_features % 2 == 0 and out_features % 2 == 0, "GeometricTernaryLinear requires even dims"
        self.alphabet = alphabet
        self.init_kappa = float(kappa)
        self.learn_kappa = learn_kappa
        self.max_visits = max_visits
        self.c_in = in_features // 2
        self.c_out = out_features // 2

        # Named with B_ternary prefix so optimizer assigns 3x LR & 0 weight decay automatically
        self.B_ternary_a = nn.Parameter(torch.empty(self.c_out, self.c_in))
        self.B_ternary_b = nn.Parameter(torch.empty(self.c_out, self.c_in))
        # Variance-preserving init: E[y_r^2] = c_in * (var(A) + kappa^2 * var(B))
        var_mult = 1.0 + max(abs(kappa), 0.25) ** 2
        std = 1.0 / math.sqrt(var_mult * self.c_in)
        nn.init.normal_(self.B_ternary_a, mean=0.0, std=std)
        nn.init.normal_(self.B_ternary_b, mean=0.0, std=std)

        # Pair-tied scales -> exact U(1) equivariance!
        self.in_scale = nn.Parameter(torch.ones(max_visits, self.c_in))
        self.out_scale = nn.Parameter(torch.ones(max_visits, self.c_out))

        if learn_kappa:
            # Bounded kappa in (-1, +1) via tanh; initialize near init_kappa
            k_clamped = max(-0.95, min(0.95, float(kappa)))
            self.kappa_logit = nn.Parameter(torch.full((self.c_out,), math.atanh(k_clamped)))
        else:
            self.register_parameter("kappa_logit", None)

    def current_kappa(self, dtype: torch.dtype) -> torch.Tensor | float:
        if self.kappa_logit is not None:
            return torch.tanh(self.kappa_logit).to(dtype)
        return self.init_kappa

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        x_n = paired_rms_norm(x)
        s_in = self.in_scale[v].to(x.dtype)
        x_r = x_n[..., 0::2] * s_in
        x_i = x_n[..., 1::2] * s_in

        w_a, w_b = _quantize_pair_ste(self.B_ternary_a, self.B_ternary_b, alphabet=self.alphabet)
        w_a = w_a.to(x.dtype)
        w_b = w_b.to(x.dtype)
        kap = self.current_kappa(x.dtype)

        # Direct 4-small-GEMM algebraic product: y_r = A x_r + kappa (B x_i), y_i = B x_r + A x_i
        # (Exact for ALL kappa in [-1, +1], including dual kappa=0 and split-complex kappa=+1!)
        ax_r = F.linear(x_r, w_a)
        bx_r = F.linear(x_r, w_b)
        ax_i = F.linear(x_i, w_a)
        bx_i = F.linear(x_i, w_b)

        y_r = ax_r + kap * bx_i
        y_i = bx_r + ax_i

        s_out = self.out_scale[v].to(x.dtype)
        y_r = y_r * s_out
        y_i = y_i * s_out
        return torch.stack((y_r, y_i), dim=-1).reshape(*x.shape[:-1], self.out_features)

    def expanded_real_matrix(self) -> torch.Tensor:
        """Return exact expanded real [out_features, in_features] matrix for numeric verification."""
        w_a, w_b = _quantize_pair_ste(self.B_ternary_a, self.B_ternary_b, alphabet=self.alphabet)
        kap = self.current_kappa(w_a.dtype)
        if isinstance(kap, torch.Tensor):
            kap = kap.unsqueeze(-1)
        M = torch.zeros(self.out_features, self.in_features, device=w_a.device, dtype=w_a.dtype)
        M[0::2, 0::2] = w_a
        M[0::2, 1::2] = kap * w_b
        M[1::2, 0::2] = w_b
        M[1::2, 1::2] = w_a
        return M

    def deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        raw_bits = float(self.in_features * self.out_features) * _alphabet_bpw(self.alphabet)
        fp_params = self.in_scale.numel() + self.out_scale.numel() + 1
        if self.kappa_logit is not None:
            fp_params += self.kappa_logit.numel()
        return {
            "raw_binary_bits": raw_bits,
            "scale_bits": float(fp_params * scale_bits),
            "total_bits": raw_bits + float(fp_params * scale_bits),
        }


# Backward-compatible alias
ComplexTernaryLinear = GeometricTernaryLinear


class GeometricTernaryFFN(nn.Module):
    """Geometry-Compatible Algebraic Ternary FFN (Rows B, C, D, E of handoff Section 9).

    Supports:
      - `act="coord_silu"` : Coordinate-wise SwiGLU (Row B control — isolates weight structure)
      - `act="mod_silu"`   : Exact U(1)-equivariant radial SwiGLU:
            h = W_up(x), u = W_gate(x)
            y = W_down( h * SiLU(|u|_eps) )
        Notice: NO fixed additive bias & pair-tied scales -> EXACT f(e^{i*theta} x) == e^{i*theta} f(x)!
      - `act="mod_phiq"`   : Construction A Phi_q amplitude gating directly on (|u|, |h|) in R_{>0}
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        alphabet: str = "gaussian",
        kappa: float = -1.0,
        learn_kappa: bool = False,
        act: str = "mod_silu",
        max_visits: int = 1,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim + (hidden_dim % 2)
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.c_hid = hidden_dim // 2
        self.alphabet = alphabet
        self.kappa = kappa
        self.learn_kappa = learn_kappa
        self.act = act

        self.w_gate = GeometricTernaryLinear(
            d_model, hidden_dim, alphabet=alphabet, kappa=kappa, learn_kappa=learn_kappa, max_visits=max_visits
        )
        self.w_up = GeometricTernaryLinear(
            d_model, hidden_dim, alphabet=alphabet, kappa=kappa, learn_kappa=learn_kappa, max_visits=max_visits
        )
        self.w_down = GeometricTernaryLinear(
            hidden_dim, d_model, alphabet=alphabet, kappa=kappa, learn_kappa=learn_kappa, max_visits=max_visits
        )

        if act == "mod_phiq":
            self.q_logits = nn.Parameter(torch.zeros(self.c_hid))
            self.register_parameter("rad_tau", None)
        elif act == "strip2_mq":
            # Paper 3 Second Strip M_q(a, b) = Phi_q^{-1}(b * Phi_q(a)): fixed identity b=1 for ALL q!
            self.q_logits = nn.Parameter(torch.full((self.c_hid,), -1.0))  # start near q~0.27 (gentle mult->power)
            self.register_parameter("rad_tau", None)
        elif act in ("half_angle", "mod_silu_tau"):
            self.register_parameter("q_logits", None)
            self.rad_tau = nn.Parameter(torch.full((self.c_hid,), 0.5))
        else:
            self.register_parameter("q_logits", None)
            self.register_parameter("rad_tau", None)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        u = self.w_gate(x, visit_idx=visit_idx)
        h = self.w_up(x, visit_idx=visit_idx)

        if self.act == "coord_silu":
            return self.w_down(F.silu(u) * h, visit_idx=visit_idx)

        u_r, u_i = u[..., 0::2], u[..., 1::2]
        h_r, h_i = h[..., 0::2], h[..., 1::2]
        u_mag = torch.sqrt(u_r.float().pow(2) + u_i.float().pow(2) + 1e-6)

        if self.act == "mod_silu":
            g = F.silu(u_mag).to(h.dtype)
            y_r = g * h_r
            y_i = g * h_i
        elif self.act == "mod_silu_tau":
            # U(1)-equivariant radial SwiGLU WITH learnable threshold tau so channels CAN gate cleanly to 0!
            g = F.silu(u_mag - self.rad_tau.float()).to(h.dtype)
            y_r = g * h_r
            y_i = g * h_i
        elif self.act == "half_angle":
            # ROG Section 6 Half-Angle Relative-Phase Gate: g_+ = (1 + Re(u_hat^* h_hat)) / 2 = cos^2(theta/2) in [0, 1]
            # Strictly globally U(1)-invariant AND reaches exact 0.0 on anti-aligned phase!
            h_mag = torch.sqrt(h_r.float().pow(2) + h_i.float().pow(2) + 1e-6)
            cos_d = (u_r.float() * h_r.float() + u_i.float() * h_i.float()) / (u_mag * h_mag)
            g_plus = 0.5 * (1.0 + cos_d.clamp(-1.0, 1.0))  # [0, 1]
            amp = F.silu(u_mag - self.rad_tau.float())
            g = (g_plus * amp).to(h.dtype)
            y_r = g * h_r
            y_i = g * h_i
        elif self.act == "strip2_mq":
            # Paper 3 Second Strip M_q(|h|, b) = Phi_q^{-1}(b * Phi_q(|h|)) with b = 2 * g_+(u, h) in [0, 2]!
            # Exact fixed identity b=1 (orthogonal u,h) for ALL q in (0,1); interpolates linear scaling <-> power law!
            h_mag = torch.sqrt(h_r.float().pow(2) + h_i.float().pow(2) + 1e-6)
            cos_d = (u_r.float() * h_r.float() + u_i.float() * h_i.float()) / (u_mag * h_mag)
            g_plus = 0.5 * (1.0 + cos_d.clamp(-1.0, 1.0))  # [0, 1]
            # Map g_plus in [0, 1] -> exponent/multiplier b in [0.05, 1.95] centered at exact identity b=1.0!
            b_exp = 0.05 + 1.90 * g_plus
            q = (torch.sigmoid(self.q_logits.float()) * 0.94 + 0.03).expand_as(h_mag)
            a_pos = h_mag + 0.05
            z_prod = b_exp * phi_q(a_pos, q)
            # Use log-carrier Phi_q^{-1} shifted cleanly by g_plus so anti-aligned phase (g_plus -> 0) gates OFF!
            r_comb = g_plus * phi_q_inv_log(z_prod.reshape(-1), q.reshape(-1)).reshape_as(h_mag)
            y_r = (r_comb * (h_r.float() / h_mag)).to(h.dtype)
            y_i = (r_comb * (h_i.float() / h_mag)).to(h.dtype)
        elif self.act == "mod_phiq":
            h_mag = torch.sqrt(h_r.float().pow(2) + h_i.float().pow(2) + 1e-6)
            q = (torch.sigmoid(self.q_logits.float()) * 0.94 + 0.03).expand_as(u_mag)
            z_sum = phi_q(F.softplus(u_mag) + 0.05, q) + phi_q(h_mag + 0.05, q)
            r_comb = phi_q_inv_log(z_sum.reshape(-1), q.reshape(-1)).reshape_as(u_mag)
            y_r = (r_comb * (h_r.float() / h_mag)).to(h.dtype)
            y_i = (r_comb * (h_i.float() / h_mag)).to(h.dtype)
        else:
            raise ValueError(f"Unknown act: {self.act!r}")

        y = torch.stack((y_r, y_i), dim=-1).reshape(*x.shape[:-1], self.hidden_dim)
        return self.w_down(y, visit_idx=visit_idx)


# Backward-compatible alias
ComplexModPhiQFFN = GeometricTernaryFFN


def _quantize_quat_ste(
    wa: torch.Tensor, wb: torch.Tensor, wc: torch.Tensor, wd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared-gamma AbsMean ternary quantization on quaternion components (a, b, c, d in {-1, 0, +1})."""
    gamma = (
        wa.detach().abs().mean()
        + wb.detach().abs().mean()
        + wc.detach().abs().mean()
        + wd.detach().abs().mean()
    ).mul(0.25).clamp(min=1e-6)
    qa = (wa / gamma).round().clamp(-1.0, 1.0) * gamma
    qb = (wb / gamma).round().clamp(-1.0, 1.0) * gamma
    qc = (wc / gamma).round().clamp(-1.0, 1.0) * gamma
    qd = (wd / gamma).round().clamp(-1.0, 1.0) * gamma
    return (
        wa + (qa - wa).detach(),
        wb + (qb - wb).detach(),
        wc + (qc - wc).detach(),
        wd + (qd - wd).detach(),
    )


class QuaternionTernaryLinear(OperatorBase):
    """Quaternion Ternary Left-Multiplication L(q) (0.3962 raw BPW — 4x smaller than BitNet b1.58!).

    Maps 4-channel quaternion groups H^{in/4} -> H^{out/4} via Hamilton left-multiplication:
        L(a + bi + cj + dk) =
            [[a, -b, -c, -d],
             [b,  a, -d,  c],
             [c,  d,  a, -b],
             [d, -c,  b,  a]]

    4 ternary trits encode 16 expanded real weights -> (4 * log2(3)) / 16 = 0.3962 BPW!
    With quad-tied RMSNorm scales, commutes with common RIGHT unit-quaternion SU(2) actions!
    """

    def __init__(self, in_features: int, out_features: int, max_visits: int = 1) -> None:
        super().__init__(in_features, out_features)
        assert in_features % 4 == 0 and out_features % 4 == 0, "QuaternionTernaryLinear requires dims % 4 == 0"
        self.max_visits = max_visits
        self.q_in = in_features // 4
        self.q_out = out_features // 4

        self.B_ternary_a = nn.Parameter(torch.empty(self.q_out, self.q_in))
        self.B_ternary_b = nn.Parameter(torch.empty(self.q_out, self.q_in))
        self.B_ternary_c = nn.Parameter(torch.empty(self.q_out, self.q_in))
        self.B_ternary_d = nn.Parameter(torch.empty(self.q_out, self.q_in))
        std = 1.0 / math.sqrt(4.0 * self.q_in)
        for p in (self.B_ternary_a, self.B_ternary_b, self.B_ternary_c, self.B_ternary_d):
            nn.init.normal_(p, mean=0.0, std=std)

        # Quad-tied scales -> exact right-SU(2) equivariance!
        self.in_scale = nn.Parameter(torch.ones(max_visits, self.q_in))
        self.out_scale = nn.Parameter(torch.ones(max_visits, self.q_out))

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        xn = paired_rms_norm(x)
        s_in = self.in_scale[v].to(x.dtype)
        xa = xn[..., 0::4] * s_in
        xb = xn[..., 1::4] * s_in
        xc = xn[..., 2::4] * s_in
        xd = xn[..., 3::4] * s_in

        wa, wb, wc, wd = _quantize_quat_ste(self.B_ternary_a, self.B_ternary_b, self.B_ternary_c, self.B_ternary_d)
        wa, wb, wc, wd = wa.to(x.dtype), wb.to(x.dtype), wc.to(x.dtype), wd.to(x.dtype)

        # Exact Hamilton product (wa + wb*i + wc*j + wd*k)(xa + xb*i + xc*j + xd*k)
        # Batched into 4 compact GEMMs via concatenated inputs/weights:
        # Stack [xa, xb, xc, xd] -> [..., 4*q_in] and apply 4 rows of L(w)
        x_cat = torch.cat((xa, xb, xc, xd), dim=-1)
        w_row0 = torch.cat((wa, -wb, -wc, -wd), dim=-1)
        w_row1 = torch.cat((wb, wa, -wd, wc), dim=-1)
        w_row2 = torch.cat((wc, wd, wa, -wb), dim=-1)
        w_row3 = torch.cat((wd, -wc, wb, wa), dim=-1)
        w_all = torch.cat((w_row0, w_row1, w_row2, w_row3), dim=0)  # [4*q_out, 4*q_in]
        y_all = F.linear(x_cat, w_all)
        ya, yb, yc, yd = y_all.chunk(4, dim=-1)

        s_out = self.out_scale[v].to(x.dtype)
        y = torch.stack((ya * s_out, yb * s_out, yc * s_out, yd * s_out), dim=-1)
        return y.reshape(*x.shape[:-1], self.out_features)

    def expanded_real_matrix(self) -> torch.Tensor:
        wa, wb, wc, wd = _quantize_quat_ste(self.B_ternary_a, self.B_ternary_b, self.B_ternary_c, self.B_ternary_d)
        M = torch.zeros(self.out_features, self.in_features, device=wa.device, dtype=wa.dtype)
        M[0::4, 0::4], M[0::4, 1::4], M[0::4, 2::4], M[0::4, 3::4] = wa, -wb, -wc, -wd
        M[1::4, 0::4], M[1::4, 1::4], M[1::4, 2::4], M[1::4, 3::4] = wb, wa, -wd, wc
        M[2::4, 0::4], M[2::4, 1::4], M[2::4, 2::4], M[2::4, 3::4] = wc, wd, wa, -wb
        M[3::4, 0::4], M[3::4, 1::4], M[3::4, 2::4], M[3::4, 3::4] = wd, -wc, wb, wa
        return M

    def deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        raw_bits = float(self.in_features * self.out_features) * (math.log2(3.0) / 4.0)  # 0.3962 BPW!
        fp_params = self.in_scale.numel() + self.out_scale.numel() + 1
        return {
            "raw_binary_bits": raw_bits,
            "scale_bits": float(fp_params * scale_bits),
            "total_bits": raw_bits + float(fp_params * scale_bits),
        }


def _quat_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton product p * q on last dim = 4: [..., 4] x [..., 4] -> [..., 4]."""
    p0, p1, p2, p3 = p.unbind(dim=-1)
    q0, q1, q2, q3 = q.unbind(dim=-1)
    return torch.stack(
        (
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ),
        dim=-1,
    )


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate (a, -b, -c, -d) on last dim = 4."""
    q0, q1, q2, q3 = q.unbind(dim=-1)
    return torch.stack((q0, -q1, -q2, -q3), dim=-1)


class QuaternionTernaryFFN(nn.Module):
    """Quaternion Ternary SwiGLU / Signed Geometric / Hamilton-Product FFN (0.3962 BPW).

    Supported `act` modes:
      - `coord_silu`     : Standard coordinate SwiGLU F.silu(u) * h (breaks SU(2))
      - `half_angle`     : Unsigned SU(2)-equivariant half-angle gate cos^2(theta/2) * SiLU(|u|-tau) * h
      - `signed_geom`    : Exact right-SU(2)-equivariant Signed Geometric SwiGLU:
                             s = <u_q, h_q> / |h_q| = |u_q| cos(theta) in (-inf, +inf)
                             y_q = SiLU(s) * h_q
      - `hamilton_swiglu`: Exact right-SU(2)-equivariant FULL-DOF Hamilton-Product SwiGLU:
                             q_rel = (u_q * conj(h_q)) / |h_q|   [right-SU(2)-invariant 4D quaternion!]
                             y_q   = SiLU(q_rel) * h_q           [all 4 DOFs gated, exact SU(2)!]
      - `sym_break`      : Learned Symmetry Breaking per quaternion neuron:
                             y = (1 - lam) * y_hamilton + lam * (SiLU(u) * h), lam = sigmoid(logit)
    """

    def __init__(self, d_model: int, hidden_dim: int, act: str = "coord_silu", max_visits: int = 1) -> None:
        super().__init__()
        hidden_dim = ((hidden_dim + 3) // 4) * 4
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.q_hid = hidden_dim // 4
        self.act = act

        self.w_gate = QuaternionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
        self.w_up = QuaternionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
        self.w_down = QuaternionTernaryLinear(hidden_dim, d_model, max_visits=max_visits)
        if act == "half_angle":
            self.rad_tau = nn.Parameter(torch.full((self.q_hid,), 0.5))
        else:
            self.register_parameter("rad_tau", None)
        if act == "sym_break":
            # Per-quaternion learnable symmetry-breaking gate: 0 -> pure SU(2) Hamilton, 1 -> pure coord SwiGLU
            self.sym_break_logit = nn.Parameter(torch.zeros(self.q_hid))
        else:
            self.register_parameter("sym_break_logit", None)

    def _hamilton_swiglu_core(self, u: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        uq = u.float().reshape(*u.shape[:-1], self.q_hid, 4)
        hq = h.float().reshape(*h.shape[:-1], self.q_hid, 4)
        hm = torch.sqrt(hq.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        # q_rel = u_q * conj(h_q) / |h_q| is strictly right-SU(2) invariant!
        q_rel = _quat_mul(uq, _quat_conj(hq)) / hm
        g_rel = F.silu(q_rel)
        y = _quat_mul(g_rel, hq)
        return y.to(h.dtype).reshape_as(h)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        u = self.w_gate(x, visit_idx=visit_idx)
        h = self.w_up(x, visit_idx=visit_idx)
        if self.act == "coord_silu":
            return self.w_down(F.silu(u) * h, visit_idx=visit_idx)
        if self.act == "signed_geom":
            uq = u.float().reshape(*u.shape[:-1], self.q_hid, 4)
            hq = h.float().reshape(*h.shape[:-1], self.q_hid, 4)
            hm = torch.sqrt(hq.pow(2).sum(dim=-1) + 1e-6)
            # Signed geometric inner-product projection s = |u| cos(theta) = <u, h> / |h|
            s = (uq * hq).sum(dim=-1) / hm
            g = F.silu(s).to(h.dtype)
            y = (hq.to(h.dtype) * g.unsqueeze(-1)).reshape_as(h)
            return self.w_down(y, visit_idx=visit_idx)
        if self.act == "hamilton_swiglu":
            y = self._hamilton_swiglu_core(u, h)
            return self.w_down(y, visit_idx=visit_idx)
        if self.act == "sym_break":
            y_geom = self._hamilton_swiglu_core(u, h).reshape(*h.shape[:-1], self.q_hid, 4)
            y_coord = (F.silu(u) * h).reshape(*h.shape[:-1], self.q_hid, 4)
            lam = torch.sigmoid(self.sym_break_logit).to(h.dtype).unsqueeze(-1)
            y = ((1.0 - lam) * y_geom + lam * y_coord).reshape_as(h)
            return self.w_down(y, visit_idx=visit_idx)
        if self.act == "half_angle":
            # Right-SU(2)-equivariant 4D quaternion half-angle gate: g_+ = (1 + <u_hat, h_hat>) / 2 in [0, 1]!
            uq = u.float().reshape(*u.shape[:-1], self.q_hid, 4)
            hq = h.float().reshape(*h.shape[:-1], self.q_hid, 4)
            um = torch.sqrt(uq.pow(2).sum(dim=-1) + 1e-6)
            hm = torch.sqrt(hq.pow(2).sum(dim=-1) + 1e-6)
            cos_d = (uq * hq).sum(dim=-1) / (um * hm)
            g_plus = 0.5 * (1.0 + cos_d.clamp(-1.0, 1.0))
            g = (g_plus * F.silu(um - self.rad_tau.float())).to(h.dtype)
            y = (hq.to(h.dtype) * g.unsqueeze(-1)).reshape_as(h)
            return self.w_down(y, visit_idx=visit_idx)
        raise ValueError(f"Unknown quaternion act: {self.act!r}")


def _build_octonion_weight_matrix(w8: torch.Tensor) -> torch.Tensor:
    """Build exact [8*o_out, 8*o_in] Cayley-Dickson Octonion left-multiplication matrix L_O(a, b).

    Given w8 of shape [8, o_out, o_in] representing o = (a, b) in H x H:
        (a, b)(c, d) = (a c - d_bar b,  d a + b c_bar)
        L_O(a, b) = [[ L_H(a),       -R_H(b) C ],
                     [ L_H(b) C,      R_H(a)   ]]
    where C = diag(1, -1, -1, -1). Satisfies L_O(o)^T L_O(o) == ||o||^2 I_8 identically (Hurwitz)!
    """
    a0, a1, a2, a3, b0, b1, b2, b3 = w8.unbind(dim=0)
    # Row blocks [0..3]: L_H(a) | -R_H(b) C
    # Note R_H(b) d_bar for d_bar = (d0, -d1, -d2, -d3):
    #   (d0 - d1 i - d2 j - d3 k)(b0 + b1 i + b2 j + b3 k):
    #     real: d0 b0 + d1 b1 + d2 b2 + d3 b3  -> negated: (-b0, -b1, -b2, -b3)
    #     i:    d0 b1 - d1 b0 - d2 b3 + d3 b2  -> negated: (-b1, +b0, +b3, -b2)
    #     j:    d0 b2 + d1 b3 - d2 b0 - d3 b1  -> negated: (-b2, -b3, +b0, +b1)
    #     k:    d0 b3 - d1 b2 + d2 b1 - d3 b0  -> negated: (-b3, +b2, -b1, +b0)
    r0 = torch.cat((a0, -a1, -a2, -a3, -b0, -b1, -b2, -b3), dim=-1)
    r1 = torch.cat((a1,  a0, -a3,  a2, -b1,  b0,  b3, -b2), dim=-1)
    r2 = torch.cat((a2,  a3,  a0, -a1, -b2, -b3,  b0,  b1), dim=-1)
    r3 = torch.cat((a3, -a2,  a1,  a0, -b3,  b2, -b1,  b0), dim=-1)

    # Row blocks [4..7]: L_H(b) C | R_H(a)
    # L_H(b) c_bar = (b0, +b1, +b2, +b3) on (c0, -c1, -c2, -c3):
    #   row4: ( b0, +b1, +b2, +b3)
    #   row5: ( b1, -b0, +b3, -b2)
    #   row6: ( b2, -b3, -b0, +b1)
    #   row7: ( b3, +b2, -b1, -b0)
    # R_H(a) d = d * a:
    #   row4: ( a0, -a1, -a2, -a3)
    #   row5: ( a1,  a0,  a3, -a2)
    #   row6: ( a2, -a3,  a0,  a1)
    #   row7: ( a3,  a2, -a1,  a0)
    r4 = torch.cat((b0,  b1,  b2,  b3,  a0, -a1, -a2, -a3), dim=-1)
    r5 = torch.cat((b1, -b0,  b3, -b2,  a1,  a0,  a3, -a2), dim=-1)
    r6 = torch.cat((b2, -b3, -b0,  b1,  a2, -a3,  a0,  a1), dim=-1)
    r7 = torch.cat((b3,  b2, -b1, -b0,  a3,  a2, -a1,  a0), dim=-1)
    return torch.cat((r0, r1, r2, r3, r4, r5, r6, r7), dim=0)


class OctonionTernaryLinear(OperatorBase):
    """Octonion Ternary Left-Multiplication L_O(o) (0.1981 raw BPW — 8x smaller than BitNet b1.58!).

    Completes Hurwitz's 4 normed division algebras (R -> C -> H -> O):
    8 ternary trits encode 64 expanded real weights -> (8 * log2(3)) / 64 = 0.1981 BPW!
    """

    def __init__(self, in_features: int, out_features: int, max_visits: int = 1) -> None:
        super().__init__(in_features, out_features)
        assert in_features % 8 == 0 and out_features % 8 == 0, "OctonionTernaryLinear requires dims % 8 == 0"
        self.max_visits = max_visits
        self.o_in = in_features // 8
        self.o_out = out_features // 8

        # Single [8, o_out, o_in] ternary bank (named B_ternary for 3x LR / 0 wd!)
        self.B_ternary_oct = nn.Parameter(torch.empty(8, self.o_out, self.o_in))
        nn.init.normal_(self.B_ternary_oct, mean=0.0, std=1.0 / math.sqrt(8.0 * self.o_in))

        self.in_scale = nn.Parameter(torch.ones(max_visits, self.o_in))
        self.out_scale = nn.Parameter(torch.ones(max_visits, self.o_out))

    def _quantize_oct(self) -> torch.Tensor:
        w = self.B_ternary_oct
        gamma = w.detach().abs().mean().clamp(min=1e-6)
        wq = (w / gamma).round().clamp(-1.0, 1.0) * gamma
        return w + (wq - w).detach()

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        v = min(visit_idx, self.max_visits - 1)
        xn = paired_rms_norm(x)
        s_in = self.in_scale[v].to(x.dtype)
        # Reorder [..., o_in, 8] -> [..., 8, o_in] -> [..., 8*o_in]
        xo = xn.reshape(*x.shape[:-1], self.o_in, 8) * s_in.unsqueeze(-1)
        x_cat = xo.transpose(-1, -2).reshape(*x.shape[:-1], self.in_features)

        wq = self._quantize_oct().to(x.dtype)
        w_all = _build_octonion_weight_matrix(wq)  # [8*o_out, 8*o_in]
        y_all = F.linear(x_cat, w_all)

        # Unpack [..., 8, o_out] -> [..., o_out, 8] * s_out
        yo = y_all.reshape(*x.shape[:-1], 8, self.o_out).transpose(-1, -2)
        s_out = self.out_scale[v].to(x.dtype)
        return (yo * s_out.unsqueeze(-1)).reshape(*x.shape[:-1], self.out_features)

    def deployed_bits(self, scale_bits: int = 16) -> Dict[str, float]:
        raw_bits = float(self.in_features * self.out_features) * (math.log2(3.0) / 8.0)  # 0.1981 BPW!
        fp_params = self.in_scale.numel() + self.out_scale.numel() + 1
        return {
            "raw_binary_bits": raw_bits,
            "scale_bits": float(fp_params * scale_bits),
            "total_bits": raw_bits + float(fp_params * scale_bits),
        }


class OctonionTernaryFFN(nn.Module):
    """Octonion Ternary SwiGLU FFN (0.1981 raw BPW — 8x compression vs BitNet b1.58!)."""

    def __init__(self, d_model: int, hidden_dim: int, max_visits: int = 1) -> None:
        super().__init__()
        hidden_dim = ((hidden_dim + 7) // 8) * 8
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.w_gate = OctonionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
        self.w_up = OctonionTernaryLinear(d_model, hidden_dim, max_visits=max_visits)
        self.w_down = OctonionTernaryLinear(hidden_dim, d_model, max_visits=max_visits)

    def forward(self, x: torch.Tensor, visit_idx: int = 0) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x, visit_idx=visit_idx)) * self.w_up(x, visit_idx=visit_idx), visit_idx=visit_idx)
