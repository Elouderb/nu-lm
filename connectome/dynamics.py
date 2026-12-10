"""Continuous-Time Rate-Model Circuit Simulator & Positive-Control Canonical Circuits (M2).

Simulates open directed circuits:
    dx/dt = -D x + sigma(W x + B u(t) + b),   y(t) = C x(t)
using 4th-order Runge-Kutta (RK4) in FP64, supporting:
  - Linear regime (`sigma = identity`) for exact transfer-function / eigenvalue ground truth
  - Smooth saturating nonlinear regime (`sigma = tanh`)
  - Polarity uncertainty sampling for chemical synapses lacking confirmed transmitter/receptor sign
  - Exact positive-control circuits:
      1. Leaky Integrator       (eigenvalue -lam, low-pass)
      2. Incoherent Feedforward (I1-FFL temporal differentiator D_tau, high-pass / pulse detector)
      3. Signed Feedback SO(2)  (oscillator/rotator J^2 = -I, complex conjugate eigenvalues -lam +/- i*omega)
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np


def simulate_rate_circuit(
    W: np.ndarray,
    D: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    u: np.ndarray,
    dt: float = 0.05,
    nonlin: str = "linear",
    x0: Optional[np.ndarray] = None,
    bias: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate dx/dt = -D x + sigma(W x + B u(t) + b), y(t) = C x(t) with RK4 in FP64.

    Args:
        W: [n, n] synaptic weight matrix (W[i, j] = connection j -> i, postsynaptic row!)
        D: [n]    positive leak rates
        B: [n, m] input coupling matrix
        C: [p, n] output readout matrix
        u: [T, m] input time series
    Returns:
        y: [T, p] output trajectory, x_hist: [T, n] state trajectory
    """
    W = np.asarray(W, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    n = W.shape[0]
    T = u.shape[0]
    b = np.zeros(n, dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)
    x = np.zeros(n, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()

    if nonlin == "linear":
        sig: Callable[[np.ndarray], np.ndarray] = lambda z: z
    elif nonlin == "tanh":
        sig = np.tanh
    elif nonlin == "softplus":
        sig = lambda z: np.log1p(np.exp(np.clip(z, -30.0, 30.0)))
    else:
        raise ValueError(f"Unknown nonlin: {nonlin!r}")

    def rhs(state: np.ndarray, ut: np.ndarray) -> np.ndarray:
        return -D * state + sig(W @ state + B @ ut + b)

    x_hist = np.zeros((T, n), dtype=np.float64)
    y_hist = np.zeros((T, C.shape[0]), dtype=np.float64)
    for t in range(T):
        x_hist[t] = x
        y_hist[t] = C @ x
        ut = u[t]
        ut_next = u[min(t + 1, T - 1)]
        ut_mid = 0.5 * (ut + ut_next)
        k1 = rhs(x, ut)
        k2 = rhs(x + 0.5 * dt * k1, ut_mid)
        k3 = rhs(x + 0.5 * dt * k2, ut_mid)
        k4 = rhs(x + dt * k3, ut_next)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Safety clip against runaway unstable random draws
        if np.max(np.abs(x)) > 1e6:
            x = np.clip(x, -1e6, 1e6)
    return y_hist, x_hist


def make_positive_controls() -> Dict[str, Dict[str, np.ndarray]]:
    """Three canonical Section-3 idealized circuits for positive-control verification."""
    # 1. Leaky Integrator: dx/dt = -0.80 x + u  (slow single real pole at -0.80, e^{-0.8*0.05} = 0.961)
    ctrl_int = {
        "W": np.array([[0.0]]),
        "D": np.array([0.80]),
        "B": np.array([[1.0]]),
        "C": np.array([[1.0]]),
        "expected_kind": "integrator",
    }
    # 2. Incoherent Feedforward (I1-FFL) Differentiator:
    #    Node 0 (fast excitatory): dx0/dt = -4.0 x0 + 4.0 u
    #    Node 1 (slow inhibitory): dx1/dt = -0.8 x1 + 0.8 x0
    #    Node 2 (readout):         dx2/dt = -3.0 x2 + 3.0 (x0 - x1) -> approximates D_tau u!
    ctrl_diff = {
        "W": np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [3.0, -3.0, 0.0]]),
        "D": np.array([4.0, 0.8, 3.0]),
        "B": np.array([[4.0], [0.0], [0.0]]),
        "C": np.array([[0.0, 0.0, 1.0]]),
        "expected_kind": "differentiator",
    }
    # 3. Signed Negative-Feedback SO(2) Rotator / Oscillator:
    #    dx/dt = (-0.80 I + 3.0 J) x + B u -> complex eigenvalues -0.80 +/- 3.0 i (Q = 3.75)!
    ctrl_rot = {
        "W": np.array([[0.0, -3.0], [3.0, 0.0]]),
        "D": np.array([0.80, 0.80]),
        "B": np.array([[1.0], [0.0]]),
        "C": np.array([[1.0, 0.0], [0.0, 1.0]]),
        "expected_kind": "rotator",
    }
    return {"integrator": ctrl_int, "differentiator": ctrl_diff, "rotator": ctrl_rot}


def sample_signed_motif_weights(
    W_abs: np.ndarray,
    is_gaba: np.ndarray,
    p_inhib_unknown: float = 0.20,
    gain: float = 0.65,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Convert non-negative synaptic counts W_abs[src, dst] into postsynaptic-row signed matrix W[dst, src].

    Strictly respects Section 5:
      - Confirmed GABAergic presynaptic neurons are inhibitory (-1)
      - Unknown-polarity presynaptic chemical neurons are sampled under uncertainty (+1 / -1)!
      - Log1p-compressed synaptic counts prevent huge single-synapse counts from blowing up stability.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = W_abs.shape[0]
    W_mag = np.log1p(W_abs.astype(np.float64))
    signs = np.ones(n, dtype=np.float64)
    for src in range(n):
        if is_gaba[src]:
            signs[src] = -1.0
        else:
            signs[src] = -1.0 if rng.random() < p_inhib_unknown else 1.0
    # Convert from [src, dst] adjacency to postsynaptic-row W[dst, src]
    W_signed = (W_mag * signs[:, None]).T
    # Normalize spectral radius mildly for plausible biological gain sweep
    norm = np.linalg.norm(W_signed, ord=2)
    if norm > 1e-8:
        W_signed = W_signed * (gain / max(norm, 1.0))
    return W_signed
