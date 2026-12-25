"""
normal_modes.py
===============

General theory of small oscillations for ANY system with N degrees of freedom.

Physics
-------
Around a stable equilibrium the Lagrangian is quadratic,

    L = 1/2 qdot^T M qdot - 1/2 q^T K q ,      M qddot + K q = 0 ,

with M (inertia matrix) real, symmetric and positive definite and K (stiffness
matrix) real, symmetric and positive semidefinite. The ansatz
q(t) = A exp(-i omega t) turns the coupled ODEs into the generalised
eigenvalue problem

    K A_alpha = omega_alpha^2 M A_alpha ,      A^T M A = 1,   A^T K A = Omega^2 .

The change of coordinates q = A Q (Q = A^T M q) decouples everything: each
normal coordinate Q_alpha is a free harmonic oscillator that never exchanges
energy with the others.

Program flow
------------
(M, K) --solve_normal_modes--> NormalModes(omega, A, M)
(q0, v0) --.project--> (Q0, Qdot0) --.evolve--> q(t)      [exact in time]
(M, K, q0, v0) --velocity_verlet--> q(t)                  [independent check]

Data types
----------
* M, K : float64 arrays (n, n). Dense, because n is at most a few hundred.
* NormalModes : frozen dataclass. Frequencies and eigenvectors only make sense
  together, and they must not change after the diagonalisation.
* Trajectories : float64 arrays (n_times, n). Time is the first axis, so that
  q[i] is the whole configuration at the instant t[i].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class NormalModes:
    """Normal frequencies and M-orthonormal eigenvectors.

    omega : (n,) ascending normal frequencies.
    A     : (n, n) matrix whose COLUMN alpha is the eigenvector A_alpha.
    M     : (n, n) inertia matrix; it is the metric of the inner product.
    """

    omega: np.ndarray
    A: np.ndarray
    M: np.ndarray

    def project(self, q: np.ndarray) -> np.ndarray:
        """Normal coordinates Q = A^T M q (no matrix inversion is needed).

        It is an inner product with metric M: Q_alpha measures how much of
        the mode alpha is contained in the configuration q.
        """
        return self.A.T @ self.M @ np.asarray(q, dtype=float)

    def evolve(self, q0, v0, t) -> tuple[np.ndarray, np.ndarray]:
        """Exact q(t) and qdot(t) from the initial conditions.

        Q_alpha(t) = Q0 cos(w t) + (Qdot0 / w) sin(w t). For a zero mode
        (w = 0, free translation) the limit is Q0 + Qdot0 t, which
        ``t * sinc`` gives without dividing by zero.
        """
        t = np.asarray(t, dtype=float)[:, None]
        Q0, V0 = self.project(q0), self.project(v0)
        c, s = np.cos(self.omega * t), np.sin(self.omega * t)
        sin_over_w = t * np.sinc(self.omega * t / np.pi)     # sin(wt)/w, finite at w = 0
        Q = Q0 * c + V0 * sin_over_w
        V = -Q0 * self.omega * s + V0 * c
        return Q @ self.A.T, V @ self.A.T

    def modal_energy(self, q, v) -> np.ndarray:
        """Energy stored in each mode, E_alpha = (Qdot^2 + w^2 Q^2) / 2.

        ``q`` and ``v`` have shape (n_times, n); the result (n_times, n).
        In the harmonic approximation every column is constant in time.
        """
        MA = self.M @ self.A
        Q, V = np.asarray(q) @ MA, np.asarray(v) @ MA
        return 0.5 * (V ** 2 + (self.omega * Q) ** 2)


def solve_normal_modes(M, K) -> NormalModes:
    """Diagonalise M and K simultaneously: K A = w^2 M A, with A^T M A = 1."""
    M, K = np.asarray(M, dtype=float), np.asarray(K, dtype=float)
    if not (np.allclose(M, M.T) and np.allclose(K, K.T)):
        raise ValueError("M and K must be symmetric")
    w2, A = eigh(K, M)                       # symmetric-definite LAPACK driver
    if w2[0] < -1e-9 * max(1.0, abs(w2[-1])):
        raise ValueError("K has a negative eigenvalue: the equilibrium is unstable")
    return NormalModes(omega=np.sqrt(np.clip(w2, 0.0, None)), A=A, M=M)


def velocity_verlet(M, K, q0, v0, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Integrate Newton's equations step by step, knowing nothing about modes.

    Symplectic, so the energy error stays bounded. It is the independent
    numerical experiment against which the modal solution is compared.
    """
    Minv_K = np.linalg.solve(np.asarray(M, float), np.asarray(K, float))
    q, v = np.array(q0, float), np.array(v0, float)
    qs, vs = np.empty((n_steps + 1, q.size)), np.empty((n_steps + 1, q.size))
    qs[0], vs[0] = q, v
    acc = -Minv_K @ q
    for i in range(1, n_steps + 1):
        v = v + 0.5 * dt * acc               # half kick
        q = q + dt * v                       # drift
        acc = -Minv_K @ q                    # new forces
        v = v + 0.5 * dt * acc               # half kick
        qs[i], vs[i] = q, v
    return qs, vs


def harmonic_response(M, K, damping, force, omegas) -> np.ndarray:
    """Steady state of M qdd + C qd + K q = f exp(-i w t).

    The stationary solution oscillates at the DRIVING frequency w:
        (K - i w C - w^2 M) q(w) = f .
    Returns complex amplitudes, shape (n_omegas, n): modulus = amplitude,
    argument = phase lag of every coordinate.
    """
    M, K, C = (np.asarray(x, dtype=float) for x in (M, K, damping))
    return np.array([np.linalg.solve(K - 1j * w * C - w ** 2 * M, force) for w in omegas])


def two_coupled_oscillators(m: float, K: float, Kp: float) -> tuple[np.ndarray, np.ndarray]:
    """wall -K- (m) -K'- (m) -K- wall. Exact: w1 = sqrt(K/m), w2 = sqrt((K+2K')/m)."""
    return m * np.eye(2), np.array([[K + Kp, -Kp], [-Kp, K + Kp]], dtype=float)


def hybridised_frequencies(k1, k2, kc) -> tuple[np.ndarray, np.ndarray]:
    """Two unit-mass oscillators (stiffness k1, k2) coupled by kc.

    w^2 = (k1+k2)/2 -+ sqrt[ ((k1-k2)/2)^2 + kc^2 ].
    The root never vanishes if kc != 0: the levels repel each other.
    """
    k1, k2 = np.asarray(k1, float), np.asarray(k2, float)
    mean, half = 0.5 * (k1 + k2), np.hypot(0.5 * (k1 - k2), kc)
    return np.sqrt(mean - half), np.sqrt(mean + half)
