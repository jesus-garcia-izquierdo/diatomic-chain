"""
monatomic.py
============

Monatomic chain: N equal masses m joined by equal springs K, spacing l0.

Physics
-------
Translational symmetry fixes the shape of the modes before solving any
equation: A_j = exp(i k j l0). Substituting in Newton's equation,

    w(k) = w_c |sin(k l0 / 2)| ,   w_c = 2 sqrt(K/m) ,   k in (-pi/l0, pi/l0].

With periodic boundary conditions k = 2 pi n / (N l0), and the change of basis
"positions -> plane waves" is exactly the discrete Fourier transform. The time
evolution is therefore a multiplication by phases in k space.

Data types: k, w, u are float64 arrays; Fourier amplitudes are complex128
(modulus = amplitude of the plane wave, argument = its phase). numpy.fft costs
O(N log N), against O(N^3) for a dense diagonalisation.
"""

from __future__ import annotations

import numpy as np


def omega(k, K: float = 1.0, m: float = 1.0, l0: float = 1.0) -> np.ndarray:
    """Dispersion relation w(k) = 2 sqrt(K/m) |sin(k l0/2)|."""
    return 2.0 * np.sqrt(K / m) * np.abs(np.sin(0.5 * np.asarray(k, float) * l0))


def sound_velocity(K: float = 1.0, m: float = 1.0, l0: float = 1.0) -> float:
    """Slope at k -> 0: v = l0 sqrt(K/m). Phase and group velocity coincide there."""
    return l0 * np.sqrt(K / m)


def matrices(n: int, K: float = 1.0, m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """M and K of a ring of n >= 3 atoms: K has 2K on the diagonal and -K beside it."""
    if n < 3:
        raise ValueError("a ring needs at least 3 atoms")
    eye = np.eye(n)
    return m * eye, K * (2 * eye - np.roll(eye, 1, axis=1) - np.roll(eye, -1, axis=1))


def evolve(u0, v0, t: float, K: float = 1.0, m: float = 1.0, l0: float = 1.0,
           dispersive: bool = True) -> np.ndarray:
    """Exact displacement at time t of a ring with initial conditions (u0, v0).

    1. fft : inner product of the initial data with every plane wave.
    2. each amplitude oscillates with its own frequency w(k).
    3. ifft: sum of the plane waves again.
    ``dispersive=False`` replaces w(k) by v|k| (continuum string): the
    comparison isolates the effect of the dispersion relation.
    """
    u0, v0 = np.asarray(u0, float), np.asarray(v0, float)
    k = 2.0 * np.pi * np.fft.fftfreq(u0.size, d=l0)
    w = omega(k, K, m, l0) if dispersive else sound_velocity(K, m, l0) * np.abs(k)
    uk, vk = np.fft.fft(u0), np.fft.fft(v0)
    return np.fft.ifft(uk * np.cos(w * t) + vk * t * np.sinc(w * t / np.pi)).real
