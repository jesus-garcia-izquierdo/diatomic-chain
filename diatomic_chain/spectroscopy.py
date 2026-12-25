"""
spectroscopy.py
===============

"Measure" the dispersion relation from atomic trajectories, and the
evanescent decay of forbidden frequencies.

Physics
-------
* Thermal vibrations excite all the modes at once. The space-time Fourier
  transform of the velocities separates them again: the spectral density

      S(k, w) = sum_s m_s < |v_s(k, w)|^2 >

  is different from zero only where w = w_b(k). Inelastic neutron scattering
  accesses the same information in a real crystal.
* For w inside the gap the equation cos(k a) = 1 - 2 s(w) has no real
  solution. k becomes complex and the vibration decays as exp(-kappa x).

Data types: trajectories are float32 arrays (time, cell, sublattice), the
largest object of the project; float32 halves the memory and its relative
error (1e-7) is far below the statistical noise. Spectra are float64.
"""

from __future__ import annotations

import numpy as np

from .dos import _s_of_omega
from .langevin import LangevinChain
from .parameters import ChainParameters
from .real_space import solve_finite_chain


def thermal_state(params: ChainParameters, n_cells: int, T: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw (q, v) exactly from the classical canonical ensemble.

    In normal coordinates the distribution factorises into Gaussians,
    <Qdot^2> = k_B T and <Q^2> = k_B T / w^2, so no equilibration run is
    needed. The zero mode (rigid translation) is left at rest.
    """
    modes = solve_finite_chain(params, n_cells)
    w = modes.omega
    free = w < 1e-6
    amp_q = np.where(free, 0.0, np.sqrt(T) / np.where(free, 1.0, w))
    Q = rng.standard_normal(w.size) * amp_q
    V = rng.standard_normal(w.size) * np.where(free, 0.0, np.sqrt(T))
    return modes.vectors @ Q, modes.vectors @ V


def spectral_density(params: ChainParameters, n_cells: int = 128, T: float = 1.0,
                     dt: float = 0.05, stride: int = 16, n_samples: int = 2048,
                     n_runs: int = 8, seed: int = 1):
    """S(k, w) from Newtonian (energy conserving) trajectories.

    Returns k (sorted), w (>= 0) and S with shape (len(w), len(k)).
    The Hann window suppresses the leakage due to the finite duration.
    """
    rng = np.random.default_rng(seed)
    mass = np.array([params.m1, params.m2])
    window = np.hanning(n_samples)[:, None, None]
    total = np.zeros((n_samples, n_cells))
    for _ in range(n_runs):
        chain = LangevinChain(params, n_cells, seed=None)
        chain.q, v0 = thermal_state(params, n_cells, T, rng)
        chain.p = v0 * chain.mass
        vel = np.empty((n_samples, n_cells, 2), dtype=np.float32)
        # gamma = 0: BAOAB reduces to velocity Verlet and there is no bath
        for i, (_, p) in enumerate(chain.run(T, 0.0, dt, n_samples * stride, stride)):
            vel[i] = (p / chain.mass).reshape(-1, 2)
        F = np.fft.fft2(vel * window, axes=(0, 1))       # time -> w, cell -> k
        total += (np.abs(F) ** 2 * mass).sum(axis=2)
    w = 2 * np.pi * np.fft.fftfreq(n_samples, stride * dt)
    k = 2 * np.pi * np.fft.fftfreq(n_cells, params.a)
    ik, iw = np.argsort(k), np.arange(n_samples // 2)
    # w_b(k) = w_b(-k) (time reversal), and the waves +k and -k carry independent
    # thermal amplitudes: adding both halves the statistical variance.
    S = total[iw][:, ik] + total[iw][:, (-ik) % n_cells]
    return k[ik], w[iw], S


def evanescent_decay(params: ChainParameters, w) -> np.ndarray:
    """kappa(w) >= 0: amplitudes decay as exp(-kappa n a); 0 inside the bands.

    With s(w) from the dispersion relation, cos(ka) = 1 - 2 s. Outside [0, 1]
    the solution is k = k' + i kappa, with cosh(kappa a) = |1 - 2 s|.
    """
    c = np.abs(1.0 - 2.0 * _s_of_omega(params, np.asarray(w, float)))
    return np.arccosh(np.maximum(c, 1.0)) / params.a
