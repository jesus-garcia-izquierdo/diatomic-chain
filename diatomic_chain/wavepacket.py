"""
wavepacket.py
=============

Wave packets travelling on one branch of the diatomic chain.

Physics
-------
A packet is a superposition of normal modes of ONE branch b, concentrated
around k0. Expanding w_b(k) to first order around k0, the envelope moves
rigidly with the group velocity v_g = dw_b/dk, while the carrier wave moves
with the phase velocity w/k. Energy travels with the envelope.

    u_{s,n}(t) = Re sum_k C(k) e_s(k) / sqrt(m_s) exp[i (k x_n - w_b(k) t)]

Data types
----------
* Packet : frozen dataclass holding the complex amplitudes C(k) (complex128)
  and polarisation vectors on the allowed k grid. Everything needed for the
  exact evolution at any time is stored, so no time stepping is involved.
* State vectors q, v : float64 arrays of length 2N ordered as (cell 0: atom 1,
  atom 2; cell 1: ...), the same convention as real_space.py and langevin.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dispersion import allowed_wavevectors, normal_modes, ACOUSTIC
from .parameters import ChainParameters


@dataclass(frozen=True)
class Packet:
    params: ChainParameters
    n_cells: int
    k: np.ndarray        # (N,) allowed wave numbers
    w: np.ndarray        # (N,) frequencies on the chosen branch
    C: np.ndarray        # (N,) complex amplitudes
    e: np.ndarray        # (N, 2) complex polarisation vectors

    def state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact displacements and velocities at time t, shape (2N,) each."""
        x = np.arange(self.n_cells) * self.params.a
        phase = np.exp(1j * np.outer(x, self.k))                 # (cell, k)
        amp = (self.C * np.exp(-1j * self.w * t))[:, None] * self.e
        amp = amp / np.sqrt([self.params.m1, self.params.m2])
        q = (phase @ amp).real                                   # (cell, sublattice)
        v = (phase @ (-1j * self.w[:, None] * amp)).real
        return q.ravel(), v.ravel()


def _smooth_gauge(e: np.ndarray) -> np.ndarray:
    """Fix the arbitrary phase of each eigenvector.

    eigh returns every eigenvector up to a phase. A packet needs a phase that
    varies smoothly with k (otherwise the envelope is scrambled), so we make
    real and positive the component that carries more weight in the branch.
    """
    s = int(np.argmax(np.min(np.abs(e), axis=0)))
    return e * np.exp(-1j * np.angle(e[:, s]))[:, None]


def gaussian_packet(params: ChainParameters, n_cells: int, k0: float, sigma_k: float,
                    x0: float, branch: int = ACOUSTIC) -> Packet:
    """Gaussian in k space centred at k0, located at x0 when t = 0."""
    k = allowed_wavevectors(params, n_cells)
    w, vecs = normal_modes(params, k)
    G = 2 * np.pi / params.a
    dk = (k - k0 + 0.5 * G) % G - 0.5 * G        # distance inside the periodic zone
    C = np.exp(-dk ** 2 / (4 * sigma_k ** 2)) * np.exp(-1j * k * x0)
    e = _smooth_gauge(vecs[:, :, branch])
    return Packet(params, n_cells, k, w[:, branch], C / np.abs(C).sum(), e)


def cell_energy(params: ChainParameters, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Energy of every unit cell; bond energies are shared between both ends."""
    m = np.array([params.m1, params.m2])
    q2, v2 = q.reshape(-1, 2), v.reshape(-1, 2)
    intra = 0.5 * params.K1 * (q2[:, 1] - q2[:, 0]) ** 2
    inter = 0.5 * params.K2 * (np.roll(q2[:, 0], -1) - q2[:, 1]) ** 2
    return 0.5 * (m * v2 ** 2).sum(axis=1) + intra + 0.5 * (inter + np.roll(inter, 1))


def energy_centre(params: ChainParameters, q: np.ndarray, v: np.ndarray) -> float:
    """Energy-weighted mean position: the operational definition of where the packet is."""
    E = cell_energy(params, q, v)
    return float(np.sum(E * np.arange(E.size)) / E.sum() * params.a)
