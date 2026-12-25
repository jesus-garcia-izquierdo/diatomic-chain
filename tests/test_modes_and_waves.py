"""
Tests of the general theory (normal modes, Fourier, packets, forced response).

As in test_physics.py, every check uses an independent exact result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diatomic_chain import ChainParameters                       # noqa: E402
from diatomic_chain import dispersion as dp                      # noqa: E402
from diatomic_chain import monatomic as mono                     # noqa: E402
from diatomic_chain import normal_modes as nm                    # noqa: E402
from diatomic_chain import real_space as rs                      # noqa: E402
from diatomic_chain import spectroscopy as sp                    # noqa: E402
from diatomic_chain import wavepacket as wp                      # noqa: E402

REF = ChainParameters.textbook(2.0)
GENERAL = ChainParameters(m1=1.0, m2=3.0, K1=1.0, K2=2.5, a=1.3)


def test_simultaneous_diagonalisation():
    """A^T M A = 1 and A^T K A = Omega^2 for a random positive problem."""
    rng = np.random.default_rng(0)
    B, D = rng.normal(size=(2, 6, 6))
    M, K = B @ B.T + 6 * np.eye(6), D @ D.T
    mo = nm.solve_normal_modes(M, K)
    assert np.allclose(mo.A.T @ M @ mo.A, np.eye(6), atol=1e-10)
    assert np.allclose(mo.A.T @ K @ mo.A, np.diag(mo.omega ** 2), atol=1e-9)


def test_two_oscillators_closed_form():
    mo = nm.solve_normal_modes(*nm.two_coupled_oscillators(2.0, 3.0, 0.7))
    assert np.allclose(mo.omega, [np.sqrt(3 / 2), np.sqrt((3 + 1.4) / 2)])
    ratio = mo.A[1] / mo.A[0]
    assert np.allclose(ratio, [1.0, -1.0])


def test_linear_molecule_has_a_free_translation():
    """m - m' - m: w = 0, sqrt(K/m), sqrt(K/m (1 + 2 m/m')); the zero mode moves uniformly."""
    m, mp, K = 1.0, 2.5, 1.7
    M = np.diag([m, mp, m])
    S = K * np.array([[1, -1, 0], [-1, 2, -1], [0, -1, 1.0]])
    mo = nm.solve_normal_modes(M, S)
    assert np.allclose(mo.omega, [0, np.sqrt(K / m), np.sqrt(K / m * (1 + 2 * m / mp))], atol=1e-7)
    q, _ = mo.evolve(np.zeros(3), np.ones(3) * 0.3, [0.0, 4.0])
    assert np.allclose(q[1], 1.2, atol=1e-6)


def test_modal_evolution_equals_newton_and_conserves_modal_energy():
    M, K = rs.mass_matrix(GENERAL, 6), rs.stiffness_matrix(GENERAL, 6, "fixed")
    mo = nm.solve_normal_modes(M, K)
    rng = np.random.default_rng(1)
    q0, v0 = rng.normal(size=(2, 12))
    qs, vs = nm.velocity_verlet(M, K, q0, v0, 1e-3, 4000)
    q, _ = mo.evolve(q0, v0, [4.0])
    assert np.allclose(qs[-1], q[0], atol=1e-5)
    E = mo.modal_energy(qs, vs)
    assert np.allclose(E, E[0], rtol=1e-4)


def test_unstable_equilibrium_is_rejected():
    try:
        nm.solve_normal_modes(np.eye(2), np.diag([1.0, -1.0]))
    except ValueError:
        return
    raise AssertionError("a negative eigenvalue must raise ValueError")


def test_monatomic_ring_and_fourier_evolution():
    M, K = mono.matrices(32, K=1.3, m=0.7)
    w = nm.solve_normal_modes(M, K).omega
    k = 2 * np.pi * np.fft.fftfreq(32)
    assert np.allclose(np.sort(mono.omega(k, 1.3, 0.7)), w, atol=1e-7)
    rng = np.random.default_rng(2)
    u0, v0 = rng.normal(size=(2, 32))
    qs, _ = nm.velocity_verlet(M, K, u0, v0, 1e-3, 5000)
    assert np.allclose(qs[-1], mono.evolve(u0, v0, 5.0, 1.3, 0.7), atol=1e-4)


def test_translation_operator_commutes_with_the_dynamics():
    """[K, S] = [M, S] = 0 for the translation S by one cell, and Bloch waves diagonalise S."""
    n = 5
    M, K = rs.mass_matrix(GENERAL, n), rs.stiffness_matrix(GENERAL, n)
    S = np.roll(np.eye(2 * n), 2, axis=0)
    assert np.allclose(K @ S, S @ K) and np.allclose(M @ S, S @ M)
    # translation by ONE atom is not a symmetry when the masses differ
    S1 = np.roll(np.eye(2 * n), 1, axis=0)
    assert not np.allclose(M @ S1, S1 @ M)


def test_packet_is_an_exact_solution():
    """The packet satisfies M qdd = -K q (second finite difference in time)."""
    pk = wp.gaussian_packet(GENERAL, 40, 1.0, 0.2, 20.0, dp.OPTICAL)
    h = 1e-3
    q = [pk.state(1.0 + s * h)[0] for s in (-1, 0, 1)]
    acc = (q[0] - 2 * q[1] + q[2]) / h ** 2
    lhs = np.diag(rs.mass_matrix(GENERAL, 40)) * acc
    rhs = -rs.stiffness_matrix(GENERAL, 40) @ q[1]
    assert np.allclose(lhs, rhs, atol=1e-5)


def test_packet_energy_moves_with_group_velocity():
    for branch, k0 in ((dp.ACOUSTIC, 1.2), (dp.OPTICAL, 1.8)):
        pk = wp.gaussian_packet(REF, 300, k0, 0.04, 150.0, branch)
        c = [wp.energy_centre(REF, *pk.state(t)) for t in (0.0, 100.0)]
        assert abs((c[1] - c[0]) / 100 - dp.group_velocity(REF, k0)[branch]) < 2e-3


def test_maximum_attenuation_in_the_gap_is_log_of_mass_ratio():
    """K1 = K2: kappa_max a = ln(m2/m1), reached at w^2 = sigma / (2 mu)."""
    for r in (1.5, 2.0, 7.0):
        p = ChainParameters.textbook(r)
        assert np.isclose(sp.evanescent_decay(p, np.sqrt(p.mean_square_frequency)), np.log(r))


def test_evanescent_wave_from_forced_response():
    p, n = REF, 40
    M, K = rs.mass_matrix(p, n), rs.stiffness_matrix(p, n, "free")
    f = np.zeros(2 * n)
    f[0] = 1.0
    q = np.abs(nm.harmonic_response(M, K, 0 * M, f, [1.2])[0])
    assert np.isclose(np.log(q[10] / q[12]), sp.evanescent_decay(p, 1.2), rtol=1e-6)


def test_spectral_density_peaks_on_the_branches():
    k, w, S = sp.spectral_density(REF, n_cells=16, n_samples=512, n_runs=2, stride=16)
    dw = w[1] - w[0]
    for i, kk in enumerate(k):
        peak = w[w > 1.2][S[w > 1.2, i].argmax()]
        assert abs(peak - dp.omega(REF, kk)[1]) < 1.5 * dw
