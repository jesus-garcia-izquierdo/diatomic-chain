#!/usr/bin/env python3
"""Simulation 2. Monatomic chain: plane waves as normal modes, Fourier and dispersion.

Logic: diagonalise a finite ring without using the symmetry -> compare with
w(k) -> show that k and k + 2 pi/l0 are the same mode -> decompose a pulse in
plane waves -> let it evolve with and without dispersion.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, report
from diatomic_chain import monatomic as mono
from diatomic_chain import normal_modes as nm
from diatomic_chain.plotting import INK, INK_3, SERIES, save

fig, ax = plt.subplots(1, 4, figsize=(11, 2.35))

# (1) Spectrum of a ring of N atoms, from the N x N matrix alone.
N = 16
M, K = mono.matrices(N)
w_ring = nm.solve_normal_modes(M, K).omega
k_ring = 2 * np.pi * np.fft.fftfreq(N)            # allowed wave numbers
order = np.argsort(mono.omega(k_ring), kind="stable")
k = np.linspace(-np.pi, np.pi, 400)
ax[0].plot(k, mono.omega(k), color=SERIES[0], label=r"$\omega_c|\sin(k\ell_0/2)|$")
ax[0].plot(k, np.abs(k), color=INK_3, ls=":", label="cuerda continua $v|k|$")
ax[0].plot(k_ring[order], w_ring, "o", mfc="w", mec=INK, label=f"anillo de $N={N}$ masas")
ax[0].set(title="Relación de dispersión", xlabel="$k$", ylabel=r"$\omega\,/\sqrt{K/m}$",
          ylim=(0, 3.2), xlim=(-np.pi, np.pi))
ax[0].set_xticks([-np.pi, 0, np.pi], [r"$-\pi/\ell_0$", "0", r"$\pi/\ell_0$"])
ax[0].legend(loc="upper center")

# (2) Aliasing: two wave numbers that differ in 2 pi / l0 move the atoms equally.
x, j = np.linspace(0, 10, 800), np.arange(11)
k1, k2 = 0.4 * np.pi, 0.4 * np.pi - 2 * np.pi
ax[1].plot(x, np.cos(k2 * x), color=INK_3, lw=1, label=r"$k-2\pi/\ell_0=-1.6\pi/\ell_0$")
ax[1].plot(x, np.cos(k1 * x), color=SERIES[0], label=r"$k=0.4\pi/\ell_0$")
ax[1].plot(j, np.cos(k1 * j), "o", color=INK, label="masas")
ax[1].set(title="Números de onda equivalentes", xlabel=r"$x/\ell_0$", ylim=(-1.15, 2.3))
ax[1].legend(loc="upper left")

# (3) + (4) A narrow and a wide pulse with the same height, initially at rest.
N = 1024
j = np.arange(N)
u = {s: np.exp(-(j - N / 2) ** 2 / (2 * s ** 2)) for s in (2, 14)}
kk = 2 * np.pi * np.fft.fftfreq(N)
idx = np.argsort(kk)
t = 200.0
result = {}
for s, col in zip(u, SERIES):
    C = np.abs(np.fft.fft(u[s]))                  # |C(k)|: overlap with each plane wave
    ax[2].plot(kk[idx], C[idx] / C.max(), color=col, label=rf"$\sigma={s}\,\ell_0$")
    ut = mono.evolve(u[s], 0 * j, t)
    ideal = mono.evolve(u[s], 0 * j, t, dispersive=False)
    off = 0.62 if s == 2 else 0.0
    ax[3].plot(j - N / 2, ideal + off, color=INK_3, ls=":",
               label="sin dispersión" if s == 2 else None)
    ax[3].plot(j - N / 2, ut + off, color=col, label=rf"$\sigma={s}\,\ell_0$")
    result[f"peak_kept_sigma_{s}"] = ut.max() / ideal.max()
    # widths of |u|^2 and |C|^2 (standard deviations): their product is >= 1/2
    dx = np.sqrt(np.sum((j - N / 2) ** 2 * u[s] ** 2) / np.sum(u[s] ** 2))
    dk = np.sqrt(np.sum(kk ** 2 * C ** 2) / np.sum(C ** 2))
    result[f"dx_dk_sigma_{s}"] = dx * dk
ax[2].set(title="Contenido en ondas planas", xlabel="$k$", ylabel="$|C(k)|$ (normalizado)",
          xlim=(-np.pi / 2, np.pi / 2), ylim=(0, 1.35))
ax[2].set_xticks([-np.pi / 2, 0, np.pi / 2], [r"$-\pi/2\ell_0$", "0", r"$\pi/2\ell_0$"])
ax[2].legend(loc="upper left", ncols=2)
ax[3].set(title=r"Pulso en $t=200\sqrt{m/K}$", xlabel=r"$x/\ell_0$", xlim=(90, 260), ylim=(-0.15, 1.6))
ax[3].set_yticks([])
ax[3].legend(loc="upper left")
save(fig, FIGURES, "02_cadena_monoatomica")

# Check of the FFT evolution against Newton's equations.
N = 64
M, K = mono.matrices(N)
u0 = np.exp(-(np.arange(N) - 32) ** 2 / 8.0)
qs, _ = nm.velocity_verlet(M, K, u0, 0 * u0, 0.01, 3000)
report("02_monatomic_chain", {
    "ring_vs_formula_max_diff": np.abs(np.sort(mono.omega(k_ring)) - w_ring).max(),
    "fft_vs_newton_max_diff": np.abs(qs[-1] - mono.evolve(u0, 0 * u0, 30.0)).max(),
} | result)
