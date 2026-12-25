#!/usr/bin/env python3
"""Simulation 8. Phonon density of states and van Hove singularities.

Logic: closed-form g(w) -> histogram of the normal frequencies of a finite
ring -> cumulative number of modes -> Debye's flat DOS -> mass contrast.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, REF, report
from diatomic_chain import ChainParameters
from diatomic_chain import dos, models
from diatomic_chain import real_space as rs
from diatomic_chain.plotting import INK, ROLE_COLORS as RC, SERIES, save

p, N = REF, 1000
freq = rs.solve_finite_chain(p, N).omega            # 2N = 2000 normal frequencies
edges = np.linspace(0, 1.8, 91)
hist = dos.histogram_dos(freq, N, edges)
exact_bins = dos.bin_averaged_dos(p, edges)         # exact mean of g in every bin
lo, hi = p.zone_boundary_frequencies
wD = models.debye_frequency(p)
w = np.linspace(1e-4, 1.8, 6000)

fig, ax = plt.subplots(1, 3, figsize=(11, 2.35))
ax[0].bar(hist.centers, hist.values, width=np.diff(edges) * 0.9, color="#BFDDDA", label=f"histograma, $2N={2*N}$ modos")
g = dos.analytic_dos(p, w)
ax[0].plot(w, np.where((w > lo) & (w < hi), np.nan, g), color=INK, lw=1.2, label="exacta")
ax[0].axhline(p.a / np.pi / p.sound_velocity, color=RC["debye"], ls="--", label="Debye")
ax[0].set(title=r"$g(\omega)$ por celda", xlabel=r"$\omega$", ylabel=r"$g(\omega)$", ylim=(0, 8), xlim=(0, 1.8))
ax[0].legend(loc="upper left")

W = np.linspace(0, 2.8, 800)
ax[1].plot(W, dos.integrated_dos(p, W), color=INK, label="exacto")
ax[1].plot(W, np.minimum(W / wD * 2, 2), color=RC["debye"], ls="--", label=r"Debye, $\omega_D=2\pi v_s/a$")
ax[1].set(title=r"Modos por celda hasta $\omega$", xlabel=r"$\omega$", ylabel=r"$\mathcal{N}(\omega)$", ylim=(0, 2.5), xlim=(0, 2.8))
ax[1].text(1.2, 1.06, "gap", ha="center")
ax[1].legend(loc="upper left")

for r, col in zip((1, 2, 5), SERIES):
    pr = ChainParameters.textbook(r)
    x = np.linspace(1e-4, 1, 6000) * pr.omega_max
    l, h = pr.zone_boundary_frequencies
    gr = np.where((x > l) & (x < h), np.nan, dos.analytic_dos(pr, x))
    ax[2].plot(x / pr.omega_max, gr * pr.omega_max, color=col, lw=1.2, label=f"$m_2/m_1={r}$")
ax[2].set(title="Efecto del contraste de masas", xlabel=r"$\omega/\omega_{max}$", ylabel=r"$g\,\omega_{max}$", ylim=(0, 14), xlim=(0, 1))
ax[2].legend(loc="upper left")
save(fig, FIGURES, "08_densidad_de_estados")
report("08_density_of_states", {
    "total_modes_per_cell": hist.total(), "g0": p.a / np.pi / p.sound_velocity, "omega_debye": wD,
    "max_cumulative_diff": np.abs(np.cumsum(hist.values - exact_bins) * (edges[1] - edges[0])).max(),
    "modes_below_gap": dos.integrated_dos(p, [0.5 * (lo + hi)])[0],
})
