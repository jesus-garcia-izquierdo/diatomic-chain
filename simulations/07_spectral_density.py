#!/usr/bin/env python3
"""Simulation 7. Recover w(k) from thermal motion, without diagonalising anything.

Logic: thermal initial conditions -> Newtonian trajectory of 256 atoms ->
velocities v_s(n, t) -> FFT in space and time -> S(k, w): the intensity
concentrates on the two branches. Adding over k gives the density of states.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from common import FIGURES, REF, report
from diatomic_chain import dispersion as dp
from diatomic_chain import dos
from diatomic_chain.plotting import HEAT, INK, ROLE_COLORS as RC, save, zone_ticks
from diatomic_chain.spectroscopy import spectral_density

p, RUNS = REF, 24                                  # independent thermal trajectories
k, w, S = spectral_density(p, n_cells=128, n_runs=RUNS)

fig, ax = plt.subplots(1, 3, figsize=(11, 2.45), width_ratios=[1.15, 1.15, 1])
keep = w < 2.05
for a in ax[:2]:
    im = a.pcolormesh(k, w[keep], S[keep] / S.max(), cmap=HEAT, shading="nearest", rasterized=True,
                      norm=LogNorm(1e-5, 1))
    a.grid(False)
    a.set(xlabel="$k$", ylabel=r"$\omega$", ylim=(0, 2.05))
    zone_ticks(a)
fig.colorbar(im, ax=ax[1], pad=0.01, label="$S(k,\\omega)/S_{max}$")
ax[0].set_title("$S(k,\\omega)$ de las trayectorias")
ax[1].set_title("$S(k,\\omega)$ y relación de dispersión")
kk = dp.brillouin_zone(p)
ax[1].plot(kk, dp.omega(p, kk)[:, 0], color=RC["acoustic"], ls="--", lw=1.3)
ax[1].plot(kk, dp.omega(p, kk)[:, 1], color=RC["optical"], ls="--", lw=1.3)

# Position of the maximum of S on every column, branch by branch
lo, hi = p.zone_boundary_frequencies
mid = 0.5 * (lo + hi)
dw = w[1] - w[0]
sel = np.abs(k) > 0.05                              # the k = 0 acoustic mode is at rest
wa = w[w < mid][S[w < mid].argmax(axis=0)]
wo = w[w > mid][S[w > mid].argmax(axis=0)]
err = max(np.abs(wa - dp.omega(p, k)[:, 0])[sel].max(), np.abs(wo - dp.omega(p, k)[:, 1]).max())

g = S.sum(axis=1)
g *= 2.0 / (g.sum() * dw)                           # two modes per cell
m = 4                                               # average 4 channels: less noise
gb, wb = g[:g.size // m * m].reshape(-1, m).mean(1), w[:w.size // m * m].reshape(-1, m).mean(1)
ax[2].step(wb, gb, where="mid", color=RC["simulation"], lw=1.2, label="suma de $S$ sobre $k$")
wf = np.linspace(0.001, 1.95, 3000)
ax[2].plot(wf, dos.analytic_dos(p, wf), color=INK, lw=1.1, label=r"$g(\omega)$ exacta")
ax[2].set(title="Densidad de estados", xlabel=r"$\omega$", ylabel=r"$g(\omega)$", ylim=(0, 6), xlim=(0, 1.95))
ax[2].legend(loc="upper left")
# the colour bar belongs to the second panel
save(fig, FIGURES, "07_densidad_espectral",
     groups=[[ax[0]], [ax[1], *(a for a in fig.axes if a not in ax)], [ax[2]]])
report("07_spectral_density", {
    "frequency_resolution": dw, "max_abs_peak_error": err, "n_cells": 128, "n_runs": RUNS,
    "weight_inside_gap": S[(w > lo + 4 * dw) & (w < hi - 4 * dw)].sum() / S.sum(),
})
