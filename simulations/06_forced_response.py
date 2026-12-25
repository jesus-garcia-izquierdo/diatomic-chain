#!/usr/bin/env python3
"""Simulation 6. Driving one end: the chain as a mechanical band filter.

Logic: open chain + external force on the first atom + friction -> steady
state (K - i w C - w^2 M) q = f for every w -> what reaches the other side ->
decay length inside the gap against the complex-k prediction.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, REF, report
from diatomic_chain import normal_modes as nm
from diatomic_chain import real_space as rs
from diatomic_chain.plotting import INK, ROLE_COLORS as RC, save
from diatomic_chain.spectroscopy import evanescent_decay

p, N = REF, 120
M, K = rs.mass_matrix(p, N), rs.stiffness_matrix(p, N, "free")
# Friction only in the last 70 cells, switched on smoothly: it absorbs the wave
# so that nothing is reflected and the chain behaves as a semi-infinite one.
cells = np.repeat(np.arange(N), 2)
gamma = 0.25 * np.clip((cells - 50) / 70, 0, 1) ** 2
C = np.diag(gamma * np.diag(M))
f = np.zeros(2 * N)
f[0] = 1.0                                        # unit force on the first atom

w = np.linspace(0.02, 2.2, 1100)
q = nm.harmonic_response(M, K, C, f, w)           # (frequency, atom), complex128
# largest amplitude of a cell, the same criterion at both places
amp = np.abs(q).reshape(w.size, N, 2).max(axis=2)
T = amp[:, 40] / amp[:, 0]                        # transmission after 40 cells

lo, hi = p.zone_boundary_frequencies
top = p.omega_max
fig, ax = plt.subplots(1, 3, figsize=(11, 2.4))
for a in (ax[0], ax[2]):
    a.axvspan(0, lo, color=RC["acoustic"], alpha=0.13, lw=0)
    a.axvspan(hi, top, color=RC["optical"], alpha=0.13, lw=0)
ax[0].semilogy(w, T, color=INK, lw=1.2)
ax[0].set(title="Transmisión a 40 celdas de la fuente", xlabel=r"$\omega$ (frecuencia de la fuerza)",
          ylabel="$|u_{40}|/|u_0|$", ylim=(1e-32, 1e4), xlim=(0, 2.2))
for x, s in ((0.5, "acústica"), (1.21, "gap"), (1.575, "óptica")):
    ax[0].text(x, 1e2, s, ha="center", fontsize=8)

n = np.arange(0, 41)
for w0, col, name in ((0.7, RC["acoustic"], "banda acústica"), (1.2, INK, "gap"),
                      (1.6, RC["optical"], "banda óptica")):
    u = amp[np.argmin(np.abs(w - w0))]
    ax[1].semilogy(n, u[n] / u[0], "o-", ms=3, lw=1, color=col, label=rf"$\omega={w0}$, {name}")
ax[1].semilogy(n[:17], np.exp(-evanescent_decay(p, 1.2) * n[:17]) * 3, ls="--", color=RC["einstein"],
               label=r"pendiente $e^{-\kappa na}$")
ax[1].set(title="Amplitud a lo largo de la cadena", xlabel="celda $n$", ylabel="$|u_n|/|u_0|$",
          ylim=(1e-9, 1e4), xlim=(0, 40))
ax[1].legend(loc="upper right", ncols=2, columnspacing=0.8)

# kappa measured as the slope of log|u_n| over cells 5..12 (far from source and noise)
nn = np.arange(5, 13)
kappa = -np.polyfit(nn, np.log(amp[:, nn].T), 1)[0]
theory = evanescent_decay(p, w)
forb = ((w > lo + 0.02) & (w < hi - 0.02)) | (w > top + 0.02)
ax[2].plot(w, theory, color=INK, label=r"$\cosh\kappa a=|1-2s(\omega)|$")
sel = np.flatnonzero(forb)[::12]
ax[2].plot(w[sel], kappa[sel], "o", mfc="w", mec=RC["debye"], label="ajuste a la simulación")
ax[2].set(title="Atenuación fuera de las bandas", xlabel=r"$\omega$", ylabel=r"$\kappa a$", xlim=(0, 2.2), ylim=(-0.05, 3.2))
ax[2].legend(loc="upper left")
save(fig, FIGURES, "06_respuesta_forzada")

i = np.argmax(np.where((w > lo) & (w < hi), theory, 0))
report("06_forced_response", {
    "kappa_max_in_gap": theory[i], "omega_of_kappa_max": w[i],
    "decay_length_cells": 1 / theory[i],
    "transmission_centre_of_gap": T[i],
    "transmission_acoustic_w0.7": T[np.argmin(abs(w - 0.7))],
    "transmission_optical_w1.6": T[np.argmin(abs(w - 1.6))],
    "kappa_max_rel_error": np.abs(kappa[forb] / theory[forb] - 1).max(),
})
