#!/usr/bin/env python3
"""Simulation 10. The chain in a heat bath: statistics without normal modes.

Logic: Langevin dynamics -> variance of the energy = C_V -> relative
displacement of two distant atoms -> quantum and classical bond fluctuations.
Use --quick for a shorter (noisier) run.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, REF, report
from diatomic_chain import langevin as lg
from diatomic_chain import observables as ob
from diatomic_chain.plotting import INK, INK_3, ROLE_COLORS as RC, SERIES, save

p, N = REF, 64
n_samples = 2 ** 13 if "--quick" in sys.argv else 2 ** 16
T_LIST = (0.5, 1.0, 1.5)
runs = [lg.simulate(p, n_cells=N, T=T, gamma=0.5, dt=0.05, n_equil=5000,
                    n_samples=n_samples, stride=10, seed=i + 2) for i, T in enumerate(T_LIST)]
C = [r.heat_capacity_per_cell() for r in runs]      # (value, standard error)

fig, ax = plt.subplots(1, 3, figsize=(11, 2.4))
for r, T, col in zip(runs, T_LIST, SERIES):
    x = np.linspace(-4.5, 4.5, 60)
    z = (r.energy - r.energy.mean()) / np.sqrt(lg.exact_ring_heat_capacity(N) * N) / T
    ax[0].hist(z, bins=x, density=True, histtype="step", color=col, lw=1.3, label=f"$k_BT={T}$")
x = np.linspace(-4.5, 4.5, 300)
ax[0].plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, ls="--", lw=1, label="gaussiana")
ax[0].set(title="Fluctuaciones de la energía", xlabel=r"$(E-\langle E\rangle)/\sqrt{k_BT^2C_V}$", ylabel="densidad", ylim=(0, 0.56))
ax[0].legend(loc="upper left", ncols=2)

r = runs[1]
rr = r.relative_disp_r
exact = lg.exact_ring_relative_displacement(p, N, 1.0, rr)
ax[1].plot(rr, exact, color=INK, label="anillo, exacto")
ax[1].plot(rr, r.relative_disp, "o", ms=3, mfc="w", mec=RC["simulation"], label="Langevin")
ax[1].plot(rr, 2 * rr, color=INK_3, ls=":", label="cadena infinita")
ax[1].set(title="Desplazamiento relativo, $k_BT=1$", xlabel="separación $r$ (celdas)", ylabel=r"$\langle(u_{n+r}-u_n)^2\rangle$", ylim=(0, 60))
ax[1].legend(loc="upper left")

T = np.linspace(0.002, 1.8, 80)
bq = np.array([ob.bond_fluctuations(p, t, quantum=True)[0] for t in T])
ax[2].plot(T, bq, color=INK, label="cuántico")
ax[2].plot(T, T / p.K1, color=INK_3, ls="--", label="clásico, $k_BT/K$")
ax[2].plot(T_LIST, [q.bond_sq[:, 0].mean() for q in runs], "o", mfc="w", mec=RC["simulation"], label="Langevin (clásico)")
ax[2].set(title="Fluctuación de un enlace", xlabel="$k_BT$", ylabel=r"$\langle(u_{2,n}-u_{1,n})^2\rangle$", xlim=(0, 1.8), ylim=(0, 2.1))
ax[2].legend(loc="upper left")
save(fig, FIGURES, "10_langevin")
report("10_langevin", {
    "heat_capacity": {f"T={T}": {"value": c, "standard_error": e} for T, (c, e) in zip(T_LIST, C)},
    "heat_capacity_exact_ring": lg.exact_ring_heat_capacity(N),
    "relative_displacement_max_rel_dev": np.abs(r.relative_disp / exact - 1).max(),
    "zero_point_bond_fluctuation": ob.bond_fluctuations(p, 0.0, quantum=True)[0],
})
