#!/usr/bin/env python3
"""Simulation 1. Two coupled oscillators: normal modes, energy and level repulsion.

Logic: build (M, K) -> diagonalise -> evolve with the modes -> compare with a
step-by-step Newton integration -> follow the energy -> sweep the detuning.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, report
from diatomic_chain import normal_modes as nm
from diatomic_chain.plotting import INK, INK_3, SERIES, save

m, K, Kp = 1.0, 1.0, 0.15                         # weak coupling K' << K -> clear beats
M, S = nm.two_coupled_oscillators(m, K, Kp)
modes = nm.solve_normal_modes(M, S)
q0, v0 = np.array([1.0, 0.0]), np.zeros(2)        # only the first mass is displaced

dt, n = 0.01, 9000
t = dt * np.arange(n + 1)
q, v = modes.evolve(q0, v0, t)                    # exact modal solution, shape (time, 2)
q_num, v_num = nm.velocity_verlet(M, S, q0, v0, dt, n)   # independent integration
Q = q @ (M @ modes.A)                             # normal coordinates at every instant
E_modes = modes.modal_energy(q_num, v_num)        # evaluated on the NUMERICAL trajectory
# energy of each mass: kinetic + its own spring + half of the coupling spring
half = 0.25 * Kp * (q[:, 0] - q[:, 1]) ** 2
E_mass = 0.5 * m * v ** 2 + 0.5 * K * q ** 2 + half[:, None]

fig, ax = plt.subplots(1, 4, figsize=(11, 2.35))
ax[0].plot(t, q[:, 0], color=SERIES[0], label="$q_1$")
ax[0].plot(t, q[:, 1], color=SERIES[1], label="$q_2$")
ax[0].plot(t[::150], q_num[::150, 0], ".", color=INK, ms=3, label="Newton")
ax[0].set(title="Coordenadas originales", xlabel="$t$", ylim=(-1.15, 1.75), xlim=(0, 90))
ax[0].legend(ncols=3, loc="upper left", columnspacing=0.8)

ax[1].plot(t, Q[:, 0], color=SERIES[2], label="$Q_1$ (simétrico)")
ax[1].plot(t, Q[:, 1], color=SERIES[3], label="$Q_2$ (antisimétrico)")
ax[1].set(title="Coordenadas normales", xlabel="$t$", ylim=(-1.0, 1.35), xlim=(0, 90))
ax[1].legend(ncols=2, loc="upper left", columnspacing=0.8)

ax[2].plot(t, E_mass[:, 0], color=SERIES[0], label="masa 1")
ax[2].plot(t, E_mass[:, 1], color=SERIES[1], label="masa 2")
ax[2].plot(t, E_modes[:, 0], color=SERIES[2], ls="--", label="modo 1")
ax[2].plot(t, E_modes[:, 1], color=SERIES[3], ls="--", label="modo 2")
ax[2].set(title="Energía por masa y por modo", xlabel="$t$", ylim=(0, 0.86), xlim=(0, 90))
ax[2].legend(ncols=4, loc="upper left", columnspacing=0.6, handlelength=0.9, handletextpad=0.4)

# Hybridisation: k2 is fixed and k1 crosses it.
k2, k1, kc = 1.0, np.linspace(0.4, 1.6, 300), 0.15
lo, hi = nm.hybridised_frequencies(k1, k2, kc)
ax[3].plot(k1, np.sqrt(k1), color=INK_3, ls=":", label="sin acoplar")
ax[3].plot(k1, np.full_like(k1, np.sqrt(k2)), color=INK_3, ls=":")
ax[3].plot(k1, lo, color=SERIES[0], label="$\\omega_1$ acoplado")
ax[3].plot(k1, hi, color=SERIES[1], label="$\\omega_2$ acoplado")
ax[3].set(title="Repulsión de niveles", xlabel="$k_1$  (con $k_2=1$, $K'=0.15$)", ylabel="$\\omega$")
ax[3].legend(loc="upper left")
save(fig, FIGURES, "01_osciladores")

report("01_coupled_oscillators", {
    "omega": modes.omega.tolist(),
    "omega_exact": [float(np.sqrt(K / m)), float(np.sqrt((K + 2 * Kp) / m))],
    "beat_period": 2 * np.pi / (modes.omega[1] - modes.omega[0]),
    "max_error_verlet_vs_modes": np.abs(q - q_num).max(),
    "max_relative_drift_modal_energy": np.abs(E_modes / E_modes[0] - 1).max(),
    "min_splitting": (hi - lo).min(),
})
