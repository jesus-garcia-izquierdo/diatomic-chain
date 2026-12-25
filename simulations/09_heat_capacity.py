#!/usr/bin/env python3
"""Simulation 9. Heat capacity: exact sum over modes against Debye and Einstein.

Logic: C(T) = sum over modes of the Einstein function -> same curve with the
three models, whose parameters are fixed by the physics and not fitted ->
relative error -> dependence on the mass ratio.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, REF, report
from diatomic_chain import ChainParameters
from diatomic_chain import models as md
from diatomic_chain import thermodynamics as th
from diatomic_chain.plotting import INK, INK_3, ROLE_COLORS as RC, SERIES, save

p = REF
T = np.geomspace(0.01, 4, 240)


def curves(q: ChainParameters, T):
    """Exact C and the three models, as a dict from role name to array."""
    return {"exact": th.heat_capacity(q, T),
            "debye": md.debye_heat_capacity(T, md.debye_frequency(q)),
            "einstein": md.einstein_heat_capacity(T, md.einstein_frequency_second_moment(q)),
            "hybrid": md.hybrid_heat_capacity(q, T)}


NAME = {"exact": "exacto", "debye": "Debye", "einstein": "Einstein", "hybrid": "Debye + Einstein"}
STYLE = {"exact": "-", "debye": "--", "einstein": "-.", "hybrid": (0, (4, 1, 1, 1))}
c = curves(p, T)
Cac, Cop = th.branch_heat_capacity(p, T)

fig, ax = plt.subplots(1, 4, figsize=(11, 2.4))
for key in c:
    ax[0].plot(T, c[key], color=RC[key], ls=STYLE[key], label=NAME[key], lw=2 if key == "exact" else 1.4)
ax[0].axhline(2, color=INK_3, lw=0.8, ls=":")
ax[0].text(1.95, 2.03, "Dulong-Petit", ha="right", fontsize=7.5)
ax[0].set(title="Calor específico por celda", xlabel="$k_BT$", ylabel="$C_V/Nk_B$", xlim=(0, 2), ylim=(0, 2.25))
ax[0].legend(loc="lower right")

low = T < 0.6
for key in c:
    ax[1].plot(T[low], c[key][low] / T[low], color=RC[key], ls=STYLE[key], lw=2 if key == "exact" else 1.4)
ax[1].axhline(np.pi * p.a / 3 / p.sound_velocity, color=INK_3, lw=0.8, ls=":")
ax[1].text(0.015, np.pi / 3 / p.sound_velocity - 0.06, r"$\pi a/3v_s$", va="top")
ax[1].set(title="Ley lineal a baja $T$", xlabel="$k_BT$", ylabel="$C_V/(Nk_B\\,k_BT)$", xlim=(0, 0.6), ylim=(0, 3.4))

ax[2].plot(T, Cac, color=RC["acoustic"], label="rama acústica")
ax[2].plot(T, Cop, color=RC["optical"], label="rama óptica")
ax[2].plot(T, Cac + Cop, color=INK, label="total")
ax[2].set(title="Contribución de cada rama", xlabel="$k_BT$", ylabel="$C_V/Nk_B$", xlim=(0, 2), ylim=(0, 2.25))
ax[2].legend(loc="lower right")

for key in ("debye", "einstein", "hybrid"):
    ax[3].plot(T, 100 * (c[key] / c["exact"] - 1), color=RC[key], ls=STYLE[key], label=NAME[key])
ax[3].axhline(0, color=INK, lw=0.8)
ax[3].set(title="Error de cada modelo", xlabel="$k_BT$", ylabel="error relativo (%)", xscale="log", xlim=(0.01, 4), ylim=(-40, 25))
ax[3].legend(loc="upper left", fontsize=7)
save(fig, FIGURES, "09_calor_especifico")

# ---- second figure: U, F, S and the effective Debye temperature ----
fig, ax = plt.subplots(1, 3, figsize=(11, 2.4))
r = th.phonon_thermodynamics(p, np.linspace(0.005, 2, 200))
ax[0].plot(r.T, r.energy, color=RC["acoustic"], label="$U$")
ax[0].plot(r.T, r.free_energy, color=RC["optical"], label="$F=U-TS$")
ax[0].plot(r.T, r.T * r.entropy, color=RC["debye"], label="$TS$")
ax[0].plot(r.T, 2 * r.T, color=INK_3, ls=":", label="$U$ clásica, $2k_BT$")
ax[0].set(title="Energía y energía libre por celda", xlabel="$k_BT$", ylabel=r"$\hbar\sqrt{K/m_1}$", xlim=(0, 2))
ax[0].legend(loc="upper left")

# Theta_D(T): cutoff that makes Debye reproduce the exact C at EACH temperature.
# If the model were exact these curves would be horizontal lines.
Tc = np.geomspace(0.01, 3, 70)
theta_limits = {}
for ratio, col in zip((1, 2, 5, 20), SERIES):
    q = ChainParameters.textbook(ratio)
    theta = md.effective_debye_temperature(Tc * q.omega_max, th.heat_capacity(q, Tc * q.omega_max))
    th0, thinf = md.debye_frequency(q), np.sqrt(3 * q.mean_square_frequency)
    ax[1].plot(Tc, theta / th0, color=col, label=f"$m_2/m_1={ratio}$")
    theta_limits[f"m2/m1={ratio}"] = thinf / th0
ax[1].axhline(1, color=INK, lw=0.8, ls=":")
ax[1].set(title="Temperatura de Debye efectiva", xlabel=r"$k_BT/\hbar\omega_+(0)$",
          ylabel=r"$\Theta_D(T)/\Theta_D(0)$", xscale="log", xlim=(0.01, 3), ylim=(0.7, 2.0))
ax[1].legend(loc="upper left")

grid = np.geomspace(1, 30, 22)
errors = []
for ratio in grid:
    cr = curves(ChainParameters.textbook(ratio), T)
    errors.append([100 * np.abs(cr[key] / cr["exact"] - 1).max() for key in ("debye", "hybrid")])
errors = np.array(errors)
ax[2].plot(grid, errors[:, 0], color=RC["debye"], ls="--", label="Debye")
ax[2].plot(grid, errors[:, 1], color=RC["hybrid"], label="Debye + Einstein")
ax[2].set(title="Error máximo y contraste de masas", xlabel="$m_2/m_1$", ylabel="error máximo (%)", xscale="log",
          xlim=(1, 30), ylim=(0, 50))
ax[2].set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
ax[2].minorticks_off()
ax[2].legend(loc="upper left")
save(fig, FIGURES, "09b_termodinamica")

ratios = {}
for r in (1, 2, 5, 20):
    cr = curves(ChainParameters.textbook(r), T)
    ratios[f"m2/m1={r}"] = {key: float(np.abs(cr[key] / cr["exact"] - 1).max()) for key in ("debye", "hybrid")}
Tt = np.array([0.01, 0.1, 0.3, 0.5, 1.0, 2.0])
ct = curves(p, Tt)
report("09_heat_capacity", {
    "table": [{"T": t, **{key: float(ct[key][i]) for key in ct}} for i, t in enumerate(Tt)],
    "low_T_slope": th.heat_capacity(p, [1e-3])[0] / 1e-3, "low_T_slope_theory": np.pi / 3 / p.sound_velocity,
    "optical_fraction_T0.1": (Cop / (Cac + Cop))[np.argmin(abs(T - 0.1))],
    "optical_fraction_T0.5": (Cop / (Cac + Cop))[np.argmin(abs(T - 0.5))],
    "omega_debye": md.debye_frequency(p), "omega_einstein": md.einstein_frequency_second_moment(p),
    "omega_debye_acoustic": np.pi * p.sound_velocity, "omega_optical_mean": md.optical_mean_frequency(p),
    "max_relative_error": ratios,
    "theta_debye_inf_over_0": theta_limits, "zero_point_energy": th.zero_point_energy(p),
})
