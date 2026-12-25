#!/usr/bin/env python3
"""Simulation 3. Diatomic chain: acoustic and optical branches and the gap.

Logic: Bloch (2x2 for every k) against the full ring (2N x 2N) -> opening of
the gap when the masses stop being equal -> group velocity -> band edges.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, REF, report
from diatomic_chain import ChainParameters
from diatomic_chain import dispersion as dp
from diatomic_chain import real_space as rs
from diatomic_chain.plotting import INK, INK_3, ROLE_COLORS as RC, save, zone_ticks

p = REF
fig, ax = plt.subplots(1, 4, figsize=(11, 2.4))
k = dp.brillouin_zone(p)
w = dp.omega(p, k)
lo, hi = p.zone_boundary_frequencies

# (1) branches + ring of N = 12 cells solved in real space
N = 12
ka = dp.allowed_wavevectors(p, N)
wb = dp.omega(p, ka)
ring = rs.solve_finite_chain(p, N).omega           # 2N frequencies, ascending
ax[0].axhspan(lo, hi, color="#EFEFEF")
ax[0].text(0, 0.5 * (lo + hi), "banda prohibida", ha="center", va="center", fontsize=7.5)
ax[0].plot(k, w[:, 0], color=RC["acoustic"], label="acústica")
ax[0].plot(k, w[:, 1], color=RC["optical"], label="óptica")
for b in (0, 1):                                    # the lower N modes are acoustic
    kb = ka[np.argsort(wb[:, b], kind="stable")]
    ax[0].plot(kb, ring[b * N:(b + 1) * N], "o", mfc="w", mec=INK, ms=3.5,
               label=f"anillo $2N={2 * N}$" if b == 0 else None)
ax[0].plot(k, p.sound_velocity * np.abs(k), color=INK_3, ls=":", lw=1)
ax[0].set(title="Ramas acústica y óptica", ylabel=r"$\omega$", ylim=(0, 2.35), xlabel="$k$")
ax[0].legend(loc="upper center", ncols=3, columnspacing=0.6, handlelength=1.1, handletextpad=0.4)
zone_ticks(ax[0])

# (2) from the folded monatomic chain to the gap (same total mass)
for ratio, ls in ((1.0, ":"), (1.3, "--"), (2.0, "-")):
    m1 = 3.0 / (1 + ratio)
    pr = ChainParameters(m1=m1, m2=3.0 - m1)
    wr = dp.omega(pr, k)
    ax[1].plot(k, wr[:, 0], color=RC["acoustic"], ls=ls)
    ax[1].plot(k, wr[:, 1], color=RC["optical"], ls=ls)
    ax[1].plot([], [], color=INK, ls=ls, label=f"$m_2/m_1={ratio:g}$")
ax[1].set(title="Apertura de la banda prohibida", ylim=(0, 2.35), xlabel="$k$", ylabel=r"$\omega$")
ax[1].legend(loc="upper center", ncols=3, columnspacing=0.6, handlelength=1.2, handletextpad=0.4)
zone_ticks(ax[1])

# (3) group velocity
kp = np.linspace(1e-4, np.pi - 1e-6, 500)
vg = dp.group_velocity(p, kp)
ax[2].plot(kp, vg[:, 0], color=RC["acoustic"])
ax[2].plot(kp, vg[:, 1], color=RC["optical"])
ax[2].axhline(p.sound_velocity, color=INK_3, ls=":")
ax[2].text(3.1, p.sound_velocity + 0.015, "$v_s$", ha="right")
ax[2].set(title="Velocidad de grupo", xlabel="$k$", ylabel=r"$v_g=d\omega/dk$", ylim=(-0.3, 0.52))
ax[2].text(1.5, 0.27, "acústica", ha="right")
ax[2].text(1.5, -0.21, "óptica", ha="right")
zone_ticks(ax[2], half=True)

# (4) band edges against the mass ratio (m1 = 1, K = 1)
r = np.geomspace(1, 20, 200)
edges = np.array([[*ChainParameters.textbook(x).zone_boundary_frequencies,
                   ChainParameters.textbook(x).omega_max] for x in r])
ax[3].fill_between(r, 0, edges[:, 0], color=RC["acoustic"], alpha=0.3, lw=0)
ax[3].fill_between(r, edges[:, 1], edges[:, 2], color=RC["optical"], alpha=0.3, lw=0)
ax[3].plot(r, edges[:, 0], color=RC["acoustic"])
ax[3].plot(r, edges[:, 1:], color=RC["optical"])
for x, y, s in ((3, 0.4, "acústica"), (6, 1.0, "prohibida"), (1.75, 1.58, "óptica")):
    ax[3].text(x, y, s, ha="center", va="center")
ax[3].set(title="Bandas y contraste de masas", xlabel="$m_2/m_1$", ylabel=r"$\omega$",
          xscale="log", xlim=(1, 20), ylim=(0, 2.1))
ax[3].set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
ax[3].minorticks_off()
save(fig, FIGURES, "03_dispersion")

# Physical scale: springs of 15 N/m and the masses of Na and Cl (atomic units u).
u_kg, hbar, kB, eV = 1.66053907e-27, 1.054571817e-34, 1.380649e-23, 1.602176634e-19
si = ChainParameters(m1=22.99 * u_kg, m2=35.45 * u_kg, K1=15.0, K2=15.0, a=5.64e-10)
report("03_diatomic_dispersion", {
    "sound_velocity": p.sound_velocity, "acoustic_top": lo, "optical_bottom": hi,
    "optical_top": p.omega_max, "gap": p.gap,
    "ring_vs_bloch_max_diff": np.abs(np.sort(wb.ravel()) - ring).max(),
    "max_optical_group_speed": np.abs(vg[:, 1]).max(),
    "SI_example": {
        "omega_optical_top_rad_s": si.omega_max, "nu_THz": si.omega_max / 2 / np.pi / 1e12,
        "hbar_omega_meV": hbar * si.omega_max / eV * 1e3,
        "temperature_K": hbar * si.omega_max / kB, "sound_velocity_m_s": si.sound_velocity},
})
