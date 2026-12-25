#!/usr/bin/env python3
"""Simulation 5. Wave packets: energy travels with the group velocity.

Logic: launch a packet on one branch -> integrate Newton's equations (no modes)
-> follow the energy cell by cell -> measure the velocity of its centre ->
compare it with the slope of w(k).
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, REF, report
from diatomic_chain import dispersion as dp
from diatomic_chain import wavepacket as wp
from diatomic_chain.langevin import LangevinChain
from diatomic_chain.plotting import HEAT, INK, INK_3, ROLE_COLORS as RC, save, save_gif, zone_ticks

p, N, SIGMA_K = REF, 400, 0.05
FRAME = 10.0                                       # time between stored frames


def newton_run(packet: wp.Packet, n_frames: int, dt: float = 0.04):
    """Integrate the packet with velocity Verlet; return times, energy map, centres.

    Verlet shifts every frequency by a fraction (w dt)^2 / 24. The phase error
    grows with time, so the long optical run needs a smaller dt; the velocity
    of the energy is hardly affected.
    """
    stride = round(FRAME / dt)
    chain = LangevinChain(p, N)
    q, v = packet.state(0.0)
    chain.q, chain.p = q.copy(), v * chain.mass
    E = [wp.cell_energy(p, q, v)]
    centre = [wp.energy_centre(p, q, v)]
    # gamma = 0 -> plain velocity Verlet: neither friction nor noise
    for q, mom in chain.run(1.0, 0.0, dt, n_frames * stride, stride):
        E.append(wp.cell_energy(p, q, mom / chain.mass))
        centre.append(wp.energy_centre(p, q, mom / chain.mass))
    exact_q, _ = packet.state(n_frames * FRAME)
    err = np.abs(q - exact_q).max() / np.abs(exact_q).max()
    return FRAME * np.arange(n_frames + 1), np.array(E), np.array(centre), err


fig, ax = plt.subplots(1, 4, figsize=(11, 2.4), width_ratios=[1, 1, 1, 1.15])
out = {}

# (1) one instant of a packet: displacement of the light atoms and envelope
pk = wp.gaussian_packet(p, N, 0.3 * np.pi, SIGMA_K, 60.0, dp.ACOUSTIC)
x = np.arange(N)
for t, off in ((0.0, 2.4), (300.0, 0.0)):
    u = pk.state(t)[0][0::2]
    ax[0].plot(x, off + u / np.abs(pk.state(0)[0][0::2]).max(), color=RC["acoustic"], lw=0.9)
    ax[0].text(395, off + 0.75, f"$t={t:.0f}$", ha="right")
ax[0].set(title="Paquete en la rama acústica", xlabel="$x/a$", xlim=(0, 400), ylim=(-1.2, 3.8))
ax[0].set_yticks([])

# (2)-(3) space-time maps of the energy
for a, (branch, key, name, x0, k0) in zip(ax[1:3], ((dp.ACOUSTIC, "acoustic", "acústica", 60., 0.7 * np.pi),
                                                   (dp.OPTICAL, "optical", "óptica", 300., 0.6 * np.pi))):
    pack = wp.gaussian_packet(p, N, k0, SIGMA_K, x0, branch)
    t, E, c, err = newton_run(pack, 60, dt=0.01)
    a.pcolormesh(x, t, E / E.max(), cmap=HEAT, shading="nearest", rasterized=True)
    vg = dp.group_velocity(p, k0)[branch]
    vf = dp.omega(p, k0)[branch] / k0
    a.plot(x0 + vg * t, t, color=RC["optical"], ls="--", lw=1.3, label=f"$v_g={vg:.3f}$")
    a.plot(x0 + vf * t, t, color=INK_3, ls=":", lw=1.3, label=f"$v_f={vf:.3f}$")
    a.set(title=f"Energía, rama {name}", xlabel="$x/a$", ylabel="$t$", xlim=(0, 400), ylim=(0, 600))
    a.grid(False)
    a.legend(loc="upper left")
    out[f"{key}_example"] = {"k0": k0, "v_group": vg, "v_phase": vf,
                              "v_measured": np.polyfit(t, c, 1)[0], "newton_vs_modes_rel_error": err}

# (4) measured velocity for many k0 on both branches
k = np.linspace(1e-4, np.pi - 1e-6, 400)
ax[3].plot(k, dp.group_velocity(p, k)[:, 0], color=RC["acoustic"], label="$d\\omega_-/dk$")
ax[3].plot(k, dp.group_velocity(p, k)[:, 1], color=RC["optical"], label="$d\\omega_+/dk$")
dev = []
for branch in (dp.ACOUSTIC, dp.OPTICAL):
    k0s = np.pi * np.linspace(0.1, 0.95, 9)
    vm = []
    for k0 in k0s:
        t, _, c, _ = newton_run(wp.gaussian_packet(p, N, k0, 0.03, 200.0, branch), 20)
        vm.append(np.polyfit(t, c, 1)[0])
    dev.append(np.abs(np.array(vm) - dp.group_velocity(p, k0s)[:, branch]).max())
    ax[3].plot(k0s, vm, "o", mfc="w", mec=INK, label="medida" if branch else None)
ax[3].set(title="Velocidad medida del paquete", xlabel="$k_0$", ylabel="velocidad", ylim=(-0.25, 0.62))
ax[3].legend(loc="upper right", ncols=3, columnspacing=0.8)
zone_ticks(ax[3], half=True)
save(fig, FIGURES, "05_paquetes")
out["max_abs_deviation_v"] = {"acoustic": dev[0], "optical": dev[1]}
report("05_wave_packets", out)

# GIF: carrier and envelope of the acoustic packet
fig, a = plt.subplots(figsize=(6.4, 2.2))
scale = np.abs(pk.state(0)[0]).max()
line, = a.plot([], [], color=RC["acoustic"], lw=1)
dot = a.axvline(60, color=RC["optical"], ls="--", lw=1.2, label="$x_0+v_g t$")
a.set(xlim=(0, 300), ylim=(-1.2, 1.5), xlabel="$x/a$", title="La envolvente avanza con $v_g=d\\omega/dk$")
a.set_yticks([])
a.legend(loc="upper right")
v0 = dp.group_velocity(p, 0.3 * np.pi)[0]


def frame(i):
    t = 5.0 * i
    line.set_data(x, pk.state(t)[0][0::2] / scale)
    dot.set_xdata([60 + v0 * t] * 2)


save_gif(fig, frame, 100, 20, FIGURES, "paquete_de_ondas")
