#!/usr/bin/env python3
"""Simulation 4. What the atoms do in every mode (figure + animated GIF).

Logic: amplitude ratio u2/u1 along both branches -> displacement patterns at
the centre and at the edge of the zone -> animation of the four limits.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, REF, report
from diatomic_chain import dispersion as dp
from diatomic_chain.plotting import INK_2, INK_3, ROLE_COLORS as RC, save, save_gif, zone_ticks

p = REF
fig = plt.figure(figsize=(11, 2.4))
gs = fig.add_gridspec(4, 3, width_ratios=[1, 1, 1.35])

# (1) fraction of kinetic energy on the light atom: |e_1|^2 of the unit eigenvector
k = np.linspace(1e-6, np.pi, 400)
_, e = dp.normal_modes(p, k)
ax = fig.add_subplot(gs[:, 0])
ax.plot(k, np.abs(e[:, 0, 0]) ** 2, color=RC["acoustic"], label="acústica")
ax.plot(k, np.abs(e[:, 0, 1]) ** 2, color=RC["optical"], label="óptica")
ax.set(title="Energía cinética en la masa ligera", xlabel="$k$", ylabel="$|e_1|^2$", ylim=(-0.03, 1.25))
ax.legend(loc="upper left", ncols=2)
zone_ticks(ax, half=True)

# (2) relative phase between neighbours of the same cell, referred to their distance a/2
r = dp.amplitude_ratio(p, k[:-1]) * np.exp(-0.5j * k[:-1] * p.a)[:, None]
ax = fig.add_subplot(gs[:, 1])
ax.plot(k[:-1], r[:, 0].real, color=RC["acoustic"], label="acústica")
ax.plot(k[:-1], r[:, 1].real, color=RC["optical"], label="óptica")
ax.axhline(0, color=INK_2, lw=0.8)
ax.set(title="Cociente de amplitudes $u_2/u_1$", xlabel="$k$", ylim=(-1.2, 4), ylabel="$u_2/u_1$ (sin la fase $e^{ika/2}$)")
ax.legend(loc="upper left")
zone_ticks(ax, half=True)

# (3) snapshots of the four limiting modes; k slightly inside the zone edge
CASES = [("acústica, $k\\to0$", 0, 2 * np.pi / 6), ("acústica, $k=\\pi/a$", 0, np.pi),
         ("óptica, $k=0$", 1, 0.0), ("óptica, $k=\\pi/a$", 1, np.pi)]
n_cells = 6
X = np.repeat(np.arange(n_cells), 2) + np.tile([0.0, 0.5], n_cells)     # equilibrium


def pattern(branch: int, kk: float, phase: float) -> np.ndarray:
    """Real displacement of the 2 n_cells atoms, maximum amplitude 0.17 a."""
    _, vec = dp.normal_modes(p, kk)
    amp = vec[:, branch] / np.sqrt([p.m1, p.m2])
    amp = amp * np.exp(-1j * np.angle(amp[np.argmax(np.abs(amp))]))     # smooth origin of phase
    n = np.arange(n_cells)
    u = (amp[None, :] * np.exp(1j * (kk * n - phase))[:, None]).real
    return 0.17 * u.ravel() / np.abs(amp).max()


def draw(ax, branch, kk, phase, arrows=True):
    ax.clear()
    u = pattern(branch, kk, phase)
    col = RC["acoustic"] if branch == 0 else RC["optical"]
    ax.axhline(0, color=INK_3, lw=0.8, zorder=0)
    ax.scatter(X + u, 0 * X, s=np.tile([22, 58], n_cells), c=np.tile(["white", col], n_cells),
               edgecolors=col, linewidths=1.2, zorder=3)
    if arrows:
        for x0, d in zip(X, u):
            if abs(d) > 0.01:
                ax.annotate("", (x0 + 1.9 * d, 0.62), (x0, 0.62),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=0, shrinkB=0))
    ax.set(xlim=(-0.4, n_cells - 0.1), ylim=(-0.6, 1.0))
    ax.axis("off")


patterns = []
for i, (name, b, kk) in enumerate(CASES):
    ax = fig.add_subplot(gs[i, 2])
    patterns.append(ax)
    draw(ax, b, kk, 0.0)
    w = dp.omega(p, kk)[b]
    ax.set_title(f"{name}   $\\omega={w:.3f}$", fontsize=8, pad=1, fontweight="normal")
save(fig, FIGURES, "04_modos", groups=[[fig.axes[0]], [fig.axes[1]], patterns])

# Animation: every mode completes an integer number of cycles, so the GIF loops.
fig, axes = plt.subplots(4, 1, figsize=(6.4, 3.8))
FRAMES, CYCLES = 72, (1, 3, 5, 4)          # rounded to follow the order of the frequencies


def frame(i):
    for ax, (name, b, kk), c in zip(axes, CASES, CYCLES):
        draw(ax, b, kk, 2 * np.pi * c * i / FRAMES, arrows=False)
        ax.set_title(name, fontsize=9, pad=1, fontweight="normal")


save_gif(fig, frame, FRAMES, 18, FIGURES, "modos_normales")

report("04_mode_shapes", {
    "ratio_k0": dp.amplitude_ratio(p, 0.0).real.tolist(),
    "light_atom_share_edge": (np.abs(e[-1, 0]) ** 2).tolist(),
    "light_atom_share_centre": (np.abs(e[0, 0]) ** 2).tolist(),
})
