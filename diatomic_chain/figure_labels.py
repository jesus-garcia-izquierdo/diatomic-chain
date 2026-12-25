"""
figure_labels.py
================

English version of the figures. The simulations draw every figure once, with
Spanish labels. Before the figure is closed, its text objects are translated
with the dictionary below and it is saved again, so that both editions of the
notes show exactly the same data and no calculation is repeated.

``ENGLISH`` is a plain dict from Spanish fragment to English fragment. Longer
fragments are replaced first, because short ones ("acústica") are contained in
long ones ("Ramas acústica y óptica").
"""

from __future__ import annotations

import re

from matplotlib.text import Text

# Name of each figure file in the English edition.
FIGURE_NAMES = {
    "01_osciladores": "01_coupled_oscillators",
    "02_cadena_monoatomica": "02_monatomic_chain",
    "03_dispersion": "03_dispersion",
    "04_modos": "04_mode_shapes",
    "05_paquetes": "05_wave_packets",
    "06_respuesta_forzada": "06_forced_response",
    "07_densidad_espectral": "07_spectral_density",
    "08_densidad_de_estados": "08_density_of_states",
    "09_calor_especifico": "09_heat_capacity",
    "09b_termodinamica": "09b_thermodynamics",
    "10_langevin": "10_langevin",
    "modos_normales": "normal_modes",
    "paquete_de_ondas": "wave_packet",
}

ENGLISH = {
    # 01 coupled oscillators
    "Coordenadas originales": "Original coordinates",
    "Coordenadas normales": "Normal coordinates",
    "(simétrico)": "(symmetric)",
    "(antisimétrico)": "(antisymmetric)",
    "Energía por masa y por modo": "Energy per mass and per mode",
    "masa 1": "mass 1",
    "masa 2": "mass 2",
    "modo 1": "mode 1",
    "modo 2": "mode 2",
    "sin acoplar": "uncoupled",
    "acoplado": "coupled",
    "Repulsión de niveles": "Level repulsion",
    "(con $k_2=1$": "(with $k_2=1$",
    # 02 monatomic chain
    "cuerda continua": "continuous string",
    "anillo de $N=16$ masas": "ring of $N=16$ masses",
    "Relación de dispersión": "Dispersion relation",
    "masas": "masses",
    "Números de onda equivalentes": "Equivalent wave numbers",
    "sin dispersión": "no dispersion",
    "Contenido en ondas planas": "Plane-wave content",
    "(normalizado)": "(normalised)",
    "Pulso en ": "Pulse at ",
    # 03 diatomic dispersion
    "banda prohibida": "band gap",
    "acústica": "acoustic",
    "óptica": "optical",
    "anillo $2N": "ring $2N",
    "Ramas acústica y óptica": "Acoustic and optical branches",
    "Apertura de la banda prohibida": "Opening of the band gap",
    "Velocidad de grupo": "Group velocity",
    "prohibida": "gap",
    "Bandas y contraste de masas": "Bands and mass contrast",
    # 04 mode shapes
    "Energía cinética en la masa ligera": "Kinetic energy in the light mass",
    "Cociente de amplitudes": "Amplitude ratio",
    "(sin la fase": "(without the phase",
    # 05 wave packets
    "Paquete en la rama acústica": "Packet on the acoustic branch",
    "Energía, rama acústica": "Energy, acoustic branch",
    "Energía, rama óptica": "Energy, optical branch",
    "medida": "measured",
    "Velocidad medida del paquete": "Measured packet velocity",
    "velocidad": "velocity",
    "La envolvente avanza con": "The envelope moves with",
    # 06 forced response
    "Transmisión a 40 celdas de la fuente": "Transmission 40 cells from the source",
    "(frecuencia de la fuerza)": "(frequency of the force)",
    "banda acústica": "acoustic band",
    "banda óptica": "optical band",
    "pendiente": "slope",
    "Amplitud a lo largo de la cadena": "Amplitude along the chain",
    "celda $n$": "cell $n$",
    "ajuste a la simulación": "fit to the simulation",
    "Atenuación fuera de las bandas": "Attenuation outside the bands",
    # 07 spectral density
    "de las trayectorias": "from the trajectories",
    "y relación de dispersión": "and dispersion relation",
    "suma de $S$ sobre $k$": "sum of $S$ over $k$",
    "exacta": "exact",
    "Densidad de estados": "Density of states",
    # 08 density of states
    "histograma": "histogram",
    "modos": "modes",
    "exacto": "exact",
    "Modos por celda hasta": "Modes per cell up to",
    "por celda": "per cell",
    "Efecto del contraste de masas": "Effect of the mass contrast",
    # 09 heat capacity and thermodynamics
    "Calor específico por celda": "Heat capacity per cell",
    "Ley lineal a baja $T$": "Linear law at low $T$",
    "rama acústica": "acoustic branch",
    "rama óptica": "optical branch",
    "Contribución de cada rama": "Contribution of each branch",
    "Error de cada modelo": "Error of each model",
    "error relativo (%)": "relative error (%)",
    "$U$ clásica": "classical $U$",
    "Energía y energía libre por celda": "Energy and free energy per cell",
    "Temperatura de Debye efectiva": "Effective Debye temperature",
    "Error máximo y contraste de masas": "Maximum error and mass contrast",
    "error máximo (%)": "maximum error (%)",
    # 10 Langevin
    "gaussiana": "Gaussian",
    "Fluctuaciones de la energía": "Energy fluctuations",
    "densidad": "density",
    "anillo, exacto": "ring, exact",
    "cadena infinita": "infinite chain",
    "Desplazamiento relativo": "Relative displacement",
    "separación $r$ (celdas)": "separation $r$ (cells)",
    "cuántico": "quantum",
    "clásico": "classical",
    "Fluctuación de un enlace": "Fluctuation of a bond",
}

# One regular expression with all the fragments, longest first.
_PATTERN = re.compile("|".join(re.escape(s) for s in sorted(ENGLISH, key=len, reverse=True)))
_ACCENTS = re.compile("[áéíóúñÁÉÍÓÚÑ]")


def translate(text: str) -> str:
    """English version of one label. Labels without Spanish text are unchanged."""
    english = _PATTERN.sub(lambda match: ENGLISH[match.group(0)], text)
    if _ACCENTS.search(english):
        raise ValueError(f"label without English translation: {text!r}")
    return english


def translate_figure(fig) -> None:
    """Translate in place every text object of a figure: titles, axes, legends."""
    for item in fig.findobj(Text):
        english = translate(item.get_text())
        if english != item.get_text():
            item.set_text(english)
