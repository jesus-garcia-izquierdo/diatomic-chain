# Vibraciones de la cadena diatómica en Python: modos normales, relación de dispersión, ramas acústica y óptica, densidad de estados y calor específico (modelos de Debye y Einstein)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jesus-garcia-izquierdo/diatomic-chain/blob/main/notebooks/diatomic_chain_quickstart.ipynb)
<br>
[![topic](https://img.shields.io/badge/topic-condensed--matter--physics-informational)](https://github.com/topics/condensed-matter-physics)
[![topic](https://img.shields.io/badge/topic-phonons-informational)](https://github.com/topics/phonons)
[![topic](https://img.shields.io/badge/topic-lattice--dynamics-informational)](https://github.com/topics/lattice-dynamics)
[![topic](https://img.shields.io/badge/topic-normal--modes-informational)](https://github.com/topics/normal-modes)
[![topic](https://img.shields.io/badge/topic-dispersion--relation-informational)](https://github.com/topics/dispersion-relation)
[![topic](https://img.shields.io/badge/topic-physics--simulation-informational)](https://github.com/topics/physics-simulation)

**Autor:** [Jesús García Izquierdo](https://github.com/jesus-garcia-izquierdo) | Físico e Investigador (M.Sc. student in Condensed Matter Physics).

**Idioma / Language:** Español | [English](README.en.md)

## El Problema Físico

En un cristal cada átomo está unido a sus vecinos. Si desplazamos uno, la fuerza que ejerce sobre los de al lado los pone en movimiento, de modo que las ecuaciones de Newton de todos los átomos están acopladas y no se pueden resolver una a una. El objetivo de este proyecto es describir ese movimiento colectivo y obtener a partir de él magnitudes que se miden en un laboratorio: la velocidad del sonido, las frecuencias que el material no transmite y el calor específico. Vamos de lo general a lo particular, primero cualquier sistema cerca del equilibrio, después un medio periódico y por último la cadena diatómica.

**Modos normales.** Cerca de un equilibrio estable las energías cinética y potencial son formas cuadráticas. Las ecuaciones siguen acopladas, pero existe un cambio de coordenadas $\vec q=\hat A\vec Q$ que separa el sistema en osciladores independientes:

$$
\hat M\ddot{\vec q}+\hat K\vec q=0
\quad\Rightarrow\quad
\hat K\vec A_\alpha=\omega_\alpha^2\,\hat M\vec A_\alpha
\quad\Rightarrow\quad
\ddot Q_\alpha+\omega_\alpha^2Q_\alpha=0 .
$$

**Simetría y Fourier.** Para un cristal no hace falta diagonalizar una matriz con tantas filas como átomos. El cristal no cambia al trasladarlo una celda, y esa simetría obliga a que los modos sean ondas planas. El cambio de coordenadas anterior es entonces una transformada de Fourier. Cada modo queda identificado por su número de onda $k$, y solo falta conocer su frecuencia. Esa función, $\omega(k)$, es la **relación de dispersión**.

**Cadena diatómica.** Consideramos el cristal más sencillo con dos átomos por celda: dos masas $m_1$ y $m_2$ alternadas, unidas por muelles $K$. Las $2N$ ecuaciones se reducen a una matriz $2\times2$ para cada $k$:

$$
\omega_\pm^2(k)=K\left(\frac1{m_1}+\frac1{m_2}\right)\pm K\sqrt{\left(\frac1{m_1}+\frac1{m_2}\right)^2-\frac{4}{m_1m_2}\sin^2\frac{ka}{2}}
$$

El signo menos es la rama **acústica**, en la que los dos átomos se mueven juntos, y el signo más la **óptica**, en la que se mueven en oposición. Entre las dos hay una banda de frecuencias prohibidas. De la forma de $\omega(k)$ se obtiene todo lo demás:

| Propiedad de $\omega(k)$ | Magnitud física | Expresión |
|---|---|---|
| Pendiente | Velocidad de la energía y del sonido | $v_g=d\omega/dk$, $\ v_s=a\sqrt{K/2(m_1+m_2)}$ |
| Valores que no toma | Atenuación en la banda prohibida | $\kappa_{max}\,a=\ln(m_2/m_1)$ |
| Modos por intervalo de frecuencia | Densidad de estados | $g(\omega)=\frac{a}{\pi}\sum_\pm\lvert v_g\rvert^{-1}$ |
| Integral con la ocupación térmica | Calor específico | $C_V=N\int g(\omega)\,c(\omega,T)\,d\omega$ |

## Modelos y Resultados

<!-- ESPACIO PARA GIF/IMAGEN: aquí va la previsualización del repositorio. Ahora se muestra figures/modos_normales.gif, generado por simulations/04_mode_shapes.py; sustitúyelo si prefieres otra imagen. -->
<p align="center"><img src="figures/modos_normales.gif" alt="Modos normales de la cadena diatómica: ramas acústica y óptica en el centro y en el borde de la zona de Brillouin" width="620"></p>

Cadena de referencia: $m_1=1$, $m_2=2$, $K=1$, $a=1$, con $\hbar=k_B=1$. Cada número está en `results/`, en un archivo por simulación, y cada figura en `figures/` (rótulos en español) y en `figures/en/` (en inglés).

| Script (`simulations/`) | Concepto físico | Resultado |
|---|---|---|
| `01_coupled_oscillators.py` | Coordenadas normales, energía, repulsión de niveles | La energía de cada modo es constante; la de cada masa oscila con periodo 44.8 |
| `02_monatomic_chain.py` | Ondas planas, Fourier, límite continuo | Un pulso estrecho pierde el 26 % de altura por dispersión; uno ancho, menos del 0.01 % |
| `03_diatomic_dispersion.py` | Teorema de Bloch, banda prohibida | Coincide con el anillo completo ($2N\times2N$) con diferencia de $2\times10^{-8}$ |
| `04_mode_shapes.py` | Forma de los modos | En el borde de la zona solo se mueve una de las dos masas |
| `05_wave_packets.py` | Velocidad de grupo | Velocidad medida igual a $d\omega/dk$, con desviación menor que $4\times10^{-4}$ |
| `06_forced_response.py` | Ondas evanescentes | En la banda prohibida la amplitud se divide por dos en cada celda ($\kappa a=\ln2$) |
| `07_spectral_density.py` | $S(k,\omega)$ a partir de trayectorias | Recupera las dos ramas dentro de la resolución, $\delta\omega=0.004$ |
| `08_density_of_states.py` | Singularidades de van Hove | $g(\omega)$ exacta frente al histograma de 2000 modos |
| `09_heat_capacity.py` | Modelos de Debye y de Einstein | Error máximo: Debye 11 %, Debye + Einstein 6 % |
| `10_langevin.py` | Colectividad canónica, fluctuación-disipación | $C_V/Nk_B=1.996\pm0.025$ a $k_BT=1$ (exacto 1.992) |

**Ramas, banda prohibida y velocidad de grupo**
![Relación de dispersión de la cadena diatómica](figures/03_dispersion.png)

**La energía viaja con la velocidad de grupo.** En la rama óptica, un paquete con $k>0$ se mueve hacia la izquierda aunque sus crestas avancen hacia la derecha.
![Paquetes de ondas en las ramas acústica y óptica](figures/05_paquetes.png)

**La cadena como filtro mecánico.** Una fuerza en un extremo solo se transmite si su frecuencia está en una de las bandas.
![Transmisión y ondas evanescentes en la banda prohibida](figures/06_respuesta_forzada.png)

**La relación de dispersión, medida en el movimiento térmico**
![Densidad espectral S(k,w)](figures/07_densidad_espectral.png)

**Calor específico frente a los modelos de Debye y de Einstein.** Los parámetros de los modelos se deducen de las masas y los muelles, no se ajustan.
![Calor específico de la cadena diatómica](figures/09_calor_especifico.png)

| Error máximo de $C_V$ | $m_2/m_1=1$ | $2$ | $5$ | $20$ |
|---|---:|---:|---:|---:|
| Debye | 14 % | 11 % | 9 % | 37 % |
| Debye + Einstein | 4 % | 6 % | 10 % | 13 % |

### Estructura del programa

```
ChainParameters (m1, m2, K1, K2, a)
   ├─► dispersion ──► ω±(k), e(k), v_g ──┬─► dos ──► thermodynamics ──► models (Debye, Einstein)
   │                                     └─► wavepacket, spectroscopy
   ├─► real_space ──► anillo de 2N átomos, sin usar la simetría   (comprobación independiente)
   └─► langevin, observables ──► trayectorias y fluctuaciones     (comprobación independiente)
normal_modes, monatomic ──► teoría general: cualquier (M, K) y cadena de un solo átomo
```

| Dato | Tipo | Motivo |
|---|---|---|
| Parámetros y modos | `dataclass(frozen=True)` | No pueden cambiar a mitad de un cálculo |
| $k$, $\omega$, $T$, $\vec q$ | `ndarray` `float64` | Se opera con el vector entero, sin bucles |
| $\hat D(k)$, amplitudes $C(k)$ | `ndarray` `complex128` | Módulo y fase de cada onda en un solo número |
| Velocidades de las trayectorias | `ndarray` `float32` | Es el objeto más grande y basta con 7 cifras |

## Quick Start

Requisitos: Python 3.10 o posterior, `numpy`, `scipy` y `matplotlib`.

```bash
git clone https://github.com/jesus-garcia-izquierdo/diatomic-chain.git
cd diatomic-chain
pip install -r requirements.txt
python simulations/03_diatomic_dispersion.py   # una simulación
python simulations/run_all.py                  # las diez, 2 o 3 minutos
python tests/run_tests.py                      # 38 comprobaciones frente a resultados exactos
```

Uso como biblioteca:

```python
import numpy as np
from diatomic_chain import ChainParameters, dispersion, thermodynamics

chain = ChainParameters(m1=1.0, m2=2.0, K1=1.0, K2=1.0, a=1.0)
k = np.linspace(-np.pi, np.pi, 501)
w = dispersion.omega(chain, k)                 # (501, 2): columna 0 acústica, 1 óptica
C = thermodynamics.heat_capacity(chain, [0.1, 0.5, 1.0])
print(chain.describe(), C, sep="\n")
```

## Documentación Teórica

* **Español:** [`documents_spanish/cadena_diatomica.pdf`](documents_spanish/cadena_diatomica.pdf). Apuntes completos de 27 páginas en cinco temas: modos normales, simetría y Fourier, cadena diatómica, fonones y calor específico, y simulaciones. Cada tema se abre con un esquema y termina con ejercicios resueltos. La carpeta contiene el proyecto LaTeX entero (compilador XeLaTeX).
* **English:** [`documents_english/diatomic_chain.pdf`](documents_english/diatomic_chain.pdf). Complete translation of the notes, with the same 27 pages and the figures labelled in English. An English version of this page is in [`README.en.md`](README.en.md).

## Cómo citar

```bibtex
@software{garcia_izquierdo_diatomic_chain_2026,
  author  = {García Izquierdo, Jesús},
  title   = {Vibraciones de la cadena diatómica en Python: modos normales, relación de
             dispersión, densidad de estados y calor específico},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/jesus-garcia-izquierdo/diatomic-chain}
}
```
