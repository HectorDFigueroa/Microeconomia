# %% [markdown]
# # Proyecto final M1 · Script 04: anexo, descuento teórico según el piso de costos
#
# Microeconomía II · UNAL · 2026-II.
# Grafica d(n) = (1 - k)(n - 1)/(n + 1) para varios valores de k, con su techo 1 - k.
# Muestra que el descuento crece con n a tasa decreciente y nunca alcanza 1 - k.
# Usa los k calibrados en el script 02: 0,73 (todos los procesos) y 0,50 (sin los
# adjudicados al presupuesto).

# %% Librerías y parámetros
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

N_MAX = 20
VALORES_K = [0.0, 0.50, 0.73]          # k = 0: costos desde cero; 0,50 y 0,73: calibrados en el script 02


def raiz_proyecto() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


FIG = raiz_proyecto() / "figuras"
FIG.mkdir(exist_ok=True)


# %% Función
def descuento(n: np.ndarray, k: float) -> np.ndarray:
    """Descuento esperado frente al presupuesto con costos U[kB, B]."""
    return (1 - k) * (n - 1) / (n + 1)


# %% Figura
n = np.arange(1, N_MAX + 1)
AZUL, OCRE, GRIS = "#2A5FA8", "#B58500", "#6b6b6b"
colores = {0.0: GRIS, 0.50: AZUL, 0.73: OCRE}

fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
for k in VALORES_K:
    d = 100 * descuento(n, k)
    ax.plot(n, d, "o-", ms=3, lw=1.6, color=colores[k], label=f"k = {k:.2f}".replace(".", ","))
    ax.axhline(100 * (1 - k), ls=":", lw=1, color=colores[k])          # techo 1 - k
    ax.annotate(f"1 - k = {100 * (1 - k):.0f} %", (N_MAX, 100 * (1 - k)),
                xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=7, color=colores[k])

ax.set_xlabel("Número de oferentes (n)")
ax.set_ylabel("Descuento esperado frente al presupuesto (%)")
ax.set_xticks([1, 2, 3, 4, 5, 6, 8, 10, 15, 20])
ax.set_ylim(0, 105)
ax.set_title("Descuento teórico d(n) = (1 - k)(n - 1)/(n + 1)", fontsize=9)
ax.legend(frameon=False, fontsize=7, loc="lower right")
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "04_anexo_descuento_teorico.png")
print(f"Figura guardada en {FIG / '04_anexo_descuento_teorico.png'}")

# %% Comprobación: el aumento por oferente adicional es positivo y decreciente
for k in VALORES_K:
    aumentos = np.diff(descuento(n, k))
    print(f"k = {k:.2f}: aumento de n=1 a 2: {100 * aumentos[0]:.1f} pp; "
          f"de n=5 a 6: {100 * aumentos[4]:.1f} pp; siempre positivo y decreciente: "
          f"{bool((aumentos > 0).all() and (np.diff(aumentos) < 0).all())}")