# %% [markdown]
# # Proyecto final M1 · Script 03: simulación de la subasta de puntuación
#
# Microeconomía II · UNAL · 2026-II. Estructura inspirada en 01_subastas.py (kit semana 14 del
# profesor): firmas simuladas, dos reglas de adjudicación, comparación del costo para el Estado.
#
# CAMBIOS Y AGREGADOS FRENTE AL KIT (semana14_mecanismos/01_subastas.py):
#   - Se conserva del kit: semilla fija, matriz simulaciones x firmas y el indicador de eficiencia
#     (gana o no el de mejor tipo).
#   - Cambiado: subasta INVERSA (el Estado compra y gana el menor precio) en vez de subasta de venta.
#   - Cambiado: costos U[kB, B] con piso k calibrado en el script 02 (el kit usa valores U[0, 100]).
#   - Agregado: segunda caracteristica privada, la probabilidad de adicion p_i, con tamano A;
#     P_MAX, A y n se calibran con los datos de SECOP II (ver anexo/anexo_2.py).
#   - Agregado: regla de puntuacion s_i = b_i (1 + alpha p_i), busqueda de alpha* y costo total para el Estado.
#   - Cambiado: el precio de reserva del kit es aqui el presupuesto B (nadie gana por encima de B).
#   - No se usan del kit: maldicion del ganador ni subastas aguas abajo.
#
# MODELO (supuestos explícitos; parámetros calibrados con los datos de SECOP II)
#   - Presupuesto B = 100 (normalización). n = 3 firmas (mediana de oferentes por proceso, script 01).
#   - Costo privado c_i ~ U[kB, B], con k = 0,50 (piso calibrado en el script 02 sin los procesos
#     adjudicados al presupuesto).
#   - Riesgo privado p_i ~ U[0, 0,145]: probabilidad de que, una vez gana, le aprueben una adición A.
#     El límite 0,145 se escoge para que el ganador reciba una adición el 7,6 % de las veces, como en
#     los datos (623 de 8.237 contratos con "Adición en el valor").
#   - A = 35 % de B: mediana de la adición frente al presupuesto (36 %) en los contratos con adición.
#     Sensibilidad con A = 20 y 50 % (rango intercuartílico).
#   - Puja descendente abierta (equivale a segundo precio). Si gana con precio b, la firma espera
#         pi_i = b - c_i + p_i A
#     y se retira cuando pi_i = 0, es decir en  b_i* = c_i - p_i A  (puja más bajo si espera adiciones).
#
# REGLAS
#   - Regla actual (alpha = 0): gana el menor b_i*; cobra el segundo menor b*.
#   - Puntuación: gana el menor s_i = b_i (1 + alpha p_i); cobra el precio que iguala su puntaje
#     al segundo mejor puntaje: b = s_(2) / (1 + alpha p_ganador).  Con alpha = 0 se recupera la actual.
#   - Costo total esperado para el Estado = precio + p_ganador * A.

# %% Librerías y parámetros
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 160)

SEMILLA = 20261216                     # misma semilla = mismas cifras en cualquier computador
SIMULACIONES = 200_000
N_FIRMAS = 3                           # mediana de oferentes por proceso (script 01)
B = 100.0
K = 0.50                               # piso de costos: k calibrado en el script 02 sin los procesos
                                       # adjudicados al presupuesto (los que sí reflejan competencia)
P_MAX = 0.145                          # calibrado: el ganador pide adición el 7,6 % de las veces,
                                       # como en los datos (623 de 8.237 contratos)
A_BASE = 35                            # mediana de la adición frente al presupuesto (36 %)

ALPHAS = np.round(np.arange(0, 3.01, 0.05), 2)


def raiz_proyecto() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


FIG = raiz_proyecto() / "figuras"
RES = raiz_proyecto() / "resultados"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


# %% Funciones
def sortear(rng: np.random.Generator, s: int = SIMULACIONES, n: int = N_FIRMAS):
    c = rng.uniform(K * B, B, size=(s, n))
    p = rng.uniform(0, P_MAX, size=(s, n))
    return c, p


def subasta(c: np.ndarray, p: np.ndarray, A: float, alpha: float) -> dict:
    """Resultado medio de la subasta descendente con regla de puntuación alpha."""
    b_ret = np.minimum(c - p * A, B)                 # precio al que cada firma se retira (no supera B)
    s = b_ret * (1 + alpha * p)                     # puntaje en el punto de retiro
    orden = np.argsort(s, axis=1)
    fila = np.arange(len(c))
    g = orden[:, 0]                                 # ganador
    s2 = s[fila, orden[:, 1]]                       # segundo mejor puntaje
    pg = p[fila, g]
    precio = np.minimum(s2 / (1 + alpha * pg), B)   # precio que iguala su puntaje al del segundo
    adicion = pg * A
    return {"alpha": alpha, "precio": precio.mean(), "adicion esperada": adicion.mean(),
            "costo total": (precio + adicion).mean(), "riesgo del ganador": pg.mean(),
            "costo del ganador": c[fila, g].mean(),
            "gana el de menor costo (%)": 100 * (g == np.argmin(c, axis=1)).mean()}


# %% Simulación principal (A = 35)
rng = np.random.default_rng(SEMILLA)
c, p = sortear(rng)
tabla = pd.DataFrame([subasta(c, p, A=A_BASE, alpha=a) for a in ALPHAS])
tabla.round(3).to_csv(RES / "03_simulacion_alpha.csv", index=False)
fila_opt = tabla.loc[tabla["costo total"].idxmin()]
base = tabla.iloc[0]
print(tabla.iloc[[0, 5, 10, 20, 40, 60]].round(2).to_string(index=False))
print(f"\nalpha* = {fila_opt['alpha']:.2f}: costo total {fila_opt['costo total']:.2f} "
      f"vs {base['costo total']:.2f} con la regla actual "
      f"(ahorro {100 * (1 - fila_opt['costo total'] / base['costo total']):.2f} %)")
print("Intuición: el puntaje ideal es b + p A = b (1 + p A / b), así que alpha* ≈ A / precio "
      f"= {A_BASE / base['precio']:.2f}")

# %% Sensibilidad al tamaño de la adición A
sens = []
for A in (20, 35, 50):
    t = pd.DataFrame([subasta(c, p, A=A, alpha=a) for a in ALPHAS])
    t["A"] = A
    sens.append(t)
sens = pd.concat(sens, ignore_index=True)
resumen = sens.loc[sens.groupby("A")["costo total"].idxmin(), ["A", "alpha", "costo total"]]
resumen["costo con regla actual"] = sens[sens["alpha"] == 0].set_index("A").loc[resumen["A"], "costo total"].values
resumen["ahorro %"] = 100 * (1 - resumen["costo total"] / resumen["costo con regla actual"])
resumen.round(2).to_csv(RES / "03_sensibilidad_A.csv", index=False)
print("\n", resumen.round(2).to_string(index=False))

# %% Figura: curva en U y descomposición
AZUL, OCRE, GRIS = "#2A5FA8", "#B58500", "#6b6b6b"
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
ax[0].plot(tabla["alpha"], tabla["costo total"], color=AZUL, lw=2, label="Costo total")
ax[0].plot(tabla["alpha"], tabla["precio"], "--", color=GRIS, label="Precio adjudicado")
ax0b = ax[0].twinx()
ax0b.plot(tabla["alpha"], tabla["adicion esperada"], ":", color=OCRE, lw=2, label="Adición esperada (eje der.)")
ax[0].axvline(fila_opt["alpha"], color=GRIS, lw=0.8)
ax[0].annotate(f"α* = {fila_opt['alpha']:.2f}".replace(".", ","), (fila_opt["alpha"], fila_opt["costo total"]),
               xytext=(8, 12), textcoords="offset points", fontsize=8)
ax[0].set_xlabel("Peso del riesgo α")
ax[0].set_ylabel("Precio y costo total (B = 100)")
ax0b.set_ylabel("Adición esperada")
h1, l1 = ax[0].get_legend_handles_labels()
h2, l2 = ax0b.get_legend_handles_labels()
ax[0].legend(h1[:2] + h2, l1[:2] + l2, frameon=False, fontsize=7, loc="upper left")
ax[0].set_title(f"(a) Costo para el Estado según α (A = {A_BASE})", fontsize=9)

for A, col in zip((20, 35, 50), (GRIS, AZUL, OCRE)):
    t = sens[sens["A"] == A]
    ax[1].plot(t["alpha"], t["costo total"] - t["costo total"].iloc[0], color=col, lw=2, label=f"A = {A}")
ax[1].axhline(0, color="#999999", lw=0.6)
ax[1].set_xlabel("Peso del riesgo α")
ax[1].set_ylabel("Cambio en costo total vs. regla actual")
ax[1].set_title("(b) Sensibilidad al tamaño de la adición", fontsize=9)
ax[1].legend(frameon=False, fontsize=7)
for a in (ax[0], ax[1]):
    for lado in ("top",):
        a.spines[lado].set_visible(False)
ax[1].spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "03_simulacion_alpha.png")
print(f"Figura guardada en {FIG / '03_simulacion_alpha.png'}")
