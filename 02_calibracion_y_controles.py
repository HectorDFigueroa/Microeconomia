# %% [markdown]
# # Proyecto final M1 · Script 02: calibración, robustez y controles
#
# Microeconomía II · UNAL · 2026-II. Lee datos/m1_base.csv (creado por el script 01) y responde
# los comentarios del profesor a la propuesta:
#   (2) supuesto de (n-1)/(n+1): se calibra un piso de costos k con d(n) = (1-k)(n-1)/(n+1)
#   (3) procesos adjudicados exactamente por el presupuesto: se cuentan y se excluyen como robustez
#   (4) días adicionados = prórroga (plazo), no dinero: se agrega la adición en dinero
#       (adicion_valor, base cb9c-h8sn; robustez: sobrecosto = valor contrato / adjudicado - 1)
#       y se controla por valor del contrato, categoría UNSPSC y año
# Además: robustez por subperiodo (2023-2024 vs. 2025-sep 2026).

# %% Librerías y lectura
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 14)


def raiz_proyecto() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


RAIZ = raiz_proyecto()
FIG, RES = RAIZ / "figuras", RAIZ / "resultados"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

base = pd.read_csv(RAIZ / "datos" / "m1_base.csv", encoding="utf-8-sig", low_memory=False)
for c in ["precio_base", "valor_total_adjudicacion", "proveedores_unicos_con", "descuento %",
          "valor_del_contrato", "dias_adicionados", "prorrogado", "oferentes", "adicion_valor"]:
    base[c] = pd.to_numeric(base[c], errors="coerce")
base["anio"] = pd.to_datetime(base["fecha_de_publicacion_del"], errors="coerce").dt.year
print(f"Contratos en la base: {len(base):,}; procesos: {base['id_del_proceso'].nunique():,}")

# Unidad para el descuento: el PROCESO (un proceso con varios lotes no debe pesar más)
procesos = base.drop_duplicates("id_del_proceso").copy()

# %% (3) Procesos adjudicados exactamente por el presupuesto
procesos["al_presupuesto"] = (procesos["descuento %"] < 0.01).astype(int)   # descuento < 0,01 %
tab_pres = procesos.groupby("oferentes").agg(procesos=("al_presupuesto", "size"),
                                             pct_al_presupuesto=("al_presupuesto", "mean"))
tab_pres["pct_al_presupuesto"] *= 100
print(f"\nAdjudicados exactamente al presupuesto: {procesos['al_presupuesto'].mean():.1%} de los procesos")
print(tab_pres.round(1))
tab_pres.round(2).to_csv(RES / "02_al_presupuesto_por_n.csv")


# %% (2) Calibración del piso de costos k
def calibrar(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Mínimos cuadrados ponderados (por número de procesos) de d_n = (1-k) t_n, t_n = (n-1)/(n+1)."""
    t = df.groupby("oferentes").agg(procesos=("descuento %", "size"), d=("descuento %", "mean"))
    n = t.index.to_numpy(dtype=float)
    t["teoria"] = 100 * (n - 1) / (n + 1)
    w = t["procesos"].to_numpy()
    uno_menos_k = (w * t["d"] * t["teoria"]).sum() / (w * t["teoria"] ** 2).sum()
    k = 1 - uno_menos_k
    t["calibrada"] = uno_menos_k * t["teoria"]
    return k, t


k_todo, tab_k = calibrar(procesos)
k_sin, tab_k_sin = calibrar(procesos[procesos["al_presupuesto"] == 0])
print(f"\nPiso de costos calibrado k = {k_todo:.3f} (sin los adjudicados al presupuesto: {k_sin:.3f})")
print(tab_k.round(2))
tab_k.round(3).to_csv(RES / "02_calibracion_k.csv")
pd.Series({"k_todos": k_todo, "k_sin_al_presupuesto": k_sin}).round(4).to_csv(RES / "02_k.csv")

# %% Robustez por subperiodo
procesos["periodo"] = np.where(procesos["anio"] <= 2024, "2023-2024", "2025-sep 2026")
base["periodo"] = np.where(base["anio"] <= 2024, "2023-2024", "2025-sep 2026")
sub = pd.concat({
    "descuento %": procesos.pivot_table(index="oferentes", columns="periodo", values="descuento %"),
    "prórroga %": 100 * base.pivot_table(index="oferentes", columns="periodo", values="prorrogado"),
}, axis=1)
print("\nRobustez por subperiodo:\n", sub.round(1))
sub.round(2).to_csv(RES / "02_robustez_subperiodo.csv")

# %% (4) Medida en dinero: sobrecosto
# Solo procesos con UN contrato: así valor adjudicado y valor del contrato son comparables.
un_contrato = base.groupby("id_del_proceso")["id_contrato"].transform("nunique") == 1
base["sobrecosto %"] = np.where(un_contrato,
                                100 * (base["valor_del_contrato"] / base["valor_total_adjudicacion"] - 1),
                                np.nan)
base.loc[base["sobrecosto %"].abs() > 200, "sobrecosto %"] = np.nan        # errores evidentes
base["adicion_dinero"] = np.where(base["sobrecosto %"].notna(), (base["sobrecosto %"] > 0.5).astype(float), np.nan)
print(f"\nContratos con medida de dinero: {base['sobrecosto %'].notna().sum():,}")
print(f"Con valor del contrato > adjudicado (+0,5 %): {base['adicion_dinero'].mean():.1%}")
print("Distribución del sobrecosto (%):\n", base["sobrecosto %"].describe().round(2))


# %% (4) Regresión lineal de probabilidad con controles de valor, categoría y año
def ols_hc1(y: np.ndarray, X: pd.DataFrame) -> pd.DataFrame:
    """MCO con errores estándar robustos HC1."""
    Xv = X.to_numpy(dtype=float)
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = XtX_inv @ Xv.T @ y
    u = y - Xv @ beta
    n_obs, k_par = Xv.shape
    meat = (Xv * u[:, None]).T @ (Xv * u[:, None])
    V = XtX_inv @ meat @ XtX_inv * n_obs / (n_obs - k_par)
    ee = np.sqrt(np.diag(V))
    return pd.DataFrame({"coef": beta, "ee": ee, "t": beta / ee}, index=X.columns)


def regresion(df: pd.DataFrame, y: str, controles: bool) -> pd.DataFrame:
    d = df.dropna(subset=[y, "oferentes", "valor_del_contrato"]).copy()
    d = d[d["valor_del_contrato"] > 0]
    X = pd.get_dummies(d["oferentes"].astype(int), prefix="n", drop_first=True, dtype=float)
    if controles:
        X["log_valor"] = np.log(d["valor_del_contrato"])
        # segmento UNSPSC = 2 primeros dígitos del código (V1.93141500 -> 93)
        seg = d["codigo_principal_de_categoria"].astype(str).str.extract(r"(\d{2})")[0].fillna("00")
        X = X.join(pd.get_dummies(seg, prefix="seg", drop_first=True, dtype=float))
        X = X.join(pd.get_dummies(d["anio"].fillna(0).astype(int), prefix="anio", drop_first=True, dtype=float))
    X.insert(0, "constante", 1.0)
    r = ols_hc1(100 * d[y].to_numpy(dtype=float), X)       # coeficientes en puntos porcentuales
    r.attrs["n_obs"] = len(d)
    return r


filas = []
for y in ["prorrogado", "adicion_valor", "adicion_dinero"]:
    for ctrl in (False, True):
        r = regresion(base, y, ctrl)
        for v in [c for c in r.index if c.startswith("n_")]:
            filas.append({"variable": y, "controles": "sí" if ctrl else "no", "oferentes": v,
                          "coef (pp)": r.loc[v, "coef"], "ee": r.loc[v, "ee"], "t": r.loc[v, "t"],
                          "obs": r.attrs["n_obs"]})
tab_reg = pd.DataFrame(filas)
print("\nEfecto de n frente a 1 oferente (puntos porcentuales):")
print(tab_reg.round(2).to_string(index=False))
tab_reg.round(3).to_csv(RES / "02_regresiones.csv", index=False)

# %% Figura: descuento observado, teoría y curva calibrada + prórroga con y sin controles
AZUL, OCRE, GRIS = "#2A5FA8", "#B58500", "#6b6b6b"
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
etq = [str(int(k)) if k < 6 else "6+" for k in tab_k.index]
ax[0].bar(etq, tab_k["d"], color=AZUL, width=0.6, label="Observado")
ax[0].plot(etq, tab_k["teoria"], "o--", color=GRIS, label="Teoría $(n-1)/(n+1)$")
ax[0].plot(etq, tab_k["calibrada"], "s-", color=OCRE, label=f"Calibrada, k = {k_todo:.2f}")
ax[0].set_xlabel("Número de oferentes")
ax[0].set_ylabel("Descuento frente a precio base (%)")
ax[0].set_title("(a) Teoría con piso de costos calibrado", fontsize=9)
ax[0].legend(frameon=False, fontsize=7)

for ctrl, col, mk in (("no", GRIS, "o--"), ("sí", AZUL, "s-")):
    t = tab_reg[(tab_reg["variable"] == "prorrogado") & (tab_reg["controles"] == ctrl)]
    x = ["1"] + [s.split("_")[1] if s != "n_6" else "6+" for s in t["oferentes"]]
    yv = [0] + list(t["coef (pp)"])
    ee = [0] + list(1.96 * t["ee"])
    ax[1].errorbar(x, yv, yerr=ee, fmt=mk, color=col, capsize=3,
                   label="Sin controles" if ctrl == "no" else "Con valor, categoría y año")
ax[1].axhline(0, color="#999999", lw=0.6)
ax[1].set_xlabel("Número de oferentes")
ax[1].set_ylabel("Δ prob. de prórroga vs. 1 oferente (pp)")
ax[1].set_title("(b) Prórroga: efecto de n con controles", fontsize=9)
ax[1].legend(frameon=False, fontsize=7)
for a in ax:
    for lado in ("top", "right"):
        a.spines[lado].set_visible(False)
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
fig.tight_layout()
fig.savefig(FIG / "02_calibracion_y_controles.png")
print(f"Figura guardada en {FIG / '02_calibracion_y_controles.png'}")
