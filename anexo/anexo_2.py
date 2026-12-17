# %% [markdown]
# # Proyecto final M1 · Anexo 2: calibración, calidad de los datos y robustez
#
# Microeconomía II · UNAL · 2026-II.
# Produce las cifras de los anexos B, C y D del documento:
#   (B) Calibración de los parámetros de la simulación (k, n, P_MAX, A) a partir de los datos.
#   (C) Diagnóstico de la calidad de los datos de SECOP II.
#   (D) Robustez de la simulación: riesgo del ganador según n (respaldo de H2) y escenarios.
# Lee los CSV de datos/ y resultados/02_k.csv (correr antes los scripts 01 y 02).
# Guarda las tablas en anexo/resultados/.

# %% Librerías y parámetros
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)

SEMILLA = 20261216                     # la misma del script 03
SIMULACIONES = 200_000
B = 100.0
ALPHAS = np.round(np.arange(0, 3.01, 0.05), 2)


def carpeta_anexo() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


ANEXO = carpeta_anexo()
RAIZ = ANEXO.parent                    # carpeta principal del repositorio
DATOS = RAIZ / "datos"
RES = ANEXO / "resultados"
RES.mkdir(exist_ok=True)


# %% Lectura de datos
base = pd.read_csv(DATOS / "m1_base.csv", encoding="utf-8-sig")
procesos_desc = pd.read_csv(DATOS / "m1_procesos.csv", encoding="utf-8-sig", usecols=["id_del_proceso"])
adiciones = pd.read_csv(DATOS / "m1_adiciones.csv", encoding="utf-8-sig")
k_cal = pd.read_csv(RAIZ / "resultados" / "02_k.csv", index_col=0).iloc[:, 0]

for col in ["precio_base", "valor_total_adjudicacion", "valor_del_contrato", "dias_adicionados",
            "proveedores_unicos_con", "descuento %"]:
    base[col] = pd.to_numeric(base[col], errors="coerce")

procesos = base.drop_duplicates("id_del_proceso")                     # una fila por proceso
contratos_por_proceso = base.groupby("id_del_portafolio")["id_contrato"].transform("size")
un_contrato = base[contratos_por_proceso == 1].copy()                 # procesos con un solo contrato
un_contrato["sobrecosto %"] = 100 * (un_contrato["valor_del_contrato"]
                                     / un_contrato["valor_total_adjudicacion"] - 1)
un_contrato["adicion % de B"] = 100 * ((un_contrato["valor_del_contrato"]
                                        - un_contrato["valor_total_adjudicacion"])
                                       / un_contrato["precio_base"])


# %% Funciones de la simulación (las mismas del script 03)
def sortear(n: int, p_max: float, k: float):
    rng = np.random.default_rng(SEMILLA)
    c = rng.uniform(k * B, B, size=(SIMULACIONES, n))
    p = rng.uniform(0, p_max, size=(SIMULACIONES, n))
    return c, p


def subasta(c: np.ndarray, p: np.ndarray, A: float, alpha: float) -> dict:
    b_ret = np.minimum(c - p * A, B)
    s = b_ret * (1 + alpha * p)
    orden = np.argsort(s, axis=1)
    fila = np.arange(len(c))
    g = orden[:, 0]
    s2 = s[fila, orden[:, 1]] if c.shape[1] > 1 else np.full(len(c), B)   # con un oferente paga B
    pg = p[fila, g]
    precio = np.minimum(s2 / (1 + alpha * pg), B)
    return {"alpha": alpha, "precio": precio.mean(), "adicion esperada": (pg * A).mean(),
            "costo total": (precio + pg * A).mean(), "riesgo del ganador": pg.mean(),
            "gana el de menor costo (%)": 100 * (g == np.argmin(c, axis=1)).mean()}


def riesgo_ganador(n: int, p_max: float, k: float, A: float) -> float:
    c, p = sortear(n, p_max, k)
    return subasta(c, p, A, 0)["riesgo del ganador"]


def calibrar_p_max(objetivo: float, n: int, k: float, A: float) -> float:
    """Bisección: P_MAX tal que la probabilidad media de adición del ganador sea 'objetivo'."""
    bajo, alto = 0.0, 1.0
    for _ in range(25):
        medio = (bajo + alto) / 2
        if riesgo_ganador(n, medio, k, A) < objetivo:
            bajo = medio
        else:
            alto = medio
    return (bajo + alto) / 2


def mejor_alpha(n: int, p_max: float, k: float, A: float) -> dict:
    c, p = sortear(n, p_max, k)
    t = pd.DataFrame([subasta(c, p, A, a) for a in ALPHAS])
    opt, actual = t.loc[t["costo total"].idxmin()], t.iloc[0]
    return {"alpha*": opt["alpha"], "costo regla actual": actual["costo total"],
            "costo en alpha*": opt["costo total"],
            "ahorro %": 100 * (1 - opt["costo total"] / actual["costo total"]),
            "riesgo del ganador (%)": 100 * actual["riesgo del ganador"],
            "gana el de menor costo, actual (%)": actual["gana el de menor costo (%)"],
            "gana el de menor costo, alpha* (%)": opt["gana el de menor costo (%)"]}


# %% (B) Calibración de parámetros
K = round(float(k_cal["k_sin_al_presupuesto"]), 2)
N = int(procesos["proveedores_unicos_con"].median())
tasa_adicion = base["adicion_valor"].mean()                           # adiciones registradas
con_adicion = un_contrato[un_contrato["adicion_valor"] == 1]["adicion % de B"]
A = round(con_adicion.median() / 5) * 5                               # mediana, redondeada a 5
sube_valor = un_contrato[un_contrato["sobrecosto %"].abs() <= 200]["sobrecosto %"] > 0.5
tasa_amplia = sube_valor.mean()                                       # cualquier subida de valor
P_MAX = calibrar_p_max(tasa_adicion, N, K, A)
P_MAX_AMPLIO = calibrar_p_max(tasa_amplia, N, K, A)

calibracion = pd.DataFrame([
    ["k (piso de costos)", K, "script 02, sin procesos adjudicados al presupuesto",
     f"{k_cal['k_sin_al_presupuesto']:.2f} a {k_cal['k_todos']:.2f}"],
    ["n (oferentes)", N, "mediana de oferentes por proceso",
     f"media {procesos['proveedores_unicos_con'].mean():.1f}"],
    ["A (% de B)", A, f"mediana de la adición frente a B en contratos con adición "
                      f"({con_adicion.median():.1f} %)",
     f"{con_adicion.quantile(0.25):.0f} a {con_adicion.quantile(0.75):.0f} (rango intercuartílico)"],
    ["P_MAX", round(P_MAX, 3), f"ganador con adición el {100 * tasa_adicion:.1f} % de las veces "
                               "(adiciones registradas)",
     f"{P_MAX:.3f} a {P_MAX_AMPLIO:.3f}"],
    ["P_MAX amplio", round(P_MAX_AMPLIO, 3), f"ganador con adición el {100 * tasa_amplia:.1f} % "
                                             "(contratos que suben de valor)", "escenario alternativo"],
], columns=["parámetro", "valor", "cómo se calibra", "rango"])
calibracion.to_csv(RES / "B_calibracion.csv", index=False, encoding="utf-8-sig")
print("(B) Calibración\n", calibracion.to_string(index=False))


# %% (C) Calidad de los datos
sin_adicion = un_contrato[(un_contrato["adicion_valor"] == 0)]["sobrecosto %"]
suben = un_contrato[un_contrato["sobrecosto %"].abs() <= 200]
suben = suben[suben["sobrecosto %"] > 0.5]["sobrecosto %"]
varios = base[contratos_por_proceso > 1].groupby("id_del_portafolio").agg(
    suma=("valor_del_contrato", "sum"), adjudicado=("valor_total_adjudicacion", "first"))
base["año"] = base["fecha_de_publicacion_del"].str[:4]
por_año = base.groupby("año").agg(contratos=("id_contrato", "size"),
                                  prorroga_pct=("prorrogado", "mean"),
                                  adicion_pct=("adicion_valor", "mean"),
                                  en_ejecucion_pct=("estado_contrato", lambda z: (z == "En ejecución").mean()))
por_año[["prorroga_pct", "adicion_pct", "en_ejecucion_pct"]] *= 100
por_año.round(1).to_csv(RES / "C_por_año.csv", encoding="utf-8-sig")

calidad = pd.DataFrame([
    ["Procesos descargados", len(procesos_desc)],
    ["Procesos en la base final", len(procesos)],
    ["Contratos en la base final", len(base)],
    ["Descuento exactamente 0 (% de procesos)", 100 * (procesos["descuento %"] == 0).mean()],
    ["Descuento menor a 0,01 % (% de procesos)", 100 * (procesos["descuento %"] < 0.01).mean()],
    ["Mediana de oferentes", procesos["proveedores_unicos_con"].median()],
    ["Procesos con 6 o más oferentes (%)", 100 * (procesos["oferentes"] == 6).mean()],
    ["Contratos con adición descargados", adiciones["id_contrato"].nunique()],
    ["Contratos con adición en la base final", int(base["adicion_valor"].sum())],
    ["Contratos con adición en la base final (%)", 100 * tasa_adicion],
    ["Sin adición registrada pero suben de valor > 0,5 % (%)", 100 * (sin_adicion > 0.5).mean()],
    ["Contratos que suben de valor > 0,5 % (%, sobrecosto <= 200 %)", 100 * tasa_amplia],
    ["De los que suben, suben justo 50 % (+-0,5) (%)", 100 * ((suben > 49.5) & (suben <= 50.5)).mean()],
    ["Sobrecostos mayores a 200 % (errores, contratos)", int((un_contrato["sobrecosto %"].abs() > 200).sum())],
    ["Varios contratos: suma / adjudicado (mediana)", (varios["suma"] / varios["adjudicado"]).median()],
], columns=["indicador", "valor"])
calidad["valor"] = calidad["valor"].astype(float).round(2)
calidad.to_csv(RES / "C_calidad_datos.csv", index=False, encoding="utf-8-sig")
print("\n(C) Calidad de los datos\n", calidad.to_string(index=False))
print("\n(C) Por año\n", por_año.round(1).to_string())


# %% (D) Robustez: riesgo del ganador según n (respaldo de H2)
filas = []
for n in range(1, 7):
    c, p = sortear(n, P_MAX, K)
    r = subasta(c, p, A, 0)
    filas.append({"oferentes": n, "riesgo del ganador (%)": 100 * r["riesgo del ganador"],
                  "gana el de menor costo (%)": r["gana el de menor costo (%)"]})
riesgo_n = pd.DataFrame(filas)
riesgo_n.round(2).to_csv(RES / "D_riesgo_ganador_por_n.csv", index=False, encoding="utf-8-sig")
print("\n(D) Riesgo del ganador según n (alpha = 0)\n", riesgo_n.round(2).to_string(index=False))

# %% (D) Robustez: escenarios
escenarios = []
for nombre, p_max in (("registradas", P_MAX), ("amplio", P_MAX_AMPLIO)):
    for n in (3, 5):
        escenarios.append({"adiciones": nombre, "P_MAX": round(p_max, 3), "n": n,
                           **mejor_alpha(n, p_max, K, A)})
escenarios = pd.DataFrame(escenarios)
escenarios = escenarios.round({col: (3 if col == "P_MAX" else 2) for col in escenarios.columns})
escenarios.to_csv(RES / "D_escenarios.csv", index=False, encoding="utf-8-sig")
print("\n(D) Escenarios (A =", A, ")\n", escenarios.to_string(index=False))

# %% (B) Error de simulación del ahorro (mismas subastas para las dos reglas)
def costo_por_subasta(c: np.ndarray, p: np.ndarray, A: float, alpha: float) -> np.ndarray:
    b_ret = np.minimum(c - p * A, B)
    s = b_ret * (1 + alpha * p)
    orden = np.argsort(s, axis=1)
    fila = np.arange(len(c))
    pg = p[fila, orden[:, 0]]
    return np.minimum(s[fila, orden[:, 1]] / (1 + alpha * pg), B) + pg * A


c, p = sortear(N, P_MAX, K)
alpha_opt = escenarios.loc[(escenarios["adiciones"] == "registradas") & (escenarios["n"] == N), "alpha*"].iloc[0]
dif = costo_por_subasta(c, p, A, 0) - costo_por_subasta(c, p, A, alpha_opt)
print(f"\n(B) Ahorro en alpha* = {alpha_opt:.2f}: {dif.mean():.3f} "
      f"(error estándar {dif.std() / np.sqrt(len(dif)):.3f})")

# %% (E) Medición de las adiciones: verificación en la API de SECOP (requiere internet)
# Toma una muestra de contratos que suben de valor sin "Adicion en el valor" registrada y revisa
# con qué tipo de novedad aparecen en la base cb9c-h8sn. Si no hay internet, se omite este paso.
CONSULTAR_API = True
URL_ADICIONES = "https://www.datos.gov.co/resource/cb9c-h8sn.json"

sin_registro = un_contrato[(un_contrato["adicion_valor"] == 0) & (un_contrato["sobrecosto %"] > 0.5)
                           & (un_contrato["sobrecosto %"] <= 200)]
muestra = sin_registro.sample(40, random_state=1)["id_contrato"].tolist()   # muestra fija
print(f"\n(E) Contratos que suben de valor sin adición registrada: {len(sin_registro):,}; muestra: {len(muestra)}")

if CONSULTAR_API:
    try:
        import requests

        lista = ",".join(f"'{x}'" for x in muestra)
        tipos_total = pd.DataFrame(requests.get(URL_ADICIONES, params={
            "$select": "tipo, count(*) as registros", "$group": "tipo",
            "$order": "registros DESC"}, timeout=120).json())
        tipos_muestra = pd.DataFrame(requests.get(URL_ADICIONES, params={
            "$select": "tipo, count(*) as registros, count(distinct id_contrato) as contratos",
            "$where": f"id_contrato in({lista})", "$group": "tipo"}, timeout=120).json())
        menciona = requests.get(URL_ADICIONES, params={
            "$select": "count(distinct id_contrato) as contratos",
            "$where": f"upper(descripcion) like '%ADICI%' AND id_contrato in({lista})"},
            timeout=120).json()[0]["contratos"]
        tipos_total.to_csv(RES / "E_tipos_novedad_total.csv", index=False, encoding="utf-8-sig")
        tipos_muestra.to_csv(RES / "E_tipos_novedad_muestra.csv", index=False, encoding="utf-8-sig")
        print("(E) Tipos de novedad en toda la base\n", tipos_total.to_string(index=False))
        print("(E) Tipos de novedad en la muestra\n", tipos_muestra.to_string(index=False))
        print(f"(E) Contratos de la muestra con una novedad que menciona 'adición': {menciona} de {len(muestra)}")
    except Exception as e:                       # sin internet o servidor caído
        print(f"(E) No se pudo consultar la API ({e}); se omite la verificación.")
