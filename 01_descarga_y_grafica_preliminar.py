# %% [markdown]
# # Proyecto final M1 · Script 01: descarga, cruce y gráfica preliminar
# ¿Las subastas inversas con más oferentes (y mayor descuento) terminan con más modificaciones?
#
# Microeconomía II · UNAL · 2026-II. Adaptado del kit del profesor (semana14 mecanismos /
# 03 secop subasta inversa.py); funciona solo, sin el repositorio del curso.
#
# CAMBIOS Y AGREGADOS FRENTE AL KIT (semana14_mecanismos/03_secop_subasta_inversa.py):
#   - Se conserva del kit: la API SODA de p6dx-8zbt, el filtro por modalidad, los campos y la limpieza
#     (presupuesto > $1 millon, descuento entre 0 y 90 %).
#   - Agregado: filtro a Bogota, estado "Adjudicado" y periodo ene-2023 a sep-2026.
#   - Cambiado: descarga completa con paginacion, reintentos y lotes guardados (el kit traia hasta 20.000 filas).
#   - Agregado: cruce con Contratos Electronicos (jbjy-vk9h) y Adiciones (cb9c-h8sn): prorrogas y adiciones.
#   - Cambiado: la unidad de analisis es el contrato y los oferentes se recortan en 6+ (el kit usa 8+).
#   - Cambiado: la grafica compara el descuento con la teoria (n-1)/(n+1) y agrega la prorroga por oferentes;
#     se quita la regresion de log(precio) del kit (las regresiones van en el script 02).
#
# Dos bases abiertas de SECOP II (datos.gov.co, licencia CC BY-SA 4.0):
#   1. Procesos de Contratación   p6dx-8zbt  -> precio_base, valor adjudicado, número de oferentes
#   2. Contratos Electrónicos     jbjy-vk9h  -> id_contrato, valor_del_contrato, dias_adicionados
#
# Llaves de cruce (verificadas en una fila de cada base):
#   p6dx-8zbt.id_del_portafolio  (CO1.BDOS.xxx)  ==  jbjy-vk9h.proceso_de_compra
#
# NOTA: usamos el endpoint /resource/<id>.json (API SODA), no /api/v3/views/... :
# los parámetros $select, $where, $limit y $offset funcionan en /resource/ sin token.

# %% Librerías y parámetros
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)

DESDE = "2023-01-01"            # periodo de la pregunta: ene-2023 ...
HASTA = "2026-10-01"            # ... a sep-2026 (fecha de publicación < 1 oct 2026)
DEPTO = "Distrito Capital de Bogotá"   # así aparece Bogotá en departamento_entidad
MODALIDAD = "Selección abreviada subasta inversa"
BASE_URL = "https://www.datos.gov.co/resource/{}.json"
PAGINA = 50_000                 # filas por petición; se pagina con $offset hasta agotar


def raiz_proyecto() -> Path:
    """Carpeta del proyecto = donde está este script (o la carpeta abierta en Positron)."""
    try:
        return Path(__file__).resolve().parent
    except NameError:          # al correr celda por celda, Positron usa la carpeta abierta
        return Path.cwd()


RAIZ = raiz_proyecto()
DATOS = RAIZ / "datos"
FIG = RAIZ / "figuras"
DATOS.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def pedir(dataset: str, params: dict, intentos: int = 6) -> list:
    """GET con reintentos: datos.gov.co a veces responde 503/429 o se demora; se espera y se repite."""
    for k in range(intentos):
        try:
            r = requests.get(BASE_URL.format(dataset), params=params, timeout=120)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            espera = 5 * 2 ** k                      # 5, 10, 20, 40, 80, 160 s
            print(f"    {dataset}: {e}; reintento {k + 1}/{intentos} en {espera} s")
            time.sleep(espera)
    raise SystemExit(f"{dataset}: el servidor no respondió tras {intentos} intentos. "
                     "Vuelva a correr el script: retoma desde el último lote guardado.")


def por_lotes(nombre: str, ids: list[str], consulta, columnas: list[str], tam: int = 50) -> pd.DataFrame:
    """Recorre 'ids' en lotes de 'tam'; guarda cada lote en datos/lotes_<nombre>/ para que,
    si algo falla, al volver a correr retome donde quedó."""
    carpeta = DATOS / f"lotes_{nombre}"
    carpeta.mkdir(exist_ok=True)
    total = -(-len(ids) // tam)
    for j, i in enumerate(range(0, len(ids), tam), start=1):
        archivo = carpeta / f"{j:04d}.csv"
        if archivo.exists():
            continue
        consulta(ids[i:i + tam]).to_csv(archivo, index=False, encoding="utf-8-sig")
        print(f"  {nombre}: lote {j} de {total}")
    trozos = [pd.read_csv(f, encoding="utf-8-sig", dtype=str) for f in sorted(carpeta.glob("*.csv"))
              if f.stat().st_size > 5]
    trozos = [t for t in trozos if not t.empty]
    return pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame(columns=columnas)


def descargar(dataset: str, select: str, where: str, order: str) -> pd.DataFrame:
    """Descarga TODAS las filas que cumplen 'where', paginando (el kit original se quedaba en 20 000)."""
    trozos, offset = [], 0
    while True:
        params = {"$select": select, "$where": where, "$order": order,
                  "$limit": PAGINA, "$offset": offset}
        lote = pedir(dataset, params)
        if not lote:
            break
        trozos.append(pd.DataFrame(lote))
        offset += len(lote)
        print(f"  {dataset}: {offset:,} filas")
        if len(lote) < PAGINA:
            break
    return pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame()


def con_cache(nombre: str, funcion, columnas: list[str]) -> pd.DataFrame:
    """Si el CSV ya existe lee SOLO las columnas necesarias; si no, descarga y guarda."""
    archivo = DATOS / nombre
    if archivo.exists():
        print(f"Leyendo copia local {archivo.name}")
        return pd.read_csv(archivo, encoding="utf-8-sig", dtype=str, usecols=columnas)
    df = funcion()
    df.to_csv(archivo, index=False, encoding="utf-8-sig")
    print(f"Guardado {archivo.name}: {len(df):,} filas")
    return df


# %% Paso 1: procesos (p6dx-8zbt) adjudicados por subasta inversa en Bogotá
COLS_PROC = ("id_del_proceso,id_del_portafolio,entidad,fecha_de_publicacion_del,precio_base,"
             "valor_total_adjudicacion,proveedores_unicos_con,respuestas_al_procedimiento,"
             "codigo_principal_de_categoria,estado_resumen")
procesos = con_cache("m1_procesos.csv", lambda: descargar(
    "p6dx-8zbt",
    select=COLS_PROC,
    where=(f"modalidad_de_contratacion = '{MODALIDAD}' "
           f"AND departamento_entidad = '{DEPTO}' "
           f"AND fecha_de_publicacion_del >= '{DESDE}T00:00:00' "
           f"AND fecha_de_publicacion_del < '{HASTA}T00:00:00' "
           "AND estado_resumen = 'Adjudicado'"),
    order="id_del_proceso"), COLS_PROC.split(","))
print(f"Procesos descargados: {len(procesos):,}")

# %% Paso 2: contratos (jbjy-vk9h) de esa modalidad en Bogotá
# Solo se piden los contratos de los procesos del paso 1 (filtro por la llave del cruce).
COLS_CONT = "proceso_de_compra,id_contrato,valor_del_contrato,dias_adicionados,estado_contrato,fecha_de_firma"


def contratos_lote(lote: list[str]) -> pd.DataFrame:
    """Contratos de jbjy-vk9h de un lote de procesos (filtro por la llave: rápido)."""
    lista = ",".join(f"'{x}'" for x in lote)
    return descargar("jbjy-vk9h", select=COLS_CONT, where=f"proceso_de_compra in({lista})",
                     order="id_contrato")


ids_portafolio = procesos["id_del_portafolio"].dropna().unique().tolist()
contratos = con_cache("m1_contratos.csv", lambda: por_lotes("contratos", ids_portafolio, contratos_lote, COLS_CONT.split(",")),
                      COLS_CONT.split(","))
print(f"Contratos descargados: {len(contratos):,}")
if contratos.empty:  # diagnóstico: el nombre de Bogotá o de la modalidad puede venir escrito distinto
    raise SystemExit("0 contratos: revise que id_del_portafolio coincida con proceso_de_compra en jbjy-vk9h")

# %% Paso 2b: adiciones en dinero (cb9c-h8sn, SECOP II - Adiciones)
# Esta base sí clasifica cada novedad en la columna 'tipo'. Solo se cuentan las de tipo
# "Adicion en el valor" de NUESTROS contratos, agrupadas por contrato (pocas filas).
def adiciones_lote(lote: list[str]) -> pd.DataFrame:
    lista = ",".join(f"'{x}'" for x in lote)
    return pd.DataFrame(pedir("cb9c-h8sn", {
        "$select": "id_contrato, count(*) as n_adiciones_valor",
        "$where": f"tipo = 'Adicion en el valor' AND id_contrato in({lista})",
        "$group": "id_contrato", "$limit": PAGINA}), columns=["id_contrato", "n_adiciones_valor"])


adiciones = con_cache("m1_adiciones.csv",
                      lambda: por_lotes("adiciones", contratos["id_contrato"].dropna().unique().tolist(), adiciones_lote,
                                    ["id_contrato", "n_adiciones_valor"]),
                      ["id_contrato", "n_adiciones_valor"])
print(f"Contratos con al menos una adición en valor: {len(adiciones):,}")

# %% Paso 3: limpiar y cruzar
for c in ["precio_base", "valor_total_adjudicacion", "proveedores_unicos_con"]:
    procesos[c] = pd.to_numeric(procesos[c], errors="coerce")
procesos = procesos.dropna(subset=["precio_base", "valor_total_adjudicacion", "proveedores_unicos_con"])
procesos = procesos[(procesos["precio_base"] > 1e6) & (procesos["valor_total_adjudicacion"] > 0)
                    & (procesos["proveedores_unicos_con"] >= 1)]
procesos["descuento %"] = 100 * (1 - procesos["valor_total_adjudicacion"] / procesos["precio_base"])
procesos = procesos[(procesos["descuento %"] >= 0) & (procesos["descuento %"] < 90)]  # mismo criterio del kit

contratos["dias_adicionados"] = pd.to_numeric(contratos["dias_adicionados"], errors="coerce").fillna(0)

# Quitar duplicados antes del cruce: llaves repetidas multiplican filas y agotan la memoria.
procesos = procesos.drop_duplicates(subset="id_del_proceso")
contratos = contratos.drop_duplicates(subset="id_contrato")
contratos = contratos[contratos["proceso_de_compra"].isin(procesos["id_del_portafolio"])]

# Un proceso puede tener varios contratos (lotes): unidad de análisis = contrato.
base = procesos.merge(contratos, left_on="id_del_portafolio", right_on="proceso_de_compra", how="inner")
base["prorrogado"] = (base["dias_adicionados"] > 0).astype(int)         # amplió el plazo
base = base.merge(adiciones, on="id_contrato", how="left")
base["n_adiciones_valor"] = pd.to_numeric(base["n_adiciones_valor"], errors="coerce").fillna(0)
base["adicion_valor"] = (base["n_adiciones_valor"] > 0).astype(int)      # adición en dinero (cb9c)
base["oferentes"] = base["proveedores_unicos_con"].clip(upper=6).astype(int)  # 6 = "6+"
base.to_csv(DATOS / "m1_base.csv", index=False, encoding="utf-8-sig")   # insumo del script 02
print(f"Contratos en la base final: {len(base):,} "
      f"(de {len(procesos):,} procesos limpios; los que no cruzan no tienen contrato en jbjy-vk9h)")

# %% Paso 4: tablas resumen
def resumen(df: pd.DataFrame, grupo: str) -> pd.DataFrame:
    g = df.groupby(grupo, observed=True)
    t = g.agg(contratos=("prorrogado", "size"), descuento=("descuento %", "mean"),
              p_pro=("prorrogado", "mean"))
    return t


por_n = resumen(base, "oferentes")
tramos = [0, 2, 5, 10, 20, 90]
base["tramo_desc"] = pd.cut(base["descuento %"], tramos, right=False,
                            labels=["0-2", "2-5", "5-10", "10-20", "20+"])
por_desc = resumen(base, "tramo_desc")
print("\nPor número de oferentes:\n", por_n.round(3))
print("\nPor tramo de descuento (%):\n", por_desc.round(3))

# %% Paso 5: gráfica preliminar (2 paneles: oferentes -> descuento, oferentes -> prórroga)
# Se quitó "alguna modificación" (mezcla terminaciones y trámites: ~70-75 % plano) y el panel por
# tramo de descuento (misma variable ruidosa). Quedan las dos relaciones que sí dicen algo.
AZUL, GRIS = "#2A5FA8", "#6b6b6b"
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6), dpi=200)
etq_n = [str(k) if k < 6 else "6+" for k in por_n.index]

# (a) descuento observado vs. teoría (n-1)/(n+1)
ax[0].bar(etq_n, por_n["descuento"], color=AZUL, width=0.6, label="Observado")
n = np.array(por_n.index, dtype=float)
ax[0].plot(etq_n, 100 * (n - 1) / (n + 1), "o--", color=GRIS, label="Teoría $(n-1)/(n+1)$")
ax[0].set_title("(a) Más oferentes, más descuento", fontsize=9)
ax[0].set_xlabel("Número de oferentes")
ax[0].set_ylabel("Descuento frente a precio base (%)")
ax[0].legend(frameon=False, fontsize=7)

# (b) probabilidad de prórroga vs. número de oferentes, con intervalo de 95 %
ee_pro = np.sqrt(por_n["p_pro"] * (1 - por_n["p_pro"]) / por_n["contratos"])
ax[1].errorbar(etq_n, 100 * por_n["p_pro"], yerr=196 * ee_pro, fmt="s-", color=AZUL, capsize=3)
ax[1].set_title("(b) Más oferentes, más prórrogas", fontsize=9)
ax[1].set_xlabel("Número de oferentes")
ax[1].set_ylabel("% de contratos con días adicionados")
ax[1].set_ylim(bottom=0)

for a in ax:
    for lado in ("top", "right"):
        a.spines[lado].set_visible(False)
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
fig.suptitle("Subastas inversas SECOP II, Bogotá, ene-2023 a sep-2026", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "m1_descuento_y_prorroga.png")
print(f"Figura guardada en {FIG / 'm1_descuento_y_prorroga.png'}")
