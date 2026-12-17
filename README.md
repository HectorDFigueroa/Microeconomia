# Subasta de puntuación para la contratación pública (SECOP II)

**Proyecto final · Microeconomía II (2026-II) · Universidad Nacional de Colombia · Grupo G-5 · M1 Diseño de mecanismos**

Angel Gutierrez · Hector Daniel Figueroa Parra · Juan Miguel Jaramillo Garcia

¿Conviene adjudicar las subastas inversas al menor precio ajustado por riesgo, $b_i(1+\alpha p_i)$, en vez de al menor precio? Usamos las subastas inversas adjudicadas en Bogotá (ene-2023 a sep-2026) para calibrar el modelo y simulamos la regla propuesta.

## Instalación (una vez)

```bash
pip install -r requirements.txt
```

Requiere Python 3.9 o superior. Librerías: `numpy`, `pandas`, `matplotlib`, `requests`.

## Cómo correr

Desde esta carpeta, en este orden (en Positron: *File > Open Folder*):

```bash
python 01_descarga_y_grafica_preliminar.py
python 02_calibracion_y_controles.py
python 03_simulacion_subasta_puntuacion.py
```

| Script | Qué hace | Salidas |
|---|---|---|
| `01_descarga_y_grafica_preliminar.py` | Descarga (o lee de `datos/`) tres bases de SECOP II, filtra subastas inversas adjudicadas de Bogotá, limpia y cruza | `datos/m1_*.csv`, `figuras/m1_descuento_y_prorroga.png` |
| `02_calibracion_y_controles.py` | Procesos adjudicados al presupuesto, calibración del piso de costos $k$, robustez por subperiodo y regresiones con controles de valor, categoría y año | `resultados/02_*.csv`, `figuras/02_calibracion_y_controles.png` |
| `03_simulacion_subasta_puntuacion.py` | Simula la regla actual y la subasta de puntuación para distintos $\alpha$ (semilla fija `20261216`) | `resultados/03_*.csv`, `figuras/03_simulacion_alpha.png` |
| `anexo/anexo_1.py` | Gráfica del descuento teórico d(n) para varios k (Anexo A) | `anexo/figuras/04_anexo_descuento_teorico.png` |
| `anexo/anexo_2.py` | Calibración, calidad de los datos, robustez y verificación de adiciones en la API de SECOP (Anexos B a E; el paso E requiere internet) | `anexo/resultados/*.csv` |

**Base del código.** Partimos de los kits del repositorio del curso ([hhernandezl-eco/Microeconomia_II](https://github.com/hhernandezl-eco/Microeconomia_II)): el script 01 parte de `semana14_mecanismos/03_secop_subasta_inversa.py` y el 03 de `semana14_mecanismos/01_subastas.py`. Lo que cambiamos o agregamos frente al kit está comentado al inicio de cada script. El script 02 y los scripts de `anexo/` son nuevos.

## Datos

Datos abiertos de Colombia Compra Eficiente en [datos.gov.co](https://www.datos.gov.co) (licencia CC BY-SA 4.0):

| Base | ID | Uso |
|---|---|---|
| SECOP II · Procesos de Contratación | [`p6dx-8zbt`](https://www.datos.gov.co/d/p6dx-8zbt) | precio base, valor adjudicado, número de proponentes, categoría |
| SECOP II · Contratos Electrónicos | [`jbjy-vk9h`](https://www.datos.gov.co/d/jbjy-vk9h) | valor del contrato, días adicionados (prórroga) |
| SECOP II · Adiciones | [`cb9c-h8sn`](https://www.datos.gov.co/d/cb9c-h8sn) | novedades de tipo "Adición en el valor" |

Llaves de cruce: `p6dx.id_del_portafolio = jbjy.proceso_de_compra` y `jbjy.id_contrato = cb9c.id_contrato`.

## Reproducibilidad: dos caminos

**A) Rápido, sin internet (recomendado).** El repositorio trae en `datos/` los CSV descargados el 16-dic-2026. El script 01 los lee en vez de descargar. Todo corre en segundos y reproduce exactamente las cifras del documento.

**B) Desde cero.** Borre los CSV de `datos/` (y las carpetas `datos/lotes_*/`, si existen) y corra 01 → 02 → 03. El script 01 descarga las bases por la API SODA, como el kit del curso. Tarda **entre 20 y 40 minutos** porque el servidor público responde lento. Si recibe un error 503, reintenta solo, y si se interrumpe, retoma desde el último lote guardado. Las cifras pueden variar un poco porque SECOP II se actualiza a diario.

## Uso de inteligencia artificial

Se usó Claude (Anthropic) como apoyo para estructurar y depurar el código, y para revisar la redacción. El diseño, las decisiones y la interpretación son del grupo; el detalle está en la declaración de uso de IA del documento.
