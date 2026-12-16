Proyecto final Microeconomía II (2026-II) · Grupo G-5 · M1
Subasta de puntuación para la contratación pública (SECOP II)
Angel Gutierrez · Hector Daniel Figueroa Parra · Juan Miguel Jaramillo Garcia
=====================================================================

INSTALACIÓN (una vez)
    pip install -r librerias.txt        (Python 3.9 o superior)

CÓMO CORRER (por favor cumplir este orden, desde esta carpeta; en Positron: File > Open Folder)
 1. 01_descarga_y_grafica_preliminar.py
      Descarga de datos.gov.co (requiere internet, varios minutos):
        - SECOP II Procesos de Contratación  (p6dx-8zbt)
        - SECOP II Contratos Electrónicos    (jbjy-vk9h)
        - SECOP II Adiciones                 (cb9c-h8sn), solo tipo "Adicion en el valor"
      Filtra subastas inversas adjudicadas de Bogotá (ene-2023 a sep-2026), limpia, cruza
      y guarda datos/m1_procesos.csv, m1_contratos.csv, m1_adiciones.csv y m1_base.csv.
      Figura: figuras/m1_descuento_y_prorroga.png (gráfica preliminar).
 2. 02_calibracion_y_controles.py
      Lee datos/m1_base.csv. Calibra el piso de costos k, cuenta los procesos adjudicados
      al presupuesto, robustez por subperiodo, sobrecosto en dinero y regresiones con
      controles de valor, categoría y año. Resultados en resultados/02_*.csv.
      Figura: figuras/02_calibracion_y_controles.png
 3. 03_simulacion_subasta_puntuacion.py
      No usa datos externos. Simula la regla actual y la subasta de puntuación
      s = b (1 + alpha p). Resultados en resultados/03_*.csv.
      Figura: figuras/03_simulacion_alpha.png

REPRODUCIBILIDAD: DOS CAMINOS
 A) Rápido, sin internet (recomendado): el repositorio trae en datos/ los CSV descargados
    el 16-dic-2026 (m1_procesos.csv, m1_contratos.csv, m1_adiciones.csv, m1_base.csv).
    El script 01 los lee en vez de descargar: todo corre en segundos y reproduce
    exactamente las cifras del documento.
 B) Desde cero: borre los CSV de datos/ (y las carpetas datos/lotes_*/, si existen) y corra
    01 -> 02 -> 03. El 01 descarga las bases de datos.gov.co por la API SODA (como el kit
    del curso). Tarda entre 20 y 40 minutos porque el servidor público responde lento;
    reintenta solo ante errores 503 y, si se interrumpe, al volver a correrlo retoma desde
    el último lote guardado (datos/lotes_*/).
    Las cifras pueden variar un poco porque SECOP II se actualiza a diario.
 - La simulación usa semilla fija (20261216).
