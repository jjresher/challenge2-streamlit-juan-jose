"""Pruebas de lógica de negocio — corren sin levantar Streamlit.

Ejecutar con: python test_logica.py

Verifica, en este orden: (1) que el pipeline sigue produciendo los Health
Score y las formas de tabla esperadas, (2) que las combinaciones de filtros
del sidebar —incluidos los casos borde que en un proyecto anterior del
equipo rompieron una prueba t: 0 filas, 1 fila, un solo grupo— no revientan
nada, (3) que las cinco figuras de `graficos.py` se construyen sobre cada uno
de esos subconjuntos, y (4) que `report.py` genera el PDF con y sin capturas
de pantalla presentes. Imprime un resumen PASS/FAIL y sale con código 1 si
alguna prueba falla, para poder usarse como gate de CI.
"""

import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd

import ai_module
import analisis as A
import graficos as G
import integracion as I
import limpieza as L
import report

# Windows puede iniciar la consola en CP-1252; las etiquetas de las pruebas
# contienen caracteres Unicode y no deben convertir un PASS en un falso FAIL.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", category=FutureWarning)

ESPERADOS_HEALTH = {
    "inventario": (83.64, 100.0),
    "transacciones": (89.2, 95.62),
    "feedback": (86.16, 100.0),
}


def _assert(cond, msg=""):
    """Traduce una condición en una AssertionError legible para `check`."""
    if not cond:
        raise AssertionError(msg)


def _pdf_valido(ruta):
    """Un PDF 'válido' aquí significa: existe, pesa algo y trae la firma %PDF."""
    p = Path(ruta)
    if not p.exists() or p.stat().st_size < 1000:
        return False
    with open(p, "rb") as fh:
        return fh.read(5) == b"%PDF-"


def _construir_combinaciones_filtro(maestra):
    """Reproduce las combinaciones del sidebar, incluidos los casos borde.

    El filtro de "0 filas" se construye contra un valor que no puede existir
    en los datos (en vez de una combinación de ciudad/categoría específica),
    para que la prueba siga siendo válida aunque cambien los CSV de origen.
    """
    combos = {"Sin filtro (dataset completo)": maestra}
    combos["0 filas (filtro imposible)"] = \
        maestra[maestra["Ciudad_Destino"] == "@@CIUDAD_INEXISTENTE@@"]
    combos["1 sola fila"] = maestra.iloc[[0]]

    for col, etiqueta in [("Ciudad_Destino", "ciudad"), ("Categoria", "categoría"),
                          ("Canal_Venta", "canal"), ("Bodega_Origen", "bodega")]:
        valores = maestra[col].dropna().unique()
        if len(valores):
            valor = valores[0]
            combos[f"Un solo grupo — {etiqueta} '{valor}'"] = maestra[maestra[col] == valor]

    fmin = maestra["Fecha_Venta"].min()
    if pd.notna(fmin):
        combos["Rango de fecha acotado (1 semana)"] = maestra[
            maestra["Fecha_Venta"].between(fmin, fmin + pd.Timedelta(7, unit="D"))]

    ciudad0 = maestra["Ciudad_Destino"].dropna().unique()
    categoria0 = maestra["Categoria"].dropna().unique()
    canal0 = maestra["Canal_Venta"].dropna().unique()
    if len(ciudad0) and len(categoria0) and len(canal0):
        combos["Combinación múltiple (ciudad+categoría+canal)"] = maestra[
            (maestra["Ciudad_Destino"] == ciudad0[0]) &
            (maestra["Categoria"] == categoria0[0]) &
            (maestra["Canal_Venta"] == canal0[0])]

    return combos


def main():
    resultados = []

    def check(nombre, fn):
        try:
            fn()
            resultados.append((nombre, True, None))
            print(f"[PASS] {nombre}")
        except Exception as e:  # noqa: BLE001 — se quiere capturar cualquier falla
            resultados.append((nombre, False, f"{type(e).__name__}: {e}"))
            print(f"[FAIL] {nombre} -> {type(e).__name__}: {e}")

    def resumen_y_salir():
        n_ok = sum(1 for _, ok, _ in resultados if ok)
        n_total = len(resultados)
        print()
        print("=" * 72)
        print(f"RESUMEN: {n_ok}/{n_total} pruebas exitosas")
        if n_ok < n_total:
            print("\nFallas:")
            for nombre, ok, err in resultados:
                if not ok:
                    print(f"  - {nombre}: {err}")
            print("=" * 72)
            sys.exit(1)
        print("=" * 72)
        sys.exit(0)

    print("=" * 72)
    print("PRUEBAS DE LÓGICA — TechLogistics DSS (sin Streamlit)")
    print("=" * 72)

    # ----------------------------------------------------------------------
    # 1. PIPELINE Y HEALTH SCORES
    # ----------------------------------------------------------------------
    try:
        crudos = L.cargar_todo()
        antes = L.auditar(crudos)
        limpios, bit = L.limpiar(crudos)
        despues = L.auditar(limpios)
        maestra, productos, rep = I.integrar(limpios, bit)
        maestra, productos = I.crear_variables(maestra, productos)
        respuestas = A.responder(maestra, productos, rep)
        resultados.append(("Pipeline completo ejecuta sin excepciones", True, None))
        print("[PASS] Pipeline completo ejecuta sin excepciones")
    except Exception as e:
        resultados.append(("Pipeline completo ejecuta sin excepciones", False,
                           f"{type(e).__name__}: {e}"))
        print(f"[FAIL] Pipeline completo -> {type(e).__name__}: {e}")
        resumen_y_salir()
        return  # inalcanzable: resumen_y_salir() ya termina el proceso

    check("Shape de la tabla maestra es (10000, 52)",
          lambda: _assert(maestra.shape == (10000, 52), f"obtenido {maestra.shape}"))
    check("Shape de productos es (2980, 23)",
          lambda: _assert(productos.shape == (2980, 23), f"obtenido {productos.shape}"))

    for n, (esp_a, esp_d) in ESPERADOS_HEALTH.items():
        check(f"Health Score '{n}' antes ≈ {esp_a}",
              lambda n=n, esp_a=esp_a: _assert(
                  abs(antes[n][0] - esp_a) < 0.5, f"obtenido {antes[n][0]}"))
        check(f"Health Score '{n}' después ≈ {esp_d}",
              lambda n=n, esp_d=esp_d: _assert(
                  abs(despues[n][0] - esp_d) < 0.5, f"obtenido {despues[n][0]}"))

    check("Bitácora registra al menos 26 decisiones",
          lambda: _assert(len(bit) >= 26, f"len={len(bit)}"))
    check("Control de fechas futuras queda registrado aunque n=0",
          lambda: _assert(
              (bit.df()["Problema"] == "Control de fechas futuras").sum() == 2,
              "no se registraron los 2 controles esperados (inventario y transacciones)"))
    check("Health Score penaliza las 500 colisiones excedentes de Feedback_ID",
          lambda: _assert(antes["feedback"][1]["Unicidad"] < 100,
                          str(antes["feedback"][1])))
    check("Duplicados de feedback distingue 500 excedentes y 969 afectados",
          lambda: _assert(
              crudos["feedback"]["Feedback_ID"].duplicated().sum() == 500 and
              crudos["feedback"]["Feedback_ID"].duplicated(keep=False).sum() == 969))
    check("Outliers reportan conteo y magnitud",
          lambda: _assert(
              {"Mínimo observado", "Máximo observado", "Exceso máximo"}.issubset(
                  L.resumen_outliers_dominio(crudos).columns)))

    def _fecha_futura_se_anula():
        alterados = {k: v.copy() for k, v in crudos.items()}
        alterados["transacciones"].loc[0, "Fecha_Venta"] = "31/12/2099"
        alterados["inventario"].loc[0, "Ultima_Revision"] = "2099-12-31"
        corregidos, bit_futuro = L.limpiar(alterados)
        _assert(pd.isna(corregidos["transacciones"].loc[0, "Fecha_Venta"]))
        _assert(pd.isna(corregidos["inventario"].loc[0, "Ultima_Revision"]))
        _assert(bit_futuro.df().loc[
            bit_futuro.df()["Problema"] == "Control de fechas futuras", "Filas"
        ].sum() == 2)

    check("Fechas futuras reales se anulan y quedan registradas",
          _fecha_futura_se_anula)
    check("Las 5 preguntas responden sin excepción",
          lambda: _assert(set(respuestas.keys()) == {1, 2, 3, 4, 5}, str(respuestas.keys())))

    # ----------------------------------------------------------------------
    # 2 y 3. FILTROS DEL SIDEBAR (con casos borde) + LAS 5 FIGURAS SOBRE CADA UNO
    # ----------------------------------------------------------------------
    combos = _construir_combinaciones_filtro(maestra)

    for etiqueta, subset in combos.items():
        check(f"Filtro '{etiqueta}' produce un DataFrame válido (n={len(subset)})",
              lambda subset=subset: _assert(isinstance(subset, pd.DataFrame)))

        for n_preg, (titulo, fn_fig) in G.FIGURAS.items():
            check(f"  Gráfico P{n_preg} ({titulo}) sobre '{etiqueta}'",
                  lambda subset=subset, fn_fig=fn_fig: fn_fig(subset))

        def _respuestas_filtradas(subset=subset):
            prod_f = I.actualizar_productos_filtrados(productos, subset)
            resp_f = A.responder(subset, prod_f, rep)
            _assert(set(resp_f) == {1, 2, 3, 4, 5})
            esperado = int(subset["Margen"].notna().sum())
            obtenido = int(resp_f[1]["kpis"]["Transacciones costeables"].replace(",", ""))
            _assert(obtenido == esperado, f"P1 usa {obtenido}; filtro contiene {esperado}")

        check(f"  Respuestas P1-P5 respetan el filtro '{etiqueta}'",
              _respuestas_filtradas)

    sin_clave = [maestra, maestra[maestra["Categoria"] == "No Catalogado"],
                 maestra.iloc[0:0]]
    for etiqueta, subset in zip(["global", "sin catálogo", "vacío"], sin_clave):
        check(f"IA de respaldo tolera filtro {etiqueta}",
              lambda subset=subset: _assert(
                  isinstance(ai_module._respaldo(subset), str)))

    # ----------------------------------------------------------------------
    # 4. report.py CON Y SIN CAPTURAS
    # ----------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # Ambos casos usan carpetas de capturas temporales en vez de
        # reports/capturas/. Antes leían y escribían la carpeta real, de modo
        # que el resultado de la suite dependía de si el equipo ya había
        # tomado las capturas: en cuanto aparecieron las reales, el caso "sin
        # evidencia" dejó de poder ejercitarse. La prueba debe verificar el
        # comportamiento del generador, no el estado del repositorio.
        def _sin_capturas():
            vacio = tmp_dir / "capturas_vacias"
            vacio.mkdir(exist_ok=True)
            _assert(not list(vacio.glob("*.png")),
                    "el directorio de control debía estar vacío de PNG")
            salida = tmp_dir / "sin_capturas.pdf"
            report.generar_pdf(ruta_salida=salida, capturas_dir=vacio)
            _assert(_pdf_valido(salida), f"PDF inválido o vacío en {salida}")

        check("report.py genera el PDF con las 4 capturas ausentes (placeholders)",
              _sin_capturas)

        def _con_capturas():
            import plotly.graph_objects as go
            con = tmp_dir / "capturas_llenas"
            con.mkdir(exist_ok=True)
            # Dos capturas para la primera pestaña y una para el resto: así se
            # ejercita también el caso de varias imágenes bajo un mismo prefijo.
            nombres = [f"{p}_1.png" for p, _ in report.PESTANAS]
            nombres.append(f"{report.PESTANAS[0][0]}_2.png")
            for nombre in nombres:
                fig = go.Figure()
                fig.add_annotation(text=f"dummy {nombre}", x=0.5, y=0.5,
                                   showarrow=False)
                fig.write_image(str(con / nombre), width=400, height=250)

            halladas = sum(len(report.capturas_de(p, con))
                           for p, _ in report.PESTANAS)
            _assert(halladas == len(nombres),
                    f"capturas_de() localizó {halladas} de {len(nombres)} imágenes")

            salida = tmp_dir / "con_capturas.pdf"
            report.generar_pdf(ruta_salida=salida, capturas_dir=con)
            _assert(_pdf_valido(salida), f"PDF inválido o vacío en {salida}")

        check("report.py genera el PDF con las 4 capturas presentes", _con_capturas)

    resumen_y_salir()


if __name__ == "__main__":
    main()
