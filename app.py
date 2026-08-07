"""Dashboard de TechLogistics S.A.S. — Sistema de Soporte a la Decisión.

Ejecutar con: streamlit run app.py
"""

import pandas as pd
import plotly.express as px
import streamlit as st

import analisis as A
import config
import graficos as G
import integracion as I
import limpieza as L

st.set_page_config(page_title="TechLogistics DSS", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------
# PIPELINE (cacheado: solo se recalcula si cambian los CSV o se refresca)
# --------------------------------------------------------------------------

@st.cache_data(show_spinner="Auditando, limpiando e integrando los datos…")
def ejecutar_pipeline():
    """Corre el pipeline completo una sola vez y cachea el resultado.

    Incluye, además de las fases de negocio, los insumos que solo consume la
    pestaña de Auditoría (nulidad por columna, comparación IQR vs. dominio,
    registros marcados): calcularlos aquí evita recalcular el pipeline crudo
    dentro de la UI cada vez que se abre esa pestaña.
    """
    crudos = L.cargar_todo()
    antes = L.auditar(crudos)
    limpios, bit = L.limpiar(crudos)
    despues = L.auditar(limpios)
    maestra, productos, rep = I.integrar(limpios, bit)
    maestra, productos = I.crear_variables(maestra, productos)
    respuestas = A.responder(maestra, productos, rep)

    nulidad = {n: {"Antes": L.tabla_nulidad(crudos[n]),
                   "Después": L.tabla_nulidad(limpios[n])} for n in crudos}
    iqr_costo = L.comparar_iqr_vs_dominio(
        crudos["inventario"]["Costo_Unitario_USD"],
        config.RANGOS["inventario"]["Costo_Unitario_USD"])
    duplicados_feedback_afectados = int(
        crudos["feedback"]["Feedback_ID"].duplicated(keep=False).sum())
    duplicados_feedback_excedentes = int(
        crudos["feedback"]["Feedback_ID"].duplicated().sum())
    outliers = L.resumen_outliers_dominio(crudos)
    marcadas = I.filas_marcadas(maestra)

    return {
        "antes": antes, "despues": despues, "bitacora": bit,
        "maestra": maestra, "productos": productos, "reporte": rep,
        "respuestas": respuestas, "nulidad": nulidad, "iqr_costo": iqr_costo,
        "duplicados_feedback_afectados": duplicados_feedback_afectados,
        "duplicados_feedback_excedentes": duplicados_feedback_excedentes,
        "outliers": outliers, "marcadas": marcadas,
    }


# El pipeline es la única dependencia dura del dashboard: si la carga o el
# parseo de los CSV falla, no hay nada que renderizar. Se atrapa aquí —en el
# punto de llamada y no dentro de la función cacheada— para que el mensaje se
# vuelva a dibujar en cada rerun en vez de quedar congelado en la caché.
try:
    datos = ejecutar_pipeline()
except (FileNotFoundError, ValueError, KeyError) as e:
    st.error(f"**No se pudieron cargar los datos de origen.**\n\n{e}")
    st.caption("Verifique que los tres CSV originales estén en la carpeta "
               "`data/` con los nombres declarados en `config.ARCHIVOS`.")
    st.stop()
except Exception as e:  # noqa: BLE001 — el traceback crudo no le sirve al usuario
    st.error(f"**El pipeline de datos falló durante el procesamiento.**\n\n"
             f"`{type(e).__name__}: {e}`")
    st.caption("Es un error inesperado del pipeline, no de los archivos de "
               "entrada. Revise el detalle en la consola de ejecución.")
    st.exception(e)
    st.stop()

maestra = datos["maestra"]

# --------------------------------------------------------------------------
# SIDEBAR — FILTROS DINÁMICOS
# --------------------------------------------------------------------------

st.sidebar.title("📊 TechLogistics DSS")
st.sidebar.caption("Sistema de Soporte a la Decisión · Challenge 02 · EAFIT")
st.sidebar.divider()

ciudades = st.sidebar.multiselect(
    "Ciudad de destino", sorted(maestra["Ciudad_Destino"].dropna().unique()))
categorias = st.sidebar.multiselect(
    "Categoría de producto", sorted(maestra["Categoria"].dropna().unique()))
canales = st.sidebar.multiselect(
    "Canal de venta", sorted(maestra["Canal_Venta"].dropna().unique()))
bodegas = st.sidebar.multiselect(
    "Bodega de origen", sorted(maestra["Bodega_Origen"].dropna().unique()))

fecha_min, fecha_max = maestra["Fecha_Venta"].min(), maestra["Fecha_Venta"].max()
rango_fechas = None
if pd.notna(fecha_min) and pd.notna(fecha_max):
    rango_fechas = st.sidebar.date_input(
        "Rango de fecha de venta", value=(fecha_min.date(), fecha_max.date()),
        min_value=fecha_min.date(), max_value=fecha_max.date())

st.sidebar.divider()
if st.sidebar.button("🔄 Refrescar Análisis", width="stretch"):
    st.cache_data.clear()
    st.rerun()

f = maestra.copy()
if ciudades:
    f = f[f["Ciudad_Destino"].isin(ciudades)]
if categorias:
    f = f[f["Categoria"].isin(categorias)]
if canales:
    f = f[f["Canal_Venta"].isin(canales)]
if bodegas:
    f = f[f["Bodega_Origen"].isin(bodegas)]
if isinstance(rango_fechas, (tuple, list)) and len(rango_fechas) == 2:
    ini, fin = pd.Timestamp(rango_fechas[0]), pd.Timestamp(rango_fechas[1])
    f = f[f["Fecha_Venta"].between(ini, fin)]

# Las respuestas, pruebas y tablas deben usar exactamente el mismo universo que
# las figuras. La vista de producto conserva los SKU sin ventas que pertenecen
# a las categorías/bodegas seleccionadas y recalcula su rotación con ``f``.
productos_f = datos["productos"].copy()
if categorias:
    productos_f = productos_f[productos_f["Categoria"].isin(categorias)]
if bodegas:
    productos_f = productos_f[productos_f["Bodega_Origen"].isin(bodegas)]
productos_f = I.actualizar_productos_filtrados(productos_f, f)
respuestas_f = A.responder(f, productos_f, datos["reporte"])

st.sidebar.divider()
st.sidebar.metric("Transacciones filtradas", f"{len(f):,} / {len(maestra):,}")
st.sidebar.divider()
st.sidebar.download_button(
    "⬇ Descargar bitácora de limpieza", datos["bitacora"].df().to_csv(index=False),
    "bitacora_limpieza.csv", "text/csv", width="stretch")
st.sidebar.download_button(
    "⬇ Descargar tabla maestra", maestra.to_csv(index=False),
    "tabla_maestra.csv", "text/csv", width="stretch")

st.title("TechLogistics S.A.S. — Centro de Control Operativo")


# --------------------------------------------------------------------------
# HELPER COMPARTIDO — RENDER DE UNA PREGUNTA (usado en Operaciones y Cliente)
# --------------------------------------------------------------------------

def _render_pregunta(q, n, subset):
    """Dibuja el bloque completo de una pregunta: KPIs, figura, pruebas y texto.

    Se centraliza aquí porque Operaciones y Cliente reutilizan exactamente el
    mismo layout sobre preguntas distintas; duplicarlo por pestaña arriesgaba
    que una corrección se aplicara en una sola copia.
    """
    st.header(f"P{n}. {q['titulo']}")
    st.caption(q["pregunta"])
    if subset.empty:
        st.info("Ningún registro coincide con los filtros; no se muestran KPIs ni "
                "conclusiones globales fuera de contexto.")
        return

    cols = st.columns(len(q["kpis"]))
    for col, (k, v) in zip(cols, q["kpis"].items()):
        col.metric(k, v)

    st.info(f"**Hallazgo:** {q['hallazgo']}")
    if q.get("advertencia"):
        st.warning(f"**Salvedad metodológica:** {q['advertencia']}")

    st.subheader("Evidencia visual")
    if n == 2:
        metrica = st.radio(
            "Métrica del mapa de calor", ["Tiempo_Entrega_Real", "NPS"],
            horizontal=True, key=f"metrica_p2_{n}",
            format_func=lambda x: "Tiempo de entrega" if x == "Tiempo_Entrega_Real"
            else "NPS")
        fig = G.grafico_p2_crisis_logistica(subset, metrica=metrica)
    else:
        _, fn_fig = G.FIGURAS[n]
        fig = fn_fig(subset)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Evidencia estadística")
    st.dataframe(A.tabla_pruebas(q["pruebas"]), width="stretch")

    for titulo, tabla in q["tablas"].items():
        st.subheader(titulo)
        st.dataframe(tabla, width="stretch")

    st.subheader("Interpretación")
    st.write(q["interpretacion"])
    st.subheader("Impacto económico")
    st.write(q["impacto"])
    st.subheader("Recomendaciones")
    for i, rec in enumerate(q["recomendaciones"], 1):
        st.write(f"{i}. {rec}")
    st.success(f"**Conclusión ejecutiva:** {q['conclusion']}")


# --------------------------------------------------------------------------
# TABS
# --------------------------------------------------------------------------

tab_auditoria, tab_operaciones, tab_cliente, tab_ia = st.tabs(
    ["🔍 Auditoría", "⚙️ Operaciones", "🤝 Cliente", "🤖 Insights de IA"])

# ---- TAB 1: AUDITORÍA / TRANSPARENCIA ----
with tab_auditoria:
    st.header("🔍 Auditoría y Transparencia de los Datos")
    st.caption(
        "Estas cifras describen la totalidad de los tres datasets de origen, no el "
        "subconjunto filtrado en el panel lateral: la calidad de los datos es una "
        "propiedad del pipeline, no de la vista actual.")

    st.subheader("Health Score — antes y después de la limpieza")
    filas = []
    for n in datos["antes"]:
        a, d = datos["antes"][n][0], datos["despues"][n][0]
        filas.append({"Dataset": n.capitalize(), "Antes": a, "Después": d,
                      "Mejora": round(d - a, 2)})
    comp = pd.DataFrame(filas)
    c1, c2, c3 = st.columns(3)
    for col, row in zip((c1, c2, c3), comp.itertuples()):
        col.metric(row.Dataset, f"{row.Después:.1f}", f"{row.Mejora:+.1f}")

    st.plotly_chart(
        px.bar(comp.melt(id_vars="Dataset", value_vars=["Antes", "Después"]),
              x="Dataset", y="value", color="variable", barmode="group",
              title="Health Score antes vs. después",
              color_discrete_sequence=config.COLORES),
        width="stretch")

    st.subheader("Detalle por dimensión del Health Score")
    st.caption(
        "Completitud, Validez, Unicidad, Consistencia e Integridad referencial: las "
        "cinco dimensiones que componen el puntaje agregado. Se calculan una sola "
        "vez dentro de `health_score()`; aquí se muestran sin recalcular nada.")
    filas_dim = []
    for n in datos["antes"]:
        for etapa, tup in [("Antes", datos["antes"][n]), ("Después", datos["despues"][n])]:
            for dim, val in tup[1].items():
                filas_dim.append({"Dataset": n.capitalize(), "Dimensión": dim,
                                  "Etapa": etapa, "Valor": val})
    dim_df = pd.DataFrame(filas_dim)
    pivote = dim_df.pivot_table(index=["Dataset", "Dimensión"], columns="Etapa",
                                values="Valor").reset_index()
    st.dataframe(pivote, width="stretch", hide_index=True)

    st.subheader("Bitácora de decisiones de limpieza")
    st.caption(f"{len(datos['bitacora'])} decisiones registradas · "
              "ningún registro fue eliminado")
    st.dataframe(datos["bitacora"].df(), width="stretch")

    st.subheader("Integridad referencial")
    r = datos["reporte"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Ventas huérfanas (SKU fantasma)",
              f"{r['ventas_huerfanas']:,}", f"{r['pct_ventas_huerfanas']:.1%}")
    c2.metric("Ingreso sin control de costo",
              f"US$ {r['ingreso_huerfano']:,.0f}", f"{r['pct_ingreso_riesgo']:.1%}")
    c3.metric("Veredicto SKU fantasma", r["fantasmas"]["veredicto"])

    st.divider()
    st.subheader("Nulidad por columna: antes vs. después")
    dataset_sel = st.selectbox(
        "Dataset", list(datos["nulidad"].keys()), format_func=str.capitalize,
        key="nulidad_sel")
    na = datos["nulidad"][dataset_sel]["Antes"].rename(
        columns={"Nulos": "Nulos (antes)", "% Nulos": "% Nulos (antes)"})
    nd = datos["nulidad"][dataset_sel]["Después"].rename(
        columns={"Nulos": "Nulos (después)", "% Nulos": "% Nulos (después)"})
    tabla_nul = na.merge(nd, on="Columna", how="outer").fillna(0)
    st.dataframe(tabla_nul.sort_values("% Nulos (antes)", ascending=False),
                width="stretch", hide_index=True)

    st.divider()
    st.subheader("Registros duplicados")
    st.warning(
        f"El dataset de feedback contiene **{datos['duplicados_feedback_excedentes']} "
        "identificadores excedentes** y **"
        f"{datos['duplicados_feedback_afectados']} registros afectados** por una "
        "colisión de `Feedback_ID`. **No se eliminaron.** "
        "El contenido difiere en cada campo sustantivo (rating, comentario, NPS): son "
        "opiniones reales de clientes con una clave mal asignada en el sistema de "
        "origen, no la misma fila repetida dos veces. Eliminarlas por clave duplicada "
        "habría destruido esas respuestas; en su lugar se reasignó una clave "
        "subrogada (`FB-000001…`) que conserva el identificador original para "
        "trazabilidad (columna `Feedback_ID_Original` en la tabla maestra).")

    st.divider()
    st.subheader("Magnitud de los valores fuera de dominio (outliers)")
    st.caption(
        "Cada fila muestra el conteo y la magnitud observada antes de limpiar: "
        "mínimo, máximo y distancia máxima frente al dominio permitido.")
    st.dataframe(datos["outliers"], width="stretch", hide_index=True)

    st.divider()
    st.subheader("Filtro IQR vs. rango de dominio — Costo_Unitario_USD")
    iqr = datos["iqr_costo"]
    tabla_iqr = pd.DataFrame([
        {"Criterio": "IQR (Q1 − 1.5·IQR, Q3 + 1.5·IQR)",
         "Cota inferior": iqr["iqr_bajo"], "Cota superior": iqr["iqr_alto"],
         "Registros marcados": iqr["marcados_iqr"]},
        {"Criterio": "Rango de dominio (config.RANGOS)",
         "Cota inferior": iqr["dominio_bajo"], "Cota superior": iqr["dominio_alto"],
         "Registros marcados": iqr["marcados_dominio"]},
    ])
    st.dataframe(tabla_iqr, width="stretch", hide_index=True)
    st.info(
        "**Por qué el proyecto combina IQR y rango de dominio.** El IQR solicitado "
        "por la Guía se aplica al costo para detectar el extremo superior. El rango "
        "de negocio complementa ese control: sus cotas "
        "se ajustan a la forma de la muestra observada, no a lo que un producto "
        "puede costar legítimamente. En este dataset la cota inferior del IQR es "
        f"negativa (US$ {iqr['iqr_bajo']:,.2f}), tan permisiva que no detecta el "
        "valor de US$ 0,05 que el rango de dominio sí marca por estar anclado en "
        "conocimiento del negocio (ningún producto cuesta menos de US$ 1). El "
        "riesgo corre en ambas direcciones: sobre una variable que mezcla "
        "accesorios económicos con equipos de gama alta, el IQR puede marcar como "
        "atípico un producto legítimamente caro, o —como ocurre aquí— dejar pasar "
        "un error real de captura porque la mezcla de categorías infla "
        "artificialmente la dispersión. Usar ambos criterios evita que un error real "
        "pase inadvertido y deja explícita la diferencia entre anomalía estadística "
        "y valor imposible para el negocio.")

    st.divider()
    with st.expander("📋 Ver registros excluidos/corregidos (marcados por la limpieza)"):
        st.caption(
            f"{len(datos['marcadas']):,} de {len(maestra):,} transacciones quedaron "
            "marcadas por al menos una bandera de imputación, descuadre de stock o "
            "SKU sin catálogo. Ninguna fue eliminada del análisis: la marca es para "
            "trazabilidad, no para descarte.")
        cols_marcadas = ["Transaccion_ID", "SKU_ID", "Motivo"] + \
            [c for c in datos["marcadas"].columns if c.endswith("_Imputado")] + \
            ["Stock_Descuadre", "SKU_Sin_Catalogo"]
        cols_marcadas = [c for c in cols_marcadas if c in datos["marcadas"].columns]
        st.dataframe(datos["marcadas"][cols_marcadas].head(500),
                    width="stretch", hide_index=True)

# ---- TAB 2: OPERACIONES ----
with tab_operaciones:
    st.header("⚙️ Operaciones — Financiero, Logística e Inventario")

    st.subheader("Resumen ejecutivo (filtro activo)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ingreso facturado", f"US$ {f['Ingreso'].sum():,.0f}")
    margen_costeable = f["Margen"].dropna()
    c2.metric("Margen (costeable)",
              f"US$ {margen_costeable.sum():,.0f}" if len(margen_costeable) else "—")
    tasa_neg = f["Margen_Negativo"].dropna().mean()
    c3.metric("Ventas con margen negativo",
              f"{tasa_neg:.1%}" if pd.notna(tasa_neg) else "—")
    cumple = f["Cumple_Promesa"].dropna().mean()
    c4.metric("Cumplimiento de entrega",
              f"{cumple:.1%}" if pd.notna(cumple) else "—")

    if f.empty:
        st.info("Ningún registro coincide con la combinación de filtros actual.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            por_ciudad = f.groupby("Ciudad_Destino", observed=True)["Ingreso"].sum() \
                .sort_values(ascending=False).reset_index()
            st.plotly_chart(px.bar(por_ciudad, x="Ciudad_Destino", y="Ingreso",
                                   title="Ingreso por ciudad",
                                   color_discrete_sequence=config.COLORES),
                            width="stretch")
        with col2:
            rec = f.groupby("Reconocimiento", observed=True)["Ingreso"].sum().reset_index()
            st.plotly_chart(px.pie(rec, names="Reconocimiento", values="Ingreso",
                                   title="Estado contable del ingreso",
                                   color_discrete_sequence=config.COLORES),
                            width="stretch")

    st.divider()
    n_op = st.radio("Pregunta operativa", [1, 2, 3, 5], horizontal=True,
                    format_func=lambda i: f"P{i}", key="radio_operaciones")
    _render_pregunta(respuestas_f[n_op], n_op, f)

    st.divider()
    st.subheader("Tabla filtrada")
    st.dataframe(f.head(200), width="stretch")

# ---- TAB 3: CLIENTE ----
with tab_cliente:
    st.header("🤝 Cliente — Fidelidad y Percepción")

    c1, c2, c3 = st.columns(3)
    nps_mean = f["NPS"].dropna().mean()
    c1.metric("NPS promedio", f"{nps_mean:+.1f}" if pd.notna(nps_mean) else "—")
    rating_mean = f["Rating_Producto"].dropna().mean()
    c2.metric("Rating de producto promedio",
              f"{rating_mean:.2f}" if pd.notna(rating_mean) else "—")
    ticket_rate = f["Ticket_Flag"].dropna().mean()
    c3.metric("Tasa de tickets de soporte",
              f"{ticket_rate:.1%}" if pd.notna(ticket_rate) else "—")

    if not f.empty and f["Segmento_NPS"].notna().any():
        seg = f["Segmento_NPS"].value_counts().reset_index()
        seg.columns = ["Segmento", "Transacciones"]
        st.plotly_chart(px.pie(seg, names="Segmento", values="Transacciones",
                               title="Segmentación NPS (Detractor / Pasivo / Promotor)",
                               color_discrete_sequence=config.COLORES),
                        width="stretch")
    else:
        st.info("Sin datos de NPS suficientes para segmentar en el filtro actual.")

    st.divider()
    _render_pregunta(respuestas_f[4], 4, f)

# ---- TAB 4: INSIGHTS DE IA ----
with tab_ia:
    st.subheader("Diagnóstico generado por IA sobre los datos filtrados")
    st.caption(f"{len(f):,} transacciones seleccionadas con los filtros actuales")

    if st.button("🔮 Generar diagnóstico", type="primary"):
        with st.spinner("Consultando al modelo…"):
            from ai_module import generar_diagnostico
            texto = generar_diagnostico(f)
        st.markdown(texto)
    else:
        st.write("Presiona el botón para generar un diagnóstico ejecutivo, "
                "riesgos y recomendaciones sobre la selección actual.")
