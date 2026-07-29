"""Dashboard de TechLogistics S.A.S. — Sistema de Soporte a la Decisión.

Ejecutar con: streamlit run app.py
"""

import pandas as pd
import plotly.express as px
import streamlit as st

import analisis as A
import config
import integracion as I
import limpieza as L

st.set_page_config(page_title="TechLogistics DSS", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------
# PIPELINE (cacheado: solo se recalcula si cambian los CSV)
# --------------------------------------------------------------------------

@st.cache_data(show_spinner="Auditando, limpiando e integrando los datos…")
def ejecutar_pipeline():
    """Corre el pipeline completo una sola vez y cachea el resultado."""
    crudos = L.cargar_todo()
    antes = L.auditar(crudos)
    limpios, bit = L.limpiar(crudos)
    despues = L.auditar(limpios)
    maestra, productos, rep = I.integrar(limpios, bit)
    maestra, productos = I.crear_variables(maestra, productos)
    respuestas = A.responder(maestra, productos, rep)
    return {
        "antes": antes, "despues": despues, "bitacora": bit,
        "maestra": maestra, "productos": productos, "reporte": rep,
        "respuestas": respuestas,
    }


datos = ejecutar_pipeline()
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

f = maestra.copy()
if ciudades:
    f = f[f["Ciudad_Destino"].isin(ciudades)]
if categorias:
    f = f[f["Categoria"].isin(categorias)]
if canales:
    f = f[f["Canal_Venta"].isin(canales)]

st.sidebar.metric("Transacciones filtradas", f"{len(f):,} / {len(maestra):,}")
st.sidebar.divider()
st.sidebar.download_button(
    "⬇ Descargar bitácora de limpieza", datos["bitacora"].df().to_csv(index=False),
    "bitacora_limpieza.csv", "text/csv")
st.sidebar.download_button(
    "⬇ Descargar tabla maestra", maestra.to_csv(index=False),
    "tabla_maestra.csv", "text/csv")

st.title("TechLogistics S.A.S. — Centro de Control Operativo")


# --------------------------------------------------------------------------
# TABS
# --------------------------------------------------------------------------

tab_kpis, tab_calidad, tab_preguntas, tab_ia = st.tabs(
    ["📈 Resumen", "🧹 Calidad de Datos", "❓ Las 5 Preguntas", "🤖 Asesor IA"])

# ---- TAB 1: RESUMEN ----
with tab_kpis:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ingreso facturado", f"US$ {f['Ingreso'].sum():,.0f}")
    c2.metric("Margen (costeable)", f"US$ {f['Margen'].sum():,.0f}")
    tasa_neg = f["Margen_Negativo"].dropna().mean()
    c3.metric("Ventas con margen negativo",
              f"{tasa_neg:.1%}" if pd.notna(tasa_neg) else "—")
    cumple = f["Cumple_Promesa"].dropna().mean()
    c4.metric("Cumplimiento de entrega",
              f"{cumple:.1%}" if pd.notna(cumple) else "—")

    col1, col2 = st.columns(2)
    with col1:
        por_ciudad = f.groupby("Ciudad_Destino", observed=True)["Ingreso"].sum() \
            .sort_values(ascending=False).reset_index()
        st.plotly_chart(px.bar(por_ciudad, x="Ciudad_Destino", y="Ingreso",
                               title="Ingreso por ciudad",
                               color_discrete_sequence=config.COLORES),
                        use_container_width=True)
    with col2:
        rec = f.groupby("Reconocimiento", observed=True)["Ingreso"].sum().reset_index()
        st.plotly_chart(px.pie(rec, names="Reconocimiento", values="Ingreso",
                               title="Estado contable del ingreso",
                               color_discrete_sequence=config.COLORES),
                        use_container_width=True)

    st.subheader("Tabla filtrada")
    st.dataframe(f.head(200), use_container_width=True)

# ---- TAB 2: CALIDAD DE DATOS ----
with tab_calidad:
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
        use_container_width=True)

    st.subheader("Bitácora de decisiones de limpieza")
    st.caption(f"{len(datos['bitacora'])} decisiones registradas · "
              "ningún registro fue eliminado")
    st.dataframe(datos["bitacora"].df(), use_container_width=True)

    st.subheader("Integridad referencial")
    r = datos["reporte"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Ventas huérfanas (SKU fantasma)",
              f"{r['ventas_huerfanas']:,}", f"{r['pct_ventas_huerfanas']:.1%}")
    c2.metric("Ingreso sin control de costo",
              f"US$ {r['ingreso_huerfano']:,.0f}", f"{r['pct_ingreso_riesgo']:.1%}")
    c3.metric("Veredicto SKU fantasma", r["fantasmas"]["veredicto"])

# ---- TAB 3: LAS 5 PREGUNTAS ----
with tab_preguntas:
    n = st.radio("Pregunta", [1, 2, 3, 4, 5], horizontal=True,
                 format_func=lambda i: f"P{i}")
    q = datos["respuestas"][n]

    st.header(f"P{n}. {q['titulo']}")
    st.caption(q["pregunta"])

    cols = st.columns(len(q["kpis"]))
    for col, (k, v) in zip(cols, q["kpis"].items()):
        col.metric(k, v)

    st.info(f"**Hallazgo:** {q['hallazgo']}")
    if q.get("advertencia"):
        st.warning(f"**Salvedad metodológica:** {q['advertencia']}")

    st.subheader("Evidencia estadística")
    st.dataframe(A.tabla_pruebas(q["pruebas"]), use_container_width=True)

    for titulo, tabla in q["tablas"].items():
        st.subheader(titulo)
        st.dataframe(tabla, use_container_width=True)

    st.subheader("Interpretación")
    st.write(q["interpretacion"])
    st.subheader("Impacto económico")
    st.write(q["impacto"])
    st.subheader("Recomendaciones")
    for i, rec in enumerate(q["recomendaciones"], 1):
        st.write(f"{i}. {rec}")
    st.success(f"**Conclusión ejecutiva:** {q['conclusion']}")

# ---- TAB 4: ASESOR IA ----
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
