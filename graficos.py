"""Evidencia visual de las cinco preguntas de negocio.

Módulo independiente de Streamlit y de `app.py` a propósito: `report.py`
necesita las mismas figuras para el PDF y no debe arrastrar una sesión de
dashboard para generarlas. Cada función recibe el subconjunto ya filtrado
(la maestra `f` del sidebar) y se degrada con un aviso legible en vez de
lanzar una excepción cuando el filtro deja el subconjunto vacío o reducido a
un solo grupo — un dashboard que revienta por una combinación de filtros
agresiva es peor que uno que admite no tener evidencia suficiente.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config


def _figura_vacia(mensaje):
    """Reemplazo visual cuando el subconjunto filtrado no permite graficar."""
    fig = go.Figure()
    fig.add_annotation(text=mensaje, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=15, color="#666666"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=380, plot_bgcolor="white")
    return fig


# --------------------------------------------------------------------------
# P1 — FUGA DE CAPITAL
# --------------------------------------------------------------------------

def grafico_p1_fuga_capital(m):
    """Dispersión precio vs. costo con diagonal de equilibrio, por canal.

    Un punto bajo la diagonal es una venta con margen negativo. Colorear por
    canal permite ver a simple vista si la fuga se concentra en Online o si
    está distribuida entre todos los canales — la propia pregunta gerencial.
    """
    d = m.dropna(subset=["Precio_Venta_Final", "Costo_Unitario_USD"])
    if d.empty:
        return _figura_vacia("Sin transacciones costeables en la selección actual.")

    fig = px.scatter(
        d, x="Costo_Unitario_USD", y="Precio_Venta_Final", color="Canal_Venta",
        opacity=0.45, color_discrete_sequence=config.COLORES,
        labels={"Costo_Unitario_USD": "Costo unitario (USD)",
               "Precio_Venta_Final": "Precio de venta (USD)",
               "Canal_Venta": "Canal"},
        title="P1 · Precio de venta vs. costo unitario")

    lim = float(max(d["Costo_Unitario_USD"].max(), d["Precio_Venta_Final"].max()))
    fig.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim,
                 line=dict(color="#333333", dash="dash", width=1.5))
    fig.add_annotation(x=lim * 0.78, y=lim * 0.92, showarrow=False,
                       text="Equilibrio (precio = costo)", font=dict(size=11))
    fig.update_layout(height=440)
    return fig


# --------------------------------------------------------------------------
# P2 — CRISIS LOGÍSTICA
# --------------------------------------------------------------------------

def grafico_p2_crisis_logistica(m, metrica="Tiempo_Entrega_Real"):
    """Mapa de calor Bodega x Ciudad sobre tiempo de entrega (o NPS).

    Localiza visualmente la ruta problemática sin necesitar que la
    correlación agregada sea significativa: el problema de P2 es operativo
    (brecha de entrega por ruta), no estadístico (NPS no reacciona a nada).
    """
    d = m.dropna(subset=["Bodega_Origen", "Ciudad_Destino", metrica])
    if d.empty:
        return _figura_vacia("Sin observaciones suficientes para el mapa de calor.")

    piv = d.pivot_table(index="Bodega_Origen", columns="Ciudad_Destino",
                        values=metrica, aggfunc="mean")
    if piv.empty:
        return _figura_vacia("La combinación de filtros no deja bodegas y "
                             "ciudades suficientes para cruzar.")

    escala = "RdYlGn_r" if metrica == "Tiempo_Entrega_Real" else "RdYlGn"
    etiqueta = ("Días de entrega" if metrica == "Tiempo_Entrega_Real"
               else "NPS (-100 a 100)")
    fig = px.imshow(
        piv.round(1), text_auto=True, color_continuous_scale=escala,
        aspect="auto", labels=dict(x="Ciudad destino", y="Bodega origen",
                                    color=etiqueta),
        title=f"P2 · Mapa de calor Bodega x Ciudad — {etiqueta}")
    fig.update_layout(height=440)
    return fig


# --------------------------------------------------------------------------
# P3 — VENTA INVISIBLE
# --------------------------------------------------------------------------

def grafico_p3_venta_invisible(m):
    """Barras de ingreso total, catalogado y huérfano (sin SKU en el maestro)."""
    if m.empty or "Ingreso" not in m:
        return _figura_vacia("Sin transacciones en la selección actual.")

    sc = m["SKU_Sin_Catalogo"].fillna(False).astype(bool)
    total, huerfano = m["Ingreso"].sum(), m.loc[sc, "Ingreso"].sum()
    resumen = pd.DataFrame({
        "Segmento": ["Ingreso total", "Catalogado", "No catalogado (riesgo)"],
        "Ingreso": [total, total - huerfano, huerfano],
    })
    fig = px.bar(
        resumen, x="Segmento", y="Ingreso", color="Segmento", text_auto=".2s",
        color_discrete_sequence=[config.COLORES[0], config.COLORES[1],
                                 config.COLORES[3]],
        title="P3 · Ingreso catalogado vs. ingreso sin control de inventario")
    fig.update_layout(height=440, showlegend=False, yaxis_title="Ingreso (USD)")
    return fig


# --------------------------------------------------------------------------
# P4 — DIAGNÓSTICO DE FIDELIDAD
# --------------------------------------------------------------------------

def grafico_p4_fidelidad(m):
    """Dispersión stock vs. NPS por SKU, coloreada por categoría, tamaño = ingreso.

    Grano de SKU (no de transacción): promedia stock y NPS observado por
    producto para que el tamaño de la burbuja represente el ingreso que ese
    producto generó, la métrica que decide si vale la pena intervenirlo.
    """
    d = m.dropna(subset=["Stock_Actual", "NPS", "Categoria"])
    if d.empty:
        return _figura_vacia("Sin observaciones de stock y NPS simultáneas.")

    agg = d.groupby(["SKU_ID", "Categoria"], observed=True).agg(
        Stock=("Stock_Actual", "mean"), NPS=("NPS", "mean"),
        Ingreso=("Ingreso", "sum")).reset_index()
    agg = agg[agg["Ingreso"] > 0]
    if agg.empty:
        return _figura_vacia("Ningún SKU de la selección registra ingreso "
                             "positivo para dimensionar la burbuja.")

    fig = px.scatter(
        agg, x="Stock", y="NPS", color="Categoria", size="Ingreso",
        size_max=45, opacity=0.65, color_discrete_sequence=config.COLORES,
        labels={"Stock": "Stock promedio (unidades)", "NPS": "NPS (-100 a 100)"},
        title="P4 · Stock vs. NPS por producto (tamaño = ingreso)")
    fig.update_layout(height=460)
    return fig


# --------------------------------------------------------------------------
# P5 — RIESGO OPERATIVO
# --------------------------------------------------------------------------

def grafico_p5_riesgo_operativo(m):
    """Dispersión antigüedad de revisión vs. tasa de tickets, con tendencia.

    Se agrupa en deciles de antigüedad porque el ticket es una bandera 0/1
    por transacción: graficar la tasa por grupo (no el binario crudo) es lo
    que hace visible —o refuta visualmente— la relación que la pregunta
    presupone. La tendencia se ajusta con mínimos cuadrados (sin depender de
    `statsmodels`) sobre esos puntos agregados.
    """
    d = m.dropna(subset=["Antiguedad_Revision", "Ticket_Flag"])
    if d.empty:
        return _figura_vacia("Sin observaciones de antigüedad de revisión y "
                             "tickets simultáneas.")

    n_valores = d["Antiguedad_Revision"].nunique()
    if n_valores < 2:
        agg = d.groupby("Antiguedad_Revision", as_index=False).agg(
            Tasa_Ticket=("Ticket_Flag", "mean"), n=("Ticket_Flag", "size"))
    else:
        bins = min(10, n_valores)
        grupo = pd.qcut(d["Antiguedad_Revision"], bins, duplicates="drop")
        agg = d.groupby(grupo, observed=True).agg(
            Antiguedad_Revision=("Antiguedad_Revision", "mean"),
            Tasa_Ticket=("Ticket_Flag", "mean"),
            n=("Ticket_Flag", "size")).reset_index(drop=True)

    fig = px.scatter(
        agg, x="Antiguedad_Revision", y="Tasa_Ticket", size="n", size_max=35,
        color_discrete_sequence=[config.COLORES[2]],
        labels={"Antiguedad_Revision": "Antigüedad de revisión (días)",
               "Tasa_Ticket": "Tasa de tickets de soporte"},
        title="P5 · Antigüedad de revisión vs. tasa de tickets (agrupado)")
    fig.update_traces(marker=dict(color=config.COLORES[2]))

    if len(agg) >= 2 and agg["Antiguedad_Revision"].nunique() >= 2:
        coef = np.polyfit(agg["Antiguedad_Revision"], agg["Tasa_Ticket"], 1)
        xs = np.linspace(agg["Antiguedad_Revision"].min(),
                         agg["Antiguedad_Revision"].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=np.polyval(coef, xs), mode="lines",
                                 name="Tendencia (mínimos cuadrados)",
                                 line=dict(color="#333333", dash="dash")))
    fig.update_layout(height=440)
    return fig


FIGURAS = {
    1: ("P1 — Fuga de capital", grafico_p1_fuga_capital),
    2: ("P2 — Crisis logística", grafico_p2_crisis_logistica),
    3: ("P3 — Venta invisible", grafico_p3_venta_invisible),
    4: ("P4 — Diagnóstico de fidelidad", grafico_p4_fidelidad),
    5: ("P5 — Riesgo operativo", grafico_p5_riesgo_operativo),
}
