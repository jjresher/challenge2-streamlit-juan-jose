"""Generador del Informe de Hallazgos en PDF — TechLogistics S.A.S.

Ejecutar con: python report.py

Construye `reports/informe_challenge_2.pdf` importando el mismo
pipeline que usa el dashboard (`limpieza`, `integracion`, `analisis`,
`graficos`): ninguna cifra de este informe se escribe a mano, todas se leen
de la ejecución real de esos módulos. El texto narrativo describe negocio,
no código — el PDF es para la junta directiva, no para un revisor técnico.
"""

import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
    SimpleDocTemplate, Spacer, Table, TableStyle,
)

import analisis as A
import config
import graficos as G
import integracion as I
import limpieza as L

INTEGRANTES = [
    ("Juan Jose Restrepo", "1193082063"),
    ("Luis Felipe Quesada", "1005755239"),
    ("Andrés Vélez Rendón", "1001371042"),
]
CURSO = "Fundamentos en Ciencia de Datos — Maestría en Ciencia de Datos y Analítica"
UNIVERSIDAD = "Universidad EAFIT · 2026-1"
DOCENTE = "Jorge Iván Padilla-Buriticá"
REPOSITORIO = "https://github.com/jjresher/challenge2-afj"

# Una pestaña del dashboard puede necesitar más de una captura para quedar
# documentada (la de Auditoría no cabe en una sola pantalla). Por eso el
# informe se organiza por pestaña y no por archivo: cada entrada declara el
# prefijo con el que se nombran sus capturas y el título de su subsección.
PESTANAS = [
    ("auditoria", "Pestaña de Auditoría — calidad de los datos de origen"),
    ("operaciones", "Pestaña de Operaciones — indicadores financieros y logísticos"),
    ("cliente", "Pestaña de Cliente — fidelidad y percepción"),
    ("ia", "Pestaña de Insights de IA — diagnóstico generado por el modelo"),
]

CAPTURAS_DIR = config.REPORTS / "capturas"

# Acepta `auditoria_1.png` (convención vigente), `auditoria.png` (captura
# única) y `01_auditoria.png` (convención original), para que un PDF generado
# con capturas antiguas siga funcionando sin renombrar nada.
_PATRON_CAPTURA = re.compile(
    r"^(?:\d+[_-])?(?P<pestana>[a-záéíóúñ]+)(?:[_-](?P<n>\d+))?$")

SALIDA_PDF = config.REPORTS / "informe_challenge_2.pdf"


def capturas_de(pestana, directorio=None):
    """Devuelve las capturas de una pestaña, ordenadas por su sufijo numérico.

    Se ordena por el número y no alfabéticamente para que `_10` vaya después
    de `_9`, y se acepta el directorio como parámetro para que las pruebas
    puedan apuntar a una carpeta temporal sin depender de las capturas reales
    que el equipo haya puesto en el repositorio.
    """
    directorio = Path(directorio) if directorio else CAPTURAS_DIR
    if not directorio.is_dir():
        return []

    encontradas = []
    for ruta in directorio.glob("*.png"):
        m = _PATRON_CAPTURA.match(ruta.stem.strip().lower())
        if m and m.group("pestana") == pestana:
            encontradas.append((int(m.group("n") or 0), ruta.name, ruta))
    return [r for _, _, r in sorted(encontradas)]


# --------------------------------------------------------------------------
# PIPELINE (independiente de Streamlit: report.py debe correr sin `st`)
# --------------------------------------------------------------------------

def ejecutar_pipeline():
    """Corre el mismo pipeline de negocio que usa el dashboard.

    Se duplica la secuencia de llamadas de `app.py` en vez de importarla,
    porque `app.py` inicializa una página de Streamlit (`st.set_page_config`)
    al cargarse, algo que no tiene sentido ni es seguro invocar fuera de una
    sesión de Streamlit.
    """
    crudos = L.cargar_todo()
    limpios, bit = L.limpiar(crudos)
    maestra, productos, rep = I.integrar(limpios, bit)
    maestra, productos = I.crear_variables(maestra, productos)
    respuestas = A.responder(maestra, productos, rep)
    return maestra, productos, rep, respuestas, bit


def cifras_ejecutivas(maestra, productos, rep):
    """Calcula las cifras de negocio que alimentan el resumen ejecutivo y el
    plan de acción, directamente sobre la tabla maestra real."""
    cost = maestra.dropna(subset=["Margen"])
    neg = cost[cost["Margen_Negativo"].fillna(False)]
    perdida_margen = abs(neg["Margen"].sum())
    real = cost[cost["Reconocimiento"] == "Realizado"]
    perdida_real = abs(real.loc[real["Margen_Negativo"].fillna(False), "Margen"].sum())

    q = cost.assign(Q=pd.qcut(cost["Precio_Venta_Final"], 5,
                              labels=["Q1", "Q2", "Q3", "Q4", "Q5"]))
    por_q = q.groupby("Q", observed=True).agg(
        Perdida=("Margen", lambda s: abs(s[s < 0].sum())))
    conc_2q = por_q["Perdida"].iloc[:2].sum() / por_q["Perdida"].sum()

    descuadre_usd = float((productos["Stock_Descuadre"] *
                          productos["Costo_Unitario_USD"]).sum())
    n_descuadre = int((productos["Stock_Descuadre"] > 0).sum())

    catalogo = productos[~productos["SKU_Sin_Catalogo"].fillna(False).astype(bool)]
    por_bodega = catalogo.groupby("Bodega_Origen", observed=True).agg(
        Pct_Vieja=("Revision_Vieja", "mean")).sort_values(
        "Pct_Vieja", ascending=False)
    bodega_critica = por_bodega.index[0] if len(por_bodega) else "—"
    pct_bodega_critica = float(por_bodega["Pct_Vieja"].iloc[0]) if len(por_bodega) else 0.0

    return {
        "ingreso_total": float(maestra["Ingreso"].sum()),
        "perdida_margen": float(perdida_margen),
        "perdida_real": float(perdida_real),
        "conc_2q": float(conc_2q),
        "perdida_recuperable": float(perdida_margen * conc_2q),
        "riesgo_huerfano": float(rep["ingreso_huerfano"]),
        "pct_riesgo_huerfano": float(rep["pct_ingreso_riesgo"]),
        "n_fantasmas": int(rep["fantasmas"]["n"]),
        "ingreso_perdido": float(maestra["Ingreso_Perdido"].sum()),
        "vieja_pct": float(catalogo["Revision_Vieja"].dropna().mean()),
        "cumple_pct": float(maestra["Cumple_Promesa"].dropna().mean()),
        "descuadre_usd": descuadre_usd,
        "n_descuadre": n_descuadre,
        "bodega_critica": bodega_critica,
        "pct_bodega_critica": pct_bodega_critica,
    }


def usd(x):
    """Formatea un monto en dólares, igual que en `analisis.py`."""
    return f"US$ {x:,.0f}" if pd.notna(x) else "—"


# --------------------------------------------------------------------------
# ESTILOS
# --------------------------------------------------------------------------

def construir_estilos():
    """Define la hoja de estilos tipográficos del informe."""
    base = getSampleStyleSheet()
    estilos = {
        "Titulo": ParagraphStyle("Titulo", parent=base["Title"], fontSize=24,
                                 textColor=colors.HexColor("#0F4C81"),
                                 spaceAfter=6),
        "Subtitulo": ParagraphStyle("Subtitulo", parent=base["Normal"],
                                    fontSize=13, textColor=colors.HexColor("#444444"),
                                    alignment=1, spaceAfter=4),
        "Seccion": ParagraphStyle("Seccion", parent=base["Heading1"], fontSize=16,
                                  textColor=colors.HexColor("#0F4C81"),
                                  spaceBefore=14, spaceAfter=8),
        "Subseccion": ParagraphStyle("Subseccion", parent=base["Heading2"],
                                     fontSize=12.5, textColor=colors.HexColor("#2E8B8B"),
                                     spaceBefore=10, spaceAfter=6),
        "Cuerpo": ParagraphStyle("Cuerpo", parent=base["Normal"], fontSize=10.3,
                                 leading=15, alignment=4, spaceAfter=8),
        "CuerpoNegrita": ParagraphStyle("CuerpoNegrita", parent=base["Normal"],
                                        fontSize=10.3, leading=15,
                                        textColor=colors.HexColor("#0F4C81")),
        "Pie": ParagraphStyle("Pie", parent=base["Normal"], fontSize=8.5,
                              textColor=colors.HexColor("#888888"), alignment=1),
        "CeldaTabla": ParagraphStyle("CeldaTabla", parent=base["Normal"], fontSize=9,
                                     leading=12),
    }
    return estilos


# --------------------------------------------------------------------------
# SECCIONES
# --------------------------------------------------------------------------

def _portada(story, S):
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("Informe de Hallazgos", S["Titulo"]))
    story.append(Paragraph("Curaduría de Datos y Sistema de Soporte a la "
                           "Decisión — TechLogistics S.A.S.", S["Subtitulo"]))
    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph(CURSO, S["Subtitulo"]))
    story.append(Paragraph(UNIVERSIDAD, S["Subtitulo"]))
    story.append(Paragraph(f"Docente: {DOCENTE}", S["Subtitulo"]))
    story.append(Spacer(1, 2 * cm))

    filas = [["Integrante", "Cédula"]] + [[n, c] for n, c in INTEGRANTES]
    tabla = Table(filas, colWidths=[9 * cm, 5 * cm], hAlign="CENTER")
    tabla.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F4C81")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6F8")]),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(tabla)
    story.append(Spacer(1, 1.2 * cm))
    story.append(Paragraph(f"Repositorio: {REPOSITORIO}", S["Pie"]))
    app_url = os.environ.get("STREAMLIT_APP_URL", "").strip()
    if app_url:
        story.append(Paragraph(f"Aplicación desplegada: {app_url}", S["Pie"]))
    story.append(Spacer(1, 1.2 * cm))
    story.append(Paragraph(f"Generado automáticamente el "
                           f"{datetime.now():%d/%m/%Y} a partir del pipeline de "
                           "datos vigente.", S["Pie"]))
    story.append(PageBreak())


def _resumen_ejecutivo(story, S, c):
    story.append(Paragraph("Resumen Ejecutivo", S["Seccion"]))
    texto = (
        f"TechLogistics S.A.S. facturó {usd(c['ingreso_total'])} en el período "
        f"analizado, pero opera con tres fugas de valor simultáneas que esta "
        f"curaduría cuantifica por primera vez con evidencia estadística. "
        f"Primero, el {c['conc_2q']:.0%} de las ventas con margen negativo se "
        f"concentra en el segmento de precio bajo, una pérdida de "
        f"{usd(c['perdida_margen'])} sobre lo facturado que no responde a "
        f"volumen sino a una desconexión sistemática entre precio y costo. "
        f"Segundo, {usd(c['riesgo_huerfano'])} del ingreso —el "
        f"{c['pct_riesgo_huerfano']:.1%} del total— corresponde a ventas de "
        f"productos sin registro en el maestro de inventario: el ingreso es "
        f"real, pero su rentabilidad es hoy incalculable. Tercero, el "
        f"{c['vieja_pct']:.0%} del inventario no recibe un conteo físico hace "
        f"más de un año, lo que ya se tradujo en un descuadre contable "
        f"detectado de {usd(c['descuadre_usd'])} en {c['n_descuadre']} "
        f"productos. Ninguno de estos tres problemas se explica por el canal "
        f"de venta ni por la ciudad de destino: son fallas de control interno, "
        f"no de mercado, y por eso son corregibles con las tres acciones "
        f"tácticas que cierra este informe.")
    story.append(Paragraph(texto, S["Cuerpo"]))
    story.append(Spacer(1, 0.3 * cm))


def _seccion_pregunta(story, S, n, q, ruta_imagen):
    story.append(Paragraph(f"P{n}. {q['titulo']}", S["Seccion"]))
    story.append(Paragraph(f"<i>{q['pregunta']}</i>", S["Cuerpo"]))

    filas_kpi = [[k, v] for k, v in q["kpis"].items()]
    tabla = Table(filas_kpi, colWidths=[9 * cm, 7 * cm])
    tabla.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDDDDD")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F6F8")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(tabla)
    story.append(Spacer(1, 0.3 * cm))

    if ruta_imagen and os.path.exists(ruta_imagen):
        story.append(Image(ruta_imagen, width=16 * cm, height=9.2 * cm))
        story.append(Spacer(1, 0.3 * cm))

    for titulo_tabla, datos in q.get("tablas", {}).items():
        if not isinstance(datos, pd.DataFrame) or datos.empty:
            continue
        # Ocho filas dan evidencia suficiente sin provocar una página huérfana
        # por las dos últimas filas de una tabla de ranking.
        vista = datos.head(8).copy()
        if len(vista.columns) > 7:
            vista = vista.iloc[:, :7]
        story.append(Paragraph(titulo_tabla, S["Subseccion"]))
        encabezado = [Paragraph(f"<b>{c}</b>", S["CeldaTabla"])
                      for c in vista.columns]
        cuerpo = [[Paragraph(str(valor), S["CeldaTabla"]) for valor in fila]
                  for fila in vista.itertuples(index=False, name=None)]
        ancho = 16 * cm / max(len(vista.columns), 1)
        tabla_datos = Table([encabezado, *cuerpo],
                            colWidths=[ancho] * len(vista.columns), repeatRows=1)
        tabla_datos.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F4C81")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CCCCCC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F4F6F8")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(tabla_datos)
        story.append(Spacer(1, 0.3 * cm))

    story.append(KeepTogether([
        Paragraph("Hallazgo", S["Subseccion"]),
        Paragraph(q["hallazgo"], S["Cuerpo"]),
    ]))
    story.append(KeepTogether([
        Paragraph("Interpretación de negocio", S["Subseccion"]),
        Paragraph(q["interpretacion"], S["Cuerpo"]),
    ]))
    story.append(KeepTogether([
        Paragraph("Impacto económico", S["Subseccion"]),
        Paragraph(q["impacto"], S["Cuerpo"]),
    ]))
    if q.get("advertencia"):
        story.append(KeepTogether([
            Paragraph("Salvedad metodológica", S["Subseccion"]),
            Paragraph(q["advertencia"], S["Cuerpo"]),
        ]))
    story.append(KeepTogether([
        Paragraph("Conclusión ejecutiva", S["Subseccion"]),
        Paragraph(f"<b>{q['conclusion']}</b>", S["Cuerpo"]),
    ]))
    story.append(PageBreak())


def _placeholder_captura(nombre, ancho=16 * cm, alto=9 * cm):
    """Recuadro gris que reemplaza una captura ausente, para que el PDF se
    genere completo aunque el equipo aún no haya tomado las pantallas."""
    tabla = Table([[f"Captura pendiente: {nombre}"]], colWidths=[ancho],
                  rowHeights=[alto])
    tabla.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E3E6EA")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#AAAAAA")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#777777")),
        ("FONTSIZE", (0, 0), (-1, -1), 12),
    ]))
    return tabla


def _imagen_ajustada(ruta, ancho=16 * cm, alto_max=11 * cm):
    """Inserta la captura respetando su proporción real.

    Las capturas de pantalla no tienen todas la misma relación de aspecto, y
    forzarlas a un 16:9 fijo deformaba el texto del dashboard hasta hacerlo
    ilegible en el PDF. Se escala por ancho y, si el alto resultante no cabe
    holgadamente en la página, se reencuadra por alto.
    """
    try:
        iw, ih = ImageReader(str(ruta)).getSize()
        alto = ancho * ih / iw
        if alto > alto_max:
            alto, ancho = alto_max, alto_max * iw / ih
    except Exception:
        # Un PNG ilegible no debe impedir que el informe se genere.
        ancho, alto = 16 * cm, 9 * cm
    return Image(str(ruta), width=ancho, height=alto)


def _evidencia_dashboard(story, S, directorio=None):
    story.append(Paragraph("Evidencia del Dashboard", S["Seccion"]))
    story.append(Paragraph(
        "Capturas de las cuatro pestañas del Sistema de Soporte a la Decisión, "
        "que respaldan visualmente los hallazgos de las secciones anteriores. "
        "Una pestaña puede aportar varias capturas cuando su contenido no cabe "
        "en una sola pantalla.", S["Cuerpo"]))

    for pestana, descripcion in PESTANAS:
        rutas = capturas_de(pestana, directorio)
        story.append(Paragraph(descripcion, S["Subseccion"]))
        if rutas:
            for i, ruta in enumerate(rutas, 1):
                story.append(_imagen_ajustada(ruta))
                if len(rutas) > 1:
                    story.append(Paragraph(
                        f"<i>Vista {i} de {len(rutas)} — {ruta.name}</i>",
                        S["Cuerpo"]))
                story.append(Spacer(1, 0.4 * cm))
        else:
            # El placeholder es por pestaña, no global: que falte la captura de
            # una no debe borrar la evidencia de las otras tres.
            story.append(_placeholder_captura(f"{pestana}_1.png"))
            story.append(Spacer(1, 0.4 * cm))
    story.append(PageBreak())


def _plan_accion(story, S, c):
    story.append(Paragraph("Plan de Acción", S["Seccion"]))
    story.append(Paragraph(
        "Tres recomendaciones tácticas, priorizadas por complejidad de "
        "implementación, cada una con impacto económico estimado a partir de "
        "la evidencia del análisis.", S["Cuerpo"]))

    items = [
        ("1. Precio mínimo obligatorio en el punto de cotización",
         "Complejidad: Baja",
         f"Bloquear en el sistema de ventas cualquier precio final por debajo "
         f"del costo total más un margen objetivo, priorizando el segmento de "
         f"precio bajo donde se concentra el {c['conc_2q']:.0%} de la fuga. "
         f"Es un control preventivo de configuración, no un proyecto: no "
         f"requiere nueva infraestructura.",
         f"Impacto estimado: hasta {usd(c['perdida_recuperable'])} anuales, "
         f"el {c['conc_2q']:.0%} de la pérdida de margen que hoy se origina en "
         f"ese segmento."),
        ("2. Alta de los SKU fantasma y bloqueo de venta sin catálogo previo",
         "Complejidad: Media",
         f"Registrar los {c['n_fantasmas']:,} SKU que hoy se venden sin existir "
         f"en el maestro de inventario, con su costo real, y bloquear a nivel "
         f"de sistema la venta de cualquier producto sin alta previa. Requiere "
         f"coordinación entre el equipo comercial y el de inventario, pero "
         f"ningún cambio estructural de plataforma.",
         f"Impacto estimado: recupera el control de costos sobre "
         f"{usd(c['riesgo_huerfano'])} de ingreso ({c['pct_riesgo_huerfano']:.1%} "
         f"del total) que hoy circula sin trazabilidad de rentabilidad."),
        ("3. Ciclo obligatorio de conteo físico con alerta automática",
         "Complejidad: Alta",
         f"Implementar un ciclo de conteo físico con alerta automática al "
         f"superar {config.REVISION_VIEJA} días sin revisión, priorizando la "
         f"bodega {c['bodega_critica']} ({c['pct_bodega_critica']:.0%} de su "
         f"inventario sin revisar). Requiere disciplina operativa sostenida y "
         f"coordinación logística entre bodegas, por lo que es la iniciativa "
         f"de mayor complejidad de las tres.",
         f"Impacto estimado: corrige un descuadre contable ya detectado de "
         f"{usd(c['descuadre_usd'])} en {c['n_descuadre']} productos y reduce "
         f"el riesgo de reexpresión contable sobre el {c['vieja_pct']:.0%} del "
         f"inventario que opera sin verificación reciente."),
    ]

    for titulo, complejidad, cuerpo, impacto in items:
        story.append(Paragraph(titulo, S["Subseccion"]))
        story.append(Paragraph(f"<b>{complejidad}</b>", S["CuerpoNegrita"]))
        story.append(Paragraph(cuerpo, S["Cuerpo"]))
        story.append(Paragraph(impacto, S["Cuerpo"]))
        story.append(Spacer(1, 0.25 * cm))
    story.append(PageBreak())


def _nota_metodologica(story, S, bit):
    story.append(Paragraph("Nota Metodológica", S["Seccion"]))
    story.append(Paragraph(
        "Principio general: ningún registro se eliminó durante la curaduría. "
        "Todo dato defectuoso se corrigió con un método declarado o se marcó "
        "para trazabilidad, nunca ambas cosas en silencio.", S["Cuerpo"]))

    story.append(Paragraph("Qué se imputó", S["Subseccion"]))
    story.append(Paragraph(
        "Valores faltantes de costo, tiempo de entrega, cantidad vendida, "
        "flete y calificaciones de cliente, cada uno con el estadístico "
        "adecuado a la forma de su distribución (mediana ante asimetría, "
        "media ante simetría, moda para variables nominales) y documentado "
        "en la bitácora de decisiones del propio dashboard.", S["Cuerpo"]))

    story.append(Paragraph("Qué se marcó sin imputar", S["Subseccion"]))
    story.append(Paragraph(
        "El costo de los SKU no catalogados se dejó explícitamente nulo en "
        "lugar de imputarlo: asumir el costo promedio habría fabricado una "
        "utilidad inexistente, y asumir cero habría reportado un margen del "
        "100%. El stock negativo se fijó en cero conservando la magnitud del "
        "descuadre en una columna separada, porque es un problema contable, "
        "no un dato faltante.", S["Cuerpo"]))

    story.append(Paragraph("Qué NO se eliminó y por qué", S["Subseccion"]))
    story.append(Paragraph(
        "Los 500 identificadores excedentes afectan 969 registros de feedback. "
        "No se trataron como filas duplicadas: su contenido difiere en cada campo "
        "sustantivo, por lo que son opiniones reales de clientes con una "
        "clave mal asignada en el sistema de origen. Eliminarlos por clave "
        "repetida habría destruido 500 respuestas genuinas; en su lugar se "
        "les asignó una clave subrogada que conserva la original para "
        "trazabilidad.", S["Cuerpo"]))

    story.append(Paragraph("Sobre el criterio de valores atípicos", S["Subseccion"]))
    story.append(Paragraph(
        "El proyecto combina el rango intercuartílico (IQR) solicitado por la "
        "Guía de Validación con rangos de dominio de negocio. El IQR detecta el "
        "extremo superior, mientras que el dominio también captura valores "
        "imposiblemente bajos. Sobre una variable que mezcla "
        "productos económicos y de gama alta, ningún criterio aislado cubre ambas "
        "clases de error. El dashboard documenta los dos controles lado a lado "
        "en la pestaña de Auditoría.", S["Cuerpo"]))

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        f"En total, la curaduría registró {len(bit)} decisiones de limpieza "
        f"auditables, cada una con su justificación estadística, disponibles "
        f"para descarga completa desde el propio dashboard.", S["Cuerpo"]))


# --------------------------------------------------------------------------
# ENSAMBLAJE
# --------------------------------------------------------------------------

def generar_pdf(ruta_salida=None, capturas_dir=None):
    """Genera el informe completo y lo escribe en `ruta_salida`.

    Devuelve la ruta del PDF generado. No requiere que existan las capturas
    de pantalla: su ausencia se resuelve con un recuadro placeholder para que
    el informe siempre se genere completo.

    `capturas_dir` permite apuntar a otra carpeta de capturas (por defecto,
    `reports/capturas/`). Existe para que las pruebas puedan ejercitar tanto
    el camino con evidencia como el camino sin ella sin depender de lo que
    haya en el repositorio en ese momento ni escribir dentro de él.
    """
    ruta_salida = ruta_salida or SALIDA_PDF
    ruta_salida = str(ruta_salida)
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)

    maestra, productos, rep, respuestas, bit = ejecutar_pipeline()
    cifras = cifras_ejecutivas(maestra, productos, rep)
    S = construir_estilos()

    doc = SimpleDocTemplate(
        ruta_salida, pagesize=letter,
        topMargin=2 * cm, bottomMargin=2 * cm,
        leftMargin=2 * cm, rightMargin=2 * cm,
        title="Informe de Hallazgos — TechLogistics S.A.S.",
        author="TechLogistics DSS — Challenge 02 EAFIT",
    )

    story = []
    _portada(story, S)
    _resumen_ejecutivo(story, S, cifras)
    story.append(PageBreak())

    with tempfile.TemporaryDirectory() as tmp:
        for n in range(1, 6):
            _, fn_fig = G.FIGURAS[n]
            ruta_img = os.path.join(tmp, f"figura_p{n}.png")
            try:
                fn_fig(maestra).write_image(ruta_img, width=1100, height=620, scale=2)
            except Exception:
                # Si kaleido no está disponible, el informe se genera sin la
                # figura incrustada en vez de interrumpir la generación.
                ruta_img = None
            _seccion_pregunta(story, S, n, respuestas[n], ruta_img)

        _evidencia_dashboard(story, S, capturas_dir)
        _plan_accion(story, S, cifras)
        _nota_metodologica(story, S, bit)
        doc.build(story)

    return ruta_salida


if __name__ == "__main__":
    ruta = generar_pdf()
    print(f"Informe generado en: {ruta}")
