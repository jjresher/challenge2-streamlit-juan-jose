"""Fase 2 — Integración de los tres sistemas y variables derivadas.

Resuelve las dos decisiones que determinan si las cifras financieras del informe
son correctas: el fan-out del feedback y el tratamiento de los SKU fantasma.
"""

import numpy as np
import pandas as pd

import config


# --------------------------------------------------------------------------
# AGREGACIÓN DEL FEEDBACK
# --------------------------------------------------------------------------

def agregar_feedback(fbk):
    """Colapsa el feedback a una fila por transacción.

    767 transacciones tienen más de una opinión. Unir directamente replicaría
    esas ventas una vez por opinión y **el ingreso total quedaría inflado**.
    Se agrega antes de unir: promedio para NPS y ratings (mediciones repetidas
    del mismo fenómeno), máximo para el ticket (uno basta para marcar incidencia)
    y moda para las nominales.
    """
    fbk = fbk.copy()
    fbk["Ticket_Flag"] = (fbk["Ticket_Soporte_Abierto"] == "Sí").astype(int)
    return fbk.groupby("Transaccion_ID", as_index=False).agg(
        N_Feedbacks=("Transaccion_ID", "size"),
        NPS=("Satisfaccion_NPS", "mean"),
        Rating_Producto=("Rating_Producto", "mean"),
        Rating_Logistica=("Rating_Logistica", "mean"),
        Edad_Cliente=("Edad_Cliente", "first"),
        Ticket_Flag=("Ticket_Flag", "max"),
    )


# --------------------------------------------------------------------------
# SKU FANTASMA
# --------------------------------------------------------------------------

def analizar_fantasmas(inv, trx):
    """Decide si los SKUs no catalogados son errores de digitación o productos nuevos.

    La prueba compara rangos numéricos: un error de captura produce
    identificadores dispersos dentro del rango existente; un lote de productos
    nuevos produce un bloque contiguo por encima del máximo catalogado.
    """
    en_inv = set(inv["SKU_ID"].dropna())
    fantasmas = sorted(set(trx["SKU_ID"].dropna()) - en_inv)
    if not fantasmas:
        return {"n": 0, "veredicto": "Sin SKUs fantasma"}

    def numero(skus):
        return pd.to_numeric(pd.Series(skus).str.extract(r"(\d+)$")[0])

    n_inv, n_fan = numero(sorted(en_inv)), numero(fantasmas)
    solapamiento = ((n_fan >= n_inv.min()) & (n_fan <= n_inv.max())).mean()
    nuevos = solapamiento < 0.05

    return {
        "n": len(fantasmas),
        "skus": fantasmas,
        "rango_inventario": (int(n_inv.min()), int(n_inv.max())),
        "rango_fantasma": (int(n_fan.min()), int(n_fan.max())),
        "solapamiento": float(solapamiento),
        "veredicto": "Productos nuevos no catalogados" if nuevos
                     else "Errores de digitación probables",
        "razon": (
            f"Los {len(fantasmas)} SKUs no catalogados ocupan el rango "
            f"{int(n_fan.min())}–{int(n_fan.max())}, por encima del máximo "
            f"catalogado ({int(n_inv.max())}), con {solapamiento:.1%} de "
            f"solapamiento. Un error de digitación produciría identificadores "
            f"dispersos dentro del rango existente, no un bloque contiguo por "
            f"encima del techo."
        ) if nuevos else (
            f"El {solapamiento:.1%} cae dentro del rango existente, patrón "
            f"compatible con error de captura."
        ),
    }


# --------------------------------------------------------------------------
# INTEGRACIÓN
# --------------------------------------------------------------------------

def integrar(limpios, bit=None):
    """Construye la Sola Fuente de Verdad: una fila por venta.

    Devuelve la tabla maestra (grano de transacción), la vista de producto
    (grano de SKU, que preserva los productos sin ninguna venta) y el
    diagnóstico de integridad referencial.
    """
    inv, trx, fbk = (limpios[k].copy() for k in
                     ("inventario", "transacciones", "feedback"))

    fantasmas = analizar_fantasmas(inv, trx)
    ingreso = trx["Cantidad_Vendida"] * trx["Precio_Venta_Final"]
    huerfanas = ~trx["SKU_ID"].isin(set(inv["SKU_ID"]))

    reporte = {
        "skus_inventario": inv["SKU_ID"].nunique(),
        "skus_vendidos": trx["SKU_ID"].nunique(),
        "skus_fantasma": fantasmas["n"],
        "ventas_huerfanas": int(huerfanas.sum()),
        "pct_ventas_huerfanas": float(huerfanas.mean()),
        "productos_sin_ventas": len(set(inv["SKU_ID"]) - set(trx["SKU_ID"])),
        "cobertura_feedback": fbk["Transaccion_ID"].nunique() / len(trx),
        "opiniones_multiples": int((fbk.groupby("Transaccion_ID").size() > 1).sum()),
        "ingreso_total": float(ingreso.sum()),
        "ingreso_huerfano": float(ingreso[huerfanas].sum()),
        "fantasmas": fantasmas,
    }
    reporte["pct_ingreso_riesgo"] = (
        reporte["ingreso_huerfano"] / reporte["ingreso_total"])

    # Los SKU fantasma se incorporan al maestro SIN costo. La decisión es
    # deliberada: imputar el costo promedio fabricaría una utilidad inexistente
    # sobre 13 M USD, y asumir cero reportaría un margen del 100 %. Dejarlo nulo
    # hace que el ingreso sea medible y el margen explícitamente desconocido,
    # que es la situación real y lo que la Pregunta 3 debe cuantificar.
    if fantasmas["n"]:
        extra = pd.DataFrame({"SKU_ID": fantasmas["skus"]})
        extra["Categoria"] = "No Catalogado"
        extra["Bodega_Origen"] = "No Catalogado"
        extra["SKU_Sin_Catalogo"] = True
        inv = pd.concat([inv, extra], ignore_index=True)
    inv["SKU_Sin_Catalogo"] = inv["SKU_Sin_Catalogo"].astype("boolean").fillna(False) \
        if "SKU_Sin_Catalogo" in inv else False

    if bit is not None:
        bit.add("integración", "SKU_ID",
                f"{fantasmas['n']} SKUs vendidos sin registro en el maestro",
                "Incorporación como 'No Catalogado' con costo deliberadamente nulo",
                fantasmas["n"],
                fantasmas["razon"] + " Se conservan las ventas porque el ingreso "
                "fue percibido; el costo se deja nulo para que el margen resulte "
                "desconocido en lugar de falso.")
        bit.add("integración", "Transaccion_ID",
                f"{reporte['opiniones_multiples']} transacciones con opiniones múltiples",
                f"Agregación previa del feedback: {len(fbk)} → "
                f"{fbk['Transaccion_ID'].nunique()} filas",
                len(fbk) - fbk["Transaccion_ID"].nunique(),
                "Unir directamente replicaría cada venta una vez por opinión e "
                "inflaría el ingreso total.")

    # Merge en dos pasos, ambos validados: la tabla debe seguir teniendo una
    # fila por venta. Si crece, hubo fan-out y las cifras estarían infladas.
    maestra = trx.merge(inv, on="SKU_ID", how="left", validate="many_to_one")
    maestra = maestra.merge(agregar_feedback(fbk), on="Transaccion_ID",
                            how="left", validate="many_to_one")
    if len(maestra) != len(trx):
        raise ValueError(f"Fan-out detectado: {len(trx)} → {len(maestra)} filas.")

    # Vista de producto: preserva los SKUs que nunca se vendieron, que
    # desaparecen del grano de transacción y son capital sin retorno.
    ventas = trx.assign(_ing=ingreso).groupby("SKU_ID", as_index=False).agg(
        N_Ventas=("Transaccion_ID", "count"),
        Unidades=("Cantidad_Vendida", "sum"),
        Ingreso=("_ing", "sum"),
    )
    productos = inv.merge(ventas, on="SKU_ID", how="left")
    productos[["N_Ventas", "Unidades", "Ingreso"]] = \
        productos[["N_Ventas", "Unidades", "Ingreso"]].fillna(0)
    productos["Sin_Ventas"] = productos["N_Ventas"] == 0

    return maestra, productos, reporte


# --------------------------------------------------------------------------
# VARIABLES DERIVADAS
# --------------------------------------------------------------------------

def crear_variables(maestra, productos):
    """Construye las variables de negocio sobre las que se responden las preguntas.

    Regla transversal: **el nulo se propaga, no se rellena**. Si el costo es
    desconocido, el margen es desconocido. Ninguna variable convierte ese nulo
    en cero.
    """
    m = maestra.copy()

    # --- Financiero ---
    m["Ingreso"] = m["Cantidad_Vendida"] * m["Precio_Venta_Final"]
    m["Costo_Total"] = (m["Cantidad_Vendida"] * m["Costo_Unitario_USD"]
                        + m["Costo_Envio"].fillna(0))
    m["Margen"] = m["Ingreso"] - m["Costo_Total"]
    m["Margen_Pct"] = m["Margen"] / m["Ingreso"].where(m["Ingreso"] > 0)
    m["Margen_Negativo"] = (m["Margen"] < 0).astype("boolean").mask(m["Margen"].isna())

    # --- Reconocimiento contable del ingreso ---
    # Una venta facturada no es ingreso realizado: una devolución es una
    # reversión y un envío perdido es costo consumido sin contraprestación.
    m["Reconocimiento"] = m["Estado_Envio"].map(config.RECONOCIMIENTO) \
                                           .fillna("Sin Confirmar")
    m["Ingreso_Realizado"] = m["Ingreso"].where(m["Reconocimiento"] == "Realizado", 0)
    m["Ingreso_Perdido"] = m["Ingreso"].where(
        m["Reconocimiento"].isin(["Perdido", "Reversado"]), 0)

    # --- Logístico ---
    m["Brecha_Entrega"] = m["Tiempo_Entrega_Real"] - m["Lead_Time_Dias"]
    m["Cumple_Promesa"] = (m["Brecha_Entrega"] <= config.TOLERANCIA_ENTREGA) \
        .astype("boolean").mask(m["Brecha_Entrega"].isna())

    # --- Cliente ---
    # El NPS llega en [-100, 100] y se reescala a 0-10 para aplicar el criterio
    # canónico de Reichheld (detractor ≤6, pasivo 7-8, promotor ≥9).
    m["NPS_0_10"] = (m["NPS"] + 100) / 20
    m["Segmento_NPS"] = pd.cut(m["NPS_0_10"], [-np.inf, 6, 8, np.inf],
                               labels=["Detractor", "Pasivo", "Promotor"])
    m["Edad_Rango"] = pd.cut(m["Edad_Cliente"], [17, 24, 34, 44, 54, 64, 100],
                             labels=["18-24", "25-34", "35-44", "45-54",
                                     "55-64", "65+"])

    # --- Inventario ---
    m["Antiguedad_Revision"] = (pd.Timestamp(config.CORTE)
                                - m["Ultima_Revision"]).dt.days
    m["Revision_Vieja"] = (m["Antiguedad_Revision"] > config.REVISION_VIEJA) \
        .astype("boolean").mask(m["Antiguedad_Revision"].isna())

    p = productos.copy()
    p["Cobertura"] = p["Stock_Actual"] / p["Punto_Reorden"].where(
        p["Punto_Reorden"] > 0)
    p["Rotacion"] = p["Unidades"] / p["Stock_Actual"].where(p["Stock_Actual"] > 0)
    p["Capital_Inmovilizado"] = p["Stock_Actual"] * p["Costo_Unitario_USD"]
    p["Antiguedad_Revision"] = (pd.Timestamp(config.CORTE)
                                - p["Ultima_Revision"]).dt.days
    p["Revision_Vieja"] = (p["Antiguedad_Revision"] > config.REVISION_VIEJA) \
        .astype("boolean").mask(p["Antiguedad_Revision"].isna())

    # Umbral de sobrestock derivado de la distribución observada, no de una
    # constante: la cobertura mediana de este maestro supera cinco veces el
    # punto de reorden, de modo que un umbral fijo de tres marcaría a la mayoría
    # del catálogo. Un indicador que señala al 57 % de la población no discrimina.
    umbral = p["Cobertura"].quantile(0.75)
    p["Estado_Stock"] = np.select(
        [p["Stock_Actual"].isna(), p["Stock_Actual"] <= 0,
         p["Stock_Actual"] < p["Punto_Reorden"], p["Cobertura"] > umbral],
        ["Sin Información", "Agotado", "Bajo Reorden", "Sobrestock"],
        default="Normal")
    p.attrs["umbral_sobrestock"] = round(float(umbral), 2)

    m = m.merge(p[["SKU_ID", "Estado_Stock", "Cobertura", "Rotacion"]],
                on="SKU_ID", how="left")

    # --- Riesgo compuesto ---
    # Suma ponderada de cuatro señales. Los nulos cuentan como ausencia de
    # riesgo, de modo que el índice subestima donde falta información.
    m["Score_Riesgo"] = (
        m["Margen_Negativo"].fillna(False).astype(float) * 0.35
        + m["SKU_Sin_Catalogo"].fillna(False).astype(float) * 0.25
        + (~m["Cumple_Promesa"].fillna(True)).astype(float) * 0.25
        + m["Revision_Vieja"].fillna(False).astype(float) * 0.15
    ).round(3)
    m["Nivel_Riesgo"] = pd.cut(m["Score_Riesgo"], [-0.01, 0.15, 0.35, 0.6, 1.01],
                               labels=["Bajo", "Medio", "Alto", "Crítico"])
    return m, p


def actualizar_productos_filtrados(productos, transacciones):
    """Recalcula ventas y rotación de la vista de producto para el filtro activo.

    ``productos`` ya puede venir limitado por categoría o bodega. Se conservan
    también los SKU sin ventas dentro de ese universo, mientras que ciudad,
    canal y fecha únicamente modifican sus métricas transaccionales.
    """
    p = productos.copy()
    dinamicas = ["N_Ventas", "Unidades", "Ingreso"]
    p = p.drop(columns=[c for c in dinamicas if c in p], errors="ignore")

    if transacciones.empty:
        ventas = pd.DataFrame(columns=["SKU_ID", *dinamicas])
    else:
        ventas = transacciones.groupby("SKU_ID", as_index=False).agg(
            N_Ventas=("Transaccion_ID", "count"),
            Unidades=("Cantidad_Vendida", "sum"),
            Ingreso=("Ingreso", "sum"),
        )

    p = p.merge(ventas, on="SKU_ID", how="left")
    p[dinamicas] = p[dinamicas].fillna(0)
    p["Sin_Ventas"] = p["N_Ventas"] == 0
    p["Rotacion"] = p["Unidades"] / p["Stock_Actual"].where(
        p["Stock_Actual"] > 0)
    p.attrs.update(productos.attrs)
    return p


# --------------------------------------------------------------------------
# AUDITORÍA
# --------------------------------------------------------------------------

def filas_marcadas(m):
    """Aísla los registros que la limpieza modificó o dejó marcados.

    Une banderas de naturaleza distinta —imputación estadística, descuadre
    contable, SKU sin catálogo— bajo un solo criterio de inspección: son las
    filas que un auditor querría revisar antes de confiar en una cifra
    derivada de ellas. Ningún registro se excluyó del análisis; esto es un
    filtro de visualización, no una segunda limpieza.
    """
    cols_imputado = [c for c in m.columns if c.endswith("_Imputado")]
    mask = pd.Series(False, index=m.index)
    motivos = pd.Series("", index=m.index)
    for c in cols_imputado:
        flag = m[c].astype("boolean").fillna(False).astype(bool)
        mask |= flag
        motivos = motivos.where(~flag, motivos + f"{c}; ")
    if "Stock_Descuadre" in m:
        flag = m["Stock_Descuadre"].fillna(0) > 0
        mask |= flag
        motivos = motivos.where(~flag, motivos + "Stock_Descuadre; ")
    if "SKU_Sin_Catalogo" in m:
        flag = m["SKU_Sin_Catalogo"].fillna(False).astype(bool)
        mask |= flag
        motivos = motivos.where(~flag, motivos + "SKU_Sin_Catalogo; ")

    out = m[mask].copy()
    out["Motivo"] = motivos[mask].str.rstrip("; ")
    return out
