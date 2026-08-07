"""Fase 1 — Auditoría de calidad y limpieza con trazabilidad.

Calcula un Health Score antes y después de limpiar, y registra cada decisión con
su justificación estadística en una bitácora exportable. Ningún registro se
elimina: todo lo defectuoso se repara o se marca.
"""

from datetime import datetime

import numpy as np
import pandas as pd

import config


# --------------------------------------------------------------------------
# CARGA
# --------------------------------------------------------------------------

def cargar(nombre):
    """Lee un CSV como texto para poder medir cuántos valores están mal formados.

    Convertir tipos al leer haría que pandas descarte errores en silencio, y el
    objetivo de la auditoría es justamente contarlos.
    """
    if nombre not in config.ARCHIVOS:
        raise KeyError(
            f"Dataset '{nombre}' no está declarado en config.ARCHIVOS "
            f"(disponibles: {', '.join(config.ARCHIVOS)}).")

    ruta = config.DATA / config.ARCHIVOS[nombre]
    if not ruta.exists():
        raise FileNotFoundError(
            f"Falta el archivo de datos '{config.ARCHIVOS[nombre]}' del dataset "
            f"'{nombre}'. Se esperaba en: {ruta}. Copie los tres CSV originales "
            f"en la carpeta data/ antes de ejecutar el pipeline.")

    # El CSV es la única entrada del pipeline y llega de un sistema externo: un
    # archivo truncado o con codificación distinta debe explicarse por su
    # nombre, no como un ParserError sin contexto a mitad de la auditoría.
    try:
        df = pd.read_csv(ruta, dtype=str, keep_default_na=False,
                         na_values=config.NULOS)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"El archivo {ruta} está vacío o no tiene encabezados.") from e
    except pd.errors.ParserError as e:
        raise ValueError(
            f"El archivo {ruta} no se pudo interpretar como CSV: {e}") from e
    except UnicodeDecodeError as e:
        raise ValueError(
            f"El archivo {ruta} no está codificado en UTF-8: {e}") from e

    df.columns = [c.strip() for c in df.columns]
    return df


def cargar_todo():
    """Carga los tres datasets crudos."""
    return {n: cargar(n) for n in config.ARCHIVOS}


def num(serie):
    """Convierte a numérico dejando NaN donde no se puede."""
    return pd.to_numeric(serie, errors="coerce")


# --------------------------------------------------------------------------
# HEALTH SCORE
# --------------------------------------------------------------------------

def health_score(df, nombre, claves_validas=None):
    """Puntúa la calidad de un dataset de 0 a 100.

    Combina cuatro dimensiones. La validez se mide **por registro** y no por
    celda: 150 celdas malas entre 40.000 dan un 99,6 % que oculta que 150
    transacciones son inutilizables. La pregunta gerencial real es qué
    proporción de los registros se puede usar sin reservas.

    Devuelve el puntaje y el detalle por dimensión.
    """
    n = max(len(df), 1)

    completitud = 1 - df.isna().sum().sum() / max(df.size, 1)

    # Un registro es inválido si viola algún rango o contiene un centinela.
    malos = pd.Series(False, index=df.index)
    for col, (lo, hi) in config.RANGOS.get(nombre, {}).items():
        if col in df:
            v = num(df[col])
            malos |= ((v < lo) | (v > hi) | (v.isna() & df[col].notna())).fillna(False)
    for col, vals in config.CENTINELAS.get(nombre, {}).items():
        if col in df:
            malos |= num(df[col]).isin(vals).fillna(False)
    validez = 1 - malos.sum() / n

    claves = {"inventario": "SKU_ID", "transacciones": "Transaccion_ID",
              "feedback": "Feedback_ID"}
    clave = claves.get(nombre)
    duplicados = df[clave].duplicated().sum() if clave in df else df.duplicated().sum()
    unicidad = 1 - duplicados / n

    # Consistencia: proporción de categóricas ya escritas en su forma canónica.
    canon, total = 0, 0
    for col, mapa in config.MAPAS.get(nombre, {}).items():
        if col in df:
            s = df[col].dropna()
            validos = set(mapa.values()) | {"No Clasificado", "Desconocido"}
            canon += s.isin(validos).sum()
            total += len(s)
    consistencia = canon / total if total else 1.0

    # Integridad referencial: sólo aplica a las tablas hijas.
    integridad = 1.0
    if claves_validas:
        col, validas = claves_validas
        if col in df:
            integridad = df[col].isin(validas).mean()

    dims = {
        "Completitud": completitud, "Validez": validez, "Unicidad": unicidad,
        "Consistencia": consistencia, "Integridad": integridad,
    }
    pesos = {"Completitud": .2, "Validez": .25, "Unicidad": .15,
             "Consistencia": .15, "Integridad": .25}
    score = round(100 * sum(dims[k] * pesos[k] for k in dims), 2)
    return score, {k: round(100 * v, 1) for k, v in dims.items()}


def auditar(dfs):
    """Calcula el Health Score de los tres datasets resolviendo sus dependencias."""
    skus = set(dfs["inventario"]["SKU_ID"].dropna())
    trx = set(dfs["transacciones"]["Transaccion_ID"].dropna())
    refs = {"transacciones": ("SKU_ID", skus), "feedback": ("Transaccion_ID", trx)}
    return {n: health_score(df, n, refs.get(n)) for n, df in dfs.items()}


def tabla_nulidad(df):
    """Nulidad por columna, para la pestaña de Auditoría.

    El Health Score resume la Completitud en un solo número por dataset; la
    Guía de Validación exige poder ver el detalle columna a columna, porque
    una nulidad concentrada en una sola variable crítica se diluye en el
    promedio y desaparece del reporte agregado.
    """
    n = len(df)
    out = pd.DataFrame({
        "Columna": df.columns,
        "Nulos": [int(df[c].isna().sum()) for c in df.columns],
    })
    out["% Nulos"] = (out["Nulos"] / n * 100).round(2) if n else 0.0
    return out.sort_values("% Nulos", ascending=False).reset_index(drop=True)


def comparar_iqr_vs_dominio(serie, rango):
    """Compara cuántos registros marcaría el filtro IQR frente al rango de dominio.

    La Guía de Validación pide el criterio IQR explícitamente, pero este
    proyecto limpia por rango de dominio (`config.RANGOS`). La razón se
    demuestra, no se declara: sobre una variable multimodal por categoría
    (un accesorio de USD 15 y un servidor de USD 18.000 son ambos válidos),
    el IQR global confunde la mezcla de subpoblaciones con dispersión atípica
    y marcaría como error cualquier producto legítimamente caro.
    """
    s = num(serie).dropna()
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    bajo_iqr, alto_iqr = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    marcados_iqr = int(((s < bajo_iqr) | (s > alto_iqr)).sum())

    lo, hi = rango
    marcados_dominio = int(((s < lo) | (s > hi)).sum())

    return {
        "n": len(s),
        "iqr_bajo": round(float(bajo_iqr), 2), "iqr_alto": round(float(alto_iqr), 2),
        "marcados_iqr": marcados_iqr,
        "dominio_bajo": lo, "dominio_alto": hi,
        "marcados_dominio": marcados_dominio,
    }


def resumen_outliers_dominio(dfs):
    """Cuantifica conteo y magnitud de los valores fuera del dominio de negocio."""
    filas = []
    for nombre, rangos in config.RANGOS.items():
        df = dfs[nombre]
        for col, (lo, hi) in rangos.items():
            if col not in df:
                continue
            s = num(df[col])
            fuera = s[(s < lo) | (s > hi)]
            if fuera.empty:
                continue
            filas.append({
                "Dataset": nombre, "Columna": col, "Registros": len(fuera),
                "Límite inferior": lo, "Límite superior": hi,
                "Mínimo observado": float(fuera.min()),
                "Máximo observado": float(fuera.max()),
                "Exceso máximo": float(max((lo - fuera.min()), (fuera.max() - hi))),
            })
    return pd.DataFrame(filas)


def _validar_fechas_futuras(df, nombre, col, bit):
    """Verifica que ninguna fecha sea posterior al momento de ejecución.

    Una fecha de venta o de revisión futura sería un error de captura o de
    reloj del sistema de origen. El control se registra aunque no encuentre
    nada (`forzar=True`): sin esa constancia, un chequeo que corrió y no
    halló nada sería indistinguible de un chequeo que nunca se ejecutó.
    """
    if col not in df:
        return df
    ahora = pd.Timestamp(datetime.now())
    futuras = (df[col] > ahora).fillna(False)
    if futuras.any():
        df.loc[futuras, col] = pd.NaT
    bit.add(
        nombre, col, "Control de fechas futuras",
        f"Verificación de {col} contra la fecha de ejecución ({ahora:%Y-%m-%d})",
        int(futuras.sum()),
        "Una fecha posterior a la de ejecución es imposible en un hecho ya "
        "ocurrido; de encontrarse, indicaría un error de captura o de reloj "
        "del sistema origen y se anularía como los demás valores fuera de "
        "dominio. Se deja constancia del control incluso sin hallazgos.",
        forzar=True,
    )
    return df


# --------------------------------------------------------------------------
# BITÁCORA
# --------------------------------------------------------------------------

class Bitacora:
    """Registro auditable de cada decisión de limpieza.

    Materializa el principio del enunciado: un consultor no limpia datos sin
    dejar rastro. Se exporta como CSV descargable desde el dashboard.
    """

    def __init__(self):
        self.filas = []

    def add(self, dataset, columna, problema, accion, n, razon, forzar=False):
        """Registra una decisión. Las acciones sin efecto no se anotan.

        `forzar` es la excepción deliberada: un control de validación que no
        encontró nada (n=0) sigue siendo evidencia de que el control se
        ejecutó. Sin `forzar`, esa ejecución sería indistinguible de una
        omisión — y la Guía exige poder demostrar que el chequeo corrió.
        """
        if n > 0 or forzar:
            self.filas.append({
                "Dataset": dataset, "Columna": columna, "Problema": problema,
                "Acción": accion, "Filas": int(n), "Justificación": razon,
            })

    def df(self):
        """Devuelve la bitácora como tabla."""
        return pd.DataFrame(self.filas)

    def __len__(self):
        return len(self.filas)


# --------------------------------------------------------------------------
# LIMPIEZA
# --------------------------------------------------------------------------

def _normalizar(df, nombre, bit):
    """Colapsa las variantes de cada categórica en su forma canónica."""
    for col, mapa in config.MAPAS.get(nombre, {}).items():
        if col not in df:
            continue
        antes = df[col].nunique()
        clave = df[col].astype(str).str.strip().str.lower()
        nuevo = clave.map(mapa)
        # Lo que no está en el mapa se etiqueta, no se imputa: con 305 registros
        # '???' (12 % del maestro), imputar la moda fabricaría una distribución.
        nuevo = nuevo.where(df[col].isna() | nuevo.notna(), "No Clasificado")
        cambios = (nuevo.astype(str) != df[col].astype(str)).sum()
        df[col] = nuevo
        bit.add(nombre, col, f"Categoría fragmentada en {antes} variantes",
                f"Colapso a {df[col].nunique()} categorías canónicas", cambios,
                "Sin unificar, cualquier agregación produce grupos duplicados y "
                "promedios calculados sobre poblaciones partidas.")
    return df


def _quitar_centinelas(df, nombre, bit):
    """Convierte los valores centinela en nulos antes de cualquier estadístico.

    Un 999 tratado como observación real desplaza la media; tratado como atípico
    se recortaría al percentil 99 e inventaría una entrega que nunca ocurrió.
    """
    for col, vals in config.CENTINELAS.get(nombre, {}).items():
        if col not in df:
            continue
        mask = num(df[col]).isin(vals).fillna(False)
        df.loc[mask, col] = np.nan
        bit.add(nombre, col, f"Valor centinela {vals} repetido de forma idéntica",
                "Conversión a nulo previa al tratamiento estadístico", mask.sum(),
                "Su repetición exacta descarta que sean observaciones reales: son "
                "códigos de sistema para 'sin dato' que contaminarían las medias.")
    return df


def _fuera_de_rango(df, nombre, bit):
    """Anula los valores que violan el dominio de negocio."""
    for col, (lo, hi) in config.RANGOS.get(nombre, {}).items():
        if col not in df:
            continue
        v = num(df[col])
        mask_dominio = ((v < lo) | (v > hi)).fillna(False)
        mask_iqr = pd.Series(False, index=df.index)
        if nombre == "inventario" and col == "Costo_Unitario_USD":
            validos = v.dropna()
            q1, q3 = validos.quantile(.25), validos.quantile(.75)
            amplitud = q3 - q1
            bajo_iqr, alto_iqr = q1 - 1.5 * amplitud, q3 + 1.5 * amplitud
            mask_iqr = ((v < bajo_iqr) | (v > alto_iqr)).fillna(False)
            bit.add(
                nombre, col,
                f"{mask_iqr.sum()} costos anómalos por criterio IQR",
                f"Conversión a nulo fuera de [{bajo_iqr:.2f}, {alto_iqr:.2f}]",
                mask_iqr.sum(),
                "La Guía de Validación exige aplicar IQR a los costos. Se combina "
                "con el dominio de negocio para cubrir también errores bajos que "
                "el IQR global no alcanza a detectar.")

        mask = mask_dominio | mask_iqr
        df[col] = v.where(~mask)
        bit.add(nombre, col,
                f"{mask_dominio.sum()} valores fuera del rango [{lo}, {hi}]",
                "Conversión a nulo para tratamiento por imputación", mask_dominio.sum(),
                f"El dominio admisible de la variable es [{lo}, {hi}]; un valor "
                f"externo indica falla de captura, no una observación extrema.")
    return df


def _imputar(df, nombre, col, bit, metodo=None, valor=None):
    """Imputa los nulos eligiendo el estadístico según la forma de la distribución.

    Mediana ante asimetría o atípicos (robusta), media ante simetría (mínima
    varianza), moda ante variables nominales. Si la variable es discreta, el
    valor se redondea: no se pueden vender 7,54 unidades.
    """
    if col not in df or df[col].isna().sum() == 0:
        return df
    n = df[col].isna().sum()

    if valor is not None:
        v, razon = valor, ("Etiqueta explícita: el volumen de faltantes hace que "
                           "cualquier imputación estadística fabrique una "
                           "distribución inexistente.")
        metodo = "constante"
    else:
        s = num(df[col]).dropna()
        sesgo = s.skew() if len(s) > 2 else 0
        if metodo == "moda":
            v = df[col].mode().iloc[0]
            razon = "Variable ordinal: la moda es el único estadístico válido."
        elif abs(sesgo) > 0.5:
            metodo, v = "mediana", s.median()
            razon = f"Asimetría {sesgo:+.2f}: la mediana es robusta frente a la cola."
        else:
            metodo, v = "media", s.mean()
            razon = f"Distribución simétrica (asimetría {sesgo:+.2f}): la media es "\
                    f"el estimador insesgado de mínima varianza."
        if isinstance(v, float):
            if (s % 1 == 0).all():
                v = round(v)
                razon += " Redondeado por ser una magnitud discreta."
            else:
                v = round(v, 2)

    df[f"{col}_Imputado"] = df[col].isna()
    df[col] = df[col].fillna(v)
    bit.add(nombre, col, f"{n} valores faltantes ({n / len(df):.1%})",
            f"Imputación por {metodo} (valor = {v})", n, razon)
    return df


def limpiar(dfs):
    """Ejecuta la limpieza completa de los tres datasets.

    Devuelve los datasets limpios y la bitácora de decisiones.
    """
    bit = Bitacora()
    out = {}

    # ---- Inventario ----
    inv = dfs["inventario"].copy()
    inv["SKU_ID"] = inv["SKU_ID"].str.strip().str.upper()
    inv = _normalizar(inv, "inventario", bit)

    # Lead time: columna mixta de enteros, rangos y etiquetas cualitativas.
    lt = num(inv["Lead_Time_Dias"])
    texto = inv["Lead_Time_Dias"].astype(str).str.strip().str.lower()
    recuperados = texto.map(config.LEAD_TIME)
    inv["Lead_Time_Dias"] = lt.fillna(recuperados)
    bit.add("inventario", "Lead_Time_Dias", "Columna mixta: enteros, rangos y etiquetas",
            "Parseo a días numéricos", recuperados.notna().sum(),
            "Supuestos declarados: 'Inmediato' = 1 día y '25-30 días' = 27,5 (punto "
            "medio). Sin este parseo la Brecha de Entrega no es calculable.")

    inv["Ultima_Revision"] = pd.to_datetime(inv["Ultima_Revision"], errors="coerce")
    inv = _validar_fechas_futuras(inv, "inventario", "Ultima_Revision", bit)
    for c in ["Stock_Actual", "Costo_Unitario_USD", "Punto_Reorden"]:
        inv[c] = num(inv[c])

    # Stock negativo: descuadre contable, no dato faltante. Se lleva a cero y se
    # marca, porque la magnitud del descuadre es en sí misma un hallazgo.
    neg = (inv["Stock_Actual"] < 0).fillna(False)
    inv["Stock_Descuadre"] = inv["Stock_Actual"].where(neg, 0).abs()
    inv.loc[neg, "Stock_Actual"] = 0
    bit.add("inventario", "Stock_Actual", f"{neg.sum()} existencias negativas",
            "Fijación en cero conservando la magnitud del descuadre", neg.sum(),
            "Un stock negativo es un descuadre entre sistema y existencia física, "
            "no un dato faltante: imputarlo ocultaría el problema operativo.")

    inv = _fuera_de_rango(inv, "inventario", bit)

    # Stock: imputación proporcional al punto de reorden. Asignar la media global
    # ignoraría que cada producto tiene su propia política de reposición y
    # decidiría por construcción su clasificación de inventario.
    razon_stock = (inv["Stock_Actual"] / inv["Punto_Reorden"]).median()
    falta = inv["Stock_Actual"].isna()
    inv["Stock_Actual_Imputado"] = falta
    inv["Stock_Actual"] = inv["Stock_Actual"].fillna(
        (razon_stock * inv["Punto_Reorden"]).round())
    bit.add("inventario", "Stock_Actual", f"{falta.sum()} valores faltantes",
            f"Imputación proporcional al punto de reorden (razón {razon_stock:.2f})",
            falta.sum(),
            "La media global asignaría el mismo nivel a productos con políticas de "
            "reposición distintas; la razón preserva su posición relativa.")

    inv = _imputar(inv, "inventario", "Lead_Time_Dias", bit)
    inv = _imputar(inv, "inventario", "Costo_Unitario_USD", bit)
    out["inventario"] = inv

    # ---- Transacciones ----
    trx = dfs["transacciones"].copy()
    trx["SKU_ID"] = trx["SKU_ID"].str.strip().str.upper()
    trx = _normalizar(trx, "transacciones", bit)
    trx = _quitar_centinelas(trx, "transacciones", bit)
    for c in ["Cantidad_Vendida", "Precio_Venta_Final", "Costo_Envio",
              "Tiempo_Entrega_Real"]:
        trx[c] = num(trx[c])
    texto_fecha = trx["Fecha_Venta"]
    trx["Fecha_Venta"] = pd.to_datetime(texto_fecha, format="%d/%m/%Y",
                                        errors="coerce")
    # Blindaje: si otra versión del CSV trae un formato de fecha distinto, el
    # parseo fijo dejaría esas filas en NaT. Se reintenta solo sobre lo que
    # falló, con inferencia día-primero, y se cuenta cuánto se recuperó.
    pendientes = trx["Fecha_Venta"].isna() & texto_fecha.notna()
    if pendientes.any():
        recuperadas = pd.to_datetime(texto_fecha[pendientes], dayfirst=True,
                                     errors="coerce")
        trx.loc[pendientes, "Fecha_Venta"] = recuperadas
        bit.add("transacciones", "Fecha_Venta",
                f"{pendientes.sum()} fechas no coincidieron con el formato fijo "
                "%d/%m/%Y", "Reintento de parseo con inferencia día-primero",
                int(recuperadas.notna().sum()),
                "Con el formato fijo, un CSV de otra fuente perdería silenciosamente "
                "esas ventas al convertirlas en NaT; el reintento las recupera sin "
                "afectar las que ya parseaban correctamente.")
    trx = _validar_fechas_futuras(trx, "transacciones", "Fecha_Venta", bit)
    trx = _fuera_de_rango(trx, "transacciones", bit)

    # Flete: imputación condicional a la ciudad. Una mediana global aplanaría las
    # diferencias geográficas que la Pregunta 2 debe detectar.
    falta = trx["Costo_Envio"].isna()
    trx["Costo_Envio_Imputado"] = falta
    trx["Costo_Envio"] = trx["Costo_Envio"].fillna(
        trx.groupby("Ciudad_Destino")["Costo_Envio"].transform("median"))
    bit.add("transacciones", "Costo_Envio", f"{falta.sum()} valores faltantes",
            "Imputación por mediana condicional a la ciudad", falta.sum(),
            "El flete depende estructuralmente del destino; una mediana global "
            "borraría las diferencias entre grupos que el análisis debe detectar.")

    trx = _imputar(trx, "transacciones", "Cantidad_Vendida", bit)
    trx = _imputar(trx, "transacciones", "Tiempo_Entrega_Real", bit)
    trx = _imputar(trx, "transacciones", "Estado_Envio", bit, valor="Desconocido")
    out["transacciones"] = trx

    # ---- Feedback ----
    fbk = dfs["feedback"].copy()
    fbk = _normalizar(fbk, "feedback", bit)
    fbk = _quitar_centinelas(fbk, "feedback", bit)
    for c in ["Rating_Producto", "Rating_Logistica", "Edad_Cliente",
              "Satisfaccion_NPS"]:
        fbk[c] = num(fbk[c])
    fbk = _fuera_de_rango(fbk, "feedback", bit)

    # Los 500 Feedback_ID repetidos NO son duplicados: el contenido difiere en
    # cada campo. Son opiniones legítimas con identificador mal asignado, y
    # eliminarlas destruiría 500 respuestas reales de clientes.
    colision = fbk["Feedback_ID"].duplicated(keep=False).sum()
    fbk["Feedback_ID_Original"] = fbk["Feedback_ID"]
    fbk["Feedback_ID"] = [f"FB-{i:06d}" for i in range(1, len(fbk) + 1)]
    bit.add("feedback", "Feedback_ID", f"{colision} registros comparten identificador",
            "Reasignación de clave subrogada conservando la original", colision,
            "No son duplicados: el contenido difiere en cada campo sustantivo. "
            "Eliminarlos por clave repetida destruiría opiniones reales.")

    for c, m in [("Rating_Producto", "moda"), ("Rating_Logistica", "moda"),
                 ("Edad_Cliente", None), ("Satisfaccion_NPS", None)]:
        fbk = _imputar(fbk, "feedback", c, bit, metodo=m)
    fbk = _imputar(fbk, "feedback", "Comentario_Texto", bit, valor="Sin Comentario")
    fbk = _imputar(fbk, "feedback", "Recomienda_Marca", bit, valor="Desconocido")
    fbk = _imputar(fbk, "feedback", "Ticket_Soporte_Abierto", bit, valor="Desconocido")
    out["feedback"] = fbk

    return out, bit
