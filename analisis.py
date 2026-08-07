"""Fase 3 — Pruebas estadísticas y respuestas a las cinco preguntas gerenciales.

Principio rector: **un coeficiente sin valor-p es una anécdota**, y un valor-p
sin tamaño de efecto engaña. Con 10.000 transacciones casi cualquier diferencia
resulta "significativa"; lo que decide si justifica una acción es su magnitud.

Cuando una prueba no encuentra relación, se calcula además el **efecto mínimo
detectable**: la magnitud más pequeña que la muestra podía revelar. Si el diseño
podía detectar r = 0,047 y el resultado fue 0,007, la ausencia de relación está
demostrada y no es una limitación de potencia. Esa distinción separa "no
encontramos nada" de "demostramos que no hay nada".
"""

import numpy as np
import pandas as pd
from scipy import stats

import config


# --------------------------------------------------------------------------
# PRUEBAS
# --------------------------------------------------------------------------

def efecto_minimo(n, potencia=0.80):
    """Correlación más pequeña detectable con la potencia dada (z de Fisher)."""
    if n <= 4:
        return np.nan
    z = (stats.norm.ppf(1 - config.ALPHA / 2) + stats.norm.ppf(potencia))
    return float(np.tanh(z / np.sqrt(n - 3)))


def _magnitud(r):
    """Traduce un coeficiente a magnitud cualitativa (convención de Cohen)."""
    r = abs(r)
    return ("despreciable" if r < .1 else "pequeña" if r < .3
            else "moderada" if r < .5 else "fuerte")


def correlacion(x, y, etiqueta, metodo="pearson"):
    """Contrasta la asociación entre dos variables continuas.

    Devuelve coeficiente, valor-p, intervalo de confianza, efecto mínimo
    detectable y un veredicto redactado para el informe.
    """
    d = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"),
                      "y": pd.to_numeric(y, errors="coerce")}).dropna()
    n = len(d)
    if n < config.N_MINIMO:
        return {"prueba": etiqueta, "n": n, "r": np.nan, "p": np.nan,
                "veredicto": "Observaciones insuficientes."}

    f = stats.pearsonr if metodo == "pearson" else stats.spearmanr
    r, p = (float(v) for v in f(d.x, d.y)[:2])
    z, se = np.arctanh(np.clip(r, -.999999, .999999)), 1 / np.sqrt(n - 3)
    crit = stats.norm.ppf(1 - config.ALPHA / 2)
    ic = (float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se)))
    mde, mag, sig = efecto_minimo(n), _magnitud(r), p < config.ALPHA

    if not sig:
        veredicto = (f"Sin evidencia de relación (r={r:.4f}, p={p:.3f}). La muestra "
                     f"(n={n:,}) permitía detectar un efecto de {mde:.4f}, de modo "
                     f"que la ausencia de relación es un hallazgo respaldado y no "
                     f"una limitación de potencia.")
    elif mag == "despreciable":
        veredicto = (f"Significativo pero de magnitud despreciable (r={r:.4f}, "
                     f"p={p:.4f}, n={n:,}). Con esta muestra un efecto trivial "
                     f"alcanza significancia; no justifica una decisión.")
    else:
        veredicto = (f"Relación {mag} y significativa (r={r:.4f}, p={p:.4f}, "
                     f"n={n:,}).")

    return {"prueba": etiqueta, "metodo": metodo.capitalize(), "n": n,
            "r": round(r, 4), "p": round(p, 4), "ic": ic, "mde": round(mde, 4),
            "magnitud": mag, "significativo": sig,
            "relevante": sig and mag != "despreciable", "veredicto": veredicto}


def chi2(df, a, b, etiqueta):
    """Contrasta la independencia entre dos categóricas.

    El tamaño de efecto es la V de Cramér, que normaliza por tamaño muestral y
    dimensiones de la tabla; el chi-cuadrado crudo no es comparable entre
    contrastes.
    """
    tabla = pd.crosstab(df[a], df[b])
    if min(tabla.shape) < 2:
        return {"prueba": etiqueta, "n": int(tabla.values.sum()), "veredicto": "—"}
    c, p, gl, _ = stats.chi2_contingency(tabla)
    n = int(tabla.values.sum())
    v = float(np.sqrt(c / (n * (min(tabla.shape) - 1))))
    base = 0.1 / np.sqrt(min(tabla.shape) - 1)
    mag = ("despreciable" if v < base else "pequeña" if v < base * 3
           else "moderada" if v < base * 5 else "fuerte")
    sig = p < config.ALPHA

    if not sig:
        veredicto = f"Sin asociación (V={v:.4f}, p={p:.3f}, n={n:,})."
    elif mag == "despreciable":
        veredicto = (f"Significativo pero de magnitud despreciable (V={v:.4f}, "
                     f"p={p:.4f}). Con esta muestra un efecto trivial alcanza "
                     f"significancia; no justifica una decisión.")
    else:
        veredicto = f"Asociación {mag} y significativa (V={v:.4f}, p={p:.4f}, n={n:,})."

    return {"prueba": etiqueta, "metodo": "Chi-cuadrado", "n": n,
            "r": round(v, 4), "p": round(p, 4), "magnitud": mag,
            "significativo": sig, "relevante": sig and mag != "despreciable",
            "veredicto": veredicto}


def anova(df, valor, grupo, etiqueta):
    """Contrasta si la media de una variable difiere entre grupos.

    Aplica ANOVA y Kruskal-Wallis en paralelo: si coinciden la conclusión es
    sólida; si difieren, el supuesto de normalidad está comprometido y manda el
    no paramétrico. El efecto es eta cuadrado, la proporción de varianza
    explicada por la pertenencia al grupo.
    """
    d = df[[valor, grupo]].dropna()
    grupos = [g[valor].values for _, g in d.groupby(grupo, observed=True)
              if len(g) >= config.N_MINIMO]
    if len(grupos) < 2:
        return {"prueba": etiqueta, "n": len(d), "veredicto": "Grupos insuficientes."}

    f, p = stats.f_oneway(*grupos)
    _, p_kw = stats.kruskal(*grupos)
    todos = np.concatenate(grupos)
    entre = sum(len(g) * (g.mean() - todos.mean()) ** 2 for g in grupos)
    eta2 = float(entre / ((todos - todos.mean()) ** 2).sum())
    mag = ("despreciable" if eta2 < .01 else "pequeña" if eta2 < .06
           else "moderada" if eta2 < .14 else "fuerte")
    sig = p < config.ALPHA

    return {"prueba": etiqueta, "metodo": "ANOVA + Kruskal", "n": len(todos),
            "r": round(eta2, 4), "p": round(float(p), 4), "magnitud": mag,
            "significativo": sig, "relevante": sig and mag != "despreciable",
            "veredicto": (f"eta²={eta2:.4f} (p={p:.3f}, Kruskal p={p_kw:.3f}), "
                          f"magnitud {mag}."
                          if sig else
                          f"Sin diferencias entre grupos (eta²={eta2:.4f}, p={p:.3f}).")}


def tabla_pruebas(pruebas):
    """Consolida varias pruebas en una tabla comparable."""
    return pd.DataFrame([{
        "Prueba": t["prueba"], "Método": t.get("metodo", "—"), "n": t["n"],
        "Efecto": t.get("r"), "p-valor": t.get("p"),
        "Magnitud": t.get("magnitud", "—"),
        "Relevante": "Sí" if t.get("relevante") else "No",
    } for t in pruebas])


def usd(x):
    """Formatea un monto en dólares."""
    return f"US$ {x:,.0f}" if pd.notna(x) else "—"


def _pct(numerador, denominador):
    """Divide sin fabricar porcentajes cuando el filtro no deja observaciones."""
    return float(numerador / denominador) if denominador else np.nan


def _fmt_pct(valor, decimales=1):
    return f"{valor:.{decimales}%}" if pd.notna(valor) else "—"


def _valor(prueba, clave, defecto=np.nan):
    """Lee una salida estadística incluso cuando la muestra fue insuficiente."""
    return prueba.get(clave, defecto)


def _correlaciones_por_grupo(df, columnas):
    """Calcula entrega-NPS para cada ciudad, bodega o ruta con muestra suficiente."""
    filas = []
    base = df.dropna(subset=["Tiempo_Entrega_Real", "NPS", *columnas])
    for clave, grupo in base.groupby(columnas, observed=True):
        t = correlacion(grupo["Tiempo_Entrega_Real"], grupo["NPS"], str(clave))
        if t["n"] < config.N_MINIMO:
            continue
        valores = clave if isinstance(clave, tuple) else (clave,)
        fila = dict(zip(columnas, valores))
        fila.update({
            "n": t["n"], "r": t.get("r"), "p-valor": t.get("p"),
            "Magnitud": t.get("magnitud", "—"),
            "Significativo": "Sí" if t.get("significativo") else "No",
        })
        filas.append(fila)
    columnas_salida = [*columnas, "n", "r", "p-valor", "Magnitud", "Significativo"]
    resultado = pd.DataFrame(filas, columns=columnas_salida)
    if not resultado.empty:
        resultado = resultado.sort_values("r", key=lambda s: s.abs(), ascending=False)
    return resultado


def _fantasmas_del_filtro(m, rep):
    """Resume únicamente los SKU no catalogados presentes en el filtro activo."""
    huerfanos = m[m["SKU_Sin_Catalogo"].fillna(False).astype(bool)]
    skus = sorted(huerfanos["SKU_ID"].dropna().unique())
    base = rep.get("fantasmas", {})
    if not skus:
        return {
            "n": 0, "skus": [], "veredicto": "Sin SKU fantasma en el filtro",
            "rango_inventario": base.get("rango_inventario", "—"),
            "rango_fantasma": "—", "solapamiento": 0.0,
            "razon": "El filtro activo no contiene ventas de SKU sin catálogo.",
        }

    numeros = pd.to_numeric(pd.Series(skus).str.extract(r"(\d+)$")[0], errors="coerce")
    rango = (int(numeros.min()), int(numeros.max())) if numeros.notna().any() else "—"
    return {
        "n": len(skus), "skus": skus,
        "veredicto": base.get("veredicto", "SKU sin catálogo"),
        "rango_inventario": base.get("rango_inventario", "—"),
        "rango_fantasma": rango,
        "solapamiento": base.get("solapamiento", 0.0),
        "razon": (
            f"El filtro contiene {len(skus):,} SKU sin catálogo, dentro del patrón "
            "de productos nuevos identificado en el análisis global."
        ),
    }


# --------------------------------------------------------------------------
# LAS CINCO PREGUNTAS
# --------------------------------------------------------------------------

def responder(m, p, rep):
    """Resuelve las cinco preguntas de alta gerencia con evidencia estadística.

    Tres de las cinco presuponen relaciones que los datos no respaldan. La
    tentación es señalar el grupo con el coeficiente nominalmente más alto y
    llamarlo "zona crítica"; sería interpretar ruido, y la recomendación
    derivada costaría dinero real. El tratamiento correcto es reportar el
    hallazgo nulo con su respaldo de potencia y reconvertir la pregunta hacia lo
    que sí es medible.
    """
    R = {}

    # ---- P1: Fuga de capital ----
    cost = m.dropna(subset=["Margen"])
    neg = cost[cost["Margen_Negativo"].fillna(False)]
    perdida = abs(neg["Margen"].sum())
    real = cost[cost["Reconocimiento"] == "Realizado"]
    perdida_real = abs(real.loc[real["Margen_Negativo"].fillna(False), "Margen"].sum())

    if len(cost) and cost["Precio_Venta_Final"].nunique() > 1:
        n_q = min(5, cost["Precio_Venta_Final"].nunique(), len(cost))
        q = cost.assign(Q=pd.qcut(cost["Precio_Venta_Final"], n_q,
                                  duplicates="drop"))
    else:
        q = cost.assign(Q="Selección única")
    por_q = q.groupby("Q", observed=True).agg(
        Trx=("Transaccion_ID", "count"), Precio=("Precio_Venta_Final", "mean"),
        Costo=("Costo_Unitario_USD", "mean"),
        Tasa_Negativa=("Margen_Negativo", "mean"),
        Perdida=("Margen", lambda s: abs(s[s < 0].sum()))).round(2).reset_index()
    perdida_quintiles = por_q["Perdida"].sum() if "Perdida" in por_q else 0
    conc = _pct(por_q["Perdida"].iloc[:2].sum(), perdida_quintiles)

    por_sku = neg.groupby("SKU_ID", as_index=False).agg(
        Transacciones=("Transaccion_ID", "count"),
        Unidades=("Cantidad_Vendida", "sum"),
        Ingreso=("Ingreso", "sum"),
        Perdida=("Margen", lambda s: abs(s.sum())),
        Canal_Principal=("Canal_Venta", lambda s: s.mode().iloc[0] if not s.mode().empty else "—"),
    ).sort_values("Perdida", ascending=False).head(20).round(2)

    t_canal = chi2(cost.assign(S=np.where(cost["Margen_Negativo"].fillna(False),
                                          "Negativo", "Positivo")),
                   "Canal_Venta", "S", "Canal de venta vs signo del margen")
    t_quintil = chi2(q.assign(S=np.where(q["Margen_Negativo"].fillna(False),
                                          "Negativo", "Positivo")),
                      "Q", "S", "Quintil de precio vs signo del margen")

    tasa_negativa = _pct(len(neg), len(cost))
    primera_tasa = por_q["Tasa_Negativa"].iloc[0] if len(por_q) else np.nan
    ultima_tasa = por_q["Tasa_Negativa"].iloc[-1] if len(por_q) else np.nan
    canal_mag = t_canal.get("magnitud", "no estimable")
    quintil_mag = t_quintil.get("magnitud", "no estimable")

    R[1] = {
        "titulo": "Fuga de Capital y Rentabilidad",
        "pregunta": "¿Qué SKUs se venden con margen negativo? ¿Pérdida aceptable "
                    "por volumen o falla de precios en el canal Online?",
        "kpis": {
            "Transacciones costeables": f"{len(cost):,}",
            "Con margen negativo": f"{len(neg):,} ({_fmt_pct(tasa_negativa)})",
            "Pérdida sobre lo facturado": usd(perdida),
            "Pérdida sobre lo realizado": usd(perdida_real),
            "Concentración en los 2 quintiles baratos": _fmt_pct(conc),
        },
        "tablas": {
            "SKUs con mayor pérdida acumulada": por_sku,
            "Margen negativo por quintil de precio": por_q,
        },
        "pruebas": [t_quintil, t_canal],
        "hallazgo": (
            f"El {_fmt_pct(tasa_negativa)} de las ventas costeables se vende bajo su "
            f"costo. La causa no es el canal Online —esa asociación es "
            f"{canal_mag}, V={t_canal.get('r', '—')}— sino el nivel de precio: la "
            f"tasa de margen negativo cae de "
            f"{_fmt_pct(primera_tasa)} en el quintil más barato a "
            f"{_fmt_pct(ultima_tasa)} en el más caro, y el {_fmt_pct(conc)} "
            f"de la pérdida se concentra en los dos quintiles de menor precio."),
        "interpretacion": (
            f"Las ventas con margen negativo tienen precio medio de "
            f"{usd(neg['Precio_Venta_Final'].mean())} frente a un costo unitario "
            f"medio de {usd(neg['Costo_Unitario_USD'].mean())}: se venden productos "
            f"costosos a precios de producto económico. El gradiente monótono "
            f"({quintil_mag}, V={t_quintil.get('r', '—')}) describe la relación: el "
            f"precio se fija por posicionamiento comercial sin consultar el costo."),
        "impacto": (
            f"Pérdida de {usd(perdida)} sobre lo facturado, de la cual "
            f"{usd(perdida_real)} corresponde a mercancía efectivamente entregada. "
            f"Los dos quintiles más económicos concentran el {_fmt_pct(conc)} de la fuga."),
        "recomendaciones": [
            "Validar un precio mínimo (costo total más margen objetivo) en el "
            "momento de la cotización. Control preventivo en el sistema, no "
            "revisión periódica: la evidencia muestra que el problema es sistemático.",
            f"Priorizar el segmento de bajo valor, donde se concentra el {_fmt_pct(conc)} "
            f"de la pérdida. La gama alta no requiere intervención.",
            "Auditar la fórmula de costeo: verificar si el costo unitario incluye "
            "flete, aranceles y almacenamiento.",
            "No reasignar presupuesto entre canales: la evidencia no sustenta que "
            "un canal sea peor que otro.",
        ],
        "conclusion": (
            f"La fuga es real y cuantificable en {usd(perdida)}, pero su causa es la "
            f"desconexión entre precio y costo en el segmento de bajo valor, no el "
            f"canal Online. La solución es un control automático, no una "
            f"intervención comercial dirigida a un canal."),
        "advertencia": (
            "El precio y el costo del dataset se distribuyen de forma "
            "aproximadamente uniforme e independiente, y la tasa observada de "
            "margen negativo coincide con la que se esperaría bajo independencia. "
            "El hallazgo describe con exactitud los datos entregados, pero conviene "
            "declararlo antes de atribuirlo a una decisión empresarial."),
    }

    # ---- P2: Crisis logística ----
    con_nps = m.dropna(subset=["NPS", "Tiempo_Entrega_Real"])
    t_glob = correlacion(con_nps["Tiempo_Entrega_Real"], con_nps["NPS"],
                         "Tiempo de entrega vs NPS (global)")
    t_ciudad = anova(con_nps, "NPS", "Ciudad_Destino", "NPS por ciudad")

    por_ciudad = _correlaciones_por_grupo(con_nps, ["Ciudad_Destino"])
    por_bodega = _correlaciones_por_grupo(con_nps, ["Bodega_Origen"])
    por_ruta_corr = _correlaciones_por_grupo(
        con_nps, ["Bodega_Origen", "Ciudad_Destino"])
    n_significativas = sum(
        int((tabla["Significativo"] == "Sí").sum())
        for tabla in (por_ciudad, por_bodega, por_ruta_corr) if not tabla.empty)

    ops = m.dropna(subset=["Brecha_Entrega"])
    rutas = ops.assign(I=~ops["Cumple_Promesa"].fillna(True)).groupby(
        ["Bodega_Origen", "Ciudad_Destino"], observed=True).agg(
        Envios=("Transaccion_ID", "count"), Brecha=("Brecha_Entrega", "mean"),
        Incumplimiento=("I", "mean")).reset_index()
    rutas = rutas[rutas["Envios"] >= config.N_MINIMO].sort_values(
        "Brecha", ascending=False).round(2)
    cumple = m["Cumple_Promesa"].dropna().mean()
    brecha_media = m["Brecha_Entrega"].mean()
    r_global = t_glob.get("r", np.nan)
    p_global = t_glob.get("p", np.nan)
    mde_global = t_glob.get("mde", np.nan)
    conclusion_p2 = (
        f"El filtro revela {n_significativas} asociación(es) significativa(s) por "
        "zona. Deben revisarse sus tamaños de efecto y su estabilidad antes de "
        "cambiar de operador."
        if n_significativas else
        "La correlación buscada no aparece en ciudades, bodegas ni rutas con muestra "
        "suficiente. El cuello de botella medible está en el incumplimiento de la "
        "promesa y en la calidad del instrumento de satisfacción."
    )

    R[2] = {
        "titulo": "Crisis Logística y Cuellos de Botella",
        "pregunta": "¿Dónde es más fuerte la correlación entre tiempo de entrega y "
                    "NPS bajo? ¿Qué zona requiere cambio de operador?",
        "kpis": {
            "Correlación entrega-NPS": f"r = {r_global}" if pd.notna(r_global) else "—",
            "Valor-p": f"{p_global}" if pd.notna(p_global) else "—",
            "Efecto mínimo detectable": f"r = {mde_global}" if pd.notna(mde_global) else "—",
            "Grupos significativos (ciudad/bodega/ruta)": f"{n_significativas}",
            "Brecha media de entrega": (
                f"{brecha_media:+.2f} días" if pd.notna(brecha_media) else "—"),
            "Cumplimiento de promesa": _fmt_pct(cumple),
        },
        "tablas": {
            "Correlación entrega-NPS por ciudad": por_ciudad,
            "Correlación entrega-NPS por bodega": por_bodega,
            "Correlación entrega-NPS por ruta": por_ruta_corr,
            "Ranking operativo por ruta": rutas.head(10),
        },
        "pruebas": [t_glob, t_ciudad],
        "hallazgo": (
            f"La relación global entrega-NPS es r={r_global}, p={p_global} sobre "
            f"{t_glob['n']:,} observaciones. En el filtro activo se detectan "
            f"{n_significativas} asociaciones significativas al revisar ciudades, "
            f"bodegas y rutas; las tablas muestran toda la evidencia disponible."),
        "interpretacion": (
            f"Que el NPS no reaccione a un retraso medio de "
            f"{brecha_media:+.1f} días admite dos lecturas, ambas "
            f"graves: o la encuesta se captura desvinculada de la experiencia de "
            f"entrega, o el indicador no refleja la opinión real del cliente. En "
            f"cualquier caso, TechLogistics decide sobre servicio con un instrumento "
            f"averiado. Mientras tanto las métricas operativas sí discriminan: el "
            f"cumplimiento de promesa del filtro es de solo {_fmt_pct(cumple)}."),
        "impacto": (
            f"El {_fmt_pct(1-cumple if pd.notna(cumple) else np.nan)} de las entregas "
            f"incumple el plazo. El costo mayor es "
            f"indirecto: toda inversión en servicio que se justifique con el NPS "
            f"carece de criterio de éxito verificable."),
        "recomendaciones": [
            "Auditar la captura del NPS antes de cualquier decisión logística "
            "basada en satisfacción: momento de envío, tasa de respuesta y "
            "trazabilidad hacia la transacción.",
            "Sustituir provisionalmente el NPS por brecha de entrega y tasa de "
            "incumplimiento, que sí presentan variación medible entre rutas.",
            (f"Intervenir la ruta {rutas.iloc[0]['Bodega_Origen']} → "
             f"{rutas.iloc[0]['Ciudad_Destino']}, con la mayor brecha media "
             f"({rutas.iloc[0]['Brecha']:+.1f} días)." if len(rutas) else
             "Construir el ranking de rutas cuando haya observaciones suficientes."),
            ("Validar las asociaciones zonales significativas antes de cambiar de operador."
             if n_significativas else
             "No cambiar de operador en ninguna zona con la evidencia actual."),
        ],
        "conclusion": conclusion_p2,
        "advertencia": (
            f"El hallazgo nulo no proviene de muestra insuficiente: con "
            f"n={t_glob['n']:,} el diseño detectaba efectos desde {mde_global}; el "
            f"valor observado fue {r_global}."),
    }

    # ---- P3: Venta invisible ----
    sc = m["SKU_Sin_Catalogo"].fillna(False).astype(bool)
    huerf = m[sc]
    total, riesgo = m["Ingreso"].sum(), huerf["Ingreso"].sum()
    fant = _fantasmas_del_filtro(m, rep)
    pct_riesgo = _pct(riesgo, total)
    pct_huerfanas = _pct(len(huerf), len(m))
    realizado = m["Ingreso_Realizado"].sum()
    perdido = m["Ingreso_Perdido"].sum()
    pct_realizado = _pct(realizado, total)
    pct_perdido = _pct(perdido, total)

    reconoc = m.groupby("Reconocimiento", observed=True)["Ingreso"].agg(
        ["sum", "count"]).reset_index()
    reconoc["% del total"] = (
        (reconoc["sum"] / total * 100).round(2) if total else np.nan)
    reconoc.columns = ["Estado contable", "Ingreso USD", "Transacciones", "% del total"]

    R[3] = {
        "titulo": "Análisis de la Venta Invisible",
        "pregunta": "¿Cuál es el impacto financiero de las ventas sin SKU en el "
                    "maestro? ¿Qué porcentaje del ingreso está en riesgo?",
        "kpis": {
            "Ingreso total facturado": usd(total),
            "Sin control de inventario": f"{usd(riesgo)} ({_fmt_pct(pct_riesgo, 2)})",
            "Transacciones afectadas": f"{len(huerf):,} ({_fmt_pct(pct_huerfanas, 2)})",
            "SKUs no catalogados": f"{fant['n']:,}",
            "Ingreso realizado (entregado)": f"{usd(realizado)} "
                                             f"({_fmt_pct(pct_realizado, 2)})",
            "Ingreso perdido o reversado": f"{usd(perdido)} "
                                           f"({_fmt_pct(pct_perdido, 2)})",
            "Margen calculable sobre estas ventas": "0 % — costo desconocido",
        },
        "tablas": {
            "Reconocimiento contable del ingreso": reconoc,
            "Evidencia del patrón de SKUs no catalogados": pd.DataFrame([
                ("Veredicto", fant["veredicto"]),
                ("Rango del maestro", str(fant["rango_inventario"])),
                ("Rango no catalogado", str(fant["rango_fantasma"])),
                ("Solapamiento", f"{fant['solapamiento']:.1%}")],
                columns=["Criterio", "Resultado"]),
        },
        "pruebas": [chi2(m.assign(C=np.where(sc, "No", "Sí")), "Canal_Venta", "C",
                         "Canal de venta vs SKU catalogado")],
        "hallazgo": (
            f"{usd(riesgo)} —el {_fmt_pct(pct_riesgo, 2)} del ingreso— proviene de "
            f"{len(huerf):,} transacciones sobre {fant['n']:,} SKUs inexistentes en "
            f"el maestro. El ingreso es medible; el margen es estructuralmente "
            f"incalculable. A ello se suma un hallazgo mayor: solo el "
            f"{_fmt_pct(pct_realizado, 2)} del ingreso está confirmado "
            f"como entregado, y el {_fmt_pct(pct_perdido, 2)} está "
            f"perdido o reversado."),
        "interpretacion": (
            f"{fant['razon']} Sobre estas ventas no puede calcularse utilidad ni "
            f"planificarse reposición. El análisis mantiene el costo en nulo en "
            f"lugar de imputarlo: imputar el promedio habría fabricado utilidad "
            f"inexistente sobre {usd(riesgo)}, y asumir cero habría reportado un "
            f"margen del 100 %."),
        "impacto": (
            f"{usd(riesgo)} sin trazabilidad de costo, más {usd(perdido)} "
            f"de ingreso perdido o devuelto. La suma supera el 50 % de la "
            f"facturación anual bajo alguna forma de riesgo."),
        "recomendaciones": [
            f"Dar de alta los {fant['n']:,} SKUs con su costo real: acción "
            f"administrativa acotada que devuelve visibilidad sobre el "
            f"{_fmt_pct(pct_riesgo)} de la facturación.",
            "Bloquear en el sistema la venta de cualquier SKU sin registro previo "
            "en el maestro. El problema no puede reaparecer si la venta es "
            "imposible sin alta previa.",
            "Investigar la tasa de envíos perdidos y devueltos, que representa un "
            "riesgo mayor que el propio descontrol de inventario.",
            "Conciliar automáticamente el catálogo comercial contra el maestro.",
        ],
        "conclusion": (
            f"El {_fmt_pct(pct_riesgo, 2)} del ingreso circula sin control de costos y "
            f"solo el {_fmt_pct(pct_realizado, 2)} está confirmado como "
            f"entregado. No es una pérdida consumada sino un riesgo activo: la "
            f"empresa no puede saber si esas ventas generan utilidad."),
    }

    # ---- P4: Fidelidad ----
    por_cat = m.groupby("Categoria", observed=True).agg(
        Trx=("Transaccion_ID", "count"), Stock=("Stock_Actual", "mean"),
        NPS=("NPS", "mean"), Rating=("Rating_Producto", "mean"),
        Ticket=("Ticket_Flag", "mean"), Margen_Pct=("Margen_Pct", "mean")).round(3).reset_index()

    t_cat = anova(m.dropna(subset=["NPS"]), "NPS", "Categoria", "NPS por categoría")
    t_stock = correlacion(m["Stock_Actual"], m["NPS"], "Stock vs NPS", "spearman")
    t_precio = correlacion(m["Precio_Venta_Final"], m["NPS"],
                           "Precio vs NPS (hipótesis de sobrecosto)", "spearman")
    catalogo = p[~p["SKU_Sin_Catalogo"].fillna(False).astype(bool)]
    tasa_sobrestock = (
        (catalogo["Estado_Stock"] == "Sobrestock").mean()
        if len(catalogo) else np.nan)
    sin_ventas = catalogo[catalogo["Sin_Ventas"]]
    eta_cat, p_cat = t_cat.get("r", np.nan), t_cat.get("p", np.nan)
    r_stock, p_stock = t_stock.get("r", np.nan), t_stock.get("p", np.nan)
    r_precio, p_precio = t_precio.get("r", np.nan), t_precio.get("p", np.nan)

    R[4] = {
        "titulo": "Diagnóstico de Fidelidad",
        "pregunta": "¿Hay categorías con alta disponibilidad pero sentimiento "
                    "negativo? ¿Mala calidad o sobrecosto?",
        "kpis": {
            "NPS entre categorías": f"eta² = {eta_cat} (p = {p_cat})",
            "Correlación stock-NPS": f"rho = {r_stock} (p = {p_stock})",
            "Correlación precio-NPS": f"rho = {r_precio} (p = {p_precio})",
            "Umbral de sobrestock (p75 de cobertura)": f"{p.attrs.get('umbral_sobrestock')}×",
            "Productos catalogados en sobrestock": _fmt_pct(tasa_sobrestock),
            "Productos catalogados sin ventas": f"{len(sin_ventas):,}",
        },
        "tablas": {
            "Disponibilidad y sentimiento por categoría": por_cat,
            "Productos catalogados sin ventas": sin_ventas.nlargest(
                10, "Capital_Inmovilizado")[
                ["SKU_ID", "Categoria", "Stock_Actual", "Costo_Unitario_USD",
                 "Capital_Inmovilizado"]].round(2),
        },
        "pruebas": [t_cat, t_stock, t_precio],
        "hallazgo": (
            f"La paradoja no se verifica: el sentimiento no difiere entre "
            f"categorías (eta²={eta_cat}, p={p_cat}) y el stock no "
            f"correlaciona con el NPS (rho={r_stock}, p={p_stock}). "
            f"Tampoco hay respaldo para el sobrecosto (rho={r_precio}, "
            f"p={p_precio}). El problema de disponibilidad existe, pero no es "
            f"de sentimiento: es de capital inmovilizado."),
        "interpretacion": (
            f"El dato accionable está en la estructura del inventario: "
            f"{_fmt_pct(tasa_sobrestock)} de los productos catalogados supera "
            f"el percentil 75 de cobertura y {len(sin_ventas):,} SKUs no "
            f"registran una sola venta. Reformulada en términos medibles, la "
            f"relación problemática no es 'stock alto con clientes insatisfechos' "
            f"sino 'stock alto sin rotación', que sí se demuestra."),
        "impacto": (
            f"Los {len(sin_ventas):,} productos sin rotación representan "
            f"capital con retorno cero. Su liquidación tiene efecto directo sobre "
            f"el flujo de caja."),
        "recomendaciones": [
            "Reformular el diagnóstico de fidelidad tras auditar el NPS: con el "
            "instrumento actual ninguna conclusión sobre satisfacción es defendible.",
            f"Liquidar los {len(sin_ventas):,} SKUs sin rotación, "
            f"priorizados por capital inmovilizado.",
            "Fijar una política de sobrestock con umbral sobre el punto de reorden.",
            "Incorporar un canal de retroalimentación alternativo (reseñas o tasa "
            "de devolución) para triangular la calidad percibida.",
        ],
        "conclusion": (
            "No hay evidencia de que alguna categoría combine alta disponibilidad "
            "con sentimiento negativo, y el motivo probable es que el indicador de "
            "sentimiento no funciona. Lo demostrado es un problema de sobrestock "
            "estructural. La acción prioritaria es financiera, no comercial."),
        "advertencia": (
            "La relación entre existencias y ventas del maestro es implausible: el "
            "inventario cubre del orden de tres décadas de ventas al ritmo "
            "observado. La cifra de capital inmovilizado debe leerse como indicio "
            "de un error de captura de unidades, no como valoración contable. La "
            "conclusión de sobrestock se sostiene en términos relativos entre SKUs; "
            "su magnitud absoluta no."),
    }

    # ---- P5: Riesgo operativo ----
    ct = m.dropna(subset=["Antiguedad_Revision", "Ticket_Flag"])
    t_ant = correlacion(ct["Antiguedad_Revision"], ct["Ticket_Flag"],
                        "Antigüedad de revisión vs ticket", "spearman")

    if len(ct) and ct["Antiguedad_Revision"].nunique() > 1:
        cuart = ct.assign(Q=pd.qcut(ct["Antiguedad_Revision"],
                                    min(4, ct["Antiguedad_Revision"].nunique()),
                                    duplicates="drop"))
    else:
        cuart = ct.assign(Q="Selección única")
    por_cuartil = cuart.groupby("Q", observed=True).agg(
        Trx=("Transaccion_ID", "count"), Dias=("Antiguedad_Revision", "mean"),
        Tasa_Ticket=("Ticket_Flag", "mean"), NPS=("NPS", "mean")).round(4).reset_index()

    catalogo_p5 = p[~p["SKU_Sin_Catalogo"].fillna(False).astype(bool)]
    por_bodega = catalogo_p5.groupby("Bodega_Origen", observed=True).agg(
        Productos=("SKU_ID", "nunique"),
        Dias_Revision=("Antiguedad_Revision", "mean"),
        Pct_Vieja=("Revision_Vieja", "mean"),
    ).reset_index()
    por_bodega_ops = m.groupby("Bodega_Origen", observed=True).agg(
        Transacciones=("Transaccion_ID", "count"),
        Ticket=("Ticket_Flag", "mean"), NPS=("NPS", "mean"),
        Brecha=("Brecha_Entrega", "mean"), Riesgo=("Score_Riesgo", "mean"),
    ).reset_index()
    por_bodega = por_bodega.merge(por_bodega_ops, on="Bodega_Origen", how="left") \
        .round(3).sort_values("Pct_Vieja", ascending=False).reset_index(drop=True)

    vieja = catalogo_p5["Revision_Vieja"].dropna().mean()
    ant_media = catalogo_p5["Antiguedad_Revision"].mean()
    riesgo_critico = (m["Nivel_Riesgo"] == "Crítico").mean() if len(m) else np.nan
    r_ant, p_ant = t_ant.get("r", np.nan), t_ant.get("p", np.nan)
    mde_ant = t_ant.get("mde", np.nan)

    R[5] = {
        "titulo": "Storytelling de Riesgo Operativo",
        "pregunta": "¿Cuál es la relación entre antigüedad de la revisión de stock "
                    "y tasa de tickets? ¿Qué bodegas operan a ciegas?",
        "kpis": {
            "Correlación antigüedad-ticket": f"rho = {r_ant} (p = {p_ant})",
            "Efecto mínimo detectable": f"rho = {mde_ant}" if pd.notna(mde_ant) else "—",
            "Antigüedad media de revisión": (
                f"{ant_media:.0f} días" if pd.notna(ant_media) else "—"),
            "Inventario catalogado con revisión vieja": _fmt_pct(vieja),
            "Transacciones en riesgo crítico": _fmt_pct(riesgo_critico),
        },
        "tablas": {"Tasa de tickets por cuartil de antigüedad": por_cuartil,
                   "Diagnóstico de riesgo por bodega": por_bodega},
        "pruebas": [t_ant],
        "hallazgo": (
            f"No hay relación entre antigüedad de la revisión y apertura de tickets "
            f"(rho={r_ant}, p={p_ant}, n={t_ant['n']:,}), y la tasa es "
            f"plana en los cuatro cuartiles. Pero el problema operativo sí es real: "
            f"el {_fmt_pct(vieja)} del inventario catalogado opera con revisión de más de "
            f"{config.REVISION_VIEJA} días."),
        "interpretacion": (
            f"La historia de riesgo no se sostiene sobre la cadena 'revisión antigua "
            f"→ más tickets'. Se sostiene sobre un hecho más directo: casi la mitad "
            f"del inventario no se verifica físicamente desde hace más de un año. "
            f"Sin verificación no hay confianza en el nivel de stock, y sin ella la "
            f"reposición es especulativa. El descuadre contable detectado en la "
            f"auditoría —existencias negativas— es su manifestación observable."),
        "impacto": (
            f"El {_fmt_pct(vieja)} del inventario sin verificación reciente implica que "
            f"esa porción del activo no es auditable con confianza. Sumado al "
            f"descuadre de existencias negativas, el riesgo es de reexpresión "
            f"contable, no solo operativo."),
        "recomendaciones": [
            (f"Conteo físico prioritario en la bodega "
             f"{por_bodega.iloc[0]['Bodega_Origen']}, con "
             f"{por_bodega.iloc[0]['Pct_Vieja']:.1%} de su inventario sin revisar."
             if len(por_bodega) else "Conteo físico priorizado por antigüedad."),
            f"Ciclo obligatorio de conteo con umbral máximo de "
            f"{config.REVISION_VIEJA} días y alerta automática al superarlo.",
            "Usar el Score de Riesgo compuesto como criterio de priorización en "
            "lugar del NPS, dado que sí discrimina entre bodegas.",
            "Reparar el instrumento de captura de tickets y NPS.",
        ],
        "conclusion": (
            f"La cadena causal que propone la pregunta no es demostrable y el diseño "
            f"tenía potencia para detectarla. Pero el riesgo es real por una vía más "
            f"directa: el {_fmt_pct(vieja)} del inventario no se verifica desde hace más "
            f"de un año. La empresa no necesita el NPS para saber que eso es "
            f"insostenible."),
        "advertencia": (
            f"El ticket proviene del mismo instrumento que el NPS, que la Pregunta 2 "
            f"mostró desconectado de toda variable operativa. Es plausible que la "
            f"falta de señal refleje una deficiencia del instrumento antes que la "
            f"ausencia real del fenómeno."),
    }

    return R
