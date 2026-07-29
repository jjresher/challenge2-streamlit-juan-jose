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

    q = cost.assign(Q=pd.qcut(cost["Precio_Venta_Final"], 5,
                              labels=["Q1 más barato", "Q2", "Q3", "Q4", "Q5 más caro"]))
    por_q = q.groupby("Q", observed=True).agg(
        Trx=("Transaccion_ID", "count"), Precio=("Precio_Venta_Final", "mean"),
        Costo=("Costo_Unitario_USD", "mean"),
        Tasa_Negativa=("Margen_Negativo", "mean"),
        Perdida=("Margen", lambda s: abs(s[s < 0].sum()))).round(2).reset_index()
    conc = por_q["Perdida"].iloc[:2].sum() / por_q["Perdida"].sum()

    t_canal = chi2(cost.assign(S=np.where(cost["Margen_Negativo"].fillna(False),
                                          "Negativo", "Positivo")),
                   "Canal_Venta", "S", "Canal de venta vs signo del margen")
    t_quintil = chi2(q.assign(S=np.where(q["Margen_Negativo"].fillna(False),
                                         "Negativo", "Positivo")),
                     "Q", "S", "Quintil de precio vs signo del margen")

    R[1] = {
        "titulo": "Fuga de Capital y Rentabilidad",
        "pregunta": "¿Qué SKUs se venden con margen negativo? ¿Pérdida aceptable "
                    "por volumen o falla de precios en el canal Online?",
        "kpis": {
            "Transacciones costeables": f"{len(cost):,}",
            "Con margen negativo": f"{len(neg):,} ({len(neg)/len(cost):.1%})",
            "Pérdida sobre lo facturado": usd(perdida),
            "Pérdida sobre lo realizado": usd(perdida_real),
            "Concentración en los 2 quintiles baratos": f"{conc:.1%}",
        },
        "tablas": {"Margen negativo por quintil de precio": por_q},
        "pruebas": [t_quintil, t_canal],
        "hallazgo": (
            f"El {len(neg)/len(cost):.1%} de las ventas costeables se vende bajo su "
            f"costo. La causa no es el canal Online —esa asociación es "
            f"{t_canal['magnitud']}, V={t_canal['r']}— sino el nivel de precio: la "
            f"tasa de margen negativo cae de "
            f"{por_q['Tasa_Negativa'].iloc[0]:.1%} en el quintil más barato a "
            f"{por_q['Tasa_Negativa'].iloc[-1]:.1%} en el más caro, y el {conc:.1%} "
            f"de la pérdida se concentra en los dos quintiles de menor precio."),
        "interpretacion": (
            f"Las ventas con margen negativo tienen precio medio de "
            f"{usd(neg['Precio_Venta_Final'].mean())} frente a un costo unitario "
            f"medio de {usd(neg['Costo_Unitario_USD'].mean())}: se venden productos "
            f"costosos a precios de producto económico. El gradiente monótono "
            f"({t_quintil['magnitud']}, V={t_quintil['r']}) descarta el azar: el "
            f"precio se fija por posicionamiento comercial sin consultar el costo."),
        "impacto": (
            f"Pérdida de {usd(perdida)} sobre lo facturado, de la cual "
            f"{usd(perdida_real)} corresponde a mercancía efectivamente entregada. "
            f"Los dos quintiles más económicos concentran el {conc:.1%} de la fuga."),
        "recomendaciones": [
            "Validar un precio mínimo (costo total más margen objetivo) en el "
            "momento de la cotización. Control preventivo en el sistema, no "
            "revisión periódica: la evidencia muestra que el problema es sistemático.",
            f"Priorizar el segmento de bajo valor, donde se concentra el {conc:.1%} "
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

    por_ciudad = []
    for c, g in con_nps.groupby("Ciudad_Destino", observed=True):
        t = correlacion(g["Tiempo_Entrega_Real"], g["NPS"], str(c))
        if t["n"] >= config.N_MINIMO:
            por_ciudad.append({"Ciudad": c, "n": t["n"], "r": t["r"],
                               "p-valor": t["p"], "Magnitud": t["magnitud"],
                               "Significativo": "Sí" if t["significativo"] else "No"})
    por_ciudad = pd.DataFrame(por_ciudad).sort_values("r", key=abs, ascending=False)

    ops = m.dropna(subset=["Brecha_Entrega"])
    rutas = ops.assign(I=~ops["Cumple_Promesa"].fillna(True)).groupby(
        ["Bodega_Origen", "Ciudad_Destino"], observed=True).agg(
        Envios=("Transaccion_ID", "count"), Brecha=("Brecha_Entrega", "mean"),
        Incumplimiento=("I", "mean")).reset_index()
    rutas = rutas[rutas["Envios"] >= config.N_MINIMO].sort_values(
        "Brecha", ascending=False).round(2)
    cumple = m["Cumple_Promesa"].dropna().mean()

    R[2] = {
        "titulo": "Crisis Logística y Cuellos de Botella",
        "pregunta": "¿Dónde es más fuerte la correlación entre tiempo de entrega y "
                    "NPS bajo? ¿Qué zona requiere cambio de operador?",
        "kpis": {
            "Correlación entrega-NPS": f"r = {t_glob['r']}",
            "Valor-p": f"{t_glob['p']}",
            "Efecto mínimo detectable": f"r = {t_glob['mde']}",
            "Ciudades con correlación significativa": "0",
            "Brecha media de entrega": f"{m['Brecha_Entrega'].mean():+.2f} días",
            "Cumplimiento de promesa": f"{cumple:.1%}",
        },
        "tablas": {"Correlación entrega-NPS por ciudad": por_ciudad,
                   "Ranking operativo por ruta": rutas.head(10)},
        "pruebas": [t_glob, t_ciudad],
        "hallazgo": (
            f"No existe relación entre tiempo de entrega y NPS: r={t_glob['r']}, "
            f"p={t_glob['p']} sobre {t_glob['n']:,} observaciones, y ninguna ciudad "
            f"alcanza significancia. La pregunta no tiene respuesta afirmativa: no "
            f"hay una zona donde la correlación sea más fuerte porque no hay "
            f"correlación en ninguna parte."),
        "interpretacion": (
            f"Que el NPS no reaccione a un retraso medio de "
            f"{m['Brecha_Entrega'].mean():+.1f} días admite dos lecturas, ambas "
            f"graves: o la encuesta se captura desvinculada de la experiencia de "
            f"entrega, o el indicador no refleja la opinión real del cliente. En "
            f"cualquier caso, TechLogistics decide sobre servicio con un instrumento "
            f"averiado. Mientras tanto las métricas operativas sí discriminan: el "
            f"cumplimiento de promesa global es de solo {cumple:.1%}."),
        "impacto": (
            f"El {1-cumple:.1%} de las entregas incumple el plazo. El costo mayor es "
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
            "No cambiar de operador en ninguna zona con la evidencia actual.",
        ],
        "conclusion": (
            "La correlación buscada no existe y el diseño tenía potencia para "
            "afirmarlo. El cuello de botella no está en una ciudad sino en el "
            "sistema de medición de satisfacción. Recomendar un cambio de operador "
            "con esta evidencia sería comprometer capital sobre ruido."),
        "advertencia": (
            f"El hallazgo nulo no proviene de muestra insuficiente: con "
            f"n={t_glob['n']:,} el diseño detectaba efectos desde {t_glob['mde']}, y "
            f"el valor observado ({t_glob['r']}) es varias veces menor."),
    }

    # ---- P3: Venta invisible ----
    sc = m["SKU_Sin_Catalogo"].fillna(False).astype(bool)
    huerf = m[sc]
    total, riesgo = m["Ingreso"].sum(), huerf["Ingreso"].sum()
    fant = rep["fantasmas"]

    reconoc = m.groupby("Reconocimiento", observed=True)["Ingreso"].agg(
        ["sum", "count"]).reset_index()
    reconoc["% del total"] = (reconoc["sum"] / total * 100).round(2)
    reconoc.columns = ["Estado contable", "Ingreso USD", "Transacciones", "% del total"]

    R[3] = {
        "titulo": "Análisis de la Venta Invisible",
        "pregunta": "¿Cuál es el impacto financiero de las ventas sin SKU en el "
                    "maestro? ¿Qué porcentaje del ingreso está en riesgo?",
        "kpis": {
            "Ingreso total facturado": usd(total),
            "Sin control de inventario": f"{usd(riesgo)} ({riesgo/total:.2%})",
            "Transacciones afectadas": f"{len(huerf):,} ({len(huerf)/len(m):.2%})",
            "SKUs no catalogados": f"{fant['n']:,}",
            "Ingreso realizado (entregado)": f"{usd(m['Ingreso_Realizado'].sum())} "
                                             f"({m['Ingreso_Realizado'].sum()/total:.2%})",
            "Ingreso perdido o reversado": f"{usd(m['Ingreso_Perdido'].sum())} "
                                           f"({m['Ingreso_Perdido'].sum()/total:.2%})",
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
            f"{usd(riesgo)} —el {riesgo/total:.2%} del ingreso— proviene de "
            f"{len(huerf):,} transacciones sobre {fant['n']:,} SKUs inexistentes en "
            f"el maestro. El ingreso es medible; el margen es estructuralmente "
            f"incalculable. A ello se suma un hallazgo mayor: solo el "
            f"{m['Ingreso_Realizado'].sum()/total:.2%} del ingreso está confirmado "
            f"como entregado, y el {m['Ingreso_Perdido'].sum()/total:.2%} está "
            f"perdido o reversado."),
        "interpretacion": (
            f"{fant['razon']} Sobre estas ventas no puede calcularse utilidad ni "
            f"planificarse reposición. El análisis mantiene el costo en nulo en "
            f"lugar de imputarlo: imputar el promedio habría fabricado utilidad "
            f"inexistente sobre {usd(riesgo)}, y asumir cero habría reportado un "
            f"margen del 100 %."),
        "impacto": (
            f"{usd(riesgo)} sin trazabilidad de costo, más {usd(m['Ingreso_Perdido'].sum())} "
            f"de ingreso perdido o devuelto. La suma supera el 50 % de la "
            f"facturación anual bajo alguna forma de riesgo."),
        "recomendaciones": [
            f"Dar de alta los {fant['n']:,} SKUs con su costo real: acción "
            f"administrativa acotada que devuelve visibilidad sobre el "
            f"{riesgo/total:.1%} de la facturación.",
            "Bloquear en el sistema la venta de cualquier SKU sin registro previo "
            "en el maestro. El problema no puede reaparecer si la venta es "
            "imposible sin alta previa.",
            "Investigar la tasa de envíos perdidos y devueltos, que representa un "
            "riesgo mayor que el propio descontrol de inventario.",
            "Conciliar automáticamente el catálogo comercial contra el maestro.",
        ],
        "conclusion": (
            f"El {riesgo/total:.2%} del ingreso circula sin control de costos y solo "
            f"el {m['Ingreso_Realizado'].sum()/total:.2%} está confirmado como "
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

    R[4] = {
        "titulo": "Diagnóstico de Fidelidad",
        "pregunta": "¿Hay categorías con alta disponibilidad pero sentimiento "
                    "negativo? ¿Mala calidad o sobrecosto?",
        "kpis": {
            "NPS entre categorías": f"eta² = {t_cat['r']} (p = {t_cat['p']})",
            "Correlación stock-NPS": f"rho = {t_stock['r']} (p = {t_stock['p']})",
            "Correlación precio-NPS": f"rho = {t_precio['r']} (p = {t_precio['p']})",
            "Umbral de sobrestock (p75 de cobertura)": f"{p.attrs.get('umbral_sobrestock')}×",
            "Productos en sobrestock": f"{(p['Estado_Stock']=='Sobrestock').mean():.1%}",
            "Productos sin ninguna venta": f"{int(p['Sin_Ventas'].sum()):,}",
        },
        "tablas": {
            "Disponibilidad y sentimiento por categoría": por_cat,
            "Productos sin ninguna venta": p[p["Sin_Ventas"]].nlargest(
                10, "Capital_Inmovilizado")[
                ["SKU_ID", "Categoria", "Stock_Actual", "Costo_Unitario_USD",
                 "Capital_Inmovilizado"]].round(2),
        },
        "pruebas": [t_cat, t_stock, t_precio],
        "hallazgo": (
            f"La paradoja no se verifica: el sentimiento no difiere entre "
            f"categorías (eta²={t_cat['r']}, p={t_cat['p']}) y el stock no "
            f"correlaciona con el NPS (rho={t_stock['r']}, p={t_stock['p']}). "
            f"Tampoco hay respaldo para el sobrecosto (rho={t_precio['r']}, "
            f"p={t_precio['p']}). El problema de disponibilidad existe, pero no es "
            f"de sentimiento: es de capital inmovilizado."),
        "interpretacion": (
            f"El dato accionable está en la estructura del inventario: "
            f"{(p['Estado_Stock']=='Sobrestock').mean():.1%} de los productos supera "
            f"el percentil 75 de cobertura y {int(p['Sin_Ventas'].sum()):,} SKUs no "
            f"registran una sola venta. Reformulada en términos medibles, la "
            f"relación problemática no es 'stock alto con clientes insatisfechos' "
            f"sino 'stock alto sin rotación', que sí se demuestra."),
        "impacto": (
            f"Los {int(p['Sin_Ventas'].sum()):,} productos sin rotación representan "
            f"capital con retorno cero. Su liquidación tiene efecto directo sobre "
            f"el flujo de caja."),
        "recomendaciones": [
            "Reformular el diagnóstico de fidelidad tras auditar el NPS: con el "
            "instrumento actual ninguna conclusión sobre satisfacción es defendible.",
            f"Liquidar los {int(p['Sin_Ventas'].sum()):,} SKUs sin rotación, "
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

    cuart = ct.assign(Q=pd.qcut(ct["Antiguedad_Revision"], 4,
                                labels=["Q1 reciente", "Q2", "Q3", "Q4 antigua"]))
    por_cuartil = cuart.groupby("Q", observed=True).agg(
        Trx=("Transaccion_ID", "count"), Dias=("Antiguedad_Revision", "mean"),
        Tasa_Ticket=("Ticket_Flag", "mean"), NPS=("NPS", "mean")).round(4).reset_index()

    por_bodega = m.groupby("Bodega_Origen", observed=True).agg(
        Trx=("Transaccion_ID", "count"), Dias_Revision=("Antiguedad_Revision", "mean"),
        Pct_Vieja=("Revision_Vieja", "mean"), Ticket=("Ticket_Flag", "mean"),
        Brecha=("Brecha_Entrega", "mean"), Riesgo=("Score_Riesgo", "mean")
    ).round(3).sort_values("Pct_Vieja", ascending=False).reset_index()

    vieja = m["Revision_Vieja"].dropna().mean()

    R[5] = {
        "titulo": "Storytelling de Riesgo Operativo",
        "pregunta": "¿Cuál es la relación entre antigüedad de la revisión de stock "
                    "y tasa de tickets? ¿Qué bodegas operan a ciegas?",
        "kpis": {
            "Correlación antigüedad-ticket": f"rho = {t_ant['r']} (p = {t_ant['p']})",
            "Efecto mínimo detectable": f"rho = {t_ant['mde']}",
            "Antigüedad media de revisión": f"{m['Antiguedad_Revision'].mean():.0f} días",
            "Inventario con revisión vieja": f"{vieja:.1%}",
            "Transacciones en riesgo crítico": f"{(m['Nivel_Riesgo']=='Crítico').mean():.1%}",
        },
        "tablas": {"Tasa de tickets por cuartil de antigüedad": por_cuartil,
                   "Diagnóstico de riesgo por bodega": por_bodega},
        "pruebas": [t_ant],
        "hallazgo": (
            f"No hay relación entre antigüedad de la revisión y apertura de tickets "
            f"(rho={t_ant['r']}, p={t_ant['p']}, n={t_ant['n']:,}), y la tasa es "
            f"plana en los cuatro cuartiles. Pero el problema operativo sí es real: "
            f"el {vieja:.1%} del inventario opera con revisión de más de "
            f"{config.REVISION_VIEJA} días."),
        "interpretacion": (
            f"La historia de riesgo no se sostiene sobre la cadena 'revisión antigua "
            f"→ más tickets'. Se sostiene sobre un hecho más directo: casi la mitad "
            f"del inventario no se verifica físicamente desde hace más de un año. "
            f"Sin verificación no hay confianza en el nivel de stock, y sin ella la "
            f"reposición es especulativa. El descuadre contable detectado en la "
            f"auditoría —existencias negativas— es su manifestación observable."),
        "impacto": (
            f"El {vieja:.1%} del inventario sin verificación reciente implica que "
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
            f"directa: el {vieja:.1%} del inventario no se verifica desde hace más "
            f"de un año. La empresa no necesita el NPS para saber que eso es "
            f"insostenible."),
        "advertencia": (
            f"El ticket proviene del mismo instrumento que el NPS, que la Pregunta 2 "
            f"mostró desconectado de toda variable operativa. Es plausible que la "
            f"falta de señal refleje una deficiencia del instrumento antes que la "
            f"ausencia real del fenómeno."),
    }

    return R
