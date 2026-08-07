"""Módulo de IA — genera diagnóstico ejecutivo con Groq (Llama-3).

Si no hay credencial configurada o la API falla, entrega un diagnóstico de
respaldo calculado directamente de los datos, para que el dashboard nunca se
rompa frente al usuario.
"""

import os

import pandas as pd
import requests

import config


def _resumen_estadistico(f):
    """Condensa el subconjunto filtrado en un resumen apto para el prompt."""
    partes = [f"Transacciones: {len(f):,}"]
    if "Ingreso" in f:
        partes.append(f"Ingreso total: US$ {f['Ingreso'].sum():,.0f}")
    if "Margen_Negativo" in f:
        t = f["Margen_Negativo"].dropna().mean()
        if pd.notna(t):
            partes.append(f"Ventas con margen negativo: {t:.1%}")
    if "Cumple_Promesa" in f:
        c = f["Cumple_Promesa"].dropna().mean()
        if pd.notna(c):
            partes.append(f"Cumplimiento de entrega: {c:.1%}")
    if "NPS" in f:
        n = f["NPS"].dropna().mean()
        if pd.notna(n):
            partes.append(f"NPS promedio: {n:+.1f}")
    if "SKU_Sin_Catalogo" in f:
        s = f["SKU_Sin_Catalogo"].fillna(False).mean()
        partes.append(f"Ventas sin SKU catalogado: {s:.1%}")
    return "\n".join(partes)


def _respaldo(f):
    """Diagnóstico determinístico cuando la API no está disponible.

    Se calcula directamente de los datos filtrados, de modo que el dashboard
    siempre entrega algo útil aunque falle la conexión con Groq.
    """
    resumen = _resumen_estadistico(f)
    tasa_neg = f["Margen_Negativo"].dropna().mean() if "Margen_Negativo" in f else None
    cumple = f["Cumple_Promesa"].dropna().mean() if "Cumple_Promesa" in f else None

    diagnostico = (
        f"Sobre las {len(f):,} transacciones seleccionadas, el ingreso asciende a "
        f"US$ {f['Ingreso'].sum():,.0f}." if "Ingreso" in f else "Datos insuficientes."
    )
    riesgos = []
    if pd.notna(tasa_neg) and tasa_neg > 0.1:
        riesgos.append(f"el {tasa_neg:.1%} de las ventas se factura con margen negativo")
    if pd.notna(cumple) and cumple < 0.6:
        riesgos.append(f"solo el {cumple:.1%} de las entregas cumple el plazo prometido")
    texto_riesgos = ("Se identifican los siguientes riesgos: " + "; ".join(riesgos) + "."
                     if riesgos else "No se detectan riesgos que superen el umbral configurado.")

    return (
        f"**Diagnóstico ejecutivo** (generado sin conexión a la API de IA)\n\n"
        f"{diagnostico}\n\n"
        f"**Riesgos**\n\n{texto_riesgos}\n\n"
        f"**Recomendaciones**\n\nRevisar la política de precios en el segmento "
        f"filtrado y priorizar la verificación de inventario en las bodegas con "
        f"mayor antigüedad de revisión.\n\n"
        f"*Datos base:*\n```\n{resumen}\n```"
    )


def _obtener_api_key():
    """Busca la credencial en variables de entorno o en secrets de Streamlit."""
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    try:
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


def generar_diagnostico(f):
    """Genera un diagnóstico de tres párrafos con Llama-3 vía Groq.

    Args:
        f: DataFrame filtrado desde el dashboard.

    Returns:
        Texto en Markdown con diagnóstico, riesgos y recomendaciones. Si la API
        no está disponible o falla, devuelve el respaldo determinístico.
    """
    api_key = _obtener_api_key()
    if not api_key:
        return _respaldo(f) + "\n\n*(Sin GROQ_API_KEY configurada.)*"

    resumen = _resumen_estadistico(f)
    prompt = (
        "Eres un consultor senior de datos analizando TechLogistics S.A.S., un "
        "retailer tecnológico. A partir de este resumen estadístico de las "
        "transacciones filtradas:\n\n"
        f"{resumen}\n\n"
        "Escribe exactamente tres párrafos cortos en español, en este orden: "
        "(1) Diagnóstico ejecutivo, (2) Riesgos, (3) Recomendaciones estratégicas. "
        "Sé directo, cuantitativo y evita relleno."
    )

    try:
        respuesta = requests.post(
            config.GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"},
            json={
                "model": config.MODELO_IA,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3, "max_tokens": 600,
            },
            timeout=20,
        )
        respuesta.raise_for_status()
        return respuesta.json()["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        return _respaldo(f) + f"\n\n*(La API de Groq falló: {e}. Se muestra el respaldo.)*"
    except (KeyError, IndexError):
        return _respaldo(f) + "\n\n*(Respuesta inesperada de la API. Se muestra el respaldo.)*"
