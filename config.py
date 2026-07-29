"""Configuración del proyecto TechLogistics — Challenge 02, EAFIT.

Concentra rutas, mapas de normalización y umbrales para que todos los criterios
de limpieza sean auditables desde un solo archivo.
"""

from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
REPORTS = BASE / "reports"

ARCHIVOS = {
    "inventario": "inventario_central_v2.csv",
    "transacciones": "transacciones_logistica_v2.csv",
    "feedback": "feedback_clientes_v2.csv",
}

# Texto que representa un nulo en cualquier columna.
NULOS = ["", "nan", "NaN", "None", "NULL", "N/A", "n/a", "-", "---"]

# Valores imposibles que el sistema origen usa para codificar "sin dato".
# Se detectan por su repetición exacta, lo que los distingue de un atípico real.
CENTINELAS = {
    "transacciones": {"Cantidad_Vendida": [-5], "Tiempo_Entrega_Real": [999]},
    "feedback": {"Rating_Producto": [99], "Rating_Logistica": [99]},
}

# Formas canónicas de cada categórica. La comparación se hace en minúsculas.
MAPAS = {
    "inventario": {
        "Categoria": {
            "smartphones": "Smartphones", "smart-phone": "Smartphones",
            "laptops": "Laptops", "laptop": "Laptops",
            "monitores": "Monitores", "tablets": "Tablets",
            "accesorios": "Accesorios", "???": "No Clasificado",
        },
        "Bodega_Origen": {
            "norte": "Norte", "sur": "Sur", "occidente": "Occidente",
            "zona_franca": "Zona Franca", "bod-ext-99": "Externa No Identificada",
        },
    },
    "transacciones": {
        "Ciudad_Destino": {
            "medellín": "Medellín", "med": "Medellín",
            "bogotá": "Bogotá", "bog": "Bogotá",
            "cali": "Cali", "barranquilla": "Barranquilla",
            "bucaramanga": "Bucaramanga",
            # 'Ventas_Web' no es una ciudad sino un canal: se reetiqueta para no
            # contaminar el análisis geográfico de la Pregunta 2.
            "ventas_web": "Destino No Especificado",
        },
    },
    "feedback": {
        "Recomienda_Marca": {"si": "Sí", "no": "No", "maybe": "Tal vez"},
        "Ticket_Soporte_Abierto": {"sí": "Sí", "1": "Sí", "no": "No", "0": "No"},
    },
}

# Lead time: la columna mezcla enteros, rangos y etiquetas. Supuestos declarados.
LEAD_TIME = {"inmediato": 1.0, "25-30 días": 27.5}

# Dominio válido de cada variable: (mínimo, máximo).
RANGOS = {
    "inventario": {
        "Stock_Actual": (0, 100_000),
        "Costo_Unitario_USD": (1, 20_000),
        "Lead_Time_Dias": (0, 180),
    },
    "transacciones": {
        "Cantidad_Vendida": (1, 1_000),
        "Precio_Venta_Final": (0.01, 50_000),
        "Tiempo_Entrega_Real": (0, 120),
    },
    "feedback": {
        "Rating_Producto": (1, 5),
        "Rating_Logistica": (1, 5),
        "Edad_Cliente": (18, 100),
        "Satisfaccion_NPS": (-100, 100),
    },
}

# Estado del envío traducido a tratamiento contable: una venta facturada no es
# ingreso realizado hasta que la mercancía llega a destino.
RECONOCIMIENTO = {
    "Entregado": "Realizado",
    "Retrasado": "En Tránsito", "En Camino": "En Tránsito",
    "Devuelto": "Reversado", "Perdido": "Perdido",
}

ALPHA = 0.05            # Nivel de significancia.
TOLERANCIA_ENTREGA = 2  # Días de holgura admitidos frente al plazo prometido.
REVISION_VIEJA = 365    # Días sin conteo físico que definen "operar a ciegas".
N_MINIMO = 30           # Observaciones mínimas por grupo (Teorema Central del Límite).
CORTE = "2026-02-04"    # Fecha de corte fija, para que el análisis sea reproducible.

COLORES = ["#0F4C81", "#2E8B8B", "#E8A33D", "#C1444F", "#7B6BA8", "#3D8B5F"]

MODELO_IA = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
