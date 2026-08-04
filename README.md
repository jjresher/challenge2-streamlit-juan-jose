# TechLogistics DSS — Challenge 02

Sistema de Soporte a la Decisión para TechLogistics S.A.S., un retailer
tecnológico (ficticio) con erosión de márgenes y caída de lealtad, cuyos tres
sistemas de origen (ERP de inventarios, logística y feedback) no comparten un
mismo lenguaje de datos. Este repositorio contiene la curaduría de datos
completa y el dashboard que convierte esa fragmentación en decisiones
accionables.

**App desplegada:** <<URL_APP_STREAMLIT>>

| Integrante | Cédula |
|---|---|
| Juan Jose Restrepo | 1193082063 |
| Luis Felipe Quesada | 1005755239 |
| Andrés Vélez Rendón | 1001371042 |

---

## 1. Resumen ejecutivo

TechLogistics factura US$ 75.348.218 pero sangra valor por tres vías
simultáneas: el 39,3 % de las ventas costeables se factura con margen
negativo (US$ 11,69 M, el 88,8 % concentrado en el segmento de precio bajo),
el 17,5 % del ingreso (US$ 13,15 M) proviene de 480 SKU sin registro en el
maestro de inventario, y el 47,3 % del inventario no recibe un conteo físico
hace más de un año, lo que ya produjo un descuadre contable detectado de
US$ 1,14 M en 60 productos. El Health Score subió de 83,6→100
(inventario), 89,2→95,6 (transacciones) y 87,8→100 (feedback) tras 28
decisiones de limpieza auditables, sin eliminar un solo registro. El NPS no
correlaciona con ninguna variable operativa medida, lo que compromete su uso
como criterio de decisión hasta que se audite el instrumento de captura.

## 2. Pregunta de negocio

El dashboard responde cinco preguntas de alta gerencia con evidencia
estadística (Pearson, Spearman, chi-cuadrado, ANOVA/Kruskal-Wallis) y su
tamaño de efecto, no solo su significancia:

1. **Fuga de capital** — ¿Qué SKUs se venden con margen negativo? ¿Es
   pérdida aceptable por volumen o falla de precios en el canal Online?
2. **Crisis logística** — ¿Dónde es más fuerte la correlación entre tiempo
   de entrega y NPS bajo? ¿Qué zona requiere cambio de operador?
3. **Venta invisible** — ¿Cuál es el impacto financiero de las ventas sin
   SKU en el maestro? ¿Qué porcentaje del ingreso está en riesgo?
4. **Diagnóstico de fidelidad** — ¿Hay categorías con alta disponibilidad
   pero sentimiento negativo? ¿Mala calidad o sobrecosto?
5. **Riesgo operativo** — ¿Cuál es la relación entre antigüedad de la
   revisión de stock y tasa de tickets? ¿Qué bodegas operan a ciegas?

## 3. Estructura del repositorio

```
challenge2-afj/
├── app.py                     # Dashboard Streamlit (4 pestañas)
├── config.py                  # Rutas, mapas de normalización, rangos, umbrales
├── limpieza.py                # Fase 1: auditoría, Health Score, Bitácora, limpieza
├── integracion.py             # Fase 2: merge, SKU fantasma, variables derivadas
├── analisis.py                # Fase 3: pruebas estadísticas, las 5 preguntas
├── graficos.py                # Evidencia visual de las 5 preguntas (Plotly)
├── ai_module.py               # Asesor IA — Groq/Llama-3 con respaldo determinístico
├── report.py                  # Generador alternativo del informe en PDF (reportlab)
├── test_logica.py             # Pruebas de pipeline, filtros límite y reporte
├── finalizar.sh               # Script de cierre: pruebas y verificaciones de entrega
├── requirements.txt
├── data/                      # Los 3 datasets de origen, sin modificar
│   ├── inventario_central_v2.csv
│   ├── transacciones_logistica_v2.csv
│   └── feedback_clientes_v2.csv
├── reports/
│   ├── informe_challenge_2.pdf    # ENTREGABLE — Documento de Hallazgos (LaTeX)
│   └── capturas/
│       ├── LEEME.txt          # Convención de nombres y guion de cada captura
│       ├── auditoria_1.png    # Pestaña de Auditoría (3 vistas)
│       ├── auditoria_2.png
│       ├── auditoria_3.png
│       ├── operaciones_1.png  # Pestaña de Operaciones (3 vistas)
│       ├── operaciones_2.png
│       ├── operaciones_3.png
│       ├── cliente_1.png      # Pestaña de Cliente (3 vistas)
│       ├── cliente_2.png
│       ├── cliente_3.png
│       └── ia_1.png           # Pestaña de Insights de IA
├── .streamlit/
│   └── secrets.toml.example   # Plantilla de credenciales (sin la clave real)
└── .devcontainer/
    └── devcontainer.json      # Entorno reproducible para Codespaces / Dev Containers
```

## 4. Cómo reproducir el análisis

```bash
git clone <URL-del-repositorio>
cd challenge2-afj

python -m venv .venv
source .venv/bin/activate        # .venv\Scripts\activate en Windows

pip install -r requirements.txt
```

**Configurar `GROQ_API_KEY`** (necesaria solo para el diagnóstico generado
por IA de la pestaña *Insights de IA*; el resto del dashboard funciona sin
ella):

- **Local:** copiar la plantilla y completar la clave real —
  `cp .streamlit/secrets.toml.example .streamlit/secrets.toml` — o exportarla
  como variable de entorno: `export GROQ_API_KEY="tu-key"`. `ai_module.py`
  resuelve primero la variable de entorno y después `st.secrets`.
- **Streamlit Community Cloud:** en el panel de la app, *Settings → Secrets*,
  pegar `GROQ_API_KEY = "tu-key"`. Nunca subir `secrets.toml` real al
  repositorio (ya está excluido por `.gitignore`).

**Ejecutar el dashboard:**

```bash
streamlit run app.py
```

**El informe de hallazgos** entregado es `reports/informe_challenge_2.pdf`,
compilado con LaTeX (pdfTeX). Esa es la fuente canónica del documento: es el
PDF que se entrega y el único versionado en `reports/`. Para regenerarlo se
recompila el fuente `.tex` del informe; las diez capturas que incrusta se
toman del dashboard siguiendo `reports/capturas/LEEME.txt`, que documenta la
convención de nombres (`<pestaña>_<n>.png`) y qué debe mostrar cada una.

`report.py` es un **generador alternativo** del mismo informe con `reportlab`,
construido sobre el pipeline del dashboard para que ninguna cifra se escriba a
mano. Se conserva porque documenta cómo se derivan las cifras del informe y
porque `test_logica.py` lo ejercita, pero su salida
(`reports/Informe_Hallazgos_TechLogistics.pdf`) está excluida por `.gitignore`
y **no** es el entregable:

```bash
python report.py     # genera el PDF alternativo, no versionado
```

**Correr las pruebas de lógica** (sin levantar Streamlit):

```bash
python test_logica.py
```

## 5. Principales hallazgos

| Hallazgo | Evidencia |
|---|---|
| Fuga de capital sistemática en el segmento de precio bajo, no en el canal Online | 39,3 % de ventas costeables con margen negativo; el canal no es significativo (V=0,04), el nivel de precio sí (88,8 % de la pérdida en los 2 quintiles más baratos); US$ 11,69 M sobre lo facturado |
| El NPS no reacciona a ninguna variable operativa medida | r≈0 entre tiempo de entrega y NPS (ninguna ciudad significativa), eta²≈0 entre categoría y NPS, rho≈0 entre stock y NPS; el diseño tenía potencia para detectar efectos mucho menores |
| 17,5 % del ingreso circula sin control de costos | US$ 13,15 M en 480 SKU vendidos sin registro en el maestro de inventario; costo dejado deliberadamente nulo para no fabricar una utilidad inexistente |
| El problema de disponibilidad es de sobrestock, no de sentimiento del cliente | 21 % de los productos en sobrestock (umbral en el percentil 75 de cobertura) y 91 SKU sin ninguna venta, mientras la "paradoja de fidelidad" no se verifica estadísticamente |
| Riesgo operativo real por falta de conteo físico, no por una cadena causal antigüedad→tickets | rho≈0 entre antigüedad de revisión y tickets; 47,3 % del inventario sin revisión hace más de 365 días; descuadre contable ya detectado de US$ 1,14 M en 60 productos |

## 6. Problemas de calidad de datos encontrados

| Problema | Estrategia de corrección | Justificación |
|---|---|---|
| Categorías fragmentadas en variantes (`smart-phone`/`Smartphones`, `bog`/`Bogotá`, …) | Normalización a forma canónica vía mapas declarados en `config.py` | Sin unificar, cualquier agregación produce grupos duplicados y promedios sobre poblaciones partidas |
| Centinelas de sistema (`-5`, `999`, `99`) repetidos de forma idéntica | Conversión a nulo antes de cualquier estadístico | Su repetición exacta descarta que sean observaciones reales; tratarlos como datos desplazaría las medias |
| Valores fuera del rango de negocio (costo, stock, tiempo de entrega, edad, NPS…) | Conversión a nulo + imputación posterior | Un valor fuera de dominio indica error de captura, no una observación extrema legítima |
| Stock negativo (descuadre contable) | Fijación en cero conservando la magnitud del descuadre en `Stock_Descuadre` | No es un dato faltante: es un descuadre entre sistema y existencia física, y su magnitud es en sí misma un hallazgo |
| `Lead_Time_Dias` mixto (enteros, rangos y etiquetas cualitativas) | Parseo a días numéricos con supuestos declarados (`Inmediato`=1, `25-30 días`=27,5) | Sin este parseo la brecha de entrega no es calculable |
| Valores faltantes en costo, flete, cantidad, tiempo de entrega, ratings, edad y NPS | Imputación por mediana/media/moda según la forma de la distribución, o condicional a un grupo (ej. flete por ciudad) | Preserva la estructura de la variable; una imputación global aplanaría diferencias que el análisis debe detectar |
| 500 registros de `Feedback_ID` duplicado, con contenido distinto en cada campo | **No se eliminaron.** Se reasignó una clave subrogada (`FB-000001…`) conservando la original | Son opiniones reales de clientes con clave mal asignada; eliminarlas por clave repetida habría destruido 500 respuestas genuinas |
| 480 SKU vendidos sin registro en el maestro de inventario ("SKU fantasma") | Incorporados como `No Catalogado` con costo deliberadamente nulo | Imputar el costo promedio fabricaría una utilidad inexistente; asumir cero reportaría un margen falso del 100 % |
| Fechas futuras en `Fecha_Venta` / `Ultima_Revision` (control de validación) | Verificación explícita contra la fecha de ejecución, registrada en bitácora aunque el conteo sea cero | Un control que no encuentra nada sigue siendo evidencia de que se ejecutó; sin registrarlo sería indistinguible de una omisión |
| Formato de fecha inconsistente en `Fecha_Venta` (blindaje) | Reintento de parseo con inferencia día-primero sobre lo que falló con el formato fijo | Blindaje ante otra versión del CSV; hoy el 100 % coincide con el formato fijo y el reintento no tiene efecto |

Las 28 decisiones completas, cada una con su justificación estadística, se
pueden descargar como CSV desde el propio dashboard (pestaña **Auditoría**).
El criterio de valores atípicos usado en todo el proyecto es el **rango de
dominio de negocio** (`config.RANGOS`), no el IQR: la pestaña de Auditoría
muestra ambos criterios lado a lado y cuantifica por qué el IQR, ciego al
significado de negocio, no es un sustituto confiable en variables que mezclan
productos de escalas de precio muy distintas.

## 7. Decisión recomendada

**Decisión:** implementar un control preventivo de precio mínimo en el punto
de cotización (precio ≥ costo total + margen objetivo), priorizado sobre el
segmento de precio bajo donde se concentra el 88,8 % de la fuga de margen.

- **Costo de un falso positivo** (bloquear una venta que en realidad sí era
  rentable, por ejemplo por una promoción legítima no reflejada en el
  costeo): fricción comercial y una venta perdida en el momento de la
  cotización. Es un costo acotado y visible de inmediato, corregible
  ajustando la regla de excepción.
- **Costo de un falso negativo** (dejar pasar una venta con margen negativo
  real): continúa la fuga de capital al ritmo actual, US$ 11,69 M anuales
  sobre lo facturado, sin ningún mecanismo que la detenga antes de que
  ocurra.
- **Limitación principal que persiste tras la limpieza:** el costo de los
  480 SKU fantasma se dejó deliberadamente nulo — no imputado — porque
  imputarlo habría fabricado una cifra de margen falsa. Eso significa que
  ningún control de precio mínimo puede aplicarse todavía sobre el 17,5 %
  del ingreso que pasa por esos SKU: la limpieza hizo visible ese riesgo,
  pero no lo resuelve. Resolverlo requiere la acción administrativa de dar
  de alta esos SKU con su costo real (ver Plan de Acción en el informe PDF),
  no una corrección adicional de datos.

## 8. Declaración de uso de Inteligencia Artificial

Este proyecto usa IA en dos formas distintas que conviene no confundir:

**(a) IA generativa como herramienta de desarrollo.** El equipo usó un
asistente de codificación basado en IA (Claude Code, Anthropic) como apoyo
para extender el pipeline existente: construir la pestaña de Auditoría, el
módulo `graficos.py`, el generador de informes `report.py` y las pruebas de
`test_logica.py`, siempre sobre la lógica de negocio y los criterios
metodológicos ya definidos por el equipo en `limpieza.py`, `integracion.py`
y `analisis.py`. Ninguna cifra de negocio fue escrita a mano: todas se leen
de la ejecución real del pipeline. Esto es una herramienta de desarrollo, no
un componente del producto entregado.

**(b) Groq/Llama-3 como componente funcional del producto.** La pestaña
*Insights de IA* del dashboard invoca en tiempo real el modelo
`llama-3.3-70b-versatile` a través de la API de Groq (`ai_module.py`) para
generar un diagnóstico ejecutivo sobre el subconjunto de datos filtrado por
el usuario. Esto sí es parte del producto entregado: es una función del
sistema, no una ayuda de desarrollo. Si la API no está disponible o falla,
el sistema entrega un diagnóstico de respaldo calculado determinísticamente
sobre los mismos datos, para que el dashboard nunca se rompa frente al
usuario ni dependa de una credencial externa para ser funcional.
