#!/usr/bin/env bash
# ===========================================================================
# finalizar.sh — Cierre de la entrega de TechLogistics DSS
# ===========================================================================
# Se corre DESPUÉS de desplegar la app en Streamlit Community Cloud y de
# tomar las 4 capturas de pantalla reales (ver reports/capturas/LEEME.txt).
#
# Uso:
#   ./finalizar.sh https://mi-app.streamlit.app
#
# No hace commit ni push por sí mismo: al final deja el comando exacto para
# que el equipo lo ejecute manualmente después de revisar los cambios.
# ===========================================================================

set -uo pipefail

ROJO=$'\033[0;31m'
VERDE=$'\033[0;32m'
AMARILLO=$'\033[0;33m'
AZUL=$'\033[0;34m'
NC=$'\033[0m'

DIR_RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR_RAIZ" || { echo "${ROJO}No se pudo ubicar la raíz del repositorio.${NC}"; exit 1; }

README="README.md"
CAPTURAS_DIR="reports/capturas"
PDF_SALIDA="reports/Informe_Hallazgos_TechLogistics.pdf"
CAPTURAS_REQUERIDAS=(01_auditoria.png 02_operaciones.png 03_cliente.png 04_ia.png)

paso() { echo; echo "${AZUL}▶ $1${NC}"; }
ok()   { echo "${VERDE}  ✔ $1${NC}"; }
warn() { echo "${AMARILLO}  ⚠ $1${NC}"; }
abortar() {
    echo "${ROJO}  ✘ $1${NC}"
    echo "${ROJO}finalizar.sh se detuvo. Corrige lo anterior y vuelve a correrlo.${NC}"
    exit 1
}

echo "==========================================================================="
echo " finalizar.sh — Cierre de la entrega TechLogistics DSS"
echo "==========================================================================="

# ---------------------------------------------------------------------------
# 1. Validar la URL recibida
# ---------------------------------------------------------------------------
paso "1/6 Validando la URL de la app desplegada"

if [[ $# -lt 1 || -z "${1:-}" ]]; then
    abortar "Falta la URL de la app. Uso: ./finalizar.sh https://mi-app.streamlit.app"
fi
URL_APP="$1"

if [[ "$URL_APP" != https://* ]]; then
    abortar "La URL debe empezar por 'https://'. Recibido: '$URL_APP'"
fi
ok "URL recibida: $URL_APP"

# ---------------------------------------------------------------------------
# 2. Verificar que existen las 4 capturas
# ---------------------------------------------------------------------------
paso "2/6 Verificando las capturas en $CAPTURAS_DIR/"

FALTANTES=()
for archivo in "${CAPTURAS_REQUERIDAS[@]}"; do
    if [[ ! -f "$CAPTURAS_DIR/$archivo" ]]; then
        FALTANTES+=("$archivo")
    fi
done

if [[ ${#FALTANTES[@]} -gt 0 ]]; then
    echo "${ROJO}  ✘ Faltan ${#FALTANTES[@]} captura(s):${NC}"
    for f in "${FALTANTES[@]}"; do
        echo "${ROJO}      - $f${NC}"
    done
    echo
    echo "  Revisa reports/capturas/LEEME.txt para las instrucciones exactas de"
    echo "  qué pestaña y filtros usar para cada una, y vuelve a correr este script."
    abortar "Capturas incompletas."
fi
ok "Las 4 capturas están presentes: ${CAPTURAS_REQUERIDAS[*]}"

# ---------------------------------------------------------------------------
# 3. Reemplazar el placeholder de la URL en README.md
# ---------------------------------------------------------------------------
paso "3/6 Actualizando README.md con la URL real"

if [[ ! -f "$README" ]]; then
    abortar "No se encontró $README en la raíz del repositorio."
fi

if command grep -q "<<URL_APP_STREAMLIT>>" "$README"; then
    # Se usa un delimitador '#' en sed porque la URL contiene '/'.
    sed -i "s#<<URL_APP_STREAMLIT>>#${URL_APP}#g" "$README" \
        || abortar "Falló el reemplazo del placeholder en $README."
    ok "Placeholder <<URL_APP_STREAMLIT>> reemplazado por $URL_APP"
else
    warn "El placeholder <<URL_APP_STREAMLIT>> ya no está en $README (¿ya se había"
    warn "reemplazado antes?). Se continúa sin modificar el archivo."
fi

# ---------------------------------------------------------------------------
# 4. Regenerar el PDF con las capturas reales
# ---------------------------------------------------------------------------
paso "4/6 Regenerando el informe en PDF"

TAMANO_ANTES=0
if [[ -f "$PDF_SALIDA" ]]; then
    TAMANO_ANTES=$(stat -c%s "$PDF_SALIDA" 2>/dev/null || stat -f%z "$PDF_SALIDA" 2>/dev/null || echo 0)
fi

PYTHON_BIN="python3"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || PYTHON_BIN="python"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || abortar "No se encontró 'python3' ni 'python' en el PATH."

"$PYTHON_BIN" report.py || abortar "report.py terminó con error. Revisa el traceback arriba."
ok "report.py corrió sin errores"

# ---------------------------------------------------------------------------
# 5. Verificar que el PDF creció (señal de que las capturas se incrustaron)
# ---------------------------------------------------------------------------
paso "5/6 Verificando el tamaño del PDF resultante"

if [[ ! -f "$PDF_SALIDA" ]]; then
    abortar "report.py no dejó el archivo esperado en $PDF_SALIDA."
fi

TAMANO_DESPUES=$(stat -c%s "$PDF_SALIDA" 2>/dev/null || stat -f%z "$PDF_SALIDA" 2>/dev/null || echo 0)
TAMANO_DESPUES_KB=$(( TAMANO_DESPUES / 1024 ))

if [[ "$TAMANO_ANTES" -eq 0 ]]; then
    warn "No había un PDF previo para comparar tamaños."
    ok "PDF generado: ${TAMANO_DESPUES_KB} KB"
elif [[ "$TAMANO_DESPUES" -gt "$TAMANO_ANTES" ]]; then
    TAMANO_ANTES_KB=$(( TAMANO_ANTES / 1024 ))
    ok "El PDF creció de ${TAMANO_ANTES_KB} KB a ${TAMANO_DESPUES_KB} KB: las capturas parecen haberse incrustado."
else
    TAMANO_ANTES_KB=$(( TAMANO_ANTES / 1024 ))
    warn "El PDF no creció (antes ${TAMANO_ANTES_KB} KB, ahora ${TAMANO_DESPUES_KB} KB)."
    warn "Revisa manualmente el PDF: puede que las capturas no se hayan incrustado como se esperaba."
fi

# ---------------------------------------------------------------------------
# 6. Mostrar git status y el comando de cierre (sin ejecutarlo)
# ---------------------------------------------------------------------------
paso "6/6 Estado de git"

git status

echo
echo "==========================================================================="
echo " Todo listo. finalizar.sh NO hizo commit ni push."
echo " Para cerrar la entrega, corre exactamente esto:"
echo
echo "   git add README.md reports/capturas/*.png"
echo "   git commit -m \"docs: agrega URL de despliegue y capturas reales del dashboard\""
echo "   git push -u origin entrega/challenge2"
echo
echo " El PDF (reports/Informe_Hallazgos_TechLogistics.pdf) NO se incluye a"
echo " propósito: .gitignore lo excluye por diseño (reports/*.pdf) porque es un"
echo " artefacto regenerable con 'python report.py', no código fuente. Si de"
echo " verdad quieres versionarlo, hazlo aparte con 'git add -f' y sabiendo que"
echo " es un binario de ~3 MB en el historial."
echo "==========================================================================="
