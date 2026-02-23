#!/bin/bash
# Run Streamlit App - ARCHITETTURA MODULARE

echo "╔════════════════════════════════════════════════════════╗"
echo "║  🚀 AVVIO RAG ASSISTANT MODULARE                       ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""

cd "$(dirname "$0")"

# ============================================================================
# VERIFICHE
# ============================================================================

echo "🔍 Verifiche pre-avvio..."
echo ""

# Check Streamlit
if ! command -v streamlit &> /dev/null; then
    echo "❌ Streamlit non installato!"
    echo "   Esegui: bash setup.sh"
    exit 1
fi
echo "  ✅ Streamlit OK"

# Check app.py
if [ ! -f "app.py" ]; then
    echo "  ❌ app.py non trovato!"
    exit 1
fi
echo "  ✅ app.py OK"

# Check rag_components
PROJECT_ROOT="$(cd .. && pwd)"
if [ -d "$PROJECT_ROOT/rag_components" ]; then
    echo "  ✅ rag_components/ OK"
else
    echo "  ⚠️  rag_components/ non trovata!"
fi

echo ""

# ============================================================================
# AVVIO
# ============================================================================

PORT="${STREAMLIT_PORT:-8501}"

echo "╔════════════════════════════════════════════════════════╗"
echo "║  🌐 AVVIO SERVER                                       ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""
echo "  URL: http://localhost:$PORT"
echo ""
echo "  Premi Ctrl+C per fermare"
echo ""
echo "──────────────────────────────────────────────────────────"
echo ""

streamlit run app.py \
    --server.port "$PORT" \
    --server.address localhost \
    --server.headless true \
    --browser.gatherUsageStats false