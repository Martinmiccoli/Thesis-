#!/bin/bash
# Setup Streamlit App - ARCHITETTURA MODULARE
# Per P3 Modulare con rag_components/

echo "╔════════════════════════════════════════════════════════╗"
echo "║  🎨 STREAMLIT APP - SETUP MODULARE                     ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""

cd "$(dirname "$0")"

# ============================================================================
# 1. VERIFICA STRUTTURA MODULARE
# ============================================================================

echo "🔍 Verifica architettura P3 Modulare..."
echo ""

# Risale alla root (P3 Modulare/)
PROJECT_ROOT="$(cd .. && pwd)"
echo "📂 Project root: $PROJECT_ROOT"

# Verifica rag_components/
if [ -d "$PROJECT_ROOT/rag_components" ]; then
    echo "  ✅ rag_components/ trovata"
else
    echo "  ❌ rag_components/ NON TROVATA!"
    echo "     Attesa in: $PROJECT_ROOT/rag_components"
    exit 1
fi

# Verifica directories rag_components
echo ""
echo "📂 Verifica moduli rag_components:"
for module in core query retrieval reranking generation personalization; do
    if [ -d "$PROJECT_ROOT/rag_components/$module" ]; then
        echo "  ✅ $module/"
    else
        echo "  ❌ $module/ MANCANTE"
    fi
done

echo ""

# ============================================================================
# 2. INSTALLAZIONE DIPENDENZE
# ============================================================================

echo "📦 Installazione dipendenze..."
pip install streamlit plotly pandas --break-system-packages

if [ $? -eq 0 ]; then
    echo "  ✅ Streamlit installato"
else
    echo "  ❌ Errore installazione"
    exit 1
fi

echo ""

# ============================================================================
# 3. CONFIGURAZIONE STREAMLIT
# ============================================================================

echo "⚙️  Configurazione Streamlit..."

mkdir -p .streamlit

if [ -f "config.toml" ]; then
    cp config.toml .streamlit/config.toml
    echo "  ✅ config.toml copiato"
else
    cat > .streamlit/config.toml << 'EOF'
[theme]
primaryColor = "#1976d2"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f5f5f5"
textColor = "#1a1a1a"

[server]
port = 8501
headless = true

[browser]
gatherUsageStats = false
EOF
    echo "  ✅ config.toml creato"
fi

echo ""

# ============================================================================
# 4. VERIFICA APP FILES
# ============================================================================

echo "🔍 Verifica file app..."
echo ""

for file in app.py sidebar.py chat.py analytics.py; do
    if [ -f "$file" ]; then
        echo "  ✅ $file"
    else
        echo "  ❌ $file MANCANTE"
    fi
done

echo ""

if [ -d "utils" ]; then
    echo "  ✅ utils/ ($(ls -1 utils/*.py 2>/dev/null | wc -l) file)"
else
    echo "  ❌ utils/ MANCANTE"
fi

if [ -d "components" ]; then
    echo "  ✅ components/"
else
    echo "  ❌ components/ MANCANTE"
fi

echo ""

# ============================================================================
# 5. TEST IMPORT - CORRETTO PER RAGConfig
# ============================================================================

echo "🧪 Test import rag_components..."

python3 << EOF
import sys
from pathlib import Path

project_root = Path("$PROJECT_ROOT")
sys.path.insert(0, str(project_root))

try:
    # FIX: Usa RAGConfig invece di Config
    from rag_components.core.config import RAGConfig
    print("  ✅ core.config (RAGConfig)")
    
    from rag_components.query.router import QueryRouterInterface
    print("  ✅ query.router")
    
    from rag_components.retrieval.vector_store import VectorStore
    print("  ✅ retrieval.vector_store")
    
    from rag_components.generation.smart_generator import SmartGenerationConfig
    print("  ✅ generation.smart_generator")
    
    # Test creazione config
    config = RAGConfig()
    print(f"  ✅ RAGConfig instance OK")
    print(f"     - personalization.enabled: {config.personalization.enabled}")
    print(f"     - retrieval.top_k_final: {config.retrieval.top_k_final}")
    
    print("\n✅ Tutti gli import OK!")
    
except ImportError as e:
    print(f"\n❌ Errore import: {e}")
    sys.exit(1)
except Exception as e:
    print(f"\n❌ Errore generale: {e}")
    sys.exit(1)
EOF

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Import falliti! Verifica struttura rag_components/"
    exit 1
fi

echo ""

# ============================================================================
# 6. SUMMARY
# ============================================================================

echo "╔════════════════════════════════════════════════════════╗"
echo "║  ✅ SETUP COMPLETATO                                   ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""
echo "📋 Informazioni:"
echo "   • Streamlit: $(streamlit --version 2>&1 | grep -o 'Version [0-9.]*' || echo 'OK')"
echo "   • Architettura: Modulare (rag_components/)"
echo "   • Project root: $PROJECT_ROOT"
echo "   • Config: RAGConfig ✅"
echo ""
echo "🚀 Avvia l'app:"
echo "   bash run.sh"
echo ""
echo "🌐 Poi apri: http://localhost:8501"
echo ""
echo "╚════════════════════════════════════════════════════════╝"