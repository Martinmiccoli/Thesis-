# 🎓 P3 Hybrid RAG Pipeline

> **Sistema RAG Modulare con Query Transformation, RAG On-Demand e Dynamic Prompting**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Indice

1. [Overview](#-overview)
2. [Architettura](#-architettura)
3. [Quick Start](#-quick-start)
4. [Struttura del Progetto](#-struttura-del-progetto)
5. [Moduli Attivabili](#-moduli-attivabili)
6. [Componenti Modulari](#-componenti-modulari)
7. [Configurazione](#️-configurazione)
8. [Utilizzo](#-utilizzo)
9. [Estendibilità](#-estendibilità)
10. [API Reference](#-api-reference)
11. [Performance](#-performance)

---

## 🎯 Overview

**P3 Hybrid** è un sistema RAG (Retrieval-Augmented Generation) avanzato progettato con un'architettura completamente modulare. Il sistema implementa tre contributi principali:

| Feature | Descrizione |
|---------|-------------|
| **Query Transformation** | Trasformazione intelligente delle query con selezione automatica della strategia ottimale (Weighted Voting) |
| **RAG On-Demand** | Sistema di storicità che arricchisce il contesto con conversazioni precedenti dell'utente |
| **Dynamic Prompting** | Generazione di prompt personalizzati basati sul profilo utente rilevato |

### Caratteristiche Principali

- ✅ **Architettura Modulare**: Ogni componente è indipendente e sostituibile
- ✅ **Lazy Loading**: Modelli caricati solo quando necessari
- ✅ **Multi-Strategy Query Transformation**: REWRITE, DISAMBIGUATE, DECOMPOSE
- ✅ **Weighted Strategy Selection**: Selezione basata su retrieval score effettivo
- ✅ **Hypothetical Questions (HyDE)**: Retrieval avanzato con domande ipotetiche
- ✅ **Cross-Encoder Reranking**: Reranking preciso dei risultati
- ✅ **User Profiling**: Personalizzazione automatica delle risposte
- ✅ **Context Enhancement**: Arricchimento contesto con storico conversazioni

### Modelli Utilizzati

| Componente | Modello | Parametri |
|------------|---------|-----------|
| **Query Processing** | `Qwen/Qwen2.5-7B-Instruct` | 7B |
| **Generation** | `meta-llama/Llama-3.1-8B-Instruct` | 8B |
| **Embeddings** | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 278M |
| **Reranking** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 33M |

---

## 🏗 Architettura

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           P3 HYBRID PIPELINE                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐    ┌──────────────────────────────────────────────┐   │
│  │   Query      │    │           QUERY PROCESSING                    │   │
│  │   Input      │───▶│  ┌─────────────────────────────────────────┐ │   │
│  └──────────────┘    │  │  WeightedStrategySelector               │ │   │
│                      │  │  ┌──────────┬──────────┬──────────────┐ │ │   │
│                      │  │  │ REWRITE  │DISAMBIG. │  DECOMPOSE   │ │ │   │
│                      │  │  └────┬─────┴────┬─────┴──────┬───────┘ │ │   │
│                      │  │       │          │            │         │ │   │
│                      │  │       ▼          ▼            ▼         │ │   │
│                      │  │  ┌─────────────────────────────────────┐│ │   │
│                      │  │  │   Retrieval Score Evaluation        ││ │   │
│                      │  │  └─────────────────────────────────────┘│ │   │
│                      │  │                    │                    │ │   │
│                      │  │                    ▼ Best Strategy      │ │   │
│                      │  └─────────────────────────────────────────┘ │   │
│                      └──────────────────────────────────────────────┘   │
│                                         │                                │
│                                         ▼                                │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                         RETRIEVAL                                 │   │
│  │  ┌────────────────┐    ┌────────────────┐    ┌────────────────┐  │   │
│  │  │  BaseRetriever │───▶│   [OPTIONAL]   │───▶│ CrossEncoder   │  │   │
│  │  │  (FAISS/NumPy) │    │  Hypothetical  │    │  Reranker      │  │   │
│  │  └────────────────┘    │   Questions    │    └────────────────┘  │   │
│  │                        └────────────────┘                        │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                         │                                │
│                                         ▼                                │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                    CONTEXT BUILDING                               │   │
│  │  ┌─────────────────────┐         ┌─────────────────────┐         │   │
│  │  │  Static KB Context  │────────▶│   ContextMerger     │         │   │
│  │  │   (PRIORITARIO)     │         │   (KB-First)        │         │   │
│  │  └─────────────────────┘         │                     │         │   │
│  │  ┌─────────────────────┐         │   60% KB            │         │   │
│  │  │ Personal RAG Store  │────────▶│   40% History       │         │   │
│  │  │ (Context Enhancer)  │         │                     │         │   │
│  │  └─────────────────────┘         └─────────────────────┘         │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                         │                                │
│                                         ▼                                │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                      GENERATION                                   │   │
│  │  ┌──────────────────┐    ┌────────────────┐    ┌──────────────┐  │   │
│  │  │DynamicPromptBuilder│──▶│ SmartGenerator │───▶│  Response    │  │   │
│  │  │  (User Profile)    │    │ (Stop Tokens)  │    │  Output      │  │   │
│  │  └──────────────────┘    └────────────────┘    └──────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisiti

- Python 3.10+
- CUDA 11.8+ (opzionale, per GPU)
- 51GB+ VRAM (consigliato per Qwen 7B + Llama 8B)
- 32GB+ RAM

### Installazione

```bash
# 1. Clona il repository
git clone <repository-url>
cd P3-Modulare

# 2. Crea ambiente virtuale
python -m venv rag_env
source rag_env/bin/activate  # Linux/Mac
# oppure: rag_env\Scripts\activate  # Windows

# 3. Installa dipendenze
pip install -r requirements.txt

# 4. Setup applicazione Streamlit
cd streamlit_app
bash setup.sh

# 5. Avvia l'applicazione
bash run.sh
```

### Verifica Installazione

```bash
# Test import componenti
python -c "
from rag_components.core.config import RAGConfig
from rag_components.core.models import ModelManager
print('✅ Import OK')
"
```

---

## 📂 Struttura del Progetto

```
P3-Modulare/
│
├── rag_components/                 # 🔧 Core modulare
│   ├── __init__.py
│   ├── pipeline.py                 # Pipeline orchestrator
│   ├── requirements.txt
│   │
│   ├── core/                       # Configurazioni e modelli
│   │   ├── __init__.py
│   │   ├── config.py               # RAGConfig, ModelConfig, etc.
│   │   ├── models.py               # ModelManager (lazy loading)
│   │   └── interfaces.py           # Abstract base classes
│   │
│   ├── query/                      # Query processing
│   │   ├── __init__.py
│   │   ├── router.py               # LLMQueryRouter
│   │   ├── transformer.py          # LLMQueryTransformer
│   │   └── weighted_selector.py    # WeightedStrategySelector
│   │
│   ├── retrieval/                  # Document retrieval
│   │   ├── __init__.py
│   │   ├── base.py                 # BaseRetriever (FAISS)
│   │   ├── vector_store.py         # VectorStore wrapper
│   │   ├── hybrid.py               # HybridRetriever
│   │   ├── hybrid_extended.py      # Extended hybrid features
│   │   └── hypothetical.py         # HypotheticalQuestionsRetriever
│   │
│   ├── reranking/                  # Reranking
│   │   ├── __init__.py
│   │   └── cross_encoder.py        # CrossEncoderReranker
│   │
│   ├── generation/                 # Response generation
│   │   ├── __init__.py
│   │   ├── smart_generator.py      # SmartGenerator
│   │   └── prompt_builder.py       # DynamicPromptBuilder
│   │
│   ├── personalization/            # RAG On-Demand
│   │   ├── __init__.py
│   │   ├── personal_store.py       # PersonalRAGStore
│   │   ├── context_merger.py       # ContextMerger (KB-First)
│   │   └── user_profile.py         # UserProfileManager
│   │
│   └── augmentation/               # Data augmentation
│       ├── __init__.py
│       └── data_augmenter.py
│
├── streamlit_app/                  # 🎨 Web Application
│   ├── app.py                      # Entry point
│   ├── chat.py                     # Chat interface
│   ├── sidebar.py                  # Sidebar controls (moduli toggle)
│   ├── analytics.py                # Analytics dashboard
│   ├── onboarding.py               # User onboarding
│   ├── styles.css                  # Custom CSS
│   ├── config.toml                 # Streamlit config
│   ├── setup.sh                    # Setup script
│   ├── run.sh                      # Run script
│   │
│   ├── utils/
│   │   ├── pipeline_manager.py     # Pipeline singleton
│   │   └── session_state.py        # Session management
│   │
│   └── user_profiles/              # User data storage
│
├── scripts/                        # Utility scripts
│   ├── run_pipeline_all.py         # Batch evaluation
│   ├── compute_quality_metrics.py  # Metrics computation
│   └── diagnose_generation.py      # Debug tools
│
├── data/                           # Dataset
│   ├── kb_chunked.jsonl            # Knowledge base (chunked)
│   ├── kb_completa_content.jsonl   # Knowledge base (full)
│   └── dataset_qa_completo.jsonl   # QA evaluation dataset
│
└── README.md
```

---

## 🎛 Moduli Attivabili

Il sistema supporta l'attivazione/disattivazione dinamica di diversi moduli tramite la sidebar dell'applicazione Streamlit o via configurazione programmatica.

### Tabella Moduli

| Modulo | Flag Configurazione | Default | Descrizione |
|--------|---------------------|---------|-------------|
| **Reranker** | `config.use_reranker` | ✅ ON | Cross-Encoder per reranking preciso |
| **Dynamic Prompts** | `config.use_dynamic_prompts` | ✅ ON | Prompt personalizzati per profilo utente |
| **Smart Generation** | `config.use_smart_generation` | ✅ ON | Stop token detection e post-processing |
| **RAG On-Demand** | `config.personalization.enabled` | ❌ OFF | Context enhancement con storico |
| **Hypothetical Questions** | `config.retrieval.use_hypothetical_questions` | ❌ OFF | HyDE retrieval avanzato |

### Configurazioni Predefinite per Test

```python
# 1. BASELINE - Configurazione minima
config = RAGConfig()
config.use_reranker = False
config.use_dynamic_prompts = False
config.personalization.enabled = False
config.retrieval.use_hypothetical_questions = False

# 2. STANDARD - Configurazione raccomandata
config = RAGConfig()
config.use_reranker = True
config.use_dynamic_prompts = True
config.personalization.enabled = False
config.retrieval.use_hypothetical_questions = False

# 3. FULL - Tutte le features attive
config = RAGConfig()
config.use_reranker = True
config.use_dynamic_prompts = True
config.personalization.enabled = True
config.retrieval.use_hypothetical_questions = True

# 4. SOLO PERSONALIZATION
config = RAGConfig()
config.personalization.enabled = True
config.retrieval.use_hypothetical_questions = False

# 5. SOLO HYPOTHETICAL QUESTIONS
config = RAGConfig()
config.personalization.enabled = False
config.retrieval.use_hypothetical_questions = True
```

### Attivazione da CLI

#### `test_modular_pipeline.py` - Test e Valutazione

```bash
# Sintassi
python test_modular_pipeline.py [OPTIONS]

# Opzioni disponibili:
#   --num-samples N          Numero di sample da testare (default: 10)
#   --dataset PATH           Path al dataset QA (default: dataset_qa_completo.jsonl)
#   --kb-path PATH           Path alla Knowledge Base (default: kb_chunked.jsonl)
#   --enable-personalization Abilita RAG On-Demand (context enhancement)
#   --enable-hq              Abilita Hypothetical Questions retrieval
#   --save-results           Salva risultati su file JSONL + metriche JSON
#   --verbose                Output dettagliato

# Esempi:
python test_modular_pipeline.py --num-samples 50 --save-results
python test_modular_pipeline.py --enable-personalization --enable-hq --verbose
```

#### `run_pipeline_all.py` - Batch Evaluation

```bash
# Sintassi
python run_pipeline_all.py [OPTIONS]

# Opzioni disponibili:
#   --dataset PATH           Path al dataset (default: dataset_qa_completo.jsonl)
#   --kb-path PATH           Path alla KB (default: kb_chunked.jsonl)
#   --num-samples N          Limita numero di sample
#   --no-reranker            Disabilita Cross-Encoder reranking
#   --no-weighted            Disabilita Weighted Strategy Selector
#   --no-hq                  Disabilita Hypothetical Questions (se attivo di default)
#   --no-personal            Disabilita Personal RAG (se attivo di default)
#   --enable-hq              Abilita Hypothetical Questions
#   --enable-personalization Abilita Personal RAG
#   --output PATH            Path output risultati

# Esempi:
python run_pipeline_all.py --num-samples 300 --save-results
python run_pipeline_all.py --enable-personalization --enable-hq
python run_pipeline_all.py --no-reranker  # Disabilita reranker
```

#### `main.py` - Modalità Interattiva

```bash
# Modalità interattiva (chat)
python main.py --interactive

# Singola query
python main.py --query "Cos'è il CRO?" --user-id user_123

# Con personalizzazione
python main.py --interactive --enable-personalization

# Evaluation mode
python main.py --eval --dataset data/dataset_qa.jsonl --num-samples 50
```

### Attivazione da Streamlit UI

Nella sidebar dell'applicazione:

```
⚙️ CONFIGURAZIONE
├── 🔄 RAG On-Demand      [Toggle]
└── 🔮 Hypothetical Questions [Toggle]

💾 [Applica Modifiche]
```

---

## 🔧 Componenti Modulari

### 1. Core (`rag_components/core/`)

#### `config.py` - Configurazioni

```python
from rag_components.core.config import RAGConfig, ModelConfig

# Configurazione completa
config = RAGConfig()

# Modelli (come da config.py)
config.models.query_model_id = "Qwen/Qwen2.5-7B-Instruct"
config.models.generation_model_id = "meta-llama/Llama-3.1-8B-Instruct"
config.models.embedding_model_id = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
config.models.reranker_model_id = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Feature flags
config.use_reranker = True
config.use_dynamic_prompts = True
config.use_smart_generation = True

# Moduli opzionali
config.personalization.enabled = True           # RAG On-Demand
config.retrieval.use_hypothetical_questions = True  # HyDE
```

#### `models.py` - Model Manager

```python
from rag_components.core.models import ModelManager
from rag_components.core.config import ModelConfig

# Inizializza manager
manager = ModelManager(ModelConfig())

# Lazy loading - modelli caricati solo quando richiesti
qwen = manager.get_query_model()           # Carica Qwen 
tokenizer = manager.get_query_tokenizer()  # Già in memoria
llama = manager.get_generation_model()     # Carica Llama 
embedder = manager.get_embedder()          # Carica MPNet

# Cleanup
manager.cleanup()  # Rilascia VRAM
```

---

### 2. Query Processing (`rag_components/query/`)

#### `weighted_selector.py` - Selezione Strategia Automatica

Il cuore del sistema di Query Transformation. Invece di usare regole predefinite, genera **tutte e 3 le trasformazioni** e seleziona quella con il miglior retrieval score.

```python
from rag_components.query.weighted_selector import WeightedStrategySelector

# Inizializza selector
selector = WeightedStrategySelector(
    transformer=transformer,
    retriever=retriever,
    top_k=3,
    debug=True  # Stampa dettagli
)

# Selezione automatica migliore strategia
result = selector.select_best_strategy("What is CRO?")

print(result['best_strategy'])     # QueryStrategy.DISAMBIGUATE
print(result['best_score'])        # 0.687
print(result['transformed_query']) # "What is Conversion Rate Optimization?"
print(result['all_scores'])        # {'REWRITE': 0.623, 'DISAMBIGUATE': 0.687, 'DECOMPOSE': 0.541}
```

**Come Funziona il Weighted Selection:**

```
Query Input: "What is CRO?"
    │
    ├─── REWRITE ──────────────▶ Retrieve ──▶ Score: 0.623
    │
    ├─── DISAMBIGUATE ─────────▶ Retrieve ──▶ Score: 0.687 ◀── BEST
    │
    └─── DECOMPOSE ────────────▶ Retrieve ──▶ Score: 0.541

Selected: DISAMBIGUATE (highest retrieval score)
```

---

### 3. Retrieval (`rag_components/retrieval/`)

#### `hypothetical.py` - Hypothetical Questions Retriever (HyDE)

Retriever avanzato che migliora la semantic alignment generando domande ipotetiche per ogni documento.

```python
from rag_components.retrieval.hypothetical import HypotheticalQuestionsRetriever

# Inizializza con LLM per generare domande
retriever = HypotheticalQuestionsRetriever(
    question_generator_model=qwen_model,
    question_generator_tokenizer=qwen_tokenizer,
    embedder=embedder,
    num_questions_per_doc=3,      # Genera 3 domande per documento
    cache_path="hq_cache.jsonl"   # Cache per evitare rigenerazione
)

# Indicizza (genera domande + embeddings)
retriever.index_documents("kb_chunked.jsonl")

# Retrieve (matcha query → domande → documenti)
docs = retriever.retrieve("Cos'è il CRO?", top_k=5)
```

**Workflow HyDE:**

```
┌─────────────────────────────────────────────────────────────┐
│  INDEXING (offline)                                          │
│                                                              │
│  Documento ──▶ LLM ──▶ 3 Domande Ipotetiche ──▶ Embeddings  │
│                                                              │
│  "Il CRO misura..."  ──▶  "Cos'è il CRO?"                   │
│                           "Come si calcola il CRO?"          │
│                           "Perché il CRO è importante?"      │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  RETRIEVAL (runtime)                                         │
│                                                              │
│  Query ──▶ Embedding ──▶ Match con Domande ──▶ Documenti    │
│                                                              │
│  "Spiega CRO" ≈ "Cos'è il CRO?" ──▶ Documento originale     │
└─────────────────────────────────────────────────────────────┘
```

---

### 4. Personalization (`rag_components/personalization/`)

#### RAG On-Demand come Context Enhancer

> ⚠️ **IMPORTANTE**: Il Personal RAG **NON** è un sistema di cache per risposte pre-fatte. È un **context enhancer** che arricchisce il contesto con lo storico delle conversazioni dell'utente.

**Comportamento:**
- **NON** restituisce risposte cached se la domanda è simile
- **ARRICCHISCE** il contesto con conversazioni precedenti rilevanti
- La **Knowledge Base ha sempre priorità** (architettura KB-First)
- Lo storico serve per dare **continuità** e **personalizzazione**

#### `personal_store.py` - Storage Conversazioni

```python
from rag_components.personalization.personal_store import PersonalRAGStore

# Inizializza store
store = PersonalRAGStore(
    embedder=embedder,
    storage_path="rag_on_demand_storage",
    max_entries_per_user=200
)

# Salva interazione (per storicità, NON per cache)
entry_id = store.add_interaction(
    user_id="user_123",
    query="What is CRO?",
    answer="CRO stands for...",
    confirmed=True,  # User ha validato la risposta
    strategy="DISAMBIGUATE",
    session_id="session_abc"
)

# Cerca conversazioni simili per arricchire contesto
similar_conversations = store.search(
    user_id="user_123",
    query="Explain CRO optimization",
    top_k=3,
    only_validated=False,      # Tutte le conversazioni
    similarity_threshold=0.65  # Soglia per rilevanza
)
```

#### `context_merger.py` - KB-First Architecture

Il ContextMerger implementa l'architettura **KB-First**: la Knowledge Base ha sempre priorità, lo storico personale arricchisce ma non sostituisce.

```python
from rag_components.personalization.context_merger import ContextMerger

# Inizializza merger (KB-First)
merger = ContextMerger(
    weight_static=0.6,   # 60% Knowledge Base (PRIORITARIO)
    weight_personal=0.4  # 40% Storico Conversazioni
)

# Merge contexts
merged_text, metadata = merger.merge_contexts(
    static_docs=kb_docs,           # Documenti da KB
    personal_entries=user_history, # Conversazioni precedenti
    top_k=5
)

print(metadata['static_count'])    # 3 (documenti KB)
print(metadata['personal_count'])  # 2 (conversazioni)
```

**Output Esempio:**

```
============================================================
[FONTE 1] STATIC_KB
Titolo: Guida al CRO
============================================================
Il Conversion Rate Optimization (CRO) è una metodologia...

============================================================
[FONTE 2] STATIC_KB
Titolo: Metriche Digital Marketing
============================================================
Le principali metriche includono CRO, CTR, ROAS...

============================================================
[FONTE 3] PERSONAL_RAG
Titolo: Conversazione 15/01/2025
⭐ Risposta confermata in passato
============================================================
[CONVERSAZIONE PRECEDENTE del 15/01/2025]
DOMANDA: Come calcolo il CRO?
RISPOSTA: Il CRO si calcola dividendo le conversioni...
```

---

### 5. Generation (`rag_components/generation/`)

#### `prompt_builder.py` - Dynamic Prompt Builder

```python
from rag_components.generation.prompt_builder import DynamicPromptBuilder

# Inizializza builder
builder = DynamicPromptBuilder()

# Costruisci prompt personalizzato
system_prompt, metadata = builder.build_prompt(
    query="Come ottimizzare le conversioni?",
    documents=retrieved_docs,
    user_profile=user_profile  # Profilo da onboarding
)

print(metadata['profile'])       # "imprenditore"
print(metadata['tone'])          # "professionale ma accessibile"
print(metadata['user_name'])     # "Mario Rossi"
print(metadata['user_role'])     # "CEO"
```

**Profili Supportati:**

| Profilo | Rilevamento | Tone | Focus |
|---------|-------------|------|-------|
| `IMPRENDITORE` | CEO, Founder, Owner | ROI-oriented | Costi/benefici |
| `TECNICO` | Developer, IT, Engineer | Preciso, con codice | Implementazione |
| `MANAGER` | Team Lead, Director | Executive, sintetico | KPI, decisioni |
| `STUDENTE` | Student, Junior | Didattico | Concetti base |
| `CONSULENTE` | Consultant, Advisor | Best practice | Benchmark |
| `GENERICO` | Default | Bilanciato | Risposta diretta |

---

## ⚙️ Configurazione

### Configurazione Completa

```python
from rag_components.core.config import RAGConfig

config = RAGConfig()

# ═══════════════════════════════════════════════════════════════
# MODELLI
# ═══════════════════════════════════════════════════════════════
config.models.query_model_id = "Qwen/Qwen2.5-7B-Instruct"
config.models.generation_model_id = "meta-llama/Llama-3.1-8B-Instruct"
config.models.embedding_model_id = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
config.models.reranker_model_id = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
config.models.use_4bit = True  # Quantization per VRAM limitata
config.models.device_map = "auto"

# ═══════════════════════════════════════════════════════════════
# QUERY PROCESSING
# ═══════════════════════════════════════════════════════════════
config.query.router_temperature = 0.3
config.query.transformer_temperature = 0.3
config.query.quality_threshold = 0.5
config.query.min_semantic_similarity = 0.3

# ═══════════════════════════════════════════════════════════════
# RETRIEVAL
# ═══════════════════════════════════════════════════════════════
config.retrieval.top_k_retrieval = 15  # Candidati iniziali
config.retrieval.top_k_final = 3       # Dopo reranking
config.retrieval.use_faiss = True
config.retrieval.use_hypothetical_questions = False  # ← MODULO OPZIONALE
config.retrieval.hq_num_questions = 3  # Domande per documento

# ═══════════════════════════════════════════════════════════════
# GENERATION
# ═══════════════════════════════════════════════════════════════
config.generation.max_new_tokens = 2048
config.generation.min_new_tokens = 50
config.generation.temperature = 0.3
config.generation.top_p = 0.9
config.generation.repetition_penalty = 1.15
config.generation.no_repeat_ngram_size = 4
config.generation.trim_to_complete_sentence = True
config.generation.remove_repetitions = True

# ═══════════════════════════════════════════════════════════════
# RAG ON-DEMAND (Context Enhancement, NOT Cache)
# ═══════════════════════════════════════════════════════════════
config.personalization.enabled = False  # ← MODULO OPZIONALE
config.personalization.storage_path = "rag_on_demand_storage"
config.personalization.max_entries_per_user = 200
# NOTA: cache_similarity_threshold NON è usato per restituire risposte cached
# ma solo per determinare quali conversazioni sono rilevanti per il contesto

# ═══════════════════════════════════════════════════════════════
# FEATURE FLAGS
# ═══════════════════════════════════════════════════════════════
config.use_reranker = True          # Cross-encoder reranking
config.use_dynamic_prompts = True   # Prompt personalizzati
config.use_smart_generation = True  # Stop token detection

# ═══════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════
config.kb_path = "kb_chunked.jsonl"
config.dataset_path = "dataset_qa_completo.jsonl"
```

---

## 📖 Utilizzo

### Pipeline Completa

```python
from rag_components.core.config import RAGConfig
from rag_components.pipeline import ModularPipeline

# 1. Configura con moduli desiderati
config = RAGConfig()
config.personalization.enabled = True
config.retrieval.use_hypothetical_questions = True

# 2. Inizializza pipeline
pipeline = ModularPipeline(config)

# 3. Genera risposta (SEMPRE generata, mai cached)
result = pipeline.generate_answer(
    query="What is CRO?",
    user_id="user_123",
    session_id="session_abc",
    return_details=True
)

# 4. Accedi risultati
print(result['answer'])           # Risposta generata
print(result['token'])            # Strategia usata (DISAMBIGUATE)
print(result['modified_query'])   # Query trasformata
print(result['from_cache'])       # False (sempre False, no cache)
print(result['latency'])          # Tempo in secondi
print(result['retrieved_docs'])   # Documenti utilizzati

# 5. Feedback utente (per migliorare storico)
pipeline.update_feedback(
    user_id="user_123",
    entry_id=result['entry_id'],
    confirmed=True  # L'utente ha trovato utile la risposta
)

# 6. Statistiche utente
stats = pipeline.get_user_stats("user_123")
print(stats['total_queries'])        # 45
print(stats['validated_cache_size']) # 23 (risposte confermate nello storico)

# 7. Cleanup
pipeline.cleanup()
```

### Batch Evaluation con Configurazioni Multiple

```bash
# Baseline
python run_pipeline_all.py \
    --dataset data/dataset_qa_completo.jsonl \
    --num-samples 300 \
    --config baseline

# Con Personalization (context enhancement)
python run_pipeline_all.py \
    --dataset data/dataset_qa_completo.jsonl \
    --num-samples 300 \
    --enable-personalization

# Con Hypothetical Questions
python run_pipeline_all.py \
    --dataset data/dataset_qa_completo.jsonl \
    --num-samples 300 \
    --enable-hq

# Full (tutti i moduli)
python run_pipeline_all.py \
    --dataset data/dataset_qa_completo.jsonl \
    --num-samples 300 \
    --enable-personalization \
    --enable-hq
```

---

## 🔌 Estendibilità

### Creare un Nuovo Modulo

Ogni componente implementa un'interfaccia astratta, permettendo sostituzioni plug-and-play:

```python
from rag_components.core.interfaces import RetrieverInterface, Document

class MyCustomRetriever(RetrieverInterface):
    """Retriever personalizzato"""
    
    def index_documents(self, documents, **kwargs):
        # Logica indicizzazione custom
        pass
    
    def retrieve(self, query, top_k=5, **kwargs) -> List[Document]:
        # Logica retrieval custom
        return [Document(content="...", score=0.9, metadata={})]

# Uso nella pipeline
pipeline.retriever = MyCustomRetriever(...)
```

### Plug-in Pattern

```python
# Sostituisci qualsiasi componente
pipeline.retriever = MyCustomRetriever(...)
pipeline.reranker = MyCustomReranker(...)
pipeline.generator = MyCustomGenerator(...)
pipeline.prompt_builder = MyCustomPromptBuilder(...)
pipeline.context_merger = MyCustomContextMerger(...)
```

---

## 📚 API Reference

### Interfacce Core

| Interfaccia | Metodi | Import |
|-------------|--------|--------|
| `QueryTransformerInterface` | `transform()`, `transform_batch()` | `core.interfaces` |
| `RetrieverInterface` | `retrieve()`, `index_documents()` | `core.interfaces` |
| `RerankerInterface` | `rerank()` | `core.interfaces` |
| `GeneratorInterface` | `generate()` | `core.interfaces` |
| `PromptBuilderInterface` | `build_prompt()` | `core.interfaces` |
| `PersonalStoreInterface` | `add_interaction()`, `search()` | `core.interfaces` |

### Classi Principali

| Classe | Modulo | Descrizione |
|--------|--------|-------------|
| `RAGConfig` | `core.config` | Configurazione completa |
| `ModelManager` | `core.models` | Gestione lazy modelli |
| `WeightedStrategySelector` | `query.weighted_selector` | Selezione strategia |
| `LLMQueryTransformer` | `query.transformer` | Trasformazione query |
| `BaseRetriever` | `retrieval.base` | Retriever FAISS |
| `HypotheticalQuestionsRetriever` | `retrieval.hypothetical` | HyDE retriever |
| `CrossEncoderReranker` | `reranking.cross_encoder` | Reranking CE |
| `SmartGenerator` | `generation.smart_generator` | Generazione intelligente |
| `DynamicPromptBuilder` | `generation.prompt_builder` | Prompt personalizzati |
| `PersonalRAGStore` | `personalization.personal_store` | Storage storico |
| `ContextMerger` | `personalization.context_merger` | Merge KB + History |

---

## 📊 Performance

### Benchmark Results

| Metrica | Baseline (P0) | P3 Hybrid | Miglioramento |
|---------|---------------|-----------|---------------|
| Relevance Score | 0.30 | 0.74 | **+147%** |
| ROUGE-1 | 0.21 | 0.26 | +21% |
| Accuracy | 73.33% | 98.33% | +34% |
| Context Utilization | Low | High | Significativo |

> 💡 **Nota**: Con quantizzazione 4-bit per entrambi i modelli, il consumo può scendere a ~3-4 GB, permettendo l'esecuzione su GPU con 8GB VRAM.

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request


---

## 👤 Author

**Martin Miccoli**  
Master's Thesis - Advanced RAG Systems  
2025

---

<div align="center">


| Qwen2.5-7B | Llama-3.1-8B-Instruct | MPNet | FAISS |
|------------|-----------------------|-------|-------|

</div>