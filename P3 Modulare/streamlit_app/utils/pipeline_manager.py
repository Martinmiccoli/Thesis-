"""
Pipeline Manager - CON SUPPORTO QUIZ E CHUNKS TIMESTAMPS
=========================================================
Allineato 100% con rag_components/
Aggiunto: rilevamento automatico domande quiz A/B/C/D
Aggiunto: supporto KB con timestamp e report chunks
"""

import streamlit as st
import sys
import re
import json
from pathlib import Path
from typing import Optional, Dict, Tuple, List
from datetime import datetime
import time

# Path configuration
STREAMLIT_DIR = Path(__file__).parent.parent
PROJECT_ROOT = STREAMLIT_DIR.parent
RAG_COMPONENTS = PROJECT_ROOT / "rag_components"

for path in [str(PROJECT_ROOT), str(RAG_COMPONENTS)]:
    if path not in sys.path:
        sys.path.insert(0, path)

# Directory per i report dei chunk timestamps
CHUNKS_REPORT_DIR = PROJECT_ROOT / "chunks_reports"
CHUNKS_REPORT_DIR.mkdir(exist_ok=True)

# ============================================================================
# IMPORTS
# ============================================================================

try:
    from rag_components.core.config import RAGConfig
    from rag_components.core.models import ModelManager
    from rag_components.query.router import LLMQueryRouter
    from rag_components.query.transformer import LLMQueryTransformer
    from rag_components.query.weighted_selector import WeightedStrategySelector
    from rag_components.retrieval.base import BaseRetriever
    from rag_components.retrieval.hybrid import HybridRetriever
    from rag_components.reranking.cross_encoder import CrossEncoderReranker
    from rag_components.generation.smart_generator import SmartGenerator
    from rag_components.generation.prompt_builder import DynamicPromptBuilder
    from rag_components.personalization.personal_store import PersonalRAGStore
    from rag_components.personalization.context_merger import ContextMerger
    IMPORTS_OK = True
except ImportError as e:
    IMPORTS_OK = False
    IMPORT_ERROR = str(e)


# ============================================================================
# TIMESTAMP UTILITIES
# ============================================================================

def timestamp_to_seconds(ts: str) -> int:
    """Converte timestamp 'HH:MM:SS,mmm' in secondi"""
    if not ts:
        return 0
    ts_clean = ts.split(',')[0]
    parts = ts_clean.split(':')
    if len(parts) == 3:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
        return h * 3600 + m * 60 + s
    elif len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return int(parts[0])


def load_kb_with_timestamps(path: str) -> List[Dict]:
    """Carica KB JSON con timestamp e converte in secondi"""
    print(f"  [DEBUG] Apertura file: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"  [DEBUG] JSON caricato, source: {data.get('source')}, total_chunks: {data.get('total_chunks')}")
    
    documents = []
    for chunk in data.get('chunks', []):
        text = chunk.get('text', '')
        if not text or not text.strip():
            print(f"  [DEBUG] Chunk {chunk.get('chunk_id')} saltato (vuoto)")
            continue
            
        start_ts = chunk.get('timestamp_start', '00:00:00')
        end_ts = chunk.get('timestamp_end', '00:00:00')
        
        doc = {
            'content': text.strip(),
            'text': text.strip(),
            'chunk_id': chunk.get('chunk_id'),
            'timestamp_start': start_ts,
            'timestamp_end': end_ts,
            'start_seconds': timestamp_to_seconds(start_ts),
            'end_seconds': timestamp_to_seconds(end_ts),
            'source': data.get('source', 'unknown')
        }
        documents.append(doc)
    
    print(f"  [DEBUG] Caricati {len(documents)} documenti validi")
    
    if len(documents) == 0:
        raise ValueError(f"Nessun documento valido trovato in {path}")
    
    return documents


def build_chunks_timestamps(docs, top_n: int = 3) -> List[Dict]:
    """Estrae chunks_timestamps dai documenti recuperati"""
    chunks_timestamps = []
    
    for i, doc in enumerate(docs[:top_n]):
        start_sec = doc.metadata.get('start_seconds')
        end_sec = doc.metadata.get('end_seconds')
        
        if start_sec is not None and end_sec is not None:
            chunks_timestamps.append({
                "start": start_sec,
                "end": end_sec
            })
    
    return chunks_timestamps


def print_chunks_timestamps(query: str, chunks_timestamps: List[Dict], answer: str = None):
    """Stampa i chunks timestamps in formato leggibile"""
    print("\n" + "=" * 60)
    print("CHUNKS TIMESTAMPS UTILIZZATI")
    print("=" * 60)
    print(f"Query: {query[:100]}..." if len(query) > 100 else f"Query: {query}")
    print("-" * 60)
    print("QUERY_CHUNKS = [")
    for ts in chunks_timestamps:
        print(f'    {{"start": {ts["start"]}, "end": {ts["end"]}}},')
    print("]")
    if answer:
        print("-" * 60)
        print(f"Risposta: {answer[:200]}..." if len(answer) > 200 else f"Risposta: {answer}")
    print("=" * 60 + "\n")


def save_chunks_report(query: str, chunks_timestamps: List[Dict], answer: str = None, extra_info: Dict = None) -> Path:
    """Salva report con chunks timestamps"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    query_id = f"query_{timestamp}"
    
    # JSON report
    report = {
        "query_id": query_id,
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "QUERY_CHUNKS": chunks_timestamps,
        "answer": answer
    }
    if extra_info:
        report["extra_info"] = extra_info
    
    report_path = CHUNKS_REPORT_DIR / f"{query_id}.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # TXT report (Python-like)
    txt_path = CHUNKS_REPORT_DIR / f"{query_id}.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"# Query: {query}\n")
        f.write(f"# Timestamp: {datetime.now().isoformat()}\n\n")
        f.write("QUERY_CHUNKS = [\n")
        for ts in chunks_timestamps:
            f.write(f'    {{"start": {ts["start"]}, "end": {ts["end"]}}},\n')
        f.write("]\n")
        if answer:
            f.write(f"\n# Risposta:\n# {answer}\n")
    
    print(f"[REPORT] Salvato: {report_path}")
    return report_path


# ============================================================================
# QUIZ DETECTION (LEGGERO - SOLO REGEX, NESSUN MODELLO)
# ============================================================================

class QuizDetector:
    """Rileva domande quiz a scelta multipla - usa solo regex, nessun modello"""
    
    @staticmethod
    def is_quiz(query: str) -> bool:
        """Verifica se la query contiene opzioni A/B/C/D"""
        query_lower = query.lower()
        options_found = 0
        for letter in ['a', 'b', 'c', 'd']:
            if re.search(rf'(?:^|\n)\s*{letter}[\.\)\:]', query_lower):
                options_found += 1
        return options_found >= 3
    
    @staticmethod
    def parse(query: str) -> Dict[str, str]:
        """Estrae domanda e opzioni"""
        result = {
            'domanda': query,
            'opzione_a': '', 'opzione_b': '', 'opzione_c': '', 'opzione_d': '',
            'is_quiz': False
        }
        
        if not QuizDetector.is_quiz(query):
            return result
        
        result['is_quiz'] = True
        
        # Trova prima opzione
        match = re.search(r'(?:^|\n)\s*[Aa][\.\)\:]', query)
        if match:
            result['domanda'] = query[:match.start()].strip()
            options_text = query[match.start():]
            
            # Estrai opzioni
            for letter in ['a', 'b', 'c', 'd']:
                pattern = rf'[{letter.upper()}{letter}][\.\)\:]\s*(.+?)(?=\n\s*[A-Da-d][\.\)\:]|\Z)'
                m = re.search(pattern, options_text, re.DOTALL)
                if m:
                    result[f'opzione_{letter}'] = m.group(1).strip()
        
        return result


class QuizAnswerExtractor:
    """Estrae lettera risposta dall'output - usa solo regex"""
    
    @staticmethod
    def extract(answer: str) -> Tuple[str, float]:
        """Ritorna (lettera, confidence)"""
        answer = answer.strip()
        
        # Pattern in ordine di priorita
        patterns = [
            (r'RISPOSTA:\s*([A-Da-d])', 1.0),
            (r'^([A-Da-d])[\.\)\:\s]', 0.95),
            (r'risposta\s+(?:corretta\s+)?(?:e|è)\s*[:\s]*([A-Da-d])', 0.9),
            (r"opzione\s+([A-Da-d])", 0.85),
            (r'\b([A-Da-d])[\.\)]', 0.7),
        ]
        
        for pattern, conf in patterns:
            m = re.search(pattern, answer, re.IGNORECASE)
            if m:
                return m.group(1).upper(), conf
        
        # Fallback: qualsiasi lettera isolata
        matches = re.findall(r'\b([A-Da-d])\b', answer)
        if matches:
            return matches[0].upper(), 0.6
        
        return "?", 0.0


# Quiz prompts
QUIZ_SYSTEM_PROMPT = """Sei un assistente esperto che risponde a domande a scelta multipla.

ISTRUZIONI:
1. Analizza la domanda e le opzioni
2. Usa SOLO le informazioni nel CONTESTO
3. Rispondi: "RISPOSTA: [lettera]" seguito da breve spiegazione

CONTESTO:
{context}
"""

QUIZ_USER_PROMPT = """Domanda: {domanda}

A. {opzione_a}
B. {opzione_b}
C. {opzione_c}
D. {opzione_d}

Rispondi con la lettera corretta."""


# ============================================================================
# MODULAR PIPELINE
# ============================================================================

class ModularPipeline:
    """Pipeline costruita da componenti modulari - con supporto timestamps"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.has_timestamps = False
        print("🔧 Inizializzazione componenti...")
        
        # Model manager
        self.model_manager = ModelManager(config.models)
        print("  ✅ ModelManager")
        
        # Query components
        qwen_model = self.model_manager.get_query_model()
        qwen_tokenizer = self.model_manager.get_query_tokenizer()
        embedder = self.model_manager.get_embedder()
        
        self.router = LLMQueryRouter(qwen_model, qwen_tokenizer)
        self.transformer = LLMQueryTransformer(qwen_model, qwen_tokenizer, embedder)
        print("  ✅ Query components")
        
        # Retriever - con supporto timestamps
        self.base_retriever = BaseRetriever(embedder)
        kb_full_path = str(PROJECT_ROOT / config.kb_path)
        
        # Determina tipo KB e carica
        if kb_full_path.endswith('.json') and 'timestamp' in kb_full_path.lower():
            # KB con timestamps - carica manualmente e indicizza
            print(f"  📂 Caricamento KB Timestamp: {config.kb_path}")
            documents = load_kb_with_timestamps(kb_full_path)
            
            if not documents:
                raise ValueError("KB vuota o nessun documento valido trovato!")
            
            # Usa index_documents del retriever
            self.base_retriever.index_documents(documents)
            self.has_timestamps = True
            print(f"  ✅ KB con timestamps ({len(documents)} chunks)")
        elif kb_full_path.endswith('.md'):
            self.base_retriever.load_and_index_markdown(kb_full_path)
        elif kb_full_path.endswith('.json'):
            # JSON normale (non timestamp) - tratta come JSONL
            self.base_retriever.load_and_index(kb_full_path)
        else:
            # JSONL
            self.base_retriever.load_and_index(kb_full_path)
        
        self.retriever = HybridRetriever(
            retrievers=[self.base_retriever],
            weights=[1.0]
        )
        print("  ✅ Retriever")
        
        # Weighted selector
        self.selector = WeightedStrategySelector(
            transformer=self.transformer,
            retriever=self.base_retriever,
            top_k=config.retrieval.top_k_retrieval
        )
        print("  ✅ Weighted selector")
        
        # Reranker
        if config.use_reranker:
            self.reranker = CrossEncoderReranker(config.models.reranker_model_id)
            print("  ✅ Reranker")
        else:
            self.reranker = None
        
        # Generator
        gen_model = self.model_manager.get_generation_model()
        gen_tokenizer = self.model_manager.get_generation_tokenizer()
        self.generator = SmartGenerator(gen_model, gen_tokenizer)
        print("  ✅ Generator")
        
        # Prompt builder
        if config.use_dynamic_prompts:
            self.prompt_builder = DynamicPromptBuilder()
            print("  ✅ Dynamic prompts")
        else:
            self.prompt_builder = None
        
        # Personalization
        if config.personalization.enabled:
            self.personal_store = PersonalRAGStore(embedder, config.personalization.storage_path)
            self.context_merger = ContextMerger()
            print("  ✅ Personalization")
        else:
            self.personal_store = None
            self.context_merger = None
        
        print("✅ Pipeline pronta!")
    
    def generate_answer(self, query: str, user_id: str = None, session_id: str = None, return_details: bool = False):
        """Genera risposta - rileva automaticamente se e un quiz"""
        
        # Check se e quiz
        quiz_data = QuizDetector.parse(query)
        
        if quiz_data['is_quiz']:
            return self._generate_quiz_answer(query, quiz_data, user_id, return_details)
        else:
            return self._generate_standard_answer(query, user_id, session_id, return_details)
    
    def _generate_quiz_answer(self, original_query: str, quiz_data: Dict, user_id: str, return_details: bool):
        """Genera risposta per domanda quiz con Query Transformation"""
        start = time.time()
        domanda = quiz_data['domanda']
        
        # 1. Query Transformation (weighted voting) - come nella versione standard
        result = self.selector.select_best_strategy(domanda)
        strategy = result['best_strategy']
        transformed_query = result['transformed_query']
        all_scores = result.get('all_scores', {})
        
        # 2. Retrieval (usa la query trasformata)
        docs = self.retriever.retrieve(transformed_query, top_k=self.config.retrieval.top_k_retrieval)
        
        # 3. Reranking (usa domanda originale per semantic matching)
        if self.reranker:
            docs = self.reranker.rerank(domanda, docs, top_k=self.config.retrieval.top_k_final)
        else:
            docs = docs[:self.config.retrieval.top_k_final]
        
        # 4. Build context
        context = self._build_context(docs)
        
        # 5. Quiz-specific prompt
        system_prompt = QUIZ_SYSTEM_PROMPT.format(context=context)
        user_prompt = QUIZ_USER_PROMPT.format(
            domanda=domanda,
            opzione_a=quiz_data['opzione_a'],
            opzione_b=quiz_data['opzione_b'],
            opzione_c=quiz_data['opzione_c'],
            opzione_d=quiz_data['opzione_d']
        )
        
        # 6. Generation
        gen_result = self.generator.generate(system_prompt, user_prompt)
        answer = gen_result.answer
        
        # 7. Extract letter
        extracted_letter, confidence = QuizAnswerExtractor.extract(answer)
        
        latency = time.time() - start
        
        # 8. Chunks timestamps
        chunks_timestamps = []
        if self.has_timestamps:
            chunks_timestamps = build_chunks_timestamps(docs, top_n=3)
            
            if chunks_timestamps:
                print_chunks_timestamps(original_query, chunks_timestamps, answer)
                save_chunks_report(
                    query=original_query,
                    chunks_timestamps=chunks_timestamps,
                    answer=answer,
                    extra_info={
                        'is_quiz': True, 
                        'extracted_answer': extracted_letter,
                        'strategy': strategy.value,
                        'transformed_query': transformed_query
                    }
                )
        
        if return_details:
            return {
                'answer': answer,
                'token': strategy.value,
                'strategy': strategy.value,
                'modified_query': transformed_query,
                'transformed_query': transformed_query,
                'original_query': domanda,
                'all_scores': all_scores,
                'from_cache': False,
                'latency': latency,
                'entry_id': None,
                'retrieved_docs': docs,
                'is_quiz': True,
                'extracted_answer': extracted_letter,
                'confidence': confidence,
                'chunks_timestamps': chunks_timestamps
            }
        
        return answer
    
    def _generate_standard_answer(self, query: str, user_id: str, session_id: str, return_details: bool):
        """Genera risposta standard (non quiz)"""
        start = time.time()
        
        # 1. Check cache
        if self.config.personalization.enabled and user_id and self.personal_store:
            cached = self.personal_store.search(
                user_id=user_id,
                query=query,
                top_k=1,
                only_validated=True,
                similarity_threshold=self.config.personalization.cache_similarity_threshold
            )
            
            if cached:
                entry = cached[0]
                latency = time.time() - start
                
                if return_details:
                    return {
                        'answer': entry['answer'],
                        'from_cache': True,
                        'token': entry['metadata'].get('strategy', 'CACHED'),
                        'modified_query': query,
                        'latency': latency,
                        'entry_id': entry['entry_id'],
                        'is_quiz': False,
                        'chunks_timestamps': []
                    }
                return entry['answer']
        
        # 2. Query transformation (weighted voting)
        result = self.selector.select_best_strategy(query)
        strategy = result['best_strategy']
        transformed_query = result['transformed_query']
        
        # 3. Retrieval
        docs = self.retriever.retrieve(transformed_query, top_k=self.config.retrieval.top_k_retrieval)
        
        # 4. Reranking
        if self.reranker:
            docs = self.reranker.rerank(query, docs, top_k=self.config.retrieval.top_k_final)
        else:
            docs = docs[:self.config.retrieval.top_k_final]
        
        # 5. Context building
        if self.config.personalization.enabled and user_id and self.context_merger:
            personal_entries = self.personal_store.search(user_id, query, top_k=3, similarity_threshold=0.65)
            context, ctx_meta = self.context_merger.merge_contexts(docs, personal_entries)
        else:
            context = self._build_context(docs)
            ctx_meta = {}
        
        # 6. Prompt building
        if self.prompt_builder:
            system_prompt, _ = self.prompt_builder.build_prompt(query, docs, context)
        else:
            system_prompt = f"Sei un assistente esperto.\n\nCONTESTO:\n{context}"
        
        # 7. Generation
        gen_result = self.generator.generate(system_prompt, query)
        answer = gen_result.answer
        
        latency = time.time() - start
        
        # 8. Chunks timestamps
        chunks_timestamps = []
        if self.has_timestamps:
            chunks_timestamps = build_chunks_timestamps(docs, top_n=3)
            
            if chunks_timestamps:
                print_chunks_timestamps(query, chunks_timestamps, answer)
                save_chunks_report(
                    query=query,
                    chunks_timestamps=chunks_timestamps,
                    answer=answer,
                    extra_info={'is_quiz': False, 'strategy': strategy.value}
                )
        
        # 9. Save to personal store
        entry_id = None
        if self.config.personalization.enabled and user_id and self.personal_store:
            entry_id = self.personal_store.add_interaction(
                user_id=user_id,
                query=query,
                answer=answer,
                confirmed=False,
                strategy=strategy.value,
                session_id=session_id
            )
        
        if return_details:
            return {
                'answer': answer,
                'token': strategy.value,
                'modified_query': transformed_query,
                'from_cache': False,
                'latency': latency,
                'entry_id': entry_id,
                'retrieved_docs': docs,
                'is_quiz': False,
                'chunks_timestamps': chunks_timestamps
            }
        
        return answer
    
    def update_feedback(self, user_id: str, entry_id: str, confirmed: bool):
        if self.personal_store:
            self.personal_store.update_feedback(user_id, entry_id, confirmed)
    
    def get_user_stats(self, user_id: str):
        if self.personal_store:
            store = self.personal_store._load_user_store(user_id)
            return {
                'total_queries': len(store['entries']),
                'validated_cache_size': len(store['validated_cache']),
                'detected_profile': 'GENERICO'
            }
        return {}
    
    def _build_context(self, docs):
        if not docs:
            return "Nessun documento rilevante."
        
        parts = []
        for i, doc in enumerate(docs, 1):
            parts.append(f"[{i}] {doc.metadata.get('titolo', 'Doc')}\n{doc.content}")
        
        return "\n\n".join(parts)
    
    def cleanup(self):
        if hasattr(self, 'model_manager'):
            self.model_manager.cleanup()


# ============================================================================
# PIPELINE MANAGER
# ============================================================================

class PipelineManager:
    _instance = None
    _pipeline = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @staticmethod
    @st.cache_resource(show_spinner=False)
    def _load_pipeline(enable_rag_on_demand: bool, enable_hq: bool):
        if not IMPORTS_OK:
            raise ImportError(f"❌ Errore import:\n{IMPORT_ERROR}")
        
        print("="*60)
        print("🚀 CARICAMENTO PIPELINE MODULARE")
        print("="*60)
        
        config = RAGConfig()
        config.personalization.enabled = enable_rag_on_demand
        config.retrieval.use_hypothetical_questions = enable_hq
        
        print(f"\n⚙️  Configurazione:")
        print(f"  • RAG On-Demand: {enable_rag_on_demand}")
        print(f"  • Hypothetical Q: {enable_hq}")
        print(f"  • Quiz Detection: ✅")
        print(f"  • KB Path: {config.kb_path}")
        print()
        
        pipeline = ModularPipeline(config)
        
        print("="*60)
        print("✅ PIPELINE PRONTA")
        print("="*60)
        
        return pipeline
    
    def get_pipeline(self, enable_rag_on_demand: bool = True, enable_hq: bool = False):
        return self._load_pipeline(enable_rag_on_demand, enable_hq)
    
    def reload_pipeline(self, enable_rag_on_demand: bool = True, enable_hq: bool = False):
        st.cache_resource.clear()
        return self._load_pipeline(enable_rag_on_demand, enable_hq)
    
    def cleanup(self):
        if self._pipeline:
            try:
                self._pipeline.cleanup()
            except:
                pass
            self._pipeline = None
            st.cache_resource.clear()
    
    @staticmethod
    def verify_structure() -> dict:
        return {
            'project_root': str(PROJECT_ROOT),
            'rag_components': str(RAG_COMPONENTS),
            'exists': RAG_COMPONENTS.exists(),
            'imports_ok': IMPORTS_OK
        }