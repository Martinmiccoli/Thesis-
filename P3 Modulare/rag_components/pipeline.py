"""
RAG Components - Modular Pipeline
===================================
Pipeline completa che orchestra tutti i componenti.
KB sempre al 100%, Personal RAG solo come arricchimento.
CON QUIZ DETECTION E RESPONSE TRACKING.
"""
import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"

import re
import time
from typing import Dict, Any, Optional, Union, List, Tuple
from dataclasses import dataclass

from .core.interfaces import (
    RAGPipelineInterface,
    QueryStrategy,
    Document,
    GenerationResult
)
from .core.config import RAGConfig
from .query.transformer import QueryTransformerInterface
from .query.weighted_selector import WeightedStrategySelector
from .retrieval.base import RetrieverInterface
from .reranking.cross_encoder import RerankerInterface
from .generation.prompt_builder import PromptBuilderInterface
from .generation.smart_generator import GeneratorInterface
from .personalization.personal_store import PersonalStoreInterface
from .personalization.context_merger import ContextMerger

# Import Response Tracker (opzionale)
try:
    from .tracking.response_tracker import (
        ResponseTracker,
        ResponseMetadata,
        ResponseMetadataStore,
        PipelineStage
    )
    TRACKING_AVAILABLE = True
except ImportError:
    TRACKING_AVAILABLE = False
    ResponseTracker = None
    ResponseMetadata = None
    ResponseMetadataStore = None
    PipelineStage = None


# ============================================================================
# QUIZ DETECTION
# ============================================================================

class QuizDetector:
    """Rileva se una query è una domanda quiz a scelta multipla"""
    
    @classmethod
    def is_quiz_question(cls, query: str) -> bool:
        """Verifica se la query è una domanda quiz"""
        query_lower = query.lower()
        
        # Deve contenere almeno 3 opzioni su 4 (A, B, C, D)
        options_found = 0
        for letter in ['a', 'b', 'c', 'd']:
            pattern = rf'(?:^|\n)\s*{letter}[\.\)\:]'
            if re.search(pattern, query_lower):
                options_found += 1
        
        return options_found >= 3
    
    @classmethod
    def parse_quiz_question(cls, query: str) -> Dict[str, str]:
        """Estrae domanda e opzioni dalla query"""
        result = {
            'domanda': '',
            'opzione_a': '',
            'opzione_b': '',
            'opzione_c': '',
            'opzione_d': '',
            'is_quiz': False
        }
        
        if not cls.is_quiz_question(query):
            result['domanda'] = query
            return result
        
        result['is_quiz'] = True
        
        # Trova la posizione della prima opzione
        first_option_match = re.search(r'(?:^|\n)\s*[Aa][\.\)\:]', query)
        
        if first_option_match:
            result['domanda'] = query[:first_option_match.start()].strip()
            options_text = query[first_option_match.start():]
        else:
            result['domanda'] = query
            return result
        
        # Estrai le opzioni
        for letter in ['a', 'b', 'c', 'd']:
            pattern = rf'[{letter.upper()}{letter}][\.\)\:]\s*(.+?)(?=\n\s*[A-Da-d][\.\)\:]|\Z)'
            match = re.search(pattern, options_text, re.DOTALL)
            if match:
                result[f'opzione_{letter}'] = match.group(1).strip()
        
        return result


class QuizAnswerExtractor:
    """Estrae la lettera di risposta dall'output del modello"""
    
    @staticmethod
    def extract(raw_answer: str) -> Tuple[str, float]:
        """Estrae la risposta (A/B/C/D) dal testo generato"""
        raw = raw_answer.strip()
        
        # Pattern 1: "RISPOSTA: X"
        match = re.search(r'RISPOSTA:\s*([A-Da-d])', raw, re.IGNORECASE)
        if match:
            return match.group(1).upper(), 1.0
        
        # Pattern 2: Lettera all'inizio
        match = re.match(r'^([A-Da-d])[\.\)\:\s]', raw)
        if match:
            return match.group(1).upper(), 0.95
        
        # Pattern 3: Solo lettera
        if raw.upper() in ['A', 'B', 'C', 'D']:
            return raw.upper(), 0.95
        
        # Pattern 4: "La risposta Ã¨ X"
        match = re.search(r'risposta\s+(?:corretta\s+)?(?:Ã¨|e)\s*[:\s]*([A-Da-d])', raw, re.IGNORECASE)
        if match:
            return match.group(1).upper(), 0.9
        
        # Pattern 5: "Opzione X"
        match = re.search(r"opzione\s+([A-Da-d])", raw, re.IGNORECASE)
        if match:
            return match.group(1).upper(), 0.85
        
        # Pattern 6: Lettera con punto/parentesi
        match = re.search(r'\b([A-Da-d])[\.\)]', raw)
        if match:
            return match.group(1).upper(), 0.7
        
        # Pattern 7: Qualsiasi lettera isolata
        matches = re.findall(r'\b([A-Da-d])\b', raw)
        if matches:
            return matches[0].upper(), 0.6
        
        return "?", 0.0


# ============================================================================
# QUIZ PROMPTS
# ============================================================================

QUIZ_SYSTEM_PROMPT = """Sei un assistente esperto che risponde a domande a scelta multipla.

ISTRUZIONI:
1. Analizza attentamente la domanda e tutte le opzioni
2. Usa SOLO le informazioni presenti nel CONTESTO fornito per rispondere
3. Identifica l'opzione corretta basandoti sul contesto
4. Rispondi nel formato: "RISPOSTA: [lettera]" seguito da una breve spiegazione

CONTESTO:
{context}
"""

QUIZ_USER_PROMPT = """Domanda:
{domanda}

Opzioni:
A. {opzione_a}
B. {opzione_b}
C. {opzione_c}
D. {opzione_d}

Analizza il contesto e rispondi con la lettera corretta (A, B, C o D), poi spiega brevemente perchè."""


# ============================================================================
# PIPELINE RESULT
# ============================================================================

@dataclass
class PipelineResult:
    """Risultato pipeline completo"""
    answer: str
    strategy: str
    transformed_query: str
    retrieved_docs: int
    total_time: float
    timings: Dict[str, float]
    metadata: Dict[str, Any]
    from_cache: bool = False
    user_id: Optional[str] = None
    # Nuovo: supporto quiz
    is_quiz: bool = False
    extracted_answer: Optional[str] = None
    confidence: float = 0.0
    chunks_used: Optional[List[Dict]] = None


# ============================================================================
# MODULAR RAG PIPELINE
# ============================================================================

class ModularRAGPipeline(RAGPipelineInterface):
    """
    Pipeline RAG modulare completa.
    
    Logica:
    - KB: SEMPRE fonte primaria (100%)
    - Personal RAG: Solo arricchimento/history (mai sostituisce KB)
    - Quiz Detection: Rileva automaticamente domande a scelta multipla
    - Response Tracking: Traccia metadati e chunk usati
    """
    
    def __init__(
        self,
        config: RAGConfig,
        transformer: QueryTransformerInterface,
        weighted_selector: WeightedStrategySelector,
        retriever: RetrieverInterface,
        reranker: RerankerInterface,
        prompt_builder: PromptBuilderInterface,
        generator: GeneratorInterface,
        personal_store: Optional[PersonalStoreInterface] = None,
        context_merger: Optional[ContextMerger] = None,
        enable_tracking: bool = True,
        tracking_path: Optional[str] = None
    ):
        self.config = config
        self.transformer = transformer
        self.weighted_selector = weighted_selector
        self.retriever = retriever
        self.reranker = reranker
        self.prompt_builder = prompt_builder
        self.generator = generator
        
        # Personal RAG
        self.personal_store = personal_store
        self.context_merger = context_merger
        self.enable_personalization = (personal_store is not None)
        
        # Quiz components
        self.quiz_detector = QuizDetector()
        self.quiz_answer_extractor = QuizAnswerExtractor()
        
        # Tracking
        self.enable_tracking = enable_tracking and TRACKING_AVAILABLE
        self.metadata_store: Optional[ResponseMetadataStore] = None
        
        if self.enable_tracking and tracking_path:
            self.metadata_store = ResponseMetadataStore(tracking_path)
            print(f"  Response Tracking: {tracking_path}")
    
    # ========================================================================
    # MAIN GENERATION
    # ========================================================================
    
    def generate_answer(
        self,
        query: str,
        user_id: Optional[str] = None,
        return_details: bool = False,
        session_id: Optional[str] = None,
        **kwargs
    ) -> Union[str, Dict[str, Any]]:
        """
        Genera risposta end-to-end.
        Rileva automaticamente se è una domanda quiz.
        """
        
        # Rileva se è un quiz
        quiz_data = self.quiz_detector.parse_quiz_question(query)
        is_quiz = quiz_data['is_quiz']
        
        if is_quiz:
            return self._generate_quiz_answer(
                quiz_data=quiz_data,
                original_query=query,
                user_id=user_id,
                session_id=session_id,
                return_details=return_details
            )
        else:
            return self._generate_standard_answer(
                query=query,
                user_id=user_id,
                session_id=session_id,
                return_details=return_details
            )
    
    # ========================================================================
    # QUIZ ANSWER
    # ========================================================================
    
    def _generate_quiz_answer(
        self,
        quiz_data: Dict[str, str],
        original_query: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        return_details: bool = False
    ) -> Union[str, Dict[str, Any]]:
        """Genera risposta per domanda quiz con Query Transformation"""
        
        timings = {}
        overall_start = time.time()
        domanda = quiz_data['domanda']
        
        # Tracker
        tracker = None
        if self.enable_tracking:
            tracker = ResponseTracker(original_query, user_id, session_id)
            tracker.add_extra("is_quiz", True)
            tracker.add_extra("quiz_data", quiz_data)
        
        # 1. Weighted Strategy Selection (come nella versione standard)
        if tracker:
            tracker.start_stage(PipelineStage.QUERY_TRANSFORMATION)
        
        t0 = time.time()
        selection_result = self.weighted_selector.select_best_strategy(domanda)
        timings['strategy_selection'] = time.time() - t0
        
        best_strategy = selection_result['best_strategy']
        transformed_query = selection_result['transformed_query']
        all_scores = selection_result['all_scores']
        
        if tracker:
            tracker.end_stage(output_data={"strategy": best_strategy.value})
            tracker.set_transformed_query(transformed_query, best_strategy.value)
        
        # 2. Retrieval (usa la query trasformata)
        if tracker:
            tracker.start_stage(PipelineStage.RETRIEVAL)
        
        t0 = time.time()
        kb_docs = self.retriever.retrieve(transformed_query, top_k=self.config.retrieval.top_k_retrieval)
        timings['retrieve'] = time.time() - t0
        
        if tracker:
            tracker.end_stage(output_data={"num_docs": len(kb_docs)})
            tracker.set_retrieved_chunks(kb_docs, source="kb")
        
        # 3. Rerank (usa domanda originale per semantic matching)
        if tracker:
            tracker.start_stage(PipelineStage.RERANKING)
        
        t0 = time.time()
        top_docs = self.reranker.rerank(domanda, kb_docs, top_k=self.config.retrieval.top_k_final)
        timings['rerank'] = time.time() - t0
        
        if tracker:
            tracker.end_stage(output_data={"num_docs_after_rerank": len(top_docs)})
            tracker.set_used_chunks(top_docs, source="kb")
        
        # 4. Build context
        if tracker:
            tracker.start_stage(PipelineStage.CONTEXT_BUILDING)
        
        t0 = time.time()
        context_text = self._build_kb_context(top_docs)
        timings['context_build'] = time.time() - t0
        
        if tracker:
            tracker.end_stage(output_data={"context_length": len(context_text)})
        
        # 5. Build quiz prompt
        if tracker:
            tracker.start_stage(PipelineStage.PROMPT_BUILDING)
        
        t0 = time.time()
        system_prompt = QUIZ_SYSTEM_PROMPT.format(context=context_text)
        user_prompt = QUIZ_USER_PROMPT.format(
            domanda=domanda,
            opzione_a=quiz_data['opzione_a'],
            opzione_b=quiz_data['opzione_b'],
            opzione_c=quiz_data['opzione_c'],
            opzione_d=quiz_data['opzione_d']
        )
        timings['prompt_build'] = time.time() - t0
        
        if tracker:
            tracker.end_stage(output_data={"prompt_length": len(system_prompt)})
        
        # 6. Generate
        if tracker:
            tracker.start_stage(PipelineStage.GENERATION)
        
        t0 = time.time()
        generation_result = self.generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_new_tokens=self.config.generation.max_new_tokens
        )
        timings['generate'] = time.time() - t0
        
        answer = generation_result.answer
        
        if tracker:
            tracker.end_stage(output_data={
                "answer_length": len(answer),
                "generation_metadata": generation_result.metadata
            })
            tracker.set_answer(answer)
        
        # 7. Extract letter
        extracted_letter, confidence = self.quiz_answer_extractor.extract(answer)
        
        if tracker:
            tracker.add_extra("extracted_answer", extracted_letter)
            tracker.add_extra("confidence", confidence)
        
        total_time = time.time() - overall_start
        
        # Finalize tracking
        response_metadata = None
        if tracker:
            response_metadata = tracker.finalize()
            if self.metadata_store:
                self.metadata_store.save(response_metadata)
        
        # Prepara chunks_used
        chunks_used = [
            {
                'chunk_id': doc.metadata.get('id', f'doc_{i}'),
                'content': doc.content,
                'score': doc.score,
                'rank': i + 1,
                'metadata': doc.metadata
            }
            for i, doc in enumerate(top_docs)
        ]
        
        if return_details:
            return {
                'answer': answer,
                'strategy': best_strategy.value,
                'token': best_strategy.value,
                'transformed_query': transformed_query,
                'modified_query': transformed_query,
                'original_query': domanda,
                'all_scores': all_scores,
                'retrieved_docs': len(kb_docs),
                'reranked_docs': len(top_docs),
                'kb_docs_count': len(top_docs),
                'personal_entries_count': 0,
                'from_cache': False,
                'entry_id': None,
                'user_id': user_id,
                'timings': timings,
                'total_time': total_time,
                'generation_metadata': generation_result.metadata,
                'is_quiz': True,
                'extracted_answer': extracted_letter,
                'confidence': confidence,
                'chunks_used': chunks_used,
                'response_id': response_metadata.response_id if response_metadata else None
            }
        
        return answer
    
    # ========================================================================
    # STANDARD ANSWER
    # ========================================================================
    
    def _generate_standard_answer(
        self,
        query: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        return_details: bool = False
    ) -> Union[str, Dict[str, Any]]:
        """Genera risposta standard (non quiz) - logica originale"""
        
        timings = {}
        overall_start = time.time()
        history_notice = None
        
        # Tracker
        tracker = None
        if self.enable_tracking:
            tracker = ResponseTracker(query, user_id, session_id)
            tracker.add_extra("is_quiz", False)
        
        # 1. Check History
        similar_entry = None
        if self.enable_personalization and user_id and self.personal_store:
            if tracker:
                tracker.start_stage(PipelineStage.CACHE_CHECK)
            
            t0 = time.time()
            history = self.personal_store.search(
                user_id=user_id,
                query=query,
                top_k=1,
                only_validated=True,
                similarity_threshold=self.config.personalization.cache_similarity_threshold
            )
            timings['history_check'] = time.time() - t0
            
            if tracker:
                tracker.end_stage(output_data={"history_found": bool(history)})
            
            if history:
                similar_entry = history[0]
                date_str = similar_entry['timestamp'].strftime('%d/%m/%Y')
                history_notice = f"💡 Hai già chiesto qualcosa di simile il {date_str}."
        
        # 2. Weighted Strategy Selection
        if tracker:
            tracker.start_stage(PipelineStage.QUERY_TRANSFORMATION)
        
        t0 = time.time()
        selection_result = self.weighted_selector.select_best_strategy(query)
        timings['strategy_selection'] = time.time() - t0
        
        best_strategy = selection_result['best_strategy']
        transformed_query = selection_result['transformed_query']
        all_scores = selection_result['all_scores']
        
        if tracker:
            tracker.end_stage(output_data={"strategy": best_strategy.value})
            tracker.set_transformed_query(transformed_query, best_strategy.value)
        
        # 3. Retrieve da KB
        if tracker:
            tracker.start_stage(PipelineStage.RETRIEVAL)
        
        t0 = time.time()
        kb_docs = self.retriever.retrieve(transformed_query, top_k=self.config.retrieval.top_k_retrieval)
        timings['retrieve'] = time.time() - t0
        
        if tracker:
            tracker.end_stage(output_data={"num_docs": len(kb_docs)})
            tracker.set_retrieved_chunks(kb_docs, source="kb")
        
        # 4. Rerank
        if tracker:
            tracker.start_stage(PipelineStage.RERANKING)
        
        t0 = time.time()
        top_docs = self.reranker.rerank(query, kb_docs, top_k=self.config.retrieval.top_k_final)
        timings['rerank'] = time.time() - t0
        
        if tracker:
            tracker.end_stage(output_data={"num_docs_after_rerank": len(top_docs)})
            tracker.set_used_chunks(top_docs, source="kb")
        
        # 5. Build Context
        personal_entries = []
        if self.enable_personalization and user_id and self.personal_store:
            t0 = time.time()
            personal_entries = self.personal_store.search(
                user_id=user_id,
                query=query,
                top_k=2,
                similarity_threshold=0.70
            )
            timings['personal_retrieval'] = time.time() - t0
            
            if tracker and personal_entries:
                tracker.add_personal_chunks(personal_entries)
        
        if tracker:
            tracker.start_stage(PipelineStage.CONTEXT_BUILDING)
        
        if self.enable_personalization and self.context_merger:
            t0 = time.time()
            context_text, merge_metadata = self.context_merger.merge_contexts(
                kb_docs=top_docs,
                personal_entries=personal_entries,
                top_k=self.config.retrieval.top_k_final
            )
            timings['context_merge'] = time.time() - t0
        else:
            context_text = self._build_kb_context(top_docs)
            merge_metadata = {'kb_docs_count': len(top_docs), 'personal_entries_count': 0}
        
        if tracker:
            tracker.end_stage(output_data={"context_length": len(context_text)})
        
        # 6. Build Prompt
        if tracker:
            tracker.start_stage(PipelineStage.PROMPT_BUILDING)
        
        t0 = time.time()
        
        if isinstance(transformed_query, str) and transformed_query.strip():
            query_for_prompt = transformed_query
        elif isinstance(transformed_query, list) and transformed_query:
            query_for_prompt = transformed_query[0] if len(transformed_query) == 1 else " ".join(transformed_query[:2])
        else:
            query_for_prompt = query
        
        system_prompt, prompt_metadata = self.prompt_builder.build_prompt(
            query=query_for_prompt,
            documents=top_docs,
            context_text=context_text
        )
        timings['prompt_build'] = time.time() - t0
        
        if tracker:
            tracker.end_stage(output_data={"prompt_length": len(system_prompt)})
        
        # 7. Generate Answer
        if tracker:
            tracker.start_stage(PipelineStage.GENERATION)
        
        t0 = time.time()
        generation_result = self.generator.generate(
            system_prompt=system_prompt,
            user_prompt=query_for_prompt,
            max_new_tokens=self.config.generation.max_new_tokens
        )
        timings['generate'] = time.time() - t0
        
        answer = generation_result.answer
        
        if tracker:
            tracker.end_stage(output_data={
                "answer_length": len(answer),
                "generation_metadata": generation_result.metadata
            })
            tracker.set_answer(answer)
        
        # 8. Save to Personal Store
        entry_id = None
        if self.enable_personalization and user_id and self.personal_store:
            if tracker:
                tracker.start_stage(PipelineStage.PERSONAL_STORE)
            
            t0 = time.time()
            entry_id = self.personal_store.add_interaction(
                user_id=user_id,
                query=query,
                answer=answer,
                confirmed=False,
                strategy=best_strategy.value,
                transformed_query=transformed_query
            )
            timings['save_interaction'] = time.time() - t0
            
            if tracker:
                tracker.end_stage(output_data={"entry_id": entry_id})
                tracker.set_entry_id(entry_id)
        
        total_time = time.time() - overall_start
        
        # Finalize tracking
        response_metadata = None
        if tracker:
            response_metadata = tracker.finalize()
            if self.metadata_store:
                self.metadata_store.save(response_metadata)
        
        # Prepara chunks_used
        chunks_used = [
            {
                'chunk_id': doc.metadata.get('id', f'doc_{i}'),
                'content': doc.content,
                'score': doc.score,
                'rank': i + 1,
                'metadata': doc.metadata
            }
            for i, doc in enumerate(top_docs)
        ]
        
        if return_details:
            return {
                'answer': answer,
                'strategy': best_strategy.value,
                'token': best_strategy.value,
                'strategy_scores': all_scores,
                'transformed_query': transformed_query,
                'modified_query': transformed_query,
                'retrieved_docs': len(kb_docs),
                'reranked_docs': len(top_docs),
                'kb_docs_count': merge_metadata.get('kb_docs_count', len(top_docs)),
                'personal_entries_count': merge_metadata.get('personal_entries_count', 0),
                'from_cache': False,
                'entry_id': entry_id,
                'user_id': user_id,
                'history_notice': history_notice,
                'timings': timings,
                'total_time': total_time,
                'generation_metadata': generation_result.metadata,
                'prompt_metadata': prompt_metadata,
                'is_quiz': False,
                'chunks_used': chunks_used,
                'response_id': response_metadata.response_id if response_metadata else None
            }
        
        return answer
    
    def _build_kb_context(self, docs: List[Document]) -> str:
        """Costruisce context da documenti KB"""
        if not docs:
            return "Nessun documento rilevante trovato nella Knowledge Base."
        
        parts = ["=" * 60, "DOCUMENTI DALLA KNOWLEDGE BASE", "=" * 60]
        
        for i, doc in enumerate(docs, 1):
            title = doc.metadata.get('titolo', f'Documento {i}')
            parts.append(f"\n[DOC {i}] {title}")
            parts.append("-" * 40)
            parts.append(doc.content)
        
        return "\n".join(parts)
    
    # ========================================================================
    # TRACKING ACCESS
    # ========================================================================
    
    def get_response_metadata(self, response_id: str) -> Optional[ResponseMetadata]:
        """Recupera metadati di una risposta per ID"""
        if self.metadata_store:
            return self.metadata_store.get_by_id(response_id)
        return None
    
    def get_all_responses(self, limit: int = 100) -> List:
        """Recupera tutte le risposte salvate"""
        if self.metadata_store:
            return self.metadata_store.load_all()[-limit:]
        return []
    
    def get_chunk_stats(self) -> Dict[str, Any]:
        """Statistiche sui chunk più utilizzati"""
        if self.metadata_store:
            return self.metadata_store.get_chunk_usage_stats()
        return {}
    
    # ========================================================================
    # FEEDBACK & CLEANUP
    # ========================================================================
    
    def update_feedback(self, user_id: str, entry_id: str, confirmed: bool):
        """Aggiorna feedback utente su risposta"""
        if self.personal_store:
            self.personal_store.update_feedback(user_id, entry_id, confirmed)
    
    def cleanup(self):
        """Rilascia risorse"""
        for component in [self.retriever, self.weighted_selector, self.personal_store]:
            if hasattr(component, 'cleanup'):
                component.cleanup()


# ============================================================================
# FACTORY
# ============================================================================

def create_modular_pipeline(
    config: RAGConfig,
    model_manager,
    enable_personalization: bool = False,
    enable_tracking: bool = True,
    tracking_path: Optional[str] = None
) -> ModularRAGPipeline:
    """
    Factory per creare pipeline completa da config.
    """
    
    from .query.transformer import LLMQueryTransformer
    from .query.weighted_selector import create_weighted_selector
    from .retrieval.base import BaseRetriever
    from .reranking.cross_encoder import CrossEncoderReranker
    from .generation.prompt_builder import create_dynamic_prompt_builder
    from .generation.smart_generator import create_smart_generator
    
    # Models
    query_model = model_manager.get_query_model()
    query_tokenizer = model_manager.get_query_tokenizer()
    generation_model = model_manager.get_generation_model()
    generation_tokenizer = model_manager.get_generation_tokenizer()
    embedder = model_manager.get_embedder()
    
    # Query processing
    transformer = LLMQueryTransformer(query_model, query_tokenizer, embedder)
    
    # Retriever
    if config.retrieval.use_hypothetical_questions:
        print("🔮 Hypothetical Questions Retriever ATTIVO")
        
        try:
            from .retrieval.hypothetical import HypotheticalQuestionsRetriever
            from .retrieval.hybrid import HybridRetriever
            
            base_retriever = BaseRetriever(embedder)
            base_retriever.load_and_index_auto(config.kb_path)
            
            hq_retriever = HypotheticalQuestionsRetriever(
                question_generator_model=query_model,
                question_generator_tokenizer=query_tokenizer,
                embedder=embedder,
                num_questions_per_doc=3,
                cache_path="hq_cache.jsonl"
            )
            hq_retriever.index_documents(config.kb_path)
            
            retriever = HybridRetriever(
                retrievers=[base_retriever, hq_retriever],
                weights=[0.6, 0.4],
                normalization="minmax"
            )
            
            print("   ✓ Hybrid Retriever: Base (60%) + HQ (40%)")
        
        except ImportError:
            print("   ⚠️  HQ non disponibile, fallback a BaseRetriever")
            retriever = BaseRetriever(embedder)
            retriever.load_and_index_auto(config.kb_path)
    else:
        retriever = BaseRetriever(embedder)
        retriever.load_and_index_auto(config.kb_path)
    
    # Weighted selector
    weighted_selector = create_weighted_selector(transformer, retriever)
    
    # Reranker
    reranker = CrossEncoderReranker()
    
    # Prompt builder
    prompt_builder = create_dynamic_prompt_builder()
    
    # Generator
    generator = create_smart_generator(generation_model, generation_tokenizer)
    
    # Personalization
    personal_store = None
    context_merger = None
    
    if enable_personalization:
        from .personalization.personal_store import PersonalRAGStore
        from .personalization.context_merger import ContextMerger
        
        personal_store = PersonalRAGStore(
            embedder=embedder,
            storage_path=config.personalization.storage_path
        )
        context_merger = ContextMerger(max_personal_entries=2)
        print("   ✓ Personal History (enrichment only, KB always 100%)")
    
    # Tracking path
    if enable_tracking and TRACKING_AVAILABLE:
        if tracking_path is None:
            tracking_path = "rag_components/tracking/response_metadata.jsonl"
        print(f"   ✓ Response Tracking: {tracking_path}")
    
    # Create pipeline
    pipeline = ModularRAGPipeline(
        config=config,
        transformer=transformer,
        weighted_selector=weighted_selector,
        retriever=retriever,
        reranker=reranker,
        prompt_builder=prompt_builder,
        generator=generator,
        personal_store=personal_store,
        context_merger=context_merger,
        enable_tracking=enable_tracking,
        tracking_path=tracking_path
    )
    
    return pipeline