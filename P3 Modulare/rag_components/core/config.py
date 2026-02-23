"""
RAG Components - Configuration
================================
Dataclasses per configurazione modulare.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class ModelConfig:
    """Configurazione modelli"""

    #NB: SE DECIDI DI USARE LLAMANTINO E MINERVA DEVI MODIFICARE LO SMART GENERATOR PERCHE' LA PIPELINE FUNZIONA CON UN "CHAT TEMPLATE"!!! OCCHIO!
    # LLM per query processing
    query_model_id: str = "Qwen/Qwen2.5-7B-Instruct" # swap-uniba/LLaMAntino-3-ANITA-8B-Inst-DPO-ITA  oppure Qwen/Qwen2.5-3B-Instruct
    
    # LLM per generation
    generation_model_id: str = "meta-llama/Llama-3.1-8B-Instruct"# sapienzanlp/Minerva-3B-base-v1.0 oppure meta-llama/Llama-3.2-1B-Instruct o meta-llama/Llama-3.1-8B-Instruct
    
    # Embedding model 
    embedding_model_id: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    
    # Reranker
    reranker_model_id: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    
    # Quantization
    use_4bit: bool = False
    device_map: str = "auto"


@dataclass
class QueryConfig:
    """Configurazione query processing"""
    
    # Router
    router_temperature: float = 0.3
    router_max_tokens: int = 100
    router_confidence_threshold: float = 0.6
    
    # Transformer
    transformer_temperature: float = 0.3
    transformer_max_tokens: int = 150
    
    # Validation
    quality_threshold: float = 0.5
    max_transformation_ratio: float = 2.5
    min_semantic_similarity: float = 0.3


@dataclass
class RetrievalConfig:
    """Configurazione retrieval"""
    
    top_k_retrieval: int = 15  # Candidati iniziali
    top_k_final: int = 3        # Dopo reranking
    
    # Vector store
    use_faiss: bool = True
    faiss_use_gpu: bool = False
    
    # Hypothetical questions
    use_hypothetical_questions: bool = False
    hq_num_questions: int = 3


@dataclass
class GenerationConfig:
    """Configurazione generation"""
    
    max_new_tokens: int = 2048
    min_new_tokens: int = 50
    temperature: float = 0.3
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 4
    
    # Post-processing
    trim_to_complete_sentence: bool = True
    remove_repetitions: bool = True


@dataclass
class PersonalizationConfig:
    """Configurazione RAG On-Demand (opzionale)"""
    
    enabled: bool = False
    storage_path: str = "rag_on_demand_storage"
    cache_similarity_threshold: float = 0.92
    max_entries_per_user: int = 200


@dataclass
class RAGConfig:
    """Configurazione completa RAG pipeline"""
    
    # Sub-configs
    models: ModelConfig = field(default_factory=ModelConfig)
    query: QueryConfig = field(default_factory=QueryConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    personalization: PersonalizationConfig = field(default_factory=PersonalizationConfig)
    
    # Paths
    kb_path: str = "kb_chunked.jsonl" # knowledge_base_Walter.md  -  kb_chunked.jsonl - KB_chunked_timestamp.json
    kb_format: str = "jsonl"  # jsonl - json - md
    dataset_path: str = "dataset_qa_completo.jsonl"  # quiz_completo.csv  - dataset_qa_completo.jsonl
    
    # Optional features flags
    use_reranker: bool = True
    use_dynamic_prompts: bool = True
    use_smart_generation: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Export to dict"""
        import dataclasses
        return dataclasses.asdict(self)