"""
RAG Components - Core Interfaces
=================================
Abstract base classes per tutti i componenti RAG.
Ogni implementazione concreta deve rispettare queste interfacce.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union, Tuple
from enum import Enum


# ============================================================================
# DATA MODELS
# ============================================================================

class QueryStrategy(Enum):
    """Strategy per query transformation"""
    REWRITE = "REWRITE"
    DECOMPOSE = "DECOMPOSE"
    DISAMBIGUATE = "DISAMBIGUATE"


@dataclass
class QueryAnalysis:
    """Risultato analisi query"""
    strategy: QueryStrategy
    confidence: float
    reasoning: str
    features: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TransformedQuery:
    """Query dopo transformation"""
    original: str
    transformed: Union[str, List[str]]
    strategy: QueryStrategy
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    """Documento recuperato"""
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        # Backwards compatibility
        if 'title' in self.metadata:
            self.metadata['titolo'] = self.metadata['title']


@dataclass
class GenerationResult:
    """Risultato generazione"""
    answer: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# INTERFACES
# ============================================================================

class QueryRouterInterface(ABC):
    """Interface per query routing (strategy selection)"""
    
    @abstractmethod
    def analyze(self, query: str) -> QueryAnalysis:
        """Analizza query singola"""
        pass
    
    @abstractmethod
    def analyze_batch(self, queries: List[str]) -> List[QueryAnalysis]:
        """Analizza batch di query"""
        pass


class QueryTransformerInterface(ABC):
    """Interface per query transformation"""
    
    @abstractmethod
    def transform(
        self, 
        query: str, 
        strategy: QueryStrategy,
        **kwargs
    ) -> TransformedQuery:
        """Trasforma query secondo strategy"""
        pass
    
    @abstractmethod
    def transform_batch(
        self,
        queries: List[str],
        strategies: List[QueryStrategy],
        **kwargs
    ) -> List[TransformedQuery]:
        """Trasforma batch di query"""
        pass


class RetrieverInterface(ABC):
    """Interface per document retrieval"""
    
    @abstractmethod
    def retrieve(
        self, 
        query: Union[str, List[str]], 
        top_k: int = 5,
        **kwargs
    ) -> List[Document]:
        """Recupera documenti rilevanti"""
        pass
    
    @abstractmethod
    def index_documents(self, documents: List[Dict], **kwargs):
        """Indicizza documenti (se necessario)"""
        pass


class RerankerInterface(ABC):
    """Interface per reranking"""
    
    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 3,
        **kwargs
    ) -> List[Document]:
        """Riordina documenti per relevance"""
        pass


class PromptBuilderInterface(ABC):
    """Interface per prompt construction"""
    
    @abstractmethod
    def build_prompt(
        self,
        query: str,
        documents: List[Document],
        **kwargs
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Costruisce prompt per generation.
        Returns: (system_prompt, metadata)
        """
        pass


class GeneratorInterface(ABC):
    """Interface per answer generation"""
    
    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs
    ) -> GenerationResult:
        """Genera risposta"""
        pass


# ============================================================================
# OPTIONAL COMPONENTS (per features avanzate)
# ============================================================================

class DataAugmenterInterface(ABC):
    """Interface per data augmentation (training)"""
    
    @abstractmethod
    def augment_dataset(
        self,
        dataset: List[Dict],
        **kwargs
    ) -> List[Dict]:
        """Augmenta dataset per training"""
        pass


class UserProfileInterface(ABC):
    """Interface per user profiling (RAG On-Demand)"""
    
    @abstractmethod
    def get_profile(self, user_id: str) -> Dict[str, Any]:
        """Ottieni profilo utente"""
        pass
    
    @abstractmethod
    def update_profile(self, user_id: str, interaction: Dict):
        """Aggiorna profilo con nuova interazione"""
        pass


class PersonalStoreInterface(ABC):
    """Interface per personal RAG storage"""
    
    @abstractmethod
    def add_interaction(
        self,
        user_id: str,
        query: str,
        answer: str,
        **kwargs
    ) -> str:
        """Salva interazione, returns entry_id"""
        pass
    
    @abstractmethod
    def search(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
        **kwargs
    ) -> List[Dict]:
        """Cerca in RAG personale"""
        pass

class RAGPipelineInterface(ABC):
    """
    Interface per pipeline RAG completa end-to-end.
    Orchestra tutti i componenti per generare risposta a una query.
    """
    
    @abstractmethod
    def generate_answer(
        self,
        query: str,
        user_id: Optional[str] = None,
        return_details: bool = False,
        **kwargs
    ) -> Union[str, Dict[str, Any]]:
        """
        Genera risposta per query.
        
        Args:
            query: Query utente
            user_id: ID utente (opzionale, per personalizzazione)
            return_details: Se True, restituisce dict con metadata
            
        Returns:
            Risposta (str) o dict completo con metadata
        """
        pass
    
    @abstractmethod
    def cleanup(self):
        """Rilascia risorse (modelli, indici, etc)"""
        pass