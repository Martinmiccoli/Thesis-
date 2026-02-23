"""
RAG Components - Extended Hybrid Retriever
============================================
Retrieval SOLO da KB + check history utente.
"""

from typing import List, Dict, Union, Optional
from datetime import datetime

from ..core.interfaces import RetrieverInterface, Document
from .hybrid import HybridRetriever
from ..personalization.personal_store import PersonalRAGStore


class ExtendedHybridRetriever(HybridRetriever):
    """
    Retriever che:
    - Recupera documenti SOLO dalla KB (100%)
    - Usa Personal RAG solo per check history (no ranking)
    
    Usage:
        retriever = ExtendedHybridRetriever(
            retrievers=[base_retriever],
            personal_store=personal_store
        )
        
        result = retriever.retrieve_with_history(
            query="What is CRO?",
            user_id="user_123",
            top_k=5
        )
        # result.documents = solo da KB
        # result.history_match = eventuale match da history
    """
    
    def __init__(
        self,
        retrievers: List[RetrieverInterface],
        weights: Optional[List[float]] = None,
        normalization: str = "minmax",
        personal_store: Optional[PersonalRAGStore] = None,
        history_similarity_threshold: float = 0.80
    ):
        super().__init__(retrievers, weights, normalization)
        self.personal_store = personal_store
        self.history_similarity_threshold = history_similarity_threshold
    
    def retrieve_with_history(
        self,
        query: Union[str, List[str]],
        user_id: Optional[str] = None,
        top_k: int = 5,
        check_history: bool = True,
        **kwargs
    ) -> Dict:
        """
        Retrieval da KB + check history utente.
        
        Args:
            query: Query di ricerca
            user_id: ID utente (opzionale)
            top_k: Numero documenti da KB
            check_history: Se controllare history utente
            
        Returns:
            {
                'documents': List[Document],  # SOLO da KB
                'history_match': Optional[Dict],  # Match esatto da history
                'similar_queries': List[Dict],  # Query simili passate
                'has_validated_answer': bool
            }
        """
        
        result = {
            'documents': [],
            'history_match': None,
            'similar_queries': [],
            'has_validated_answer': False
        }
        
        # =====================================================================
        # 1. RETRIEVAL DA KB (SEMPRE)
        # =====================================================================
        
        result['documents'] = super().retrieve(query, top_k, **kwargs)
        
        # =====================================================================
        # 2. CHECK HISTORY (OPZIONALE, SOLO INFORMATIVO)
        # =====================================================================
        
        if check_history and user_id and self.personal_store:
            query_str = query if isinstance(query, str) else query[0]
            
            # Cerca in history utente
            history_entries = self.personal_store.search(
                user_id=user_id,
                query=query_str,
                top_k=3,
                similarity_threshold=self.history_similarity_threshold
            )
            
            if history_entries:
                result['similar_queries'] = history_entries
                
                # Check se c'è un match validato
                for entry in history_entries:
                    if entry.get('confirmed', False):
                        result['history_match'] = entry
                        result['has_validated_answer'] = True
                        break
        
        return result
    
    def retrieve(
        self,
        query: Union[str, List[str]],
        top_k: int = 5,
        **kwargs
    ) -> List[Document]:
        """
        Retrieval standard (solo KB, backward compatible).
        """
        return super().retrieve(query, top_k, **kwargs)
    
    def get_history_notice(self, history_match: Optional[Dict]) -> Optional[str]:
        """
        Genera notice per l'utente se ha già chiesto qualcosa di simile.
        
        Returns:
            Stringa di notice o None
        """
        
        if not history_match:
            return None
        
        date_str = history_match['timestamp'].strftime('%d/%m/%Y')
        confirmed = history_match.get('confirmed', False)
        
        if confirmed:
            return (
                f"💡 Hai già chiesto qualcosa di simile il {date_str} "
                f"e la risposta era stata confermata come utile."
            )
        else:
            return f"📝 Hai già chiesto qualcosa di simile il {date_str}."


# ============================================================================
# FACTORY
# ============================================================================

def create_extended_hybrid_retriever(
    base_retriever: RetrieverInterface,
    personal_store: Optional[PersonalRAGStore] = None,
    history_similarity_threshold: float = 0.80
) -> ExtendedHybridRetriever:
    """
    Factory per ExtendedHybridRetriever.
    
    Usage:
        retriever = create_extended_hybrid_retriever(
            base_retriever,
            personal_store
        )
        
        result = retriever.retrieve_with_history("What is CRO?", "user_123")
    """
    return ExtendedHybridRetriever(
        retrievers=[base_retriever],
        weights=[1.0],
        personal_store=personal_store,
        history_similarity_threshold=history_similarity_threshold
    )