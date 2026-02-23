"""
RAG Components - Cross-Encoder Reranker
=========================================
Reranking preciso con Cross-Encoder.
"""

from typing import List, Optional
import numpy as np
from sentence_transformers import CrossEncoder

from ..core.interfaces import RerankerInterface, Document


class CrossEncoderReranker(RerankerInterface):
    """
    Reranker basato su Cross-Encoder.
    
    Vantaggi rispetto a bi-encoder:
    - Più preciso (considera interazione query-document)
    - Elimina falsi positivi
    - Migliore ranking finale
    
    Usage:
        reranker = CrossEncoderReranker(
            model_name="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
        )
        
        reranked = reranker.rerank(
            query="What is CRO?",
            documents=candidates,
            top_k=3
        )
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        max_length: int = 512,
        device: Optional[str] = None
    ):
        print(f"⚖️ Caricamento Cross-Encoder: {model_name}")
        
        self.model = CrossEncoder(model_name, max_length=max_length)
        
        if device:
            self.model.model.to(device)
        
        print(f"   ✓ Reranker pronto")
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 3,
        **kwargs
    ) -> List[Document]:
        """
        Rerank documenti con Cross-Encoder.
        
        Args:
            query: Query utente
            documents: Documenti candidati
            top_k: Numero documenti finali
        
        Returns:
            Top-K documenti reranked
        """
        
        if not documents:
            return []
        
        if len(documents) <= top_k:
            # Se già pochi documenti, return diretto
            return documents
        
        # Prepara pairs (query, document)
        pairs = [(query, doc.content) for doc in documents]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Aggiorna score nei documenti
        for doc, score in zip(documents, scores):
            doc.metadata['original_score'] = doc.score
            doc.score = float(score)
            doc.metadata['rerank_score'] = float(score)
        
        # Ordina per nuovo score
        documents.sort(key=lambda x: x.score, reverse=True)
        
        return documents[:top_k]


class IdentityReranker(RerankerInterface):
    """
    Reranker che non fa nulla (pass-through).
    Utile quando non serve reranking.
    
    Usage:
        reranker = IdentityReranker()
        result = reranker.rerank(query, docs, top_k=3)
        # Ritorna primi top_k senza modifiche
    """
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 3,
        **kwargs
    ) -> List[Document]:
        """Return top-k senza reranking"""
        return documents[:top_k]