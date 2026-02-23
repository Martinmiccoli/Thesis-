"""
RAG Components - Retrieval Module
===================================
"""

from .base import BaseRetriever
from .vector_store import VectorStore, FAISSVectorStore
from .hybrid import HybridRetriever

# Optional: Hypothetical Questions
try:
    from .hypothetical import HypotheticalQuestionsRetriever
    HQ_AVAILABLE = True
except ImportError:
    HypotheticalQuestionsRetriever = None
    HQ_AVAILABLE = False

# Extended Hybrid (con Personal RAG dinamico)
try:
    from .hybrid_extended import ExtendedHybridRetriever, create_extended_hybrid_retriever
    EXTENDED_AVAILABLE = True
except ImportError:
    ExtendedHybridRetriever = None
    create_extended_hybrid_retriever = None
    EXTENDED_AVAILABLE = False


__all__ = [
    # Base
    'BaseRetriever',
    
    # Vector stores
    'VectorStore',
    'FAISSVectorStore',
    
    # Hybrid
    'HybridRetriever',
    'ExtendedHybridRetriever',          
    'create_extended_hybrid_retriever',  
    
    # Optional
    'HypotheticalQuestionsRetriever',
    
    # Availability flags
    'HQ_AVAILABLE',
    'EXTENDED_AVAILABLE',  
]