"""
RAG Components - Core Module
==============================
Export di tutti i componenti core.
"""

# Interfaces
from .interfaces import (
    # Enums & Data Models
    QueryStrategy,
    QueryAnalysis,
    TransformedQuery,
    Document,
    GenerationResult,
    
    # Interfaces
    QueryRouterInterface,
    QueryTransformerInterface,
    RetrieverInterface,
    RerankerInterface,
    PromptBuilderInterface,
    GeneratorInterface,
    RAGPipelineInterface,  
    DataAugmenterInterface,
    UserProfileInterface,
    PersonalStoreInterface,
)

# Configuration
from .config import (
    ModelConfig,
    QueryConfig,
    RetrievalConfig,
    GenerationConfig,
    PersonalizationConfig,
    RAGConfig,
)

# Model Manager
from .models import ModelManager

# Logger
from .logger import RAGLogger, get_logger, reset_logger  


__all__ = [
    # Data Models
    'QueryStrategy',
    'QueryAnalysis',
    'TransformedQuery',
    'Document',
    'GenerationResult',
    
    # Interfaces
    'QueryRouterInterface',
    'QueryTransformerInterface',
    'RetrieverInterface',
    'RerankerInterface',
    'PromptBuilderInterface',
    'GeneratorInterface',
    'RAGPipelineInterface',  
    'DataAugmenterInterface',
    'UserProfileInterface',
    'PersonalStoreInterface',
    
    # Configuration
    'ModelConfig',
    'QueryConfig',
    'RetrievalConfig',
    'GenerationConfig',
    'PersonalizationConfig',
    'RAGConfig',
    
    # Utilities
    'ModelManager',
    'RAGLogger',        
    'get_logger',       
    'reset_logger',     
]