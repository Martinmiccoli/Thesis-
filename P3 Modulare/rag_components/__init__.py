"""
RAG Components - Modular Architecture
=======================================
Sistema RAG modulare completo.

Quick Start:
    from rag_components import create_modular_pipeline, RAGConfig, ModelManager
    
    config = RAGConfig()
    model_manager = ModelManager(config.models)
    
    pipeline = create_modular_pipeline(
        config,
        model_manager,
        enable_personalization=True
    )
    
    answer = pipeline.generate_answer("What is CRO?", user_id="user_123")

Components:
    - core: Interfaces, config, models, logger
    - query: Router, transformer, weighted selector, analyzer
    - retrieval: Base retriever, hybrid, extended hybrid, vector stores
    - reranking: Cross-encoder reranker
    - generation: Smart generator, prompt builder
    - personalization: Personal store, user profile, context merger
    - augmentation: Data augmenter, oracle selector
"""

# Core exports
from .core import (
    # Data models
    QueryStrategy,
    QueryAnalysis,
    TransformedQuery,
    Document,
    GenerationResult,
    
    # Config
    RAGConfig,
    ModelConfig,
    QueryConfig,
    RetrievalConfig,
    GenerationConfig,
    PersonalizationConfig,
    
    # Utilities
    ModelManager,
    get_logger,
)

# Pipeline
from .pipeline import ModularRAGPipeline, create_modular_pipeline

# Submodules (optional imports)
from . import core
from . import query
from . import retrieval
from . import reranking
from . import generation
from . import personalization
from . import augmentation

# Version
__version__ = "1.0.0"
__author__ = "Martin Miccoli"

__all__ = [
    # Core data models
    'QueryStrategy',
    'QueryAnalysis',
    'TransformedQuery',
    'Document',
    'GenerationResult',
    
    # Configuration
    'RAGConfig',
    'ModelConfig',
    'QueryConfig',
    'RetrievalConfig',
    'GenerationConfig',
    'PersonalizationConfig',
    
    # Utilities
    'ModelManager',
    'get_logger',
    
    # Pipeline
    'ModularRAGPipeline',
    'create_modular_pipeline',
    
    # Submodules
    'core',
    'query',
    'retrieval',
    'reranking',
    'generation',
    'personalization',
    'augmentation',
    
    # Metadata
    '__version__',
    '__author__',
]