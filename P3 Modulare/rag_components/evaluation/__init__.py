"""
RAG Components - Evaluation Module
===================================
Moduli per la valutazione della pipeline RAG.
"""

# RAGAS - importa solo quello che esiste
from .ragas_evaluator import RAGASEvaluator

# Batch Comparison  
from .batch_comparison import BatchComparison

# Faithfulness
from .faithfulness_checker import (
    FaithfulnessChecker,
    FaithfulnessResult,
    ClaimAnalysis,
    ClaimType,
    TrapQueryTester,
    create_faithfulness_checker,
    quick_faithfulness_check
)

__all__ = [
    "RAGASEvaluator",
    "BatchComparison",
    "FaithfulnessChecker",
    "FaithfulnessResult",
    "ClaimAnalysis",
    "ClaimType",
    "TrapQueryTester",
    "create_faithfulness_checker",
    "quick_faithfulness_check"
]