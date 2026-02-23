"""
RAG Components - Query Analyzer
=================================
Utility per analisi query (features extraction, statistics).
"""

import re
from typing import Dict, List, Any
from dataclasses import dataclass


@dataclass
class QueryFeatures:
    """Features estratte da query"""
    num_words: int
    num_chars: int
    has_acronyms: bool
    has_questions: bool
    num_questions: int
    avg_word_length: float
    has_numbers: bool
    complexity_score: float


class QueryAnalyzer:
    """
    Analizza query ed estrae features.
    
    Usage:
        analyzer = QueryAnalyzer()
        features = analyzer.extract_features("What is CRO?")
        print(features.has_acronyms)  # True
    """
    
    @staticmethod
    def extract_features(query: str) -> QueryFeatures:
        """Estrae features da query"""
        
        words = query.split()
        num_words = len(words)
        num_chars = len(query)
        
        # Acronimi (2+ lettere maiuscole consecutive)
        has_acronyms = any(
            w.isupper() and len(w) >= 2 and w.isalpha()
            for w in words
        )
        
        # Questions
        has_questions = '?' in query
        num_questions = query.count('?')
        
        # Avg word length
        avg_word_length = (
            sum(len(w) for w in words) / num_words
            if num_words > 0 else 0.0
        )
        
        # Numbers
        has_numbers = any(char.isdigit() for char in query)
        
        # Complexity score (euristica)
        complexity_score = (
            min(num_words / 10.0, 1.0) * 0.4 +
            (1.0 if has_acronyms else 0.0) * 0.2 +
            min(num_questions / 2.0, 1.0) * 0.2 +
            min(avg_word_length / 8.0, 1.0) * 0.2
        )
        
        return QueryFeatures(
            num_words=num_words,
            num_chars=num_chars,
            has_acronyms=has_acronyms,
            has_questions=has_questions,
            num_questions=num_questions,
            avg_word_length=avg_word_length,
            has_numbers=has_numbers,
            complexity_score=complexity_score
        )
    
    @staticmethod
    def is_complex(query: str, threshold: float = 0.6) -> bool:
        """Determina se query è complessa"""
        features = QueryAnalyzer.extract_features(query)
        return features.complexity_score >= threshold
    
    @staticmethod
    def extract_acronyms(query: str) -> List[str]:
        """Estrae acronimi dalla query"""
        words = query.split()
        return [
            w for w in words
            if w.isupper() and len(w) >= 2 and w.isalpha()
        ]