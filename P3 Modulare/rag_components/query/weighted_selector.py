"""
RAG Components - Weighted Strategy Selector
============================================
Seleziona la strategia migliore basandosi su retrieval score effettivo.

Invece di usare solo il router (che decide a priori), questo componente:
1. Trasforma la query con TUTTE e 3 le strategie
2. Fa retrieval per ciascuna
3. Calcola score di retrieval
4. Sceglie la strategia con score massimo (NESSUN BIAS)

Author: Martin Miccoli
Date: 2025
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from rag_components.core.interfaces import (
    QueryStrategy,
    QueryAnalysis,
    TransformedQuery
)
from rag_components.query.transformer import QueryTransformerInterface
from rag_components.retrieval.base import BaseRetriever


@dataclass
class StrategyScore:
    """Score per una strategia"""
    strategy: QueryStrategy
    transformed_query: str
    retrieval_score: float
    num_docs: int
    details: Dict


class WeightedStrategySelector:
    """
    Selettore di strategia basato su weighted voting con retrieval score.
    
    Usage:
        selector = WeightedStrategySelector(transformer, retriever)
        result = selector.select_best_strategy("What is CRO?")
        
        print(result['best_strategy'])  # DISAMBIGUATE
        print(result['best_score'])     # 0.687
        print(result['all_scores'])     # {'REWRITE': 0.623, 'DISAMBIGUATE': 0.687, ...}
    """
    
    def __init__(
        self,
        transformer: QueryTransformerInterface,
        retriever: BaseRetriever,
        top_k: int = 3,
        coverage_weight: float = 0.1,
        debug: bool = False
    ):
        """
        Args:
            transformer: Query transformer (LLM-based)
            retriever: Retriever per score calculation
            top_k: Numero documenti per retrieval
            coverage_weight: Peso bonus coverage (default 0.1)
            debug: Se True, stampa dettagli
        """
        self.transformer = transformer
        self.retriever = retriever
        self.top_k = top_k
        self.coverage_weight = coverage_weight
        self.debug = debug
        
        # Stats
        self.stats = {
            "total_queries": 0,
            "REWRITE": 0,
            "DISAMBIGUATE": 0,
            "DECOMPOSE": 0
        }
    
    def select_best_strategy(
        self,
        query: str,
        **kwargs
    ) -> Dict:
        """
        Seleziona la strategia migliore per la query.
        
        Returns:
            {
                'best_strategy': QueryStrategy,
                'best_score': float,
                'transformed_query': str,
                'all_scores': Dict[str, float],
                'all_results': List[StrategyScore]
            }
        """
        
        self.stats["total_queries"] += 1
        
        # 1. Genera tutte e 3 le trasformazioni
        analyses = [
            QueryAnalysis(QueryStrategy.REWRITE, "", 1.0, {}),
            QueryAnalysis(QueryStrategy.DISAMBIGUATE, "", 1.0, {}),
            QueryAnalysis(QueryStrategy.DECOMPOSE, "", 1.0, {})
        ]
        
        transformed_queries = self.transformer.transform_batch(
            [query] * 3,
            analyses
        )
        
        # 2. Calcola score per ciascuna strategia
        strategy_scores = []
        
        for tq in transformed_queries:
            score_result = self._compute_retrieval_score(tq)
            strategy_scores.append(score_result)
        
        # 3. Trova migliore
        best_result = max(strategy_scores, key=lambda x: x.retrieval_score)
        
        # 4. Aggiorna stats
        self.stats[best_result.strategy.value] += 1
        
        # 5. Debug print (opzionale)
        if self.debug:
            self._print_debug(query, strategy_scores, best_result)
        
        # 6. Prepare return dict
        return {
            'best_strategy': best_result.strategy,
            'best_score': best_result.retrieval_score,
            'transformed_query': best_result.transformed_query,
            'all_scores': {
                sr.strategy.value: sr.retrieval_score
                for sr in strategy_scores
            },
            'all_results': strategy_scores,
            'metadata': {
                'query': query,
                'top_k': self.top_k
            }
        }
    
    def _compute_retrieval_score(
        self,
        transformed_query: TransformedQuery
    ) -> StrategyScore:
        """
        Calcola score di retrieval per una query trasformata.
        
        Score = avg_similarity + coverage_bonus
        
        Per DECOMPOSE: fa retrieval per OGNI sub-query e merge i risultati.
        
        NO BIAS: nessun bonus manuale per specifiche strategie
        """
        
        sub_queries = None
        
        # Estrai query string (gestisci DECOMPOSE = lista)
        if isinstance(transformed_query.transformed, list):
            # DECOMPOSE: multi-query retrieval
            sub_queries = transformed_query.transformed
            docs, query_str = self._multi_query_retrieval(sub_queries)
        else:
            query_str = transformed_query.transformed
            docs = self.retriever.retrieve(query_str, top_k=self.top_k)
        
        # Calcola score
        if docs:
            # Avg similarity
            avg_sim = np.mean([doc.score for doc in docs])
            
            # Coverage bonus (premia retrieval con più docs)
            coverage_bonus = min(len(docs) / (self.top_k * 2), self.coverage_weight)
            
            # Score finale (PURE RETRIEVAL-BASED, NO BIAS)
            final_score = avg_sim + coverage_bonus
        else:
            avg_sim = 0.0
            coverage_bonus = 0.0
            final_score = 0.0
        
        return StrategyScore(
            strategy=transformed_query.strategy,
            transformed_query=query_str,
            retrieval_score=final_score,
            num_docs=len(docs),
            details={
                'avg_similarity': avg_sim,
                'coverage_bonus': coverage_bonus,
                'docs': docs,
                'sub_queries': sub_queries
            }
        )
    
    def _multi_query_retrieval(
        self,
        sub_queries: List[str]
    ) -> Tuple[List, str]:
        """
        Esegue retrieval per ogni sub-query e merge i risultati.
        
        Args:
            sub_queries: Lista di sotto-domande da DECOMPOSE
        
        Returns:
            (merged_docs, combined_query_str)
        
        Strategia di merge:
        - Recupera top_k docs per ogni sub-query
        - Deduplica per contenuto (primi 100 char)
        - Score finale = max score tra le occorrenze
        - Ordina per score e restituisce top_k
        """
        
        all_docs = {}  # key: content[:100], value: doc con max score
        
        # Retrieval per ogni sub-query
        for sq in sub_queries:
            sq_docs = self.retriever.retrieve(sq, top_k=self.top_k)
            
            for doc in sq_docs:
                # Chiave per deduplicazione
                key = doc.content[:100]
                
                if key in all_docs:
                    # Mantieni score massimo
                    if doc.score > all_docs[key].score:
                        all_docs[key] = doc
                else:
                    all_docs[key] = doc
        
        # Ordina per score e limita a top_k
        merged_docs = sorted(all_docs.values(), key=lambda x: x.score, reverse=True)
        merged_docs = merged_docs[:self.top_k]
        
        # Query string combinata per reference
        combined_query = " | ".join(sub_queries)
        
        return merged_docs, combined_query
    
    def _print_debug(
        self,
        query: str,
        scores: List[StrategyScore],
        best: StrategyScore
    ):
        """Stampa debug info"""
        print(f"\n🎯 WEIGHTED STRATEGY SELECTION")
        print(f"Query: {query[:60]}...")
        print(f"\nScores:")
        
        for sr in sorted(scores, key=lambda x: x.retrieval_score, reverse=True):
            marker = "→" if sr.strategy == best.strategy else " "
            print(f"  {marker} {sr.strategy.value:12s}: {sr.retrieval_score:.4f} "
                  f"(sim={sr.details['avg_similarity']:.4f}, "
                  f"cov={sr.details['coverage_bonus']:.4f})")
        
        print(f"\n✓ Selected: {best.strategy.value}")
    
    def get_stats(self) -> Dict:
        """Restituisce statistiche"""
        stats = self.stats.copy()
        
        if stats["total_queries"] > 0:
            for strategy in ["REWRITE", "DISAMBIGUATE", "DECOMPOSE"]:
                count = stats[strategy]
                pct = (count / stats["total_queries"]) * 100
                stats[f"{strategy}_pct"] = pct
        
        return stats


# ============================================================================
# INTEGRATION HELPER
# ============================================================================

def create_weighted_selector(
    transformer,
    retriever,
    top_k: int = 3,
    debug: bool = False
) -> WeightedStrategySelector:
    """
    Factory function per creare selector.
    
    Usage:
        from rag_components.query.transformer import LLMQueryTransformer
        from rag_components.retrieval.vector_store import VectorStoreRetriever
        
        transformer = LLMQueryTransformer(model, tokenizer, embedder)
        retriever = VectorStoreRetriever(...)
        
        selector = create_weighted_selector(transformer, retriever, debug=True)
        result = selector.select_best_strategy("What is CRO?")
    """
    return WeightedStrategySelector(
        transformer=transformer,
        retriever=retriever,
        top_k=top_k,
        debug=debug
    )


# ============================================================================
# CLI TEST
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("WEIGHTED STRATEGY SELECTOR - TEST")
    print("="*80)
    print("\nQuesto modulo richiede transformer + retriever inizializzati.")
    print("Esempio di integrazione:")
    print("""
from weighted_selector import create_weighted_selector
from rag_components.query.transformer import LLMQueryTransformer
from rag_components.retrieval.vector_store import VectorStoreRetriever

# Setup
transformer = LLMQueryTransformer(model, tokenizer, embedder)
retriever = VectorStoreRetriever(config)

# Create selector
selector = create_weighted_selector(transformer, retriever, debug=True)

# Use
result = selector.select_best_strategy("What is CRO?")
print(f"Best: {result['best_strategy']}")
print(f"Score: {result['best_score']:.4f}")
""")