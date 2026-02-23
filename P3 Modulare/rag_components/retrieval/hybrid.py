"""
RAG Components - Hybrid Retriever
===================================
Combina multiple strategie di retrieval (es. standard + HQ).
"""

from typing import List, Dict, Union, Optional
import numpy as np

from ..core.interfaces import RetrieverInterface, Document


class HybridRetriever(RetrieverInterface):
    """
    Retriever ibrido che combina risultati da multiple fonti.
    
    Features:
    - Weighted merging di risultati
    - Score normalization
    - Deduplication
    
    Usage:
        base_retriever = BaseRetriever(embedder)
        hq_retriever = HypotheticalQuestionsRetriever(...)
        
        hybrid = HybridRetriever(
            retrievers=[base_retriever, hq_retriever],
            weights=[0.6, 0.4]
        )
        
        results = hybrid.retrieve("What is CRO?", top_k=5)
    """
    
    def __init__(
        self,
        retrievers: List[RetrieverInterface],
        weights: Optional[List[float]] = None,
        normalization: str = "minmax"  # "minmax" or "zscore"
    ):
        if not retrievers:
            raise ValueError("At least one retriever required")
        
        self.retrievers = retrievers
        
        # Default: equal weights
        if weights is None:
            weights = [1.0 / len(retrievers)] * len(retrievers)
        
        if len(weights) != len(retrievers):
            raise ValueError("Number of weights must match number of retrievers")
        
        # Normalize weights
        total = sum(weights)
        self.weights = [w / total for w in weights]
        
        self.normalization = normalization
    
    # ========================================================================
    # INDEXING
    # ========================================================================
    
    def index_documents(self, documents: List[Dict], **kwargs):
        """Indicizza su tutti i retriever"""
        
        print(f"📚 Hybrid Retriever: indicizzazione su {len(self.retrievers)} retrievers")
        
        for i, retriever in enumerate(self.retrievers):
            print(f"\n   [{i+1}/{len(self.retrievers)}] {retriever.__class__.__name__}")
            retriever.index_documents(documents, **kwargs)
        
        print("\n✅ Hybrid indexing completato")
    
    # ========================================================================
    # RETRIEVAL
    # ========================================================================
    
    def retrieve(
        self,
        query: Union[str, List[str]],
        top_k: int = 5,
        **kwargs
    ) -> List[Document]:
        """
        Retrieval ibrido con weighted merging.
        
        Flow:
        1. Recupera da ogni retriever
        2. Normalizza score
        3. Merge con weighted average
        4. Deduplica e ordina
        """
        
        # 1. Recupera da ogni retriever (più candidati per deduplica)
        all_results = []
        
        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.retrieve(query, top_k=top_k * 2, **kwargs)
            all_results.append((docs, weight))
        
        # 2. Normalizza score per ogni fonte
        normalized_results = []
        
        for docs, weight in all_results:
            if not docs:
                continue
            
            scores = np.array([d.score for d in docs])
            
            if self.normalization == "minmax":
                # Min-max normalization [0, 1]
                min_score = scores.min()
                max_score = scores.max()
                
                if max_score - min_score > 0:
                    normalized_scores = (scores - min_score) / (max_score - min_score)
                else:
                    normalized_scores = np.ones_like(scores)
            
            elif self.normalization == "zscore":
                # Z-score normalization
                mean_score = scores.mean()
                std_score = scores.std()
                
                if std_score > 0:
                    normalized_scores = (scores - mean_score) / std_score
                    # Shift to [0, 1] range approximately
                    normalized_scores = (normalized_scores + 3) / 6
                    normalized_scores = np.clip(normalized_scores, 0, 1)
                else:
                    normalized_scores = np.ones_like(scores)
            
            else:
                # No normalization
                normalized_scores = scores
            
            # Applica weight
            weighted_scores = normalized_scores * weight
            
            # Crea COPIE dei documenti con score aggiornato (evita mutation degli originali)
            for doc, new_score in zip(docs, weighted_scores):
                doc_copy = Document(
                    content=doc.content,
                    score=float(new_score),
                    metadata=doc.metadata.copy() if doc.metadata else {}
                )
                normalized_results.append(doc_copy)
        
        # 3. Deduplica (stesso contenuto = stesso documento)
        merged_docs = {}
        
        for doc in normalized_results:
            # Usa contenuto come chiave (primi 100 char per performance)
            key = doc.content[:100]
            
            if key in merged_docs:
                # Somma score se duplicato
                merged_docs[key].score += doc.score
            else:
                merged_docs[key] = doc
        
        # 4. Ordina e limita
        final_results = list(merged_docs.values())
        final_results.sort(key=lambda x: x.score, reverse=True)
        
        return final_results[:top_k]