"""
RAG Components - Oracle Selector
==================================
Seleziona la migliore variante per ogni query usando Cross-Encoder.
"""

import json
import csv
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm.auto import tqdm
import numpy as np

from ..core.interfaces import RerankerInterface, RetrieverInterface


class OracleSelector:
    """
    Oracle che seleziona la miglior variante usando Cross-Encoder.
    
    Features:
    - Valuta tutte le varianti (REWRITE, DECOMPOSE, DISAMBIGUATE)
    - Seleziona basandosi su document relevance + QA alignment
    - Salva debug info per analisi
    
    Usage:
        oracle = OracleSelector(
            reranker=cross_encoder,
            retriever=vector_db
        )
        
        best_variants = oracle.select_best_variants(
            augmented_data=augmented_data,
            output_path="oracle_selected.jsonl"
        )
    """
    
    def __init__(
        self,
        reranker: RerankerInterface,
        retriever: RetrieverInterface,
        debug_csv_path: Optional[str] = "oracle_debug.csv"
    ):
        self.reranker = reranker
        self.retriever = retriever
        self.debug_csv_path = debug_csv_path
    
    def select_best_variants(
        self,
        augmented_data: List[Dict],
        output_path: Optional[str] = None
    ) -> List[Dict]:
        """
        Seleziona migliore variante per ogni query.
        
        Args:
            augmented_data: Lista con tutte le varianti
            output_path: Path per salvare selezione finale
        
        Returns:
            Lista con solo le varianti migliori
        """
        
        print(f"⚖️ Oracle Selection: {len(augmented_data)} varianti totali")
        
        # Raggruppa per original_query
        grouped = {}
        for item in augmented_data:
            orig_q = item['original_query']
            if orig_q not in grouped:
                grouped[orig_q] = []
            grouped[orig_q].append(item)
        
        print(f"   ✓ {len(grouped)} query uniche")
        
        # Apri CSV per debug
        csv_file = None
        csv_writer = None
        
        if self.debug_csv_path:
            csv_file = open(self.debug_csv_path, 'w', newline='', encoding='utf-8')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                "original_query", "strategy", "modified_query",
                "doc_relevance", "qa_alignment", "final_score", "is_winner"
            ])
        
        # Seleziona best per ogni query
        best_variants = []
        
        for orig_query, variants in tqdm(grouped.items(), desc="Selecting"):
            best_variant = self._select_best_for_query(
                orig_query, variants, csv_writer
            )
            best_variants.append(best_variant)
        
        # Chiudi CSV
        if csv_file:
            csv_file.close()
            print(f"   💾 Debug CSV salvato: {self.debug_csv_path}")
        
        # Salva output
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                for record in best_variants:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f"   💾 Output salvato: {output_path}")
        
        print(f"✅ {len(best_variants)} migliori varianti selezionate")
        
        return best_variants
    
    def _select_best_for_query(
        self,
        original_query: str,
        variants: List[Dict],
        csv_writer
    ) -> Dict:
        """Seleziona migliore variante per singola query"""
        
        scores_data = []
        
        for variant in variants:
            modified_query = variant['modified_query']
            answer = variant['answer']
            
            # 1. Document Relevance: quanto i doc recuperati sono rilevanti?
            docs = self.retriever.retrieve(modified_query, top_k=1)
            
            doc_relevance = 0.0
            if docs:
                # Score cross-encoder tra answer e documento
                retrieved_text = docs[0].content[:2000]
                doc_relevance = self._compute_relevance(answer, retrieved_text)
            
            # 2. QA Alignment: quanto la query trasformata è buona per QA?
            qa_alignment = self._compute_relevance(answer, modified_query)
            
            # 3. Retrieval confidence
            retrieval_conf = docs[0].score if docs else 0.0
            
            # 4. Final score (weighted)
            final_score = (
                0.7 * doc_relevance +
                0.2 * qa_alignment +
                0.1 * retrieval_conf
            )
            
            scores_data.append({
                'variant': variant,
                'doc_relevance': doc_relevance,
                'qa_alignment': qa_alignment,
                'retrieval_conf': retrieval_conf,
                'final_score': final_score
            })
        
        # Trova best
        best = max(scores_data, key=lambda x: x['final_score'])
        
        # Log CSV
        if csv_writer:
            for data in scores_data:
                is_winner = (data == best)
                csv_writer.writerow([
                    original_query,
                    data['variant']['token'],
                    str(data['variant']['modified_query'])[:100],
                    f"{data['doc_relevance']:.4f}",
                    f"{data['qa_alignment']:.4f}",
                    f"{data['final_score']:.4f}",
                    is_winner
                ])
        
        return best['variant']
    
    def _compute_relevance(self, text1: str, text2: str) -> float:
        """Compute relevance score tra due testi usando reranker"""
        
        # Usa reranker (Cross-Encoder)
        from ..core.interfaces import Document
        
        # Create dummy document
        doc = Document(content=text2, score=0.0, metadata={})
        
        # Rerank (single item)
        reranked = self.reranker.rerank(text1, [doc], top_k=1)
        
        if reranked:
            return reranked[0].score
        
        return 0.0
    
    @staticmethod
    def sigmoid(x: float) -> float:
        """Sigmoid normalization"""
        return 1 / (1 + np.exp(-x))