"""
RAG Components - Data Augmenter
=================================
Augmentation del dataset per training con query transformation.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm.auto import tqdm

from ..core.interfaces import (
    QueryRouterInterface,
    QueryTransformerInterface,
    RetrieverInterface
)


class DataAugmenter:
    """
    Augmenta dataset QA con query transformation.
    
    Features:
    - Genera varianti per ogni query (REWRITE, DECOMPOSE, DISAMBIGUATE)
    - Prepara dataset per training
    - Cache support
    
    Usage:
        augmenter = DataAugmenter(
            router=router,
            transformer=transformer
        )
        
        augmented_data = augmenter.augment_dataset(
            original_dataset=qa_data,
            output_path="augmented_data.jsonl"
        )
    """
    
    def __init__(
        self,
        router: QueryRouterInterface,
        transformer: QueryTransformerInterface,
        cache_path: Optional[str] = "augmented_cache.jsonl"
    ):
        self.router = router
        self.transformer = transformer
        self.cache_path = cache_path
    
    def augment_dataset(
        self,
        original_dataset: List[Dict],
        output_path: Optional[str] = None,
        force_recompute: bool = False
    ) -> List[Dict]:
        """
        Augmenta dataset con query transformation.
        
        Args:
            original_dataset: Lista di dict con 'domanda' e 'risposta'
            output_path: Path per salvare risultati (opzionale)
            force_recompute: Forza ricalcolo anche se cache esiste
        
        Returns:
            Lista di dict augmented con tutte le varianti
        """
        
        print(f"📚 Data Augmentation: {len(original_dataset)} esempi")
        
        # Check cache
        if not force_recompute and self.cache_path and Path(self.cache_path).exists():
            try:
                print("   ✓ Caricamento da cache...")
                with open(self.cache_path, 'r', encoding='utf-8') as f:
                    cached_data = [json.loads(line) for line in f]
                
                if len(cached_data) >= len(original_dataset) * 3:
                    print(f"   ✓ {len(cached_data)} varianti caricate da cache")
                    return cached_data
            except Exception as e:
                print(f"   ⚠️ Errore cache: {e}")
        
        # Generate variants
        print("   🔄 Generazione varianti...")
        
        augmented_data = []
        
        # Batch processing per efficienza
        batch_size = 16
        queries = [item['domanda'] for item in original_dataset]
        
        for i in tqdm(range(0, len(queries), batch_size), desc="Augmenting"):
            batch_queries = queries[i:i + batch_size]
            batch_items = original_dataset[i:i + batch_size]
            
            # Genera tutte le varianti per il batch
            variants_batch = self._generate_all_variants_batch(batch_queries)
            
            # Associa risposte
            for item, variants in zip(batch_items, variants_batch):
                answer = self._normalize_answer(item['risposta'])
                
                for variant in variants:
                    augmented_data.append({
                        'original_query': item['domanda'],
                        'token': variant['token'],
                        'modified_query': variant['modified_query'],
                        'answer': answer,
                        # Formato training (prompt + completion)
                        'prompt': f"Domanda: {variant['modified_query']}\n\nRisposta:",
                        'completion': answer
                    })
        
        print(f"   ✓ {len(augmented_data)} varianti generate")
        
        # Salva cache
        if self.cache_path:
            with open(self.cache_path, 'w', encoding='utf-8') as f:
                for record in augmented_data:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f"   💾 Cache salvata: {self.cache_path}")
        
        # Salva output finale
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                for record in augmented_data:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f"   💾 Dataset salvato: {output_path}")
        
        return augmented_data
    
    def _generate_all_variants_batch(
        self,
        queries: List[str]
    ) -> List[List[Dict]]:
        """Genera tutte le varianti per batch di query"""
        
        from ..core.interfaces import QueryStrategy, QueryAnalysis
        
        # Crea analisi per ogni strategia
        analyses_rewrite = [
            QueryAnalysis(QueryStrategy.REWRITE, "", 1.0, {})
            for _ in queries
        ]
        analyses_disambiguate = [
            QueryAnalysis(QueryStrategy.DISAMBIGUATE, "", 1.0, {})
            for _ in queries
        ]
        analyses_decompose = [
            QueryAnalysis(QueryStrategy.DECOMPOSE, "", 1.0, {})
            for _ in queries
        ]
        
        # Transform
        rewrite_results = self.transformer.transform_batch(
            queries, analyses_rewrite
        )
        disambiguate_results = self.transformer.transform_batch(
            queries, analyses_disambiguate
        )
        decompose_results = self.transformer.transform_batch(
            queries, analyses_decompose
        )
        
        # Combina risultati
        all_variants = []
        
        for i in range(len(queries)):
            variants = [
                {
                    'token': 'REWRITE',
                    'modified_query': rewrite_results[i].transformed
                },
                {
                    'token': 'DISAMBIGUATE',
                    'modified_query': disambiguate_results[i].transformed
                },
                {
                    'token': 'DECOMPOSE',
                    'modified_query': decompose_results[i].transformed
                }
            ]
            all_variants.append(variants)
        
        return all_variants
    
    def _normalize_answer(self, answer) -> str:
        """Normalizza risposta (gestisce dict/list/str)"""
        if isinstance(answer, str):
            return answer
        
        if isinstance(answer, list):
            return " ".join([str(x) for x in answer])
        
        if isinstance(answer, dict):
            if 'testo' in answer:
                return answer['testo']
            if 'risposta' in answer:
                return answer['risposta']
            return str(answer)
        
        return str(answer)
    
    def get_stats(self, augmented_data: List[Dict]) -> Dict:
        """Calcola statistiche augmented data"""
        
        token_counts = {}
        for item in augmented_data:
            token = item['token']
            token_counts[token] = token_counts.get(token, 0) + 1
        
        return {
            'total_examples': len(augmented_data),
            'token_distribution': token_counts,
            'avg_query_length': sum(
                len(item['modified_query'].split())
                for item in augmented_data
            ) / len(augmented_data) if augmented_data else 0
        }