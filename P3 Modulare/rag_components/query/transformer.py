"""
RAG Components - Query Transformer
====================================
Implementazioni concrete di QueryTransformerInterface.
"""

import re
import torch
from typing import List, Union, Optional, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from ..core.interfaces import (
    QueryTransformerInterface,
    TransformedQuery,
    QueryStrategy,
    QueryAnalysis
)


class LLMQueryTransformer(QueryTransformerInterface):
    """
    Transformer basato su LLM per query transformation.
    
    Supporta 3 strategie:
    - REWRITE: Riformula query per retrieval semantico
    - DISAMBIGUATE: Espande acronimi e termini ambigui
    - DECOMPOSE: Scompone in sotto-domande
    
    Usage:
        transformer = LLMQueryTransformer(model, tokenizer, embedder)
        result = transformer.transform("What is CRO?", QueryStrategy.DISAMBIGUATE)
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        embedder: Optional[SentenceTransformer] = None,
        temperature: float = 0.3,
        max_tokens_rewrite: int = 100,
        max_tokens_disambiguate: int = 150,
        max_tokens_decompose: int = 200,
        quality_threshold: float = 0.5,
        max_transformation_ratio: float = 2.5,
        min_semantic_similarity: float = 0.3
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.embedder = embedder  # Optional: per validation
        self.temperature = temperature
        
        # Max tokens per strategy
        self.max_tokens = {
            QueryStrategy.REWRITE: max_tokens_rewrite,
            QueryStrategy.DISAMBIGUATE: max_tokens_disambiguate,
            QueryStrategy.DECOMPOSE: max_tokens_decompose
        }
        
        # Validation thresholds
        self.quality_threshold = quality_threshold
        self.max_transformation_ratio = max_transformation_ratio
        self.min_semantic_similarity = min_semantic_similarity
    
    # ========================================================================
    # PUBLIC API
    # ========================================================================
    
    def transform(
        self,
        query: str,
        strategy: QueryStrategy,
        **kwargs
    ) -> TransformedQuery:
        """Trasforma singola query"""
        analysis = QueryAnalysis(
            strategy=strategy,
            confidence=1.0,
            reasoning="Direct strategy",
            features={}
        )
        return self.transform_batch([query], [analysis], **kwargs)[0]
    
    def transform_batch(
        self,
        queries: List[str],
        analyses: List[QueryAnalysis],
        **kwargs
    ) -> List[TransformedQuery]:
        """Trasforma batch di query"""
        
        # Raggruppa per strategy
        strategy_groups = {
            QueryStrategy.REWRITE: [],
            QueryStrategy.DISAMBIGUATE: [],
            QueryStrategy.DECOMPOSE: []
        }
        
        for i, (query, analysis) in enumerate(zip(queries, analyses)):
            strategy_groups[analysis.strategy].append((i, query, analysis))
        
        # Risultati placeholder
        results = [None] * len(queries)
        
        # Processa ogni gruppo
        for strategy, items in strategy_groups.items():
            if not items:
                continue
            
            indices, group_queries, group_analyses = zip(*items)
            
            # Trasforma secondo strategy
            if strategy == QueryStrategy.REWRITE:
                transformed = self._batch_rewrite(list(group_queries))
            elif strategy == QueryStrategy.DISAMBIGUATE:
                transformed = self._batch_disambiguate(list(group_queries))
            else:  # DECOMPOSE
                transformed = self._batch_decompose(list(group_queries))
            
            # Valida e crea TransformedQuery
            for idx, orig_q, analysis, trans_q in zip(
                indices, group_queries, group_analyses, transformed
            ):
                quality_score, is_valid = self._validate_transformation(
                    orig_q, trans_q, strategy
                )
                
                results[idx] = TransformedQuery(
                    original=orig_q,
                    transformed=trans_q if is_valid else orig_q,
                    strategy=strategy,
                    metadata={
                        "quality_score": quality_score,
                        "is_valid": is_valid,
                        "analysis": analysis
                    }
                )
        
        return results
    
    # ========================================================================
    # STRATEGY IMPLEMENTATIONS
    # ========================================================================
    
    def _batch_rewrite(self, queries: List[str]) -> List[str]:
        """REWRITE: Riformula per retrieval semantico"""
        prompts = [
            f"""Riscrivi questa query per ottimizzare il retrieval semantico.

QUERY ORIGINALE: {q}

Rispondi SOLO con la query riscritta, nient'altro."""
            for q in queries
        ]
        return self._generate_batch(prompts, QueryStrategy.REWRITE)
    
    def _batch_disambiguate(self, queries: List[str]) -> List[str]:
        """DISAMBIGUATE: Espande acronimi e termini ambigui"""
        prompts = [
            f"""Espandi gli acronimi e i termini tecnici in questa query.

QUERY ORIGINALE: {q}

Sostituisci OGNI acronimo con il termine completo (es: CRO → Conversion Rate Optimization).
Rispondi SOLO con la query espansa, nient'altro."""
            for q in queries
        ]
        return self._generate_batch(prompts, QueryStrategy.DISAMBIGUATE)
    
    def _batch_decompose(self, queries: List[str]) -> List[List[str]]:
        """DECOMPOSE: Scompone in sotto-domande"""
        prompts = [
            f"""Scomponi questa query complessa in sotto-domande semplici (massimo 3).

QUERY ORIGINALE: {q}

Rispondi SOLO con le sotto-domande numerate:
1."""
            for q in queries
        ]
        
        raw_outputs = self._generate_batch(prompts, QueryStrategy.DECOMPOSE)
        
        # Parse sub-queries
        decomposed = []
        for output in raw_outputs:
            sub_queries = []
            for line in output.split('\n'):
                # Rimuovi numerazione
                line = re.sub(r'^\s*\d+[\.\)]\s*', '', line).strip()
                if line and len(line) > 10:
                    sub_queries.append(line)
            
            # Fallback
            if not sub_queries:
                sub_queries = [output.strip()]
            
            decomposed.append(sub_queries)
        
        return decomposed
    
    # ========================================================================
    # GENERATION
    # ========================================================================
    
    def _generate_batch(
        self,
        prompts: List[str],
        strategy: QueryStrategy
    ) -> List[str]:
        """Genera risposte per batch di prompt"""
        
        # Prepara messaggi
        batch_texts = []
        for prompt in prompts:
            messages = [
                {
                    "role": "system",
                    "content": "Rispondi SEMPRE in italiano. Fornisci SOLO ciò che viene richiesto."
                },
                {"role": "user", "content": prompt}
            ]
            batch_texts.append(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            )
        
        # Tokenize
        model_inputs = self.tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.model.device)
        
        # Generate
        max_tokens = self.max_tokens[strategy]
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode (solo nuovi token)
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        responses = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        # Clean outputs
        return [self._clean_output(r) for r in responses]
    
    def _clean_output(self, text: str) -> str:
        """Pulisce output del modello"""
        original_text = text
        
        # 1. Trova e taglia marker
        markers = [
            'QUERY RISCRITTA:', 'QUERY ESPANSA:', 'SOTTO-DOMANDE:',
            'RISCRITTA:', 'ESPANSA:', 'RIFORMULATA:'
        ]
        for marker in markers:
            if marker.lower() in text.lower():
                idx = text.lower().find(marker.lower())
                text = text[idx + len(marker):]
                break
        
        # 2. Rimuovi preamboli comuni
        patterns = [
            r'^(ecco\s+(la\s+)?(query\s+)?)',
            r'^(la\s+query\s+\w+\s+(è|:)\s*)',
            r'^(query\s*:?\s*)',
            r'^(risposta\s*:?\s*)',
        ]
        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # 3. Strip
        text = text.strip('"\'`\n\r\t ')
        text = ' '.join(text.split())
        
        # 4. Fallback se troppo corto
        if len(text) < 5:
            for line in original_text.split('\n'):
                line = line.strip()
                if len(line) > 10 and 'REGOLE' not in line.upper():
                    return line
            return original_text.strip()[:200]
        
        return text
    
    # ========================================================================
    # VALIDATION
    # ========================================================================
    
    def _validate_transformation(
        self,
        original: str,
        transformed: Union[str, List[str]],
        strategy: QueryStrategy
    ) -> Tuple[float, bool]:
        """
        Valida qualità della trasformazione.
        
        Returns:
            (quality_score, is_valid)
        """
        
        transformed_text = (
            " ".join(transformed) if isinstance(transformed, list)
            else transformed
        )
        
        scores = []
        
        # Check 1: Length ratio
        len_ratio = len(transformed_text) / max(len(original), 1)
        if 0.3 <= len_ratio <= self.max_transformation_ratio:
            scores.append(1.0)
        else:
            scores.append(0.4)
        
        # Check 2: Semantic similarity (se embedder disponibile)
        if self.embedder is not None:
            try:
                # Batch encode: una sola chiamata per entrambi
                embeddings = self.embedder.encode(
                    [f"query: {original}", f"query: {transformed_text}"],
                    convert_to_numpy=True
                )
                orig_emb = embeddings[0:1]
                trans_emb = embeddings[1:2]
                similarity = cosine_similarity(orig_emb, trans_emb)[0][0]
                
                if similarity >= self.min_semantic_similarity:
                    scores.append(1.0)
                else:
                    scores.append(0.5)
            except:
                scores.append(0.7)  # Neutral score se errore
        else:
            scores.append(0.7)  # Neutral score se no embedder
        
        # Check 3: Non-empty
        if transformed_text and len(transformed_text) >= 5:
            scores.append(1.0)
        else:
            scores.append(0.0)
        
        # Calcola score finale
        quality_score = np.mean(scores)
        is_valid = quality_score >= self.quality_threshold
        
        return quality_score, is_valid


class IdentityQueryTransformer(QueryTransformerInterface):
    """
    Transformer minimale che restituisce query originale.
    Utile per testing o quando non serve transformation.
    
    Usage:
        transformer = IdentityQueryTransformer()
        result = transformer.transform("What is CRO?", QueryStrategy.REWRITE)
        # result.transformed == "What is CRO?" (unchanged)
    """
    
    def transform(
        self,
        query: str,
        strategy: QueryStrategy,
        **kwargs
    ) -> TransformedQuery:
        return TransformedQuery(
            original=query,
            transformed=query,
            strategy=strategy,
            metadata={"identity": True}
        )
    
    def transform_batch(
        self,
        queries: List[str],
        strategies: List[QueryStrategy],
        **kwargs
    ) -> List[TransformedQuery]:
        return [
            self.transform(q, s)
            for q, s in zip(queries, strategies)
        ]