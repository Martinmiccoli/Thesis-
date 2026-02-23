"""
RAG Components - Query Router
===============================
Implementazioni concrete di QueryRouterInterface.
"""

import re
import json
import torch
from typing import List, Optional
from transformers import PreTrainedModel, PreTrainedTokenizer

from ..core.interfaces import (
    QueryRouterInterface,
    QueryAnalysis,
    QueryStrategy
)


class LLMQueryRouter(QueryRouterInterface):
    """
    Router basato su LLM (Qwen/Mistral/etc).
    
    Usage:
        router = LLMQueryRouter(model, tokenizer)
        analysis = router.analyze("What is CRO?")
    """
    
    DEFAULT_PROMPT = """Sei un esperto di query optimization per RAG.

Analizza la query e scegli UNA strategia:
- REWRITE: query semplice, chiara, da riformulare per migliorare retrieval
- DISAMBIGUATE: contiene acronimi (CRO, SEO, KPI) o termini tecnici ambigui
- DECOMPOSE: query complessa con più sotto-domande o richieste multiple

Rispondi SOLO con questo JSON:
{"strategy": "STRATEGIA", "confidence": 85, "reason": "breve spiegazione"}"""
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 100
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt or self.DEFAULT_PROMPT
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        self.stats = {
            "total": 0,
            "REWRITE": 0,
            "DISAMBIGUATE": 0,
            "DECOMPOSE": 0,
            "fallback": 0
        }
    
    def analyze(self, query: str) -> QueryAnalysis:
        """Analizza singola query"""
        return self.analyze_batch([query])[0]
    
    def analyze_batch(self, queries: List[str]) -> List[QueryAnalysis]:
        """Analizza batch di query"""
        batch_prompts = []
        
        for query in queries:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f'Query: "{query}"\n\nJSON:'}
            ]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            batch_prompts.append(text)
        
        # Tokenize batch
        model_inputs = self.tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024
        ).to(self.model.device)
        
        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=self.max_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=0.95,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode (solo nuovi token)
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        responses = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        # Parse responses
        analyses = []
        for query, response in zip(queries, responses):
            try:
                analysis = self._parse_json_response(response, query)
                self.stats["total"] += 1
                self.stats[analysis.strategy.value] += 1
            except Exception as e:
                analysis = self._fallback_analysis(query)
                self.stats["fallback"] += 1
            
            analyses.append(analysis)
        
        return analyses
    
    def _parse_json_response(self, response: str, query: str) -> QueryAnalysis:
        """Parse JSON response"""
        # Clean response
        response = re.sub(r'```json\s*', '', response)
        response = re.sub(r'```\s*', '', response).strip()
        
        # Extract JSON
        json_match = re.search(r'\{.*?\}', response, re.DOTALL)
        if not json_match:
            raise ValueError("No JSON found")
        
        data = json.loads(json_match.group(0))
        
        # Validate strategy
        strategy_str = data.get("strategy", "").upper()
        if strategy_str not in ["REWRITE", "DISAMBIGUATE", "DECOMPOSE"]:
            raise ValueError(f"Invalid strategy: {strategy_str}")
        
        return QueryAnalysis(
            strategy=QueryStrategy[strategy_str],
            confidence=min(max(data.get("confidence", 50) / 100.0, 0.0), 1.0),
            reasoning=data.get("reason", ""),
            features={"num_words": len(query.split())}
        )
    
    def _fallback_analysis(self, query: str) -> QueryAnalysis:
        """Fallback rule-based analysis"""
        words = query.split()
        has_acronyms = any(w.isupper() and len(w) > 1 for w in words)
        is_complex = len(words) > 15 or query.count('?') > 1
        
        if has_acronyms:
            strategy = QueryStrategy.DISAMBIGUATE
        elif is_complex:
            strategy = QueryStrategy.DECOMPOSE
        else:
            strategy = QueryStrategy.REWRITE
        
        return QueryAnalysis(
            strategy=strategy,
            confidence=0.5,
            reasoning="Fallback rule-based",
            features={"fallback": True}
        )
    
    def get_stats(self) -> dict:
        """Restituisce statistiche"""
        return self.stats.copy()


class RuleBasedQueryRouter(QueryRouterInterface):
    """
    Router basato su regole (no LLM required).
    Ottimo per deployment lightweight o testing.
    
    Usage:
        router = RuleBasedQueryRouter()
        analysis = router.analyze("What is CRO?")
    """
    
    def __init__(self):
        self.stats = {"total": 0, "REWRITE": 0, "DISAMBIGUATE": 0, "DECOMPOSE": 0}
    
    def analyze(self, query: str) -> QueryAnalysis:
        """Analizza query con regole"""
        words = query.split()
        self.stats["total"] += 1
        
        # Rule 1: Acronymi → DISAMBIGUATE
        has_acronyms = any(
            w.isupper() and len(w) >= 2 and w.isalpha() 
            for w in words
        )
        if has_acronyms:
            self.stats["DISAMBIGUATE"] += 1
            return QueryAnalysis(
                strategy=QueryStrategy.DISAMBIGUATE,
                confidence=0.8,
                reasoning="Contains acronyms",
                features={"has_acronyms": True, "num_words": len(words)}
            )
        
        # Rule 2: Query complessa → DECOMPOSE
        is_complex = (
            len(words) > 15 or 
            query.count('?') > 1 or
            " e " in query.lower() and "come" in query.lower()
        )
        if is_complex:
            self.stats["DECOMPOSE"] += 1
            return QueryAnalysis(
                strategy=QueryStrategy.DECOMPOSE,
                confidence=0.7,
                reasoning="Complex multi-part query",
                features={"num_words": len(words), "num_questions": query.count('?')}
            )
        
        # Default: REWRITE
        self.stats["REWRITE"] += 1
        return QueryAnalysis(
            strategy=QueryStrategy.REWRITE,
            confidence=0.6,
            reasoning="Simple query",
            features={"num_words": len(words)}
        )
    
    def analyze_batch(self, queries: List[str]) -> List[QueryAnalysis]:
        """Analizza batch"""
        return [self.analyze(q) for q in queries]
    
    def get_stats(self) -> dict:
        return self.stats.copy()