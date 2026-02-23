#!/usr/bin/env python3
"""
RAG Evaluator - Valutazione completa pipeline RAG
==================================================
Posizione: rag_components/evaluation_2/rag_evaluator.py

Combina:
- DeepEval con GPT-4o-mini (metriche LLM-based)
- NLP Metrics (metriche deterministiche)

Metriche DeepEval:
- Answer Relevancy: qualità risposta vs domanda
- Faithfulness: fedeltà al contesto
- Contextual Relevancy/Precision/Recall: qualità retrieval
- Hallucination: detection hallucination

Metriche NLP:
- ROUGE (1, 2, L): overlap n-gram
- BLEU: precision n-gram
- Semantic Similarity: cosine similarity embeddings
- Context Relevance: rilevanza contesti

Uso:
    export OPENAI_API_KEY="your-api-key"
    
    # Dalla directory P3 Modulare/
    cd "P3 Modulare"
    
    # Solo DeepEval
    python -m rag_components.evaluation_2.rag_evaluator --mode deepeval --sample-size 50
    
    # Solo NLP metrics
    python -m rag_components.evaluation_2.rag_evaluator --mode nlp --sample-size 100
    
    # Entrambi
    python -m rag_components.evaluation_2.rag_evaluator --mode all --sample-size 50
    
    # Con mock pipeline (test)
    python -m rag_components.evaluation_2.rag_evaluator --mode deepeval --use-mock --sample-size 5
"""

import json
import os
import re
import time
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
import numpy as np
from tqdm import tqdm

# ============================================================================
# PATH SETUP
# ============================================================================

# Questo file è in: rag_components/evaluation_2/rag_evaluator.py
# Project root è: P3 Modulare/
SCRIPT_DIR = Path(__file__).parent.resolve()  # rag_components/evaluation_2/
RAG_COMPONENTS_DIR = SCRIPT_DIR.parent        # rag_components/
PROJECT_ROOT = RAG_COMPONENTS_DIR.parent      # P3 Modulare/

# Aggiungi project root al path per import
sys.path.insert(0, str(PROJECT_ROOT))

# Path di default per dataset e KB
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset_qa_completo.jsonl"
DEFAULT_KB_PATH = PROJECT_ROOT / "kb_chunked.jsonl"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "eval_output"

# ============================================================================
# OPTIONAL IMPORTS
# ============================================================================

# DeepEval
try:
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        FaithfulnessMetric,
        ContextualRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        HallucinationMetric
    )
    from deepeval.test_case import LLMTestCase
    from deepeval.models import GPTModel
    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False

# ROUGE
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False

# Sentence Transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# NLTK
try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize
    NLTK_AVAILABLE = True
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        try:
            nltk.download('punkt_tab', quiet=True)
        except:
            pass
except ImportError:
    NLTK_AVAILABLE = False


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class EvalSample:
    """Sample per valutazione"""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DeepEvalResults:
    """Risultati DeepEval"""
    answer_relevancy: float = 0.0
    faithfulness: float = 0.0
    contextual_relevancy: float = 0.0
    contextual_precision: float = 0.0
    contextual_recall: float = 0.0
    hallucination: float = 0.0
    total_samples: int = 0
    avg_latency: float = 0.0
    cache_hit_rate: float = 0.0
    failed_samples: int = 0
    per_sample_scores: List[Dict[str, float]] = field(default_factory=list)
    per_specialization: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    def __str__(self):
        return f"""
╔═══════════════════════════════════════════════════════════════╗
║              DEEPEVAL RESULTS (GPT-4o-mini)                    ║
╠═══════════════════════════════════════════════════════════════╣
║ Samples: {self.total_samples:>4}  |  Failed: {self.failed_samples:>3}  |  Latency: {self.avg_latency:.2f}s       ║
╠═══════════════════════════════════════════════════════════════╣
║ ANSWER QUALITY                                                 ║
║   Answer Relevancy:     {self.answer_relevancy:>6.4f}                           ║
║   Hallucination:        {self.hallucination:>6.4f}  (lower = better)           ║
╠═══════════════════════════════════════════════════════════════╣
║ RETRIEVAL QUALITY                                              ║
║   Contextual Relevancy: {self.contextual_relevancy:>6.4f}                           ║
║   Contextual Precision: {self.contextual_precision:>6.4f}                           ║
║   Contextual Recall:    {self.contextual_recall:>6.4f}                           ║
╠═══════════════════════════════════════════════════════════════╣
║ GENERATION QUALITY                                             ║
║   Faithfulness:         {self.faithfulness:>6.4f}                           ║
╚═══════════════════════════════════════════════════════════════╝"""


@dataclass
class NLPMetricsResults:
    """Risultati NLP Metrics"""
    rouge1_f1: float = 0.0
    rouge2_f1: float = 0.0
    rougeL_f1: float = 0.0
    bleu_score: float = 0.0
    semantic_similarity: float = 0.0
    context_relevance: float = 0.0
    answer_groundedness: float = 0.0
    token_overlap: float = 0.0
    total_samples: int = 0
    avg_latency: float = 0.0
    cache_hit_rate: float = 0.0
    per_sample_scores: List[Dict[str, float]] = field(default_factory=list)
    per_specialization: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    def __str__(self):
        return f"""
╔═══════════════════════════════════════════════════════════════╗
║              NLP METRICS RESULTS (Deterministic)               ║
╠═══════════════════════════════════════════════════════════════╣
║ Samples: {self.total_samples:>4}  |  Latency: {self.avg_latency:.2f}s                        ║
╠═══════════════════════════════════════════════════════════════╣
║ ROUGE SCORES                                                   ║
║   ROUGE-1 F1:           {self.rouge1_f1:>6.4f}                           ║
║   ROUGE-2 F1:           {self.rouge2_f1:>6.4f}                           ║
║   ROUGE-L F1:           {self.rougeL_f1:>6.4f}                           ║
╠═══════════════════════════════════════════════════════════════╣
║ BLEU                                                           ║
║   BLEU Score:           {self.bleu_score:>6.4f}                           ║
╠═══════════════════════════════════════════════════════════════╣
║ SEMANTIC SIMILARITY                                            ║
║   Answer-Reference:     {self.semantic_similarity:>6.4f}                           ║
║   Query-Context:        {self.context_relevance:>6.4f}                           ║
║   Answer-Context:       {self.answer_groundedness:>6.4f}                           ║
╚═══════════════════════════════════════════════════════════════╝"""


# ============================================================================
# MOCK PIPELINE
# ============================================================================

def create_mock_pipeline():
    """Crea pipeline mock per testing"""
    
    @dataclass
    class MockDoc:
        content: str
        metadata: dict = None
    
    class MockRetriever:
        def retrieve(self, query, top_k=5):
            return [
                MockDoc(content=f"Contesto rilevante per: {query[:50]}"),
                MockDoc(content="Informazioni dalla knowledge base aziendale."),
                MockDoc(content="Dati di supporto per la risposta.")
            ]
    
    class MockPipeline:
        def __init__(self):
            self.retriever = MockRetriever()
        
        def generate_answer(self, query, user_id=None, return_details=True):
            return {
                'answer': f"Risposta: {query[:80]}. Basandomi sulle informazioni disponibili.",
                'transformed_query': query,
                'reranked_docs': 3,
                'from_cache': False,
                'strategy': 'mock',
                'total_time': 0.1
            }
    
    return MockPipeline()


class MockConfig:
    """Config mock"""
    class Models:
        query_model_id = "mock-model"
        embedding_model_id = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    models = Models()


# ============================================================================
# RAG EVALUATOR
# ============================================================================

class RAGEvaluator:
    """Evaluator unificato per pipeline RAG"""
    
    def __init__(
        self,
        pipeline,
        dataset_path: str,
        config=None,
        user_id: str = "eval_user",
        openai_model: str = "gpt-4o-mini",
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    ):
        self.pipeline = pipeline
        self.dataset_path = Path(dataset_path)
        self.config = config or MockConfig()
        self.user_id = user_id
        self.openai_model = openai_model
        
        # Load dataset
        self.dataset = self._load_dataset()
        print(f"✅ Dataset caricato: {len(self.dataset)} samples")
        
        # Setup ROUGE
        self.rouge = None
        if ROUGE_AVAILABLE:
            self.rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # Setup embeddings
        self.embedder = None
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            print(f"🔧 Loading embedding model: {embedding_model}")
            self.embedder = SentenceTransformer(embedding_model)
    
    def _load_dataset(self) -> List[Dict]:
        """Carica dataset"""
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            return [json.loads(line) for line in f]
    
    def _extract_ground_truth(self, sample: Dict) -> str:
        """Estrae ground truth"""
        risposta = sample['risposta']
        
        if isinstance(risposta, dict):
            parts = [risposta.get('testo', '')]
            if 'dettagli' in risposta:
                for d in risposta['dettagli']:
                    if isinstance(d, dict):
                        parts.append(f"{d.get('metrica', '')}: {d.get('formula', '')}")
                    else:
                        parts.append(str(d))
            return ' '.join(filter(None, parts))
        elif isinstance(risposta, list):
            return ' '.join(str(item.get('testo', item) if isinstance(item, dict) else item) 
                          for item in risposta)
        return str(risposta)
    
    def _prepare_sample(self, ds_sample: Dict) -> EvalSample:
        """Prepara sample per valutazione"""
        query = ds_sample['domanda']
        
        start = time.time()
        result = self.pipeline.generate_answer(query=query, user_id=self.user_id, return_details=True)
        latency = time.time() - start
        
        # Estrai contesti
        contexts = []
        try:
            if hasattr(self.pipeline, 'retriever'):
                docs = self.pipeline.retriever.retrieve(query=result.get('transformed_query', query), top_k=5)
                contexts = [doc.content for doc in docs]
        except:
            pass
        
        return EvalSample(
            question=query,
            answer=result['answer'],
            contexts=contexts if contexts else [""],
            ground_truth=self._extract_ground_truth(ds_sample),
            metadata={
                'specializzazione': ds_sample.get('specializzazione', 'unknown'),
                'categoria': ds_sample.get('categoria', 'unknown'),
                'from_cache': result.get('from_cache', False),
                'latency': latency
            }
        )
    
    # ========================================================================
    # DEEPEVAL METHODS
    # ========================================================================
    
    def evaluate_deepeval(
        self,
        sample_size: Optional[int] = None,
        metrics: Optional[List[str]] = None,
        threshold: float = 0.5,
        random_seed: int = 42,
        verbose: bool = False
    ) -> DeepEvalResults:
        """Esegue valutazione DeepEval con GPT-4o-mini"""
        
        if not DEEPEVAL_AVAILABLE:
            raise ImportError("DeepEval non disponibile. pip install deepeval --break-system-packages")
        
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY non impostata")
        
        print("\n" + "="*60)
        print("🧪 DEEPEVAL EVALUATION (GPT-4o-mini)")
        print("="*60)
        
        # Sampling
        np.random.seed(random_seed)
        subset = self.dataset.copy()
        if sample_size and sample_size < len(subset):
            indices = np.random.choice(len(subset), sample_size, replace=False)
            subset = [subset[i] for i in indices]
        
        print(f"📊 Samples: {len(subset)}")
        
        # Setup metriche
        gpt_model = GPTModel(model=self.openai_model)
        
        if metrics is None:
            metrics = ['answer_relevancy', 'faithfulness', 'contextual_relevancy',
                      'contextual_precision', 'contextual_recall', 'hallucination']
        
        metric_objs = []
        metric_map = {
            'answer_relevancy': AnswerRelevancyMetric,
            'faithfulness': FaithfulnessMetric,
            'contextual_relevancy': ContextualRelevancyMetric,
            'contextual_precision': ContextualPrecisionMetric,
            'contextual_recall': ContextualRecallMetric,
            'hallucination': HallucinationMetric
        }
        
        for m in metrics:
            if m in metric_map:
                try:
                    metric_objs.append(metric_map[m](threshold=threshold, model=gpt_model))
                except Exception as e:
                    print(f"⚠️ Errore metrica {m}: {e}")
        
        print(f"📈 Metriche: {[m.__class__.__name__ for m in metric_objs]}")
        
        # Genera samples
        print("\n🔄 Generazione risposte...")
        samples, latencies, cache_hits, failed = [], [], 0, 0
        
        for ds in tqdm(subset, desc="Generating"):
            try:
                s = self._prepare_sample(ds)
                samples.append(s)
                latencies.append(s.metadata['latency'])
                if s.metadata['from_cache']:
                    cache_hits += 1
            except Exception as e:
                if verbose:
                    print(f"⚠️ {e}")
                failed += 1
        
        # Valuta
        print("\n🧮 Calcolo metriche...")
        all_scores = {m: [] for m in metrics}
        per_sample = []
        
        for sample in tqdm(samples, desc="Evaluating"):
            tc = LLMTestCase(
                input=sample.question,
                actual_output=sample.answer,
                expected_output=sample.ground_truth,
                retrieval_context=sample.contexts
            )
            
            sample_scores = {}
            for metric in metric_objs:
                try:
                    metric.measure(tc)
                    name = metric.__class__.__name__.lower().replace('metric', '')
                    # Normalizza nomi
                    name = name.replace('answerrelevancy', 'answer_relevancy')
                    name = name.replace('contextualrelevancy', 'contextual_relevancy')
                    name = name.replace('contextualprecision', 'contextual_precision')
                    name = name.replace('contextualrecall', 'contextual_recall')
                    
                    sample_scores[name] = metric.score
                    if name in all_scores:
                        all_scores[name].append(metric.score)
                except Exception as e:
                    if verbose:
                        print(f"⚠️ {e}")
            
            per_sample.append(sample_scores)
        
        # Aggrega
        results = DeepEvalResults(
            answer_relevancy=np.mean(all_scores.get('answer_relevancy', [0])),
            faithfulness=np.mean(all_scores.get('faithfulness', [0])),
            contextual_relevancy=np.mean(all_scores.get('contextual_relevancy', [0])),
            contextual_precision=np.mean(all_scores.get('contextual_precision', [0])),
            contextual_recall=np.mean(all_scores.get('contextual_recall', [0])),
            hallucination=np.mean(all_scores.get('hallucination', [0])),
            total_samples=len(samples),
            avg_latency=np.mean(latencies) if latencies else 0,
            cache_hit_rate=cache_hits / len(samples) if samples else 0,
            failed_samples=failed,
            per_sample_scores=per_sample,
            per_specialization=self._group_by_spec(samples, per_sample, metrics)
        )
        
        print(str(results))
        return results
    
    # ========================================================================
    # NLP METRICS METHODS
    # ========================================================================
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenizza"""
        if NLTK_AVAILABLE:
            try:
                return word_tokenize(text.lower())
            except:
                pass
        return re.findall(r'\b\w+\b', text.lower())
    
    def _compute_rouge(self, answer: str, reference: str) -> Dict[str, float]:
        """ROUGE scores"""
        if not self.rouge:
            return {'rouge1_f1': 0, 'rouge2_f1': 0, 'rougeL_f1': 0}
        scores = self.rouge.score(reference, answer)
        return {
            'rouge1_f1': scores['rouge1'].fmeasure,
            'rouge2_f1': scores['rouge2'].fmeasure,
            'rougeL_f1': scores['rougeL'].fmeasure
        }
    
    def _compute_bleu(self, answer: str, reference: str) -> float:
        """BLEU score"""
        if not NLTK_AVAILABLE:
            return 0.0
        try:
            ref_tok = self._tokenize(reference)
            ans_tok = self._tokenize(answer)
            if not ref_tok or not ans_tok:
                return 0.0
            return sentence_bleu([ref_tok], ans_tok, smoothing_function=SmoothingFunction().method1)
        except:
            return 0.0
    
    def _compute_similarity(self, text1: str, text2: str) -> float:
        """Cosine similarity"""
        if not self.embedder:
            return 0.0
        try:
            e1 = self.embedder.encode(text1, convert_to_numpy=True)
            e2 = self.embedder.encode(text2, convert_to_numpy=True)
            return float(max(0, np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))))
        except:
            return 0.0
    
    def _compute_context_relevance(self, query: str, contexts: List[str]) -> float:
        """Media similarity query-contexts"""
        if not self.embedder or not contexts:
            return 0.0
        try:
            q_emb = self.embedder.encode(query, convert_to_numpy=True)
            c_embs = self.embedder.encode(contexts, convert_to_numpy=True)
            sims = [max(0, np.dot(q_emb, c) / (np.linalg.norm(q_emb) * np.linalg.norm(c))) for c in c_embs]
            return float(np.mean(sims))
        except:
            return 0.0
    
    def evaluate_nlp(
        self,
        sample_size: Optional[int] = None,
        random_seed: int = 42,
        verbose: bool = False
    ) -> NLPMetricsResults:
        """Esegue valutazione con metriche NLP deterministiche"""
        
        print("\n" + "="*60)
        print("📊 NLP METRICS EVALUATION")
        print("="*60)
        
        # Sampling
        np.random.seed(random_seed)
        subset = self.dataset.copy()
        if sample_size and sample_size < len(subset):
            indices = np.random.choice(len(subset), sample_size, replace=False)
            subset = [subset[i] for i in indices]
        
        print(f"📊 Samples: {len(subset)}")
        
        # Valuta
        print("\n🔄 Generazione e valutazione...")
        all_metrics = []
        latencies = []
        cache_hits = 0
        samples_meta = []
        
        for ds in tqdm(subset, desc="Processing"):
            try:
                sample = self._prepare_sample(ds)
                latencies.append(sample.metadata['latency'])
                samples_meta.append(sample.metadata)
                if sample.metadata['from_cache']:
                    cache_hits += 1
                
                # Calcola metriche
                m = {}
                m.update(self._compute_rouge(sample.answer, sample.ground_truth))
                m['bleu_score'] = self._compute_bleu(sample.answer, sample.ground_truth)
                m['semantic_similarity'] = self._compute_similarity(sample.answer, sample.ground_truth)
                m['context_relevance'] = self._compute_context_relevance(sample.question, sample.contexts)
                m['answer_groundedness'] = self._compute_similarity(sample.answer, ' '.join(sample.contexts))
                
                all_metrics.append(m)
            except Exception as e:
                if verbose:
                    print(f"⚠️ {e}")
        
        # Aggrega
        metric_names = ['rouge1_f1', 'rouge2_f1', 'rougeL_f1', 'bleu_score',
                       'semantic_similarity', 'context_relevance', 'answer_groundedness']
        agg = {n: np.mean([m.get(n, 0) for m in all_metrics]) for n in metric_names}
        
        results = NLPMetricsResults(
            rouge1_f1=agg['rouge1_f1'],
            rouge2_f1=agg['rouge2_f1'],
            rougeL_f1=agg['rougeL_f1'],
            bleu_score=agg['bleu_score'],
            semantic_similarity=agg['semantic_similarity'],
            context_relevance=agg['context_relevance'],
            answer_groundedness=agg['answer_groundedness'],
            total_samples=len(all_metrics),
            avg_latency=np.mean(latencies) if latencies else 0,
            cache_hit_rate=cache_hits / len(all_metrics) if all_metrics else 0,
            per_sample_scores=all_metrics,
            per_specialization=self._group_by_spec_nlp(samples_meta, all_metrics, metric_names)
        )
        
        print(str(results))
        return results
    
    # ========================================================================
    # HELPERS
    # ========================================================================
    
    def _group_by_spec(self, samples, per_sample, metrics) -> Dict:
        """Raggruppa per specializzazione"""
        groups = {}
        for i, s in enumerate(samples):
            spec = s.metadata.get('specializzazione', 'unknown')
            if spec not in groups:
                groups[spec] = []
            groups[spec].append(i)
        
        result = {}
        for spec, indices in groups.items():
            spec_scores = {}
            for m in metrics:
                vals = [per_sample[i].get(m, 0) for i in indices if i < len(per_sample)]
                spec_scores[m] = np.mean(vals) if vals else 0
            result[spec] = spec_scores
        return result
    
    def _group_by_spec_nlp(self, metas, all_metrics, metric_names) -> Dict:
        """Raggruppa per specializzazione (NLP)"""
        groups = {}
        for i, meta in enumerate(metas):
            spec = meta.get('specializzazione', 'unknown')
            if spec not in groups:
                groups[spec] = []
            groups[spec].append(i)
        
        result = {}
        for spec, indices in groups.items():
            spec_scores = {}
            for m in metric_names:
                vals = [all_metrics[i].get(m, 0) for i in indices if i < len(all_metrics)]
                spec_scores[m] = np.mean(vals) if vals else 0
            result[spec] = spec_scores
        return result
    
    # ========================================================================
    # SAVE & REPORT
    # ========================================================================
    
    def save_results(self, results, output_path: str):
        """Salva risultati JSON"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(results), f, indent=2, ensure_ascii=False)
        print(f"💾 Salvato: {output_path}")
    
    def generate_report(self, deepeval_res, nlp_res, output_path: str):
        """Genera report markdown comparativo"""
        
        report = f"""# RAG Evaluation Report

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Summary

"""
        if deepeval_res:
            report += f"""### DeepEval (GPT-4o-mini)
| Metric | Score |
|--------|-------|
| Answer Relevancy | {deepeval_res.answer_relevancy:.4f} |
| Faithfulness | {deepeval_res.faithfulness:.4f} |
| Contextual Relevancy | {deepeval_res.contextual_relevancy:.4f} |
| Contextual Precision | {deepeval_res.contextual_precision:.4f} |
| Contextual Recall | {deepeval_res.contextual_recall:.4f} |
| Hallucination | {deepeval_res.hallucination:.4f} |

"""
        
        if nlp_res:
            report += f"""### NLP Metrics
| Metric | Score |
|--------|-------|
| ROUGE-1 F1 | {nlp_res.rouge1_f1:.4f} |
| ROUGE-2 F1 | {nlp_res.rouge2_f1:.4f} |
| ROUGE-L F1 | {nlp_res.rougeL_f1:.4f} |
| BLEU | {nlp_res.bleu_score:.4f} |
| Semantic Similarity | {nlp_res.semantic_similarity:.4f} |
| Context Relevance | {nlp_res.context_relevance:.4f} |
| Answer Groundedness | {nlp_res.answer_groundedness:.4f} |

"""
        
        report += """## Interpretation

| Metric | Good | Acceptable | Poor |
|--------|------|------------|------|
| Faithfulness | > 0.8 | 0.6-0.8 | < 0.6 |
| Hallucination | < 0.2 | 0.2-0.4 | > 0.4 |
| Semantic Similarity | > 0.7 | 0.5-0.7 | < 0.5 |
| Context Relevance | > 0.7 | 0.5-0.7 | < 0.5 |
| ROUGE-L F1 | > 0.4 | 0.2-0.4 | < 0.2 |
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"📄 Report: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="RAG Evaluator")
    
    parser.add_argument('--dataset', type=str, default=str(DEFAULT_DATASET_PATH),
                       help='Path to dataset QA (default: PROJECT_ROOT/dataset_qa_completo.jsonl)')
    parser.add_argument('--config', type=str, default=str(DEFAULT_CONFIG_PATH),
                       help='Path to config.toml (default: PROJECT_ROOT/config.toml)')
    parser.add_argument('--sample-size', type=int, default=50,
                       help='Number of samples to evaluate')
    parser.add_argument('--output-dir', type=str, default=str(DEFAULT_OUTPUT_DIR),
                       help='Output directory (default: rag_components/evaluation_2/eval_output)')
    parser.add_argument('--mode', choices=['deepeval', 'nlp', 'all'], default='all',
                       help='Evaluation mode: deepeval, nlp, or all')
    parser.add_argument('--use-mock', action='store_true',
                       help='Use mock pipeline for testing')
    parser.add_argument('--api-key', type=str, default=None,
                       help='OpenAI API key (or set OPENAI_API_KEY env var)')
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                       help='OpenAI model for evaluation')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Pass/fail threshold for DeepEval metrics')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # API key
    if args.api_key:
        os.environ["OPENAI_API_KEY"] = args.api_key
    
    print("="*60)
    print("🚀 RAG EVALUATOR")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Dataset: {args.dataset}")
    print(f"Config: {args.config}")
    print(f"Samples: {args.sample_size}")
    print(f"Output: {args.output_dir}")
    print(f"Project root: {PROJECT_ROOT}")
    print("="*60)
    
    # Checks
    if args.mode in ['deepeval', 'all']:
        if not DEEPEVAL_AVAILABLE:
            print("❌ DeepEval non installato: pip install deepeval --break-system-packages")
            if args.mode == 'deepeval':
                sys.exit(1)
        if not os.environ.get("OPENAI_API_KEY"):
            print("❌ OPENAI_API_KEY non impostata")
            if args.mode == 'deepeval':
                sys.exit(1)
    
    # Output dir
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Pipeline
    if args.use_mock:
        print("\n📋 Using mock pipeline")
        pipeline = create_mock_pipeline()
        config = MockConfig()
    else:
        pipeline = None
        config = None
        
        try:
            # Import dalla struttura reale del progetto
            from rag_components.core.config import RAGConfig
            from rag_components.core.models import ModelManager
            from rag_components.pipeline import create_modular_pipeline
            
            # 1. Crea config
            config = RAGConfig()
            print("✅ RAGConfig created")
            
            # 2. Crea ModelManager
            print("🔧 Loading models (this may take a while)...")
            model_manager = ModelManager(config.models, verbose=True)
            print("✅ ModelManager created")
            
            # 3. Crea pipeline
            pipeline = create_modular_pipeline(
                config, 
                model_manager, 
                enable_personalization=False
            )
            print("✅ Pipeline loaded")
            
        except ImportError as e:
            print(f"⚠️ Cannot import pipeline modules: {e}")
            print("   Verifica che stai eseguendo dalla directory 'P3 Modulare/'")
        except Exception as e:
            print(f"⚠️ Error loading pipeline: {e}")
            import traceback
            traceback.print_exc()
        
        # Fallback a mock se non siamo riusciti a caricare
        if pipeline is None:
            print("\n⚠️ Fallback to mock pipeline")
            pipeline = create_mock_pipeline()
            config = MockConfig()
    
    # Evaluator
    evaluator = RAGEvaluator(
        pipeline=pipeline,
        dataset_path=args.dataset,
        config=config,
        openai_model=args.model
    )
    
    # Run
    deepeval_res = None
    nlp_res = None
    
    if args.mode in ['deepeval', 'all'] and DEEPEVAL_AVAILABLE and os.environ.get("OPENAI_API_KEY"):
        deepeval_res = evaluator.evaluate_deepeval(
            sample_size=args.sample_size,
            threshold=args.threshold,
            verbose=args.verbose
        )
        evaluator.save_results(deepeval_res, f"{args.output_dir}/deepeval_results.json")
    
    if args.mode in ['nlp', 'all']:
        nlp_res = evaluator.evaluate_nlp(
            sample_size=args.sample_size,
            verbose=args.verbose
        )
        evaluator.save_results(nlp_res, f"{args.output_dir}/nlp_results.json")
    
    # Report
    if deepeval_res or nlp_res:
        evaluator.generate_report(deepeval_res, nlp_res, f"{args.output_dir}/report.md")
    
    print("\n" + "="*60)
    print("✅ DONE")
    print("="*60)


if __name__ == "__main__":
    main()