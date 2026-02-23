"""
RAGAS Evaluator - Valutazione End-to-End Pipeline RAG
======================================================
Segue la documentazione ufficiale RAGAS per la configurazione.

Metriche:
- Context Precision: rilevanza del contesto recuperato
- Context Recall: copertura rispetto a ground truth
- Faithfulness: fedeltà della risposta al contesto
- Answer Relevancy: rilevanza della risposta alla domanda
- Answer Correctness: combinazione di semantic similarity + factuality

Richiede: OPENAI_API_KEY

Uso:
    from rag_components.evaluation import RAGASEvaluator
    
    evaluator = RAGASEvaluator(pipeline, dataset_path, config)
    results = evaluator.evaluate(sample_size=50)
    evaluator.save_results(results, "results.json")
"""

import json
import os
import time
import warnings
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import numpy as np
from tqdm import tqdm

# RAGAS imports
try:
    from ragas import evaluate
    from ragas.metrics import (
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
        answer_correctness
    )
    from ragas.run_config import RunConfig
    from datasets import Dataset
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    print("⚠️ RAGAS non installato. Esegui: pip install ragas datasets")


@dataclass
class EvaluationSample:
    """Sample per valutazione RAGAS"""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str
    metadata: Dict[str, Any]


@dataclass
class RAGASResults:
    """Risultati valutazione RAGAS"""
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    answer_correctness: float
    
    total_samples: int
    avg_latency: float
    cache_hit_rate: float
    per_specialization: Dict[str, Dict[str, float]]
    
    def __str__(self):
        return f"""
╔══════════════════════════════════════════════════════════╗
║              RAGAS EVALUATION RESULTS                    ║
╠══════════════════════════════════════════════════════════╣
║ Samples Evaluated:     {self.total_samples:>6}                        ║
║ Avg Latency:           {self.avg_latency:>6.3f}s                      ║
║ Cache Hit Rate:        {self.cache_hit_rate:>6.1%}                      ║
╠══════════════════════════════════════════════════════════╣
║ RETRIEVAL METRICS                                        ║
║   Context Precision:   {self.context_precision:>6.4f}                      ║
║   Context Recall:      {self.context_recall:>6.4f}                      ║
╠══════════════════════════════════════════════════════════╣
║ GENERATION METRICS                                       ║
║   Faithfulness:        {self.faithfulness:>6.4f}                      ║
║   Answer Relevancy:    {self.answer_relevancy:>6.4f}                      ║
╠══════════════════════════════════════════════════════════╣
║ END-TO-END METRICS                                       ║
║   Answer Correctness:  {self.answer_correctness:>6.4f}                      ║
╚══════════════════════════════════════════════════════════╝
"""


class RAGASEvaluator:
    """
    Valutatore RAGAS per pipeline RAG.
    
    Configurazione secondo documentazione ufficiale RAGAS:
    https://docs.ragas.io/en/stable/getstarted/rag_eval/
    """
    
    def __init__(
        self,
        pipeline,
        dataset_path: str,
        config,
        user_id: str = "ragas_eval_user",
        model_manager=None,
        openai_model: str = "gpt-4o-mini"
    ):
        """
        Args:
            pipeline: ModularPipeline instance
            dataset_path: Path to dataset_qa_completo.jsonl
            config: RAGConfig instance
            user_id: User ID for personalization
            model_manager: ModelManager instance (non usato, per compatibilità)
            openai_model: Modello OpenAI per valutazione
        """
        if not RAGAS_AVAILABLE:
            raise ImportError("RAGAS non disponibile. Installa con: pip install ragas datasets")
        
        self.pipeline = pipeline
        self.dataset_path = Path(dataset_path)
        self.config = config
        self.user_id = user_id
        self.openai_model = openai_model
        
        # Verifica API key
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY non configurata. "
                "Esporta: export OPENAI_API_KEY='sk-...'"
            )
        
        # Carica dataset
        if self.dataset_path.exists():
            self.dataset = self._load_dataset()
            print(f"✅ Dataset caricato: {len(self.dataset)} samples")
        else:
            self.dataset = []
    
    def _load_dataset(self) -> List[Dict]:
        """Carica dataset QA"""
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            return [json.loads(line) for line in f]
    
    def _extract_ground_truth(self, sample: Dict) -> str:
        """Estrae ground truth da formato dataset"""
        risposta = sample['risposta']
        
        if isinstance(risposta, dict):
            parts = [risposta.get('testo', '')]
            if 'dettagli' in risposta:
                for detail in risposta['dettagli']:
                    if isinstance(detail, dict):
                        parts.append(f"{detail.get('metrica', '')}: {detail.get('formula', '')}")
                    else:
                        parts.append(str(detail))
            return ' '.join(parts)
        
        elif isinstance(risposta, list):
            parts = []
            for item in risposta:
                if isinstance(item, dict):
                    parts.append(item.get('testo', '') or str(item))
                else:
                    parts.append(str(item))
            return ' '.join(parts)
        
        return str(risposta)
    
    def _prepare_sample(self, dataset_sample: Dict) -> EvaluationSample:
        """Prepara un sample per valutazione RAGAS"""
        query = dataset_sample['domanda']
        
        start_time = time.time()
        
        result = self.pipeline.generate_answer(
            query=query,
            user_id=self.user_id,
            return_details=True
        )
        
        gen_time = time.time() - start_time
        if gen_time > 30:
            print(f"\n   ⚠️ Generazione lenta: {gen_time:.1f}s")
        
        # Estrai contesti
        contexts = []
        try:
            transformed_query = result.get('transformed_query', result.get('modified_query', query))
            
            if hasattr(self.pipeline, 'retriever'):
                retrieved = self.pipeline.retriever.retrieve(
                    transformed_query,
                    top_k=self.config.retrieval.top_k_retrieval
                )
                
                if hasattr(self.pipeline, 'reranker') and self.pipeline.reranker:
                    retrieved = self.pipeline.reranker.rerank(
                        query,
                        retrieved,
                        top_k=self.config.retrieval.top_k_final
                    )
                
                for doc in retrieved:
                    if hasattr(doc, 'content'):
                        contexts.append(doc.content)
                    elif isinstance(doc, dict) and 'content' in doc:
                        contexts.append(doc['content'])
        except Exception as e:
            print(f"⚠️ Retrieval fallito: {e}")
        
        if not contexts:
            contexts = [""]
        
        ground_truth = self._extract_ground_truth(dataset_sample)
        
        return EvaluationSample(
            question=query,
            answer=result['answer'],
            contexts=contexts,
            ground_truth=ground_truth,
            metadata={
                'specializzazione': dataset_sample.get('specializzazione', 'unknown'),
                'categoria': dataset_sample.get('categoria', 'unknown'),
                'from_cache': result.get('from_cache', False),
                'latency': result.get('latency', gen_time),
                'strategy': result.get('token', result.get('strategy', 'unknown'))
            }
        )
    
    def evaluate(
        self,
        sample_size: Optional[int] = None,
        random_seed: int = 42,
        metrics: Optional[List] = None
    ) -> RAGASResults:
        """
        Esegue valutazione RAGAS.
        
        Segue documentazione: https://docs.ragas.io/en/stable/getstarted/rag_eval/
        
        Args:
            sample_size: Numero di samples (None = tutto)
            random_seed: Seed per sampling
            metrics: Lista metriche (None = tutte)
        
        Returns:
            RAGASResults
        """
        if self.pipeline is None:
            raise ValueError("Pipeline non inizializzata")
        
        print("\n" + "="*60)
        print("🎯 RAGAS EVALUATION (OpenAI)")
        print("="*60)
        
        # Silenzia warnings
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        logging.getLogger("transformers").setLevel(logging.ERROR)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        
        # ============================================================
        # SETUP LLM E EMBEDDINGS (come da documentazione RAGAS v0.2.x)
        # https://docs.ragas.io/en/v0.2.8/getstarted/rag_evaluation/
        # ============================================================
        print(f"\n🔧 Configurazione RAGAS con {self.openai_model}...")
        
        from langchain_openai import ChatOpenAI
        from langchain_openai import OpenAIEmbeddings
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        
        # LLM per valutazione
        evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model=self.openai_model))
        
        # Embeddings con LangchainEmbeddingsWrapper (compatibile con evaluate())
        evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())
        
        print(f"✅ LLM: {self.openai_model}")
        print("✅ Embeddings: LangchainEmbeddingsWrapper(OpenAIEmbeddings())")
        
        # ============================================================
        # SAMPLING
        # ============================================================
        np.random.seed(random_seed)
        dataset_subset = self.dataset.copy()
        
        if sample_size and sample_size < len(dataset_subset):
            indices = np.random.choice(len(dataset_subset), sample_size, replace=False)
            dataset_subset = [dataset_subset[i] for i in indices]
        
        print(f"\n📊 Samples da valutare: {len(dataset_subset)}")
        
        # ============================================================
        # METRICHE (documentazione: lista di metriche predefinite)
        # ============================================================
        if metrics is None:
            metrics = [
                context_precision,
                context_recall,
                faithfulness,
                answer_relevancy,
                answer_correctness
            ]
        
        print(f"📈 Metriche: {[m.name for m in metrics]}")
        
        # ============================================================
        # GENERAZIONE SAMPLES
        # ============================================================
        print("\n🔄 Generazione risposte...")
        samples = []
        latencies = []
        cache_hits = 0
        
        for ds_sample in tqdm(dataset_subset, desc="Processing"):
            try:
                eval_sample = self._prepare_sample(ds_sample)
                samples.append(eval_sample)
                latencies.append(eval_sample.metadata['latency'])
                if eval_sample.metadata['from_cache']:
                    cache_hits += 1
            except Exception as e:
                print(f"⚠️ Errore: {e}")
                continue
        
        if not samples:
            raise RuntimeError("Nessun sample processato")
        
        # ============================================================
        # CONVERTI IN FORMATO RAGAS (HuggingFace Dataset)
        # ============================================================
        ragas_data = {
            'question': [s.question for s in samples],
            'answer': [s.answer for s in samples],
            'contexts': [s.contexts for s in samples],
            'ground_truth': [s.ground_truth for s in samples]
        }
        
        ragas_dataset = Dataset.from_dict(ragas_data)
        
        # ============================================================
        # ESEGUI VALUTAZIONE (documentazione: passa llm e embeddings a evaluate)
        # https://docs.ragas.io/en/stable/getstarted/rag_eval/
        # ============================================================
        print("\n🧮 Calcolo metriche RAGAS...")
        
        # RunConfig per gestire rate limits e timeout
        run_config = RunConfig(
            timeout=300,
            max_retries=10,
            max_workers=4,
            max_wait=90
        )
        
        # Evaluate con llm e embeddings passati direttamente
        ragas_result = evaluate(
            dataset=ragas_dataset,
            metrics=metrics,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            run_config=run_config
        )
        
        # ============================================================
        # RISULTATI
        # ============================================================
        per_spec = self._compute_per_specialization_metrics(samples, ragas_result)
        
        # RAGAS può restituire valori aggregati o liste per-sample
        # Gestiamo entrambi i casi
        def get_metric_value(result, metric_name):
            """Estrae il valore medio di una metrica dal risultato RAGAS"""
            value = result[metric_name]
            if isinstance(value, list):
                # Se è una lista, calcola la media escludendo NaN
                valid_values = [v for v in value if v is not None and not (isinstance(v, float) and np.isnan(v))]
                return float(np.mean(valid_values)) if valid_values else 0.0
            else:
                return float(value)
        
        results = RAGASResults(
            context_precision=get_metric_value(ragas_result, 'context_precision'),
            context_recall=get_metric_value(ragas_result, 'context_recall'),
            faithfulness=get_metric_value(ragas_result, 'faithfulness'),
            answer_relevancy=get_metric_value(ragas_result, 'answer_relevancy'),
            answer_correctness=get_metric_value(ragas_result, 'answer_correctness'),
            total_samples=len(samples),
            avg_latency=float(np.mean(latencies)) if latencies else 0.0,
            cache_hit_rate=cache_hits / len(samples) if samples else 0.0,
            per_specialization=per_spec
        )
        
        print("\n" + str(results))
        
        return results
    
    def _compute_per_specialization_metrics(
        self,
        samples: List[EvaluationSample],
        ragas_result
    ) -> Dict[str, Dict[str, float]]:
        """Calcola metriche per specializzazione"""
        try:
            df = ragas_result.to_pandas()
        except Exception:
            print("⚠️ Impossibile calcolare breakdown")
            return {}
        
        df['specializzazione'] = [s.metadata['specializzazione'] for s in samples]
        
        metrics_cols = ['context_precision', 'context_recall', 'faithfulness', 
                        'answer_relevancy', 'answer_correctness']
        available_cols = [c for c in metrics_cols if c in df.columns]
        
        per_spec = {}
        for spec, group in df.groupby('specializzazione'):
            per_spec[spec] = {}
            for col in available_cols:
                values = group[col].dropna()
                if len(values) > 0:
                    per_spec[spec][col] = float(values.mean())
        
        return per_spec
    
    def save_results(self, results: RAGASResults, output_path: str):
        """Salva risultati in JSON"""
        output = Path(output_path)
        
        with open(output, 'w', encoding='utf-8') as f:
            json.dump(asdict(results), f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Risultati salvati: {output}")
    
    def generate_report(self, results: RAGASResults, output_path: str):
        """Genera report markdown"""
        output = Path(output_path)
        
        report = f"""# RAGAS Evaluation Report

## Overview

- **Total Samples**: {results.total_samples}
- **Average Latency**: {results.avg_latency:.3f}s
- **Cache Hit Rate**: {results.cache_hit_rate:.1%}
- **Evaluation Model**: {self.openai_model}
- **Embeddings**: LangchainEmbeddingsWrapper(OpenAIEmbeddings())

## Overall Metrics

| Metric | Score |
|--------|-------|
| Context Precision | {results.context_precision:.4f} |
| Context Recall | {results.context_recall:.4f} |
| Faithfulness | {results.faithfulness:.4f} |
| Answer Relevancy | {results.answer_relevancy:.4f} |
| Answer Correctness | {results.answer_correctness:.4f} |

## Retrieval Stage

- **Context Precision**: {results.context_precision:.4f}
  - Misura quanti dei documenti recuperati sono rilevanti
- **Context Recall**: {results.context_recall:.4f}
  - Misura quanta informazione rilevante è stata recuperata

## Generation Stage

- **Faithfulness**: {results.faithfulness:.4f}
  - Quanto la risposta è fedele al contesto
- **Answer Relevancy**: {results.answer_relevancy:.4f}
  - Quanto la risposta risponde alla domanda

## End-to-End

- **Answer Correctness**: {results.answer_correctness:.4f}
  - Combinazione di semantic similarity e factual correctness

## Per-Specialization Breakdown

"""
        if results.per_specialization:
            for spec, metrics in sorted(results.per_specialization.items()):
                report += f"\n### {spec}\n\n"
                report += "| Metric | Score |\n|--------|-------|\n"
                for metric, value in metrics.items():
                    report += f"| {metric} | {value:.4f} |\n"
        else:
            report += "*Breakdown non disponibile*\n"
        
        with open(output, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"📄 Report: {output}")