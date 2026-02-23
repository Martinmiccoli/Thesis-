"""
Batch Comparison - Multi-Configuration Evaluation
==================================================
Esegue valutazioni RAGAS su diverse configurazioni e genera report comparativi.

Uso come modulo:
    from rag_components.evaluation import BatchComparison, ComparisonConfig
    
    comparison = BatchComparison(dataset_path, project_root)
    results = comparison.run_comparison(samples=100)
    comparison.generate_comparison_report(results, "comparison_report.md")

Uso da CLI:
    python -m rag_components.evaluation.batch_comparison --samples 30 --output ragas_comparison
"""

if __name__ != "__main__":
    pass

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import pandas as pd

from .ragas_evaluator import RAGASEvaluator, RAGASResults


@dataclass
class ComparisonConfig:
    """Configurazione per confronto"""
    name: str
    enable_personalization: bool
    enable_hypothetical_questions: bool
    description: str = ""


class BatchComparison:
    """Confronto batch di diverse configurazioni pipeline"""
    
    DEFAULT_CONFIGS = [
        ComparisonConfig(
            name="baseline",
            enable_personalization=False,
            enable_hypothetical_questions=False,
            description="Baseline (no personalization, no HQ)"
        ),
        ComparisonConfig(
            name="personalization",
            enable_personalization=True,
            enable_hypothetical_questions=False,
            description="Solo RAG On-Demand"
        ),
        ComparisonConfig(
            name="hypothetical_q",
            enable_personalization=False,
            enable_hypothetical_questions=True,
            description="Solo Hypothetical Questions"
        ),
        ComparisonConfig(
            name="full",
            enable_personalization=True,
            enable_hypothetical_questions=True,
            description="Full (Personalization + HQ)"
        )
    ]
    
    def __init__(
        self,
        dataset_path: str,
        project_root: Path,
        openai_model: str = "gpt-4o-mini"
    ):
        """
        Args:
            dataset_path: Path to dataset_qa_completo.jsonl
            project_root: Project root directory
            openai_model: Modello OpenAI per valutazione
        """
        self.dataset_path = Path(dataset_path)
        self.project_root = Path(project_root)
        self.openai_model = openai_model
    
    def _init_pipeline(self, config: ComparisonConfig):
        """Inizializza pipeline con configurazione specifica"""
        from rag_components.core.config import RAGConfig
        from rag_components.core.models import ModelManager
        from rag_components.pipeline import create_modular_pipeline
        
        rag_config = RAGConfig()
        rag_config.personalization.enabled = config.enable_personalization
        rag_config.retrieval.use_hypothetical_questions = config.enable_hypothetical_questions
        
        model_manager = ModelManager(rag_config.models)
        pipeline = create_modular_pipeline(
            config=rag_config,
            model_manager=model_manager,
            enable_personalization=config.enable_personalization
        )
        
        return pipeline, rag_config, model_manager
    
    def run_single_evaluation(
        self,
        config: ComparisonConfig,
        samples: int,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Esegue singola valutazione per una configurazione
        
        Args:
            config: Configurazione da testare
            samples: Numero di samples
            random_seed: Random seed
            
        Returns:
            Dict con risultati
        """
        print(f"\n{'='*60}")
        print(f"🔄 EVALUATING: {config.name}")
        print(f"   {config.description}")
        print(f"{'='*60}")
        
        # Init pipeline
        pipeline, rag_config, model_manager = self._init_pipeline(config)
        
        # Init evaluator con OpenAI
        evaluator = RAGASEvaluator(
            pipeline=pipeline,
            dataset_path=str(self.dataset_path),
            config=rag_config,
            user_id=f"eval_{config.name}",
            model_manager=model_manager,
            openai_model=self.openai_model
        )
        
        # Evaluate
        results = evaluator.evaluate(sample_size=samples, random_seed=random_seed)
        
        # Cleanup
        try:
            pipeline.cleanup()
        except:
            pass
        try:
            model_manager.cleanup()
        except:
            pass
        
        return {
            'config': config.name,
            'description': config.description,
            'personalization': config.enable_personalization,
            'hypothetical_questions': config.enable_hypothetical_questions,
            'context_precision': results.context_precision,
            'context_recall': results.context_recall,
            'faithfulness': results.faithfulness,
            'answer_relevancy': results.answer_relevancy,
            'answer_correctness': results.answer_correctness,
            'avg_latency': results.avg_latency,
            'cache_hit_rate': results.cache_hit_rate,
            'total_samples': results.total_samples,
            'results_obj': results
        }
    
    def run_comparison(
        self,
        samples: int = 30,
        configs: Optional[List[ComparisonConfig]] = None,
        random_seed: int = 42,
        output_dir: Optional[Path] = None
    ) -> List[Dict[str, Any]]:
        """
        Esegue confronto completo
        
        Args:
            samples: Samples per config
            configs: Liste configs (default: DEFAULT_CONFIGS)
            random_seed: Random seed
            output_dir: Output directory
            
        Returns:
            Lista risultati
        """
        if configs is None:
            configs = self.DEFAULT_CONFIGS
        
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path(f"ragas_comparison/comparison_{timestamp}")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("="*60)
        print("🎯 RAGAS BATCH COMPARISON")
        print("="*60)
        print(f"\n📂 Output: {output_dir}")
        print(f"📊 Samples per config: {samples}")
        print(f"🔧 Configs: {[c.name for c in configs]}")
        print(f"🤖 Evaluation model: {self.openai_model}")
        
        results = []
        
        for config in configs:
            result = self.run_single_evaluation(config, samples, random_seed)
            results.append(result)
            
            # Save individual results
            config_dir = output_dir / config.name
            config_dir.mkdir(exist_ok=True)
            
            results_obj = result.pop('results_obj')
            
            with open(config_dir / "results.json", 'w') as f:
                json.dump(result, f, indent=2)
            
            self._generate_single_report(results_obj, config_dir / "report.md")
            
            result['results_obj'] = results_obj
        
        return results
    
    def _generate_single_report(self, results: RAGASResults, output_path: Path):
        """Genera report per singola configurazione"""
        report = f"""# RAGAS Evaluation Report

## Overview

- **Total Samples**: {results.total_samples}
- **Average Latency**: {results.avg_latency:.3f}s
- **Cache Hit Rate**: {results.cache_hit_rate:.1%}

## Metrics

| Metric | Score |
|--------|-------|
| Context Precision | {results.context_precision:.4f} |
| Context Recall | {results.context_recall:.4f} |
| Faithfulness | {results.faithfulness:.4f} |
| Answer Relevancy | {results.answer_relevancy:.4f} |
| Answer Correctness | {results.answer_correctness:.4f} |
"""
        
        if results.per_specialization:
            report += "\n## Per-Specialization Breakdown\n"
            for spec, metrics in sorted(results.per_specialization.items()):
                report += f"\n### {spec}\n\n| Metric | Score |\n|--------|-------|\n"
                for metric, value in metrics.items():
                    report += f"| {metric} | {value:.4f} |\n"
        
        with open(output_path, 'w') as f:
            f.write(report)
    
    def generate_comparison_report(
        self,
        results: List[Dict[str, Any]],
        output_path: Path
    ):
        """Genera report comparativo"""
        results_clean = [{k: v for k, v in r.items() if k != 'results_obj'} for r in results]
        df = pd.DataFrame(results_clean)
        
        report = f"""# RAGAS Batch Comparison Report

**Generated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Samples per config**: {results[0]['total_samples']}  
**Evaluation model**: {self.openai_model}

## Overall Comparison

### Metrics Comparison

"""
        metrics_cols = ['config', 'context_precision', 'context_recall', 'faithfulness', 
                       'answer_relevancy', 'answer_correctness']
        report += df[metrics_cols].to_markdown(index=False)
        
        report += "\n\n### Performance Comparison\n\n"
        perf_cols = ['config', 'avg_latency', 'cache_hit_rate']
        report += df[perf_cols].to_markdown(index=False)
        
        report += "\n\n## Best Configurations\n\n"
        metrics = ['context_precision', 'context_recall', 'faithfulness', 
                   'answer_relevancy', 'answer_correctness']
        
        for metric in metrics:
            best_idx = df[metric].idxmax()
            best_config = df.iloc[best_idx]['config']
            best_value = df.iloc[best_idx][metric]
            report += f"- **{metric}**: {best_config} ({best_value:.4f})\n"
        
        report += "\n\n## Impact Analysis\n\n"
        baseline = df[df['config'] == 'baseline']
        
        if not baseline.empty:
            baseline = baseline.iloc[0]
            
            for _, row in df.iterrows():
                if row['config'] == 'baseline':
                    continue
                
                report += f"\n### {row['config']} vs Baseline\n\n"
                
                for metric in metrics:
                    delta = row[metric] - baseline[metric]
                    pct = (delta / baseline[metric]) * 100 if baseline[metric] > 0 else 0
                    sign = "+" if delta >= 0 else ""
                    report += f"- **{metric}**: {sign}{delta:.4f} ({sign}{pct:.1f}%)\n"
                
                latency_delta = row['avg_latency'] - baseline['avg_latency']
                lat_pct = (latency_delta / baseline['avg_latency']) * 100 if baseline['avg_latency'] > 0 else 0
                lat_sign = "+" if latency_delta >= 0 else ""
                report += f"- **Latency**: {lat_sign}{latency_delta:.3f}s ({lat_sign}{lat_pct:.1f}%)\n"
        
        output_path = Path(output_path)
        with open(output_path, 'w') as f:
            f.write(report)
        
        print(f"\n📊 Comparison report: {output_path}")
        
        csv_path = output_path.parent / "comparison_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"📊 CSV results: {csv_path}")


def main():
    """Entry point CLI"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="RAGAS Batch Comparison - Confronta diverse configurazioni RAG"
    )
    parser.add_argument('--samples', type=int, default=30,
                        help='Numero di samples per configurazione')
    parser.add_argument('--output', type=str, default='ragas_comparison',
                        help='Directory output')
    parser.add_argument('--dataset', type=str, default='dataset_qa_completo.jsonl',
                        help='Path al dataset QA')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                        help='Modello OpenAI per valutazione')
    
    args = parser.parse_args()
    
    project_root = Path(__file__).parent.parent.parent
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output) / f"comparison_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n")
    print("="*60)
    print("🎯 RAGAS BATCH COMPARISON")
    print("="*60)
    print(f"\n📂 Output: {output_dir}")
    print(f"📊 Samples per config: {args.samples}")
    print(f"🤖 Model: {args.model}")
    
    dataset_path = project_root / args.dataset
    if not dataset_path.exists():
        print(f"❌ Dataset non trovato: {dataset_path}")
        return 1
    
    comparison = BatchComparison(
        dataset_path=str(dataset_path),
        project_root=project_root,
        openai_model=args.model
    )
    full_config = [c for c in BatchComparison.DEFAULT_CONFIGS if c.name == "full"]
    results = comparison.run_comparison(
        samples=args.samples,
        output_dir=output_dir,
        random_seed=args.seed,
        configs=full_config  
    )
    
    comparison.generate_comparison_report(
        results,
        output_dir / "comparison_report.md"
    )
    
    print("\n" + "="*60)
    print("✅ BATCH COMPARISON COMPLETATA")
    print("="*60)
    print(f"\n📁 Risultati in: {output_dir}/")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())