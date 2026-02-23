"""
Compute Quality Metrics (ROUGE, BLEU, BERTScore)
=================================================
Calcola metriche di qualità su risultati già generati.

Usage:
    python compute_quality_metrics.py --input advanced_pipeline_results.csv --output quality_metrics.csv
    
Features:
- ROUGE-1, ROUGE-2, ROUGE-L
- BLEU
- BERTScore (Precision, Recall, F1)
- Semantic Relevance (cosine similarity)
- Per-strategy breakdown
- Statistical analysis

Author: Martin Miccoli
Date: 2025
"""

import pandas as pd
import numpy as np
import argparse
import json
from tqdm.auto import tqdm
from typing import Dict, List

# Metrics
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class QualityMetricsComputer:
    """Calcola metriche di qualità su risultati RAG."""
    
    def __init__(self):
        print("🔧 Inizializzazione metriche...")
        
        # ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
        
        # BLEU smoother
        self.bleu_smoother = SmoothingFunction()
        
        # Embedder per semantic relevance
        print("   📡 Caricamento embedder...")
        self.embedder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')
        
        print("✅ Metriche pronte\n")
    
    def compute_metrics_for_row(self, query: str, generated: str, reference: str) -> Dict:
        """Calcola tutte le metriche per una singola query."""
        
        metrics = {}
        
        # ROUGE
        try:
            rouge_scores = self.rouge_scorer.score(reference, generated)
            metrics['rouge1'] = rouge_scores['rouge1'].fmeasure
            metrics['rouge2'] = rouge_scores['rouge2'].fmeasure
            metrics['rougeL'] = rouge_scores['rougeL'].fmeasure
        except Exception as e:
            metrics['rouge1'] = 0.0
            metrics['rouge2'] = 0.0
            metrics['rougeL'] = 0.0
        
        # BLEU
        try:
            ref_tokens = reference.split()
            gen_tokens = generated.split()
            
            if not ref_tokens:
                ref_tokens = [""]
            if not gen_tokens:
                gen_tokens = [""]
            
            bleu = sentence_bleu(
                [ref_tokens],
                gen_tokens,
                smoothing_function=self.bleu_smoother.method1
            )
            metrics['bleu'] = bleu
        except Exception:
            metrics['bleu'] = 0.0
        
        # Semantic Relevance (query vs answer)
        try:
            query_emb = self.embedder.encode([query], convert_to_numpy=True)
            gen_emb = self.embedder.encode([generated], convert_to_numpy=True)
            
            relevance = cosine_similarity(query_emb, gen_emb)[0][0]
            metrics['relevance'] = relevance
        except Exception:
            metrics['relevance'] = 0.0
        
        return metrics
    
    def compute_batch_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcola metriche per intero dataset."""
        
        print(f"📊 Calcolo metriche per {len(df)} esempi...")
        
        # Compute metrics row by row
        metrics_list = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing"):
            query = row['query']
            generated = row.get('generated', row.get('answer', ''))
            reference = row.get('reference', '')
            
            metrics = self.compute_metrics_for_row(query, generated, reference)
            metrics_list.append(metrics)
        
        # Add metrics to dataframe
        metrics_df = pd.DataFrame(metrics_list)
        result_df = pd.concat([df.reset_index(drop=True), metrics_df], axis=1)
        
        return result_df
    
    def compute_bertscore_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcola BERTScore per batch (più efficiente)."""
        
        print("📊 Calcolo BERTScore (batch)...")
        
        candidates = df['generated'].tolist() if 'generated' in df else df['answer'].tolist()
        references = df['reference'].tolist()
        
        try:
            P, R, F1 = bert_score(
                candidates,
                references,
                lang='it',
                device='cuda',
                verbose=True,
                batch_size=32
            )
            
            df['bertscore_precision'] = P.cpu().numpy()
            df['bertscore_recall'] = R.cpu().numpy()
            df['bertscore_f1'] = F1.cpu().numpy()
            
        except Exception as e:
            print(f"⚠️  BERTScore error: {e}")
            df['bertscore_precision'] = 0.0
            df['bertscore_recall'] = 0.0
            df['bertscore_f1'] = 0.0
        
        return df


def print_statistics(df: pd.DataFrame):
    """Stampa statistiche aggregate."""
    
    print("\n" + "="*80)
    print("📊 QUALITY METRICS SUMMARY")
    print("="*80)
    
    metric_cols = ['rouge1', 'rouge2', 'rougeL', 'bleu', 'bertscore_f1', 'relevance']
    
    print(f"\n{'Metric':<20} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-"*80)
    
    for metric in metric_cols:
        if metric in df.columns:
            mean_val = df[metric].mean()
            std_val = df[metric].std()
            min_val = df[metric].min()
            max_val = df[metric].max()
            
            print(f"{metric:<20} {mean_val:>9.4f} {std_val:>9.4f} {min_val:>9.4f} {max_val:>9.4f}")
    
    print("-"*80)
    
    # Per-strategy breakdown
    if 'token' in df.columns or 'strategy' in df.columns:
        strategy_col = 'token' if 'token' in df.columns else 'strategy'
        
        print("\n📊 PER-STRATEGY BREAKDOWN:")
        print("-"*80)
        
        for strategy in df[strategy_col].unique():
            strategy_df = df[df[strategy_col] == strategy]
            
            print(f"\n🎯 {strategy} (n={len(strategy_df)}):")
            
            for metric in ['rouge1', 'bleu', 'bertscore_f1', 'relevance']:
                if metric in strategy_df.columns:
                    mean_val = strategy_df[metric].mean()
                    print(f"   {metric:<15}: {mean_val:.4f}")
    
    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description="Compute Quality Metrics")
    
    parser.add_argument(
        '--input',
        type=str,
        default='advanced_pipeline_results.csv',
        help='Input CSV file with results'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='quality_metrics_results.csv',
        help='Output CSV file with metrics'
    )
    
    parser.add_argument(
        '--skip-bertscore',
        action='store_true',
        help='Skip BERTScore (più veloce)'
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("📊 QUALITY METRICS COMPUTATION")
    print("="*80)
    
    # Load results
    print(f"\n📂 Caricamento risultati: {args.input}")
    df = pd.read_csv(args.input)
    print(f"   ✓ {len(df)} esempi caricati")
    
    # Verify columns
    required_cols = ['query']
    answer_col = 'generated' if 'generated' in df.columns else 'answer'
    
    if answer_col not in df.columns:
        print("❌ Colonna 'generated' o 'answer' non trovata!")
        return
    
    if 'reference' not in df.columns:
        print("❌ Colonna 'reference' non trovata!")
        return
    
    # Initialize computer
    computer = QualityMetricsComputer()
    
    # Compute metrics
    df_with_metrics = computer.compute_batch_metrics(df)
    
    # BERTScore (optional)
    if not args.skip_bertscore:
        df_with_metrics = computer.compute_bertscore_batch(df_with_metrics)
    else:
        print("⏭️  BERTScore skipped")
    
    # Save results
    df_with_metrics.to_csv(args.output, index=False, encoding='utf-8')
    print(f"\n💾 Risultati salvati: {args.output}")
    
    # Print statistics
    print_statistics(df_with_metrics)
    
    print("\n✅ COMPLETATO!")


if __name__ == "__main__":
    main()