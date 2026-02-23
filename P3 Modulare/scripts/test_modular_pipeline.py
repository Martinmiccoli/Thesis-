"""
Test Modular Pipeline
=======================
Test completo della pipeline modulare con weighted selector.

Usage:
    python test_modular_pipeline.py --num-samples 10
    python test_modular_pipeline.py --num-samples 50 --enable-personalization
    python test_modular_pipeline.py --num-samples 300 --save-results
"""

import argparse
import json
import time
import sys
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm

# Add project root (parent of scripts/)
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_components.core.config import RAGConfig
from rag_components.core.models import ModelManager
from rag_components.pipeline import create_modular_pipeline
from rag_components.core.logger import get_logger


def load_dataset(path: str, num_samples: int = None) -> List[Dict]:
    """Carica dataset di test"""
    print(f"📚 Caricamento dataset: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    
    if num_samples:
        data = data[:num_samples]
    
    print(f"   ✓ {len(data)} esempi caricati")
    return data


def run_evaluation(
    pipeline,
    dataset: List[Dict],
    enable_personalization: bool = False,
    logger = None
) -> List[Dict]:
    """Esegue evaluation"""
    
    print(f"\n🔄 Evaluation in corso...")
    
    results = []
    debug_printed = 0  # Counter per debug
    
    for item in tqdm(dataset, desc="Processing"):
        query = item['domanda']
        
        # ====================================================================
        # FIX: Estrazione corretta della reference
        # ====================================================================
        reference_raw = item['risposta']
        
        # Se è un dict con struttura {testo, dettagli}
        if isinstance(reference_raw, dict):
            # USA SOLO IL TESTO PRINCIPALE (senza dettagli)
            # Motivo: il modello genera risposte sintetiche, non formule/dettagli tecnici
            reference = reference_raw.get('testo', '')
            
            # OPZIONALE: Se vuoi includere dettagli (ma può abbassare metriche):
            # if 'dettagli' in reference_raw and isinstance(reference_raw['dettagli'], list):
            #     ... (codice precedente)
        
        # Se è una lista
        elif isinstance(reference_raw, list):
            reference_parts = []
            for elem in reference_raw:
                if isinstance(elem, dict):
                    # Prendi 'testo' se presente, altrimenti tutti i valori
                    reference_parts.append(elem.get('testo', ' '.join(str(v) for v in elem.values())))
                else:
                    reference_parts.append(str(elem))
            reference = ' '.join(reference_parts)
        
        # Se è già stringa
        else:
            reference = str(reference_raw)
        
        # User ID (se personalizzazione)
        user_id = None
        if enable_personalization:
            user_id = item.get('Nome e Cognome', 'test_user')
        
        try:
            # Generate answer
            start = time.time()
            result = pipeline.generate_answer(
                query,
                user_id=user_id,
                return_details=True
            )
            elapsed = time.time() - start
            
            # Debug: mostra esempio per prime 2 query
            if debug_printed < 2:
                print(f"\n{'='*60}")
                print(f"DEBUG ESEMPIO #{debug_printed + 1}")
                print(f"{'='*60}")
                print(f"Query: {query[:80]}...")
                print(f"\nReference ({len(reference.split())} parole):\n{reference[:200]}...")
                print(f"\nGenerated ({len(result['answer'].split())} parole):\n{result['answer'][:200]}...")
                print(f"{'='*60}\n")
                debug_printed += 1
            
            # Save result
            results.append({
                'query': query,
                'reference': str(reference),
                'generated': result['answer'],
                'strategy': result['strategy'],
                'strategy_scores': result.get('strategy_scores', {}),
                'transformed_query': result.get('transformed_query', query),  # ← FIX: .get() con fallback
                'from_cache': result['from_cache'],
                'latency': result['total_time'],
                'retrieved_docs': result.get('retrieved_docs', 0),
                'user_id': user_id
            })
            
            # Auto-feedback per popolare cache (se personalizzazione)
            if enable_personalization and not result['from_cache']:
                # Conferma tutte per testare cache
                pipeline.update_feedback(user_id, result['entry_id'], True)
        
        except Exception as e:
            import traceback
            print(f"\n❌ Errore su query: {query[:50]}...")
            print(f"Exception type: {type(e).__name__}")
            print(f"Exception message: {e}")
            print("\n🔍 TRACEBACK COMPLETO:")
            traceback.print_exc()
            results.append({
                'query': query,
                'reference': str(reference),
                'generated': "",
                'strategy': 'ERROR',
                'error': str(e)
            })
    
    return results


def compute_quality_metrics(results: List[Dict]) -> Dict:
    """
    Calcola metriche di qualità: ROUGE, BLEU, BERTScore
    
    Args:
        results: Lista di risultati con 'generated' e 'reference'
    
    Returns:
        Dict con metriche aggregate
    """
    print("\n" + "="*80)
    print("📏 COMPUTING QUALITY METRICS")
    print("="*80)
    
    # Filtra risultati validi
    valid_results = [
        r for r in results 
        if r.get('generated') and r.get('reference') and r['strategy'] != 'ERROR'
    ]
    
    if not valid_results:
        print("⚠️  No valid results to compute metrics")
        return {}
    
    print(f"Computing metrics for {len(valid_results)} successful queries...")
    
    # Importa librerie per metriche
    try:
        from rouge_score import rouge_scorer
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from bert_score import score as bert_score
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError as e:
        print(f"⚠️  Missing library: {e}")
        print("   Install: pip install rouge-score nltk bert-score sentence-transformers scikit-learn")
        return {}
    
    # ========================================================================
    # ROUGE
    # ========================================================================
    print("\n   📊 Computing ROUGE...")
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    for r in valid_results:
        try:
            rouge_scores = scorer.score(r['reference'], r['generated'])
            rouge1_scores.append(rouge_scores['rouge1'].fmeasure)
            rouge2_scores.append(rouge_scores['rouge2'].fmeasure)
            rougeL_scores.append(rouge_scores['rougeL'].fmeasure)
        except Exception as e:
            print(f"      ⚠️  ROUGE error for query: {e}")
    
    # ========================================================================
    # BLEU
    # ========================================================================
    print("   📊 Computing BLEU...")
    smoothing = SmoothingFunction().method1
    bleu_scores = []
    
    for r in valid_results:
        try:
            ref_tokens = r['reference'].split()
            gen_tokens = r['generated'].split()
            
            # Evita divisione per zero
            if not ref_tokens:
                ref_tokens = [""]
            if not gen_tokens:
                gen_tokens = [""]
            
            bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothing)
            bleu_scores.append(bleu)
        except Exception as e:
            print(f"      ⚠️  BLEU error for query: {e}")
    
    # ========================================================================
    # BERTScore
    # ========================================================================
    print("   📊 Computing BERTScore (può richiedere qualche minuto)...")
    
    references = [r['reference'] for r in valid_results]
    candidates = [r['generated'] for r in valid_results]
    
    try:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        P, R, F1 = bert_score(
            candidates, 
            references, 
            lang='it', 
            verbose=False, 
            device=device
        )
        
        bertscore_precision = P.mean().item()
        bertscore_recall = R.mean().item()
        bertscore_f1 = F1.mean().item()
        
        print(f"      ✓ BERTScore computed on {device}")
        
    except Exception as e:
        print(f"      ⚠️  BERTScore error: {e}")
        bertscore_precision = 0.0
        bertscore_recall = 0.0
        bertscore_f1 = 0.0
    
    # ========================================================================
    # RELEVANCE (Semantic Similarity: Query ↔ Generated Answer)
    # ========================================================================
    print("\n   🎯 Computing Relevance (Query-Answer Semantic Similarity)...")
    relevance_scores = []
    
    try:
        # Carica embedder (usa modello leggero)
        embedder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        embedder.to(device)
        
        for r in valid_results:
            try:
                # Embedding query (usa trasformata se disponibile, altrimenti originale)
                query_text = r.get('transformed_query', r['query'])
                
                # Embedding query e answer
                query_emb = embedder.encode([query_text], convert_to_numpy=True)
                answer_emb = embedder.encode([r['generated']], convert_to_numpy=True)
                
                # Cosine similarity
                similarity = cosine_similarity(query_emb, answer_emb)[0][0]
                relevance_scores.append(float(similarity))
                
            except Exception as e:
                print(f"      ⚠️  Relevance error for query: {e}")
                relevance_scores.append(0.0)
        
        print(f"      ✓ Relevance computed for {len(relevance_scores)} queries on {device}")
        
    except Exception as e:
        print(f"      ⚠️  Relevance computation failed: {e}")
        relevance_scores = [0.0] * len(valid_results)
    
    # ========================================================================
    # AGGREGATE STATS
    # ========================================================================
    metrics = {
        'rouge1': {
            'mean': sum(rouge1_scores) / len(rouge1_scores) if rouge1_scores else 0,
            'std': (sum((x - sum(rouge1_scores)/len(rouge1_scores))**2 for x in rouge1_scores) / len(rouge1_scores))**0.5 if rouge1_scores else 0,
            'min': min(rouge1_scores) if rouge1_scores else 0,
            'max': max(rouge1_scores) if rouge1_scores else 0
        },
        'rouge2': {
            'mean': sum(rouge2_scores) / len(rouge2_scores) if rouge2_scores else 0,
            'std': (sum((x - sum(rouge2_scores)/len(rouge2_scores))**2 for x in rouge2_scores) / len(rouge2_scores))**0.5 if rouge2_scores else 0,
            'min': min(rouge2_scores) if rouge2_scores else 0,
            'max': max(rouge2_scores) if rouge2_scores else 0
        },
        'rougeL': {
            'mean': sum(rougeL_scores) / len(rougeL_scores) if rougeL_scores else 0,
            'std': (sum((x - sum(rougeL_scores)/len(rougeL_scores))**2 for x in rougeL_scores) / len(rougeL_scores))**0.5 if rougeL_scores else 0,
            'min': min(rougeL_scores) if rougeL_scores else 0,
            'max': max(rougeL_scores) if rougeL_scores else 0
        },
        'bleu': {
            'mean': sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0,
            'std': (sum((x - sum(bleu_scores)/len(bleu_scores))**2 for x in bleu_scores) / len(bleu_scores))**0.5 if bleu_scores else 0,
            'min': min(bleu_scores) if bleu_scores else 0,
            'max': max(bleu_scores) if bleu_scores else 0
        },
        'bertscore': {
            'precision': bertscore_precision,
            'recall': bertscore_recall,
            'f1': bertscore_f1
        },
        'relevance': {
            'mean': sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0,
            'std': (sum((x - sum(relevance_scores)/len(relevance_scores))**2 for x in relevance_scores) / len(relevance_scores))**0.5 if relevance_scores else 0,
            'min': min(relevance_scores) if relevance_scores else 0,
            'max': max(relevance_scores) if relevance_scores else 0
        }
    }
    
    # ========================================================================
    # PRINT RESULTS
    # ========================================================================
    print("\n" + "="*80)
    print("📊 QUALITY METRICS RESULTS")
    print("="*80)
    
    print(f"\n{'Metric':<15} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-" * 80)
    
    for metric_name in ['rouge1', 'rouge2', 'rougeL', 'bleu']:
        m = metrics[metric_name]
        print(f"{metric_name.upper():<15} {m['mean']:>9.4f} {m['std']:>9.4f} {m['min']:>9.4f} {m['max']:>9.4f}")
    
    print("\n" + "-" * 80)
    print(f"{'BERTScore':<15}")
    print(f"  Precision : {metrics['bertscore']['precision']:.4f}")
    print(f"  Recall    : {metrics['bertscore']['recall']:.4f}")
    print(f"  F1        : {metrics['bertscore']['f1']:.4f}")
    
    print("\n" + "-" * 80)
    m_rel = metrics['relevance']
    print(f"{'RELEVANCE':<15} {m_rel['mean']:>9.4f} {m_rel['std']:>9.4f} {m_rel['min']:>9.4f} {m_rel['max']:>9.4f}")
    print("(Query ↔ Answer Semantic Similarity)")
    print("="*80)
    
    return metrics


def analyze_results(results: List[Dict]) -> Dict:
    """Analizza risultati"""
    
    print("\n" + "="*80)
    print("📊 RESULTS ANALYSIS")
    print("="*80)
    
    # Stats base
    total = len(results)
    successful = len([r for r in results if r['strategy'] != 'ERROR'])
    
    print(f"\nTotal queries: {total}")
    print(f"Successful: {successful}")
    
    if successful == 0:
        return {}
    
    # Strategy distribution
    strategies = {}
    for r in results:
        if r['strategy'] != 'ERROR':
            s = r['strategy']
            strategies[s] = strategies.get(s, 0) + 1
    
    print(f"\n🎯 STRATEGY DISTRIBUTION:")
    for strategy in ['REWRITE', 'DISAMBIGUATE', 'DECOMPOSE', 'CACHED']:
        count = strategies.get(strategy, 0)
        pct = (count / successful * 100) if successful > 0 else 0
        print(f"   {strategy:15s}: {count:3d} ({pct:5.1f}%)")
    
    # Weighted scores analysis (se disponibili)
    if any('strategy_scores' in r for r in results):
        print(f"\n⚖️  WEIGHTED SCORES ANALYSIS:")
        
        scores_by_strategy = {'REWRITE': [], 'DISAMBIGUATE': [], 'DECOMPOSE': []}
        
        for r in results:
            if 'strategy_scores' in r and r['strategy_scores']:
                for strategy, score in r['strategy_scores'].items():
                    if strategy in scores_by_strategy:
                        scores_by_strategy[strategy].append(score)
        
        for strategy, scores in scores_by_strategy.items():
            if scores:
                avg_score = sum(scores) / len(scores)
                print(f"   {strategy:15s} avg score: {avg_score:.4f}")
    
    # Latency stats
    latencies = [r['latency'] for r in results if 'latency' in r]
    if latencies:
        avg_latency = sum(latencies) / len(latencies)
        print(f"\n⏱️  PERFORMANCE:")
        print(f"   Avg latency: {avg_latency:.2f}s")
        print(f"   Min latency: {min(latencies):.2f}s")
        print(f"   Max latency: {max(latencies):.2f}s")
    
    # Cache stats (se personalizzazione)
    cache_hits = sum(1 for r in results if r.get('from_cache', False))
    if cache_hits > 0:
        cache_rate = (cache_hits / successful * 100) if successful > 0 else 0
        print(f"\n⚡ CACHE STATISTICS:")
        print(f"   Cache hits: {cache_hits} ({cache_rate:.1f}%)")
    
    return {
        'total': total,
        'successful': successful,
        'strategies': strategies,
        'avg_latency': avg_latency if latencies else 0,
        'cache_hits': cache_hits
    }


def save_results(results: List[Dict], output_path: str):
    """Salva risultati"""
    with open(output_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    
    print(f"\n💾 Results saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Test Modular Pipeline")
    
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='Numero di esempi da testare'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        default='dataset_qa_completo.jsonl',
        help='Path al dataset'
    )
    
    parser.add_argument(
        '--kb-path',
        type=str,
        default='kb_chunked.jsonl',
        help='Path alla KB'
    )
    
    parser.add_argument(
        '--enable-personalization',
        action='store_true',
        help='Abilita RAG On-Demand'
    )
    
    parser.add_argument(
        '--enable-hq',
        action='store_true',
        help='Abilita Hypothetical Questions Retrieval'
    )
    
    parser.add_argument(
        '--save-results',
        action='store_true',
        help='Salva risultati su file'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Log verbose'
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("🧪 TEST MODULAR PIPELINE")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"   Dataset: {args.dataset}")
    print(f"   Samples: {args.num_samples}")
    print(f"   KB: {args.kb_path}")
    print(f"   Personalization: {args.enable_personalization}")
    print(f"   Hypothetical Questions: {args.enable_hq}")
    print(f"   Weighted Selector: ✓")
    print("="*80)
    
    # Setup logger
    logger = get_logger(enabled=True, verbose=args.verbose)
    
    # Load dataset
    dataset = load_dataset(args.dataset, args.num_samples)
    
    # Setup config
    config = RAGConfig()
    config.kb_path = args.kb_path
    config.personalization.enabled = args.enable_personalization
    config.retrieval.use_hypothetical_questions = args.enable_hq  # ← AGGIUNTO
    
    # Initialize pipeline
    print("\n🔧 Initializing pipeline...")
    model_manager = ModelManager(config.models, verbose=True)
    
    pipeline = create_modular_pipeline(
        config,
        model_manager,
        enable_personalization=args.enable_personalization
    )
    
    print("✅ Pipeline ready!")
    
    # Run evaluation
    results = run_evaluation(
        pipeline,
        dataset,
        enable_personalization=args.enable_personalization,
        logger=logger
    )
    
    # Analyze
    stats = analyze_results(results)
    
    # Compute quality metrics (ROUGE, BLEU, BERTScore)
    quality_metrics = compute_quality_metrics(results)
    
    # Save
    if args.save_results:
        output_path = "modular_pipeline_results.jsonl"
        save_results(results, output_path)
        
        # Salva anche metriche aggregate
        if quality_metrics:
            metrics_path = "modular_pipeline_metrics.json"
            import json
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'stats': stats,
                    'quality_metrics': quality_metrics
                }, f, indent=2, ensure_ascii=False)
            print(f"📊 Metrics saved: {metrics_path}")
    
    # Logger stats
    if args.verbose:
        logger.print_stats()
    
    # Cleanup
    print("\n🧹 Cleanup...")
    pipeline.cleanup()
    model_manager.cleanup()
    
    print("\n" + "="*80)
    print("✅ TEST COMPLETATO")
    print("="*80)


if __name__ == "__main__":
    main()