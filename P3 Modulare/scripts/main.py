"""
Main Entry Point - Modular RAG Pipeline
=========================================
Script principale per esecuzione pipeline completa.

Usage:
    # Modalità interattiva
    python main.py --interactive
    
    # Singola query
    python main.py --query "What is CRO?"
    
    # Con personalizzazione
    python main.py --query "What is CRO?" --user-id user_123 --enable-personalization
    
    # Batch evaluation
    python main.py --eval --dataset dataset_qa_completo.jsonl --num-samples 50
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_components.core.config import RAGConfig
from rag_components.core.models import ModelManager
from rag_components.pipeline import create_modular_pipeline


def interactive_mode(pipeline, enable_personalization: bool):
    """Modalità interattiva"""
    print("\n" + "="*80)
    print("🤖 MODULAR RAG PIPELINE - Interactive Mode")
    print("="*80)
    print("\n💡 Commands:")
    print("   • Digita query per ottenere risposta")
    print("   • 'quit' per uscire")
    if enable_personalization:
        print("   • 'stats <user_id>' per vedere statistiche utente")
    print("\n" + "="*80 + "\n")
    
    # Get user_id (se personalizzazione)
    user_id = None
    if enable_personalization:
        user_id = input("👤 User ID (per personalizzazione): ").strip()
        if not user_id:
            user_id = "demo_user"
        print(f"   ✓ User: {user_id}\n")
    
    while True:
        try:
            query = input("🤔 Query: ").strip()
            
            if not query:
                continue
            
            if query.lower() == 'quit':
                print("👋 Arrivederci!")
                break
            
            if query.lower().startswith('stats'):
                if not enable_personalization:
                    print("⚠️  Personalizzazione non abilitata")
                    continue
                
                parts = query.split()
                target_user = parts[1] if len(parts) > 1 else user_id
                
                # TODO: Implementa get_stats() in PersonalStore
                print(f"📊 Stats per {target_user}:")
                print("   (da implementare)")
                continue
            
            # Generate answer
            print("🤖 Sto pensando...\n")
            
            result = pipeline.generate_answer(
                query,
                user_id=user_id if enable_personalization else None,
                return_details=True
            )
            
            # Display
            print(f"💬 RISPOSTA:")
            print(f"{result['answer']}\n")
            
            print(f"📊 INFO:")
            print(f"   Strategy: {result['strategy']}")
            print(f"   From cache: {result['from_cache']}")
            print(f"   Latency: {result['total_time']:.2f}s")
            
            if enable_personalization and not result['from_cache']:
                # Ask feedback
                feedback = input("\n👍 Risposta utile? (y/n/skip): ").strip().lower()
                
                if feedback == 'y':
                    pipeline.update_feedback(user_id, result['entry_id'], True)
                    print("✅ Feedback positivo salvato\n")
                elif feedback == 'n':
                    pipeline.update_feedback(user_id, result['entry_id'], False)
                    print("📝 Feedback negativo salvato\n")
                else:
                    print()
            
            print("-"*80 + "\n")
        
        except KeyboardInterrupt:
            print("\n\n👋 Arrivederci!")
            break
        except Exception as e:
            print(f"\n❌ Errore: {e}\n")


def single_query_mode(pipeline, query: str, user_id: str = None):
    """Modalità singola query"""
    print("\n" + "="*80)
    print("🤖 MODULAR RAG PIPELINE - Single Query")
    print("="*80)
    print(f"\n📝 Query: {query}")
    if user_id:
        print(f"👤 User: {user_id}")
    print()
    
    result = pipeline.generate_answer(
        query,
        user_id=user_id,
        return_details=True
    )
    
    print("💬 RISPOSTA:")
    print(result['answer'])
    print()
    
    print("📊 METADATA:")
    print(f"   Strategy: {result['strategy']}")
    print(f"   Transformed: {result['transformed_query']}")
    print(f"   Retrieved docs: {result['retrieved_docs']}")
    print(f"   From cache: {result['from_cache']}")
    print(f"   Latency: {result['total_time']:.2f}s")
    print()


def eval_mode(pipeline, dataset_path: str, num_samples: int = None):
    """Modalità evaluation su dataset"""
    import json
    from tqdm import tqdm
    
    print("\n" + "="*80)
    print("📊 MODULAR RAG PIPELINE - Evaluation Mode")
    print("="*80)
    
    # Load dataset
    print(f"\n📚 Caricamento dataset: {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = [json.loads(line) for line in f]
    
    if num_samples:
        dataset = dataset[:num_samples]
    
    print(f"   ✓ {len(dataset)} esempi\n")
    
    # Evaluate
    results = []
    
    for item in tqdm(dataset, desc="Evaluating"):
        query = item['domanda']
        reference = item['risposta']
        
        try:
            result = pipeline.generate_answer(query, return_details=True)
            
            results.append({
                'query': query,
                'reference': str(reference),
                'generated': result['answer'],
                'strategy': result['strategy'],
                'latency': result['total_time']
            })
        except Exception as e:
            print(f"\n❌ Errore su query: {query[:50]}... - {e}")
    
    # Stats
    print("\n" + "="*80)
    print("📊 RESULTS")
    print("="*80)
    
    avg_latency = sum(r['latency'] for r in results) / len(results) if results else 0
    
    print(f"\nTotal queries: {len(results)}")
    print(f"Avg latency: {avg_latency:.2f}s")
    
    # Strategy distribution
    strategies = {}
    for r in results:
        s = r['strategy']
        strategies[s] = strategies.get(s, 0) + 1
    
    print(f"\nStrategy distribution:")
    for strategy, count in strategies.items():
        pct = count / len(results) * 100 if results else 0
        print(f"   {strategy}: {count} ({pct:.1f}%)")
    
    # Save results
    output_path = "eval_results.jsonl"
    with open(output_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    
    print(f"\n💾 Results saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Modular RAG Pipeline - Main Entry Point"
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        '--interactive',
        action='store_true',
        help='Modalità interattiva'
    )
    mode_group.add_argument(
        '--query',
        type=str,
        help='Singola query'
    )
    mode_group.add_argument(
        '--eval',
        action='store_true',
        help='Evaluation su dataset'
    )
    
    # Options
    parser.add_argument(
        '--user-id',
        type=str,
        help='User ID (per personalizzazione)'
    )
    
    parser.add_argument(
        '--enable-personalization',
        action='store_true',
        help='Abilita RAG On-Demand'
    )
    
    parser.add_argument(
        '--kb-path',
        type=str,
        default='kb_chunked.jsonl',
        help='Path alla Knowledge Base'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        help='Path al dataset (per eval mode)'
    )
    
    parser.add_argument(
        '--num-samples',
        type=int,
        help='Numero sample per evaluation'
    )
    
    args = parser.parse_args()
    
    # Setup
    print("="*80)
    print("🚀 MODULAR RAG PIPELINE - INITIALIZATION")
    print("="*80)
    
    config = RAGConfig()
    config.kb_path = args.kb_path
    
    if args.enable_personalization:
        config.personalization.enabled = True
    
    print("\n📋 Configuration:")
    print(f"   KB path: {config.kb_path}")
    print(f"   Personalization: {args.enable_personalization}")
    print(f"   Weighted selector: ✓")
    print(f"   Reranker: ✓")
    print(f"   Dynamic prompts: ✓")
    print(f"   Smart generation: ✓")
    
    # Initialize pipeline
    print("\n🔧 Initializing components...")
    
    model_manager = ModelManager(config.models, verbose=True)
    
    pipeline = create_modular_pipeline(
        config,
        model_manager,
        enable_personalization=args.enable_personalization
    )
    
    print("\n✅ Pipeline ready!\n")
    print("="*80)
    
    # Run mode
    try:
        if args.interactive:
            interactive_mode(pipeline, args.enable_personalization)
        
        elif args.query:
            single_query_mode(pipeline, args.query, args.user_id)
        
        elif args.eval:
            if not args.dataset:
                print("❌ --dataset richiesto per eval mode")
                sys.exit(1)
            eval_mode(pipeline, args.dataset, args.num_samples)
    
    finally:
        # Cleanup
        print("\n🧹 Cleanup...")
        pipeline.cleanup()
        model_manager.cleanup()
        print("✅ Done!")


if __name__ == "__main__":
    main()