"""
Diagnostica Generazione - Analizza Stop Tokens e Troncamento
=============================================================
Verifica come Llama genera risposte e quando si ferma.

Usage:
    python diagnose_generation.py
"""

import json
import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_components.core.config import RAGConfig
from rag_components.core.models import ModelManager
from rag_components.pipeline import create_modular_pipeline


def analyze_generation_details():
    """Analizza dettagli generazione per 5 query"""
    
    print("="*80)
    print("🔬 DIAGNOSTICA GENERAZIONE")
    print("="*80)
    
    # Load dataset
    dataset_path = "dataset_qa_completo.jsonl"
    with open(dataset_path, 'r') as f:
        data = [json.loads(line) for line in f]
    
    # Take 5 samples
    samples = data[:5]
    
    # Setup config
    config = RAGConfig()
    config.kb_path = "kb_chunked.jsonl"
    config.retrieval.use_hypothetical_questions = False  # Faster
    config.personalization.enabled = False
    
    print(f"\n📚 Test su {len(samples)} query")
    print(f"   max_new_tokens: {config.generation.max_new_tokens}")
    print(f"   min_new_tokens: {config.generation.min_new_tokens}")
    print(f"   temperature: {config.generation.temperature}")
    print(f"   trim_sentences: {config.generation.trim_to_complete_sentence}")
    print(f"   remove_reps: {config.generation.remove_repetitions}")
    
    # Initialize
    print("\n🔧 Initializing pipeline...")
    model_manager = ModelManager(config.models, verbose=False)
    pipeline = create_modular_pipeline(config, model_manager, enable_personalization=False)
    
    print("\n" + "="*80)
    print("ANALISI DETTAGLIATA")
    print("="*80)
    
    for i, item in enumerate(samples, 1):
        query = item['domanda']
        
        # Extract reference (STESSO PARSING DI test_modular_pipeline.py)
        reference_raw = item['risposta']
        
        if isinstance(reference_raw, dict):
            # Dict: usa solo testo principale
            reference = reference_raw.get('testo', '')
        
        elif isinstance(reference_raw, list):
            # Lista: unisci elementi
            reference_parts = []
            for elem in reference_raw:
                if isinstance(elem, dict):
                    reference_parts.append(elem.get('testo', ' '.join(str(v) for v in elem.values())))
                else:
                    reference_parts.append(str(elem))
            reference = ' '.join(reference_parts)
        
        else:
            # Stringa
            reference = str(reference_raw)
        
        print(f"\n{'─'*80}")
        print(f"QUERY #{i}")
        print(f"{'─'*80}")
        print(f"Domanda: {query[:100]}...")
        print(f"\nReference ({len(reference.split())} parole):")
        print(f"{reference[:150]}...")
        
        # Generate
        result = pipeline.generate_answer(query, return_details=True)
        
        answer = result['answer']
        metadata = result.get('generation_metadata', {})
        
        print(f"\n{'═'*80}")
        print("GENERAZIONE")
        print(f"{'═'*80}")
        
        print(f"\nRisposta ({len(answer.split())} parole):")
        print(answer)
        
        print(f"\n{'─'*40}")
        print("METADATA")
        print(f"{'─'*40}")
        
        if metadata:
            print(f"  Tokens generati: {metadata.get('tokens_generated', 'N/A')}")
            print(f"  Stop reason: {metadata.get('stop_reason', 'N/A')}")
            print(f"  Raw length: {metadata.get('raw_length', 'N/A')}")
            print(f"  Cleaned length: {metadata.get('cleaned_length', 'N/A')}")
            print(f"  Was trimmed: {metadata.get('was_trimmed', 'N/A')}")
        else:
            print("  ⚠️ No metadata available")
        
        print(f"\n{'─'*40}")
        print("CONFRONTO")
        print(f"{'─'*40}")
        
        ref_words = len(reference.split())
        gen_words = len(answer.split())
        ratio = gen_words / ref_words if ref_words > 0 else 0
        
        print(f"  Reference: {ref_words} parole")
        print(f"  Generated: {gen_words} parole")
        print(f"  Ratio: {ratio:.2f}x")
        
        if ratio < 0.5:
            print(f"  ⚠️ MOLTO PIÙ CORTA (possibile troncamento)")
        elif ratio > 2.0:
            print(f"  ⚠️ MOLTO PIÙ LUNGA (possibile verbosità)")
        else:
            print(f"  ✓ Lunghezza ragionevole")
    
    # Cleanup
    print("\n" + "="*80)
    print("🧹 Cleanup...")
    pipeline.cleanup()
    model_manager.cleanup()
    
    print("\n" + "="*80)
    print("✅ DIAGNOSTICA COMPLETATA")
    print("="*80)
    
    print("\n📊 INTERPRETAZIONE:")
    print("─"*80)
    print("Stop reason:")
    print("  • eos_token   → Modello si è fermato naturalmente (OTTIMO)")
    print("  • max_length  → Raggiunto limite max_new_tokens (TRONCATO)")
    print("  • unknown     → Non chiaro (verificare)")
    print()
    print("Was trimmed:")
    print("  • True  → Post-processing ha tagliato frase incompleta")
    print("  • False → Risposta completa senza modifiche")
    print()
    print("Ratio:")
    print("  • <0.5  → Risposta troppo sintetica (possibile problema)")
    print("  • 0.5-2 → Lunghezza appropriata (BUONO)")
    print("  • >2.0  → Risposta verbosa (possibile problema)")
    print("="*80)


if __name__ == "__main__":
    analyze_generation_details()