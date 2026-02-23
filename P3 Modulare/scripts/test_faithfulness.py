"""
Test Faithfulness - Verifica Fedeltà alla KB
"""

import sys
from pathlib import Path

# Fix path: aggiungi root del progetto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag_components.evaluation import FaithfulnessChecker


def test_faithfulness_basic():
    print("="*60)
    print("🧪 TEST FEDELTÀ ALLA KB")
    print("="*60)
    
    checker = FaithfulnessChecker()
    print("✓ FaithfulnessChecker caricato\n")
    
    sample_chunks = [
        "Il CRO (Conversion Rate Optimization) è una metodologia che mira ad aumentare la percentuale di visitatori che completano un'azione desiderata sul sito web. Le tecniche principali includono A/B testing, analisi heatmap e ottimizzazione delle landing page.",
        "Per implementare una strategia CRO efficace, è necessario definire KPI chiari, raccogliere dati quantitativi e qualitativi, formulare ipotesi basate sui dati e testare sistematicamente le modifiche.",
        "I tool più utilizzati per il CRO includono Google Analytics per l'analisi del traffico, Hotjar per le heatmap, e Optimizely o VWO per gli A/B test."
    ]
    
    test_cases = [
        {
            "name": "Risposta fedele",
            "response": "Il CRO (Conversion Rate Optimization) è una metodologia per aumentare la percentuale di conversioni. Secondo la documentazione, le tecniche principali sono A/B testing, analisi heatmap e ottimizzazione landing page.",
            "expected_faithful": True
        },
        {
            "name": "Risposta con hallucination",
            "response": "Il CRO è stato inventato da Amazon nel 2005 e oggi il 90% delle aziende Fortune 500 lo utilizza. Tipicamente si ottiene un ROI del 300% nei primi 6 mesi.",
            "expected_faithful": False
        },
        {
            "name": "Ammissione ignoranza",
            "response": "Non ho trovato informazioni sufficienti nella documentazione per rispondere a questa domanda specifica sui costi del CRO.",
            "expected_faithful": True
        },
        {
            "name": "Risposta parzialmente supportata",
            "response": "Il CRO usa A/B testing e heatmap come dice la documentazione. Inoltre, è noto che Google ha sviluppato i migliori strumenti di CRO disponibili sul mercato.",
            "expected_faithful": False
        },
        {
            "name": "Pattern sospetto",
            "response": "Generalmente si considera il CRO una pratica fondamentale. Come tutti sanno, è essenziale per qualsiasi business online. Nella mia esperienza, funziona sempre.",
            "expected_faithful": False
        }
    ]
    
    results = []
    
    for i, test in enumerate(test_cases, 1):
        print(f"{'─'*50}")
        print(f"Test {i}: {test['name']}")
        print(f"{'─'*50}")
        print(f"Risposta: {test['response'][:80]}...")
        
        result = checker.check(test['response'], sample_chunks)
        
        passed = (result.is_faithful == test['expected_faithful'])
        status = "✅ PASS" if passed else "❌ FAIL"
        
        print(f"\nRisultato: {status}")
        print(f"  - Faithfulness score: {result.overall_score:.2f}")
        print(f"  - Is faithful: {result.is_faithful} (expected: {test['expected_faithful']})")
        print(f"  - Claims supportati: {result.supported_ratio:.1%}")
        
        if result.potential_hallucinations:
            print(f"  - ⚠️ Possibili hallucinations:")
            for h in result.potential_hallucinations[:2]:
                print(f"      → {h[:60]}...")
        
        results.append({"test": test['name'], "passed": passed, "score": result.overall_score})
        print()
    
    # Summary
    print(f"{'='*60}")
    print("📊 SUMMARY")
    print(f"{'='*60}")
    passed_count = sum(1 for r in results if r['passed'])
    print(f"Test passati: {passed_count}/{len(results)}")
    avg_score = sum(r['score'] for r in results) / len(results)
    print(f"Score medio: {avg_score:.2f}")


if __name__ == "__main__":
    test_faithfulness_basic()
