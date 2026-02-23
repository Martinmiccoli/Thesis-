#!/usr/bin/env python3
"""
Run Pipeline All - Valutazione completa con metriche e grafici
==============================================================
Supporta:
- Modalità  standard: python run_pipeline_all.py --num-samples 10
- Modalità  quiz: python run_pipeline_all.py --quiz --dataset quiz_completo.csv --kb-path knowledge_base_Walter.md  #RICORDA DI MODIFICARE I PATH IN P3 Modulare/rag_components/core/config.py
"""

import argparse
import json
import csv
import time
import sys
import gc
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict, field
from tqdm import tqdm
import numpy as np

# Metrics imports
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    BLEU_AVAILABLE = True
except ImportError:
    BLEU_AVAILABLE = False

try:
    from bert_score import score as bert_score
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    RELEVANCE_AVAILABLE = True
except ImportError:
    RELEVANCE_AVAILABLE = False

# Matplotlib imports
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from rag_components.core.config import RAGConfig
    from rag_components.core.models import ModelManager
    from rag_components.pipeline import create_modular_pipeline
    PIPELINE_AVAILABLE = True
except ImportError as e:
    PIPELINE_AVAILABLE = False
    PIPELINE_ERROR = str(e)


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class ModuleConfig:
    reranker: bool = True
    hypothetical_questions: bool = False
    personal_rag: bool = False
    weighted_selector: bool = True
    
    def to_string(self) -> str:
        parts = []
        if self.reranker: parts.append("Reranker")
        if self.hypothetical_questions: parts.append("HQ")
        if self.personal_rag: parts.append("Personal")
        if self.weighted_selector: parts.append("Weighted")
        return "+".join(parts) if parts else "Baseline"


@dataclass
class MetricsResult:
    """Metriche per modalitÃ  standard"""
    rouge1: float = 0.0
    rouge2: float = 0.0
    rougeL: float = 0.0
    bleu: float = 0.0
    bertscore_p: float = 0.0
    bertscore_r: float = 0.0
    bertscore_f1: float = 0.0
    relevance: float = 0.0
    avg_response_time: float = 0.0
    total_samples: int = 0
    successful_samples: int = 0


@dataclass
class QuizMetrics:
    """Metriche per modalitÃ  quiz"""
    total_questions: int = 0
    correct: int = 0
    wrong: int = 0
    accuracy: float = 0.0
    avg_response_time: float = 0.0
    avg_confidence: float = 0.0
    accuracy_per_answer: Dict[str, float] = field(default_factory=dict)


@dataclass
class QuizQuestion:
    """Singola domanda quiz"""
    id: int
    domanda: str
    opzione_a: str
    opzione_b: str
    opzione_c: str
    opzione_d: str
    risposta_esatta: str
    
    def format_for_pipeline(self) -> str:
        """Formatta nel formato riconosciuto dalla pipeline"""
        return (
            f"{self.domanda}\n"
            f"A. {self.opzione_a}\n"
            f"B. {self.opzione_b}\n"
            f"C. {self.opzione_c}\n"
            f"D. {self.opzione_d}"
        )


@dataclass
class QuizResult:
    """Risultato singola domanda quiz"""
    question_id: int
    domanda: str
    risposta_gold: str
    risposta_model: str
    is_correct: bool
    raw_answer: str
    confidence: float
    latency: float
    chunks_used: List[Dict] = field(default_factory=list)
    strategy: str = "UNKNOWN"
    transformed_query: str = ""


# ============================================================================
# QUIZ ANSWER EXTRACTOR
# ============================================================================

class QuizAnswerExtractor:
    """Estrae la lettera di risposta dall'output del modello"""
    
    @staticmethod
    def extract(answer: str) -> Tuple[str, float]:
        """Ritorna (lettera, confidence)"""
        answer = answer.strip()
        
        patterns = [
            (r'RISPOSTA:\s*([A-Da-d])', 1.0),
            (r'^([A-Da-d])[\.\)\:\s]', 0.95),
            (r'risposta\s+(?:corretta\s+)?(?:Ã¨|e)\s*[:\s]*([A-Da-d])', 0.9),
            (r"opzione\s+([A-Da-d])", 0.85),
            (r'\b([A-Da-d])[\.\)]', 0.7),
        ]
        
        for pattern, conf in patterns:
            m = re.search(pattern, answer, re.IGNORECASE)
            if m:
                return m.group(1).upper(), conf
        
        matches = re.findall(r'\b([A-Da-d])\b', answer)
        if matches:
            return matches[0].upper(), 0.6
        
        return "?", 0.0


# ============================================================================
# DATASET LOADING
# ============================================================================

def load_dataset(path: str, num_samples: Optional[int] = None) -> List[Dict]:
    """Carica dataset JSONL standard"""
    print(f"📚 Caricamento dataset: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    if num_samples:
        data = data[:num_samples]
    print(f"   📚 {len(data)} esempi caricati")
    return data


def load_quiz_csv(path: str, num_samples: Optional[int] = None) -> List[QuizQuestion]:
    """Carica dataset quiz da CSV"""
    print(f"📝 Caricamento quiz: {path}")
    questions = []
    
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if num_samples and i >= num_samples:
                break
            
            questions.append(QuizQuestion(
                id=i + 1,
                domanda=row['Domanda'],
                opzione_a=row['Opzione_A'],
                opzione_b=row['Opzione_B'],
                opzione_c=row['Opzione_C'],
                opzione_d=row['Opzione_D'],
                risposta_esatta=row['Risposta_Esatta'].strip().upper()
            ))
    
    print(f"   ✓ {len(questions)} domande caricate")
    return questions


def extract_reference(item: Dict) -> str:
    """Estrae riferimento da dataset standard"""
    reference_raw = item.get('risposta', '')
    if isinstance(reference_raw, dict):
        return reference_raw.get('testo', str(reference_raw))
    elif isinstance(reference_raw, list):
        parts = []
        for elem in reference_raw:
            if isinstance(elem, dict):
                parts.append(elem.get('testo', ' '.join(str(v) for v in elem.values())))
            else:
                parts.append(str(elem))
        return ' '.join(parts)
    return str(reference_raw)


# ============================================================================
# PIPELINE CREATION
# ============================================================================

def create_pipeline(modules: ModuleConfig, kb_path: str):
    """Crea pipeline con configurazione specificata"""
    if not PIPELINE_AVAILABLE:
        raise ImportError(f"Pipeline non disponibile: {PIPELINE_ERROR}")
    
    config = RAGConfig()
    config.kb_path = kb_path
    config.use_reranker = modules.reranker
    config.retrieval.use_hypothetical_questions = modules.hypothetical_questions
    config.personalization.enabled = modules.personal_rag
    
    print(f"\n🔧 Inizializzazione pipeline...")
    print(f"   • Reranker: {'✓' if modules.reranker else '✗'}")
    print(f"   • Hypothetical Questions: {'✓' if modules.hypothetical_questions else '✗'}")
    print(f"   • Personal RAG: {'✓' if modules.personal_rag else '✗'}")
    
    model_manager = ModelManager(config.models, verbose=False)
    pipeline = create_modular_pipeline(config, model_manager, enable_personalization=modules.personal_rag)
    print("   ✅ Pipeline pronta!")
    return pipeline, model_manager


# ============================================================================
# QUIZ EVALUATION
# ============================================================================

def run_quiz_evaluation(pipeline, questions: List[QuizQuestion]) -> Tuple[List[QuizResult], List[QuizResult]]:
    """
    Esegue valutazione quiz.
    Ritorna: (tutti_risultati, solo_sbagliati)
    """
    print(f" 🎯 Quiz evaluation ({len(questions)} domande)...")
    
    results = []
    wrong_results = []
    
    for q in tqdm(questions, desc="Quiz"):
        # Usa solo la domanda per il retrieval (non le opzioni)
        query = q.format_for_pipeline()
        
        try:
            start = time.time()
            result = pipeline.generate_answer(query, return_details=True)
            latency = time.time() - start
            
            raw_answer = result.get('answer', '')
            extracted, confidence = QuizAnswerExtractor.extract(raw_answer)
            is_correct = (extracted == q.risposta_esatta)
            
            # Chunks già formattati dalla pipeline
            chunks_used = result.get('chunks_used', [])
            
            # Estrai strategy e transformed_query dal risultato
            strategy = result.get('token', result.get('strategy', 'UNKNOWN'))
            transformed_query = result.get('transformed_query', result.get('modified_query', q.domanda))
            
            qr = QuizResult(
                question_id=q.id,
                domanda=q.domanda,
                risposta_gold=q.risposta_esatta,
                risposta_model=extracted,
                is_correct=is_correct,
                raw_answer=raw_answer,
                confidence=confidence,
                latency=latency,
                chunks_used=chunks_used,
                strategy=strategy,
                transformed_query=transformed_query
            )
            
            results.append(qr)
            
            if not is_correct:
                wrong_results.append(qr)
                
        except Exception as e:
            import traceback
            print(f"   ❌ Errore domanda {q.id}: {e}")
            traceback.print_exc()
            results.append(QuizResult(
                question_id=q.id,
                domanda=q.domanda,
                risposta_gold=q.risposta_esatta,
                risposta_model="?",
                is_correct=False,
                raw_answer=f"ERRORE: {e}",
                confidence=0.0,
                latency=0.0,
                chunks_used=[],
                strategy="ERROR",
                transformed_query=""
            ))
    
    correct = sum(1 for r in results if r.is_correct)
    print(f"✓ Completato: {correct}/{len(results)} corrette ({100*correct/len(results):.1f}%)")
    
    return results, wrong_results


def compute_quiz_metrics(results: List[QuizResult]) -> QuizMetrics:
    """Calcola metriche quiz"""
    total = len(results)
    correct = sum(1 for r in results if r.is_correct)
    
    # Accuracy per risposta gold
    accuracy_per_answer = {}
    for letter in ['A', 'B', 'C', 'D']:
        letter_results = [r for r in results if r.risposta_gold == letter]
        if letter_results:
            letter_correct = sum(1 for r in letter_results if r.is_correct)
            accuracy_per_answer[letter] = letter_correct / len(letter_results)
        else:
            accuracy_per_answer[letter] = 0.0
    
    return QuizMetrics(
        total_questions=total,
        correct=correct,
        wrong=total - correct,
        accuracy=correct / total if total > 0 else 0.0,
        avg_response_time=np.mean([r.latency for r in results]) if results else 0.0,
        avg_confidence=np.mean([r.confidence for r in results]) if results else 0.0,
        accuracy_per_answer=accuracy_per_answer
    )


# ============================================================================
# QUIZ REPORTING
# ============================================================================

def print_quiz_summary(metrics: QuizMetrics, wrong_results: List[QuizResult]):
    """Stampa summary quiz con lista domande sbagliate"""
    print("\n" + "=" * 60)
    print("📊 RISULTATI QUIZ")
    print("=" * 60)
    print(f"""
┌─────────────────────────────────────────────────────────┐
│ ACCURACY                                                │
├─────────────────────────────────────────────────────────┤
│  Totale:         {metrics.correct}/{metrics.total_questions} ({metrics.accuracy*100:.1f}%)                        │
│  Corrette:       {metrics.correct}                                        │
│  Sbagliate:      {metrics.wrong}                                        │
├─────────────────────────────────────────────────────────┤
│ ACCURACY PER RISPOSTA                                   │
├─────────────────────────────────────────────────────────┤
│  A: {metrics.accuracy_per_answer.get('A', 0)*100:>5.1f}%    B: {metrics.accuracy_per_answer.get('B', 0)*100:>5.1f}%    C: {metrics.accuracy_per_answer.get('C', 0)*100:>5.1f}%    D: {metrics.accuracy_per_answer.get('D', 0)*100:>5.1f}%   │
├─────────────────────────────────────────────────────────┤
│ PERFORMANCE                                             │
├─────────────────────────────────────────────────────────┤
│  Tempo medio:    {metrics.avg_response_time:.2f}s                               │
│  Confidence:     {metrics.avg_confidence:.2f}                                │
└─────────────────────────────────────────────────────────┘
""")
    
    # Lista domande sbagliate
    if wrong_results:
        print("❌ DOMANDE SBAGLIATE:")
        print("-" * 60)
        wrong_ids = [wr.question_id for wr in wrong_results]
        print(f"   ID: {wrong_ids}")
        print()
        print("   Dettaglio:")
        for wr in wrong_results:
            print(f"   • #{wr.question_id}: attesa {wr.risposta_gold}, risposta {wr.risposta_model} [Strategy: {wr.strategy}]")
        print()
    else:
        print("✅ Tutte le risposte sono corrette!")
        print()


def generate_wrong_answers_report(wrong_results: List[QuizResult], output_dir: Path, timestamp: str):
    """Genera report delle risposte sbagliate con chunk usati"""
    
    report_path = output_dir / f"wrong_answers_report_{timestamp}.md"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Report Risposte Sbagliate\n\n")
        f.write(f"**Data:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"**Totale sbagliate:** {len(wrong_results)}\n\n")
        f.write("---\n\n")
        
        for i, wr in enumerate(wrong_results, 1):
            f.write(f"## {i}. Domanda #{wr.question_id}\n\n")
            f.write(f"**Domanda:** {wr.domanda}\n\n")
            f.write(f"**Risposta attesa:** {wr.risposta_gold}\n\n")
            f.write(f"**Risposta modello:** {wr.risposta_model} (confidence: {wr.confidence:.2f})\n\n")
            f.write(f"**Strategy:** {wr.strategy}\n\n")
            f.write(f"**Transformed Query:** {wr.transformed_query}\n\n")
            f.write(f"**Output completo:**\n```\n{wr.raw_answer}\n```\n\n")
            
            f.write("### Chunks utilizzati:\n\n")
            if wr.chunks_used:
                for chunk in wr.chunks_used:
                    rank = chunk.get('rank', '?')
                    score = chunk.get('score', 0)
                    f.write(f"#### Chunk #{rank} (score: {score:.4f})\n\n")
                    
                    # Metadata
                    meta = chunk.get('metadata', {})
                    if meta:
                        f.write(f"**Metadata:** ")
                        meta_parts = []
                        for key in ['titolo', 'title', 'id', 'chunk_id']:
                            if key in meta:
                                meta_parts.append(f"{key}: {meta[key]}")
                        if meta_parts:
                            f.write(", ".join(meta_parts) + "\n\n")
                    
                    # Contenuto
                    content = chunk.get('content', 'N/A')
                    # Tronca se troppo lungo
                    if len(content) > 1000:
                        content = content[:1000] + "..."
                    f.write(f"**Contenuto:**\n> {content}\n\n")
            else:
                f.write("*Nessun chunk disponibile*\n\n")
            
            f.write("---\n\n")
    
    print(f"📄 Report risposte sbagliate: {report_path}")
    return report_path


def save_quiz_results(results: List[QuizResult], metrics: QuizMetrics, 
                      wrong_results: List[QuizResult], output_dir: Path, config: Dict):
    """Salva tutti i risultati quiz"""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Risultati dettagliati (JSONL)
    results_path = output_dir / f"quiz_results_{timestamp}.jsonl"
    with open(results_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + '\n')
    print(f"💾 Risultati: {results_path}")
    
    # 2. Metriche (JSON)
    metrics_path = output_dir / f"quiz_metrics_{timestamp}.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump({
            'config': config,
            'timestamp': timestamp,
            'metrics': asdict(metrics)
        }, f, indent=2, ensure_ascii=False)
    print(f"💾 Metriche: {metrics_path}")
    
    # 3. Report risposte sbagliate (MD)
    if wrong_results:
        generate_wrong_answers_report(wrong_results, output_dir, timestamp)
    
    # 4. Summary report (MD)
    summary_path = output_dir / f"quiz_summary_{timestamp}.md"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("# Quiz Evaluation Summary\n\n")
        f.write(f"**Data:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write("## Risultati\n\n")
        f.write(f"- **Accuracy:** {metrics.accuracy*100:.1f}%\n")
        f.write(f"- **Corrette:** {metrics.correct}/{metrics.total_questions}\n")
        f.write(f"- **Sbagliate:** {metrics.wrong}\n")
        f.write(f"- **Tempo medio:** {metrics.avg_response_time:.2f}s\n\n")
        f.write("## Accuracy per risposta\n\n")
        f.write("| Risposta | Accuracy |\n|----------|----------|\n")
        for letter in ['A', 'B', 'C', 'D']:
            f.write(f"| {letter} | {metrics.accuracy_per_answer.get(letter, 0)*100:.1f}% |\n")
    print(f"💾 Summary: {summary_path}")
    
    return results_path, metrics_path


def generate_quiz_plots(results: List[QuizResult], metrics: QuizMetrics, output_dir: Path, timestamp: str):
    """Genera grafici per quiz"""
    if not PLOTTING_AVAILABLE:
        return
    
    # 1. Accuracy per risposta
    fig, ax = plt.subplots(figsize=(8, 6))
    letters = ['A', 'B', 'C', 'D']
    accuracies = [metrics.accuracy_per_answer.get(l, 0) * 100 for l in letters]
    colors = ['#4CAF50' if a > 70 else '#FFC107' if a > 50 else '#F44336' for a in accuracies]
    
    bars = ax.bar(letters, accuracies, color=colors, edgecolor='black')
    ax.axhline(y=metrics.accuracy * 100, color='blue', linestyle='--', label=f'Media: {metrics.accuracy*100:.1f}%')
    
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    ax.set_xlabel('Risposta Gold')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy per Tipo di Risposta')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'quiz_accuracy_per_answer_{timestamp}.png', dpi=150)
    plt.close()
    
    # 2. Confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    
    confusion = {g: {p: 0 for p in ['A', 'B', 'C', 'D', '?']} for g in ['A', 'B', 'C', 'D']}
    for r in results:
        if r.risposta_gold in confusion:
            pred = r.risposta_model if r.risposta_model in confusion[r.risposta_gold] else '?'
            confusion[r.risposta_gold][pred] += 1
    
    matrix = [[confusion[g][p] for p in ['A', 'B', 'C', 'D', '?']] for g in ['A', 'B', 'C', 'D']]
    
    im = ax.imshow(matrix, cmap='Blues')
    
    ax.set_xticks(range(5))
    ax.set_yticks(range(4))
    ax.set_xticklabels(['A', 'B', 'C', 'D', '?'])
    ax.set_yticklabels(['A', 'B', 'C', 'D'])
    ax.set_xlabel('Risposta Predetta')
    ax.set_ylabel('Risposta Gold')
    ax.set_title('Confusion Matrix')
    
    for i in range(4):
        for j in range(5):
            text = ax.text(j, i, matrix[i][j], ha='center', va='center',
                          color='white' if matrix[i][j] > max(max(row) for row in matrix)/2 else 'black')
    
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_dir / f'quiz_confusion_matrix_{timestamp}.png', dpi=150)
    plt.close()
    
    print(f"📊 Grafici salvati in {output_dir}")


# ============================================================================
# STANDARD EVALUATION (INVARIATO)
# ============================================================================

def run_pipeline_evaluation(pipeline, dataset: List[Dict], modules: ModuleConfig, user_id: str = "eval_user") -> List[Dict]:
    """Valutazione standard con metriche testuali"""
    print(f"\n🔄 Evaluation in corso ({len(dataset)} samples)...")
    results = []
    
    for item in tqdm(dataset, desc="Processing"):
        query = item['domanda']
        reference = extract_reference(item)
        
        try:
            start_time = time.time()
            result = pipeline.generate_answer(query, user_id=user_id if modules.personal_rag else None, return_details=True)
            elapsed = time.time() - start_time
            
            results.append({
                'query': query, 'reference': reference, 'generated': result['answer'],
                'response_time': elapsed, 'strategy': result.get('token', 'N/A'),
                'transformed_query': result.get('modified_query', query),
                'from_cache': result.get('from_cache', False),
                'kb_docs_count': result.get('kb_docs_count', 0), 'success': True
            })
        except Exception as e:
            results.append({
                'query': query, 'reference': reference, 'generated': '',
                'response_time': 0, 'strategy': 'ERROR', 'success': False, 'error': str(e)
            })
    
    successful = sum(1 for r in results if r['success'])
    print(f"\n   ✓ {successful}/{len(results)} query completate")
    return results


def compute_all_metrics(results: List[Dict]) -> MetricsResult:
    """Calcola metriche standard (ROUGE, BLEU, BERTScore)"""
    print("\n" + "=" * 60)
    print("📊 CALCOLO METRICHE")
    print("=" * 60)
    
    valid_results = [r for r in results if r['success'] and r['generated'] and r['reference']]
    if not valid_results:
        return MetricsResult()
    
    metrics = MetricsResult(total_samples=len(results), successful_samples=len(valid_results))
    
    response_times = [r['response_time'] for r in valid_results]
    metrics.avg_response_time = np.mean(response_times) if response_times else 0.0
    
    # ROUGE
    if ROUGE_AVAILABLE:
        print("   📏 Calcolo ROUGE...")
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        r1, r2, rL = [], [], []
        for r in valid_results:
            scores = scorer.score(r['reference'], r['generated'])
            r1.append(scores['rouge1'].fmeasure)
            r2.append(scores['rouge2'].fmeasure)
            rL.append(scores['rougeL'].fmeasure)
        metrics.rouge1 = np.mean(r1)
        metrics.rouge2 = np.mean(r2)
        metrics.rougeL = np.mean(rL)
    
    # BLEU
    if BLEU_AVAILABLE:
        print("   📏 Calcolo BLEU...")
        smoothing = SmoothingFunction().method1
        bleu_scores = []
        for r in valid_results:
            ref_tokens = r['reference'].split()
            gen_tokens = r['generated'].split()
            try:
                score = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothing)
                bleu_scores.append(score)
            except:
                bleu_scores.append(0.0)
        metrics.bleu = np.mean(bleu_scores)
    
    # BERTScore
    if BERTSCORE_AVAILABLE:
        print("   📏 Calcolo BERTScore...")
        try:
            refs = [r['reference'] for r in valid_results]
            gens = [r['generated'] for r in valid_results]
            P, R, F1 = bert_score(gens, refs, lang='it', verbose=False)
            metrics.bertscore_p = P.mean().item()
            metrics.bertscore_r = R.mean().item()
            metrics.bertscore_f1 = F1.mean().item()
        except Exception as e:
            print(f"   ⚠️ BERTScore error: {e}")
    
    return metrics


def print_metrics_summary(metrics: MetricsResult, config_name: str):
    """Stampa summary metriche standard"""
    print("\n" + "=" * 60)
    print(f"📊 RISULTATI: {config_name}")
    print("=" * 60)
    print(f"""
┌─────────────────────────────────────────────────────────┐
│ METRICHE TESTUALI                                       │
├─────────────────────────────────────────────────────────┤
│  ROUGE-1:        {metrics.rouge1:>8.4f}                           │
│  ROUGE-2:        {metrics.rouge2:>8.4f}                           │
│  ROUGE-L:        {metrics.rougeL:>8.4f}                           │
│  BLEU:           {metrics.bleu:>8.4f}                           │
├─────────────────────────────────────────────────────────┤
│ METRICHE SEMANTICHE                                     │
├─────────────────────────────────────────────────────────┤
│  BERTScore P:    {metrics.bertscore_p:>8.4f}                           │
│  BERTScore R:    {metrics.bertscore_r:>8.4f}                           │
│  BERTScore F1:   {metrics.bertscore_f1:>8.4f}                           │
├─────────────────────────────────────────────────────────┤
│ PERFORMANCE                                             │
├─────────────────────────────────────────────────────────┤
│  Avg Response:   {metrics.avg_response_time:>8.2f}s                          │
│  Success Rate:   {metrics.successful_samples}/{metrics.total_samples} ({100*metrics.successful_samples/max(metrics.total_samples,1):.1f}%)                      │
└─────────────────────────────────────────────────────────┘
""")


def save_results(results: List[Dict], metrics: MetricsResult, modules: ModuleConfig, output_dir: Path):
    """Salva risultati standard"""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_name = modules.to_string().replace("+", "_") or "baseline"
    
    results_path = output_dir / f"results_{config_name}_{timestamp}.jsonl"
    with open(results_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f"💾 Risultati: {results_path}")
    
    metrics_path = output_dir / f"metrics_{config_name}_{timestamp}.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump({'config': asdict(modules), 'config_name': config_name, 'timestamp': timestamp,
                   'metrics': asdict(metrics)}, f, indent=2, ensure_ascii=False)
    print(f"💾 Metriche: {metrics_path}")
    return results_path, metrics_path


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline Evaluation")
    
    # ModalitÃ 
    parser.add_argument('--quiz', action='store_true', help="ModalitÃ  quiz (CSV con A/B/C/D)")
    
    # Dataset
    parser.add_argument('--dataset', type=str, default='dataset_qa_completo.jsonl',
                       help="Path dataset (JSONL per standard, CSV per quiz)")
    parser.add_argument('--num-samples', type=int, default=None, help="Limita numero samples")
    
    # KB
    parser.add_argument('--kb-path', type=str, default='kb_chunked.jsonl', help="Path Knowledge Base")
    
    # Moduli (default: tutti attivi per modalitÃ  standard)
    parser.add_argument('--no-reranker', action='store_true', help="Disabilita reranker")
    parser.add_argument('--no-hq', action='store_true', help="Disabilita Hypothetical Questions")
    parser.add_argument('--no-personal', action='store_true', help="Disabilita Personal RAG")
    parser.add_argument('--no-weighted', action='store_true', help="Disabilita weighted selector")
    
    # Output
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help="Directory output")
    parser.add_argument('--no-plots', action='store_true', help="Skip grafici")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("🚀 RAG PIPELINE EVALUATION")
    print("=" * 70)
    
    # Config moduli (default: tutti attivi)
    modules = ModuleConfig(
        reranker=not args.no_reranker,
        hypothetical_questions=not args.no_hq,
        personal_rag=not args.no_personal,
        weighted_selector=not args.no_weighted
    )
    
    print(f"\n📋 Config: {modules.to_string() or 'Baseline'}")
    print(f"📋 Modalità : {'QUIZ' if args.quiz else 'STANDARD'}")
    
    # Crea pipeline
    pipeline, model_manager = create_pipeline(modules, args.kb_path)
    
    output_dir = Path(args.output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if args.quiz:
        # ========== MODALITÃ€ QUIZ ==========
        questions = load_quiz_csv(args.dataset, args.num_samples)
        
        results, wrong_results = run_quiz_evaluation(pipeline, questions)
        metrics = compute_quiz_metrics(results)
        
        print_quiz_summary(metrics, wrong_results)
        
        save_quiz_results(
            results=results,
            metrics=metrics,
            wrong_results=wrong_results,
            output_dir=output_dir,
            config={
                'modules': asdict(modules),
                'dataset': args.dataset,
                'kb_path': args.kb_path,
                'num_samples': len(questions)
            }
        )
        
        if not args.no_plots and PLOTTING_AVAILABLE:
            generate_quiz_plots(results, metrics, output_dir, timestamp)
        
    else:
        # ========== MODALITÃ€ STANDARD ==========
        dataset = load_dataset(args.dataset, args.num_samples)
        
        results = run_pipeline_evaluation(pipeline, dataset, modules)
        metrics = compute_all_metrics(results)
        
        print_metrics_summary(metrics, modules.to_string() or "Baseline")
        save_results(results, metrics, modules, output_dir)
    
    # Cleanup
    pipeline.cleanup()
    model_manager.cleanup()
    gc.collect()
    
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except:
        pass
    
    print("\n" + "=" * 70)
    print("✅ COMPLETATO")
    print("=" * 70)


if __name__ == "__main__":
    main()