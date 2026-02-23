#!/usr/bin/env python3
"""
================================================================================
P2 - RAG Pipeline con K-Means Clustering
================================================================================

Pipeline per:
1. Grid search K ottimale (Elbow method)
2. Clustering KB con K-Means
3. Sintesi cluster con Llama 3.2 1B
4. RAG e valutazione

Autore: Martin
Versione: 2.0
================================================================================
"""

import os
import sys
import json
import argparse
import time
import pickle
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Machine Learning
from sentence_transformers import SentenceTransformer, util
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# LLM
from transformers import AutoTokenizer, AutoModelForCausalLM

# Metriche
from evaluate import load as load_metric

# Visualizzazione
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# =============================================================================
# CONFIGURAZIONE LOGGING
# =============================================================================

def setup_logging(output_dir: Path) -> logging.Logger:
    """Configura logging su file e console."""
    logger = logging.getLogger("P2_RAG_Pipeline")
    logger.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    log_file = output_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


# =============================================================================
# UTILITIES
# =============================================================================

def convert_to_serializable(obj: Any) -> Any:
    """Converte ricorsivamente tipi numpy/torch in tipi Python nativi per JSON."""
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, torch.Tensor):
        return obj.cpu().numpy().tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, set):
        return list(obj)
    else:
        return obj


def save_json(data: Any, filepath: Path, logger: logging.Logger) -> None:
    """Salva dati in JSON gestendo automaticamente tipi numpy."""
    data_converted = convert_to_serializable(data)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data_converted, f, ensure_ascii=False, indent=2)
    logger.info(f"Salvato: {filepath}")


def load_jsonl(filepath: Path) -> List[Dict]:
    """Carica file JSONL."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


# =============================================================================
# CLASSE LLM
# =============================================================================

class Llama32Local:
    """Wrapper per Llama 3.2 1B con chat template."""
    
    def __init__(
        self, 
        model_path: str, 
        device: str = "cuda",
        hf_token: Optional[str] = None,
        logger: Optional[logging.Logger] = None
    ):
        self.logger = logger or logging.getLogger(__name__)
        self.device = device
        
        self.logger.info(f"Caricamento Llama 3.2 1B...")
        self.logger.info(f"  Path: {model_path}")
        self.logger.info(f"  Device: {device}")
        
        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            token=hf_token,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            token=hf_token,
            torch_dtype=torch.float16,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True
        )
        
        if device == "cpu":
            self.model = self.model.to(device)
        
        self.model.eval()
        
        self.logger.info("Llama 3.2 1B caricato!")
        
        if device == "cuda":
            mem_gb = torch.cuda.memory_allocated() / 1024**3
            self.logger.info(f"  GPU Memory: {mem_gb:.2f} GB")
    
    def generate_with_chat_template(
        self,
        system_content: str,
        user_content: str,
        max_new_tokens: int = 500,
        temperature: float = 0.3,
        top_p: float = 0.9
    ) -> str:
        """Genera risposta usando chat template."""
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]
        
        try:
            input_ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(self.model.device)
            
            # Crea attention mask esplicita
            attention_mask = torch.ones_like(input_ids)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,  # Aggiunto
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(
                outputs[0][input_ids.shape[1]:],
                skip_special_tokens=True
            )
            
            return response.strip()
            
        except Exception as e:
            self.logger.error(f"Errore generazione: {e}")
            return ""
    
    def generate_simple(
        self,
        prompt: str,
        max_new_tokens: int = 800,
        temperature: float = 0.3,
        top_p: float = 0.9
    ) -> str:
        """Genera risposta con prompt semplice (per sintesi)."""
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=4096
            ).to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,  # Già include attention_mask dal tokenizer
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            return response.strip()
            
        except Exception as e:
            self.logger.error(f"Errore generazione: {e}")
            return ""


# =============================================================================
# CLUSTERING FUNCTIONS
# =============================================================================

def run_grid_search(
    embeddings: np.ndarray,
    k_range: List[int],
    logger: logging.Logger
) -> List[Dict]:
    """Esegue grid search per trovare K ottimale."""
    logger.info(f"Grid search K: {k_range[0]} - {k_range[-1]}")
    
    results = []
    
    for k in tqdm(k_range, desc="Testing K values"):
        # K-Means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        centers = kmeans.cluster_centers_
        
        # Metriche
        silhouette = silhouette_score(embeddings, labels)
        davies_bouldin = davies_bouldin_score(embeddings, labels)
        calinski = calinski_harabasz_score(embeddings, labels)
        inertia = kmeans.inertia_
        
        # Distribuzione cluster
        cluster_sizes = [np.sum(labels == i) for i in range(k)]
        
        result = {
            'k': k,
            'silhouette_score': float(silhouette),
            'davies_bouldin_index': float(davies_bouldin),
            'calinski_harabasz_score': float(calinski),
            'inertia': float(inertia),
            'cluster_sizes': cluster_sizes,
            'kmeans_model': kmeans,
            'cluster_labels': labels,
            'cluster_centers': centers
        }
        
        results.append(result)
        
        logger.debug(f"K={k}: Silhouette={silhouette:.4f}, Inertia={inertia:.1f}")
    
    return results


def find_optimal_k_elbow(
    grid_results: List[Dict],
    logger: logging.Logger
) -> Tuple[int, int]:
    """
    Trova K ottimale usando Elbow method.
    
    Returns:
        Tuple (k_ottimale, indice_nei_risultati)
    """
    k_values = [r['k'] for r in grid_results]
    inertias = np.array([r['inertia'] for r in grid_results])
    silhouettes = np.array([r['silhouette_score'] for r in grid_results])
    
    # Metodo del gomito: punto di massima curvatura
    # Calcola derivate
    if len(inertias) < 3:
        # Troppo pochi punti, prendi quello con miglior silhouette
        best_idx = np.argmax(silhouettes)
        logger.warning("Range K troppo piccolo per elbow, uso silhouette")
        return k_values[best_idx], best_idx
    
    # Normalizza inertia per calcolo curvatura
    inertia_norm = (inertias - inertias.min()) / (inertias.max() - inertias.min() + 1e-10)
    
    # Calcola curvatura come distanza dalla linea retta
    # Linea da primo a ultimo punto
    n_points = len(k_values)
    line_start = np.array([0, inertia_norm[0]])
    line_end = np.array([n_points - 1, inertia_norm[-1]])
    line_vec = line_end - line_start
    line_len = np.linalg.norm(line_vec)
    line_unit = line_vec / line_len
    
    # Distanza di ogni punto dalla linea
    distances = []
    for i, inert in enumerate(inertia_norm):
        point = np.array([i, inert])
        vec_to_point = point - line_start
        proj_length = np.dot(vec_to_point, line_unit)
        proj_point = line_start + proj_length * line_unit
        dist = np.linalg.norm(point - proj_point)
        distances.append(dist)
    
    # Elbow = punto con massima distanza dalla linea
    elbow_idx = np.argmax(distances)
    elbow_k = k_values[elbow_idx]
    
    logger.info(f"Elbow method: K ottimale = {elbow_k}")
    logger.info(f"  Silhouette a K={elbow_k}: {silhouettes[elbow_idx]:.4f}")
    logger.info(f"  Inertia a K={elbow_k}: {inertias[elbow_idx]:.1f}")
    
    return elbow_k, elbow_idx


# =============================================================================
# SINTESI CLUSTER
# =============================================================================

def select_representative_documents(
    cluster_docs: List[Dict],
    cluster_center: np.ndarray,
    max_chars: int = 12000  # ~3000 token
) -> List[Dict]:
    """
    Seleziona documenti più vicini al centroide fino a riempire context window.
    
    Args:
        cluster_docs: documenti del cluster
        cluster_center: centroide del cluster
        max_chars: limite caratteri (approssimazione token)
    
    Returns:
        Lista documenti selezionati ordinati per vicinanza al centroide
    """
    # Calcola distanza di ogni doc dal centroide
    distances = []
    for doc in cluster_docs:
        doc_emb = np.array(doc['embedding'])
        dist = np.linalg.norm(doc_emb - cluster_center)
        distances.append((dist, doc))
    
    # Ordina per distanza (più vicini prima)
    distances.sort(key=lambda x: x[0])
    
    # Seleziona fino a max_chars
    selected = []
    current_chars = 0
    
    for dist, doc in distances:
        doc_text = doc.get('testo', doc.get('content', ''))
        doc_chars = len(doc_text)
        
        if current_chars + doc_chars <= max_chars:
            selected.append(doc)
            current_chars += doc_chars
        elif not selected:
            # Almeno un documento, anche se lungo
            selected.append(doc)
            break
        else:
            break
    
    return selected


def synthesize_cluster(
    selected_docs: List[Dict],
    specializations: List[str],
    llm: Llama32Local,
    cluster_id: int,
    logger: logging.Logger
) -> str:
    """
    Genera sintesi del cluster dai documenti rappresentativi.
    """
    # Combina testi
    texts = []
    for i, doc in enumerate(selected_docs):
        doc_text = doc.get('testo', doc.get('content', ''))
        texts.append(f"DOCUMENTO {i+1}:\n{doc_text}")
    
    combined_text = "\n\n---\n\n".join(texts)
    
    # Prompt per sintesi
    prompt = f"""Sintetizza i seguenti documenti in un unico testo coerente e completo.
Specializzazioni coperte: {', '.join(specializations)}

{combined_text}

ISTRUZIONI:
- Preserva TUTTI i concetti chiave, definizioni, metriche e procedure
- Mantieni la terminologia tecnica
- Organizza le informazioni in modo logico
- Non aggiungere informazioni non presenti nei documenti
- La sintesi deve essere esaustiva e dettagliata

SINTESI:"""

    synthesis = llm.generate_simple(
        prompt,
        max_new_tokens=1500,
        temperature=0.3,
        top_p=0.9
    )
    
    # Validazione
    if synthesis and len(synthesis.strip()) > 100:
        return synthesis.strip()
    
    # Fallback: concatenazione strutturata
    logger.warning(f"Cluster {cluster_id}: sintesi LLM fallita, uso fallback")
    
    fallback_parts = [f"**Specializzazioni: {', '.join(specializations)}**\n"]
    for doc in selected_docs[:5]:
        doc_text = doc.get('testo', doc.get('content', ''))
        # Estrai prime frasi significative
        sentences = [s.strip() for s in doc_text.split('.') if len(s.strip()) > 30][:3]
        if sentences:
            fallback_parts.append('. '.join(sentences) + '.')
    
    return '\n\n'.join(fallback_parts)


# =============================================================================
# RAG FUNCTIONS
# =============================================================================

def retrieve_relevant_cluster(
    query: str,
    cluster_summaries: List[Dict],
    embedding_model: SentenceTransformer,
    top_k: int = 1
) -> List[Dict]:
    """Recupera i cluster più rilevanti per la query."""
    query_embedding = embedding_model.encode([query], convert_to_tensor=True)
    
    similarities = []
    for cs in cluster_summaries:
        cluster_emb = torch.tensor(cs['embedding']).unsqueeze(0).to(query_embedding.device)
        sim = util.cos_sim(query_embedding, cluster_emb).item()
        similarities.append((sim, cs))
    
    similarities.sort(key=lambda x: x[0], reverse=True)
    
    retrieved = []
    for sim, cs in similarities[:top_k]:
        retrieved.append({
            'cluster_id': cs['cluster_id'],
            'sintesi': cs['sintesi'],
            'specializzazioni': cs['specializzazioni'],
            'similarity': sim
        })
    
    return retrieved


def generate_response(
    question: str,
    context: str,
    llm: Llama32Local
) -> str:
    """Genera risposta usando chat template strutturato."""
    system_content = f"""Sei un assistente esperto. Rispondi alla domanda usando SOLO il contesto fornito.
CONTESTO:
{context}
REGOLE:
1. Usa SOLO le informazioni del contesto
2. Se la risposta non c'è, scrivi: "Le informazioni fornite non sono sufficienti"
3. Rispondi in italiano professionale"""
    
    response = llm.generate_with_chat_template(
        system_content=system_content,
        user_content=question,
        max_new_tokens=500,
        temperature=0.3,
        top_p=0.9
    )
    
    return response if response else "Errore nella generazione della risposta."


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_response(
    generated: str,
    reference: str,
    embedding_model: SentenceTransformer,
    rouge_metric,
    bleu_metric,
    bertscore_metric
) -> Dict[str, float]:
    """Calcola metriche di valutazione per una risposta."""
    metrics = {}
    
    try:
        # ROUGE
        rouge_scores = rouge_metric.compute(
            predictions=[generated],
            references=[reference]
        )
        metrics['rouge1'] = rouge_scores['rouge1']
        metrics['rouge2'] = rouge_scores['rouge2']
        metrics['rougeL'] = rouge_scores['rougeL']
        
        # BLEU
        bleu_score = bleu_metric.compute(
            predictions=[generated],
            references=[[reference]]
        )
        metrics['bleu'] = bleu_score['bleu']
        
        # BERTScore
        bert_score = bertscore_metric.compute(
            predictions=[generated],
            references=[reference],
            lang='it'
        )
        metrics['bertscore'] = float(np.mean(bert_score['f1']))
        
        # Semantic Similarity (risposta generata vs riferimento) - CORRETTO
        gen_emb = embedding_model.encode([generated], convert_to_tensor=True)
        ref_emb = embedding_model.encode([reference], convert_to_tensor=True)
        metrics['semantic_similarity'] = util.cos_sim(gen_emb, ref_emb).item()
        
    except Exception as e:
        metrics = {
            'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0,
            'bleu': 0.0, 'bertscore': 0.0, 'semantic_similarity': 0.0
        }
    
    return metrics


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_elbow_plot(
    grid_results: List[Dict],
    optimal_k: int,
    output_dir: Path
) -> None:
    """Crea grafico Elbow method."""
    k_values = [r['k'] for r in grid_results]
    inertias = [r['inertia'] for r in grid_results]
    silhouettes = [r['silhouette_score'] for r in grid_results]
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Elbow Method (Inertia)', 'Silhouette Score')
    )
    
    # Inertia
    fig.add_trace(
        go.Scatter(
            x=k_values, y=inertias,
            mode='lines+markers',
            name='Inertia',
            line=dict(color='#3498db', width=3),
            marker=dict(size=10)
        ),
        row=1, col=1
    )
    
    # Marker per K ottimale
    optimal_idx = k_values.index(optimal_k)
    fig.add_trace(
        go.Scatter(
            x=[optimal_k], y=[inertias[optimal_idx]],
            mode='markers',
            name=f'K ottimale = {optimal_k}',
            marker=dict(color='red', size=15, symbol='star')
        ),
        row=1, col=1
    )
    
    # Silhouette
    fig.add_trace(
        go.Scatter(
            x=k_values, y=silhouettes,
            mode='lines+markers',
            name='Silhouette',
            line=dict(color='#2ecc71', width=3),
            marker=dict(size=10)
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Scatter(
            x=[optimal_k], y=[silhouettes[optimal_idx]],
            mode='markers',
            name=f'K ottimale = {optimal_k}',
            marker=dict(color='red', size=15, symbol='star'),
            showlegend=False
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title=f'Grid Search K-Means (K ottimale = {optimal_k})',
        height=500,
        width=1000
    )
    
    fig.update_xaxes(title_text="K", row=1, col=1)
    fig.update_xaxes(title_text="K", row=1, col=2)
    fig.update_yaxes(title_text="Inertia", row=1, col=1)
    fig.update_yaxes(title_text="Silhouette Score", row=1, col=2)
    
    fig.write_html(output_dir / 'elbow_method.html')


def create_metrics_summary_plot(
    metrics_summary: Dict,
    output_dir: Path
) -> None:
    """Crea grafico riepilogo metriche."""
    metrics = metrics_summary['metriche_globali']
    
    fig = go.Figure(data=[
        go.Bar(
            x=['ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'BLEU', 'BERTScore', 'Sem. Sim.'],
            y=[
                metrics['rouge1'],
                metrics['rouge2'],
                metrics['rougeL'],
                metrics['bleu'],
                metrics['bertscore'],
                metrics['semantic_similarity']
            ],
            marker_color=['#3498db', '#3498db', '#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
        )
    ])
    
    fig.update_layout(
        title='Metriche RAG Globali',
        xaxis_title='Metrica',
        yaxis_title='Valore',
        yaxis_range=[0, 1],
        height=500,
        width=800
    )
    
    fig.write_html(output_dir / 'metrics_summary.html')


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='P2 - RAG Pipeline con K-Means Clustering')
    
    # Input/Output
    parser.add_argument('--kb_file', type=str, default='kb_completa_content.jsonl',
                        help='Path al file KB (JSONL)')
    parser.add_argument('--qa_file', type=str, default='dataset_qa_completo.jsonl',
                        help='Path al file QA dataset (JSONL)')
    parser.add_argument('--output_dir', type=str, default='output_p2',
                        help='Directory output')
    
    # Model
    parser.add_argument('--model_path', type=str, default='meta-llama/Llama-3.2-1B-Instruct',
                        help='Path o nome modello HuggingFace')
    parser.add_argument('--hf_token', type=str, default=None,
                        help='HuggingFace token (o usa HF_TOKEN env var)')
    
    # Clustering
    parser.add_argument('--k_min', type=int, default=2, help='K minimo per grid search')
    parser.add_argument('--k_max', type=int, default=10, help='K massimo per grid search')
    parser.add_argument('--top_k_retrieval', type=int, default=1,
                        help='Numero cluster da recuperare per query')
    
    # Embedding
    parser.add_argument('--embedding_model', type=str, 
                        default='intfloat/multilingual-e5-base',
                        help='Modello per embeddings')
    
    args = parser.parse_args()
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir)
    
    logger.info("=" * 80)
    logger.info("P2 - RAG Pipeline con K-Means Clustering")
    logger.info("=" * 80)
    
    # Device info
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = "cpu"
        logger.warning("CUDA non disponibile, uso CPU")
    
    # HuggingFace token
    hf_token = args.hf_token or os.environ.get('HF_TOKEN')
    if not hf_token:
        logger.warning("HF_TOKEN non trovato. Potrebbe essere necessario per alcuni modelli.")
    
    # =========================================================================
    # FASE 1: Caricamento Dati
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 1: Caricamento Dati")
    logger.info("=" * 80)
    
    # Carica KB
    logger.info(f"Caricamento KB: {args.kb_file}")
    kb_documents = load_jsonl(Path(args.kb_file))
    logger.info(f"  Documenti KB: {len(kb_documents)}")
    
    # Carica QA
    logger.info(f"Caricamento QA: {args.qa_file}")
    qa_dataset = load_jsonl(Path(args.qa_file))
    logger.info(f"  Coppie Q&A: {len(qa_dataset)}")
    
    # Estrai testi per embeddings
    kb_texts = []
    for doc in kb_documents:
        if 'content' in doc:
            text = doc['content']
        elif 'testo' in doc:
            text = doc['testo']
        else:
            # Fallback: concatena campi string
            text_parts = [str(v) for v in doc.values() if isinstance(v, str)]
            text = ' '.join(text_parts)
        kb_texts.append(text)
        doc['testo'] = text  # Normalizza campo
    
    logger.info(f"  Lunghezza media testi: {np.mean([len(t) for t in kb_texts]):.0f} caratteri")
    
    # =========================================================================
    # FASE 2: Calcolo Embeddings
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 2: Calcolo Embeddings")
    logger.info("=" * 80)
    
    logger.info(f"Caricamento modello embeddings: {args.embedding_model}")
    embedding_model = SentenceTransformer(args.embedding_model)
    
    logger.info("Calcolo embeddings KB...")
    kb_embeddings = embedding_model.encode(kb_texts, show_progress_bar=True)
    logger.info(f"  Shape embeddings: {kb_embeddings.shape}")
    
    # Aggiungi embeddings ai documenti
    for i, doc in enumerate(kb_documents):
        doc['embedding'] = kb_embeddings[i]
    
    # =========================================================================
    # FASE 3: Grid Search K-Means
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 3: Grid Search K-Means")
    logger.info("=" * 80)
    
    k_range = list(range(args.k_min, args.k_max + 1))
    grid_results = run_grid_search(kb_embeddings, k_range, logger)
    
    # Trova K ottimale con Elbow method
    optimal_k, optimal_idx = find_optimal_k_elbow(grid_results, logger)
    
    # Salva risultati grid search
    grid_results_to_save = []
    for r in grid_results:
        r_copy = {k: v for k, v in r.items() 
                  if k not in ['kmeans_model', 'cluster_labels', 'cluster_centers']}
        grid_results_to_save.append(r_copy)
    save_json(grid_results_to_save, output_dir / 'grid_search_results.json', logger)
    
    # Crea grafico Elbow
    create_elbow_plot(grid_results, optimal_k, output_dir)
    logger.info(f"Salvato: {output_dir / 'elbow_method.html'}")
    
    # =========================================================================
    # FASE 4: Clustering Definitivo
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"FASE 4: Clustering Definitivo (K={optimal_k})")
    logger.info("=" * 80)
    
    optimal_result = grid_results[optimal_idx]
    cluster_labels = optimal_result['cluster_labels']
    cluster_centers = optimal_result['cluster_centers']
    
    # Raggruppa documenti per cluster
    clusters_dict = {i: [] for i in range(optimal_k)}
    for i, label in enumerate(cluster_labels):
        clusters_dict[label].append(i)
    
    for cluster_id, doc_indices in clusters_dict.items():
        logger.info(f"  Cluster {cluster_id}: {len(doc_indices)} documenti")
    
    # =========================================================================
    # FASE 5: Caricamento LLM e Sintesi Cluster
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 5: Sintesi Cluster con LLM")
    logger.info("=" * 80)
    
    llm = Llama32Local(
        model_path=args.model_path,
        device=device,
        hf_token=hf_token,
        logger=logger
    )
    
    cluster_summaries = []
    
    for cluster_id in range(optimal_k):
        doc_indices = clusters_dict[cluster_id]
        if not doc_indices:
            continue
        
        cluster_docs = [kb_documents[i] for i in doc_indices]
        specializations = list(set([
            doc.get('specializzazione', 'N/A') for doc in cluster_docs
        ]))
        
        logger.info(f"Sintesi Cluster {cluster_id} ({len(cluster_docs)} documenti)...")
        
        # Seleziona documenti rappresentativi
        selected_docs = select_representative_documents(
            cluster_docs,
            cluster_centers[cluster_id],
            max_chars=12000
        )
        logger.info(f"  Documenti selezionati: {len(selected_docs)}")
        
        # Genera sintesi
        synthesis = synthesize_cluster(
            selected_docs,
            specializations,
            llm,
            cluster_id,
            logger
        )
        
        # Calcola embedding della sintesi
        synthesis_embedding = embedding_model.encode([synthesis])[0]
        
        cluster_summaries.append({
            'cluster_id': cluster_id,
            'sintesi': synthesis,
            'num_documenti': len(cluster_docs),
            'num_documenti_usati': len(selected_docs),
            'specializzazioni': specializations,
            'embedding': synthesis_embedding
        })
        
        logger.info(f"  Sintesi: {len(synthesis)} caratteri")
    
    compression_ratio = (1 - len(cluster_summaries) / len(kb_documents)) * 100
    logger.info(f"Compressione KB: {len(kb_documents)} → {len(cluster_summaries)} ({compression_ratio:.1f}%)")
    
    # Salva sintesi cluster
    summaries_to_save = []
    for cs in cluster_summaries:
        cs_copy = {k: v for k, v in cs.items() if k != 'embedding'}
        summaries_to_save.append(cs_copy)
    save_json(summaries_to_save, output_dir / 'cluster_summaries.json', logger)
    
    # =========================================================================
    # FASE 6: Caricamento Metriche
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 6: Caricamento Metriche di Valutazione")
    logger.info("=" * 80)
    
    logger.info("Caricamento metriche...")
    rouge_metric = load_metric('rouge')
    bleu_metric = load_metric('bleu')
    bertscore_metric = load_metric('bertscore')
    logger.info("  Metriche caricate: ROUGE, BLEU, BERTScore")
    
    # =========================================================================
    # FASE 7: Valutazione RAG
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 7: Valutazione RAG")
    logger.info("=" * 80)
    
    results = []
    
    for qa in tqdm(qa_dataset, desc="Elaborazione Q&A"):
        start_time = time.time()
        
        question = qa['domanda']
        
        # Estrai risposta attesa
        if isinstance(qa['risposta'], dict) and 'testo' in qa['risposta']:
            reference = qa['risposta']['testo']
        elif isinstance(qa['risposta'], str):
            reference = qa['risposta']
        else:
            reference = str(qa['risposta'])
        
        categoria = qa.get('categoria', 'generale')
        specializzazione = qa.get('specializzazione', 'generale')
        
        # 1. Retrieval
        retrieved = retrieve_relevant_cluster(
            question, 
            cluster_summaries, 
            embedding_model,
            top_k=args.top_k_retrieval
        )
        
        retrieval_similarity = np.mean([r['similarity'] for r in retrieved])
        
        # 2. Costruisci contesto
        context = "\n\n".join([
            f"[{', '.join(r['specializzazioni'])}]\n{r['sintesi']}"
            for r in retrieved
        ])
        
        # 3. Genera risposta
        generated = generate_response(question, context, llm)
        
        response_time = time.time() - start_time
        
        # 4. Valuta metriche
        metrics = evaluate_response(
            generated, reference, embedding_model,
            rouge_metric, bleu_metric, bertscore_metric
        )
        metrics['response_time'] = response_time
        metrics['retrieval_similarity'] = retrieval_similarity
        
        # Salva risultato
        result = {
            'domanda': question,
            'risposta_attesa': reference,
            'risposta_generata': generated,
            'categoria': categoria,
            'specializzazione': specializzazione,
            'metriche': metrics,
            'clusters_retrieved': [r['cluster_id'] for r in retrieved]
        }
        
        results.append(result)
    
    logger.info("Valutazione completata!")
    
    # =========================================================================
    # FASE 8: Calcolo Metriche Aggregate
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 8: Metriche Aggregate")
    logger.info("=" * 80)
    
    # Metriche globali
    global_metrics = {
        'rouge1': np.mean([r['metriche']['rouge1'] for r in results]),
        'rouge2': np.mean([r['metriche']['rouge2'] for r in results]),
        'rougeL': np.mean([r['metriche']['rougeL'] for r in results]),
        'bleu': np.mean([r['metriche']['bleu'] for r in results]),
        'bertscore': np.mean([r['metriche']['bertscore'] for r in results]),
        'semantic_similarity': np.mean([r['metriche']['semantic_similarity'] for r in results]),
        'response_time': np.mean([r['metriche']['response_time'] for r in results]),
        'retrieval_similarity': np.mean([r['metriche']['retrieval_similarity'] for r in results])
    }
    
    logger.info("METRICHE GLOBALI:")
    logger.info(f"  ROUGE-1: {global_metrics['rouge1']:.4f}")
    logger.info(f"  ROUGE-2: {global_metrics['rouge2']:.4f}")
    logger.info(f"  ROUGE-L: {global_metrics['rougeL']:.4f}")
    logger.info(f"  BLEU: {global_metrics['bleu']:.4f}")
    logger.info(f"  BERTScore: {global_metrics['bertscore']:.4f}")
    logger.info(f"  Semantic Similarity: {global_metrics['semantic_similarity']:.4f}")
    logger.info(f"  Response Time: {global_metrics['response_time']:.2f}s")
    logger.info(f"  Retrieval Similarity: {global_metrics['retrieval_similarity']:.4f}")
    
    # Metriche per categoria
    categories_metrics = {}
    for r in results:
        cat = r['categoria']
        if cat not in categories_metrics:
            categories_metrics[cat] = {k: [] for k in global_metrics.keys()}
        for k, v in r['metriche'].items():
            if k in categories_metrics[cat]:
                categories_metrics[cat][k].append(v)
    
    for cat, metrics in categories_metrics.items():
        categories_metrics[cat] = {k: np.mean(v) for k, v in metrics.items()}
        categories_metrics[cat]['count'] = len([r for r in results if r['categoria'] == cat])
    
    # Summary completo
    metrics_summary = {
        'configurazione': {
            'modello': args.model_path,
            'k_ottimale': optimal_k,
            'top_k_retrieval': args.top_k_retrieval,
            'kb_originale': len(kb_documents),
            'kb_sintetizzata': len(cluster_summaries),
            'compressione_pct': compression_ratio,
            'num_domande': len(results)
        },
        'clustering': {
            'k_range_tested': k_range,
            'k_ottimale': optimal_k,
            'silhouette_score': optimal_result['silhouette_score'],
            'davies_bouldin_index': optimal_result['davies_bouldin_index'],
            'inertia': optimal_result['inertia'],
            'cluster_sizes': optimal_result['cluster_sizes']
        },
        'metriche_globali': global_metrics,
        'metriche_per_categoria': categories_metrics
    }
    
    # =========================================================================
    # FASE 9: Salvataggio Risultati
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("FASE 9: Salvataggio Risultati")
    logger.info("=" * 80)
    
    # Risultati dettagliati
    save_json(results, output_dir / 'risultati_rag.json', logger)
    
    # Summary metriche
    save_json(metrics_summary, output_dir / 'metriche_summary.json', logger)
    
    # Dati per plotting
    plot_data = {
        'embeddings': kb_embeddings,
        'labels': cluster_labels,
        'centers': cluster_centers,
        'k_optimal': optimal_k
    }
    with open(output_dir / 'plot_data.pkl', 'wb') as f:
        pickle.dump(plot_data, f)
    logger.info(f"Salvato: {output_dir / 'plot_data.pkl'}")
    
    # Grafico metriche
    create_metrics_summary_plot(metrics_summary, output_dir)
    logger.info(f"Salvato: {output_dir / 'metrics_summary.html'}")
    
    # =========================================================================
    # RIEPILOGO FINALE
    # =========================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("COMPLETATO!")
    logger.info("=" * 80)
    logger.info(f"K ottimale: {optimal_k}")
    logger.info(f"Compressione KB: {compression_ratio:.1f}%")
    logger.info(f"ROUGE-1: {global_metrics['rouge1']:.4f}")
    logger.info(f"BERTScore: {global_metrics['bertscore']:.4f}")
    logger.info(f"Semantic Similarity: {global_metrics['semantic_similarity']:.4f}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()