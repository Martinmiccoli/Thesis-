'''# P0 Baseline - TF-IDF RAG Pipeline (Refactored)

**Modifiche rispetto alla versione originale:**
1. Prompt domain-agnostic (non hardcoded su E-commerce/CRO)
2. TF-IDF con sklearn e cosine similarity propria
3. Score threshold per evitare retrieval di documenti irrilevanti
4. Rimossa logica `min_chars` controproducente
5. Aggiunte metriche di retrieval (Recall@K, MRR)
6. Stopwords miste italiano/inglese
7. Normalizzazione documenti per lunghezza'''

## 1. Configurazione e Librerie

import json
import math
import re
import time
import pathlib
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch

# Sklearn per TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# === CONFIG ===
DATASET_PATH = pathlib.Path("dataset_qa_completo.jsonl")
KB_PATH = pathlib.Path("kb_completa_content.jsonl")

# Modello Hugging Face (locale)
HF_MODEL_ID = "meta-llama/Llama-3.2-3B"
USE_4BIT = False
FORCE_CUDA = False
OFFLOAD_FOLDER = "./offload"

# Retrieval config
TOP_K = 3
MIN_SCORE_THRESHOLD = 0.05  # Score minimo per includere un documento

# Device/precisione
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
DEVICE_MAP = "auto"

print(f"🔧 Device: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")
print(f"📦 Modello: {HF_MODEL_ID}")
print(f"💾 4-bit quantization: {USE_4BIT}")
print(f"🎯 Min score threshold: {MIN_SCORE_THRESHOLD}")


## 2. Caricamento Modello LLM
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

_tokenizer = None
_model = None

# Configura GPU: None = tutte disponibili, "0" = solo GPU 0, "0,1" = GPU 0 e 1
CUDA_VISIBLE_DEVICES = "1,2,3"  # Cambia qui per specificare GPU

def load_hf_model(model_id: str = HF_MODEL_ID):
    """Carica il modello Hugging Face su tutte le GPU disponibili."""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        print(f"📥 Caricamento tokenizer e modello: {model_id}...")
        _tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

        if torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            print(f"🎮 GPU disponibili: {n_gpus}")
            for i in range(n_gpus):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            
            # Usa device_map="auto" per distribuire su tutte le GPU
            _model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=DTYPE,
                device_map="auto",  # Distribuisce automaticamente
            )
            print(f"🔧 Modello distribuito su {n_gpus} GPU")
        else:
            # CPU fallback
            _model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=DTYPE,
            )
            print("🔧 Modello su CPU")
        
        if _tokenizer.pad_token_id is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        
        print(f"✅ Modello caricato!")
    return _tokenizer, _model

## 3. Generazione Risposta
def llama_chat_completion(
    messages: List[Dict], 
    max_tokens: int = 512, 
    temperature: float = 0.2, 
    top_p: float = 0.9
) -> str:
    """Genera risposta usando Llama 3.2 via Hugging Face."""
    tokenizer, model = load_hf_model()

    DEFAULT_LLAMA3_TEMPLATE = (
        "{% for message in messages %}"
        "{% if loop.first %}{{'<|begin_of_text|>'}}{% endif %}"
        "{{'<|start_header_id|>' + message['role'] + '<|end_header_id|>'}}\n"
        "{{ message['content'] + '<|eot_id|>' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{'<|start_header_id|>assistant<|end_header_id|>\n'}}{% endif %}"
    )

    has_template = getattr(tokenizer, "chat_template", None) not in (None, "")
    if has_template:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = tokenizer.apply_chat_template(
            messages,
            chat_template=DEFAULT_LLAMA3_TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=(temperature > 0),
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    generated = out[0][inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text

## 4. Indicizzazione KB con TF-IDF (sklearn)

# Stopwords miste italiano/inglese per gestire termini tecnici
STOPWORDS_IT = {
    # Articoli
    "il", "lo", "la", "i", "gli", "le", "un", "una", "uno",
    # Preposizioni
    "di", "a", "da", "in", "con", "su", "per", "tra", "fra",
    # Preposizioni articolate
    "del", "della", "dei", "degli", "delle",
    "al", "alla", "ai", "agli", "alle",
    "dal", "dalla", "dai", "dagli", "dalle",
    "nel", "nella", "nei", "negli", "nelle",
    "sul", "sulla", "sui", "sugli", "sulle",
    "col", "coi",
    # Congiunzioni
    "e", "o", "ma", "però", "quindi", "dunque", "anche", "pure",
    # Pronomi/avverbi comuni
    "che", "chi", "cui", "quale", "quali",
    "dove", "quando", "come", "quanto", "quanta", "quanti", "quante",
    "cosa", "perché", "perchè",
    # Verbi ausiliari
    "è", "sono", "sei", "siamo", "siete", "era", "ero", "erano",
    "ha", "ho", "hai", "hanno", "aveva", "avevo", "avevano",
    "essere", "avere", "fare", "stato", "stata", "stati", "state",
    # Altro
    "non", "più", "meno", "molto", "poco", "tutto", "tutti", "ogni",
    "se", "questo", "questa", "questi", "queste", 
    "quello", "quella", "quelli", "quelle",
    "proprio", "stesso", "stessa", "stessi", "stesse",
}

STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "been",
    "be", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "shall",
    "this", "that", "these", "those", "it", "its",
}

STOPWORDS = STOPWORDS_IT | STOPWORDS_EN


class TFIDFIndex:
    """Indice TF-IDF con sklearn e cosine similarity."""
    
    def __init__(
        self, 
        docs: List[Dict], 
        min_score: float = MIN_SCORE_THRESHOLD
    ):
        self.docs = []
        self.min_score = min_score
        self.doc_texts = []
        
        print(f"📚 Indicizzazione di {len(docs)} documenti...")
        
        for i, d in enumerate(docs):
            # Estrai tutto il testo rilevante
            text_parts = [
                d.get("specializzazione", ""),
                d.get("titolo", ""),
                d.get("introduzione", ""),
                self._flatten_sections(d.get("sezioni", "")),
                d.get("content", "")
            ]
            full_text = " ".join([p for p in text_parts if p])
            
            self.docs.append({
                "id": i,
                "text": full_text,
                "meta": {
                    "specializzazione": d.get("specializzazione"),
                    "titolo": d.get("titolo")
                },
            })
            self.doc_texts.append(full_text)
        
        # Crea TF-IDF vectorizer con stopwords miste
        self.vectorizer = TfidfVectorizer(
            stop_words=list(STOPWORDS),
            token_pattern=r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+",
            ngram_range=(1, 2),  # Unigrammi e bigrammi
            max_df=0.85,  # Ignora termini troppo frequenti
            min_df=1,  # Almeno 1 documento
            sublinear_tf=True,  # Usa 1 + log(tf) invece di tf
            norm='l2',  # Normalizzazione L2 dei vettori
        )
        
        # Fit e trasforma i documenti
        self.doc_vectors = self.vectorizer.fit_transform(self.doc_texts)
        
        print(f"✅ Indice creato: {len(self.docs)} documenti, {len(self.vectorizer.vocabulary_)} termini unici")
    
    def _flatten_sections(self, sections) -> str:
        """Converte sezioni nested in testo piano."""
        if not sections:
            return ""
        if isinstance(sections, str):
            return sections
        if isinstance(sections, list):
            parts = []
            for sec in sections:
                if isinstance(sec, dict):
                    parts.append(sec.get("titolo", ""))
                    parts.append(sec.get("descrizione", ""))
                    # Gestisci dettagli nested
                    dettagli = sec.get("dettagli", [])
                    if isinstance(dettagli, list):
                        for det in dettagli:
                            if isinstance(det, dict):
                                parts.append(det.get("concetto", ""))
                                punti = det.get("punti_chiave", [])
                                if isinstance(punti, list):
                                    parts.extend([p for p in punti if isinstance(p, str)])
                elif isinstance(sec, str):
                    parts.append(sec)
            return " ".join(parts)
        return json.dumps(sections, ensure_ascii=False)

    def retrieve(
        self, 
        query: str, 
        k: int = TOP_K
    ) -> List[Dict]:
        """
        Recupera top-k documenti con score >= min_score.
        Usa cosine similarity tra vettori TF-IDF.
        """
        # Trasforma la query
        query_vector = self.vectorizer.transform([query])
        
        # Calcola cosine similarity con tutti i documenti
        similarities = cosine_similarity(query_vector, self.doc_vectors).flatten()
        
        # Ordina per score decrescente
        ranked_indices = np.argsort(similarities)[::-1]
        
        results = []
        for idx in ranked_indices:
            score = float(similarities[idx])
            
            # Applica threshold
            if score < self.min_score:
                break
            
            if len(results) >= k:
                break
            
            doc = self.docs[idx]
            results.append({
                "id": doc["id"],
                "score": score,
                "text": doc["text"],
                "meta": doc["meta"]
            })
        
        return results
    
    def get_all_scores(self, query: str) -> List[Tuple[int, float]]:
        """Ritorna tutti gli score per analisi."""
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.doc_vectors).flatten()
        return [(i, float(s)) for i, s in enumerate(similarities)]

## 5. Prompting (Domain-Agnostic)
# PROMPT DOMAIN-AGNOSTIC - Non hardcoda alcun dominio specifico
SYSTEM_PROMPT = (
    "Sei un assistente AI accurato e affidabile. "
    "Rispondi ESCLUSIVAMENTE basandoti sulle informazioni fornite nel CONTESTO. "
    "Se il contesto non contiene informazioni sufficienti per rispondere, "
    "dichiaralo esplicitamente e non inventare fatti. "
    "Rispondi in italiano in modo chiaro e strutturato. "
    "Includi definizioni, formule ed esempi quando presenti nel contesto."
)


def build_prompt(query: str, retrieved: List[Dict]) -> List[Dict]:
    """Costruisce i messaggi per il modello."""
    
    if not retrieved:
        # Nessun documento rilevante trovato
        user_msg = (
            f"DOMANDA:\n{query}\n\n"
            "CONTESTO:\nNessun documento rilevante trovato nella knowledge base.\n\n"
            "Indica che non hai informazioni sufficienti per rispondere."
        )
    else:
        context_blocks = []
        for i, r in enumerate(retrieved, 1):
            title = r["meta"].get("titolo") or f"Documento {i}"
            spec = r["meta"].get("specializzazione") or ""
            header = f"### [{spec}] {title}" if spec else f"### {title}"
            # Limita la lunghezza del testo per evitare context overflow
            text = r['text'][:3000] if len(r['text']) > 3000 else r['text']
            context_blocks.append(f"{header}\n{text}")
        
        context_text = "\n\n".join(context_blocks)
        
        user_msg = (
            f"DOMANDA:\n{query}\n\n"
            f"CONTESTO (documenti dalla knowledge base):\n{context_text}\n\n"
            "Fornisci una risposta basata sul contesto fornito."
        )
    
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


## 6. Caricamento Dataset
def load_jsonl(path: pathlib.Path) -> List[Dict]:
    """
    Carica JSONL gestendo:
    - Righe singole con dict
    - Righe con liste di dict
    - Normalizzazione campo 'risposta'
    """
    items: List[Dict] = []
    
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            obj = json.loads(line)
            
            if isinstance(obj, list):
                for el in obj:
                    if isinstance(el, dict):
                        if isinstance(el.get("risposta"), str):
                            el["risposta"] = {"testo": el["risposta"]}
                        items.append(el)
                continue
            
            if isinstance(obj, dict):
                if isinstance(obj.get("risposta"), str):
                    obj["risposta"] = {"testo": obj["risposta"]}
                items.append(obj)
    
    return items


## 7. Pipeline RAG
class TFIDFRagPipeline:
    """Pipeline RAG con TF-IDF retrieval."""
    
    def __init__(
        self, 
        kb_docs: List[Dict], 
        top_k: int = TOP_K,
        min_score: float = MIN_SCORE_THRESHOLD
    ):
        self.index = TFIDFIndex(kb_docs, min_score=min_score)
        self.top_k = top_k

    def generate(
        self, 
        query: str, 
        max_tokens: int = 512
    ) -> Tuple[str, List[Dict], float]:
        """
        Genera risposta per una query.
        Returns: (answer, retrieved_docs, time_seconds)
        """
        t0 = time.time()
        
        # Retrieval
        retrieved = self.index.retrieve(query, k=self.top_k)
        
        # Augmentation + Generation
        msgs = build_prompt(query, retrieved)
        answer = llama_chat_completion(msgs, max_tokens=max_tokens)
        
        dt = time.time() - t0
        return answer, retrieved, dt
    
    def retrieve_only(self, query: str) -> List[Dict]:
        """Solo retrieval, per analisi."""
        return self.index.retrieve(query, k=self.top_k)


## 8. Valutazione con Metriche di Retrieval
def compute_retrieval_metrics(
    retrieved_ids: List[int],
    gold_doc_ids: List[int],
    k: int
) -> Dict[str, float]:
    """
    Calcola metriche di retrieval:
    - Recall@K: quanti documenti gold sono stati recuperati
    - Precision@K: quanti documenti recuperati sono gold
    - MRR: Mean Reciprocal Rank del primo documento gold
    """
    if not gold_doc_ids:
        return {"recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0}
    
    retrieved_set = set(retrieved_ids[:k])
    gold_set = set(gold_doc_ids)
    
    # Recall@K
    hits = len(retrieved_set & gold_set)
    recall = hits / len(gold_set) if gold_set else 0.0
    
    # Precision@K
    precision = hits / len(retrieved_set) if retrieved_set else 0.0
    
    # MRR (posizione del primo documento gold)
    mrr = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], 1):
        if doc_id in gold_set:
            mrr = 1.0 / rank
            break
    
    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr": mrr
    }


def evaluate(
    dataset: List[Dict], 
    pipeline: TFIDFRagPipeline, 
    max_items: int = None, 
    k: int = None
) -> Dict:
    """
    Valuta la pipeline su dataset con metriche:
    - ROUGE-1, ROUGE-2, ROUGE-L
    - BLEU
    - BERTScore
    - Relevance (cosine similarity embeddings pred vs gold)
    - Response Time medio
    - Retrieval metrics (se disponibili gold_doc_ids)
    """
    try:
        from rouge_score import rouge_scorer
        from sacrebleu import corpus_bleu
        from bert_score import score as bert_score
        from sentence_transformers import SentenceTransformer, util
    except ImportError as e:
        raise RuntimeError(
            "Installa: pip install rouge-score sacrebleu bert-score sentence-transformers. "
            f"Errore: {e}"
        )

    if k is not None:
        pipeline.top_k = k

    preds, golds, times = [], [], []
    rel_scores = []
    retrieval_metrics_list = []
    
    print(f"🔍 Caricamento modello per relevance scoring...")
    st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    rsc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    n_items = len(dataset) if max_items is None else min(max_items, len(dataset))
    print(f"📊 Valutazione su {n_items} esempi...")
    
    for i, ex in enumerate(dataset):
        if max_items is not None and i >= max_items:
            break
        
        # Gestisci eventuali liste nidificate
        if isinstance(ex, list):
            ex = ex[0] if ex and isinstance(ex[0], dict) else {}
        if not isinstance(ex, dict):
            continue
        
        # Estrai domanda e risposta gold
        q = ex.get("domanda") or ex.get("question") or ""
        gold_field = ex.get("risposta") or {}
        
        if isinstance(gold_field, dict):
            gold = gold_field.get("testo", "")
        elif isinstance(gold_field, str):
            gold = gold_field
        else:
            gold = ""
        
        # Estrai gold doc IDs se disponibili (per retrieval metrics)
        gold_doc_ids = ex.get("gold_doc_ids", ex.get("relevant_docs", []))
        if isinstance(gold_doc_ids, int):
            gold_doc_ids = [gold_doc_ids]
        
        # Genera predizione
        try:
            pred, retrieved_docs, t = pipeline.generate(q)
            retrieved_ids = [d["id"] for d in retrieved_docs]
        except Exception as e:
            print(f"⚠️  Errore esempio {i}: {e}")
            pred, retrieved_ids, t = "", [], 0.0
        
        preds.append(pred)
        golds.append(gold)
        times.append(t if not math.isnan(t) else 0.0)
        
        # Relevance: cosine similarity tra embeddings
        if pred and gold:
            emb_p = st_model.encode([pred], convert_to_tensor=True)
            emb_g = st_model.encode([gold], convert_to_tensor=True)
            rel = float(util.cos_sim(emb_p, emb_g)[0][0])
        else:
            rel = 0.0
        rel_scores.append(rel)
        
        # Retrieval metrics (se abbiamo gold doc IDs)
        if gold_doc_ids:
            ret_metrics = compute_retrieval_metrics(
                retrieved_ids, gold_doc_ids, pipeline.top_k
            )
            retrieval_metrics_list.append(ret_metrics)
        
        if (i + 1) % 10 == 0:
            print(f"  Processati {i + 1}/{n_items} esempi...")

    # Calcola metriche
    n = max(1, len(preds))
    
    # ROUGE (macro-averaged F1)
    R1 = R2 = RL = 0.0
    for p, g in zip(preds, golds):
        if p and g:
            s = rsc.score(g, p)
            R1 += s["rouge1"].fmeasure
            R2 += s["rouge2"].fmeasure
            RL += s["rougeL"].fmeasure
    
    rouge1 = R1 / n
    rouge2 = R2 / n
    rougel = RL / n
    
    # BLEU
    # Filtra coppie vuote per evitare errori
    valid_pairs = [(p, g) for p, g in zip(preds, golds) if p and g]
    if valid_pairs:
        valid_preds, valid_golds = zip(*valid_pairs)
        bleu = float(corpus_bleu(list(valid_preds), [[g] for g in valid_golds]).score) / 100.0
    else:
        bleu = 0.0
    
    # BERTScore
    valid_preds_bert = [p if p else "vuoto" for p in preds]
    valid_golds_bert = [g if g else "vuoto" for g in golds]
    P, R, F1 = bert_score(valid_preds_bert, valid_golds_bert, lang="it", verbose=False)
    bert_f1 = float(F1.mean())
    
    # Relevance e tempo medio
    relevance = sum(rel_scores) / n
    avg_time = sum(times) / n
    
    results = {
        "ROUGE-1": rouge1,
        "ROUGE-2": rouge2,
        "ROUGE-L": rougel,
        "BLEU": bleu,
        "BERTScore": bert_f1,
        "Relevance": relevance,
        "Response Time (s)": avg_time,
        "num_samples": n,
    }
    
    # Aggiungi retrieval metrics se disponibili
    if retrieval_metrics_list:
        avg_recall = sum(m["recall_at_k"] for m in retrieval_metrics_list) / len(retrieval_metrics_list)
        avg_precision = sum(m["precision_at_k"] for m in retrieval_metrics_list) / len(retrieval_metrics_list)
        avg_mrr = sum(m["mrr"] for m in retrieval_metrics_list) / len(retrieval_metrics_list)
        results["Recall@K"] = avg_recall
        results["Precision@K"] = avg_precision
        results["MRR"] = avg_mrr

    print(f"✅ Valutazione completata!\n")
    
    return results

## 9. Valutazione con Report
import pandas as pd

def evaluate_and_report(
    ds_path: pathlib.Path = DATASET_PATH, 
    kb_path: pathlib.Path = KB_PATH, 
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE_THRESHOLD,
    max_items: int = None, 
    save_csv: str = None
):
    """
    Esegue valutazione completa e mostra risultati in DataFrame.
    """
    print(f"\n{'='*60}")
    print(f"🚀 TF-IDF RAG PIPELINE - VALUTAZIONE")
    print(f"{'='*60}\n")
    
    # Carica dati
    kb_docs = load_jsonl(kb_path)
    ds = load_jsonl(ds_path)
    
    print(f"📁 Dataset: {len(ds)} esempi")
    print(f"📚 KB: {len(kb_docs)} documenti")
    print(f"🔢 Top-K retrieval: {top_k}")
    print(f"🎯 Min score threshold: {min_score}\n")
    
    # Crea pipeline
    rag = TFIDFRagPipeline(kb_docs, top_k=top_k, min_score=min_score)
    
    # Valuta
    metrics = evaluate(ds, rag, max_items=max_items, k=top_k)
    
    # Mostra risultati
    df = pd.DataFrame([metrics])
    print(f"\n{'='*60}")
    print(f"📈 RISULTATI")
    print(f"{'='*60}\n")
    print(df.to_string(index=False))
    print()
    
    # Salva CSV
    if save_csv:
        df.to_csv(save_csv, index=False)
        print(f"💾 Metriche salvate in: {save_csv}\n")
    
    return df, rag


## 10. Utility per Debug del Retrieval
def analyze_retrieval(pipeline: TFIDFRagPipeline, query: str, top_n: int = 10):
    """
    Analizza in dettaglio il retrieval per una query.
    Utile per debug e capire perché certi documenti vengono selezionati.
    """
    print(f"\n🔍 Analisi retrieval per: '{query[:80]}...'\n")
    
    all_scores = pipeline.index.get_all_scores(query)
    all_scores.sort(key=lambda x: x[1], reverse=True)
    
    print(f"{'Rank':<6} {'DocID':<8} {'Score':<10} {'Titolo':<50}")
    print("-" * 80)
    
    for rank, (doc_id, score) in enumerate(all_scores[:top_n], 1):
        doc = pipeline.index.docs[doc_id]
        title = doc["meta"].get("titolo", "N/A")[:47]
        above_threshold = "✓" if score >= pipeline.index.min_score else "✗"
        print(f"{rank:<6} {doc_id:<8} {score:<10.4f} {title:<47} {above_threshold}")
    
    # Statistiche
    scores_above = [s for _, s in all_scores if s >= pipeline.index.min_score]
    print(f"\n📊 {len(scores_above)} documenti sopra threshold ({pipeline.index.min_score})")
    print(f"📊 Score range: {all_scores[-1][1]:.4f} - {all_scores[0][1]:.4f}")
    
    return all_scores


## 11. Esecuzione

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🔧 TF-IDF RAG PIPELINE - TEST RAPIDO")
    print("="*60 + "\n")
    
    # Carica KB e dataset
    kb_docs = load_jsonl(KB_PATH)
    ds = load_jsonl(DATASET_PATH)
    
    print(f"📁 Caricati {len(ds)} esempi di Q&A")
    print(f"📚 Caricati {len(kb_docs)} documenti KB\n")
    
    # Crea pipeline
    rag = TFIDFRagPipeline(kb_docs, top_k=TOP_K, min_score=MIN_SCORE_THRESHOLD)
    
    # Test su una domanda
    if ds:
        demo_q = ds[0].get("domanda", ds[0].get("question", ""))
        print(f"❓ Query: {demo_q}\n")
        
        # Analisi retrieval
        analyze_retrieval(rag, demo_q, top_n=6)
        
        # Genera risposta
        print("\n" + "-"*60)
        print("💬 Generazione risposta...\n")
        
        ans, retrieved, t = rag.generate(demo_q)
        
        print(f"💡 Risposta:\n{ans}\n")
        print(f"📄 Documenti recuperati: {[d['id'] for d in retrieved]}")
        print(f"📊 Scores: {[format(d['score'], '.3f') for d in retrieved]}")
        print(f"⏱️  Tempo: {t:.2f}s\n")
        # Valutazione completa (con subset per velocità)
        print("\n" + "="*60)
        print("📊 VALUTAZIONE COMPLETA (subset)")
        print("="*60 + "\n")
        
        try:
            df_metrics, rag_pipeline = evaluate_and_report(
                top_k=TOP_K,
                min_score=MIN_SCORE_THRESHOLD,
                max_items=None,  # Riduci per test veloce, usa None per tutto il dataset
                save_csv="metrics_tfidf_rag_refactored.csv"
            )
        except Exception as e:
            print(f"⚠️  Errore valutazione: {e}")
            import traceback
            traceback.print_exc()

## 12. Esperimenti con Threshold
def experiment_thresholds(
    kb_docs: List[Dict],
    dataset: List[Dict],
    thresholds: List[float] = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2],
    top_k: int = 4,
    max_items: int = 10
):
    """
    Testa diversi threshold per trovare quello ottimale.
    """
    print(f"\n🧪 Esperimento threshold su {max_items} esempi\n")
    
    results = []
    
    for thresh in thresholds:
        print(f"\n--- Threshold: {thresh} ---")
        
        # Conta documenti medi recuperati
        pipeline = TFIDFRagPipeline(kb_docs, top_k=top_k, min_score=thresh)
        
        doc_counts = []
        for i, ex in enumerate(dataset[:max_items]):
            q = ex.get("domanda") or ex.get("question") or ""
            retrieved = pipeline.retrieve_only(q)
            doc_counts.append(len(retrieved))
        
        avg_docs = sum(doc_counts) / len(doc_counts)
        zero_retrieval = sum(1 for c in doc_counts if c == 0)
        
        results.append({
            "threshold": thresh,
            "avg_docs_retrieved": avg_docs,
            "zero_retrieval_queries": zero_retrieval,
            "zero_retrieval_pct": zero_retrieval / len(doc_counts) * 100
        })
        
        print(f"  Avg docs: {avg_docs:.2f}, Zero retrieval: {zero_retrieval}/{len(doc_counts)}")
    
    df = pd.DataFrame(results)
    print(f"\n📊 Riepilogo:\n{df.to_string(index=False)}")
    return df