#!/usr/bin/env python3
"""
P1: RAG Pipeline con Lucene/BM25 + LLaMA 3.2

Valutazione:
1. Retrieval Quality - Lucene trova i documenti giusti? (Recall@K, MRR, Precision@K)
2. End-to-end RAG - La risposta finale è buona? (ROUGE, BLEU, BERTScore)

Nessun fine-tuning, nessuno split train/val/test (non serve).
"""

import os
import sys
import json
import re
import hashlib
import random
import subprocess
import logging
import time
import configparser
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

# ==============================================================================
# GPU CONFIGURATION (set before torch import)
# ==============================================================================

CUDA_VISIBLE_DEVICES = None  # None = tutte, "0" = solo GPU 0, "0,1" = GPU 0 e 1

if CUDA_VISIBLE_DEVICES is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login

# ==============================================================================
# LOGGING SETUP
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ==============================================================================
# CONFIGURATION
# ==============================================================================

@dataclass
class Config:
    # Paths
    project_dir: str = "./rag_llama_lucene"
    kb_jsonl: str = "kb_completa_content.jsonl"
    qa_jsonl: str = "dataset_qa_completo.jsonl"
    
    # Derived paths
    index_dir: str = field(init=False)
    jsonl_dir: str = field(init=False)
    artifacts_dir: str = field(init=False)
    
    # Flags
    skip_indexing: bool = False
    skip_eval: bool = False
    
    # BM25 Parameters
    bm25_k1: float = 0.9
    bm25_b: float = 0.4
    
    # Retrieval
    top_k: int = 5
    use_rm3: bool = True
    rm3_fb_terms: int = 10
    rm3_fb_docs: int = 5
    rm3_original_weight: float = 0.6
    max_ctx_passages: int = 5
    
    # Chunking
    chunk_size_tokens: int = 384
    chunk_overlap_tokens: int = 64
    
    # Generation
    max_new_tokens: int = 512
    seed: int = 42
    
    # Models
    base_model: str = "meta-llama/Llama-3.2-1B-Instruct"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    
    def __post_init__(self):
        self.index_dir = f"{self.project_dir}/indexes/kb_bm25_it"
        self.jsonl_dir = f"{self.project_dir}/data_jsonl"
        self.artifacts_dir = f"{self.project_dir}/outputs"
        
        for d in [self.project_dir, self.jsonl_dir, self.artifacts_dir]:
            os.makedirs(d, exist_ok=True)
        
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)


# ==============================================================================
# AUTHENTICATION
# ==============================================================================

def authenticate_hf(config_path: str = 'config.ini') -> str:
    config = configparser.ConfigParser()
    config.read(config_path)
    token = config['auth']['LLAMA_API_KEY'].strip('"')
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    login(token)
    logger.info("HuggingFace authentication successful")
    return token


# ==============================================================================
# TEXT PROCESSING
# ==============================================================================

class TextProcessor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    
    @staticmethod
    def normalize_space(s: str) -> str:
        return re.sub(r"\s+", " ", (s or "")).strip()
    
    @staticmethod
    def generate_deterministic_id(text: str, prefix: str = "") -> str:
        content_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
        return f"{prefix}_{content_hash}" if prefix else content_hash
    
    def extract_kb_text(self, rec: dict) -> str:
        if isinstance(rec.get("content"), str) and rec["content"].strip():
            return rec["content"]
        
        parts = []
        for key in ["specializzazione", "titolo", "introduzione"]:
            if isinstance(rec.get(key), str):
                parts.append(rec[key])
        
        if isinstance(rec.get("sezioni"), list):
            for sec in rec["sezioni"]:
                titolo = sec.get("titolo", "")
                desc = sec.get("descrizione", "")
                if titolo or desc:
                    parts.append(f"{titolo}\n{desc}")
                
                for det in sec.get("dettagli", []):
                    concetto = det.get("concetto", "")
                    punti = det.get("punti_chiave", [])
                    if concetto:
                        parts.append(concetto)
                    if isinstance(punti, list):
                        parts.extend([p for p in punti if isinstance(p, str)])
        
        return "\n".join([self.normalize_space(p) for p in parts if p]).strip()
    
    def chunk_text_by_tokens(self, text: str, size_tokens: int = 384, overlap_tokens: int = 64) -> List[str]:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        if len(tokens) <= size_tokens:
            return [text]
        
        chunks = []
        stride = max(1, size_tokens - overlap_tokens)
        
        for i in range(0, len(tokens), stride):
            chunk_tokens = tokens[i:i + size_tokens]
            if not chunk_tokens:
                break
            
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True).strip()
            if chunk_text:
                chunks.append(chunk_text)
            
            if i + size_tokens >= len(tokens):
                break
        
        return chunks


# ==============================================================================
# KNOWLEDGE BASE BUILDER
# ==============================================================================

class KBBuilder:
    def __init__(self, text_processor: TextProcessor, config: Config):
        self.processor = text_processor
        self.config = config
    
    def build_jsonl_for_pyserini(self, kb_path: str, out_dir: str) -> str:
        out_file = str(Path(out_dir) / "kb_docs.jsonl")
        n_records = 0
        n_chunks = 0
        
        with open(kb_path, "r", encoding="utf-8") as fin, \
             open(out_file, "w", encoding="utf-8") as fout:
            
            for line_num, line in enumerate(fin):
                if not line.strip():
                    continue
                
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON at line {line_num}: {e}")
                    continue
                
                text = self.processor.extract_kb_text(rec)
                if not text:
                    logger.warning(f"Empty text at line {line_num}, skipping")
                    continue
                
                spec = rec.get("specializzazione", "")
                titolo = rec.get("titolo", "")
                base_id = self.processor.generate_deterministic_id(f"{spec}::{titolo}", prefix="doc")
                
                chunks = self.processor.chunk_text_by_tokens(
                    text,
                    size_tokens=self.config.chunk_size_tokens,
                    overlap_tokens=self.config.chunk_overlap_tokens
                )
                
                for j, chunk in enumerate(chunks):
                    doc = {
                        "id": f"{base_id}::chunk_{j}",
                        "contents": chunk,
                        "raw": json.dumps({
                            "specializzazione": spec,
                            "titolo": titolo,
                            "chunk_index": j,
                            "total_chunks": len(chunks)
                        }, ensure_ascii=False)
                    }
                    fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    n_chunks += 1
                
                n_records += 1
        
        logger.info(f"Created {out_file} | records={n_records} | chunks={n_chunks}")
        return out_file


# ==============================================================================
# LUCENE INDEXER
# ==============================================================================

class LuceneIndexer:
    def __init__(self, config: Config):
        self.config = config
    
    def run_indexing(self) -> None:
        Path(self.config.index_dir).parent.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            sys.executable, "-m", "pyserini.index.lucene",
            "-collection", "JsonCollection",
            "-generator", "DefaultLuceneDocumentGenerator",
            "-input", self.config.jsonl_dir,
            "-index", self.config.index_dir,
            "-threads", "4",
            "-storePositions", "-storeDocvectors", "-storeRaw", "-storeContents",
            "-language", "it"
        ]
        
        logger.info(f"Running indexing: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        
        if result.returncode != 0:
            logger.error(f"Indexing failed:\n{result.stdout}")
            raise RuntimeError("Indexing command failed")
        
        logger.info("Indexing completed successfully")


# ==============================================================================
# RETRIEVER
# ==============================================================================

class LuceneRetriever:
    def __init__(self, config: Config):
        self.config = config
        self.searcher = None
        self._init_searcher()
    
    def _init_searcher(self) -> None:
        from pyserini.search.lucene import LuceneSearcher
        
        self.searcher = LuceneSearcher(self.config.index_dir)
        self.searcher.set_bm25(k1=self.config.bm25_k1, b=self.config.bm25_b)
        
        if self.config.use_rm3:
            self.searcher.set_rm3(
                fb_terms=self.config.rm3_fb_terms,
                fb_docs=self.config.rm3_fb_docs,
                original_query_weight=self.config.rm3_original_weight
            )
            logger.info("RM3 pseudo-relevance feedback enabled")
        
        try:
            total_docs = self.searcher.num_docs
        except AttributeError:
            total_docs = self.searcher.object.get_total_num_docs()
        
        logger.info(f"Index loaded with {total_docs} documents")
    
    def search(self, query: str, k: int = None) -> Tuple[List[Dict], float]:
        k = k or self.config.top_k
        t0 = time.time()
        
        hits = self.searcher.search(query, k)
        retrieval_time = time.time() - t0
        
        results = []
        for hit in hits:
            raw = self.searcher.doc(hit.docid).raw()
            
            try:
                meta = json.loads(raw) if raw else {}
            except (json.JSONDecodeError, TypeError):
                meta = {}
            
            doc = hit.lucene_document
            contents = doc.get("contents") if doc is not None else ""
            
            if not contents or not contents.strip():
                continue
            
            results.append({
                "doc_id": hit.docid,
                "text": contents.strip(),
                "score": hit.score,
                "meta": meta
            })
        
        return results, retrieval_time


# ==============================================================================
# PROMPT BUILDER
# ==============================================================================

class PromptBuilder:
    SYSTEM_PROMPT = """Sei un assistente esperto che risponde basandosi esclusivamente sui documenti forniti nel contesto.

ISTRUZIONI:
1. Rispondi SOLO usando le informazioni presenti nei documenti forniti
2. Se citi informazioni specifiche, indica da quale documento provengono (es. "Secondo il DOC 1...")
3. Se l'informazione richiesta non è presente nei documenti, rispondi: "L'informazione richiesta non è presente nei documenti forniti."
4. Se i documenti contengono informazioni parziali, indica chiaramente cosa hai trovato e cosa manca
5. Se trovi informazioni contraddittorie tra documenti diversi, segnalalo esplicitamente
6. Mantieni la risposta concisa ma completa"""

    @classmethod
    def build_prompt(cls, query: str, passages: List[Dict], max_passages: int = 5) -> str:
        ctx_parts = []
        for i, p in enumerate(passages[:max_passages], 1):
            meta = p.get('meta', {})
            title = meta.get('titolo', 'Documento senza titolo')
            spec = meta.get('specializzazione', '')
            score = p.get('score', 0.0)
            
            header = f"[DOC {i}] {title}"
            if spec:
                header += f" | {spec}"
            header += f" (rilevanza: {score:.2f})"
            
            ctx_parts.append(f"{header}\n{p['text']}")
        
        context = "\n\n---\n\n".join(ctx_parts)
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{cls.SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>

DOCUMENTI DI RIFERIMENTO:

{context}

---

DOMANDA: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        return prompt


# ==============================================================================
# GENERATOR
# ==============================================================================

class RAGGenerator:
    _tokenizer = None
    _model = None
    _loaded_model_id = None
    
    def __init__(self, config: Config, hf_token: str):
        self.config = config
        self.hf_token = hf_token
        self._load_model()
    
    @property
    def tokenizer(self):
        return RAGGenerator._tokenizer
    
    @property
    def model(self):
        return RAGGenerator._model
    
    def _load_model(self) -> None:
        if (RAGGenerator._tokenizer is not None and 
            RAGGenerator._model is not None and
            RAGGenerator._loaded_model_id == self.config.base_model):
            logger.info(f"Model {self.config.base_model} already loaded, reusing cache")
            return
        
        logger.info(f"Loading model: {self.config.base_model}")
        
        RAGGenerator._tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model,
            token=self.hf_token,
            use_fast=True
        )
        
        if RAGGenerator._tokenizer.pad_token is None:
            RAGGenerator._tokenizer.pad_token = RAGGenerator._tokenizer.eos_token
            RAGGenerator._tokenizer.pad_token_id = RAGGenerator._tokenizer.eos_token_id
        
        if torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            logger.info(f"GPU disponibili: {n_gpus}")
            for i in range(n_gpus):
                logger.info(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            
            RAGGenerator._model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model,
                token=self.hf_token,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                low_cpu_mem_usage=True
            )
            logger.info(f"Modello distribuito su {n_gpus} GPU")
        else:
            logger.info("Nessuna GPU disponibile, caricamento su CPU")
            RAGGenerator._model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model,
                token=self.hf_token,
                torch_dtype=torch.float32
            )
            logger.info("Modello caricato su CPU")
        
        RAGGenerator._loaded_model_id = self.config.base_model
        
        device = next(RAGGenerator._model.parameters()).device
        logger.info(f"Model loaded on {device}")
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            logger.info(f"VRAM allocata: {allocated:.2f} GB")
    
    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = None) -> Tuple[str, float]:
        max_new_tokens = max_new_tokens or self.config.max_new_tokens
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.model.device)
        
        t0 = time.time()
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            repetition_penalty=1.05,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )
        
        generation_time = time.time() - t0
        
        new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        return response, generation_time


# ==============================================================================
# RAG PIPELINE
# ==============================================================================

class RAGPipeline:
    def __init__(self, retriever: LuceneRetriever, generator: RAGGenerator, config: Config):
        self.retriever = retriever
        self.generator = generator
        self.config = config
    
    def answer(self, query: str, k: int = None) -> Dict:
        k = k or self.config.top_k
        
        contexts, retrieval_time = self.retriever.search(query, k=k)
        
        if not contexts:
            return {
                "answer": "Non sono stati trovati documenti rilevanti per rispondere alla domanda.",
                "contexts": [],
                "retrieval_time": retrieval_time,
                "generation_time": 0.0,
                "total_time": retrieval_time
            }
        
        prompt = PromptBuilder.build_prompt(query, contexts, max_passages=self.config.max_ctx_passages)
        answer, generation_time = self.generator.generate(prompt)
        
        return {
            "answer": answer,
            "contexts": contexts,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": retrieval_time + generation_time
        }


# ==============================================================================
# DATASET LOADER (senza split - usa tutto)
# ==============================================================================

class QADatasetLoader:
    @staticmethod
    def load_qa_dataset(qa_path: str) -> List[Dict]:
        """Carica dataset QA completo con specializzazione per retrieval evaluation."""
        samples = []
        
        with open(qa_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f):
                if not line.strip():
                    continue
                
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON at line {line_num}: {e}")
                    continue
                
                domanda = (rec.get("domanda") or "").strip()
                specializzazione = (rec.get("specializzazione") or "").strip()
                risposta = rec.get("risposta", {})
                
                # Estrai risposta
                testo = ""
                if isinstance(risposta, dict):
                    base = risposta.get("testo", "")
                    if base:
                        testo += base
                    
                    det = risposta.get("dettagli", [])
                    if isinstance(det, list) and det:
                        extra = []
                        for d in det:
                            if isinstance(d, dict):
                                k = d.get("metrica") or d.get("concetto") or ""
                                v = d.get("formula") or d.get("spiegazione") or ""
                                piece = " - ".join([p for p in [k, v] if p])
                                if piece:
                                    extra.append(piece)
                            elif isinstance(d, str):
                                extra.append(d)
                        if extra:
                            testo += "\n" + "\n".join(extra)
                
                elif isinstance(risposta, list):
                    testo = "\n".join([str(r) for r in risposta])
                elif isinstance(risposta, str):
                    testo = risposta
                
                if domanda and testo and specializzazione:
                    samples.append({
                        "id": rec.get("id", line_num),
                        "query": domanda,
                        "answer": testo.strip(),
                        "specializzazione": specializzazione,  # Ground truth per retrieval
                        "categoria": rec.get("categoria", "")
                    })
        
        logger.info(f"Loaded {len(samples)} QA samples from {qa_path}")
        return samples


# ==============================================================================
# EVALUATOR
# ==============================================================================

class RAGEvaluator:
    def __init__(self, config: Config):
        self.config = config
        self.st_model = None
    
    def _load_embedding_model(self) -> None:
        if self.st_model is not None:
            return
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {self.config.embedding_model}")
        self.st_model = SentenceTransformer(self.config.embedding_model)
    
    def evaluate_retrieval(
        self, 
        retriever: LuceneRetriever, 
        samples: List[Dict],
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict:
        """
        Valuta la qualità del retrieval.
        
        Ground truth: la specializzazione della query deve matchare 
        la specializzazione di almeno un documento recuperato.
        
        Metriche:
        - Recall@K: % di query per cui il doc corretto è nei top-K
        - Precision@K: % di doc recuperati che sono corretti
        - MRR: Mean Reciprocal Rank
        """
        logger.info(f"Evaluating retrieval on {len(samples)} samples...")
        
        max_k = max(k_values)
        
        results_per_k = {k: {"hits": 0, "precision_sum": 0.0} for k in k_values}
        reciprocal_ranks = []
        retrieval_times = []
        
        for i, sample in enumerate(samples):
            query = sample["query"]
            expected_spec = sample["specializzazione"]
            
            # Recupera top-K documenti
            contexts, rt = retriever.search(query, k=max_k)
            retrieval_times.append(rt)
            
            # Trova la posizione del primo documento corretto
            first_correct_rank = None
            correct_count_per_k = {k: 0 for k in k_values}
            
            for rank, ctx in enumerate(contexts, 1):
                doc_spec = ctx.get("meta", {}).get("specializzazione", "")
                
                # Match parziale: la specializzazione QA deve essere contenuta in quella del doc
                # Es: "Cybersecurity" matcha "Cybersecurity / Ethical Hacking"
                is_match = (
                    expected_spec in doc_spec or 
                    doc_spec in expected_spec or
                    expected_spec.split("/")[0].strip() == doc_spec.split("/")[0].strip()
                )
                
                if is_match:
                    if first_correct_rank is None:
                        first_correct_rank = rank
                    
                    # Conta per ogni K
                    for k in k_values:
                        if rank <= k:
                            correct_count_per_k[k] += 1
            
            # MRR
            if first_correct_rank is not None:
                reciprocal_ranks.append(1.0 / first_correct_rank)
            else:
                reciprocal_ranks.append(0.0)
            
            # Recall e Precision per ogni K
            for k in k_values:
                if correct_count_per_k[k] > 0:
                    results_per_k[k]["hits"] += 1
                results_per_k[k]["precision_sum"] += correct_count_per_k[k] / k
            
            if (i + 1) % 50 == 0:
                logger.info(f"  Processed {i + 1}/{len(samples)}")
        
        # Calcola metriche finali
        n = len(samples)
        metrics = {
            "MRR": float(np.mean(reciprocal_ranks)),
            "Avg-Retrieval-Time": float(np.mean(retrieval_times)),
            "Num-Samples": n
        }
        
        for k in k_values:
            metrics[f"Recall@{k}"] = results_per_k[k]["hits"] / n
            metrics[f"Precision@{k}"] = results_per_k[k]["precision_sum"] / n
        
        return metrics
    
    def evaluate_generation(
        self, 
        pipeline: RAGPipeline, 
        samples: List[Dict],
        max_samples: int = None
    ) -> Dict:
        """
        Valuta la qualità end-to-end del RAG.
        
        Metriche:
        - ROUGE-1, ROUGE-2, ROUGE-L
        - BLEU
        - BERTScore
        - Semantic Relevance
        """
        from rouge_score import rouge_scorer
        from sacrebleu import corpus_bleu
        from bert_score import score as bert_score
        from sentence_transformers import util
        
        self._load_embedding_model()
        
        if max_samples:
            samples = samples[:max_samples]
        
        logger.info(f"Evaluating generation on {len(samples)} samples...")
        
        preds = []
        golds = []
        retrieval_times = []
        generation_times = []
        
        for i, sample in enumerate(samples):
            result = pipeline.answer(sample["query"])
            
            preds.append(result["answer"])
            golds.append(sample["answer"])
            retrieval_times.append(result["retrieval_time"])
            generation_times.append(result["generation_time"])
            
            if (i + 1) % 20 == 0:
                logger.info(f"  Processed {i + 1}/{len(samples)}")
        
        # ROUGE
        rsc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        r1, r2, rl = [], [], []
        
        for pred, gold in zip(preds, golds):
            scores = rsc.score(gold, pred)
            r1.append(scores["rouge1"].fmeasure)
            r2.append(scores["rouge2"].fmeasure)
            rl.append(scores["rougeL"].fmeasure)
        
        # BLEU
        bleu = corpus_bleu(preds, [golds]).score / 100.0
        
        # BERTScore
        P, R, F = bert_score(preds, golds, lang="it", rescale_with_baseline=True)
        bert_f1 = float(F.mean())
        
        # Semantic Relevance
        em_pred = self.st_model.encode(preds, convert_to_tensor=True, normalize_embeddings=True)
        em_gold = self.st_model.encode(golds, convert_to_tensor=True, normalize_embeddings=True)
        relevance = float(util.cos_sim(em_pred, em_gold).diagonal().mean())
        
        metrics = {
            "ROUGE-1": float(np.mean(r1)),
            "ROUGE-2": float(np.mean(r2)),
            "ROUGE-L": float(np.mean(rl)),
            "BLEU": bleu,
            "BERTScore-F1": bert_f1,
            "Semantic-Relevance": relevance,
            "Avg-Retrieval-Time": float(np.mean(retrieval_times)),
            "Avg-Generation-Time": float(np.mean(generation_times)),
            "Avg-Total-Time": float(np.mean(retrieval_times)) + float(np.mean(generation_times)),
            "Num-Samples": len(samples)
        }
        
        return metrics


# ==============================================================================
# EXPORT
# ==============================================================================

class ResultExporter:
    @staticmethod
    def export_predictions(
        pipeline: RAGPipeline,
        samples: List[Dict],
        output_path: str,
        n_samples: int = 50
    ) -> None:
        with open(output_path, "w", encoding="utf-8") as f:
            for i, sample in enumerate(samples[:n_samples]):
                result = pipeline.answer(sample["query"])
                
                item = {
                    "id": sample.get("id", i),
                    "query": sample["query"],
                    "expected_specializzazione": sample["specializzazione"],
                    "gold": sample["answer"],
                    "pred": result["answer"],
                    "contexts": [
                        {
                            "doc_id": c["doc_id"],
                            "score": c["score"],
                            "specializzazione": c["meta"].get("specializzazione", ""),
                            "titolo": c["meta"].get("titolo", ""),
                            "text_preview": c["text"][:300] + "..."
                        }
                        for c in result["contexts"]
                    ],
                    "retrieval_time": result["retrieval_time"],
                    "generation_time": result["generation_time"]
                }
                
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        
        logger.info(f"Exported {min(n_samples, len(samples))} predictions to {output_path}")
    
    @staticmethod
    def export_metrics(metrics: Dict, output_path: str) -> None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        logger.info(f"Exported metrics to {output_path}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    # Configuration
    config = Config()
    logger.info("Configuration loaded")
    
    # Authentication
    hf_token = authenticate_hf()
    
    # Load tokenizer for chunking
    logger.info("Loading tokenizer for chunking...")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, token=hf_token, use_fast=True)
    
    # Text processor
    text_processor = TextProcessor(tokenizer)
    
    # Build KB if needed
    if not config.skip_indexing:
        kb_builder = KBBuilder(text_processor, config)
        kb_builder.build_jsonl_for_pyserini(config.kb_jsonl, config.jsonl_dir)
        
        indexer = LuceneIndexer(config)
        indexer.run_indexing()
    else:
        logger.info("Skipping indexing (SKIP_INDEXING=True)")
    
    # Initialize retriever
    retriever = LuceneRetriever(config)
    
    # Load QA dataset (tutto, senza split)
    samples = QADatasetLoader.load_qa_dataset(config.qa_jsonl)
    
    # ==== EVALUATION ====
    if not config.skip_eval:
        evaluator = RAGEvaluator(config)
        
        # 1. RETRIEVAL QUALITY
        logger.info("\n" + "="*60)
        logger.info("RETRIEVAL EVALUATION")
        logger.info("="*60)
        
        retrieval_metrics = evaluator.evaluate_retrieval(retriever, samples)
        
        logger.info("\n=== RETRIEVAL METRICS ===")
        for k, v in retrieval_metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k}: {v:.4f}")
            else:
                logger.info(f"  {k}: {v}")
        
        ResultExporter.export_metrics(
            retrieval_metrics, 
            f"{config.artifacts_dir}/retrieval_metrics.json"
        )
        
        # 2. END-TO-END RAG (Generation)
        logger.info("\n" + "="*60)
        logger.info("GENERATION EVALUATION (End-to-End RAG)")
        logger.info("="*60)
        
        # Inizializza generator solo per la parte di generazione
        generator = RAGGenerator(config, hf_token)
        pipeline = RAGPipeline(retriever, generator, config)
        
        generation_metrics = evaluator.evaluate_generation(pipeline, samples)
        
        logger.info("\n=== GENERATION METRICS ===")
        for k, v in generation_metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k}: {v:.4f}")
            else:
                logger.info(f"  {k}: {v}")
        
        ResultExporter.export_metrics(
            generation_metrics, 
            f"{config.artifacts_dir}/generation_metrics.json"
        )
        
        # Combined metrics
        all_metrics = {
            "retrieval": retrieval_metrics,
            "generation": generation_metrics
        }
        ResultExporter.export_metrics(
            all_metrics, 
            f"{config.artifacts_dir}/all_metrics.json"
        )
        
        # Export sample predictions
        logger.info("\n" + "="*60)
        logger.info("EXPORTING SAMPLE PREDICTIONS")
        logger.info("="*60)
        
        ResultExporter.export_predictions(
            pipeline,
            samples,
            f"{config.artifacts_dir}/predictions_sample.jsonl",
            n_samples=50
        )
    
    else:
        logger.info("Skipping evaluation (SKIP_EVAL=True)")
    
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*60)


if __name__ == "__main__":
    main()