"""
Hypothetical Questions Retriever
==================================
Retriever avanzato che genera domande ipotetiche per ogni documento
e matcha le query sulle domande invece che direttamente sui documenti.

Questo migliora la semantic alignment tra query e documenti.

Author: Martin Miccoli (refactored)
Date: 2025
Version: 2.0
"""

import json
import torch
import gc
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Union
from tqdm.auto import tqdm

import numpy as np
from sentence_transformers import SentenceTransformer

from ..core.interfaces import Document, RetrieverInterface


class HypotheticalQuestionsRetriever(RetrieverInterface):
    """
    Retriever basato su Hypothetical Questions.
    
    Workflow:
    1. Per ogni documento, genera N domande ipotetiche (usando LLM)
    2. Indicizza le domande (non i documenti direttamente)
    3. Durante retrieval, matcha query → domande → documenti
    
    Vantaggi:
    - Migliore semantic alignment (query e domande sono linguisticamente simili)
    - Più robusto a variazioni di formulazione
    - Cattura intent implicito nelle domande
    
    Usage:
        retriever = HypotheticalQuestionsRetriever(
            question_generator_model=qwen_model,
            question_generator_tokenizer=qwen_tokenizer,
            embedder=embedder,
            num_questions_per_doc=3,
            cache_path="hq_cache.jsonl"
        )
        
        retriever.index_documents("kb_chunked.jsonl")
        docs = retriever.retrieve("Cos'è il CRO?", top_k=5)
    """
    
    def __init__(
        self,
        question_generator_model,
        question_generator_tokenizer,
        embedder: SentenceTransformer,
        num_questions_per_doc: int = 3,
        question_temperature: float = 0.7,
        question_max_tokens: int = 150,
        cache_path: Optional[str] = None
    ):
        """
        Inizializza Hypothetical Questions Retriever.
        
        Args:
            question_generator_model: LLM per generare domande (es. Qwen)
            question_generator_tokenizer: Tokenizer del LLM
            embedder: SentenceTransformer per embeddings
            num_questions_per_doc: Numero di domande da generare per documento
            question_temperature: Temperature per generation (0.7 = creativo)
            question_max_tokens: Max token per domande generate
            cache_path: Path per salvare/caricare cache domande
        """
        
        self.question_generator_model = question_generator_model
        self.question_generator_tokenizer = question_generator_tokenizer
        
        # ====================================================================
        # FIX: Assicura che tokenizer abbia pad_token corretto
        # ====================================================================
        if self.question_generator_tokenizer.pad_token is None:
            self.question_generator_tokenizer.pad_token = self.question_generator_tokenizer.eos_token
        
        # Per generative models con pad_token == eos_token, usa left padding
        if (self.question_generator_tokenizer.pad_token_id == 
            self.question_generator_tokenizer.eos_token_id):
            self.question_generator_tokenizer.padding_side = 'left'
        
        self.embedder = embedder
        self.num_questions_per_doc = num_questions_per_doc
        self.question_temperature = question_temperature
        self.question_max_tokens = question_max_tokens
        self.cache_path = cache_path
        
        # Storage
        self.questions_data = []      # Lista di {question, doc_idx, doc_content}
        self.question_embeddings = None  # Numpy array di embeddings
        self.documents = []           # Documenti originali
    
    # ========================================================================
    # INDEX DOCUMENTS
    # ========================================================================
    
    def index_documents(self, documents: Union[str, List[Union[Dict, Document]]]):
        """
        Indicizza documenti generando domande ipotetiche.
        
        Args:
            documents: Può essere:
                - str: Path a file JSONL
                - List[Dict]: Lista di dizionari con 'content'
                - List[Document]: Lista di oggetti Document
        """
        
        # ====================================================================
        # STEP 1: Normalizza input a List[Dict]
        # ====================================================================
        
        if isinstance(documents, (str, Path)):
            # È un path
            print(f"📂 Caricamento documenti da: {documents}")
            with open(documents, 'r', encoding='utf-8') as f:
                normalized_docs = [json.loads(line) for line in f]
            print(f"   ✓ {len(normalized_docs)} documenti caricati")
        
        elif isinstance(documents, list):
            # È una lista, normalizza ogni elemento
            normalized_docs = []
            
            for doc in documents:
                if hasattr(doc, 'content'):
                    # È un oggetto Document (da rag_components)
                    normalized_docs.append({
                        'content': doc.content,
                        'metadata': doc.metadata if hasattr(doc, 'metadata') else {}
                    })
                elif isinstance(doc, dict):
                    # È già un dict, usa direttamente
                    normalized_docs.append(doc)
                else:
                    raise ValueError(
                        f"Formato documento non supportato: {type(doc)}. "
                        f"Atteso: Document object o dict con 'content'"
                    )
            
            print(f"   ✓ {len(normalized_docs)} documenti normalizzati")
        
        else:
            raise ValueError(
                f"Input non valido: {type(documents)}. "
                f"Atteso: str (path), List[Dict] o List[Document]"
            )
        
        # Store documents
        self.documents = normalized_docs
        
        # ====================================================================
        # STEP 2: Genera o carica domande
        # ====================================================================
        
        print(f"📚 Hypothetical Questions Indexing: {len(normalized_docs)} documenti")
        
        questions_data = self._generate_or_load_questions(normalized_docs)
        
        # ====================================================================
        # STEP 3: Build index
        # ====================================================================
        
        self._build_index(questions_data)
        
        print(f"✅ HQ Indexing completato: {len(self.questions_data)} domande indicizzate")
    
    # ========================================================================
    # QUESTION GENERATION
    # ========================================================================
    
    def _generate_or_load_questions(self, documents: List[Dict]) -> List[Dict]:
        """
        Genera domande o carica da cache se disponibile.
        
        Returns:
            Lista di {doc_idx, doc_title, doc_content, questions}
        """
        
        # Check cache
        if self.cache_path and Path(self.cache_path).exists():
            try:
                print(f"📂 Caricamento cache: {self.cache_path}")
                with open(self.cache_path, 'r', encoding='utf-8') as f:
                    cached_data = json.load(f)
                
                # Validate cache (check content hash)
                cached_hash = cached_data.get('content_hash')
                current_hash = self._compute_content_hash(documents)
                
                if cached_hash == current_hash:
                    print(f"   ✓ Cache valida (hash match)")
                    questions_data = cached_data['questions']
                    
                    # Stats
                    total_questions = sum(len(d['questions']) for d in questions_data)
                    avg_per_doc = total_questions / len(questions_data) if questions_data else 0
                    print(f"   ✓ {total_questions} domande caricate da cache (avg {avg_per_doc:.1f} per doc)")
                    
                    return questions_data
                else:
                    print(f"   ⚠️ Cache invalidata (content changed), rigenero...")
            except Exception as e:
                print(f"   ⚠️ Errore caricamento cache: {e}, rigenero...")
        
        # Generate questions
        print(f"   🔄 Generazione domande ipotetiche...")
        questions_data = []
        
        for idx, doc in enumerate(tqdm(documents, desc="Generating questions")):
            questions = self._generate_questions_for_document(doc)
            
            questions_data.append({
                'doc_idx': idx,
                'doc_title': doc.get('titolo', doc.get('title', f'Doc_{idx}')),
                'doc_content': doc.get('content', doc.get('text', '')),
                'questions': questions
            })
        
        # Stats
        total_questions = sum(len(d['questions']) for d in questions_data)
        avg_per_doc = total_questions / len(questions_data) if questions_data else 0
        print(f"   ✓ {total_questions} domande generate (avg {avg_per_doc:.1f} per doc)")
        
        # Save cache
        if self.cache_path:
            cache_data = {
                'content_hash': self._compute_content_hash(documents),
                'config': {
                    'num_questions_per_doc': self.num_questions_per_doc,
                    'temperature': self.question_temperature
                },
                'questions': questions_data
            }
            
            try:
                with open(self.cache_path, 'w', encoding='utf-8') as f:
                    json.dump(cache_data, f, ensure_ascii=False, indent=2)
                print(f"   💾 Cache salvata: {self.cache_path}")
            except Exception as e:
                print(f"   ⚠️ Errore salvataggio cache: {e}")
        
        return questions_data
    
    def _generate_questions_for_document(self, document: Dict) -> List[str]:
        """
        Genera domande ipotetiche per un singolo documento usando LLM.
        
        Args:
            document: Dizionario con 'content' e opzionalmente 'metadata'
        
        Returns:
            Lista di domande generate
        """
        
        # Estrai contenuto
        content = document.get('content', document.get('text', ''))
        if not content:
            return []
        
        # Troncamento per evitare context troppo lunghi
        content = content[:3000]
        
        # Build prompt
        system_prompt = f"""Sei un esperto nella creazione di domande per sistemi di ricerca.

Dato un documento, genera esattamente {self.num_questions_per_doc} domande IN ITALIANO che questo documento può rispondere.

REGOLE:
1. Le domande devono essere specifiche e pertinenti al contenuto
2. Usa terminologia presente nel documento
3. Varia il tipo (cosa, come, quali, perché)
4. Le domande devono essere auto-contenute (comprensibili senza contesto)

FORMATO OUTPUT:
1. [prima domanda]
2. [seconda domanda]
3. [terza domanda]

Genera SOLO le domande numerate, nient'altro."""

        user_prompt = f"DOCUMENTO:\n{content}\n\nDOMANDE:"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Tokenize
        input_ids = self.question_generator_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.question_generator_model.device)
        
        # ====================================================================
        # FIX: Crea attention_mask esplicita per evitare warning
        # ====================================================================
        attention_mask = torch.ones_like(input_ids)
        
        # Generate
        with torch.no_grad():
            outputs = self.question_generator_model.generate(
                input_ids,
                attention_mask=attention_mask,  # ← CRITICAL FIX
                max_new_tokens=self.question_max_tokens,
                temperature=self.question_temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.question_generator_tokenizer.eos_token_id,
                eos_token_id=self.question_generator_tokenizer.eos_token_id
            )
        
        # Decode
        response = outputs[0][input_ids.shape[-1]:]
        generated_text = self.question_generator_tokenizer.decode(
            response,
            skip_special_tokens=True
        ).strip()
        
        # Parse questions
        questions = self._parse_questions(generated_text)
        
        return questions
    
    def _parse_questions(self, text: str) -> List[str]:
        """
        Estrae domande dal testo generato dall'LLM.
        
        Args:
            text: Testo generato (es. "1. Domanda? 2. Altra domanda?")
        
        Returns:
            Lista di domande pulite
        """
        
        questions = []
        
        for line in text.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            
            # Rimuovi numerazione iniziale (es. "1. " o "- ")
            if line[0].isdigit() and '.' in line[:3]:
                line = line.split('.', 1)[1].strip()
            
            if line.startswith('-'):
                line = line[1:].strip()
            
            # Aggiungi ? se manca
            if len(line) > 10:
                if not line.endswith('?'):
                    line += '?'
                questions.append(line)
        
        # Limita al numero richiesto
        return questions[:self.num_questions_per_doc]
    
    def _compute_content_hash(self, documents: List[Dict]) -> str:
        """
        Calcola hash del contenuto documenti per cache validation.
        
        Args:
            documents: Lista di dict con 'content'
        
        Returns:
            MD5 hash del contenuto (primi 100 char per doc)
        """
        
        # Estrai primi 100 char da ogni documento
        content_samples = []
        for doc in documents:
            # Gestisci sia 'content' che 'text'
            content = doc.get('content', doc.get('text', ''))
            content_samples.append(content[:100])
        
        # Crea hash stabile (sorted per consistenza)
        content_str = json.dumps(content_samples, sort_keys=True)
        return hashlib.md5(content_str.encode()).hexdigest()
    
    # ========================================================================
    # BUILD INDEX
    # ========================================================================
    
    def _build_index(self, questions_data: List[Dict]):
        """
        Costruisce index delle domande con embeddings.
        
        Args:
            questions_data: Output da _generate_or_load_questions
        """
        
        # Flatten questions
        self.questions_data = []
        for doc_data in questions_data:
            for question in doc_data['questions']:
                self.questions_data.append({
                    'question': question,
                    'doc_idx': doc_data['doc_idx'],
                    'doc_title': doc_data['doc_title'],
                    'doc_content': doc_data['doc_content']
                })
        
        if not self.questions_data:
            print("   ⚠️ Nessuna domanda generata!")
            return
        
        # Generate embeddings con E5 prefix
        print(f"   📄 Generazione embeddings...")
        questions_text = ["query: " + q['question'] for q in self.questions_data]
        
        self.question_embeddings = self.embedder.encode(
            questions_text,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=32
        )
        
        # Normalize
        self.question_embeddings = self.question_embeddings / np.linalg.norm(
            self.question_embeddings,
            axis=1,
            keepdims=True
        )
        
        print(f"   ✓ Numpy index pronto")
    
    # ========================================================================
    # RETRIEVE
    # ========================================================================
    
    def retrieve(self, query: Union[str, List[str]], top_k: int = 5) -> List[Document]:
        """
        Recupera documenti matchando query → domande → documenti.
        
        Args:
            query: Query singola o lista di query
            top_k: Numero documenti da restituire
        
        Returns:
            Lista di Document objects ordinati per rilevanza
        """
        
        if not self.questions_data or self.question_embeddings is None:
            return []
        
        # Normalizza input
        queries = [query] if isinstance(query, str) else query
        
        all_results = []
        seen_doc_indices = set()
        
        for q in queries:
            # Encode query con E5 prefix
            query_emb = self.embedder.encode(
                ["query: " + q],
                convert_to_numpy=True
            )
            query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
            
            # Cosine similarity
            similarities = np.dot(self.question_embeddings, query_emb.T).flatten()
            
            # Top-K questions (prendiamo più candidati del necessario)
            top_indices = np.argsort(similarities)[::-1][:top_k * 3]
            
            # Map questions → documents (dedup by doc_idx)
            for idx in top_indices:
                if idx >= len(self.questions_data):
                    continue
                
                qd = self.questions_data[idx]
                doc_idx = qd['doc_idx']
                
                if doc_idx not in seen_doc_indices:
                    # Create Document object
                    doc = Document(
                        content=qd['doc_content'],
                        score=float(similarities[idx]),
                        metadata={
                            'titolo': qd['doc_title'],
                            'doc_idx': doc_idx,
                            'matched_question': qd['question'],  # Info extra per debug
                            'source': 'hypothetical_questions'
                        }
                    )
                    
                    all_results.append(doc)
                    seen_doc_indices.add(doc_idx)
                
                # Stop se abbiamo abbastanza documenti
                if len(all_results) >= top_k:
                    break
        
        # Sort by score e limita
        all_results.sort(key=lambda x: x.score, reverse=True)
        return all_results[:top_k]
    
    # ========================================================================
    # UTILITY
    # ========================================================================
    
    def cleanup(self):
        """Rilascia risorse"""
        del self.question_embeddings
        self.questions_data = []
        gc.collect()
        torch.cuda.empty_cache()


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def create_hypothetical_questions_retriever(
    question_generator_model,
    question_generator_tokenizer,
    embedder: SentenceTransformer,
    num_questions_per_doc: int = 3,
    cache_path: str = "hq_cache.jsonl"
) -> HypotheticalQuestionsRetriever:
    """
    Factory function per creare HQ Retriever.
    
    Args:
        question_generator_model: LLM per generare domande (es. Qwen)
        question_generator_tokenizer: Tokenizer del LLM
        embedder: SentenceTransformer per embeddings
        num_questions_per_doc: Domande per documento (default: 3)
        cache_path: Path cache domande
    
    Returns:
        HypotheticalQuestionsRetriever configurato
    """
    
    return HypotheticalQuestionsRetriever(
        question_generator_model=question_generator_model,
        question_generator_tokenizer=question_generator_tokenizer,
        embedder=embedder,
        num_questions_per_doc=num_questions_per_doc,
        cache_path=cache_path
    )