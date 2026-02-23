"""
RAG Components - Base Retriever
=================================
Implementazione base di RetrieverInterface.
"""

import json
from typing import List, Dict, Union, Optional
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

from ..core.interfaces import RetrieverInterface, Document

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class BaseRetriever(RetrieverInterface):
    """
    Retriever base con embedding similarity.
    
    Features:
    - Embedding-based search
    - FAISS support (optional)
    - E5 prefix support
    - Batch retrieval
    
    Usage:
        retriever = BaseRetriever(embedder)
        retriever.index_documents(docs)
        results = retriever.retrieve("What is CRO?", top_k=5)
    """
    
    def __init__(
        self,
        embedder: SentenceTransformer,
        use_faiss: bool = True,
        normalize_embeddings: bool = True,
        use_e5_prefix: bool = True
    ):
        self.embedder = embedder
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.normalize_embeddings = normalize_embeddings
        self.use_e5_prefix = use_e5_prefix
        
        # Storage
        self.documents: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        
        if self.use_faiss and not FAISS_AVAILABLE:
            print("⚠️ FAISS not available, using numpy fallback")
    
    # ========================================================================
    # INDEXING
    # ========================================================================
    
    def index_documents(self, documents: List[Dict], **kwargs):
        """
        Indicizza documenti.
        
        Args:
            documents: Lista di dict con 'content', 'text', o 'contenuto'
        """
        
        print(f"📚 Indicizzazione {len(documents)} documenti...")
        
        self.documents = documents
        
        # Estrai contenuti - supporta content, text, contenuto
        contents = []
        for doc in documents:
            content = doc.get('content') or doc.get('text') or doc.get('contenuto') or ''
            
            # E5 prefix per passages
            if self.use_e5_prefix:
                content = f"passage: {content}"
            
            contents.append(content)
        
        # Generate embeddings
        print("   🔄 Generazione embeddings...")
        self.embeddings = self.embedder.encode(
            contents,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=32
        )
        
        # Normalize
        if self.normalize_embeddings:
            self.embeddings = self.embeddings / np.linalg.norm(
                self.embeddings, axis=1, keepdims=True
            )
        
        # FAISS index
        if self.use_faiss:
            print("   🚀 Creazione FAISS index...")
            d = self.embeddings.shape[1]
            
            if self.normalize_embeddings:
                self.faiss_index = faiss.IndexFlatIP(d)  # Inner product
            else:
                self.faiss_index = faiss.IndexFlatL2(d)  # L2 distance
            
            self.faiss_index.add(self.embeddings)
            print(f"   ✓ FAISS index pronto ({self.faiss_index.ntotal} vectors)")
        else:
            print("   ✓ Numpy index pronto")
        
        print(f"✅ Indicizzazione completata")
    
    def load_and_index(self, path: str, **kwargs):
        """Carica documenti da file JSONL e indicizza"""
        print(f"📂 Caricamento documenti da: {path}")
        
        documents = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    documents.append(json.loads(line))
        
        print(f"   ✓ {len(documents)} documenti caricati")
        
        self.index_documents(documents, **kwargs)

    def load_and_index_markdown(self, path: str, **kwargs):
        """Carica documenti da Markdown strutturato e indicizza"""
        import re
        print(f"📂 Caricamento Markdown: {path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        documents = []
        
        chunk_pattern = re.compile(
            r'### Chunk \d+ \| `([a-f0-9]+)`\s*\n'
            r'(.*?)'
            r'\*\*Contenuto:\*\*\s*\n\n> (.*?)(?=\n---|\n### Chunk|\Z)',
            re.DOTALL
        )
        
        doc_pattern = re.compile(r'## Documento: (.+?)\n\*\*Modulo:\*\* (\d+)')
        doc_matches = list(doc_pattern.finditer(content))
        
        for chunk_match in chunk_pattern.finditer(content):
            chunk_id = chunk_match.group(1)
            metadata_block = chunk_match.group(2)
            chunk_content = chunk_match.group(3).strip()
            
            chunk_pos = chunk_match.start()
            current_doc, current_modulo = None, None
            for dm in doc_matches:
                if dm.start() < chunk_pos:
                    current_doc = dm.group(1)
                    current_modulo = dm.group(2)
            
            doc = {
                'content': chunk_content,
                'chunk_id': chunk_id,
                'documento': current_doc,
                'modulo': int(current_modulo) if current_modulo else None
            }
            
            # Estrai metadati opzionali
            for field, pattern in [
                ('speaker', r'\*\*Speaker:\*\* (.+)'),
                ('tipo', r'\*\*Tipo:\*\* (.+)'),
            ]:
                match = re.search(pattern, metadata_block)
                if match:
                    doc[field] = match.group(1).strip()
            
            for field, pattern in [
                ('topics', r'\*\*Topics:\*\* (.+)'),
                ('paesi', r'\*\*Paesi:\*\* (.+)'),
                ('keywords', r'\*\*Keywords:\*\* (.+)'),
            ]:
                match = re.search(pattern, metadata_block)
                if match:
                    doc[field] = [x.strip() for x in match.group(1).split(',')]
            
            documents.append(doc)
        
        print(f"   ✓ {len(documents)} chunks estratti")
        self.index_documents(documents, **kwargs)

    def load_and_index_auto(self, path: str, **kwargs):
        """Auto-detect formato e indicizza"""
        if path.endswith('.md'):
            self.load_and_index_markdown(path, **kwargs)
        else:
            self.load_and_index(path, **kwargs)
    
    # ========================================================================
    # RETRIEVAL
    # ========================================================================
    
    def retrieve(
        self,
        query: Union[str, List[str]],
        top_k: int = 5,
        **kwargs
    ) -> List[Document]:
        """
        Recupera documenti rilevanti.
        
        Args:
            query: Query singola o lista di query
            top_k: Numero di documenti da restituire
        
        Returns:
            Lista di Document ordinata per score
        """
        
        if not self.documents or self.embeddings is None:
            return []
        
        # Normalizza input
        queries = [query] if isinstance(query, str) else query
        
        all_docs = []
        seen_indices = set()
        
        for q in queries:
            # E5 prefix per query
            if self.use_e5_prefix:
                q = f"query: {q}"
            
            # Encode query
            query_emb = self.embedder.encode(
                [q],
                convert_to_numpy=True
            )
            
            # Normalize
            if self.normalize_embeddings:
                query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
            
            # Search
            if self.faiss_index:
                scores, indices = self.faiss_index.search(query_emb, top_k * 2)
                scores, indices = scores[0], indices[0]
            else:
                # Numpy fallback
                if self.normalize_embeddings:
                    similarities = np.dot(self.embeddings, query_emb.T).flatten()
                else:
                    similarities = -np.linalg.norm(
                        self.embeddings - query_emb, axis=1
                    )
                
                indices = np.argsort(similarities)[::-1][:top_k * 2]
                scores = similarities[indices]
            
            # Aggiungi risultati (evita duplicati)
            for idx, score in zip(indices, scores):
                if idx >= 0 and idx < len(self.documents) and idx not in seen_indices:
                    doc_data = self.documents[idx].copy()
                    
                    # Crea Document - supporta content, text, contenuto
                    content = doc_data.get('content') or doc_data.get('text') or doc_data.get('contenuto') or ''
                    
                    doc = Document(
                        content=content,
                        score=float(score),
                        metadata={
                            k: v for k, v in doc_data.items()
                            if k not in ['content', 'text', 'contenuto']
                        }
                    )
                    
                    all_docs.append(doc)
                    seen_indices.add(idx)
        
        # Ordina per score e limita
        all_docs.sort(key=lambda x: x.score, reverse=True)
        return all_docs[:top_k * len(queries)]