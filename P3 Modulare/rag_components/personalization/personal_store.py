"""
RAG Components - Personal RAG Store
=====================================
Storage per RAG personale (query-answer pairs validati).
"""

import uuid
import pickle
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import numpy as np
from sentence_transformers import SentenceTransformer

from ..core.interfaces import PersonalStoreInterface


class PersonalRAGStore(PersonalStoreInterface):
    """
    Storage per RAG personale utente.
    
    Features:
    - Salva interazioni validate (thumbs up)
    - Semantic search su interazioni passate
    - Cache per instant retrieval
    - Decay policy (mantiene solo N entry più recenti/rilevanti)
    
    Usage:
        store = PersonalRAGStore(embedder, storage_path="personal_rag")
        
        entry_id = store.add_interaction(
            user_id="user_123",
            query="What is CRO?",
            answer="...",
            confirmed=True
        )
        
        results = store.search(
            user_id="user_123",
            query="Explain CRO",
            top_k=3
        )
    """
    
    def __init__(
        self,
        embedder: SentenceTransformer,
        storage_path: str = "personal_rag_storage",
        max_entries_per_user: int = 200
    ):
        self.embedder = embedder
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)
        self.max_entries_per_user = max_entries_per_user
        
        # In-memory cache
        self._cache: Dict[str, Dict] = {}
    
    # ========================================================================
    # ADD
    # ========================================================================
    
    def add_interaction(
        self,
        user_id: str,
        query: str,
        answer: str,
        confirmed: bool = False,
        **kwargs
    ) -> str:
        """
        Salva interazione.
        
        Args:
            user_id: ID utente
            query: Query originale
            answer: Risposta generata
            confirmed: Se utente ha confermato (thumbs up)
            **kwargs: Metadati extra (strategy, session_id, etc)
        
        Returns:
            entry_id
        """
        
        # Carica user store
        user_store = self._load_user_store(user_id)
        
        # Genera embeddings
        query_emb = self.embedder.encode(
            [f"query: {query}"],
            convert_to_numpy=True
        )[0]
        
        answer_emb = self.embedder.encode(
            [f"passage: {answer}"],
            convert_to_numpy=True
        )[0]
        
        # Crea entry
        entry_id = str(uuid.uuid4())
        
        entry = {
            'entry_id': entry_id,
            'timestamp': datetime.now(),
            'query': query,
            'query_embedding': query_emb,
            'answer': answer,
            'answer_embedding': answer_emb,
            'confirmed': confirmed,
            'metadata': kwargs
        }
        
        # Aggiungi a store
        user_store['entries'].append(entry)
        
        # Aggiungi a validated cache se confermato
        if confirmed:
            user_store['validated_cache'][query.lower().strip()] = entry
        
        # Applica decay policy
        self._apply_decay_policy(user_store)
        
        # Salva
        self._save_user_store(user_id, user_store)
        
        return entry_id
    
    # ========================================================================
    # SEARCH
    # ========================================================================
    
    def search(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
        only_validated: bool = False,
        similarity_threshold: float = 0.7,
        **kwargs
    ) -> List[Dict]:
        """
        Cerca in RAG personale.
        
        Args:
            user_id: ID utente
            query: Query di ricerca
            top_k: Numero risultati
            only_validated: Se True, solo entry confermate
            similarity_threshold: Soglia minima similarità
        
        Returns:
            Lista di entry rilevanti
        """
        
        user_store = self._load_user_store(user_id)
        
        # Check validated cache (exact match)
        if user_store['validated_cache']:
            cache_key = query.lower().strip()
            if cache_key in user_store['validated_cache']:
                return [user_store['validated_cache'][cache_key]]
        
        # Se only_validated e non trovato, return vuoto
        if only_validated:
            return []
        
        # Semantic search
        entries = user_store['entries']
        if not entries:
            return []
        
        # Encode query
        query_emb = self.embedder.encode(
            [f"query: {query}"],
            convert_to_numpy=True
        )
        query_emb = query_emb / np.linalg.norm(query_emb)
        
        # Calcola similarities
        similarities = []
        for entry in entries:
            entry_emb = entry['query_embedding']
            entry_emb_norm = entry_emb / np.linalg.norm(entry_emb)
            
            sim = np.dot(query_emb[0], entry_emb_norm)
            similarities.append((sim, entry))
        
        # Filtra per threshold
        filtered = [
            (sim, entry) for sim, entry in similarities
            if sim >= similarity_threshold
        ]
        
        if not filtered:
            return []
        
        # Ordina e prendi top-k
        filtered.sort(key=lambda x: x[0], reverse=True)
        results = [entry for _, entry in filtered[:top_k]]
        
        return results
    
    # ========================================================================
    # UPDATE
    # ========================================================================
    
    def update_feedback(
        self,
        user_id: str,
        entry_id: str,
        confirmed: bool
    ):
        """Aggiorna feedback su entry esistente"""
        
        user_store = self._load_user_store(user_id)
        
        # Trova entry
        for entry in user_store['entries']:
            if entry['entry_id'] == entry_id:
                entry['confirmed'] = confirmed
                
                # Aggiungi/rimuovi da cache
                query_key = entry['query'].lower().strip()
                
                if confirmed:
                    user_store['validated_cache'][query_key] = entry
                else:
                    if query_key in user_store['validated_cache']:
                        del user_store['validated_cache'][query_key]
                
                break
        
        # Salva
        self._save_user_store(user_id, user_store)
    
    # ========================================================================
    # STORAGE
    # ========================================================================
    
    def _load_user_store(self, user_id: str) -> Dict:
        """Carica store utente"""
        
        # Check cache
        if user_id in self._cache:
            return self._cache[user_id]
        
        # Load from disk
        user_file = self.storage_path / f"{user_id}.pkl"
        
        if user_file.exists():
            try:
                with open(user_file, 'rb') as f:
                    user_store = pickle.load(f)
                self._cache[user_id] = user_store
                return user_store
            except:
                pass
        
        # Create new
        user_store = {
            'user_id': user_id,
            'entries': [],
            'validated_cache': {}
        }
        
        self._cache[user_id] = user_store
        return user_store
    
    def _save_user_store(self, user_id: str, user_store: Dict):
        """Salva store utente"""
        
        user_file = self.storage_path / f"{user_id}.pkl"
        
        with open(user_file, 'wb') as f:
            pickle.dump(user_store, f)
        
        # Update cache
        self._cache[user_id] = user_store
    
    def _apply_decay_policy(self, user_store: Dict):
        """Mantieni solo N entry più recenti/rilevanti"""
        
        entries = user_store['entries']
        
        if len(entries) <= self.max_entries_per_user:
            return
        
        # Ordina per priority: confirmed > recent > none
        def priority_score(entry):
            days_ago = (datetime.now() - entry['timestamp']).days
            recency_score = 1000 - min(days_ago, 999)
            
            return (
                int(entry['confirmed']),
                recency_score
            )
        
        entries.sort(key=priority_score, reverse=True)
        
        # Keep top N
        user_store['entries'] = entries[:self.max_entries_per_user]
        
        # Rebuild validated cache
        valid_ids = {e['entry_id'] for e in user_store['entries']}
        user_store['validated_cache'] = {
            k: v for k, v in user_store['validated_cache'].items()
            if v['entry_id'] in valid_ids
        }