"""
RAG Components - Model Manager
================================
Gestione centralizzata ma lazy dei modelli.
"""

import torch
import gc
from typing import Optional, Dict, Any
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizer
)
from sentence_transformers import SentenceTransformer

from .config import ModelConfig


class ModelManager:
    """
    Gestisce caricamento lazy dei modelli.
    
    Features:
    - Lazy loading (modelli caricati solo se richiesti)
    - Singleton per modelli condivisi
    - Memory management
    
    Usage:
        manager = ModelManager(config)
        qwen = manager.get_query_model()  # Carica solo se necessario
        embedder = manager.get_embedder()
    """
    
    def __init__(self, config: ModelConfig, verbose: bool = True):
        self.config = config
        self._verbose = verbose
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Cache models (lazy loaded)
        self._query_model = None
        self._query_tokenizer = None
        self._generation_model = None
        self._generation_tokenizer = None
        self._embedder = None
        
        self._loaded_models: Dict[str, bool] = {}
    
    # ========================================================================
    # QUERY MODEL (Qwen/Mistral/etc)
    # ========================================================================
    
    def get_query_model(self) -> PreTrainedModel:
        """Carica modello per query processing (lazy)"""
        if self._query_model is None:
            print(f"🧠 Caricamento Query Model: {self.config.query_model_id}")
            
            self._query_tokenizer = AutoTokenizer.from_pretrained(
                self.config.query_model_id,
                trust_remote_code=True
            )
            
            self._query_model = AutoModelForCausalLM.from_pretrained(
                self.config.query_model_id,
                device_map=self.config.device_map,
                trust_remote_code=True,
                torch_dtype=torch.float16
            )
            self._query_model.eval()
            self._loaded_models['query'] = True
            print(f"   ✓ Query Model caricato su {self.device}")
        
        return self._query_model
    
    def get_query_tokenizer(self) -> PreTrainedTokenizer:
        """Restituisce tokenizer query model"""
        if self._query_tokenizer is None:
            self.get_query_model()  # Carica insieme
        return self._query_tokenizer
    
    # ========================================================================
    # GENERATION MODEL (Llama/Mistral/etc)
    # ========================================================================
    
    def get_generation_model(self) -> PreTrainedModel:
        """Carica modello per generation (lazy)"""
        if self._generation_model is None:
            print(f"🦙 Caricamento Generation Model: {self.config.generation_model_id}")
            
            self._generation_tokenizer = AutoTokenizer.from_pretrained(
                self.config.generation_model_id,
                trust_remote_code=True
            )
            self._generation_tokenizer.pad_token = self._generation_tokenizer.eos_token
            
            self._generation_model = AutoModelForCausalLM.from_pretrained(
                self.config.generation_model_id,
                device_map=self.config.device_map,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            self._generation_model.eval()
            self._loaded_models['generation'] = True
            print(f"   ✓ Generation Model caricato su {self.device}")
        
        return self._generation_model
    
    def get_generation_tokenizer(self) -> PreTrainedTokenizer:
        """Restituisce tokenizer generation model"""
        if self._generation_tokenizer is None:
            self.get_generation_model()  # Carica insieme
        return self._generation_tokenizer
    
    # ========================================================================
    # EMBEDDER
    # ========================================================================
    
    def get_embedder(self) -> SentenceTransformer:
        """Carica embedder (lazy)"""
        if self._embedder is None:
            print(f"📡 Caricamento Embedder: {self.config.embedding_model_id}")
            self._embedder = SentenceTransformer(self.config.embedding_model_id)
            self._embedder.to(self.device)
            self._loaded_models['embedder'] = True
            print(f"   ✓ Embedder caricato su {self.device}")
        
        return self._embedder
    
    # ========================================================================
    # UTILITIES
    # ========================================================================
    
    def get_loaded_models(self) -> Dict[str, bool]:
        """Restituisce modelli caricati"""
        return self._loaded_models.copy()
    
    def cleanup(self):
        """Rilascia risorse"""
        if self._verbose:
            print("🧹 Cleanup modelli...")
        
        # CRITICAL: Usa hasattr per safety (anche se ora li inizializziamo sempre)
        if hasattr(self, '_query_model') and self._query_model is not None:
            del self._query_model
            self._query_model = None
        
        if hasattr(self, '_query_tokenizer') and self._query_tokenizer is not None:
            del self._query_tokenizer
            self._query_tokenizer = None
        
        if hasattr(self, '_generation_model') and self._generation_model is not None:
            del self._generation_model
            self._generation_model = None
        
        if hasattr(self, '_generation_tokenizer') and self._generation_tokenizer is not None:
            del self._generation_tokenizer
            self._generation_tokenizer = None
        
        if hasattr(self, '_embedder') and self._embedder is not None:
            del self._embedder
            self._embedder = None
        
        # Force garbage collection
        import gc
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def __del__(self):
        """
        Destructor sicuro.
        
        CRITICAL: Deve gestire il caso in cui __init__ non è completato.
        """
        try:
            # Check che cleanup esista (potrebbe non esistere se __init__ è fallito)
            if hasattr(self, 'cleanup'):
                # Temporarily disable verbose per evitare spam durante __del__
                original_verbose = getattr(self, '_verbose', False)
                if hasattr(self, '_verbose'):
                    self._verbose = False
                
                self.cleanup()
                
                if hasattr(self, '_verbose'):
                    self._verbose = original_verbose
        except Exception:
            # CRITICAL: Mai sollevare eccezioni da __del__
            pass