"""
RAG Components - Vector Store
===============================
Astrazioni per vector storage (FAISS, Chroma, etc).
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional
import numpy as np


class VectorStore(ABC):
    """
    Abstract interface per vector store.
    Permette di swappare backend (FAISS, Chroma, Pinecone, etc).
    """
    
    @abstractmethod
    def add(self, embeddings: np.ndarray, metadata: List[Dict]):
        """Aggiungi vettori + metadata"""
        pass
    
    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        **kwargs
    ) -> List[Dict]:
        """
        Cerca vettori simili.
        Returns: Lista di {"index": int, "score": float, "metadata": dict}
        """
        pass
    
    @abstractmethod
    def delete(self, indices: List[int]):
        """Elimina vettori"""
        pass
    
    @abstractmethod
    def save(self, path: str):
        """Salva index su disco"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """Carica index da disco"""
        pass


class FAISSVectorStore(VectorStore):
    """FAISS implementation"""
    
    def __init__(self, dimension: int, use_gpu: bool = False):
        try:
            import faiss
        except ImportError:
            raise ImportError("FAISS not available. Install with: pip install faiss-cpu")
        
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner product
        self.metadata_store: List[Dict] = []
        
        if use_gpu and faiss.get_num_gpus() > 0:
            self.index = faiss.index_cpu_to_all_gpus(self.index)
    
    def add(self, embeddings: np.ndarray, metadata: List[Dict]):
        self.index.add(embeddings)
        self.metadata_store.extend(metadata)
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        **kwargs
    ) -> List[Dict]:
        scores, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0 and idx < len(self.metadata_store):
                results.append({
                    "index": int(idx),
                    "score": float(score),
                    "metadata": self.metadata_store[idx]
                })
        
        return results
    
    def delete(self, indices: List[int]):
        # FAISS doesn't support deletion natively
        # Need to rebuild index
        raise NotImplementedError("FAISS doesn't support deletion")
    
    def save(self, path: str):
        import faiss
        import pickle
        
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}.metadata.pkl", 'wb') as f:
            pickle.dump(self.metadata_store, f)
    
    def load(self, path: str):
        import faiss
        import pickle
        
        self.index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}.metadata.pkl", 'rb') as f:
            self.metadata_store = pickle.load(f)