"""
RAG Components - Response Tracker
==================================
Modulo per il tracking completo dei metadati delle risposte della pipeline RAG.
Tiene traccia dei chunk di riferimento, score, e dell'intero flusso di elaborazione.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from datetime import datetime
from enum import Enum
import json
import hashlib


class PipelineStage(Enum):
    """Fasi della pipeline RAG"""
    CACHE_CHECK = "cache_check"
    QUERY_TRANSFORMATION = "query_transformation"
    RETRIEVAL = "retrieval"
    RERANKING = "reranking"
    CONTEXT_BUILDING = "context_building"
    PROMPT_BUILDING = "prompt_building"
    GENERATION = "generation"
    PERSONAL_STORE = "personal_store"


@dataclass
class ChunkReference:
    """
    Riferimento a un singolo chunk utilizzato per la generazione.
    
    Attributes:
        chunk_id: Identificativo univoco del chunk
        content: Contenuto testuale del chunk
        score: Score di rilevanza (similarity score)
        rank: Posizione nel ranking dopo retrieval/reranking
        source: Fonte del chunk ('kb' o 'personal_rag')
        metadata: Metadati aggiuntivi del chunk (titolo, modulo, speaker, etc.)
    """
    chunk_id: str
    content: str
    score: float
    rank: int
    source: str = "kb"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_document(cls, doc, rank: int, source: str = "kb") -> "ChunkReference":
        """Crea ChunkReference da un Document object"""
        chunk_id = doc.metadata.get('chunk_id', cls._generate_chunk_id(doc.content))
        return cls(
            chunk_id=chunk_id,
            content=doc.content,
            score=doc.score,
            rank=rank,
            source=source,
            metadata=doc.metadata
        )
    
    @staticmethod
    def _generate_chunk_id(content: str) -> str:
        """Genera ID univoco basato sul contenuto"""
        return hashlib.md5(content.encode()).hexdigest()[:12]


@dataclass
class StageMetadata:
    """
    Metadati di una singola fase della pipeline.
    
    Attributes:
        stage: Nome della fase
        duration_ms: Durata in millisecondi
        input_data: Dati in input alla fase
        output_data: Dati in output dalla fase
        metadata: Metadati aggiuntivi specifici della fase
    """
    stage: PipelineStage
    duration_ms: float
    input_data: Optional[Dict[str, Any]] = None
    output_data: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            "stage": self.stage.value,
            "duration_ms": self.duration_ms,
            "metadata": self.metadata
        }
        if self.input_data:
            result["input_data"] = self.input_data
        if self.output_data:
            result["output_data"] = self.output_data
        return result


@dataclass
class ResponseMetadata:
    """
    Metadati completi di una risposta della pipeline RAG.
    
    Questa classe raccoglie tutte le informazioni relative a come
    la pipeline ha generato una risposta, inclusi i chunk di riferimento.
    
    Attributes:
        response_id: ID univoco della risposta
        timestamp: Timestamp di generazione
        original_query: Query originale dell'utente
        transformed_query: Query dopo transformation
        strategy_used: Strategia di transformation utilizzata
        chunks_used: Lista dei chunk utilizzati per la generazione
        chunks_retrieved: Lista di tutti i chunk recuperati (pre-reranking)
        answer: Risposta generata
        from_cache: Se la risposta proviene dalla cache
        total_latency_ms: Latenza totale in millisecondi
        stages: Metadati delle singole fasi della pipeline
        user_id: ID utente (se disponibile)
        session_id: ID sessione (se disponibile)
        extra: Metadati aggiuntivi
    """
    response_id: str
    timestamp: datetime
    original_query: str
    transformed_query: str
    strategy_used: str
    chunks_used: List[ChunkReference]
    answer: str
    from_cache: bool = False
    total_latency_ms: float = 0.0
    chunks_retrieved: List[ChunkReference] = field(default_factory=list)
    stages: List[StageMetadata] = field(default_factory=list)
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    entry_id: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Converte in dizionario serializzabile"""
        return {
            "response_id": self.response_id,
            "timestamp": self.timestamp.isoformat(),
            "original_query": self.original_query,
            "transformed_query": self.transformed_query,
            "strategy_used": self.strategy_used,
            "chunks_used": [c.to_dict() for c in self.chunks_used],
            "chunks_retrieved": [c.to_dict() for c in self.chunks_retrieved],
            "answer": self.answer,
            "from_cache": self.from_cache,
            "total_latency_ms": self.total_latency_ms,
            "stages": [s.to_dict() for s in self.stages],
            "user_id": self.user_id,
            "session_id": self.session_id,
            "entry_id": self.entry_id,
            "extra": self.extra
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Serializza in JSON"""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResponseMetadata":
        """Deserializza da dizionario"""
        return cls(
            response_id=data["response_id"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            original_query=data["original_query"],
            transformed_query=data["transformed_query"],
            strategy_used=data["strategy_used"],
            chunks_used=[ChunkReference(**c) for c in data["chunks_used"]],
            chunks_retrieved=[ChunkReference(**c) for c in data.get("chunks_retrieved", [])],
            answer=data["answer"],
            from_cache=data.get("from_cache", False),
            total_latency_ms=data.get("total_latency_ms", 0.0),
            stages=[StageMetadata(
                stage=PipelineStage(s["stage"]),
                duration_ms=s["duration_ms"],
                input_data=s.get("input_data"),
                output_data=s.get("output_data"),
                metadata=s.get("metadata", {})
            ) for s in data.get("stages", [])],
            user_id=data.get("user_id"),
            session_id=data.get("session_id"),
            entry_id=data.get("entry_id"),
            extra=data.get("extra", {})
        )
    
    def get_top_chunks(self, n: int = 3) -> List[ChunkReference]:
        """Restituisce i top-n chunk per score"""
        return sorted(self.chunks_used, key=lambda x: x.score, reverse=True)[:n]
    
    def get_chunks_by_source(self, source: str) -> List[ChunkReference]:
        """Filtra chunk per fonte"""
        return [c for c in self.chunks_used if c.source == source]
    
    def get_stage_duration(self, stage: PipelineStage) -> Optional[float]:
        """Restituisce la durata di una specifica fase"""
        for s in self.stages:
            if s.stage == stage:
                return s.duration_ms
        return None
    
    def summary(self) -> str:
        """Restituisce un summary testuale dei metadati"""
        lines = [
            f"Response ID: {self.response_id}",
            f"Timestamp: {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Query: {self.original_query[:50]}{'...' if len(self.original_query) > 50 else ''}",
            f"Strategy: {self.strategy_used}",
            f"From Cache: {self.from_cache}",
            f"Latency: {self.total_latency_ms:.2f}ms",
            f"Chunks Used: {len(self.chunks_used)}",
            "",
            "Top Chunks:"
        ]
        
        for i, chunk in enumerate(self.get_top_chunks(3), 1):
            title = chunk.metadata.get('titolo', chunk.metadata.get('documento', 'N/A'))
            lines.append(f"  {i}. [{chunk.score:.4f}] {title[:40]}")
        
        return "\n".join(lines)


class ResponseTracker:
    """
    Tracker per raccogliere metadati durante l'esecuzione della pipeline.
    
    Usage:
        tracker = ResponseTracker(query="What is CRO?", user_id="user123")
        
        # Durante la pipeline
        tracker.start_stage(PipelineStage.RETRIEVAL)
        docs = retriever.retrieve(query)
        tracker.end_stage(output_data={"num_docs": len(docs)})
        tracker.set_retrieved_chunks(docs)
        
        # Dopo reranking
        tracker.set_used_chunks(reranked_docs)
        
        # Fine
        tracker.set_answer(answer)
        metadata = tracker.finalize()
    """
    
    def __init__(
        self,
        query: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None
    ):
        self.query = query
        self.user_id = user_id
        self.session_id = session_id
        
        self._start_time = datetime.now()
        self._stage_start: Optional[datetime] = None
        self._current_stage: Optional[PipelineStage] = None
        
        self._response_id = self._generate_response_id()
        self._transformed_query: str = query
        self._strategy: str = "NONE"
        self._chunks_retrieved: List[ChunkReference] = []
        self._chunks_used: List[ChunkReference] = []
        self._answer: str = ""
        self._from_cache: bool = False
        self._entry_id: Optional[str] = None
        self._stages: List[StageMetadata] = []
        self._extra: Dict[str, Any] = {}
    
    def _generate_response_id(self) -> str:
        """Genera ID univoco per la risposta"""
        content = f"{self.query}{self._start_time.isoformat()}{self.user_id or ''}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def start_stage(
        self,
        stage: PipelineStage,
        input_data: Optional[Dict[str, Any]] = None
    ):
        """Inizia il tracking di una fase"""
        self._current_stage = stage
        self._stage_start = datetime.now()
        self._stage_input = input_data
    
    def end_stage(
        self,
        output_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Termina il tracking della fase corrente"""
        if self._current_stage is None or self._stage_start is None:
            return
        
        duration_ms = (datetime.now() - self._stage_start).total_seconds() * 1000
        
        self._stages.append(StageMetadata(
            stage=self._current_stage,
            duration_ms=duration_ms,
            input_data=self._stage_input,
            output_data=output_data,
            metadata=metadata or {}
        ))
        
        self._current_stage = None
        self._stage_start = None
        self._stage_input = None
    
    def set_transformed_query(self, query: str, strategy: str):
        """Imposta la query trasformata e la strategia"""
        self._transformed_query = query
        self._strategy = strategy
    
    def set_retrieved_chunks(self, documents: List, source: str = "kb"):
        """
        Imposta i chunk recuperati dal retrieval (pre-reranking).
        
        Args:
            documents: Lista di Document objects
            source: Fonte dei documenti ('kb' o 'personal_rag')
        """
        self._chunks_retrieved = [
            ChunkReference.from_document(doc, rank=i+1, source=source)
            for i, doc in enumerate(documents)
        ]
    
    def set_used_chunks(self, documents: List, source: str = "kb"):
        """
        Imposta i chunk effettivamente usati per la generazione (post-reranking).
        
        Args:
            documents: Lista di Document objects
            source: Fonte dei documenti ('kb' o 'personal_rag')
        """
        self._chunks_used = [
            ChunkReference.from_document(doc, rank=i+1, source=source)
            for i, doc in enumerate(documents)
        ]
    
    def add_personal_chunks(self, entries: List[Dict]):
        """Aggiunge chunk da Personal RAG"""
        for i, entry in enumerate(entries):
            chunk = ChunkReference(
                chunk_id=entry.get('entry_id', f'personal_{i}'),
                content=f"Q: {entry['query']}\nA: {entry['answer']}",
                score=entry.get('similarity', 0.0),
                rank=len(self._chunks_used) + i + 1,
                source="personal_rag",
                metadata={
                    'timestamp': entry.get('timestamp', '').isoformat() if hasattr(entry.get('timestamp', ''), 'isoformat') else str(entry.get('timestamp', '')),
                    'confirmed': entry.get('confirmed', False),
                    'strategy': entry.get('metadata', {}).get('strategy', 'UNKNOWN')
                }
            )
            self._chunks_used.append(chunk)
    
    def set_answer(self, answer: str):
        """Imposta la risposta generata"""
        self._answer = answer
    
    def set_from_cache(self, from_cache: bool, entry_id: Optional[str] = None):
        """Imposta se la risposta proviene dalla cache"""
        self._from_cache = from_cache
        self._entry_id = entry_id
    
    def set_entry_id(self, entry_id: str):
        """Imposta l'entry_id del personal store"""
        self._entry_id = entry_id
    
    def add_extra(self, key: str, value: Any):
        """Aggiunge metadati extra"""
        self._extra[key] = value
    
    def finalize(self) -> ResponseMetadata:
        """
        Finalizza il tracking e restituisce i metadati completi.
        
        Returns:
            ResponseMetadata con tutti i dati raccolti
        """
        total_latency = (datetime.now() - self._start_time).total_seconds() * 1000
        
        return ResponseMetadata(
            response_id=self._response_id,
            timestamp=self._start_time,
            original_query=self.query,
            transformed_query=self._transformed_query,
            strategy_used=self._strategy,
            chunks_used=self._chunks_used,
            chunks_retrieved=self._chunks_retrieved,
            answer=self._answer,
            from_cache=self._from_cache,
            total_latency_ms=total_latency,
            stages=self._stages,
            user_id=self.user_id,
            session_id=self.session_id,
            entry_id=self._entry_id,
            extra=self._extra
        )


class ResponseMetadataStore:
    """
    Storage persistente per i metadati delle risposte.
    
    Usage:
        store = ResponseMetadataStore("responses.jsonl")
        store.save(metadata)
        
        # Carica tutte le risposte
        all_responses = store.load_all()
        
        # Cerca per query
        results = store.search_by_query("CRO")
    """
    
    def __init__(self, filepath: str):
        self.filepath = filepath
    
    def save(self, metadata: ResponseMetadata):
        """Salva metadati su file (append)"""
        with open(self.filepath, 'a', encoding='utf-8') as f:
            f.write(metadata.to_json(indent=None) + '\n')
    
    def load_all(self) -> List[ResponseMetadata]:
        """Carica tutti i metadati dal file"""
        responses = []
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        responses.append(ResponseMetadata.from_dict(data))
        except FileNotFoundError:
            pass
        return responses
    
    def search_by_query(self, query_substring: str) -> List[ResponseMetadata]:
        """Cerca risposte per query"""
        all_responses = self.load_all()
        return [
            r for r in all_responses
            if query_substring.lower() in r.original_query.lower()
        ]
    
    def search_by_user(self, user_id: str) -> List[ResponseMetadata]:
        """Cerca risposte per utente"""
        all_responses = self.load_all()
        return [r for r in all_responses if r.user_id == user_id]
    
    def get_by_id(self, response_id: str) -> Optional[ResponseMetadata]:
        """Cerca risposta per ID"""
        for r in self.load_all():
            if r.response_id == response_id:
                return r
        return None
    
    def get_chunk_usage_stats(self) -> Dict[str, Any]:
        """Calcola statistiche sull'uso dei chunk"""
        all_responses = self.load_all()
        
        chunk_usage = {}
        for r in all_responses:
            for chunk in r.chunks_used:
                cid = chunk.chunk_id
                if cid not in chunk_usage:
                    chunk_usage[cid] = {
                        'count': 0,
                        'avg_score': 0,
                        'metadata': chunk.metadata,
                        'content_preview': chunk.content[:100]
                    }
                chunk_usage[cid]['count'] += 1
                # Running average
                n = chunk_usage[cid]['count']
                chunk_usage[cid]['avg_score'] = (
                    (chunk_usage[cid]['avg_score'] * (n-1) + chunk.score) / n
                )
        
        return {
            'total_responses': len(all_responses),
            'unique_chunks_used': len(chunk_usage),
            'most_used_chunks': sorted(
                chunk_usage.items(),
                key=lambda x: x[1]['count'],
                reverse=True
            )[:10]
        }