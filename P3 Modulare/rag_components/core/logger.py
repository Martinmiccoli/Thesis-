"""
RAG Components - Centralized Logger
=====================================
Sistema logging per tracciare trasformazioni e performance.
"""

import time
import json
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class LogEntry:
    """Singola entry di log"""
    timestamp: datetime
    component: str
    operation: str
    input_data: Any
    output_data: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    duration: Optional[float] = None


class RAGLogger:
    """
    Logger centralizzato per pipeline RAG.
    
    Features:
    - Log trasformazioni query
    - Log retrieval scores
    - Log timing per componente
    - Export JSON per analisi
    
    Usage:
        logger = RAGLogger(enabled=True, verbose=True)
        
        # Log transformation
        logger.log_transformation(
            query="What is CRO?",
            transformed="What is Conversion Rate Optimization?",
            strategy="DISAMBIGUATE"
        )
        
        # Log retrieval
        logger.log_retrieval(
            query="What is CRO?",
            num_docs=5,
            top_score=0.87
        )
        
        # Export
        logger.export_logs("pipeline_logs.json")
    """
    
    def __init__(
        self,
        enabled: bool = True,
        verbose: bool = False,
        log_file: Optional[str] = None
    ):
        self.enabled = enabled
        self.verbose = verbose
        self.log_file = log_file
        
        self.entries: List[LogEntry] = []
        self._start_times: Dict[str, float] = {}
    
    # ========================================================================
    # TIMING
    # ========================================================================
    
    def start_timer(self, operation_id: str):
        """Inizia timer per operazione"""
        if not self.enabled:
            return
        self._start_times[operation_id] = time.time()
    
    def stop_timer(self, operation_id: str) -> float:
        """Ferma timer e restituisce durata"""
        if not self.enabled or operation_id not in self._start_times:
            return 0.0
        
        duration = time.time() - self._start_times[operation_id]
        del self._start_times[operation_id]
        return duration
    
    # ========================================================================
    # LOGGING SPECIFICO
    # ========================================================================
    
    def log_transformation(
        self,
        query: str,
        transformed: str,
        strategy: str,
        **metadata
    ):
        """Log query transformation"""
        if not self.enabled:
            return
        
        entry = LogEntry(
            timestamp=datetime.now(),
            component="transformer",
            operation="transform",
            input_data={'query': query},
            output_data={'transformed': transformed, 'strategy': strategy},
            metadata=metadata
        )
        
        self.entries.append(entry)
        
        if self.verbose:
            print(f"🔄 [{strategy}] {query[:50]}... → {str(transformed)[:50]}...")
    
    def log_retrieval(
        self,
        query: str,
        num_docs: int,
        top_score: float,
        **metadata
    ):
        """Log retrieval results"""
        if not self.enabled:
            return
        
        entry = LogEntry(
            timestamp=datetime.now(),
            component="retriever",
            operation="retrieve",
            input_data={'query': query},
            output_data={'num_docs': num_docs, 'top_score': top_score},
            metadata=metadata
        )
        
        self.entries.append(entry)
        
        if self.verbose:
            print(f"📚 Retrieved {num_docs} docs (top: {top_score:.3f})")
    
    def log_reranking(
        self,
        num_candidates: int,
        num_final: int,
        score_improvement: float,
        **metadata
    ):
        """Log reranking"""
        if not self.enabled:
            return
        
        entry = LogEntry(
            timestamp=datetime.now(),
            component="reranker",
            operation="rerank",
            input_data={'num_candidates': num_candidates},
            output_data={'num_final': num_final, 'score_improvement': score_improvement},
            metadata=metadata
        )
        
        self.entries.append(entry)
        
        if self.verbose:
            print(f"⚖️  Reranked {num_candidates} → {num_final} (Δscore: {score_improvement:+.3f})")
    
    def log_generation(
        self,
        answer_length: int,
        tokens_generated: int,
        duration: float,
        **metadata
    ):
        """Log generation"""
        if not self.enabled:
            return
        
        entry = LogEntry(
            timestamp=datetime.now(),
            component="generator",
            operation="generate",
            input_data={},
            output_data={
                'answer_length': answer_length,
                'tokens_generated': tokens_generated
            },
            metadata=metadata,
            duration=duration
        )
        
        self.entries.append(entry)
        
        if self.verbose:
            print(f"🤖 Generated {tokens_generated} tokens ({duration:.2f}s)")
    
    def log_cache_hit(self, user_id: str, query: str, latency: float):
        """Log cache hit"""
        if not self.enabled:
            return
        
        entry = LogEntry(
            timestamp=datetime.now(),
            component="personal_store",
            operation="cache_hit",
            input_data={'user_id': user_id, 'query': query},
            output_data={'latency': latency},
            metadata={}
        )
        
        self.entries.append(entry)
        
        if self.verbose:
            print(f"⚡ Cache hit for {user_id} ({latency:.3f}s)")
    
    # ========================================================================
    # GENERIC LOG
    # ========================================================================
    
    def log(
        self,
        component: str,
        operation: str,
        input_data: Any = None,
        output_data: Any = None,
        duration: Optional[float] = None,
        **metadata
    ):
        """Generic log method"""
        if not self.enabled:
            return
        
        entry = LogEntry(
            timestamp=datetime.now(),
            component=component,
            operation=operation,
            input_data=input_data,
            output_data=output_data,
            metadata=metadata,
            duration=duration
        )
        
        self.entries.append(entry)
        
        if self.verbose:
            print(f"📝 [{component}:{operation}] {metadata}")
    
    # ========================================================================
    # EXPORT & ANALYSIS
    # ========================================================================
    
    def export_logs(self, output_path: str):
        """Export logs to JSON"""
        if not self.entries:
            print("⚠️  No logs to export")
            return
        
        # Convert to dict
        logs_data = []
        for entry in self.entries:
            logs_data.append({
                'timestamp': entry.timestamp.isoformat(),
                'component': entry.component,
                'operation': entry.operation,
                'input': entry.input_data,
                'output': entry.output_data,
                'metadata': entry.metadata,
                'duration': entry.duration
            })
        
        # Save
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(logs_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Logs exported: {output_path} ({len(logs_data)} entries)")
    
    def get_stats(self) -> Dict[str, Any]:
        """Calcola statistiche aggregate"""
        if not self.entries:
            return {}
        
        stats = {
            'total_entries': len(self.entries),
            'components': {},
            'operations': {},
            'avg_durations': {}
        }
        
        # Count per component
        for entry in self.entries:
            component = entry.component
            stats['components'][component] = stats['components'].get(component, 0) + 1
            
            operation = entry.operation
            stats['operations'][operation] = stats['operations'].get(operation, 0) + 1
            
            # Durations
            if entry.duration:
                key = f"{component}:{operation}"
                if key not in stats['avg_durations']:
                    stats['avg_durations'][key] = []
                stats['avg_durations'][key].append(entry.duration)
        
        # Calcola medie
        for key, durations in stats['avg_durations'].items():
            stats['avg_durations'][key] = sum(durations) / len(durations)
        
        return stats
    
    def print_stats(self):
        """Stampa statistiche"""
        stats = self.get_stats()
        
        if not stats:
            print("📊 No stats available")
            return
        
        print("\n" + "="*60)
        print("📊 LOGGER STATISTICS")
        print("="*60)
        
        print(f"\nTotal entries: {stats['total_entries']}")
        
        print(f"\nComponents:")
        for component, count in stats['components'].items():
            print(f"   {component}: {count}")
        
        print(f"\nOperations:")
        for operation, count in stats['operations'].items():
            print(f"   {operation}: {count}")
        
        if stats['avg_durations']:
            print(f"\nAvg Durations:")
            for key, duration in stats['avg_durations'].items():
                print(f"   {key}: {duration:.3f}s")
        
        print("="*60)
    
    def clear(self):
        """Pulisci tutti i log"""
        self.entries.clear()
        self._start_times.clear()


# ============================================================================
# SINGLETON
# ============================================================================

_global_logger: Optional[RAGLogger] = None


def get_logger(
    enabled: bool = True,
    verbose: bool = False
) -> RAGLogger:
    """
    Get global logger instance (singleton).
    
    Usage:
        from rag_components.core.logger import get_logger
        
        logger = get_logger(enabled=True, verbose=True)
        logger.log_transformation(...)
    """
    global _global_logger
    
    if _global_logger is None:
        _global_logger = RAGLogger(enabled=enabled, verbose=verbose)
    
    return _global_logger


def reset_logger():
    """Reset global logger"""
    global _global_logger
    _global_logger = None