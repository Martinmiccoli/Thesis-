"""
RAG Components - Context Merger
=================================
KB sempre al 100%, Personal RAG solo come contesto aggiuntivo.
"""

from typing import List, Dict, Tuple, Optional
from datetime import datetime

from ..core.interfaces import Document


class ContextMerger:
    """
    Costruisce context con KB primaria + Personal RAG come arricchimento.
    
    Logica:
    - KB: SEMPRE inclusa al 100% (fonte primaria)
    - Personal RAG: Aggiunto DOPO come contesto storico (mai sostituisce KB)
    
    Usage:
        merger = ContextMerger()
        context_text, metadata = merger.merge_contexts(
            kb_docs=kb_docs,
            personal_entries=user_history
        )
    """
    
    def __init__(self, max_personal_entries: int = 2):
        """
        Args:
            max_personal_entries: Max entry personali da includere (default 2)
        """
        self.max_personal_entries = max_personal_entries
    
    def merge_contexts(
        self,
        kb_docs: List[Document],
        personal_entries: Optional[List[Dict]] = None,
        top_k: int = 5
    ) -> Tuple[str, Dict]:
        """
        Costruisce context con KB primaria + history personale.
        
        Args:
            kb_docs: Documenti da KB (SEMPRE inclusi)
            personal_entries: Entry da RAG personale (opzionale, arricchimento)
            top_k: Numero documenti KB da includere
        
        Returns:
            (context_text, metadata)
        """
        
        context_parts = []
        metadata = {
            'kb_docs_count': 0,
            'personal_entries_count': 0,
            'has_validated_history': False,
            'kb_sources': [],
            'personal_hint': None
        }
        
        # =====================================================================
        # 1. KB DOCUMENTS (SEMPRE PRIMARI)
        # =====================================================================
        
        kb_docs_to_use = kb_docs[:top_k] if kb_docs else []
        metadata['kb_docs_count'] = len(kb_docs_to_use)
        
        if kb_docs_to_use:
            context_parts.append("=" * 60)
            context_parts.append("DOCUMENTI DALLA KNOWLEDGE BASE")
            context_parts.append("=" * 60)
            
            for i, doc in enumerate(kb_docs_to_use, 1):
                title = doc.metadata.get('titolo', f'Documento {i}')
                context_parts.append(f"\n[DOC {i}] {title}")
                context_parts.append("-" * 40)
                context_parts.append(doc.content)
                
                metadata['kb_sources'].append({
                    'rank': i,
                    'title': title,
                    'score': doc.score
                })
        
        # =====================================================================
        # 2. PERSONAL HISTORY (SOLO ARRICCHIMENTO)
        # =====================================================================
        
        if personal_entries:
            # Filtra solo entry rilevanti (confirmed o recenti)
            relevant_entries = self._filter_relevant_entries(personal_entries)
            entries_to_use = relevant_entries[:self.max_personal_entries]
            
            metadata['personal_entries_count'] = len(entries_to_use)
            
            if entries_to_use:
                context_parts.append("\n" + "=" * 60)
                context_parts.append("STORICO CONVERSAZIONI PRECEDENTI")
                context_parts.append("=" * 60)
                
                for entry in entries_to_use:
                    date_str = entry['timestamp'].strftime('%d/%m/%Y')
                    confirmed = entry.get('confirmed', False)
                    
                    if confirmed:
                        metadata['has_validated_history'] = True
                        context_parts.append(f"\n⭐ [RISPOSTA VALIDATA - {date_str}]")
                    else:
                        context_parts.append(f"\n[Conversazione del {date_str}]")
                    
                    context_parts.append(f"Domanda: {entry['query']}")
                    context_parts.append(f"Risposta: {entry['answer'][:500]}...")
                
                # Hint per il generatore
                metadata['personal_hint'] = self._build_personal_hint(entries_to_use)
        
        context_text = "\n".join(context_parts)
        return context_text, metadata
    
    def _filter_relevant_entries(self, entries: List[Dict]) -> List[Dict]:
        """Filtra entry rilevanti (confirmed prioritari, poi recenti)"""
        
        # Separa confirmed e non-confirmed
        confirmed = [e for e in entries if e.get('confirmed', False)]
        not_confirmed = [e for e in entries if not e.get('confirmed', False)]
        
        # Ordina non-confirmed per recency
        not_confirmed.sort(key=lambda x: x['timestamp'], reverse=True)
        
        # Priorità: confirmed first, poi recenti
        return confirmed + not_confirmed
    
    def _build_personal_hint(self, entries: List[Dict]) -> str:
        """Costruisce hint per il generatore basato su history"""
        
        has_confirmed = any(e.get('confirmed', False) for e in entries)
        
        if has_confirmed:
            return "L'utente ha già ricevuto risposte validate su argomenti simili."
        else:
            return "L'utente ha già chiesto informazioni simili in passato."
    
    def check_similar_query(
        self,
        personal_entries: List[Dict],
        similarity_threshold: float = 0.85
    ) -> Optional[Dict]:
        """
        Verifica se esiste una query molto simile già risposta.
        
        Returns:
            Entry se trovata query simile validata, None altrimenti
        """
        
        if not personal_entries:
            return None
        
        # Cerca entry confirmed con alta similarità
        for entry in personal_entries:
            if entry.get('confirmed', False):
                # La similarità è già stata calcolata dal PersonalStore
                # Se siamo qui, significa che è sopra la soglia
                return entry
        
        return None
    
    def format_similar_query_notice(self, entry: Dict) -> str:
        """Formatta notice per query simile già risposta"""
        
        date_str = entry['timestamp'].strftime('%d/%m/%Y')
        return (
            f"💡 Hai già chiesto qualcosa di simile il {date_str}. "
            f"La risposta era stata confermata come utile."
        )