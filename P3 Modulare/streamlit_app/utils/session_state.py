"""
Session State Manager
=====================
Gestisce lo stato della sessione Streamlit con user profiling.

Version: 2.2
"""

import streamlit as st
import uuid
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

# Add project root to path (not rag_components directly)
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class SessionState:
    """Manager per st.session_state con utility methods"""
    
    def __init__(self):
        """Inizializza session state manager"""
        pass
    
    @staticmethod
    def initialize():
        """Inizializza tutte le variabili di sessione"""
        
        # User & Session
        if 'user_id' not in st.session_state:
            st.session_state.user_id = f"user_{uuid.uuid4().hex[:8]}"
        
        if 'session_id' not in st.session_state:
            st.session_state.session_id = str(uuid.uuid4())
        
        if 'session_start' not in st.session_state:
            st.session_state.session_start = datetime.now()
        
        # Profile Manager - Import da rag_components.personalization
        if 'profile_manager' not in st.session_state:
            from rag_components.personalization.user_profile import UserProfileManager
            st.session_state.profile_manager = UserProfileManager(storage_path="user_profiles")
        
        if 'user_profile' not in st.session_state:
            st.session_state.user_profile = None
        
        # Chat
        if 'messages' not in st.session_state:
            st.session_state.messages = []
        
        if 'feedback' not in st.session_state:
            st.session_state.feedback = {}
        
        # Config
        if 'enable_rag_on_demand' not in st.session_state:
            st.session_state.enable_rag_on_demand = True
        
        if 'enable_hq' not in st.session_state:
            st.session_state.enable_hq = False
        
        # Stats
        if 'total_queries' not in st.session_state:
            st.session_state.total_queries = 0
        
        if 'cache_hits' not in st.session_state:
            st.session_state.cache_hits = 0
        
        if 'total_latency' not in st.session_state:
            st.session_state.total_latency = 0.0
        
        if 'latencies' not in st.session_state:
            st.session_state.latencies = []
        
        # Pipeline state
        if '_pipeline_loaded' not in st.session_state:
            st.session_state._pipeline_loaded = False
    
    @staticmethod
    def get_user_id() -> str:
        """Ottieni user ID"""
        return st.session_state.get('user_id', 'unknown')
    
    @staticmethod
    def get_user_profile():
        """Ottieni user profile"""
        if 'user_profile' not in st.session_state or st.session_state.user_profile is None:
            if 'profile_manager' in st.session_state:
                user_id = SessionState.get_user_id()
                st.session_state.user_profile = st.session_state.profile_manager.get_or_create_profile(user_id)
        return st.session_state.get('user_profile')
    
    @staticmethod
    def refresh_user_profile():
        """Ricarica user profile da disco"""
        if 'profile_manager' in st.session_state:
            user_id = SessionState.get_user_id()
            st.session_state.user_profile = st.session_state.profile_manager.get_or_create_profile(user_id)
        return st.session_state.get('user_profile')
    
    @staticmethod
    def get_session_id() -> str:
        """Ottieni session ID"""
        return st.session_state.get('session_id', 'unknown')
    
    @staticmethod
    def add_message(role: str, content: str, metadata: Optional[Dict] = None):
        """Aggiungi messaggio a chat history"""
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat()
        }
        if metadata:
            message['metadata'] = metadata
        st.session_state.messages.append(message)
    
    @staticmethod
    def get_messages() -> List[Dict]:
        """Ottieni tutti i messaggi"""
        return st.session_state.get('messages', [])
    
    @staticmethod
    def add_feedback(message_idx: int, feedback: bool):
        """Aggiungi feedback per messaggio"""
        st.session_state.feedback[message_idx] = feedback
    
    @staticmethod
    def get_feedback(message_idx: int) -> Optional[bool]:
        """Ottieni feedback per messaggio"""
        return st.session_state.feedback.get(message_idx)
    
    @staticmethod
    def update_stats(latency: float, from_cache: bool = False):
        """Aggiorna statistiche query"""
        st.session_state.total_queries += 1
        st.session_state.total_latency += latency
        st.session_state.latencies.append(latency)
        if from_cache:
            st.session_state.cache_hits += 1
    
    @staticmethod
    def get_stats() -> Dict[str, Any]:
        """Ottieni statistiche complete"""
        total = st.session_state.total_queries
        cache_hits = st.session_state.cache_hits
        total_latency = st.session_state.total_latency
        latencies = st.session_state.latencies
        
        return {
            'total_queries': total,
            'cache_hits': cache_hits,
            'cache_hit_rate': (cache_hits / total * 100) if total > 0 else 0,
            'avg_latency': (total_latency / total) if total > 0 else 0,
            'min_latency': min(latencies) if latencies else 0,
            'max_latency': max(latencies) if latencies else 0,
            'latencies': latencies,
            'session_duration': (datetime.now() - st.session_state.session_start).total_seconds() / 60
        }
    
    @staticmethod
    def reset_chat():
        """Reset solo chat"""
        st.session_state.messages = []
        st.session_state.feedback = {}
        st.session_state.session_id = str(uuid.uuid4())
    
    @staticmethod
    def reset_stats():
        """Reset solo statistiche"""
        st.session_state.total_queries = 0
        st.session_state.cache_hits = 0
        st.session_state.total_latency = 0.0
        st.session_state.latencies = []
    
    @staticmethod
    def reset_all():
        """Reset completo"""
        user_id = st.session_state.user_id
        st.session_state.clear()
        st.session_state.user_id = user_id
        SessionState.initialize()
    
    @staticmethod
    def update_config(enable_rag: bool, enable_hq: bool):
        """Aggiorna configurazione pipeline"""
        st.session_state.enable_rag_on_demand = enable_rag
        st.session_state.enable_hq = enable_hq
        st.session_state._pipeline_loaded = False
    
    @staticmethod
    def mark_pipeline_loaded():
        """Marca pipeline come caricata"""
        st.session_state._pipeline_loaded = True
    
    @staticmethod
    def is_config_changed(enable_rag: bool, enable_hq: bool) -> bool:
        """Check se config è cambiata"""
        current_rag = st.session_state.get('enable_rag_on_demand', True)
        current_hq = st.session_state.get('enable_hq', False)
        return (enable_rag != current_rag) or (enable_hq != current_hq)