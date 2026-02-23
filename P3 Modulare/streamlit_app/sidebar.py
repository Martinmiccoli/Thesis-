"""
Sidebar Component
=================
Sidebar con configurazione utente, pipeline config e statistiche.
"""

import streamlit as st
from utils.session_state import SessionState
from utils.pipeline_manager import PipelineManager


def render_sidebar(state: SessionState, pipeline_manager: PipelineManager):
    """Render sidebar completa"""
    
    with st.sidebar:
        # Header
        st.title("🎓 RAG Assistant")
        st.markdown("---")
        
        # User Configuration
        _render_user_config(state)
        st.markdown("---")
        
        # Pipeline Configuration
        config_changed = _render_pipeline_config(state)
        if config_changed:
            _handle_config_change(state, pipeline_manager)
        st.markdown("---")
        
        # Statistics
        _render_statistics(state)
        st.markdown("---")
        
        # Session Controls
        _render_controls(state)


def _render_user_config(state: SessionState):
    """Render sezione configurazione utente"""
    
    user_profile = state.get_user_profile()
    
    if user_profile and user_profile.is_onboarded:
        # Mostra profilo con expander
        with st.expander("👤 Profilo Utente", expanded=False):
            st.markdown(f"""
            **Nome:** {user_profile.full_name}  
            **Ruolo:** {user_profile.company_role}  
            **Area:** {user_profile.company_function}  
            **Profilo:** {user_profile.detected_profile}
            """)
            
            # Editor profilo (importa da onboarding.py)
            try:
                from onboarding import show_profile_editor_sidebar
                show_profile_editor_sidebar(
                    profile_manager=st.session_state.profile_manager,
                    user_id=state.get_user_id()
                )
            except ImportError:
                st.warning("⚠️ Modulo onboarding non disponibile")
    else:
        st.info("ℹ️ Completa l'onboarding per personalizzare l'esperienza")


def _render_pipeline_config(state: SessionState) -> bool:
    """Render configurazione pipeline - Returns True if config changed"""
    
    with st.expander("⚙️ Configurazione Pipeline", expanded=False):
        st.markdown("**Modalità Pipeline**")
        
        # RAG On-Demand
        enable_rag = st.checkbox(
            "⚡ RAG On-Demand",
            value=st.session_state.get('enable_rag_on_demand', True),
            help="Abilita cache semantica e personalizzazione",
            key="config_rag"
        )
        
        # Hypothetical Questions
        enable_hq = st.checkbox(
            "🔮 Hypothetical Questions",
            value=st.session_state.get('enable_hq', False),
            help="Genera domande ipotetiche per retrieval avanzato",
            key="config_hq"
        )
        
        # Check if changed
        config_changed = state.is_config_changed(enable_rag, enable_hq)
        
        if config_changed:
            if st.button("💾 Applica Modifiche", width='stretch'):
                state.update_config(enable_rag, enable_hq)
                return True
        
        return False


def _handle_config_change(state: SessionState, pipeline_manager: PipelineManager):
    """Gestisci cambio configurazione"""
    
    with st.spinner("🔄 Ricaricamento pipeline..."):
        try:
            # Reload pipeline
            pipeline_manager.reload_pipeline(
                enable_rag_on_demand=st.session_state.enable_rag_on_demand,
                enable_hq=st.session_state.enable_hq
            )
            
            state.mark_pipeline_loaded()
            st.success("✅ Pipeline aggiornata!")
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Errore ricaricamento: {str(e)}")


def _render_statistics(state: SessionState):
    """Render statistiche sessione"""
    
    with st.expander("📊 Statistiche Sessione", expanded=False):
        stats = state.get_stats()
        
        # Metrics in colonne
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label="Query",
                value=stats['total_queries']
            )
            st.metric(
                label="Cache Hit",
                value=f"{stats['cache_hit_rate']:.0f}%"
            )
        
        with col2:
            st.metric(
                label="Latenza",
                value=f"{stats['avg_latency']:.2f}s"
            )
            st.metric(
                label="Durata",
                value=f"{stats['session_duration']:.1f}m"
            )


def _render_controls(state: SessionState):
    """Render controlli sessione"""
    
    with st.expander("🔧 Controlli", expanded=False):
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Reset Chat", width='stretch'):
                state.reset_chat()
                st.success("✅ Chat resettata")
                st.rerun()
        
        with col2:
            if st.button("📊 Reset Stats", width='stretch'):
                state.reset_stats()
                st.success("✅ Stats resettate")
                st.rerun()
        
        # Reset completo
        if st.button("🔄 Reset Completo", width='stretch', type="primary"):
            if st.session_state.get('confirm_reset', False):
                state.reset_all()
                st.success("✅ Reset completo")
                st.session_state.confirm_reset = False
                st.rerun()
            else:
                st.session_state.confirm_reset = True
                st.warning("⚠️ Premi di nuovo per confermare")