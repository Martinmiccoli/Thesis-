"""
Chat Interface Component
=========================
Modern chat interface with styled messages and metadata cards.
CON CHUNKS TIMESTAMPS DISPLAY.

Compatible with existing PipelineManager.
"""

import streamlit as st
import time
from typing import Dict, Any
from utils.session_state import SessionState
from utils.pipeline_manager import PipelineManager


# ============================================================================
# CHAT INTERFACE
# ============================================================================

def render_chat(state: SessionState, pipeline_manager: PipelineManager):
    """
    Render interfaccia chat moderna.
    
    Args:
        state: SessionState instance
        pipeline_manager: PipelineManager instance
    """
    
    # Header con info pipeline
    _render_chat_header(state, pipeline_manager)
    
    # Divider
    st.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)
    
    # Chat messages container
    _render_messages(state, pipeline_manager)
    
    # Chat input
    _render_chat_input(state, pipeline_manager)


# ============================================================================
# CHAT HEADER
# ============================================================================

def _render_chat_header(state: SessionState, pipeline_manager: PipelineManager):
    """Render header chat con info pipeline attiva"""
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Info pipeline attiva
        rag_enabled = st.session_state.get('enable_rag_on_demand', True)
        hq_enabled = st.session_state.get('enable_hq', False)
        
        if rag_enabled and hq_enabled:
            pipeline_name = "RAG On-Demand + HQ"
            pipeline_color = "#a855f7"
            pipeline_icon = "rocket"
        elif rag_enabled:
            pipeline_name = "RAG On-Demand"
            pipeline_color = "#4f46e5"
            pipeline_icon = "zap"
        else:
            pipeline_name = "Standard Pipeline"
            pipeline_color = "#64748b"
            pipeline_icon = "clipboard"
        
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 2px solid {pipeline_color}20;
            border-left: 4px solid {pipeline_color};
            border-radius: 1rem;
            padding: 1rem 1.5rem;
            display: flex;
            align-items: center;
            gap: 1rem;
        ">
            <div style="font-size: 2rem;">{'🚀' if pipeline_icon == 'rocket' else '⚡' if pipeline_icon == 'zap' else '📋'}</div>
            <div>
                <div style="font-size: 0.875rem; font-weight: 700; color: {pipeline_color};">
                    PIPELINE ATTIVA
                </div>
                <div style="font-size: 1.125rem; font-weight: 800; color: #1e293b; margin-top: 0.25rem;">
                    {pipeline_name}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Quick action: Clear chat
        if st.button("🗑️ Nuova Chat", key="new_chat_btn", use_container_width=True, type="secondary"):
            state.reset_chat()
            st.rerun()


# ============================================================================
# MESSAGES RENDERING
# ============================================================================

def _render_messages(state: SessionState, pipeline_manager: PipelineManager):
    """Render chat messages con styling custom"""
    
    messages = state.get_messages()
    
    if not messages:
        # Empty state
        st.markdown("""
        <div style="
            text-align: center;
            padding: 4rem 2rem;
            opacity: 0.5;
        ">
            <div style="font-size: 4rem; margin-bottom: 1rem;">💬</div>
            <div style="font-size: 1.25rem; font-weight: 700; color: #64748b;">
                Inizia una conversazione
            </div>
            <div style="font-size: 0.875rem; color: #94a3b8; margin-top: 0.5rem;">
                Chiedi informazioni sui documenti della knowledge base
            </div>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # Render messages
    for idx, message in enumerate(messages):
        role = message['role']
        content = message['content']
        metadata = message.get('metadata', {})
        
        with st.chat_message(role):
            # Message content
            st.markdown(content)
            
            # Metadata se presente (solo per assistant)
            if role == "assistant" and metadata:
                _render_message_metadata(metadata, idx, state, pipeline_manager)


def _render_message_metadata(metadata: Dict[str, Any], message_idx: int, state: SessionState, pipeline_manager: PipelineManager):
    """Render metadata card per messaggio assistant"""
    
    with st.expander("📊 Dettagli Risposta", expanded=False):
        
        col1, col2, col3 = st.columns(3)
        
        # Strategy (token)
        strategy = metadata.get('token', metadata.get('strategy', 'N/A'))
        with col1:
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background: #f1f5f9; border-radius: 0.5rem;">
                <div style="font-size: 0.75rem; color: #64748b; font-weight: 600;">STRATEGIA</div>
                <div style="font-size: 1rem; color: #1e293b; font-weight: 700; margin-top: 0.25rem;">{strategy}</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Latency
        latency = metadata.get('latency', 0.0)
        with col2:
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background: #f1f5f9; border-radius: 0.5rem;">
                <div style="font-size: 0.75rem; color: #64748b; font-weight: 600;">LATENZA</div>
                <div style="font-size: 1rem; color: #1e293b; font-weight: 700; margin-top: 0.25rem;">{latency:.2f}s</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Cache hit
        from_cache = metadata.get('from_cache', False)
        cache_color = "#10b981" if from_cache else "#94a3b8"
        cache_text = "SI" if from_cache else "NO"
        with col3:
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background: #f1f5f9; border-radius: 0.5rem;">
                <div style="font-size: 0.75rem; color: #64748b; font-weight: 600;">DA CACHE</div>
                <div style="font-size: 1rem; color: {cache_color}; font-weight: 700; margin-top: 0.25rem;">{cache_text}</div>
            </div>
            """, unsafe_allow_html=True)
        
        # ============ CHUNKS TIMESTAMPS ============
        chunks_timestamps = metadata.get('chunks_timestamps', [])
        if chunks_timestamps:
            st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
            
            # Formatta come Python list
            chunks_str = "QUERY_CHUNKS = [\n"
            for ts in chunks_timestamps:
                chunks_str += f'    {{"start": {ts["start"]}, "end": {ts["end"]}}},\n'
            chunks_str += "]"
            
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
                border: 1px solid #f59e0b;
                border-radius: 0.75rem;
                padding: 1rem;
            ">
                <div style="font-size: 0.75rem; font-weight: 700; color: #b45309; text-transform: uppercase;">
                    ⏱️ CHUNKS UTILIZZATI (secondi)
                </div>
                <pre style="margin-top: 0.5rem; font-size: 0.8rem; color: #1e293b; background: #fffbeb; padding: 0.5rem; border-radius: 0.5rem; overflow-x: auto;">{chunks_str}</pre>
            </div>
            """, unsafe_allow_html=True)
        
        # Profile info se disponibile
        user_profile = st.session_state.get('user_profile')
        if user_profile and user_profile.is_onboarded:
            st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
            
            profile_name = user_profile.detected_profile
            user_name = user_profile.full_name
            user_role = user_profile.company_role
            
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
                border: 1px solid #c7d2fe;
                border-radius: 0.75rem;
                padding: 1rem;
            ">
                <div style="font-size: 0.75rem; font-weight: 700; color: #6366f1; text-transform: uppercase;">
                    ✨ Personalizzazione Applicata
                </div>
                <div style="margin-top: 0.5rem; font-size: 0.875rem; color: #1e293b;">
                    <strong>{user_name}</strong> • {user_role} • Profilo: <strong>{profile_name}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Feedback buttons
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        
        feedback_col1, feedback_col2, feedback_col3 = st.columns([1, 1, 3])
        
        with feedback_col1:
            if st.button("👍 Utile", key=f"thumbs_up_{message_idx}", use_container_width=True):
                state.add_feedback(message_idx, True)
                
                # Update personal store if available
                entry_id = metadata.get('entry_id')
                if entry_id:
                    user_id = state.get_user_id()
                    try:
                        pipeline = pipeline_manager.get_pipeline(
                            st.session_state.get('enable_rag_on_demand', True),
                            st.session_state.get('enable_hq', False)
                        )
                        if hasattr(pipeline, 'personal_store') and pipeline.personal_store:
                            pipeline.personal_store.update_feedback(user_id, entry_id, True)
                    except:
                        pass
                
                st.success("Grazie per il feedback!")
                st.rerun()
        
        with feedback_col2:
            if st.button("👎 Non utile", key=f"thumbs_down_{message_idx}", use_container_width=True):
                state.add_feedback(message_idx, False)
                st.warning("Grazie per il feedback!")
                st.rerun()


# ============================================================================
# CHAT INPUT
# ============================================================================

def _render_chat_input(state: SessionState, pipeline_manager: PipelineManager):
    """Render chat input con form moderno"""
    
    # Spacer
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # Input container
    query = st.chat_input(
        "💬 Scrivi la tua domanda...",
        key="chat_input"
    )
    
    if query:
        _process_query(query, state, pipeline_manager)


def _process_query(query: str, state: SessionState, pipeline_manager: PipelineManager):
    """Processa query utente e genera risposta"""
    
    # Add user message
    state.add_message("user", query)
    
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(query)
    
    # Get user info
    user_id = state.get_user_id()
    session_id = state.get_session_id()
    user_profile = state.get_user_profile()
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Sto pensando..."):
            
            try:
                # Get pipeline
                pipeline = pipeline_manager.get_pipeline(
                    enable_rag_on_demand=st.session_state.get('enable_rag_on_demand', True),
                    enable_hq=st.session_state.get('enable_hq', False)
                )
                
                # Query using generate_answer (NOT query)
                start_time = time.time()
                
                result = pipeline.generate_answer(
                    query=query,
                    user_id=user_id,
                    session_id=session_id,
                    return_details=True
                )
                
                # Extract response
                answer = result.get('answer', 'Mi dispiace, non ho trovato una risposta.')
                strategy = result.get('token', 'UNKNOWN')
                from_cache = result.get('from_cache', False)
                latency = result.get('total_time', time.time() - start_time)
                entry_id = result.get('entry_id')
                chunks_timestamps = result.get('chunks_timestamps', [])
                
                # Display answer
                st.markdown(answer)
                
                # Add to messages with metadata
                metadata = {
                    'token': strategy,
                    'strategy': strategy,
                    'latency': latency,
                    'from_cache': from_cache,
                    'entry_id': entry_id,
                    'chunks_timestamps': chunks_timestamps
                }
                
                state.add_message("assistant", answer, metadata=metadata)
                
                # Update stats
                state.update_stats(latency=latency, from_cache=from_cache)
                
                # Update profile interaction
                if user_profile:
                    try:
                        st.session_state.profile_manager.update_profile_with_interaction(
                            user_id=user_id,
                            query=query,
                            answer=answer,
                            feedback=None
                        )
                    except:
                        pass
                
            except Exception as e:
                error_msg = f"❌ Errore durante l'elaborazione: {str(e)}"
                st.error(error_msg)
                state.add_message("assistant", error_msg)
    
    # Rerun to update UI
    st.rerun()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def render_smart_suggestion():
    """Render SmartPath-style suggestion card"""
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #0f172a 0%, #312e81 100%);
        color: white;
        border-radius: 1.5rem;
        padding: 2rem;
        margin: 2rem 0;
        box-shadow: 0 12px 32px rgba(79, 70, 229, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.1);
    ">
        <div style="
            background: rgba(168, 85, 247, 0.2);
            border: 1px solid rgba(168, 85, 247, 0.5);
            color: #e9d5ff;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            display: inline-block;
            margin-bottom: 1rem;
        ">
            ✨ SMARTPATH AI
        </div>
        <h3 style="font-size: 1.5rem; font-weight: 700; margin: 1rem 0; color: white;">
            Suggerimento Intelligente
        </h3>
        <p style="color: #cbd5e1; line-height: 1.6; margin: 0;">
            Il sistema ha rilevato che potresti ottenere risposte piu accurate 
            abilitando la modalita "RAG On-Demand + HQ" nelle impostazioni della sidebar.
        </p>
    </div>
    """, unsafe_allow_html=True)