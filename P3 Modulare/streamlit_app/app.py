"""
RAG Assistant - Streamlit Web App
==================================
Modern UI with User Profiling

Author: Martin Miccoli
Version: 2.2
"""

import streamlit as st
from pathlib import Path

# Import da utils/
from utils.pipeline_manager import PipelineManager
from utils.session_state import SessionState

# Import da root
from sidebar import render_sidebar
from chat import render_chat
from analytics import render_analytics


# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="RAG Assistant Pro",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================================
# LOAD CSS
# ============================================================================

def load_custom_css():
    """Carica CSS personalizzato"""
    css_file = Path(__file__).parent / "styles.css"
    
    if css_file.exists():
        with open(css_file, 'r', encoding='utf-8') as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        # Fallback CSS inline
        st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
            * { font-family: 'Inter', sans-serif !important; }
            .stButton>button {
                background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
                color: white !important;
                border-radius: 0.75rem !important;
                font-weight: 600 !important;
                padding: 0.75rem 1.5rem !important;
                box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25) !important;
            }
            [data-testid="stMetric"] {
                background: white !important;
                padding: 1.5rem !important;
                border-radius: 1rem !important;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05) !important;
            }
        </style>
        """, unsafe_allow_html=True)


# ============================================================================
# HEADER
# ============================================================================

def render_header():
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("""
        <h1 style="font-size: 2rem; font-weight: 800; color: #1e293b;">
            🎓 RAG Assistant Pro
        </h1>
        <p style="color: #64748b; font-size: 0.875rem;">
            Sistema RAG con personalizzazione AI
        </p>
        """, unsafe_allow_html=True)
    
    with col2:
        user_profile = st.session_state.get('user_profile')
        if user_profile and user_profile.is_onboarded:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
                border: 1px solid #c7d2fe;
                border-radius: 0.75rem;
                padding: 0.75rem;
                text-align: center;
            ">
                <div style="font-size: 0.75rem; font-weight: 700; color: #6366f1;">
                    {user_profile.detected_profile}
                </div>
                <div style="font-size: 0.875rem; font-weight: 600; color: #1e293b;">
                    {user_profile.full_name}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ============================================================================
# MAIN
# ============================================================================

def main():
    load_custom_css()
    
    # Initialize
    state = SessionState()
    state.initialize()
    
    # Check onboarding
    user_profile = state.get_user_profile()
    if user_profile and not user_profile.is_onboarded:
        from onboarding import show_onboarding_form
        show_onboarding_form(
            profile_manager=st.session_state.profile_manager,
            user_id=state.get_user_id()
        )
        st.stop()
    
    # Pipeline
    pipeline_manager = PipelineManager()
    
    # Render
    render_sidebar(state, pipeline_manager)
    render_header()
    
    st.markdown("<hr style='margin: 1.5rem 0; border-top: 2px solid #e2e8f0;'>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["💬 Chat", "📊 Analytics"])
    
    with tab1:
        render_chat(state, pipeline_manager)
    
    with tab2:
        render_analytics(state, pipeline_manager)
    
    # Footer
    st.markdown("<hr style='margin: 2rem 0; border-top: 2px solid #e2e8f0;'>", unsafe_allow_html=True)
    stats = state.get_stats()
    user_name = user_profile.full_name if (user_profile and user_profile.is_onboarded) else "Utente"
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Utente", user_name)
    with col2:
        st.metric("Query", stats['total_queries'])
    with col3:
        st.metric("Cache Hit", f"{stats['cache_hit_rate']:.0f}%")


if __name__ == "__main__":
    main()