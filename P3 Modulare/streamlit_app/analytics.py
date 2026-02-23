"""
Analytics Dashboard Component
==============================
Modern analytics interface with charts and metrics.

Inspired by: EduTech mockup design
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List
from utils.session_state import SessionState
from utils.pipeline_manager import PipelineManager


# ============================================================================
# ANALYTICS DASHBOARD
# ============================================================================

def render_analytics(state: SessionState, pipeline_manager: PipelineManager):
    """
    Render dashboard analytics moderna.
    
    Args:
        state: SessionState instance
        pipeline_manager: PipelineManager instance
    """
    
    # Header
    st.markdown("""
    <div style="margin-bottom: 2rem;">
        <h2 style="font-size: 1.75rem; font-weight: 800; color: #1e293b; margin: 0;">
            📊 Analytics Dashboard
        </h2>
        <p style="color: #64748b; margin-top: 0.5rem; font-size: 0.875rem;">
            Monitora performance e utilizzo del sistema RAG
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Get stats
    stats = state.get_stats()
    
    # Metrics cards row
    _render_metrics_cards(stats)
    
    # Divider
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # Charts row
    col1, col2 = st.columns([2, 1])
    
    with col1:
        _render_latency_chart(state)
    
    with col2:
        _render_cache_performance_chart(stats)
    
    # Divider
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # User profile analytics
    _render_user_profile_analytics(state)
    
    # Divider
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # Conversation history
    _render_conversation_history(state)


# ============================================================================
# METRICS CARDS
# ============================================================================

def _render_metrics_cards(stats: Dict):
    """Render metrics cards con stile custom"""
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Total Queries
    with col1:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid #e2e8f0;
            border-radius: 1rem;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            transition: transform 0.2s;
        " onmouseover="this.style.transform='translateY(-4px)'" onmouseout="this.style.transform='translateY(0)'">
            <div style="font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.05em;">
                Query Totali
            </div>
            <div style="font-size: 2rem; font-weight: 800; color: #1e293b; margin-top: 0.5rem;">
                {stats['total_queries']}
            </div>
            <div style="font-size: 0.75rem; color: #64748b; margin-top: 0.5rem;">
                📝 Domande elaborate
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Cache Hit Rate
    cache_rate = stats['cache_hit_rate']
    cache_color = "#10b981" if cache_rate > 50 else "#f59e0b" if cache_rate > 20 else "#ef4444"
    
    with col2:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid #e2e8f0;
            border-radius: 1rem;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            transition: transform 0.2s;
        " onmouseover="this.style.transform='translateY(-4px)'" onmouseout="this.style.transform='translateY(0)'">
            <div style="font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.05em;">
                Cache Hit Rate
            </div>
            <div style="font-size: 2rem; font-weight: 800; color: {cache_color}; margin-top: 0.5rem;">
                {cache_rate:.0f}%
            </div>
            <div style="font-size: 0.75rem; color: #64748b; margin-top: 0.5rem;">
                ⚡ Risposte da cache
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Avg Latency
    avg_latency = stats['avg_latency']
    latency_color = "#10b981" if avg_latency < 2.0 else "#f59e0b" if avg_latency < 5.0 else "#ef4444"
    
    with col3:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid #e2e8f0;
            border-radius: 1rem;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            transition: transform 0.2s;
        " onmouseover="this.style.transform='translateY(-4px)'" onmouseout="this.style.transform='translateY(0)'">
            <div style="font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.05em;">
                Latenza Media
            </div>
            <div style="font-size: 2rem; font-weight: 800; color: {latency_color}; margin-top: 0.5rem;">
                {avg_latency:.2f}s
            </div>
            <div style="font-size: 0.75rem; color: #64748b; margin-top: 0.5rem;">
                ⏱️ Tempo risposta
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Session Duration
    session_duration = stats['session_duration']
    
    with col4:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid #e2e8f0;
            border-radius: 1rem;
            padding: 1.5rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
            transition: transform 0.2s;
        " onmouseover="this.style.transform='translateY(-4px)'" onmouseout="this.style.transform='translateY(0)'">
            <div style="font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.05em;">
                Durata Sessione
            </div>
            <div style="font-size: 2rem; font-weight: 800; color: #4f46e5; margin-top: 0.5rem;">
                {session_duration:.1f}
            </div>
            <div style="font-size: 0.75rem; color: #64748b; margin-top: 0.5rem;">
                ⏰ Minuti attivi
            </div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================================
# LATENCY CHART
# ============================================================================

def _render_latency_chart(state: SessionState):
    """Render grafico latency nel tempo"""
    
    st.markdown("""
    <div style="
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 1rem;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    ">
        <h3 style="font-size: 1.125rem; font-weight: 700; color: #1e293b; margin: 0 0 1rem 0;">
            ⏱️ Latency nel Tempo
        </h3>
    """, unsafe_allow_html=True)
    
    latencies = state.get_stats()['latencies'] if state.get_stats()['total_queries'] > 0 else []
    
    if latencies:
        # Create figure
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            y=latencies,
            mode='lines+markers',
            name='Latency',
            line=dict(color='#4f46e5', width=3),
            marker=dict(size=8, color='#4f46e5'),
            fill='tozeroy',
            fillcolor='rgba(79, 70, 229, 0.1)'
        ))
        
        # Layout
        fig.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=20, b=20),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(
                title="Query #",
                showgrid=True,
                gridcolor='#f1f5f9'
            ),
            yaxis=dict(
                title="Secondi",
                showgrid=True,
                gridcolor='#f1f5f9'
            ),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, width='stretch')
    else:
        st.info("📊 Nessun dato disponibile. Fai alcune query per vedere le statistiche.")
    
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================================
# CACHE PERFORMANCE CHART
# ============================================================================

def _render_cache_performance_chart(stats: Dict):
    """Render grafico performance cache (radar/donut)"""
    
    st.markdown("""
    <div style="
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 1rem;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        height: 100%;
    ">
        <h3 style="font-size: 1.125rem; font-weight: 700; color: #1e293b; margin: 0 0 1rem 0;">
            🎯 Performance Overview
        </h3>
    """, unsafe_allow_html=True)
    
    if stats['total_queries'] > 0:
        # Donut chart per cache hits
        cache_hits = stats['cache_hits']
        cache_misses = stats['total_queries'] - cache_hits
        
        fig = go.Figure(data=[go.Pie(
            labels=['Cache Hit', 'Cache Miss'],
            values=[cache_hits, cache_misses],
            hole=0.6,
            marker=dict(colors=['#10b981', '#e2e8f0']),
            textinfo='label+percent',
            textfont=dict(size=12, color='#1e293b')
        )])
        
        fig.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=20, b=20),
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.1,
                xanchor="center",
                x=0.5
            ),
            paper_bgcolor='rgba(0,0,0,0)',
        )
        
        st.plotly_chart(fig, width='stretch')
    else:
        st.info("📊 Nessun dato disponibile.")
    
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================================
# USER PROFILE ANALYTICS
# ============================================================================

def _render_user_profile_analytics(state: SessionState):
    """Render analytics profilo utente"""
    
    user_profile = state.get_user_profile()
    
    if not user_profile or not user_profile.is_onboarded:
        return
    
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #0f172a 0%, #312e81 100%);
        border-radius: 1.5rem;
        padding: 2rem;
        box-shadow: 0 12px 32px rgba(79, 70, 229, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: white;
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
            👤 PROFILO UTENTE
        </div>
        <h3 style="font-size: 1.5rem; font-weight: 700; margin: 1rem 0; color: white;">
            Statistiche di Utilizzo Personale
        </h3>
    """, unsafe_allow_html=True)
    
    # User stats in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: rgba(255,255,255,0.1); border-radius: 0.75rem; backdrop-filter: blur(10px);">
            <div style="font-size: 0.75rem; color: #cbd5e1; font-weight: 600;">QUERY TOTALI</div>
            <div style="font-size: 2rem; color: white; font-weight: 800; margin-top: 0.5rem;">{user_profile.total_queries}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        satisfaction = user_profile.satisfaction_rate * 100
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: rgba(255,255,255,0.1); border-radius: 0.75rem; backdrop-filter: blur(10px);">
            <div style="font-size: 0.75rem; color: #cbd5e1; font-weight: 600;">SODDISFAZIONE</div>
            <div style="font-size: 2rem; color: white; font-weight: 800; margin-top: 0.5rem;">{satisfaction:.0f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_len = user_profile.avg_response_length
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem; background: rgba(255,255,255,0.1); border-radius: 0.75rem; backdrop-filter: blur(10px);">
            <div style="font-size: 0.75rem; color: #cbd5e1; font-weight: 600;">PAROLE/RISPOSTA</div>
            <div style="font-size: 2rem; color: white; font-weight: 800; margin-top: 0.5rem;">{avg_len}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================================
# CONVERSATION HISTORY
# ============================================================================

def _render_conversation_history(state: SessionState):
    """Render tabella conversazioni recenti"""
    
    messages = state.get_messages()
    
    if not messages:
        return
    
    st.markdown("""
    <div style="
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 1rem;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    ">
        <h3 style="font-size: 1.125rem; font-weight: 700; color: #1e293b; margin: 0 0 1rem 0;">
            💬 Cronologia Conversazioni
        </h3>
    """, unsafe_allow_html=True)
    
    # Build table data
    conversation_data = []
    
    for idx, msg in enumerate(messages):
        if msg['role'] == 'user':
            # Find corresponding assistant response
            if idx + 1 < len(messages) and messages[idx + 1]['role'] == 'assistant':
                assistant_msg = messages[idx + 1]
                metadata = assistant_msg.get('metadata', {})
                
                conversation_data.append({
                    'Query': msg['content'][:100] + '...' if len(msg['content']) > 100 else msg['content'],
                    'Strategia': metadata.get('strategy', 'N/A'),
                    'Latency': f"{metadata.get('latency', 0):.2f}s",
                    'Cache': '✅' if metadata.get('from_cache', False) else '❌'
                })
    
    if conversation_data:
        import pandas as pd
        df = pd.DataFrame(conversation_data)
        st.dataframe(
            df,
            width='stretch',
            hide_index=True
        )
    else:
        st.info("Nessuna conversazione disponibile")
    
    st.markdown("</div>", unsafe_allow_html=True)