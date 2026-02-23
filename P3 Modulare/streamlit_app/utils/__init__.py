"""
Utils Package
=============
Utility modules per Streamlit App.

Exports:
- PipelineManager: Gestione pipeline RAG
- SessionState: Gestione stato sessione
"""

from .pipeline_manager import PipelineManager
from .session_state import SessionState

__all__ = ['PipelineManager', 'SessionState']