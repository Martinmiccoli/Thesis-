"""
RAG Components - Generation Module
====================================
"""

from .smart_generator import (
    SmartGenerator,
    SmartGenerationConfig,
    create_smart_generator
)
from .prompt_builder import (
    DynamicPromptBuilder,
    StaticPromptBuilder,
    UserProfile,
    create_dynamic_prompt_builder,
    create_static_prompt_builder
)

__all__ = [
    # Generator
    'SmartGenerator',
    'SmartGenerationConfig',
    'create_smart_generator',
    
    # Prompt Builder
    'DynamicPromptBuilder',
    'StaticPromptBuilder',
    'UserProfile',
    'create_dynamic_prompt_builder',
    'create_static_prompt_builder',
    
]