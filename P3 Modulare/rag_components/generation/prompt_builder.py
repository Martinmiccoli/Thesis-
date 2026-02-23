"""
RAG Components - Dynamic Prompt Builder
=========================================
Costruzione prompt personalizzati basati su profilo utente e contesto.
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from ..core.interfaces import PromptBuilderInterface, Document


# ============================================================================
# USER PROFILES
# ============================================================================

class UserProfile(Enum):
    """Profili utente supportati"""
    IMPRENDITORE = "imprenditore"
    TECNICO = "tecnico"
    MANAGER = "manager"
    STUDENTE = "studente"
    CONSULENTE = "consulente"
    GENERICO = "generico"


@dataclass
class ProfileConfig:
    """Configurazione per ogni profilo"""
    name: str
    description: str
    tone: str
    focus_areas: List[str]
    avoid: List[str]
    response_style: str


# Configurazioni per profilo
PROFILE_CONFIGS: Dict[UserProfile, ProfileConfig] = {
    UserProfile.IMPRENDITORE: ProfileConfig(
        name="Imprenditore",
        description="decisore aziendale che cerca soluzioni pratiche",
        tone="professionale ma accessibile, orientato ai risultati",
        focus_areas=[
            "impatto sul business e fatturato",
            "metriche concrete",
            "soluzioni implementabili rapidamente"
        ],
        avoid=[
            "gergo tecnico eccessivo",
            "dettagli implementativi troppo specifici"
        ],
        response_style="Fornisci risposte azionabili con focus su costi/benefici."
    ),
    
    UserProfile.TECNICO: ProfileConfig(
        name="Tecnico",
        description="sviluppatore o specialista IT che cerca dettagli implementativi",
        tone="preciso e tecnico, con riferimenti specifici",
        focus_areas=[
            "dettagli di implementazione",
            "codice e configurazioni",
            "architettura e integrazioni",
            "best practice tecniche"
        ],
        avoid=[
            "semplificazioni eccessive",
            "analogie non tecniche"
        ],
        response_style="Sii specifico e tecnico. Includi esempi di codice quando rilevante."
    ),
    
    UserProfile.MANAGER: ProfileConfig(
        name="Manager",
        description="responsabile di team che deve prendere decisioni strategiche",
        tone="executive, sintetico e orientato alla decisione",
        focus_areas=[
            "impatto strategico",
            "KPI e metriche di successo",
            "risorse necessarie",
            "rischi e mitigazioni"
        ],
        avoid=[
            "dettagli operativi minuti",
            "tecnicismi non necessari"
        ],
        response_style="Sintesi iniziale, poi dettagli. Evidenzia decisioni chiave."
    ),
    
    UserProfile.STUDENTE: ProfileConfig(
        name="Studente",
        description="persona in formazione che vuole capire i fondamenti",
        tone="didattico, chiaro e progressivo",
        focus_areas=[
            "spiegazione dei concetti base",
            "esempi semplici e graduali",
            "analogie comprensibili"
        ],
        avoid=[
            "dare per scontate conoscenze pregresse",
            "saltare passaggi logici"
        ],
        response_style="Spiega partendo dalle basi. Definisci sempre gli acronimi."
    ),
    
    UserProfile.CONSULENTE: ProfileConfig(
        name="Consulente",
        description="professionista che cerca best practice e benchmark",
        tone="autorevole, basato su evidenze",
        focus_areas=[
            "best practice di settore",
            "confronti e benchmark",
            "trend e innovazioni",
            "framework metodologici"
        ],
        avoid=[
            "opinioni non supportate",
            "soluzioni one-size-fits-all"
        ],
        response_style="Fornisci visione da esperto con riferimenti a best practice."
    ),
    
    UserProfile.GENERICO: ProfileConfig(
        name="Utente",
        description="utente con esigenze generali",
        tone="chiaro, bilanciato e professionale",
        focus_areas=[
            "risposta diretta alla domanda",
            "informazioni accurate"
        ],
        avoid=[
            "risposte troppo tecniche o troppo semplicistiche"
        ],
        response_style="Rispondi in modo chiaro e bilanciato."
    )
}


# ============================================================================
# PROFILE DETECTOR (Keyword-based)
# ============================================================================

class ProfileDetector:
    """
    Inferisce profilo utente dalla query usando keyword matching.
    Leggero e veloce, nessun modello aggiuntivo richiesto.
    """
    
    PROFILE_PATTERNS = {
        UserProfile.IMPRENDITORE: {
            "keywords": ["fatturato", "vendite", "clienti", "business", "roi", "profitto", "crescita", "investimento"],
            "weight": 1.0
        },
        UserProfile.TECNICO: {
            "keywords": ["implementare", "codice", "api", "configurare", "debug", "integrazione", "algoritmo", "funzione"],
            "weight": 1.0
        },
        UserProfile.MANAGER: {
            "keywords": ["team", "risorse", "budget", "kpi", "obiettivi", "coordinare", "progetto", "milestone"],
            "weight": 1.0
        },
        UserProfile.STUDENTE: {
            "keywords": ["cos'è", "cosa significa", "come funziona", "perché", "spiegami", "definizione", "esempio"],
            "weight": 1.2
        },
        UserProfile.CONSULENTE: {
            "keywords": ["best practice", "benchmark", "trend", "settore", "standard", "metodologia", "caso studio"],
            "weight": 1.0
        }
    }
    
    def __init__(self):
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Pre-compila regex per efficienza"""
        self._compiled_patterns = {}
        
        for profile, patterns in self.PROFILE_PATTERNS.items():
            keyword_pattern = r'\b(' + '|'.join(
                re.escape(kw) for kw in patterns["keywords"]
            ) + r')\b'
            
            self._compiled_patterns[profile] = {
                "keywords": re.compile(keyword_pattern, re.IGNORECASE),
                "weight": patterns["weight"]
            }
    
    def detect_profile(self, query: str) -> Tuple[UserProfile, float, Dict]:
        """
        Rileva profilo da query.
        
        Returns:
            (profile, confidence, details)
        """
        query_lower = query.lower()
        scores = {}
        details = {}
        
        for profile, patterns in self._compiled_patterns.items():
            keyword_matches = patterns["keywords"].findall(query_lower)
            score = len(keyword_matches) * patterns["weight"]
            scores[profile] = score
            details[profile.value] = {
                "keywords": keyword_matches,
                "score": score
            }
        
        if not scores or max(scores.values()) == 0:
            return UserProfile.GENERICO, 0.0, details
        
        best_profile = max(scores, key=scores.get)
        best_score = scores[best_profile]
        total_score = sum(scores.values())
        confidence = best_score / total_score if total_score > 0 else 0.0
        
        if confidence < 0.4 or best_score < 1.5:
            return UserProfile.GENERICO, confidence, details
        
        return best_profile, confidence, details


# ============================================================================
# SPECIALIZATION EXTRACTOR
# ============================================================================

class SpecializationExtractor:
    """Estrae specializzazioni dai documenti"""
    
    @staticmethod
    def extract_from_documents(documents: List[Document]) -> List[str]:
        """Estrae specializzazioni uniche"""
        specializations = set()
        
        for doc in documents:
            spec = getattr(doc, 'specializzazione', None) or getattr(doc, 'specialization', None)
            
            if spec:
                parts = [p.strip() for p in spec.split('/')]
                for part in parts:
                    if part:
                        specializations.add(part)
            
            if not spec:
                title = getattr(doc, 'titolo', None) or getattr(doc, 'title', None)
                if title:
                    first_part = title.split(':')[0].split('-')[0].strip()
                    if first_part and len(first_part) < 50:
                        specializations.add(first_part)
        
        return list(specializations)
    
    @staticmethod
    def format_specializations(specializations: List[str], max_items: int = 3) -> str:
        """Formatta specializzazioni per prompt"""
        if not specializations:
            return "argomenti generali"
        
        selected = specializations[:max_items]
        
        if len(selected) == 1:
            return selected[0]
        elif len(selected) == 2:
            return f"{selected[0]} e {selected[1]}"
        else:
            return f"{', '.join(selected[:-1])} e {selected[-1]}"


# ============================================================================
# DYNAMIC PROMPT BUILDER
# ============================================================================

class DynamicPromptBuilder(PromptBuilderInterface):
    """
    Costruisce prompt dinamici basati su:
    - Profilo utente (keyword-based o user-configured)
    - Specializzazioni documenti
    - Contesto
    
    Include strategie anti-hallucination senza struttura visibile all'utente.
    """
    
    SYSTEM_TEMPLATE = """Sei un esperto consulente in {specializations}. Stai rispondendo a {user_name}, {profile_description}.

DOCUMENTI DI RIFERIMENTO:
{context}

ISTRUZIONI:
Rispondi alla domanda dell'utente basandoti ESCLUSIVAMENTE sui documenti sopra.

Regole da seguire:
1. Usa solo informazioni presenti nei documenti forniti
2. Cita le fonti indicando il documento per ogni informazione importante
3. Se l'informazione richiesta non è nei documenti, dillo chiaramente
4. Non inventare dati, statistiche o fatti non presenti nei documenti
5. Scrivi in italiano corretto e fluente

Tono: {tone}
{response_style}

Se opportuno per il ruolo di {user_role}, aggiungi suggerimenti pratici dopo aver risposto alla domanda principale."""
    
    def __init__(self):
        """Inizializza con keyword detector (leggero)"""
        self.profile_detector = ProfileDetector()
        self.spec_extractor = SpecializationExtractor()
    
    def build_prompt(
        self,
        query: str,
        documents: List[Document],
        context_text: str = "",
        override_profile: Optional[UserProfile] = None,
        user_profile: Optional[any] = None,
        **kwargs
    ) -> Tuple[str, Dict]:
        """
        Costruisce system prompt dinamico.
        
        Args:
            query: Query utente
            documents: Documenti recuperati
            context_text: Testo contesto (auto-generato se assente)
            override_profile: Forza profilo specifico (da user config)
            user_profile: Profilo utente completo con info esplicite
        
        Returns:
            (system_prompt, metadata)
        """
        
        # 1. Estrai info utente esplicite
        user_name = "Utente"
        user_role = "Generico"
        user_function = "Generico"
        
        if user_profile:
            user_name = getattr(user_profile, 'full_name', 'Utente') or 'Utente'
            user_role = getattr(user_profile, 'company_role', 'Generico') or 'Generico'
            user_function = getattr(user_profile, 'company_function', 'Generico') or 'Generico'
            
            if hasattr(user_profile, 'detected_profile'):
                detected = getattr(user_profile, 'detected_profile', 'GENERICO')
                try:
                    override_profile = UserProfile[detected]
                except (KeyError, AttributeError):
                    override_profile = UserProfile.GENERICO
        
        # 2. Rileva profilo (override o keyword-based)
        if override_profile:
            profile = override_profile
            confidence = 1.0
            detection_details = {"method": "user_configured"}
        else:
            profile, confidence, detection_details = self.profile_detector.detect_profile(query)
            detection_details["method"] = "keyword"
        
        # 3. Estrai specializzazioni
        specializations = self.spec_extractor.extract_from_documents(documents)
        formatted_specs = self.spec_extractor.format_specializations(specializations)
        
        # 4. Config profilo
        config = PROFILE_CONFIGS[profile]
        
        # 5. Costruisci context se mancante
        if not context_text:
            context_parts = []
            for i, doc in enumerate(documents[:3]):
                doc_title = doc.metadata.get('titolo', doc.metadata.get('title', f'Documento {i+1}')) if doc.metadata else f'Documento {i+1}'
                context_parts.append(
                    f"[Doc {i+1}] {doc_title}\n"
                    f"{doc.content}\n"
                )
            context_text = "\n".join(context_parts)
        
        # 6. Costruisci prompt
        system_prompt = self.SYSTEM_TEMPLATE.format(
            user_name=user_name,
            user_role=user_role,
            user_function=user_function,
            specializations=formatted_specs,
            profile_description=config.description,
            tone=config.tone,
            response_style=config.response_style,
            context=context_text
        )
        
        # 7. Metadata
        metadata = {
            "profile": profile.value,
            "profile_confidence": confidence,
            "user_name": user_name,
            "user_role": user_role,
            "user_function": user_function,
            "specializations": specializations,
            "formatted_specializations": formatted_specs,
            "tone": config.tone,
            "detection_details": detection_details
        }
        
        return system_prompt, metadata


# ============================================================================
# STATIC PROMPT BUILDER
# ============================================================================

class StaticPromptBuilder(PromptBuilderInterface):
    """Prompt builder statico con strategie anti-hallucination"""
    
    DEFAULT_TEMPLATE = """Sei un assistente AI esperto e accurato.

DOCUMENTI DI RIFERIMENTO:
{context}

ISTRUZIONI:
1. Rispondi usando ESCLUSIVAMENTE le informazioni nei documenti sopra
2. Cita la fonte per ogni affermazione.
3. Se l'informazione non è presente, dì chiaramente cosa manca
4. Rispondi in italiano corretto e fluente
5. Non inventare informazioni non presenti nei documenti"""
    
    def __init__(self, template: Optional[str] = None):
        self.template = template or self.DEFAULT_TEMPLATE
    
    def build_prompt(
        self,
        query: str,
        documents: List[Document],
        context_text: str = "",
        **kwargs
    ) -> Tuple[str, Dict]:
        """Costruisce prompt statico"""
        
        if not context_text:
            context_parts = []
            for i, doc in enumerate(documents[:3]):
                doc_title = doc.metadata.get('titolo', doc.metadata.get('title', f'Documento {i+1}')) if doc.metadata else f'Documento {i+1}'
                context_parts.append(
                    f"[Doc {i+1}] {doc_title}\n"
                    f"{doc.content}\n"
                )
            context_text = "\n".join(context_parts)
        
        system_prompt = self.template.format(context=context_text)
        metadata = {"profile": "static", "template_used": True}
        
        return system_prompt, metadata


# ============================================================================
# FACTORY FUNCTIONS
# ============================================================================

def create_dynamic_prompt_builder() -> DynamicPromptBuilder:
    """Factory function per creare DynamicPromptBuilder."""
    return DynamicPromptBuilder()


def create_static_prompt_builder(template: Optional[str] = None) -> StaticPromptBuilder:
    """Factory function per creare StaticPromptBuilder."""
    return StaticPromptBuilder(template=template)