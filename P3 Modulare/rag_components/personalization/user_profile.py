"""
RAG Components - User Profile Manager
=======================================
Gestione profili utente per personalizzazione con onboarding.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
import pickle


@dataclass
class UserProfile:
    """Profilo utente evolving"""
    user_id: str
    created_at: datetime
    last_updated: datetime
    
    # Informazioni esplicite (raccolte al primo accesso)
    full_name: str = ""
    company_role: str = ""
    company_function: str = ""
    is_onboarded: bool = False
    
    # Profilo inferito
    detected_profile: str = "GENERICO"
    profile_confidence: float = 0.0
    profile_history: List[Dict] = field(default_factory=list)
    
    # Tematiche
    top_topics: Dict[str, int] = field(default_factory=dict)
    
    # Preferenze
    preferred_tone: str = "balanced"
    avg_response_length: int = 0
    
    # Stats
    total_queries: int = 0
    avg_session_length: int = 0
    satisfaction_rate: float = 0.0
    avg_relevance_score: float = 0.0


class UserProfileManager:
    """Gestisce profili utente con persistenza su disco."""
    
    def __init__(self, storage_path: str = "user_profiles"):
        """Inizializza manager con storage path."""
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)
        self._profiles: Dict[str, UserProfile] = {}
    
    def get_or_create_profile(self, user_id: str) -> UserProfile:
        """Ottieni profilo esistente o creane uno nuovo"""
        if user_id in self._profiles:
            return self._profiles[user_id]
        
        profile_file = self.storage_path / f"{user_id}.pkl"
        
        if profile_file.exists():
            try:
                with open(profile_file, 'rb') as f:
                    profile = pickle.load(f)
                    self._profiles[user_id] = profile
                    return profile
            except Exception as e:
                print(f"Warning: Could not load profile {user_id}: {e}")
        
        profile = UserProfile(
            user_id=user_id,
            created_at=datetime.now(),
            last_updated=datetime.now(),
            detected_profile="GENERICO",
            profile_confidence=0.0,
            is_onboarded=False
        )
        
        self._profiles[user_id] = profile
        self._save_profile(profile)
        return profile
    
    def update_onboarding(
        self,
        user_id: str,
        full_name: str,
        company_role: str,
        company_function: str
    ) -> UserProfile:
        """Aggiorna profilo con informazioni onboarding."""
        profile = self.get_or_create_profile(user_id)
        
        profile.full_name = full_name.strip()
        profile.company_role = company_role.strip()
        profile.company_function = company_function.strip()
        profile.is_onboarded = True
        profile.last_updated = datetime.now()
        
        profile.detected_profile = self._infer_profile_from_role(company_role)
        profile.profile_confidence = 0.8
        
        self._save_profile(profile)
        return profile
    
    def _infer_profile_from_role(self, company_role: str) -> str:
        """Inferisce profilo da ruolo aziendale"""
        role_lower = company_role.lower()
        
        # IMPRENDITORE
        if any(kw in role_lower for kw in [
            'ceo', 'founder', 'imprenditore', 'proprietario', 'owner'
        ]):
            return "IMPRENDITORE"
        
        # MANAGER
        elif any(kw in role_lower for kw in [
            'manager', 'director', 'head', 'responsabile', 
            'coordinatore', 'lead', 'chief'
        ]):
            return "MANAGER"
        
        # TECNICO (include Data Scientists, Analysts, ML/AI roles)
        elif any(kw in role_lower for kw in [
            'developer', 'engineer', 'tecnico', 'programmatore', 
            'devops', 'architect', 'scientist', 'analyst',
            'data', 'ml', 'ai', 'researcher', 'analista'
        ]):
            return "TECNICO"
        
        # CONSULENTE
        elif any(kw in role_lower for kw in [
            'consultant', 'consulente', 'advisor', 'advisory'
        ]):
            return "CONSULENTE"
        
        # STUDENTE
        elif any(kw in role_lower for kw in [
            'student', 'studente', 'intern', 'tirocinante', 'trainee'
        ]):
            return "STUDENTE"
        
        # GENERICO (fallback)
        else:
            return "GENERICO"
    
    def _save_profile(self, profile: UserProfile):
        """Salva profilo su disco"""
        profile_file = self.storage_path / f"{profile.user_id}.pkl"
        try:
            with open(profile_file, 'wb') as f:
                pickle.dump(profile, f)
        except Exception as e:
            print(f"Warning: Could not save profile {profile.user_id}: {e}")
    
    def update_profile_with_interaction(
        self,
        user_id: str,
        query: str,
        answer: str,
        feedback: Optional[bool] = None,
        topics: Optional[List[str]] = None
    ):
        """Aggiorna profilo con nuova interazione"""
        profile = self.get_or_create_profile(user_id)
        
        profile.total_queries += 1
        profile.last_updated = datetime.now()
        
        if topics:
            for topic in topics:
                profile.top_topics[topic] = profile.top_topics.get(topic, 0) + 1
        
        if feedback is not None:
            n = profile.total_queries
            profile.satisfaction_rate = (
                (profile.satisfaction_rate * (n - 1) + (1.0 if feedback else 0.0)) / n
            )
        
        answer_len = len(answer.split())
        if profile.total_queries == 1:
            profile.avg_response_length = answer_len
        else:
            profile.avg_response_length = int(
                (profile.avg_response_length * (profile.total_queries - 1) + answer_len)
                / profile.total_queries
            )
        
        self._save_profile(profile)
    
    def get_profile(self, user_id: str) -> Optional[UserProfile]:
        """Ottieni profilo esistente"""
        return self._profiles.get(user_id) or self.get_or_create_profile(user_id)
    
    def list_profiles(self) -> List[str]:
        """Lista user_id di tutti i profili"""
        return list(self._profiles.keys())