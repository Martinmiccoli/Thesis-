"""
User Onboarding Component
==========================
Form di onboarding per raccogliere informazioni utente al primo accesso.

Features:
- Form elegante e user-friendly
- Validazione input
- Persistenza profilo
- Skip temporaneo (usa profilo generico)

Usage:
    from onboarding import show_onboarding_form
    
    # In Streamlit app
    if not user_profile.is_onboarded:
        show_onboarding_form(profile_manager, user_id)
"""

import streamlit as st
from typing import Optional
from rag_components.personalization.user_profile import UserProfileManager, UserProfile


# ============================================================================
# ROLE & FUNCTION OPTIONS
# ============================================================================

COMPANY_ROLES = [
    "CEO / Founder",
    "CTO / Technical Director",
    "CFO / Finance Director",
    "COO / Operations Director",
    "Manager / Team Lead",
    "Senior Manager",
    "Middle Manager",
    "Junior Manager",
    "Developer / Engineer",
    "Senior Developer",
    "Junior Developer",
    "Data Scientist / Analyst",
    "Marketing Manager",
    "Sales Manager",
    "Product Manager",
    "Consultant / Advisor",
    "Student / Intern",
    "Other"
]

COMPANY_FUNCTIONS = [
    "Direzione Generale",
    "IT / Technology",
    "Finance / Administration",
    "Operations / Production",
    "Marketing / Communication",
    "Sales / Commercial",
    "Human Resources",
    "Research & Development",
    "Quality / Compliance",
    "Customer Service",
    "Strategy / Business Development",
    "Consulting / Advisory",
    "Other"
]


# ============================================================================
# ONBOARDING FORM
# ============================================================================

def show_onboarding_form(
    profile_manager: UserProfileManager,
    user_id: str
) -> Optional[UserProfile]:
    """
    Mostra form di onboarding.
    
    Args:
        profile_manager: Manager profili utente
        user_id: ID utente corrente
    
    Returns:
        UserProfile se completato, None altrimenti
    """
    
    # Custom CSS per form elegante
    st.markdown("""
    <style>
        .onboarding-container {
            max-width: 700px;
            margin: 2rem auto;
            padding: 2rem;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        
        .onboarding-header {
            color: white;
            text-align: center;
            margin-bottom: 2rem;
        }
        
        .onboarding-header h1 {
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        
        .onboarding-header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        
        .onboarding-form {
            background: white;
            padding: 2rem;
            border-radius: 15px;
        }
        
        .benefit-card {
            background: #f8f9fa;
            padding: 1rem;
            border-radius: 10px;
            margin: 0.5rem 0;
            border-left: 4px solid #667eea;
        }
        
        .benefit-card h4 {
            color: #667eea;
            margin-bottom: 0.3rem;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Container principale
    st.markdown('<div class="onboarding-container">', unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="onboarding-header">
        <h1>👋 Benvenuto!</h1>
        <p>Personalizza la tua esperienza in 30 secondi</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Form
    st.markdown('<div class="onboarding-form">', unsafe_allow_html=True)
    
    # Intro
    st.markdown("""
    ### Perché ti chiediamo queste informazioni?
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="benefit-card">
            <h4>🎯 Risposte Mirate</h4>
            <p>Contenuto adattato al tuo ruolo e settore</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="benefit-card">
            <h4>⚡ Più Efficiente</h4>
            <p>Meno domande di chiarimento, più valore</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Form fields
    with st.form("onboarding_form", clear_on_submit=False):
        st.markdown("### 📝 Le tue informazioni")
        
        # Nome
        full_name = st.text_input(
            "Come ti chiami?",
            placeholder="es. Mario Rossi",
            help="Useremo il tuo nome per personalizzare l'esperienza"
        )
        
        # Ruolo
        company_role = st.selectbox(
            "Qual è il tuo ruolo in azienda?",
            options=[""] + COMPANY_ROLES,
            help="Il tuo ruolo ci aiuta a capire il livello di dettaglio adatto"
        )
        
        # Se "Other", chiedi custom input
        if company_role == "Other":
            company_role = st.text_input(
                "Specifica il tuo ruolo",
                placeholder="es. Business Analyst"
            )
        
        # Funzione
        company_function = st.selectbox(
            "In quale area operi?",
            options=[""] + COMPANY_FUNCTIONS,
            help="L'area aziendale ci aiuta a fornire esempi rilevanti"
        )
        
        # Se "Other", chiedi custom input
        if company_function == "Other":
            company_function = st.text_input(
                "Specifica l'area",
                placeholder="es. Legal"
            )
        
        st.markdown("---")
        
        # Buttons
        col1, col2 = st.columns([3, 1])
        
        with col1:
            submitted = st.form_submit_button(
                "✅ Inizia la tua esperienza",
                width='stretch',
                type="primary"
            )
        
        with col2:
            skip = st.form_submit_button(
                "Salta",
                width='stretch'
            )
    
    # Privacy note
    st.caption("🔒 Le tue informazioni sono salvate localmente e utilizzate solo per personalizzare le risposte.")
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Process form submission
    if submitted:
        # Validation
        errors = []
        
        if not full_name or len(full_name.strip()) < 2:
            errors.append("Inserisci un nome valido")
        
        if not company_role or company_role == "":
            errors.append("Seleziona il tuo ruolo")
        
        if not company_function or company_function == "":
            errors.append("Seleziona la tua area")
        
        if errors:
            for error in errors:
                st.error(f"❌ {error}")
            return None
        
        # Save profile
        try:
            profile = profile_manager.update_onboarding(
                user_id=user_id,
                full_name=full_name,
                company_role=company_role,
                company_function=company_function
            )
            
            st.success("✅ Profilo salvato con successo!")
            st.balloons()
            
            # Mostra riepilogo
            st.info(f"""
            **Profilo configurato:**
            - Nome: {profile.full_name}
            - Ruolo: {profile.company_role}
            - Area: {profile.company_function}
            - Profilo rilevato: {profile.detected_profile}
            
            Le risposte saranno ora ottimizzate per te! 🎯
            """)
            
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Errore nel salvataggio: {str(e)}")
            return None
    
    elif skip:
        st.warning("⚠️ Hai saltato l'onboarding. Useremo un profilo generico.")
        st.info("Puoi sempre configurare il tuo profilo dalla sidebar!")
        
        # Crea profilo generico minimo
        profile = profile_manager.get_or_create_profile(user_id)
        profile.full_name = "Utente"
        profile.company_role = "Generico"
        profile.company_function = "Generico"
        profile.is_onboarded = True  # Mark as skipped
        profile_manager._save_profile(profile)
        
        st.rerun()
    
    return None


# ============================================================================
# PROFILE EDIT SIDEBAR
# ============================================================================

def show_profile_editor_sidebar(
    profile_manager: UserProfileManager,
    user_id: str
) -> bool:
    """
    Mostra editor profilo nella sidebar.
    
    Args:
        profile_manager: Manager profili utente
        user_id: ID utente corrente
    
    Returns:
        True se profilo modificato
    """
    
    profile = profile_manager.get_profile(user_id)
    
    if not profile:
        return False
    
    st.sidebar.markdown("### 👤 Il Tuo Profilo")
    
    with st.sidebar.expander("📝 Modifica Profilo", expanded=False):
        with st.form("edit_profile_form"):
            # Nome
            new_name = st.text_input(
                "Nome",
                value=profile.full_name,
                placeholder="Mario Rossi"
            )
            
            # Ruolo
            current_role_idx = 0
            if profile.company_role in COMPANY_ROLES:
                current_role_idx = COMPANY_ROLES.index(profile.company_role)
            
            new_role = st.selectbox(
                "Ruolo",
                options=COMPANY_ROLES,
                index=current_role_idx
            )
            
            if new_role == "Other":
                new_role = st.text_input(
                    "Specifica ruolo",
                    value=profile.company_role if profile.company_role not in COMPANY_ROLES else ""
                )
            
            # Funzione
            current_func_idx = 0
            if profile.company_function in COMPANY_FUNCTIONS:
                current_func_idx = COMPANY_FUNCTIONS.index(profile.company_function)
            
            new_function = st.selectbox(
                "Area",
                options=COMPANY_FUNCTIONS,
                index=current_func_idx
            )
            
            if new_function == "Other":
                new_function = st.text_input(
                    "Specifica area",
                    value=profile.company_function if profile.company_function not in COMPANY_FUNCTIONS else ""
                )
            
            # Submit
            if st.form_submit_button("💾 Salva Modifiche", width='stretch'):
                try:
                    profile_manager.update_onboarding(
                        user_id=user_id,
                        full_name=new_name,
                        company_role=new_role,
                        company_function=new_function
                    )
                    st.success("✅ Profilo aggiornato!")
                    return True
                except Exception as e:
                    st.error(f"❌ Errore: {str(e)}")
                    return False
    
    # Mostra info corrente
    st.sidebar.markdown(f"""
    **Nome:** {profile.full_name}  
    **Ruolo:** {profile.company_role}  
    **Area:** {profile.company_function}  
    **Profilo:** {profile.detected_profile}
    """)
    
    return False