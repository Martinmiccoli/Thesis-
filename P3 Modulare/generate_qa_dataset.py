"""
Genera dataset QA dalle specializzazioni della KB esistente.
Usa Gemini API e Groq API (gratuite) per generare domande/risposte di qualità.

Features:
- Salvataggio incrementale (nessuna perdita se rate limit)
- Fallback automatico tra modelli Gemini e Groq
- Resume da file esistente
"""

import json
import os
import random
import time
from pathlib import Path
from typing import List, Dict, Optional

# Nomi italiani per varietà
NOMI = [
    "Marco Bianchi", "Laura Rossi", "Giuseppe Verdi", "Francesca Romano",
    "Alessandro Conti", "Giulia Ferrari", "Luca Esposito", "Chiara Russo",
    "Matteo Colombo", "Sara Ricci", "Andrea Marino", "Elena Greco",
    "Davide Bruno", "Valentina Costa", "Simone Gallo", "Federica Mancini",
    "Paolo Serra", "Martina Fontana", "Roberto Caruso", "Silvia De Luca",
    "Fabio Santoro", "Alessia Marchetti", "Stefano Villa", "Giorgia Rinaldi",
    "Antonio Lombardi", "Claudia Moretti", "Michele Barbieri", "Anna Giordano",
    "Lorenzo Pellegrini", "Elisa Leone"
]

# Modelli in ordine di fallback: (provider, model_name)
MODELS_FALLBACK = [
    ("gemini", "gemini-2.5-flash"),
    ("gemini", "gemini-2.5-flash-preview-05-20"),
    ("gemini", "gemini-2.5-pro"),
    ("gemini", "gemini-2.0-flash"),
    ("gemini", "gemini-1.5-flash"),
    ("groq", "llama-3.3-70b-versatile"),
    ("groq", "llama-3.1-70b-versatile"),
    ("groq", "mixtral-8x7b-32768"),
    ("groq", "llama-3.1-8b-instant"),
]


def load_kb(kb_path: str) -> List[Dict]:
    """Carica KB da file JSONL"""
    docs = []
    with open(kb_path, 'r', encoding='utf-8') as f:
        for line in f:
            docs.append(json.loads(line))
    return docs


def load_existing_qa(output_path: str) -> tuple[List[Dict], set]:
    """Carica QA esistenti e restituisce set di specializzazioni già completate"""
    existing_qa = []
    completed_specs = set()
    
    if os.path.exists(output_path):
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    qa = json.loads(line)
                    existing_qa.append(qa)
                    completed_specs.add(qa['specializzazione'])
    
    return existing_qa, completed_specs


def save_qa_batch(output_path: str, qa_list: List[Dict], append: bool = True):
    """Salva batch di QA su file (append o overwrite)"""
    mode = 'a' if append else 'w'
    with open(output_path, mode, encoding='utf-8') as f:
        for qa in qa_list:
            f.write(json.dumps(qa, ensure_ascii=False) + '\n')


def build_prompt(doc: Dict, num_questions: int = 10) -> str:
    """Costruisce il prompt per la generazione Q&A"""
    spec = doc['specializzazione']
    titolo = doc['titolo']
    intro = doc['introduzione']
    sezioni = doc['sezioni']
    
    doc_context = f"""DOCUMENTO: {titolo}
SPECIALIZZAZIONE: {spec}

INTRODUZIONE:
{intro}

SEZIONI:
"""
    for sez in sezioni:
        doc_context += f"\n## {sez['titolo']}\n{sez['descrizione']}\n"
        for det in sez.get('dettagli', []):
            doc_context += f"\n### {det['concetto']}\n"
            for punto in det.get('punti_chiave', []):
                doc_context += f"- {punto}\n"
    
    return f"""Sei un esperto in {spec}. Basandoti ESCLUSIVAMENTE sul documento fornito, genera {num_questions} domande e risposte per un dataset di valutazione RAG.

{doc_context}

REQUISITI:
1. Le domande devono essere specifiche e verificabili dal documento
2. Le risposte devono essere ESCLUSIVAMENTE basate sul contenuto del documento
3. Varia le categorie: definizioni, formule, best practice, confronti, applicazioni
4. Le domande devono essere in italiano
5. Ogni domanda deve avere una risposta chiara e fattuale

FORMATO OUTPUT (JSON array):
[
  {{
    "categoria": "nome categoria (es: Metriche, Best Practice, Definizioni, Strumenti, Processi)",
    "domanda": "domanda specifica",
    "risposta": "risposta completa basata sul documento"
  }},
  ...
]

Genera esattamente {num_questions} Q&A pairs. Rispondi SOLO con il JSON array, nessun altro testo."""


def parse_response(response_text: str) -> List[Dict]:
    """Parse della risposta JSON"""
    response_text = response_text.strip()
    
    # Rimuovi markdown code blocks
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        response_text = "\n".join(lines)
    
    return json.loads(response_text.strip())


class GeminiProvider:
    """Provider per Gemini API"""
    
    def __init__(self, model_name: str):
        import google.generativeai as genai
        api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GOOGLE_API_KEY non impostata")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.name = f"gemini/{model_name}"
    
    def generate(self, prompt: str) -> str:
        response = self.model.generate_content(prompt)
        return response.text


class GroqProvider:
    """Provider per Groq API"""
    
    def __init__(self, model_name: str):
        from groq import Groq
        api_key = os.environ.get('GROQ_API_KEY')
        if not api_key:
            raise ValueError("GROQ_API_KEY non impostata")
        self.client = Groq(api_key=api_key)
        self.model_name = model_name
        self.name = f"groq/{model_name}"
    
    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=4096,
        )
        return response.choices[0].message.content


class ModelManager:
    """Gestisce fallback tra provider e modelli"""
    
    def __init__(self, models: List[tuple]):
        self.models = models
        self.current_index = 0
        self.current_provider = None
        self._init_current_model()
    
    def _init_current_model(self):
        """Inizializza il modello corrente"""
        while self.current_index < len(self.models):
            provider_type, model_name = self.models[self.current_index]
            try:
                if provider_type == "gemini":
                    self.current_provider = GeminiProvider(model_name)
                elif provider_type == "groq":
                    self.current_provider = GroqProvider(model_name)
                print(f"🤖 Modello attivo: {self.current_provider.name}")
                return
            except Exception as e:
                print(f"⚠️ Errore init {provider_type}/{model_name}: {e}")
                self.current_index += 1
        
        self.current_provider = None
    
    def switch_to_next(self) -> bool:
        """Passa al prossimo modello. Ritorna False se non ci sono più modelli."""
        self.current_index += 1
        if self.current_index >= len(self.models):
            print("❌ Nessun altro modello disponibile!")
            return False
        self._init_current_model()
        return self.current_provider is not None
    
    def get_provider(self):
        return self.current_provider
    
    def get_model_name(self) -> str:
        if self.current_provider:
            return self.current_provider.name
        return "none"


def generate_qa_for_doc(provider, doc: Dict, num_questions: int = 10, max_retries: int = 3) -> List[Dict]:
    """Genera domande e risposte per un documento KB"""
    
    prompt = build_prompt(doc, num_questions)
    
    for attempt in range(max_retries):
        try:
            response_text = provider.generate(prompt)
            qa_list = parse_response(response_text)
            return qa_list
            
        except json.JSONDecodeError as e:
            print(f"    ⚠️ Tentativo {attempt+1}: Errore parsing JSON: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
        except Exception as e:
            error_str = str(e).lower()
            if any(x in error_str for x in ["quota", "rate", "limit", "429", "resource_exhausted"]):
                raise Exception(f"RATE_LIMIT: {e}")
            print(f"    ⚠️ Tentativo {attempt+1}: Errore API: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
    
    return []


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Genera dataset QA dalla KB")
    parser.add_argument('--kb', type=str, default='kb_completa_content.jsonl',
                        help='Path alla KB')
    parser.add_argument('--output', type=str, default='dataset_qa_nuovo.jsonl',
                        help='Path output')
    parser.add_argument('--questions-per-spec', type=int, default=10,
                        help='Numero domande per specializzazione')
    parser.add_argument('--delay', type=float, default=4.0,
                        help='Delay tra chiamate API in secondi (rate limit)')
    parser.add_argument('--resume', action='store_true',
                        help='Riprendi da file esistente (skip spec già completate)')
    
    args = parser.parse_args()
    
    # Verifica almeno una API key
    has_gemini = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
    has_groq = os.environ.get('GROQ_API_KEY')
    
    if not has_gemini and not has_groq:
        print("❌ Nessuna API key impostata!")
        print("   Imposta almeno una tra:")
        print("   - GOOGLE_API_KEY (Gemini): https://makersuite.google.com/app/apikey")
        print("   - GROQ_API_KEY (Groq): https://console.groq.com")
        return 1
    
    print("🔑 API keys rilevate:")
    if has_gemini:
        print("   ✓ Gemini (GOOGLE_API_KEY)")
    if has_groq:
        print("   ✓ Groq (GROQ_API_KEY)")
    
    # Filtra modelli in base alle API key disponibili
    available_models = []
    for provider, model in MODELS_FALLBACK:
        if provider == "gemini" and has_gemini:
            available_models.append((provider, model))
        elif provider == "groq" and has_groq:
            available_models.append((provider, model))
    
    print(f"📋 Modelli disponibili: {len(available_models)}")
    
    # Inizializza model manager
    model_manager = ModelManager(available_models)
    
    if not model_manager.get_provider():
        print("❌ Nessun modello inizializzabile")
        return 1
    
    # Carica KB
    print(f"\n📂 Caricamento KB: {args.kb}")
    kb_docs = load_kb(args.kb)
    print(f"   ✓ {len(kb_docs)} documenti caricati")
    
    # Carica QA esistenti se resume
    existing_qa = []
    completed_specs = set()
    
    if args.resume and os.path.exists(args.output):
        existing_qa, completed_specs = load_existing_qa(args.output)
        print(f"📂 Resume: {len(existing_qa)} QA esistenti, {len(completed_specs)} spec completate")
    else:
        # Svuota file se non resume
        open(args.output, 'w').close()
    
    # Shuffle nomi
    random.seed(42)
    nomi_shuffled = NOMI.copy()
    random.shuffle(nomi_shuffled)
    
    # Calcola prossimo ID
    next_id = max([qa['id'] for qa in existing_qa], default=0) + 1
    
    # Genera QA per ogni documento
    total_generated = len(existing_qa)
    
    for i, doc in enumerate(kb_docs):
        spec = doc['specializzazione']
        nome = nomi_shuffled[i % len(nomi_shuffled)]
        
        # Skip se già completata
        if spec in completed_specs:
            print(f"[{i+1}/{len(kb_docs)}] ⏭️  Skip (già completata): {spec}")
            continue
        
        print(f"\n[{i+1}/{len(kb_docs)}] 📝 Generazione QA per: {spec}")
        print(f"   🤖 Modello: {model_manager.get_model_name()}")
        
        qa_list = None
        retry_with_new_model = True
        
        while retry_with_new_model:
            try:
                provider = model_manager.get_provider()
                if provider is None:
                    print("❌ Nessun modello disponibile, uscita.")
                    return 1
                
                qa_list = generate_qa_for_doc(provider, doc, args.questions_per_spec)
                retry_with_new_model = False
                
            except Exception as e:
                if "RATE_LIMIT" in str(e):
                    print(f"   ⚠️ Rate limit raggiunto: {e}")
                    print(f"   🔄 Cambio modello...")
                    if not model_manager.switch_to_next():
                        print("❌ Tutti i modelli esauriti, uscita.")
                        print(f"💾 Progresso salvato: {total_generated} QA in {args.output}")
                        return 1
                    time.sleep(2)
                else:
                    print(f"   ❌ Errore: {e}")
                    retry_with_new_model = False
        
        if not qa_list:
            print(f"   ⚠️ Nessuna QA generata, skip")
            continue
        
        print(f"   ✓ {len(qa_list)} Q&A generate")
        
        # Prepara batch per salvataggio
        batch_qa = []
        for qa in qa_list:
            batch_qa.append({
                "id": next_id,
                "specializzazione": spec,
                "Nome e Cognome": nome,
                "categoria": qa.get("categoria", "Generale"),
                "domanda": qa["domanda"],
                "risposta": qa["risposta"]
            })
            next_id += 1
        
        # SALVATAGGIO IMMEDIATO
        save_qa_batch(args.output, batch_qa, append=True)
        total_generated += len(batch_qa)
        print(f"   💾 Salvate! Totale: {total_generated} QA")
        
        # Rate limiting
        if i < len(kb_docs) - 1:
            remaining = len([d for d in kb_docs[i+1:] if d['specializzazione'] not in completed_specs])
            if remaining > 0:
                print(f"   ⏳ Attesa {args.delay}s... ({remaining} spec rimanenti)")
                time.sleep(args.delay)
    
    # Statistiche finali
    print(f"\n{'='*60}")
    print(f"✅ COMPLETATO!")
    print(f"{'='*60}")
    print(f"💾 Output: {args.output}")
    print(f"📊 Totale Q&A: {total_generated}")
    
    # Verifica copertura
    final_qa, final_specs = load_existing_qa(args.output)
    print(f"📊 Specializzazioni coperte: {len(final_specs)}/{len(kb_docs)}")
    
    missing = set(d['specializzazione'] for d in kb_docs) - final_specs
    if missing:
        print(f"⚠️ Specializzazioni mancanti: {missing}")
    
    return 0


if __name__ == "__main__":
    exit(main())