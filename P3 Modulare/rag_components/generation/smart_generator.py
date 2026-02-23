"""
RAG Components - Smart Generator
==================================
Generazione intelligente con stop token detection e post-processing.
"""

import re
import torch
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from transformers import PreTrainedTokenizer, PreTrainedModel

from ..core.interfaces import GeneratorInterface, GenerationResult


# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_STOP_TOKENS = {
    "llama-3": ["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"],
    "llama-2": ["</s>", "[/INST]"],
    "mistral": ["</s>", "[/INST]"],
    "qwen": ["<|endoftext|>", "<|im_end|>"],
    "phi": ["<|endoftext|>", "<|end|>"],
    "gemma": ["<end_of_turn>", "<eos>"],
    "default": ["</s>", "<|endoftext|>", "<|eot_id|>"]
}


@dataclass
class SmartGenerationConfig:
    """
    Configurazione generazione intelligente.
    
    Parametri bilanciati per:
    - Qualità linguistica italiana (richiede un po' di sampling)
    - Factual accuracy (temperatura bassa)
    - Coerenza (repetition penalty moderata)
    """
    max_new_tokens: int = 1024
    min_new_tokens: int = 30
    temperature: float = 0.3       # Leggermente più alta per fluidità linguistica
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    no_repeat_ngram_size: int = 3
    do_sample: bool = True         # Sampling per migliore qualità linguistica
    trim_to_complete_sentence: bool = True
    remove_repetitions: bool = True
    enable_self_verification: bool = True
    verbose: bool = False


# ============================================================================
# STOP TOKEN DETECTOR
# ============================================================================

class StopTokenDetector:
    """Rileva automaticamente stop token per qualsiasi modello"""
    
    def __init__(self, tokenizer: PreTrainedTokenizer, model_name: str = None):
        self.tokenizer = tokenizer
        self.model_name = model_name or self._infer_model_family()
        self.stop_token_ids = self._detect_stop_tokens()
    
    def _infer_model_family(self) -> str:
        """Inferisce famiglia modello"""
        name = self.tokenizer.name_or_path.lower()
        
        if "llama-3" in name or "llama3" in name or "llama-3.1" in name or "llama-3.2" in name:
            return "llama-3"
        elif "llama-2" in name or "llama2" in name:
            return "llama-2"
        elif "llama" in name:
            return "llama-3"
        elif "mistral" in name or "mixtral" in name:
            return "mistral"
        elif "qwen" in name:
            return "qwen"
        elif "phi" in name:
            return "phi"
        elif "gemma" in name:
            return "gemma"
        else:
            return "default"
    
    def _detect_stop_tokens(self) -> List[int]:
        """Rileva stop token ID validi"""
        stop_ids = []
        
        # 1. EOS token nativo
        if self.tokenizer.eos_token_id is not None:
            stop_ids.append(self.tokenizer.eos_token_id)
        
        # 2. Token famiglia-specifici
        family_tokens = MODEL_STOP_TOKENS.get(
            self.model_name,
            MODEL_STOP_TOKENS["default"]
        )
        
        for token_str in family_tokens:
            token_id = self._safe_convert_token(token_str)
            if token_id is not None and token_id not in stop_ids:
                stop_ids.append(token_id)
        
        return stop_ids
    
    def _safe_convert_token(self, token_str: str) -> Optional[int]:
        """Converte token string a ID in modo sicuro"""
        try:
            token_id = self.tokenizer.convert_tokens_to_ids(token_str)
            if token_id != self.tokenizer.unk_token_id:
                return token_id
        except:
            pass
        return None
    
    def get_stop_token_ids(self) -> List[int]:
        return self.stop_token_ids


# ============================================================================
# POST-PROCESSOR
# ============================================================================

class ResponsePostProcessor:
    """Post-processing intelligente risposte"""
    
    @staticmethod
    def trim_to_complete_sentence(text: str, min_length: int = 50) -> str:
        """Taglia all'ultima frase completa"""
        text = text.strip()
        
        if not text or text[-1] in '.!?':
            return text
        
        # Trova ultima frase completa
        sentence_endings = list(re.finditer(r'[.!?](?:\s+|$)', text))
        
        if sentence_endings:
            last_complete_end = sentence_endings[-1].end()
            trimmed = text[:last_complete_end].strip()
            
            # Usa trimmed solo se non rimuove troppo
            if len(trimmed) >= min_length and len(trimmed) >= len(text) * 0.5:
                return trimmed
        
        # Fallback: aggiungi punto
        if text and text[-1].isalpha():
            return text + "."
        
        return text
    
    @staticmethod
    def remove_repetitions(text: str, threshold: int = 3) -> str:
        """Rimuove pattern ripetitivi"""
        if not text:
            return text
        
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        if len(sentences) <= 1:
            return text
        
        cleaned_sentences = [sentences[0]]
        
        for sent in sentences[1:]:
            is_duplicate = False
            
            for prev in cleaned_sentences[-threshold:]:
                prev_words = set(prev.lower().split())
                curr_words = set(sent.lower().split())
                
                if prev_words and curr_words:
                    overlap = len(prev_words & curr_words) / max(
                        len(prev_words), len(curr_words)
                    )
                    if overlap > 0.8:
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                cleaned_sentences.append(sent)
        
        return ' '.join(cleaned_sentences)
    
    @staticmethod
    def clean_response(
        text: str,
        trim_sentences: bool = True,
        remove_reps: bool = True,
        min_length: int = 50
    ) -> str:
        """Pipeline completa pulizia"""
        if not text:
            return text
        
        text = text.strip()
        
        if remove_reps:
            text = ResponsePostProcessor.remove_repetitions(text)
        
        if trim_sentences:
            text = ResponsePostProcessor.trim_to_complete_sentence(text, min_length)
        
        return text


# ============================================================================
# SMART GENERATOR
# ============================================================================

class SmartGenerator(GeneratorInterface):
    """
    Generatore intelligente con auto-detection stop token.
    
    Features:
    - Auto-detection stop token per qualsiasi modello
    - Anti-ripetizione
    - Post-processing automatico
    - Compatibilità multi-modello
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: Optional[SmartGenerationConfig] = None
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or SmartGenerationConfig()
        
        # Setup stop detector
        self.stop_detector = StopTokenDetector(tokenizer)
        self.stop_token_ids = self.stop_detector.get_stop_token_ids()
        
        # Post-processor
        self.post_processor = ResponsePostProcessor()
        
        if self.config.verbose:
            print(f"🔧 SmartGenerator inizializzato")
            print(f"   Model family: {self.stop_detector.model_name}")
            print(f"   Stop tokens: {self.stop_token_ids}")
    
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs
    ) -> GenerationResult:
        """
        Genera risposta con gestione intelligente.
        
        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            **kwargs: Override parametri generazione
        
        Returns:
            GenerationResult con answer e metadata
        """
        
        # Prepara messaggi
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Tokenize
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        attention_mask = torch.ones_like(input_ids)
        
        # Determina se usare sampling
        do_sample = kwargs.get("do_sample", self.config.do_sample)
        
        gen_kwargs = {
            "max_new_tokens": kwargs.get("max_new_tokens", self.config.max_new_tokens),
            "min_new_tokens": kwargs.get("min_new_tokens", self.config.min_new_tokens),
            "repetition_penalty": kwargs.get("repetition_penalty", self.config.repetition_penalty),
            "no_repeat_ngram_size": kwargs.get("no_repeat_ngram_size", self.config.no_repeat_ngram_size),
            "do_sample": do_sample,
            "eos_token_id": self.stop_token_ids,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        
        # Aggiungi parametri sampling solo se do_sample=True
        if do_sample:
            gen_kwargs["temperature"] = kwargs.get("temperature", self.config.temperature)
            gen_kwargs["top_p"] = kwargs.get("top_p", self.config.top_p)
            gen_kwargs["top_k"] = kwargs.get("top_k", self.config.top_k)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                **gen_kwargs
            )
        
        # Decode
        new_tokens = outputs[0][input_ids.shape[-1]:]
        raw_response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        # Post-processing
        cleaned_response = self.post_processor.clean_response(
            raw_response,
            trim_sentences=self.config.trim_to_complete_sentence,
            remove_reps=self.config.remove_repetitions
        )
        
        # Self-verification (se abilitato)
        verification_result = None
        if self.config.enable_self_verification:
            cleaned_response, verification_result = self._self_verify_response(
                cleaned_response, system_prompt
            )
        
        # Metadata
        metadata = {
            "raw_length": len(raw_response),
            "cleaned_length": len(cleaned_response),
            "tokens_generated": len(new_tokens),
            "was_trimmed": len(cleaned_response) < len(raw_response),
            "stop_reason": self._detect_stop_reason(new_tokens),
            "do_sample": do_sample,
            "verification": verification_result
        }
        
        if self.config.verbose:
            print(f"   📊 Generated: {metadata['tokens_generated']} tokens")
            print(f"   📊 Stop reason: {metadata['stop_reason']}")
        
        return GenerationResult(
            answer=cleaned_response,
            metadata=metadata
        )
    
    def _self_verify_response(
        self,
        response: str,
        system_prompt: str
    ) -> Tuple[str, Dict]:
        """
        Verifica che la risposta sia basata sul contesto.
        """
        
        verification = {
            "has_citations": False,
            "citation_count": 0,
            "hallucination_markers_found": [],
            "warnings": []
        }
        
        # 1. Verifica presenza citazioni
        citation_pattern = r'\[Doc\s*\d+\]|\[DOC\s*\d+\]|\[Documento\s*\d+\]'
        citations = re.findall(citation_pattern, response, re.IGNORECASE)
        verification["citation_count"] = len(citations)
        verification["has_citations"] = len(citations) > 0
        
        # 2. Rileva marker di potenziale hallucination
        hallucination_markers = [
            (r'\bgeneralmente\b', "generalmente"),
            (r'\bdi solito\b', "di solito"),
            (r'\btipicamente\b', "tipicamente"),
            (r'\bin genere\b', "in genere"),
            (r'\bsecondo la mia conoscenza\b', "conoscenza esterna"),
            (r'\bper quanto ne so\b', "conoscenza esterna"),
            (r'\bcome sappiamo\b', "assunzione"),
            (r'\bè noto che\b', "assunzione"),
        ]
        
        for pattern, marker_name in hallucination_markers:
            if re.search(pattern, response, re.IGNORECASE):
                verification["hallucination_markers_found"].append(marker_name)
        
        # 3. Aggiungi warning se problemi rilevati
        if not verification["has_citations"]:
            verification["warnings"].append("Nessuna citazione [Doc N] trovata")
        
        if verification["hallucination_markers_found"]:
            verification["warnings"].append(
                f"Possibili hallucination: {', '.join(verification['hallucination_markers_found'])}"
            )
        
        return response, verification
    
    def _detect_stop_reason(self, tokens: torch.Tensor) -> str:
        """Rileva perché generazione si è fermata"""
        if len(tokens) == 0:
            return "empty"
        
        last_token = tokens[-1].item()
        
        if last_token in self.stop_token_ids:
            return "eos_token"
        elif len(tokens) >= self.config.max_new_tokens:
            return "max_length"
        else:
            return "unknown"


# ============================================================================
# FACTORY
# ============================================================================

def create_smart_generator(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    verbose: bool = False,
    factual_mode: bool = True
) -> SmartGenerator:
    """
    Factory per SmartGenerator con config ottimizzata.
    
    Args:
        model: Modello di generazione
        tokenizer: Tokenizer
        verbose: Se True, stampa debug info
        factual_mode: Se True, usa parametri ottimizzati per factual accuracy
    """
    if factual_mode:
        # Parametri bilanciati: factual ma con buona qualità linguistica
        config = SmartGenerationConfig(
            max_new_tokens=1024,
            min_new_tokens=30,
            temperature=0.3,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            do_sample=True,           # Sampling per qualità linguistica
            trim_to_complete_sentence=True,
            remove_repetitions=True,
            enable_self_verification=True,
            verbose=verbose
        )
    else:
        # Parametri per generazione più creativa
        config = SmartGenerationConfig(
            max_new_tokens=1024,
            min_new_tokens=30,
            temperature=0.5,
            top_p=0.92,
            top_k=60,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            do_sample=True,
            trim_to_complete_sentence=True,
            remove_repetitions=True,
            enable_self_verification=False,
            verbose=verbose
        )
    
    return SmartGenerator(model, tokenizer, config)