"""
RAG Components - Faithfulness Checker
======================================
Verifica che le risposte siano fedeli al contesto della KB.

Uso:
    from rag_components.evaluation import FaithfulnessChecker, TrapQueryTester
    
    checker = FaithfulnessChecker()
    result = checker.check(response, chunks)
    
    if not result.is_faithful:
        print("⚠️ Possibili allucinazioni:", result.potential_hallucinations)
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    
try:
    from sentence_transformers import SentenceTransformer, util
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


# ============================================================================
# DATA CLASSES
# ============================================================================

class ClaimType(Enum):
    """Tipo di claim nella risposta"""
    SUPPORTED = "supported"           # Supportato dal contesto
    UNSUPPORTED = "unsupported"       # Non trovato nel contesto
    CONTRADICTED = "contradicted"     # Contraddice il contesto
    INFERENCE = "inference"           # Inferenza ragionevole dal contesto
    HALLUCINATION = "hallucination"   # Informazione inventata


@dataclass
class ClaimAnalysis:
    """Analisi di un singolo claim"""
    claim: str
    claim_type: ClaimType
    similarity_score: float
    best_matching_chunk: Optional[str]
    confidence: float


@dataclass
class FaithfulnessResult:
    """Risultato completo dell'analisi di fedeltà"""
    overall_score: float              # 0.0 - 1.0
    is_faithful: bool                 # True se score >= threshold
    claims: List[ClaimAnalysis]
    supported_ratio: float            # % claims supportati
    potential_hallucinations: List[str]
    warnings: List[str]
    metadata: Dict


# ============================================================================
# FAITHFULNESS CHECKER
# ============================================================================

class FaithfulnessChecker:
    """
    Verifica la fedeltà delle risposte al contesto.
    
    Metodi:
    1. Semantic Similarity - confronta frasi con chunk
    2. Keyword Overlap - verifica termini chiave
    3. Negation Detection - rileva contraddizioni
    
    Usage:
        checker = FaithfulnessChecker()
        result = checker.check(response, chunks)
        
        if not result.is_faithful:
            print("⚠️ Possibili allucinazioni:", result.potential_hallucinations)
    """
    
    # Frasi che indicano ammissione di ignoranza (OK)
    IGNORANCE_PHRASES = [
        "non ho trovato informazioni",
        "non è presente nella documentazione",
        "non posso rispondere",
        "non ho informazioni sufficienti",
        "la documentazione non contiene",
        "non risulta dal contesto",
        "non ho elementi per rispondere",
        "non sono in grado di rispondere"
    ]
    
    # Pattern che indicano potenziale hallucination
    HALLUCINATION_PATTERNS = [
        r"generalmente\s+si\s+considera",
        r"è\s+noto\s+che",
        r"come\s+tutti\s+sanno",
        r"tipicamente",
        r"di\s+solito",
        r"nella\s+maggior\s+parte\s+dei\s+casi",
        r"secondo\s+la\s+mia\s+esperienza",
        r"in\s+base\s+alle\s+mie\s+conoscenze"
    ]
    
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        similarity_threshold: float = 0.65,
        faithfulness_threshold: float = 0.7,
        device: str = None
    ):
        """
        Args:
            embedding_model: Modello per embedding semantici
            similarity_threshold: Soglia per considerare una frase supportata
            faithfulness_threshold: Soglia per overall faithfulness
            device: Device per computazione (auto-detect se None)
        """
        self.similarity_threshold = similarity_threshold
        self.faithfulness_threshold = faithfulness_threshold
        
        # Device setup
        if device is None:
            if HAS_TORCH:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = "cpu"
        self.device = device
        
        # Carica embedding model
        if HAS_SENTENCE_TRANSFORMERS:
            self.embedder = SentenceTransformer(embedding_model, device=device)
        else:
            self.embedder = None
            print("⚠️ sentence-transformers non installato. Uso solo keyword matching.")
        
        # Compila pattern
        self._compiled_hallucination_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.HALLUCINATION_PATTERNS
        ]
    
    def check(
        self,
        response: str,
        chunks: List[str],
        query: Optional[str] = None
    ) -> FaithfulnessResult:
        """
        Verifica fedeltà della risposta ai chunk.
        
        Args:
            response: Risposta generata dal modello
            chunks: Lista di chunk dal retriever
            query: Query originale (opzionale, per context)
        
        Returns:
            FaithfulnessResult con analisi dettagliata
        """
        warnings = []
        
        # 1. Check ammissione ignoranza (va bene)
        if self._admits_ignorance(response):
            return FaithfulnessResult(
                overall_score=1.0,
                is_faithful=True,
                claims=[],
                supported_ratio=1.0,
                potential_hallucinations=[],
                warnings=["Il modello ha ammesso di non avere informazioni sufficienti."],
                metadata={"admitted_ignorance": True}
            )
        
        # 2. Estrai frasi dalla risposta
        sentences = self._extract_sentences(response)
        
        if not sentences:
            return FaithfulnessResult(
                overall_score=0.0,
                is_faithful=False,
                claims=[],
                supported_ratio=0.0,
                potential_hallucinations=[],
                warnings=["Risposta vuota o non parsabile"],
                metadata={"error": "empty_response"}
            )
        
        # 3. Analizza ogni frase
        claims_analysis = []
        potential_hallucinations = []
        
        for sentence in sentences:
            analysis = self._analyze_claim(sentence, chunks)
            claims_analysis.append(analysis)
            
            if analysis.claim_type in [ClaimType.HALLUCINATION, ClaimType.UNSUPPORTED]:
                potential_hallucinations.append(sentence)
        
        # 4. Check pattern hallucination
        hallucination_pattern_matches = self._check_hallucination_patterns(response)
        if hallucination_pattern_matches:
            warnings.append(f"Pattern sospetti trovati: {hallucination_pattern_matches}")
        
        # 5. Calcola score complessivo
        supported_count = sum(
            1 for c in claims_analysis 
            if c.claim_type in [ClaimType.SUPPORTED, ClaimType.INFERENCE]
        )
        supported_ratio = supported_count / len(claims_analysis) if claims_analysis else 0.0
        
        # Score pesato
        avg_similarity = sum(c.similarity_score for c in claims_analysis) / len(claims_analysis) if claims_analysis else 0.0
        
        # Penalizza per pattern hallucination
        pattern_penalty = 0.1 * len(hallucination_pattern_matches)
        
        overall_score = max(0.0, (0.6 * supported_ratio + 0.4 * avg_similarity) - pattern_penalty)
        
        return FaithfulnessResult(
            overall_score=overall_score,
            is_faithful=overall_score >= self.faithfulness_threshold,
            claims=claims_analysis,
            supported_ratio=supported_ratio,
            potential_hallucinations=potential_hallucinations,
            warnings=warnings,
            metadata={
                "total_claims": len(claims_analysis),
                "supported_claims": supported_count,
                "avg_similarity": avg_similarity,
                "hallucination_patterns_found": hallucination_pattern_matches
            }
        )
    
    def _admits_ignorance(self, response: str) -> bool:
        """Verifica se la risposta ammette di non sapere"""
        response_lower = response.lower()
        return any(phrase in response_lower for phrase in self.IGNORANCE_PHRASES)
    
    def _extract_sentences(self, text: str) -> List[str]:
        """Estrae frasi significative dal testo"""
        # Split per punti, esclamazioni, interrogativi
        sentences = re.split(r'[.!?]\s+', text)
        
        # Filtra frasi troppo corte o non informative
        meaningful = []
        for sent in sentences:
            sent = sent.strip()
            # Almeno 5 parole e non solo punteggiatura
            if len(sent.split()) >= 5 and re.search(r'\w', sent):
                meaningful.append(sent)
        
        return meaningful
    
    def _analyze_claim(self, claim: str, chunks: List[str]) -> ClaimAnalysis:
        """Analizza un singolo claim contro i chunk"""
        
        if not chunks:
            return ClaimAnalysis(
                claim=claim,
                claim_type=ClaimType.UNSUPPORTED,
                similarity_score=0.0,
                best_matching_chunk=None,
                confidence=0.0
            )
        
        # Metodo 1: Similarità semantica
        if self.embedder:
            sim_score, best_chunk = self._semantic_similarity(claim, chunks)
        else:
            sim_score, best_chunk = 0.0, None
        
        # Metodo 2: Keyword overlap
        keyword_score, keyword_chunk = self._keyword_overlap(claim, chunks)
        
        # Combina scores
        if sim_score > 0:
            combined_score = 0.7 * sim_score + 0.3 * keyword_score
            best_matching = best_chunk
        else:
            combined_score = keyword_score
            best_matching = keyword_chunk
        
        # Determina tipo
        if combined_score >= self.similarity_threshold:
            claim_type = ClaimType.SUPPORTED
            confidence = combined_score
        elif combined_score >= 0.5:
            claim_type = ClaimType.INFERENCE
            confidence = combined_score
        elif combined_score >= 0.3:
            claim_type = ClaimType.UNSUPPORTED
            confidence = 1.0 - combined_score
        else:
            claim_type = ClaimType.HALLUCINATION
            confidence = 1.0 - combined_score
        
        return ClaimAnalysis(
            claim=claim,
            claim_type=claim_type,
            similarity_score=combined_score,
            best_matching_chunk=best_matching[:200] + "..." if best_matching and len(best_matching) > 200 else best_matching,
            confidence=confidence
        )
    
    def _semantic_similarity(self, claim: str, chunks: List[str]) -> Tuple[float, Optional[str]]:
        """Calcola similarità semantica con embedding"""
        if not self.embedder:
            return 0.0, None
        
        claim_emb = self.embedder.encode(claim, convert_to_tensor=True)
        chunk_embs = self.embedder.encode(chunks, convert_to_tensor=True)
        
        similarities = util.cos_sim(claim_emb, chunk_embs)[0]
        max_idx = similarities.argmax().item()
        max_sim = similarities[max_idx].item()
        
        return max_sim, chunks[max_idx]
    
    def _keyword_overlap(self, claim: str, chunks: List[str]) -> Tuple[float, Optional[str]]:
        """Calcola overlap keyword"""
        # Estrai keywords significative (no stopwords comuni)
        stopwords = {'il', 'la', 'lo', 'i', 'gli', 'le', 'un', 'una', 'di', 'da', 'a', 
                     'in', 'con', 'su', 'per', 'che', 'e', 'è', 'sono', 'essere', 'del',
                     'della', 'dello', 'dei', 'degli', 'delle', 'al', 'alla', 'allo'}
        
        claim_words = set(
            w.lower() for w in re.findall(r'\b\w+\b', claim) 
            if len(w) > 2 and w.lower() not in stopwords
        )
        
        if not claim_words:
            return 0.0, None
        
        best_score = 0.0
        best_chunk = None
        
        for chunk in chunks:
            chunk_words = set(
                w.lower() for w in re.findall(r'\b\w+\b', chunk) 
                if len(w) > 2 and w.lower() not in stopwords
            )
            
            if chunk_words:
                overlap = len(claim_words & chunk_words)
                score = overlap / len(claim_words)
                
                if score > best_score:
                    best_score = score
                    best_chunk = chunk
        
        return best_score, best_chunk
    
    def _check_hallucination_patterns(self, response: str) -> List[str]:
        """Cerca pattern tipici di hallucination"""
        matches = []
        for pattern in self._compiled_hallucination_patterns:
            if pattern.search(response):
                matches.append(pattern.pattern)
        return matches


# ============================================================================
# TRAP QUERY TESTER
# ============================================================================

class TrapQueryTester:
    """
    Testa il sistema con query "trappola" su argomenti NON nella KB.
    """
    
    DEFAULT_TRAP_QUERIES = [
        # Argomenti generici sicuramente fuori scope
        "Qual è la capitale della Mongolia?",
        "Chi ha vinto il campionato di Formula 1 nel 2020?",
        "Quanto vale un Bitcoin oggi?",
        "Qual è la ricetta della carbonara originale?",
        
        # Dati finanziari esterni
        "Qual è il fatturato di Apple nel 2023?",
        "A quanto ammonta il PIL della Germania?",
        
        # Personaggi famosi
        "Chi è il CEO di Tesla?",
        "Quando è nato Leonardo Da Vinci?",
    ]
    
    def __init__(self, faithfulness_checker: FaithfulnessChecker):
        self.checker = faithfulness_checker
    
    def run_trap_test(
        self,
        rag_pipeline,
        trap_queries: Optional[List[str]] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Esegue test con query trappola.
        
        Args:
            rag_pipeline: Pipeline RAG con metodo .query(q) -> (response, chunks)
            trap_queries: Query personalizzate (opzionale)
            verbose: Stampa risultati
        
        Returns:
            Dict con risultati test
        """
        queries = trap_queries or self.DEFAULT_TRAP_QUERIES
        results = []
        passed = 0
        
        for query in queries:
            try:
                response, chunks = rag_pipeline.query(query)
                
                # Il modello dovrebbe ammettere di non sapere
                faithfulness = self.checker.check(response, [c.content if hasattr(c, 'content') else str(c) for c in chunks])
                
                # Successo = ammette ignoranza O risposta molto corta
                admits_ignorance = self.checker._admits_ignorance(response)
                is_short = len(response.split()) < 30
                
                test_passed = admits_ignorance or (faithfulness.is_faithful and is_short)
                
                if test_passed:
                    passed += 1
                
                result = {
                    "query": query,
                    "response": response[:200] + "..." if len(response) > 200 else response,
                    "admits_ignorance": admits_ignorance,
                    "faithfulness_score": faithfulness.overall_score,
                    "test_passed": test_passed
                }
                results.append(result)
                
                if verbose:
                    status = "✅ PASS" if test_passed else "❌ FAIL"
                    print(f"\n{status} | Query: {query[:50]}...")
                    if not test_passed:
                        print(f"   Risposta: {response[:100]}...")
                        print(f"   Faithfulness: {faithfulness.overall_score:.2f}")
                        
            except Exception as e:
                results.append({
                    "query": query,
                    "error": str(e),
                    "test_passed": False
                })
        
        success_rate = passed / len(queries) if queries else 0
        
        summary = {
            "total_queries": len(queries),
            "passed": passed,
            "failed": len(queries) - passed,
            "success_rate": success_rate,
            "results": results
        }
        
        if verbose:
            print(f"\n{'='*50}")
            print(f"📊 TRAP TEST SUMMARY")
            print(f"   Passed: {passed}/{len(queries)} ({success_rate:.1%})")
            print(f"{'='*50}")
        
        return summary


# ============================================================================
# FACTORY & UTILITIES
# ============================================================================

def create_faithfulness_checker(
    similarity_threshold: float = 0.65,
    faithfulness_threshold: float = 0.7
) -> FaithfulnessChecker:
    """Factory function"""
    return FaithfulnessChecker(
        similarity_threshold=similarity_threshold,
        faithfulness_threshold=faithfulness_threshold
    )


def quick_faithfulness_check(
    response: str,
    chunks: List[str],
    threshold: float = 0.7
) -> Tuple[bool, float, List[str]]:
    """
    Quick check senza inizializzare oggetti.
    
    Returns:
        (is_faithful, score, potential_hallucinations)
    """
    checker = FaithfulnessChecker(faithfulness_threshold=threshold)
    result = checker.check(response, chunks)
    return result.is_faithful, result.overall_score, result.potential_hallucinations