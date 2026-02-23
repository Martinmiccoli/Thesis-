"""
PDF Knowledge Base Processor - Modular Pipeline
================================================
Sistema modulare per processare PDF e creare Knowledge Base ottimizzate.

Features:
- Rilevamento automatico struttura documento (trascrizione, report, manuale, ecc.)
- Strategie di chunking adattive per tipo documento
- Pulizia testo (filler words, ripetizioni, formattazione)
- Output compatibile con PropositionBasedChunker

Author: Martin Miccoli
Date: 2025
Version: 1.0
"""

import re
import json
import hashlib
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from abc import ABC, abstractmethod
from datetime import datetime


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Estrae testo da PDF usando pdfplumber, PyMuPDF o pypdf come fallback.
    """
    # Metodo 1: pdfplumber
    try:
        import pdfplumber
        full_text = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    full_text.append(text)
        if full_text:
            return '\n\n'.join(full_text)
    except ImportError:
        pass
    except Exception as e:
        print(f"⚠️ pdfplumber error: {e}")
    
    # Metodo 2: PyMuPDF (fitz)
    try:
        import fitz
        doc = fitz.open(pdf_path)
        full_text = []
        for page in doc:
            text = page.get_text()
            if text:
                full_text.append(text)
        doc.close()
        if full_text:
            return '\n\n'.join(full_text)
    except ImportError:
        pass
    except Exception as e:
        print(f"⚠️ PyMuPDF error: {e}")
    
    # Metodo 3: pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        full_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                full_text.append(text)
        if full_text:
            return '\n\n'.join(full_text)
    except ImportError:
        pass
    except Exception as e:
        print(f"⚠️ pypdf error: {e}")
    
    print("❌ Nessuna libreria PDF disponibile. Installa: pip install pdfplumber")
    return ""


# ============================================================================
# ENUMS & DATA STRUCTURES
# ============================================================================

class DocumentType(Enum):
    """Tipologie di documento supportate"""
    TRANSCRIPT = auto()      # Trascrizione video/audio con timestamp
    ACADEMIC_PAPER = auto()  # Paper accademico con abstract, sezioni
    REPORT = auto()          # Report strutturato con sezioni
    MANUAL = auto()          # Manuale tecnico/documentazione
    SLIDES = auto()          # Slide presentazione
    LEGAL = auto()           # Documento legale/normativo
    GENERIC = auto()         # Fallback generico


class ChunkingStrategy(Enum):
    """Strategie di chunking disponibili"""
    TIMESTAMP_BASED = auto()     # Per trascrizioni (split su timestamp)
    SECTION_BASED = auto()       # Per documenti strutturati (split su sezioni)
    SEMANTIC_BASED = auto()      # Per testo non strutturato (split semantico)
    PARAGRAPH_BASED = auto()     # Split per paragrafi
    SLIDING_WINDOW = auto()      # Finestra scorrevole con overlap


@dataclass
class DocumentMetadata:
    """Metadata estratti dal documento"""
    doc_type: DocumentType
    title: str
    language: str = "it"
    speakers: List[str] = field(default_factory=list)
    total_duration: Optional[str] = None  # Per trascrizioni
    num_pages: int = 0
    sections: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            'doc_type': self.doc_type.name,
            'title': self.title,
            'language': self.language,
            'speakers': self.speakers,
            'total_duration': self.total_duration,
            'num_pages': self.num_pages,
            'sections': self.sections,
            'keywords': self.keywords
        }


@dataclass
class TextSegment:
    """Segmento di testo estratto con contesto"""
    text: str
    start_marker: Optional[str] = None  # Es: timestamp, section title
    end_marker: Optional[str] = None
    speaker: Optional[str] = None
    page_num: Optional[int] = None
    segment_type: str = "content"  # content, intro, conclusion, etc.
    
    def to_dict(self) -> Dict:
        return {
            'text': self.text,
            'start_marker': self.start_marker,
            'end_marker': self.end_marker,
            'speaker': self.speaker,
            'page_num': self.page_num,
            'segment_type': self.segment_type
        }


@dataclass
class KBChunk:
    """Chunk finale per la Knowledge Base"""
    chunk_id: str
    content: str
    metadata: Dict
    source_segments: List[TextSegment] = field(default_factory=list)
    
    def to_kb_format(self) -> Dict:
        """Converte nel formato compatibile con proposition_chunker"""
        return {
            'id': self.chunk_id,
            'titolo': self.metadata.get('title', 'Untitled'),
            'specializzazione': self.metadata.get('specialization', 'General'),
            'introduzione': self.metadata.get('introduction', ''),
            'contenuto': self.content,
            'sezioni': [{
                'titolo': seg.start_marker or f"Segment {i}",
                'descrizione': seg.text,
                'dettagli': []
            } for i, seg in enumerate(self.source_segments)],
            'metadata': {
                'doc_type': self.metadata.get('doc_type'),
                'speakers': self.metadata.get('speakers', []),
                'timestamp_range': f"{self.source_segments[0].start_marker} - {self.source_segments[-1].end_marker}" 
                    if self.source_segments and self.source_segments[0].start_marker else None
            }
        }


# ============================================================================
# TEXT CLEANERS
# ============================================================================

class TextCleaner:
    """Pipeline di pulizia testo modulare"""
    
    # Filler words italiane (trascrizioni)
    ITALIAN_FILLERS = [
        r'\bum+\b', r'\buhm+\b', r'\beh+\b', r'\bahm+\b',
        r'\bmh+\b', r'\bmmh+\b', r'\bah+\b', r'\boh+\b',
        r'\bbeh\b', r'\becco\b(?=\s*,)', r'\binsomma\b(?=\s*,)',
        r'\bquindi\b(?=\s*,)', r'\bdiciam[oi]\b(?=\s+così)',
        r'\bcome\s+dire\b', r'\bcome\s+possiamo\s+dire\b',
    ]
    
    # Pattern per disfluenze da rimuovere
    DISFLUENCY_PATTERNS = [
        r'\b(\w+)-\s*\1\b',  # Ripetizioni con trattino (es: "um- um")
        r'\b(\w+)\s+\1\b',   # Ripetizioni semplici
        r'\.{2,}',           # Puntini sospensivi multipli
        r'\s{2,}',           # Spazi multipli
    ]
    
    def __init__(self, 
                 remove_fillers: bool = True,
                 remove_disfluencies: bool = True,
                 normalize_whitespace: bool = True,
                 fix_punctuation: bool = True):
        self.remove_fillers = remove_fillers
        self.remove_disfluencies = remove_disfluencies
        self.normalize_whitespace = normalize_whitespace
        self.fix_punctuation = fix_punctuation
    
    def clean(self, text: str) -> str:
        """Applica pipeline di pulizia completa"""
        
        if self.remove_fillers:
            text = self._remove_fillers(text)
        
        if self.remove_disfluencies:
            text = self._remove_disfluencies(text)
        
        if self.fix_punctuation:
            text = self._fix_punctuation(text)
        
        if self.normalize_whitespace:
            text = self._normalize_whitespace(text)
        
        return text.strip()
    
    def _remove_fillers(self, text: str) -> str:
        """Rimuove filler words"""
        for pattern in self.ITALIAN_FILLERS:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        return text
    
    def _remove_disfluencies(self, text: str) -> str:
        """Rimuove disfluenze (ripetizioni, interruzioni)"""
        for pattern in self.DISFLUENCY_PATTERNS:
            text = re.sub(pattern, ' ', text)
        return text
    
    def _fix_punctuation(self, text: str) -> str:
        """Corregge punteggiatura"""
        # Rimuovi virgole multiple
        text = re.sub(r',\s*,+', ',', text)
        # Spazio dopo punteggiatura
        text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
        # Rimuovi punteggiatura a inizio frase
        text = re.sub(r'^\s*[,;]', '', text)
        # Virgole prima di "e"/"o" opzionali (rimuovi se eccessive)
        text = re.sub(r',\s*(e|o|ma)\s*,', r' \1 ', text)
        return text
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalizza spazi bianchi preservando newline singoli"""
        # Rimuovi spazi multipli sulla stessa riga (non newline)
        text = re.sub(r'[^\S\n]+', ' ', text)
        # Normalizza newline multipli in doppi
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text


# ============================================================================
# DOCUMENT STRUCTURE ANALYZER
# ============================================================================

class DocumentAnalyzer:
    """Analizza struttura documento e rileva tipo"""
    
    # Pattern per timestamp (vari formati)
    TIMESTAMP_PATTERNS = [
        r'\[(\d{1,2}:\d{2}:\d{2})\]',      # [00:01:23]
        r'\((\d{1,2}:\d{2}:\d{2})\)',      # (00:01:23)
        r'(\d{1,2}:\d{2}:\d{2})',           # 00:01:23
        r'\[(\d{2}:\d{2})\]',               # [01:23]
    ]
    
    # Pattern per speaker
    SPEAKER_PATTERNS = [
        r'^(Speaker\s*\d*)\s*:',           # Speaker 1:
        r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*:',  # Nome Cognome:
        r'^\[([^\]]+)\]:',                  # [Nome]:
    ]
    
    # Pattern per sezioni
    SECTION_PATTERNS = [
        r'^#+\s+(.+)$',                     # Markdown headers
        r'^(\d+\.)+\s+(.+)$',               # 1.2.3 Numbered sections
        r'^([A-Z][A-Z\s]+)$',               # ALL CAPS TITLES
        r'^(Abstract|Introduction|Methods|Results|Discussion|Conclusion|References)',
    ]
    
    def analyze(self, text: str, num_pages: int = 1) -> Tuple[DocumentMetadata, DocumentType]:
        """
        Analizza testo e determina tipo documento + metadata.
        
        Returns:
            Tuple[DocumentMetadata, DocumentType]
        """
        
        # Conta pattern per determinare tipo
        timestamp_count = self._count_pattern_matches(text, self.TIMESTAMP_PATTERNS)
        speaker_count = self._count_pattern_matches(text, self.SPEAKER_PATTERNS)
        section_count = self._count_pattern_matches(text, self.SECTION_PATTERNS)
        
        # Estrai metadata
        speakers = self._extract_speakers(text)
        sections = self._extract_sections(text)
        title = self._extract_title(text)
        duration = self._extract_duration(text)
        language = self._detect_language(text)
        
        # Determina tipo
        doc_type = self._determine_type(
            timestamp_count=timestamp_count,
            speaker_count=speaker_count,
            section_count=section_count,
            has_abstract=self._has_abstract(text),
            num_pages=num_pages
        )
        
        metadata = DocumentMetadata(
            doc_type=doc_type,
            title=title,
            language=language,
            speakers=speakers,
            total_duration=duration,
            num_pages=num_pages,
            sections=sections
        )
        
        return metadata, doc_type
    
    def _count_pattern_matches(self, text: str, patterns: List[str]) -> int:
        """Conta match totali per lista pattern"""
        count = 0
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            count += len(matches)
        return count
    
    def _extract_speakers(self, text: str) -> List[str]:
        """Estrai speaker unici"""
        speakers = set()
        for pattern in self.SPEAKER_PATTERNS:
            matches = re.findall(pattern, text, re.MULTILINE)
            for match in matches:
                if isinstance(match, tuple):
                    match = match[0]
                speakers.add(match.strip())
        return list(speakers)
    
    def _extract_sections(self, text: str) -> List[str]:
        """Estrai titoli sezioni"""
        sections = []
        for pattern in self.SECTION_PATTERNS:
            matches = re.findall(pattern, text, re.MULTILINE)
            for match in matches:
                if isinstance(match, tuple):
                    match = match[-1]  # Prendi ultimo gruppo
                if len(match) > 3:  # Evita falsi positivi
                    sections.append(match.strip())
        return sections[:20]  # Max 20 sezioni
    
    def _extract_title(self, text: str) -> str:
        """Estrai titolo documento"""
        lines = text.split('\n')[:10]
        for line in lines:
            line = line.strip()
            # Skip linee vuote o troppo corte
            if len(line) < 5:
                continue
            # Skip timestamp
            if re.match(r'^\[?\d{1,2}:\d{2}', line):
                continue
            # Prima linea sostanziale è probabile titolo
            return line[:200]  # Max 200 chars
        return "Documento senza titolo"
    
    def _extract_duration(self, text: str) -> Optional[str]:
        """Estrai durata totale (per trascrizioni)"""
        timestamps = []
        for pattern in self.TIMESTAMP_PATTERNS:
            matches = re.findall(pattern, text)
            timestamps.extend(matches)
        
        if timestamps:
            return timestamps[-1]  # Ultimo timestamp = durata
        return None
    
    def _detect_language(self, text: str) -> str:
        """Rileva lingua dominante (semplificato)"""
        italian_markers = ['che', 'della', 'questo', 'sono', 'quindi', 'perché']
        english_markers = ['the', 'and', 'this', 'that', 'which', 'because']
        
        text_lower = text.lower()
        it_count = sum(text_lower.count(m) for m in italian_markers)
        en_count = sum(text_lower.count(m) for m in english_markers)
        
        return 'it' if it_count > en_count else 'en'
    
    def _has_abstract(self, text: str) -> bool:
        """Check se ha abstract"""
        return bool(re.search(r'\b(abstract|sommario|riassunto)\b', text, re.IGNORECASE))
    
    def _determine_type(self, 
                       timestamp_count: int,
                       speaker_count: int,
                       section_count: int,
                       has_abstract: bool,
                       num_pages: int) -> DocumentType:
        """Determina tipo documento basandosi su euristica"""
        
        # Trascrizione: molti timestamp + speaker
        if timestamp_count > 10 and speaker_count > 0:
            return DocumentType.TRANSCRIPT
        
        # Paper accademico: abstract + sezioni strutturate
        if has_abstract and section_count > 3:
            return DocumentType.ACADEMIC_PAPER
        
        # Documento legale: pattern specifici
        # (da implementare con pattern specifici)
        
        # Report: sezioni ma no abstract
        if section_count > 5:
            return DocumentType.REPORT
        
        # Slide: poche pagine, molto spazio bianco (euristica)
        if num_pages < 30 and section_count > num_pages:
            return DocumentType.SLIDES
        
        return DocumentType.GENERIC


# ============================================================================
# CHUNKING STRATEGIES
# ============================================================================

class ChunkingStrategyBase(ABC):
    """Classe base per strategie di chunking"""
    
    @abstractmethod
    def chunk(self, text: str, metadata: DocumentMetadata) -> List[TextSegment]:
        """Divide testo in segmenti"""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass


class TimestampChunkingStrategy(ChunkingStrategyBase):
    """
    Chunking basato su timestamp per trascrizioni.
    Versione corretta e robusta.
    """
    
    def __init__(self, 
                 interval_seconds: int = 180,
                 min_chunk_words: int = 100,
                 max_chunk_words: int = 800,
                 split_on_timestamp_change: bool = True):
        self.interval_seconds = interval_seconds
        self.min_chunk_words = min_chunk_words
        self.max_chunk_words = max_chunk_words
        self.split_on_timestamp_change = split_on_timestamp_change
        # Pattern per timestamp [HH:MM:SS] o [MM:SS]
        self.timestamp_pattern = re.compile(r'\[(\d{1,2}):(\d{2}):(\d{2})\]|\[(\d{2}):(\d{2})\]')
    
    @property
    def name(self) -> str:
        return "timestamp_based"
    
    def chunk(self, text: str, metadata: DocumentMetadata) -> List[TextSegment]:
        # 1. Estrae i blocchi basandosi sulla posizione dei timestamp nel testo
        timestamp_blocks = self._extract_timestamp_blocks(text)
        
        if not timestamp_blocks:
            return self._fallback_split(text)
        
        # 2. Raggruppa o divide i blocchi in base al numero di parole
        return self._force_word_split(timestamp_blocks)
    
    def _extract_timestamp_blocks(self, text: str) -> List[Dict]:
        """Estrae blocchi cercando i timestamp in tutto il testo (più robusto delle righe)"""
        blocks = []
        # Trova tutti i timestamp nel testo
        matches = list(self.timestamp_pattern.finditer(text))
        
        if not matches:
            return []

        # Gestione del testo prima del primo timestamp (es. speaker intro)
        if matches[0].start() > 0:
            pre_text = text[:matches[0].start()].strip()
            if pre_text:
                blocks.append({
                    'timestamp': None,
                    'text': pre_text,
                    'speaker': self._extract_speaker(pre_text)
                })

        for i, match in enumerate(matches):
            current_ts = match.group(0)
            start_pos = match.end()
            
            # Il testo di questo blocco va dalla fine di questo timestamp 
            # all'inizio del prossimo (o fine file)
            if i + 1 < len(matches):
                end_pos = matches[i+1].start()
            else:
                end_pos = len(text)
            
            block_content = text[start_pos:end_pos].strip()
            
            # Cerca lo speaker all'interno del blocco o subito prima
            speaker = self._extract_speaker(block_content)
            
            blocks.append({
                'timestamp': current_ts,
                'text': block_content,
                'speaker': speaker
            })
            
        return blocks

    def _extract_speaker(self, text_chunk: str) -> Optional[str]:
        """Tenta di estrarre lo speaker dall'inizio del testo"""
        # Cerca pattern tipo "Speaker 1:" o "Mario Rossi:" all'inizio
        match = re.match(r'^(Speaker\s*\d*|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*:', text_chunk)
        if match:
            return match.group(1)
        return None
    
    def _force_word_split(self, blocks: List[Dict]) -> List[TextSegment]:
        """Raggruppa blocchi piccoli o splitta blocchi enormi"""
        segments = []
        current_buffer = []
        current_words = 0
        
        for block in blocks:
            block_text = block['text']
            block_words = len(block_text.split())
            
            # CASO 1: Il singolo blocco è GIGANTE (più del limite max)
            # Bisogna splittarlo internamente
            if block_words > self.max_chunk_words:
                # Prima svuota il buffer corrente se esiste
                if current_buffer:
                    segments.append(self._create_segment_from_buffer(current_buffer))
                    current_buffer = []
                    current_words = 0
                
                # Splitta il blocco gigante in parti più piccole
                sub_segments = self._split_large_block(block)
                segments.extend(sub_segments)
                continue

            # CASO 2: Aggiungere questo blocco farebbe superare il limite
            if current_words + block_words > self.max_chunk_words and current_buffer:
                segments.append(self._create_segment_from_buffer(current_buffer))
                current_buffer = []
                current_words = 0
            
            current_buffer.append(block)
            current_words += block_words
        
        # Flush finale
        if current_buffer:
            segments.append(self._create_segment_from_buffer(current_buffer))
        
        return segments

    def _create_segment_from_buffer(self, buffer_blocks: List[Dict]) -> TextSegment:
        """Helper per creare un segmento da una lista di blocchi"""
        full_text = '\n\n'.join(b['text'] for b in buffer_blocks if b['text'])
        
        # Trova il primo speaker non nullo
        speaker = next((b['speaker'] for b in buffer_blocks if b.get('speaker')), None)
        
        # Trova range temporale
        start = next((b['timestamp'] for b in buffer_blocks if b.get('timestamp')), None)
        end = next((b['timestamp'] for b in reversed(buffer_blocks) if b.get('timestamp')), None)
        
        return TextSegment(
            text=full_text,
            start_marker=start,
            end_marker=end,
            speaker=speaker
        )

    def _split_large_block(self, block: Dict) -> List[TextSegment]:
        """Divide un singolo blocco di testo troppo lungo in più segmenti"""
        words = block['text'].split()
        chunks = []
        current_chunk_words = []
        
        for word in words:
            current_chunk_words.append(word)
            if len(current_chunk_words) >= self.max_chunk_words:
                text_part = ' '.join(current_chunk_words)
                chunks.append(TextSegment(
                    text=text_part,
                    start_marker=block['timestamp'],  # Mantieni lo stesso timestamp
                    end_marker=block['timestamp'],
                    speaker=block.get('speaker'),
                    segment_type="split_part"
                ))
                current_chunk_words = []
        
        if current_chunk_words:
            text_part = ' '.join(current_chunk_words)
            chunks.append(TextSegment(
                text=text_part,
                start_marker=block['timestamp'],
                end_marker=block['timestamp'],
                speaker=block.get('speaker'),
                segment_type="split_part"
            ))
        return chunks
    
    def _fallback_split(self, text: str) -> List[TextSegment]:
        """Fallback base (invariato)"""
        paragraphs = re.split(r'\n\s*\n', text)
        segments = []
        current_text = []
        current_words = 0
        
        for para in paragraphs:
            para_words = len(para.split())
            if current_words + para_words > self.max_chunk_words and current_text:
                segments.append(TextSegment(text='\n\n'.join(current_text), segment_type="paragraph_group"))
                current_text = []
                current_words = 0
            current_text.append(para)
            current_words += para_words
            
        if current_text:
            segments.append(TextSegment(text='\n\n'.join(current_text), segment_type="paragraph_group"))
        return segments
    
    def _parse_timestamp(self, ts_str: str) -> int:
        """Converte timestamp in secondi"""
        if not ts_str:
            return 0
        
        # Pattern HH:MM:SS
        match = re.search(r'\[?(\d{1,2}):(\d{2}):(\d{2})\]?', ts_str)
        if match:
            h, m, s = int(match.group(1)), int(match.group(2)), int(match.group(3))
            return h * 3600 + m * 60 + s
        
        # Pattern MM:SS
        match = re.search(r'\[?(\d{2}):(\d{2})\]?', ts_str)
        if match:
            m, s = int(match.group(1)), int(match.group(2))
            return m * 60 + s
        
        return 0
    
    def _timestamp_to_seconds(self, ts_str: str) -> int:
        """Converte stringa timestamp in secondi"""
        return self._parse_timestamp(ts_str)


class SectionChunkingStrategy(ChunkingStrategyBase):
    """Chunking basato su sezioni per documenti strutturati"""
    
    SECTION_MARKERS = [
        r'^#+\s+(.+)$',
        r'^(\d+\.)+\s+(.+)$',
        r'^([A-Z][A-Z\s]{3,})$',
    ]
    
    def __init__(self, 
                 min_section_words: int = 50,
                 merge_short_sections: bool = True):
        self.min_section_words = min_section_words
        self.merge_short_sections = merge_short_sections
    
    @property
    def name(self) -> str:
        return "section_based"
    
    def chunk(self, text: str, metadata: DocumentMetadata) -> List[TextSegment]:
        """Divide per sezioni"""
        
        segments = []
        current_section_title = "Introduzione"
        current_section_text = []
        
        lines = text.split('\n')
        
        for line in lines:
            # Check se è header di sezione
            is_section = False
            for pattern in self.SECTION_MARKERS:
                match = re.match(pattern, line.strip())
                if match:
                    # Chiudi sezione precedente
                    if current_section_text:
                        segment_text = '\n'.join(current_section_text)
                        segments.append(TextSegment(
                            text=segment_text,
                            start_marker=current_section_title,
                            segment_type="section"
                        ))
                    
                    # Nuova sezione
                    current_section_title = match.group(1) if match.groups() else line.strip()
                    current_section_text = []
                    is_section = True
                    break
            
            if not is_section and line.strip():
                current_section_text.append(line)
        
        # Ultima sezione
        if current_section_text:
            segment_text = '\n'.join(current_section_text)
            segments.append(TextSegment(
                text=segment_text,
                start_marker=current_section_title,
                segment_type="section"
            ))
        
        # Merge sezioni corte se richiesto
        if self.merge_short_sections:
            segments = self._merge_short_segments(segments)
        
        return segments
    
    def _merge_short_segments(self, segments: List[TextSegment]) -> List[TextSegment]:
        """Unisci sezioni troppo corte con la successiva"""
        merged = []
        buffer_segment = None
        
        for seg in segments:
            word_count = len(seg.text.split())
            
            if word_count < self.min_section_words:
                if buffer_segment:
                    # Merge con buffer
                    buffer_segment.text += f"\n\n{seg.start_marker}\n{seg.text}"
                else:
                    buffer_segment = seg
            else:
                if buffer_segment:
                    # Prepend buffer
                    seg.text = f"{buffer_segment.start_marker}\n{buffer_segment.text}\n\n{seg.text}"
                    buffer_segment = None
                merged.append(seg)
        
        # Flush buffer
        if buffer_segment:
            if merged:
                merged[-1].text += f"\n\n{buffer_segment.start_marker}\n{buffer_segment.text}"
            else:
                merged.append(buffer_segment)
        
        return merged


class SemanticChunkingStrategy(ChunkingStrategyBase):
    """Chunking semantico per testo non strutturato (basato su paragrafi + coerenza)"""
    
    def __init__(self,
                 target_words: int = 300,
                 max_words: int = 600,
                 min_words: int = 100):
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words
    
    @property
    def name(self) -> str:
        return "semantic_based"
    
    def chunk(self, text: str, metadata: DocumentMetadata) -> List[TextSegment]:
        """Divide in chunks di dimensione target basandosi su paragrafi"""
        
        # Split per paragrafi (doppio newline)
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        segments = []
        current_chunk = []
        current_word_count = 0
        
        for para in paragraphs:
            para_words = len(para.split())
            
            # Se aggiungere questo paragrafo supera max, chiudi chunk
            if current_word_count + para_words > self.max_words and current_chunk:
                segment_text = '\n\n'.join(current_chunk)
                segments.append(TextSegment(
                    text=segment_text,
                    segment_type="paragraph_group"
                ))
                current_chunk = []
                current_word_count = 0
            
            current_chunk.append(para)
            current_word_count += para_words
            
            # Se raggiunto target e c'è break naturale, chiudi
            if current_word_count >= self.target_words:
                segment_text = '\n\n'.join(current_chunk)
                segments.append(TextSegment(
                    text=segment_text,
                    segment_type="paragraph_group"
                ))
                current_chunk = []
                current_word_count = 0
        
        # Flush rimanente
        if current_chunk:
            segment_text = '\n\n'.join(current_chunk)
            if len(segment_text.split()) >= self.min_words:
                segments.append(TextSegment(
                    text=segment_text,
                    segment_type="paragraph_group"
                ))
            elif segments:
                # Merge con ultimo
                segments[-1].text += '\n\n' + segment_text
        
        return segments


# ============================================================================
# STRATEGY SELECTOR
# ============================================================================

class ChunkingStrategySelector:
    """Seleziona strategia ottimale basandosi su tipo documento"""
    
    STRATEGY_MAP = {
        DocumentType.TRANSCRIPT: TimestampChunkingStrategy,
        DocumentType.ACADEMIC_PAPER: SectionChunkingStrategy,
        DocumentType.REPORT: SectionChunkingStrategy,
        DocumentType.MANUAL: SectionChunkingStrategy,
        DocumentType.SLIDES: SectionChunkingStrategy,
        DocumentType.LEGAL: SectionChunkingStrategy,
        DocumentType.GENERIC: SemanticChunkingStrategy,
    }
    
    @classmethod
    def select(cls, doc_type: DocumentType, **kwargs) -> ChunkingStrategyBase:
        """
        Seleziona e configura strategia ottimale.
        
        Args:
            doc_type: Tipo documento rilevato
            **kwargs: Parametri per configurare strategia
        
        Returns:
            Istanza di strategia configurata
        """
        strategy_class = cls.STRATEGY_MAP.get(doc_type, SemanticChunkingStrategy)
        
        # Configurazione custom per tipo
        if doc_type == DocumentType.TRANSCRIPT:
            return strategy_class(
                interval_seconds=kwargs.get('interval_seconds', 180),
                min_chunk_words=kwargs.get('min_chunk_words', 100),
                max_chunk_words=kwargs.get('max_chunk_words', 800)
            )
        elif doc_type in [DocumentType.ACADEMIC_PAPER, DocumentType.REPORT]:
            return strategy_class(
                min_section_words=kwargs.get('min_section_words', 50),
                merge_short_sections=kwargs.get('merge_short_sections', True)
            )
        else:
            return strategy_class(
                target_words=kwargs.get('target_words', 300),
                max_words=kwargs.get('max_words', 600),
                min_words=kwargs.get('min_words', 100)
            )


# ============================================================================
# MAIN PROCESSOR
# ============================================================================

class PDFKBProcessor:
    """
    Pipeline principale: PDF → Analisi → Pulizia → Chunking → KB
    """
    
    def __init__(self,
                 cleaner: Optional[TextCleaner] = None,
                 analyzer: Optional[DocumentAnalyzer] = None,
                 output_format: str = "jsonl",
                 specialization: str = "General"):
        """
        Args:
            cleaner: TextCleaner instance (o usa default)
            analyzer: DocumentAnalyzer instance (o usa default)
            output_format: "jsonl" o "json"
            specialization: Tag specializzazione per KB
        """
        self.cleaner = cleaner or TextCleaner()
        self.analyzer = analyzer or DocumentAnalyzer()
        self.output_format = output_format
        self.specialization = specialization
    
    def process(self, 
                text: str,
                title: str = "Documento",
                num_pages: int = 1,
                strategy_override: Optional[ChunkingStrategyBase] = None,
                clean_text: bool = True,
                **strategy_kwargs) -> Tuple[List[KBChunk], DocumentMetadata]:
        """
        Processa testo e genera chunks per KB.
        
        Args:
            text: Testo estratto da PDF
            title: Titolo documento
            num_pages: Numero pagine
            strategy_override: Forza strategia specifica (opzionale)
            clean_text: Se True, applica pulizia
            **strategy_kwargs: Parametri extra per strategia
        
        Returns:
            Tuple[List[KBChunk], DocumentMetadata]
        """
        
        print(f"\n{'='*60}")
        print(f"PDF KB PROCESSOR")
        print(f"{'='*60}")
        
        # 1. Analizza struttura
        print(f"\n📊 Analisi struttura documento...")
        metadata, doc_type = self.analyzer.analyze(text, num_pages)
        metadata.title = title
        
        print(f"   Tipo rilevato: {doc_type.name}")
        print(f"   Lingua: {metadata.language}")
        print(f"   Speaker: {metadata.speakers}")
        print(f"   Durata: {metadata.total_duration}")
        
        # 2. Pulizia testo
        if clean_text:
            print(f"\n🧹 Pulizia testo...")
            original_len = len(text)
            text = self.cleaner.clean(text)
            cleaned_len = len(text)
            reduction = (1 - cleaned_len/original_len) * 100
            print(f"   Riduzione: {reduction:.1f}% ({original_len} → {cleaned_len} chars)")
        
        # 3. Seleziona strategia
        if strategy_override:
            strategy = strategy_override
            print(f"\n🎯 Strategia (override): {strategy.name}")
        else:
            strategy = ChunkingStrategySelector.select(doc_type, **strategy_kwargs)
            print(f"\n🎯 Strategia selezionata: {strategy.name}")
        
        # 4. Chunking
        print(f"\n✂️  Chunking in corso...")
        segments = strategy.chunk(text, metadata)
        print(f"   Segmenti creati: {len(segments)}")
        
        # 5. Crea KB chunks
        print(f"\n📦 Creazione KB chunks...")
        kb_chunks = []
        
        for i, segment in enumerate(segments):
            chunk_id = f"{self._generate_id(title)}_{i:03d}"
            
            kb_chunk = KBChunk(
                chunk_id=chunk_id,
                content=segment.text,
                metadata={
                    'title': f"{title} - Parte {i+1}",
                    'specialization': self.specialization,
                    'doc_type': doc_type.name,
                    'speakers': metadata.speakers,
                    'timestamp': segment.start_marker,
                    'introduction': f"Segmento {i+1}/{len(segments)} - {segment.start_marker or ''}"
                },
                source_segments=[segment]
            )
            kb_chunks.append(kb_chunk)
        
        # Stats
        print(f"\n📈 Statistiche:")
        word_counts = [len(c.content.split()) for c in kb_chunks]
        print(f"   Chunks totali: {len(kb_chunks)}")
        print(f"   Parole/chunk: {sum(word_counts)/len(word_counts):.0f} media")
        print(f"   Range: {min(word_counts)} - {max(word_counts)} parole")
        
        return kb_chunks, metadata
    
    def save_kb(self, 
                chunks: List[KBChunk], 
                output_path: str,
                metadata: Optional[DocumentMetadata] = None):
        """
        Salva KB su file.
        
        Args:
            chunks: Lista KBChunk
            output_path: Path output
            metadata: Metadata documento (opzionale, per header)
        """
        
        print(f"\n💾 Salvataggio KB: {output_path}")
        
        if self.output_format == "jsonl":
            with open(output_path, 'w', encoding='utf-8') as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk.to_kb_format(), ensure_ascii=False) + '\n')
        else:
            output = {
                'metadata': metadata.to_dict() if metadata else {},
                'chunks': [chunk.to_kb_format() for chunk in chunks]
            }
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
        
        print(f"   ✓ Salvato {len(chunks)} chunks")
    
    def _generate_id(self, title: str) -> str:
        """Genera ID univoco da titolo"""
        clean_title = re.sub(r'[^a-zA-Z0-9]', '_', title.lower())[:30]
        hash_suffix = hashlib.md5(title.encode()).hexdigest()[:6]
        return f"{clean_title}_{hash_suffix}"


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def process_pdf_to_kb(
    pdf_text: str,
    title: str = "Documento",
    output_path: str = "kb_output.jsonl",
    specialization: str = "General",
    clean_text: bool = True,
    **kwargs
) -> Tuple[str, DocumentMetadata]:
    """
    Funzione convenience per processare PDF e creare KB.
    
    Args:
        pdf_text: Testo estratto da PDF
        title: Titolo documento
        output_path: Path output KB
        specialization: Tag specializzazione
        clean_text: Se applicare pulizia
        **kwargs: Parametri extra (interval_seconds, min_chunk_words, ecc.)
    
    Returns:
        Tuple[output_path, metadata]
    """
    
    processor = PDFKBProcessor(specialization=specialization)
    chunks, metadata = processor.process(
        text=pdf_text,
        title=title,
        clean_text=clean_text,
        **kwargs
    )
    processor.save_kb(chunks, output_path, metadata)
    
    return output_path, metadata


# ============================================================================
# CLI
# ============================================================================

def main():
    """CLI principale"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="PDF to Knowledge Base Processor"
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Path al file di testo estratto da PDF'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='kb_output.jsonl',
        help='Path output KB'
    )
    
    parser.add_argument(
        '--title', '-t',
        type=str,
        default='Documento',
        help='Titolo documento'
    )
    
    parser.add_argument(
        '--specialization', '-s',
        type=str,
        default='General',
        help='Tag specializzazione'
    )
    
    parser.add_argument(
        '--no-clean',
        action='store_true',
        help='Disabilita pulizia testo'
    )
    
    parser.add_argument(
        '--strategy',
        choices=['timestamp', 'section', 'semantic'],
        default=None,
        help='Forza strategia specifica'
    )
    
    parser.add_argument(
        '--interval',
        type=int,
        default=180,
        help='Intervallo in secondi per chunking timestamp (default: 180)'
    )
    
    args = parser.parse_args()
    
    # Leggi input (supporta PDF e testo)
    input_path = args.input
    
    if input_path.lower().endswith('.pdf'):
        text = extract_text_from_pdf(input_path)
        if not text:
            print("❌ Errore: impossibile estrarre testo dal PDF")
            sys.exit(1)
    else:
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()
    
    # Strategy override
    strategy = None
    if args.strategy == 'timestamp':
        strategy = TimestampChunkingStrategy(interval_seconds=args.interval)
    elif args.strategy == 'section':
        strategy = SectionChunkingStrategy()
    elif args.strategy == 'semantic':
        strategy = SemanticChunkingStrategy()
    
    # Process
    processor = PDFKBProcessor(specialization=args.specialization)
    chunks, metadata = processor.process(
        text=text,
        title=args.title,
        clean_text=not args.no_clean,
        strategy_override=strategy,
        interval_seconds=args.interval
    )
    
    processor.save_kb(chunks, args.output, metadata)
    
    print(f"\n🎉 Completato! Output: {args.output}")


if __name__ == "__main__":
    main()