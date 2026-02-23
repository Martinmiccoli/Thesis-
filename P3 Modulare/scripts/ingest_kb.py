"""
Knowledge Base Ingestion Script
=================================
Preprocessing: carica KB, genera embeddings, crea indice FAISS, salva.

Usage:
    python ingest_kb.py --input kb_completa_content.jsonl --output kb_indexed
    python ingest_kb.py --input kb_chunked.jsonl --output kb_indexed --use-e5
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Dict
import numpy as np
import torch

from sentence_transformers import SentenceTransformer

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("⚠️  FAISS non disponibile, usa: pip install faiss-cpu")


def load_documents(path: str) -> List[Dict]:
    """Carica documenti da JSONL"""
    print(f"📚 Caricamento documenti da: {path}")
    
    documents = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            documents.append(json.loads(line))
    
    print(f"   ✓ {len(documents)} documenti caricati")
    return documents
    
def load_documents_markdown(path: str) -> List[Dict]:
    """Carica documenti da Markdown strutturato"""
    print(f"📚 Caricamento documenti da Markdown: {path}")
    
    import re
    
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    documents = []
    
    # Pattern per estrarre chunks
    chunk_pattern = re.compile(
        r'### Chunk \d+ \| `([a-f0-9]+)`\s*\n'
        r'(.*?)'
        r'\*\*Contenuto:\*\*\s*\n\n> (.*?)(?=\n---|\n### Chunk|\Z)',
        re.DOTALL
    )
    
    # Pattern per metadati
    doc_pattern = re.compile(r'## Documento: (.+?)\n\*\*Modulo:\*\* (\d+)')
    
    current_doc = None
    current_modulo = None
    
    # Trova tutti i documenti
    doc_matches = list(doc_pattern.finditer(content))
    
    for chunk_match in chunk_pattern.finditer(content):
        chunk_id = chunk_match.group(1)
        metadata_block = chunk_match.group(2)
        chunk_content = chunk_match.group(3).strip()
        
        # Trova il documento padre
        chunk_pos = chunk_match.start()
        for i, dm in enumerate(doc_matches):
            if dm.start() < chunk_pos:
                current_doc = dm.group(1)
                current_modulo = dm.group(2)
        
        # Estrai metadati dal blocco
        metadata = {'chunk_id': chunk_id}
        
        if current_doc:
            metadata['documento'] = current_doc
            metadata['modulo'] = int(current_modulo) if current_modulo else None
        
        # Speaker
        speaker_match = re.search(r'\*\*Speaker:\*\* (.+)', metadata_block)
        if speaker_match:
            metadata['speaker'] = speaker_match.group(1).strip()
        
        # Tipo
        tipo_match = re.search(r'\*\*Tipo:\*\* (.+)', metadata_block)
        if tipo_match:
            metadata['tipo'] = tipo_match.group(1).strip()
        
        # Topics
        topics_match = re.search(r'\*\*Topics:\*\* (.+)', metadata_block)
        if topics_match:
            metadata['topics'] = [t.strip() for t in topics_match.group(1).split(',')]
        
        # Paesi
        paesi_match = re.search(r'\*\*Paesi:\*\* (.+)', metadata_block)
        if paesi_match:
            metadata['paesi'] = [p.strip() for p in paesi_match.group(1).split(',')]
        
        # Keywords
        kw_match = re.search(r'\*\*Keywords:\*\* (.+)', metadata_block)
        if kw_match:
            metadata['keywords'] = [k.strip() for k in kw_match.group(1).split(',')]
        
        documents.append({
            'content': chunk_content,
            **metadata
        })
    
    print(f"   ✓ {len(documents)} chunks estratti")
    return documents

def generate_embeddings(
    documents: List[Dict],
    embedder: SentenceTransformer,
    use_e5_prefix: bool = True,
    batch_size: int = 32
) -> np.ndarray:
    """Genera embeddings per documenti"""
    print(f"\n🔄 Generazione embeddings...")
    
    # Estrai contenuti
    contents = []
    for doc in documents:
        content = doc.get('content', doc.get('text', ''))
        
        # E5 prefix
        if use_e5_prefix:
            content = f"passage: {content}"
        
        contents.append(content)
    
    # Generate
    start = time.time()
    embeddings = embedder.encode(
        contents,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=batch_size
    )
    elapsed = time.time() - start
    
    print(f"   ✓ {len(embeddings)} embeddings generati in {elapsed:.1f}s")
    print(f"   ✓ Dimensione: {embeddings.shape}")
    
    return embeddings


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Normalizza embeddings (per cosine similarity)"""
    print(f"\n🔧 Normalizzazione embeddings...")
    
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms
    
    print(f"   ✓ Embeddings normalizzati")
    return normalized


def create_faiss_index(
    embeddings: np.ndarray,
    use_gpu: bool = False
) -> 'faiss.Index':
    """Crea indice FAISS"""
    print(f"\n🚀 Creazione indice FAISS...")
    
    d = embeddings.shape[1]
    
    # Inner product (per embeddings normalizzati = cosine similarity)
    index = faiss.IndexFlatIP(d)
    
    # GPU (opzionale)
    if use_gpu and faiss.get_num_gpus() > 0:
        print(f"   ⚡ Trasferimento su GPU...")
        index = faiss.index_cpu_to_all_gpus(index)
    
    # Add vectors
    index.add(embeddings)
    
    print(f"   ✓ FAISS index pronto: {index.ntotal} vectors")
    return index


def save_index(
    documents: List[Dict],
    embeddings: np.ndarray,
    faiss_index,
    output_path: str
):
    """Salva indice + metadata su disco"""
    print(f"\n💾 Salvataggio indice...")
    
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Salva FAISS index
    if FAISS_AVAILABLE:
        # Transfer to CPU se era su GPU
        if hasattr(faiss_index, 'index'):
            cpu_index = faiss.index_gpu_to_cpu(faiss_index)
        else:
            cpu_index = faiss_index
        
        faiss.write_index(cpu_index, str(output_dir / "index.faiss"))
        print(f"   ✓ FAISS index salvato: {output_dir / 'index.faiss'}")
    
    # 2. Salva embeddings numpy (backup)
    np.save(output_dir / "embeddings.npy", embeddings)
    print(f"   ✓ Embeddings salvati: {output_dir / 'embeddings.npy'}")
    
    # 3. Salva documenti (metadata)
    with open(output_dir / "documents.jsonl", 'w', encoding='utf-8') as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')
    print(f"   ✓ Documenti salvati: {output_dir / 'documents.jsonl'}")
    
    # 4. Salva config
    config = {
        'num_documents': len(documents),
        'embedding_dim': embeddings.shape[1],
        'normalized': True,
        'use_faiss': FAISS_AVAILABLE,
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(output_dir / "config.json", 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    print(f"   ✓ Config salvato: {output_dir / 'config.json'}")


def main():
    parser = argparse.ArgumentParser(description="KB Ingestion & Indexing")
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path al file JSONL della KB'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='kb_indexed',
        help='Directory output per indice'
    )
    
    parser.add_argument(
        '--embedding-model',
        type=str,
        default='sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
        help='Modello embedding da usare'
    )
    
    parser.add_argument(
        '--use-e5',
        action='store_true',
        help='Usa E5 prefix (query:/passage:)'
    )
    
    parser.add_argument(
        '--no-normalize',
        action='store_true',
        help='Non normalizzare embeddings'
    )
    
    parser.add_argument(
        '--use-gpu',
        action='store_true',
        help='Usa GPU per FAISS index'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size per embedding generation'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        choices=['jsonl', 'markdown'],
        default=None,
        help='Formato input (auto-detect da estensione se non specificato)'
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("📦 KNOWLEDGE BASE INGESTION")
    print("="*80)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Embedding model: {args.embedding_model}")
    print(f"E5 prefix: {args.use_e5}")
    print(f"Normalize: {not args.no_normalize}")
    print(f"Use GPU: {args.use_gpu}")
    print("="*80)
    
    # 1. Carica documenti
    if args.input.endswith('.md') or args.format == 'markdown':
        documents = load_documents_markdown(args.input)
    else:
        documents = load_documents(args.input)
    
    # 2. Carica embedder
    print(f"\n🔡 Caricamento embedder...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(args.embedding_model)
    embedder.to(device)
    print(f"   ✓ Embedder caricato su {device}")
    
    # 3. Genera embeddings
    embeddings = generate_embeddings(
        documents,
        embedder,
        use_e5_prefix=args.use_e5,
        batch_size=args.batch_size
    )
    
    # 4. Normalizza (opzionale)
    if not args.no_normalize:
        embeddings = normalize_embeddings(embeddings)
    
    # 5. Crea FAISS index
    faiss_index = None
    if FAISS_AVAILABLE:
        faiss_index = create_faiss_index(embeddings, use_gpu=args.use_gpu)
    else:
        print("\n⚠️  FAISS non disponibile, salvo solo embeddings numpy")
    
    # 6. Salva
    save_index(documents, embeddings, faiss_index, args.output)
    
    print("\n" + "="*80)
    print("✅ INGESTION COMPLETATA")
    print("="*80)
    print(f"\n📁 Output directory: {args.output}/")
    print("   • index.faiss         - FAISS index")
    print("   • embeddings.npy      - Numpy embeddings")
    print("   • documents.jsonl     - Documenti originali")
    print("   • config.json         - Configurazione")
    print("\n💡 Per usare l'indice:")
    print(f"   retriever.load_index('{args.output}')")


if __name__ == "__main__":
    main()