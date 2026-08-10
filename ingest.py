import os
import sys
import glob
import re
from pathlib import Path
from typing import List, Dict, Any

# Ensure UTF-8 stdout encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import frontmatter
import chromadb
from sentence_transformers import SentenceTransformer

# Constants
DATA_DIR = Path(__file__).parent / "data"
CHROMA_DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "think9_institutional_memory"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """
    Chunks document body into ~300-500 token blocks (~1200 chars) with overlap.
    Preserves paragraph breaks where possible.
    """
    text = text.strip()
    if not text:
        return []
    
    # Split by double newline to preserve paragraph boundaries
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = ""
    
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
            
        if len(current_chunk) + len(paragraph) + 2 <= chunk_size:
            if current_chunk:
                current_chunk += "\n\n" + paragraph
            else:
                current_chunk = paragraph
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # Handle case where a single paragraph is larger than chunk_size
            if len(paragraph) > chunk_size:
                start = 0
                while start < len(paragraph):
                    end = min(start + chunk_size, len(paragraph))
                    chunks.append(paragraph[start:end])
                    start += chunk_size - overlap
                current_chunk = ""
            else:
                current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)
        
    # If text produced no chunks (edge case), return full text
    return chunks if chunks else [text]

def parse_markdown_file(filepath: Path) -> Dict[str, Any]:
    """
    Parses frontmatter metadata and body text from a markdown file.
    """
    post = frontmatter.load(filepath)
    metadata = dict(post.metadata)
    
    # Extract brand from parent folder if not in metadata
    if "brand" not in metadata:
        metadata["brand"] = filepath.parent.name.capitalize()
    if "function" not in metadata:
        metadata["function"] = "general"
    if "date" not in metadata:
        metadata["date"] = "unknown"
    if "author" not in metadata:
        metadata["author"] = "unknown"
        
    # Standardize string format for Chroma metadata (Chroma requires str, int, float, bool)
    clean_metadata = {
        "brand": str(metadata.get("brand", "")),
        "function": str(metadata.get("function", "")).lower(),
        "date": str(metadata.get("date", "")),
        "author": str(metadata.get("author", "")),
        "filename": filepath.name,
        "file_path": str(filepath.relative_to(Path(__file__).parent))
    }
    
    return {
        "metadata": clean_metadata,
        "content": post.content
    }

def run_ingestion():
    print(f"🚀 Starting Think9 Brain Ingestion Pipeline...")
    print(f"📁 Source directory: {DATA_DIR}")
    print(f"💾 Vector store directory: {CHROMA_DB_DIR}")
    
    # Initialize Chroma client and embedding model
    print(f"🧠 Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    
    # Re-create collection to ensure clean state
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"🗑️ Cleaned existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    
    md_files = list(DATA_DIR.rglob("*.md"))
    print(f"📄 Found {len(md_files)} markdown documents across brands.")
    
    total_chunks = 0
    brand_stats: Dict[str, Dict[str, int]] = {}

    documents = []
    embeddings = []
    metadatas = []
    ids = []
    
    for filepath in md_files:
        parsed = parse_markdown_file(filepath)
        doc_meta = parsed["metadata"]
        brand = doc_meta["brand"]
        
        if brand not in brand_stats:
            brand_stats[brand] = {"files": 0, "chunks": 0}
        brand_stats[brand]["files"] += 1
        
        chunks = chunk_text(parsed["content"])
        
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_meta['brand']}_{filepath.stem}_chunk_{idx}"
            chunk_metadata = dict(doc_meta)
            chunk_metadata["chunk_index"] = idx
            chunk_metadata["total_chunks"] = len(chunks)
            
            documents.append(chunk)
            metadatas.append(chunk_metadata)
            ids.append(chunk_id)
            brand_stats[brand]["chunks"] += 1
            total_chunks += 1
            
    # Compute embeddings in batch
    if documents:
        print(f"⚡ Generating embeddings for {len(documents)} chunks...")
        chunk_embeddings = embedder.encode(documents, show_progress_bar=False).tolist()
        
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=chunk_embeddings,
            metadatas=metadatas
        )

    print("\n" + "="*50)
    print("📊 INGESTION SUMMARY REPORT")
    print("="*50)
    print(f"{'BRAND':<20} | {'DOCUMENTS':<10} | {'CHUNKS':<10}")
    print("-" * 50)
    for brand, stats in sorted(brand_stats.items()):
        print(f"{brand:<20} | {stats['files']:<10} | {stats['chunks']:<10}")
    print("-" * 50)
    print(f"{'TOTAL':<20} | {len(md_files):<10} | {total_chunks:<10}")
    print("="*50)
    print(f"✅ Think9 Brain ingestion complete! Database persisted at '{CHROMA_DB_DIR}'\n")

if __name__ == "__main__":
    run_ingestion()
