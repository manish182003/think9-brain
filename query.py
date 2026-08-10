import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure UTF-8 stdout encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import chromadb
from sentence_transformers import SentenceTransformer

# Constants
CHROMA_DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "think9_institutional_memory"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.35  # Minimum similarity to avoid hallucination

LEGAL_KEYWORDS = {
    "legal", "compliance", "fssai", "regulation", "regulatory", "bis", 
    "metrology", "lawsuit", "contract", "patent", "trademark", "disclosure", 
    "gdpr", "privacy", "court", "attorney", "counsel", "liability"
}

# Standard brand name normalization map
BRAND_CASE_MAP = {
    "nutrikid": "NutriKid",
    "paribites": "PariBites",
    "urbanthread": "UrbanThread",
    "zenglow": "ZenGlow"
}

_embedder = None
_chroma_client = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder

def get_chroma_collection():
    global _chroma_client
    if not CHROMA_DB_DIR.exists():
        raise RuntimeError(f"Vector store not found at '{CHROMA_DB_DIR}'. Please run 'python ingest.py' first.")
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    return _chroma_client.get_collection(name=COLLECTION_NAME)

def format_source_item(doc_text: str, meta: Dict[str, Any], similarity: float) -> Dict[str, Any]:
    """Helper to ensure source objects ALWAYS have a uniform dictionary structure."""
    return {
        "brand": str(meta.get("brand", "Unknown Brand")),
        "filename": str(meta.get("filename", "document.md")),
        "function": str(meta.get("function", "general")),
        "author": str(meta.get("author", "Unknown Author")),
        "date": str(meta.get("date", "Unknown Date")),
        "similarity": round(float(similarity), 4),
        "chunk_text": str(doc_text)
    }

def detect_legal_compliance_context(query: str, chunks: List[Dict[str, Any]]) -> bool:
    """Checks if query or retrieved chunks touch legal/compliance domain."""
    query_words = set(query.lower().split())
    if query_words.intersection(LEGAL_KEYWORDS):
        return True
    
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        if meta.get("function", "").lower() == "legal":
            return True
        text = chunk.get("document", "").lower()
        if any(kw in text for kw in LEGAL_KEYWORDS):
            return True
            
    return False

def call_anthropic_llm(query: str, chunks: List[Dict[str, Any]], api_key: str) -> str:
    """Synthesizes grounded response using Anthropic Claude API."""
    import anthropic
    
    context_str = ""
    for idx, c in enumerate(chunks, 1):
        meta = c["metadata"]
        citation = f"[Doc {idx}: {meta.get('filename')} | Brand: {meta.get('brand')} | Function: {meta.get('function')} | Author: {meta.get('author')} | Date: {meta.get('date')}]"
        context_str += f"{citation}\n{c['document']}\n\n"
        
    prompt = f"""You are "Think9 Brain", the central AI institutional memory assistant for Think9's 30+ consumer brands.

Answer the user's query based ONLY on the provided institutional context documents below. 

USER QUERY:
{query}

INSTITUTIONAL CONTEXT DOCUMENTS:
{context_str}

RULES:
1. Ground every statement in the context documents.
2. In-text citations are MANDATORY. Cite sources after each statement using the format: [Brand: <brand> | Doc: <filename> | Author: <author> | Date: <date>].
3. Be concise, direct, and executive-ready. Highlight operational implications across brands where relevant.
4. Do NOT introduce external facts or assumptions.
"""

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text

def synthesize_local_fallback(query: str, chunks: List[Dict[str, Any]]) -> str:
    """
    Grounded local synthesizer when Anthropic API key is not present in environment.
    Directly extracts and formats relevant statements with explicit citations.
    """
    header = "### 🧠 Institutional Memory Retrieval Summary\n"
    body_parts = []
    
    for idx, c in enumerate(chunks, 1):
        meta = c["metadata"]
        brand = meta.get("brand", "Unknown Brand")
        filename = meta.get("filename", "document.md")
        author = meta.get("author", "Unknown Author")
        date = meta.get("date", "Unknown Date")
        func = str(meta.get("function", "general")).upper()
        
        citation = f"**[Brand: {brand} | Doc: {filename} | Function: {func} | Author: {author} | Date: {date}]**"
        doc_text = c['document'].strip()
        
        body_parts.append(f"#### Source {idx}: {citation}\n{doc_text}\n")
        
    summary = f"\n---\n*Synthesis based on {len(chunks)} relevant institutional record(s) retrieved from vector index.*"
    return header + "\n".join(body_parts) + summary

def query_brain(
    query_text: str,
    brand_filter: Optional[str] = None,
    function_filter: Optional[str] = None,
    top_k: int = 4
) -> Dict[str, Any]:
    """
    Core RAG query function for Think9 Brain. Handles all edge cases gracefully.
    """
    if not query_text or not query_text.strip():
        return {
            "query": "",
            "answer": "Please enter a valid question to search institutional memory.",
            "confidence_score": 0.0,
            "confidence_label": "Low",
            "flag_human_review": False,
            "flag_reason": "Empty query",
            "sources": []
        }

    collection = get_chroma_collection()
    embedder = get_embedder()
    
    query_vector = embedder.encode(query_text.strip()).tolist()
    
    # Build Chroma metadata filter
    filter_conditions = []
    if brand_filter and brand_filter.strip().lower() not in ("all", ""):
        b_clean = brand_filter.strip().lower()
        normalized_brand = BRAND_CASE_MAP.get(b_clean, brand_filter.strip())
        filter_conditions.append({"brand": normalized_brand})
        
    if function_filter and function_filter.strip().lower() not in ("all", ""):
        filter_conditions.append({"function": function_filter.strip().lower()})
        
    where_clause = {}
    if len(filter_conditions) == 1:
        where_clause = filter_conditions[0]
    elif len(filter_conditions) > 1:
        where_clause = {"$and": filter_conditions}

        
    query_kwargs = {
        "query_embeddings": [query_vector],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"]
    }
    if where_clause:
        query_kwargs["where"] = where_clause
        
    try:
        results = collection.query(**query_kwargs)
    except Exception as e:
        # Handle edge case where Chroma metadata filter finds zero matching docs
        return {
            "query": query_text,
            "answer": f"❌ No institutional memory documents found matching brand filter '{brand_filter}' and function filter '{function_filter}'.",
            "confidence_score": 0.0,
            "confidence_label": "Low",
            "flag_human_review": False,
            "flag_reason": "No metadata matches",
            "sources": []
        }
    
    documents = results.get("documents", [[]])[0] if results.get("documents") else []
    metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
    distances = results.get("distances", [[]])[0] if results.get("distances") else []
    
    if not documents:
        return {
            "query": query_text,
            "answer": "❌ No relevant institutional memory documents found matching the filter criteria.",
            "confidence_score": 0.0,
            "confidence_label": "Low",
            "flag_human_review": False,
            "flag_reason": "No results retrieved",
            "sources": []
        }
        
    retrieved_chunks = []
    sources = []
    max_sim = 0.0
    
    for doc, meta, dist in zip(documents, metadatas, distances):
        # Convert cosine distance to cosine similarity
        sim = max(0.0, min(1.0, 1.0 - dist))
        if sim > max_sim:
            max_sim = sim
            
        retrieved_chunks.append({
            "document": doc,
            "metadata": meta,
            "distance": dist,
            "similarity": sim
        })
        sources.append(format_source_item(doc, meta, sim))
        
    # Check similarity threshold cutoff to prevent hallucinations
    if max_sim < SIMILARITY_THRESHOLD:
        return {
            "query": query_text,
            "answer": f"⚠️ No sufficiently relevant institutional memory found matching your query (Max similarity: {max_sim:.1%}, threshold: {SIMILARITY_THRESHOLD:.1%}). Please refine your query or clear filters.",
            "confidence_score": max_sim,
            "confidence_label": "Low",
            "flag_human_review": True,
            "flag_reason": "Retrieval score below relevance threshold",
            "sources": sources
        }
        
    # Confidence Level
    if max_sim >= 0.70:
        confidence_label = "High"
    elif max_sim >= 0.50:
        confidence_label = "Medium"
    else:
        confidence_label = "Low"
        
    # Legal/Compliance & Human Review Check
    is_legal = detect_legal_compliance_context(query_text, retrieved_chunks)
    flag_human_review = (confidence_label == "Low") or is_legal
    flag_reasons = []
    if is_legal:
        flag_reasons.append("Contains legal/compliance/regulatory terms")
    if confidence_label == "Low":
        flag_reasons.append("Low retrieval confidence score")
    flag_reason_str = " & ".join(flag_reasons) if flag_reasons else "Normal"

    # LLM Synthesis
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            answer = call_anthropic_llm(query_text, retrieved_chunks, api_key)
        except Exception as e:
            answer = f"⚠️ [LLM API call failed: {str(e)}]\nFalling back to grounded local view:\n\n" + synthesize_local_fallback(query_text, retrieved_chunks)
    else:
        answer = synthesize_local_fallback(query_text, retrieved_chunks)
        
    return {
        "query": query_text,
        "answer": answer,
        "confidence_score": max_sim,
        "confidence_label": confidence_label,
        "flag_human_review": flag_human_review,
        "flag_reason": flag_reason_str,
        "sources": sources
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query Think9 Brain Institutional Memory")
    parser.add_argument("query", type=str, help="Natural language query")
    parser.add_argument("--brand", type=str, default=None, help="Filter by brand name")
    parser.add_argument("--function", type=str, default=None, help="Filter by function (legal, marketing, supply, product)")
    
    args = parser.parse_args()
    
    res = query_brain(args.query, brand_filter=args.brand, function_filter=args.function)
    
    print("\n" + "="*60)
    print(f"❓ QUERY: {res['query']}")
    print(f"📊 CONFIDENCE: {res['confidence_label']} ({res['confidence_score']:.1%})")
    if res['flag_human_review']:
        print(f"⚠️ FLAG FOR HUMAN REVIEW: True [{res['flag_reason']}]")
    print("="*60)
    print(f"\n💡 ANSWER:\n{res['answer']}\n")
    print("="*60)
    print("📚 SOURCES CITED:")
    for s in res["sources"]:
        print(f" • [{s.get('brand')} | {s.get('filename')} | {s.get('function')} | {s.get('author')} ({s.get('date')}) - Sim: {s.get('similarity', 0.0):.1%}]")
    print("="*60 + "\n")
