import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

FEEDBACK_FILE = Path(__file__).parent / "feedback.jsonl"

def log_feedback(query: str, answer: str, is_correct: bool, confidence_score: float, flag_human_review: bool, user_notes: str = "") -> Dict[str, Any]:
    """
    Logs user feedback (correct/incorrect) to feedback.jsonl for continuous evaluation.
    """
    entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "answer_summary": answer[:200] + "..." if len(answer) > 200 else answer,
        "is_correct": is_correct,
        "confidence_score": round(confidence_score, 4),
        "flag_human_review": flag_human_review,
        "user_notes": user_notes.strip()
    }
    
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        
    return entry

def load_recent_feedback(limit: int = 10) -> List[Dict[str, Any]]:
    """
    Reads recent feedback entries from feedback.jsonl.
    """
    if not FEEDBACK_FILE.exists():
        return []
    
    entries = []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    entries.append(json.loads(line.strip()))
                except Exception:
                    pass
    return entries[::-1][:limit]
