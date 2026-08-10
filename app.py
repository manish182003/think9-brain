import streamlit as st
import os
import json
from pathlib import Path
from query import query_brain
from pattern_scan import scan_cross_brand_patterns
from feedback import log_feedback, load_recent_feedback

# Page config
st.set_page_config(
    page_title="Think9 Brain — Institutional Memory",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished aesthetics
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .badge-high {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-med {
        background-color: #FEF9C3;
        color: #854D0E;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-low {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .source-card {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State Variables
if "query_input" not in st.session_state:
    st.session_state["query_input"] = ""
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

# App Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/brain--v1.png", width=64)
    st.markdown("### 🧠 Think9 Brain")
    st.markdown("**RAG Institutional Memory System**\nCentralizing knowledge across 30+ brands.")
    
    st.divider()
    
    st.markdown("#### 📊 System Stats")
    st.info("""
    - **Active Brands**: NutriKid, PariBites, UrbanThread, ZenGlow
    - **Vector Store**: ChromaDB (persisted)
    - **Embedding Model**: `all-MiniLM-L6-v2`
    """)
    
    st.divider()
    
    st.markdown("#### ⚡ Proactive Intelligence")
    if st.button("🔍 Run Cross-Brand Pattern Scan", use_container_width=True, type="primary"):
        st.session_state["show_pattern_scan"] = True
    
    st.divider()
    
    with st.expander("📜 Recent Feedback Log"):
        fb_logs = load_recent_feedback(limit=5)
        if not fb_logs:
            st.caption("No feedback submitted yet.")
        else:
            for fb in fb_logs:
                icon = "🟢 Correct" if fb.get("is_correct") else "🔴 Incorrect"
                q_text = str(fb.get("query", ""))[:30]
                conf = float(fb.get("confidence_score", 0.0))
                notes = fb.get("user_notes", "") or "None"
                st.markdown(f"**{icon}** | `{q_text}...`")
                st.caption(f"Conf: {conf:.1%} | Notes: {notes}")
                st.markdown("---")

# Main Header
st.markdown('<div class="main-title">Think9 Brain — Institutional Memory Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Centralized natural-language retrieval, citation-grounded synthesis, and cross-brand pattern discovery</div>', unsafe_allow_html=True)

# Tabs
tab_search, tab_patterns = st.tabs(["💬 Query Institutional Memory", "🔍 Proactive Cross-Brand Patterns"])

# Tab 1: Search & Q&A
with tab_search:
    st.markdown("### 🔍 Search Knowledge Base")
    
    # Filter Row
    col_q, col_b, col_f = st.columns([3, 1, 1])
    
    with col_b:
        brand_filter = st.selectbox("Brand Filter", ["All", "NutriKid", "PariBites", "UrbanThread", "ZenGlow"], key="brand_select")
    with col_f:
        func_filter = st.selectbox("Function Filter", ["All", "Legal", "Marketing", "Supply", "Product"], key="func_select")
    with col_q:
        current_query = st.text_input(
            "Enter your question", 
            key="query_input",
            placeholder="e.g. What packaging vendor delays are affecting our brands?"
        )
        
    btn_col1, btn_col2 = st.columns([1, 4])
    with btn_col1:
        search_submitted = st.button("Ask Think9 Brain", type="primary", use_container_width=True)
    with btn_col2:
        if st.button("Clear & Reset", use_container_width=False):
            st.session_state["query_input"] = ""
            st.session_state["last_result"] = None
            st.rerun()

    # Preset Quick Questions
    st.caption("💡 Quick test queries:")
    preset_col1, preset_col2, preset_col3 = st.columns(3)
    
    if preset_col1.button("📦 Packaging Vendor Delays"):
        st.session_state["query_input"] = "What packaging vendor delays are affecting our brands?"
        search_submitted = True
    if preset_col2.button("⚖️ Legal Compliance Rules"):
        st.session_state["query_input"] = "What are the legal compliance regulations for food vs personal care brands?"
        search_submitted = True
    if preset_col3.button("📱 Influencer Campaign Pauses"):
        st.session_state["query_input"] = "Why were influencer marketing campaigns paused?"
        search_submitted = True

    active_query = st.session_state.get("query_input", "").strip()

    if search_submitted and active_query:
        with st.spinner("Retrieving institutional records and synthesizing grounded response..."):
            try:
                res = query_brain(
                    query_text=active_query,
                    brand_filter=brand_filter,
                    function_filter=func_filter
                )
                st.session_state["last_result"] = res
            except Exception as e:
                st.error(f"Error querying Think9 Brain: {str(e)}")

    if st.session_state.get("last_result"):
        res = st.session_state["last_result"]
        st.markdown("---")
        
        # Header stats row
        col_c, col_f = st.columns([1, 1])
        
        conf_label = res.get("confidence_label", "Low")
        conf_score = float(res.get("confidence_score", 0.0))
        flag_human = res.get("flag_human_review", False)
        flag_reason = res.get("flag_reason", "Normal")
        
        with col_c:
            if conf_label == "High":
                st.markdown(f"**Retrieval Confidence**: <span class='badge-high'>High ({conf_score:.1%})</span>", unsafe_allow_html=True)
            elif conf_label == "Medium":
                st.markdown(f"**Retrieval Confidence**: <span class='badge-med'>Medium ({conf_score:.1%})</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"**Retrieval Confidence**: <span class='badge-low'>Low ({conf_score:.1%})</span>", unsafe_allow_html=True)
                
        with col_f:
            if flag_human:
                st.error(f"⚠️ **FLAG FOR HUMAN REVIEW**\n*Reason: {flag_reason}*")
            else:
                st.success("✅ **Standard Response** (No Human Review Required)")

        st.markdown("### 💡 Grounded Answer")
        st.markdown(res.get("answer", "No answer generated."))
        
        # Interactive Feedback Loop
        st.markdown("#### 📝 Answer Evaluation & Feedback")
        fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 3])
        with fb_col1:
            feedback_pos = st.button("👍 Correct", key="fb_pos")
        with fb_col2:
            feedback_neg = st.button("👎 Incorrect", key="fb_neg")
            
        user_notes = st.text_input("Feedback notes (optional)", key="fb_notes_input", placeholder="Add comments regarding answer accuracy...")
        
        if feedback_pos:
            log_feedback(
                query=res.get("query", active_query), 
                answer=res.get("answer", ""), 
                is_correct=True, 
                confidence_score=conf_score, 
                flag_human_review=flag_human, 
                user_notes=user_notes
            )
            st.toast("✅ Feedback logged as CORRECT in feedback.jsonl!")
        if feedback_neg:
            log_feedback(
                query=res.get("query", active_query), 
                answer=res.get("answer", ""), 
                is_correct=False, 
                confidence_score=conf_score, 
                flag_human_review=flag_human, 
                user_notes=user_notes
            )
            st.toast("🚨 Feedback logged as INCORRECT in feedback.jsonl!")

        # Source Citations Section (Safe lookup with .get())
        st.divider()
        st.markdown("### 📚 Source Citations & Context Chunks")
        sources = res.get("sources", [])
        if not sources:
            st.info("No sources retrieved for this query/filter combination.")
        else:
            for idx, s in enumerate(sources, 1):
                brand_name = s.get("brand", "Unknown Brand")
                fname = s.get("filename", "document.md")
                author_name = s.get("author", "Unknown Author")
                doc_date = s.get("date", "Unknown Date")
                sim_pct = float(s.get("similarity", 0.0))
                func_name = str(s.get("function", "general")).upper()
                chunk_txt = s.get("chunk_text", "")
                
                with st.expander(f"Source {idx}: [{brand_name}] {fname} (Author: {author_name} | Date: {doc_date} | Sim: {sim_pct:.1%})"):
                    st.markdown(f"**Brand**: {brand_name} | **Function**: {func_name} | **Date**: {doc_date} | **Author**: {author_name}")
                    st.markdown(f"```text\n{chunk_txt}\n```")

# Tab 2: Proactive Cross-Brand Patterns
with tab_patterns:
    st.markdown("### 🔍 Proactive Cross-Brand Intelligence Scanner")
    st.markdown("Scans institutional records across all brands to identify recurring themes, vendor delays, regulatory challenges, and operational overlaps.")
    
    if st.button("Run Full Pattern Scan Now", type="primary", key="btn_run_scan") or st.session_state.get("show_pattern_scan"):
        st.session_state["show_pattern_scan"] = False
        with st.spinner("Analyzing cross-brand documents for recurring patterns..."):
            pattern_res = scan_cross_brand_patterns()
            st.session_state["pattern_res"] = pattern_res

    if "pattern_res" in st.session_state:
        st.markdown("---")
        st.markdown(st.session_state["pattern_res"].get("report", "No report available."))
