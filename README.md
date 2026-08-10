# 🧠 Think9 Brain — Institutional Memory RAG System

**Think9 Brain** is a RAG-based (Retrieval-Augmented Generation) institutional memory engine designed for multi-brand enterprises running 30+ consumer brands. It ingests document playbooks, meeting notes, and decision logs across brand teams, enables grounded natural-language retrieval with exact source citations, flags legal/compliance risks and low retrieval confidence, and proactively discovers recurring cross-brand operational patterns.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Brand Markdown Files /data/*/*.md] -->|Frontmatter & Chunking| B(ingest.py)
    B -->|all-MiniLM-L6-v2 Embeddings| C[(Chroma DB Vector Store)]
    
    subgraph Query & Synthesis Engine
        D[Streamlit UI / CLI] -->|Natural Language Query| E(query.py)
        C -->|Top-k Similarity Search| E
        E -->|Retrieved Context + Prompt| F{Anthropic LLM / Grounded Fallback}
        F -->|Grounded Answer + Citations| D
    end

    subgraph Guardrails & Human-in-the-Loop
        E -->|Confidence Score & Keyword Filter| G[Human Review Guardrail]
        G -->|⚠ FLAG FOR HUMAN REVIEW| D
        D -->|Thumbs Up/Down Feedback| H[feedback.jsonl]
    end

    subgraph Proactive Intelligence Agent
        D -->|Sidebar Scan Button| I(pattern_scan.py)
        C -->|Cross-Brand Scanning| I
        I -->|Consolidated Intelligence Report| D
    end
```

---

## ⚡ Quick Start & How to Run

### 1. Prerequisites
Ensure Python 3.10+ is installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Ingest Sample Documents
Run the ingestion script to chunk, embed, and index sample brand documents from `/data` into the local Chroma vector store:
```bash
python ingest.py
```
*Output Summary:*
```text
==================================================
📊 INGESTION SUMMARY REPORT
==================================================
BRAND                | DOCUMENTS  | CHUNKS    
--------------------------------------------------
NutriKid             | 3          | 3         
PariBites            | 3          | 3         
UrbanThread          | 3          | 3         
ZenGlow              | 3          | 3         
--------------------------------------------------
TOTAL                | 12         | 12        
==================================================
```

### 4. Optional API Key Setup
If an Anthropic API key is provided, the system will use Claude 3.5 Sonnet to synthesize answers:
```bash
# Windows PowerShell
$env:ANTHROPIC_API_KEY="your-api-key-here"

# Linux / macOS
export ANTHROPIC_API_KEY="your-api-key-here"
```
*Note: If no API key is set, Think9 Brain automatically uses its local grounded synthesizer. Zero external setup required!*

### 5. Launch the Streamlit Demo App
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 💬 Example Queries & Expected Outputs

### Example 1: Packaging Vendor Delays
- **Query**: `"What packaging vendor delays are affecting our brands?"`
- **Retrieval Confidence**: High (84.1%)
- **Human Review Flag**: Clean (Standard Response)
- **Answer Summary**: Glosskart Packaging Pvt Ltd is causing delivery delays (14-18 days late) across **NutriKid**, **PariBites**, and **ZenGlow** due to PP resin shortages. Central procurement escalation is recommended.
- **Citations**:
  - `[NutriKid | supply_packaging_delay.md | Author: Sandeep Rawat | Date: 2026-02-10]`
  - `[PariBites | supply_packaging_delay.md | Author: Sandeep Rawat | Date: 2026-02-15]`
  - `[ZenGlow | supply_packaging_delay.md | Author: Sandeep Rawat | Date: 2026-02-01]`

### Example 2: Legal & Regulatory Compliance
- **Query**: `"What are the legal compliance regulations for food vs personal care brands?"`
- **Retrieval Confidence**: High (82.5%)
- **Human Review Flag**: `⚠ FLAG FOR HUMAN REVIEW` *(Triggered by legal/regulatory keywords: legal, compliance, fssai, bis, metrology)*
- **Answer Summary**: Food products (**NutriKid**, **PariBites**) require FSSAI licensing and nutritional labeling. Personal care (**ZenGlow**) falls under Legal Metrology and BIS standards.

### Example 3: Cross-Brand Pattern Scan
- **Action**: Click `🔍 Run Cross-Brand Pattern Scan` in sidebar or run `python pattern_scan.py`.
- **Output**: Surfacing 3 recurring cross-brand operational patterns (Glosskart delivery slippage across 3 brands, Influencer campaign attribution gaps across 2 brands, FSSAI regulatory confusion).

---

## 🚀 Scaling Think9 Brain to 30+ Brands

To transition this prototype into a production-grade enterprise platform for Think9's 30+ brands, implement the following architectural upgrades:

```mermaid
graph LR
    subgraph Data Connectors
        A[Notion Workspaces] --> C[ETL Ingestion Engine]
        B[Google Drive / Docs] --> C
        D[Slack Channels] --> C
        E[Jira / Confluence] --> C
    end

    subgraph Enterprise Infrastructure
        C --> F[(pgvector / PostgreSQL)]
        F --> G[Redis Cache Layer]
    end

    subgraph Security & Execution
        H[Okta / OAuth SSO] --> I[Brand-Level RBAC Policy Engine]
        I --> J[Async Celery / Airflow Ingestion Workers]
    end
```

1. **Automated Enterprise Connectors**:
   - Replace manual markdown file folder ingestion with automated API connectors for Notion, Google Drive, Slack, Confluence, and Jira.
   - Use incremental webhooks (e.g. Notion API Webhooks / Google Drive Change Notifications) to sync document additions in real-time.

2. **Hosted Vector Database & Hybrid Search**:
   - Migrate local ChromaDB to **pgvector on PostgreSQL** or **Qdrant / Pinecone**.
   - Implement **Hybrid Search** (Dense Vector Embeddings + BM25 Sparse Keyword Search with RRF reciprocal rank fusion) for enhanced precision on specialized brand terminology.

3. **Multi-Tenant Access Control & Brand RBAC**:
   - Implement Role-Based Access Control (RBAC) via Okta/OAuth.
   - Enforce document namespace metadata filtering (`brand_id` and `user_group`) so brand managers only retrieve documents they are authorized to view.

4. **Scheduled ETL Ingestion Pipeline**:
   - Deploy Apache Airflow / Temporal cron workflows to automatically re-index updated documents nightly.
   - Implement document versioning and tombstoning for deleted playbooks.

5. **Continuous Evaluation & Fine-Tuning Loop**:
   - Aggregate entries from `feedback.jsonl` into an automated evaluation benchmark (using Ragas / TruLens).
   - Fine-tune custom domain embedding models or prompt guardrails based on human feedback flags.
