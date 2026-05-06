# VAKIL AI
### Access to Justice Through Intelligence
Deployed link -  https://vakil-ai-757888778530.us-central1.run.app
> **Track 4: Governance & Collaboration** — Anthropic Hackathon 2026

---

## The Problem

India has **5+ crore pending court cases** — the world's largest backlog. A civil dispute takes **3+ years** on average. **70% of litigants cannot understand their own case documents.**

When citizens can't read their affidavits, court orders, and judgments, they can't participate in their own defense. That's not a legal problem — it's a **governance problem**.

## What VAKIL AI Does

VAKIL AI reads court documents and surfaces what matters in plain language anyone can understand:

- **Contradiction Detection** — Finds where parties' stories differ across affidavits, orders, and submissions. Both sides shown equally.
- **Timeline & Gap Analysis** — Builds a chronological timeline of the entire case and flags unexplained gaps.
- **Broken Promise Tracker** — Tracks every undertaking by counsel and flags what hasn't been delivered.
- **Judicial Observations** — Surfaces what the judge noticed but hasn't ordered on yet.
- **Ask in Plain Language** — Ask any question about the case, get an answer grounded in documents with source citations.

## How It Works

```
PDF/DOCX/TXT → Document Loader → Regex + AI Extraction → 3-Level Deduplication → Memory Graph → Query Engine → Plain Language Answer
```

**Architecture:**

| Component | What it does |
|-----------|-------------|
| `legal_loader.py` | Parses PDF, DOCX, images (Claude Vision OCR). Extracts metadata, classifies document type. |
| `legal_extractor.py` | Regex-based claim extraction with evidence pointers (char offsets). Optional Claude API for high-recall extraction. |
| `deduplicator.py` | 3-level dedup: artifact hash matching → entity canonicalization → claim fingerprinting with conflict detection. |
| `legal_retriever.py` | TF-IDF + entity-linked retrieval with fallback to recency-prioritized claims. Intent-aware answer generation. |
| `schema.py` | Core ontology: Entity, Claim, EvidencePointer, Relation, MemoryGraph with bitemporal validity. |
| `api.py` | FastAPI backend serving all endpoints. Auto-processes demo cases on startup. |
| `frontend/index.html` | Single-file SPA with interactive graph, timeline, contradictions, observations, and chat. |

**Every claim traces to an exact location in a source document** — char offsets, excerpt, confidence score, extractor version. Zero hallucinated claims.

---

## Quick Start

### Prerequisites
- Python 3.10+
- pip

### Install & Run

```bash
# Clone the repo
git clone <repo-url>
cd layer10

# Install dependencies
pip install fastapi uvicorn python-multipart openai anthropic

# Start the server
python api.py
```

Open `http://localhost:8000` in your browser. Two demo cases load automatically:
1. **Sharma vs Gupta** — Property dispute (6 documents, 55 claims, 29 contradictions)
2. **Ram Janmabhoomi** — Landmark title dispute (9 documents, 61 claims, 35 contradictions)

### Optional: AI-Powered Chat

VAKIL works offline with regex extraction. For smarter AI answers:

1. Click the **gear icon** in the header
2. Select provider (OpenAI or Anthropic)
3. Paste your API key

Cost: ~$0.001 per question (gpt-4o-mini). The system sends a compact ~800-token case digest, not raw documents.

### Upload Your Own Case

1. Click the upload zone or drag files
2. Enter a case name
3. Supports PDF, DOCX, TXT, and images (JPG/PNG)

---

## Demo Flow

### 1. Sharma vs Gupta (Property Dispute)

Ask the chatbot:

```
"Summarize this case for me"
"Did the respondent contradict themselves about the sale deed?"
"What did the judge observe?"
"What promises have not been kept?"
```

Then switch to the **Contradictions tab** to see side-by-side party comparisons. Click **Graph** for the interactive entity relationship map.

### 2. Ram Janmabhoomi (Ayodhya Title Dispute)

Switch case in the dropdown, then ask:

```
"What are the main disputes between the parties?"
"What did the court find about the ASI excavation?"
"Was the installation of idols in 1949 spontaneous?"
```

Check the **Timeline tab** for chronological gaps flagged in red.

---

## Ethical Safeguards

| Safeguard | How |
|-----------|-----|
| **Never takes sides** | Both parties presented equally. VAKIL surfaces information — you decide what it means. |
| **Never gives legal advice** | Reads documents, shows patterns. Does not tell you what to do or who is right. |
| **Privacy by design** | Runs on your machine. No cloud, no accounts, no data collection. |
| **Expands access** | Empowers citizens to understand their case — doesn't replace advocates. |
| **Transparency** | Every answer cites source documents. Disclaimers on every response. |

---

## Project Structure

```
layer10/
├── api.py                         # FastAPI backend — run this
├── demo_pipeline.py               # CLI demo runner
├── requirements.txt               # Python dependencies
│
├── frontend/
│   └── index.html                 # Single-file SPA (HTML + CSS + JS)
│
├── src/
│   ├── schema.py                  # Core ontology (Entity, Claim, Evidence, Graph)
│   ├── legal_schema.py            # Legal document extensions
│   ├── legal_loader.py            # PDF/DOCX/image parser with OCR
│   ├── extraction/
│   │   ├── extractor.py           # General claim extractor (Enron)
│   │   └── legal_extractor.py     # Legal-specific extraction + contradictions
│   ├── dedup/
│   │   └── deduplicator.py        # 3-level deduplication pipeline
│   └── retrieval/
│       ├── retriever.py           # Base TF-IDF retrieval engine
│       └── legal_retriever.py     # Legal queries (contradictions, timeline, promises)
│
├── data/
│   ├── demo/                      # Pre-loaded demo case documents
│   │   ├── sharma_vs_gupta/       # 6 court documents
│   │   └── ram_janmabhoomi/       # 9 court documents
│   └── cases/                     # Uploaded cases (auto-created)
│
└── viz/
    └── index.html                 # Layer10 graph explorer (standalone)
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/case/upload` | Upload documents, run full pipeline |
| `POST` | `/case/{name}/query` | Free text, contradictions, timeline, promises, observations |
| `GET` | `/case/{name}/graph` | Full graph JSON for visualization |
| `GET` | `/case/{name}/documents` | All documents with claim counts |
| `GET` | `/case/{name}/contradictions` | All DISPUTED claims with severity |
| `GET` | `/case/{name}/timeline` | Chronological events with gap detection |
| `GET` | `/case/{name}/stats` | Case statistics |
| `GET` | `/cases` | List all loaded cases |

---

## Key Design Decisions

**Offline-first.** Regex extraction runs with zero external dependencies. AI is optional enhancement, not a requirement. Works on a laptop without internet.

**Evidence pointers, not summaries.** Every claim has `char_start`, `char_end`, `excerpt`, `source_id`, `confidence`. No claim exists without traceable evidence.

**Conflict preservation.** Contradictions are surfaced as DISPUTED, not silently resolved. Both sides shown equally.

**Bitemporal validity.** Claims track `valid_from` and `valid_until`. The system knows when something was true and when it was superseded.

**Reversible merges.** Every dedup merge is logged with reason, timestamp, and original IDs. Fully auditable.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, FastAPI, Uvicorn |
| Extraction | Regex (offline), Claude API (optional) |
| AI Chat | OpenAI GPT-4o-mini / Anthropic Claude (user-provided key) |
| Frontend | Vanilla HTML/CSS/JS — zero build step |
| Data | In-memory graph with JSON persistence |
| PDF Processing | PyMuPDF, Claude Vision OCR |

---

## Deployment

### Google Cloud Run

```bash
# Build and push
gcloud builds submit --tag gcr.io/PROJECT_ID/vakil-ai

# Deploy
gcloud run deploy vakil-ai \
  --image gcr.io/PROJECT_ID/vakil-ai \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars ANTHROPIC_API_KEY=your-key \
  --memory 1Gi
```

### Local Development

```bash
pip install fastapi uvicorn python-multipart openai anthropic PyMuPDF
python api.py
# Open http://localhost:8000
```

---

## Team

Built for **Anthropic Hackathon 2026 — Track 4: Governance & Collaboration**.

VAKIL AI bridges the gap between complex legal language and the people whose lives depend on understanding it. Not legal advice — legal literacy.
