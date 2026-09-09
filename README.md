# RAG Learning App

A Retrieval-Augmented Generation (RAG) application built with Python, ChromaDB, SentenceTransformers, and Google Gemini. You'll build this incrementally over Weeks 10–15, with Week 18 adding compliance-aware metadata tagging and redaction, and Week 19 adding automated tests and CI.

## What This App Does

You can ask this app questions about Python, machine learning, databases, APIs, and AI concepts. It finds the most relevant documents from its knowledge base and sends them to Gemini as context — so the answers are grounded in real information rather than guesswork.

## System Architecture

```
User Query
    │
    ▼
[security.py]      ← Validate and sanitize input (Week 12)
    │
    ▼
[compliance.py]    ← Tag sensitivity metadata; redact for logs/model (Week 18)
    │
    ▼
[workflow.py]      ← Rewrite query for better retrieval (Week 15)
    │
    ▼
[embeddings.py]    ← Convert query to a vector
    │
    ▼
[vector_store.py]  ← Find similar document vectors in ChromaDB (with metadata)
    │
    ▼
[filters.py]       ← Remove irrelevant results (Week 14)
    │
    ▼
[rag_pipeline.py]  ← Build prompt with retrieved context
    │
    ▼
  Gemini API       ← Generate answer (sensitive spans redacted first)
    │
    ▼
[monitoring.py]    ← Check for hallucinations (Week 13)
    │
    ▼
[app.py]           ← Display answer, sources, confidence
```

## Setup

### 1. Clone the repository
```bash
git clone <repo-url>
cd student-rag-project
```

### 2. Create a virtual environment
```bash
python -m venv venv
```

Activate it:
- **Mac/Linux:** `source venv/bin/activate`
- **Windows:** `venv\Scripts\activate`

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your Gemini API key

Copy the example environment file:
```bash
cp .env.example .env
```

Open `.env` and replace `your-gemini-api-key-here` with your actual key.
Get a free key at: https://aistudio.google.com/apikey

### 5. Run the app
```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web interface |
| `config.py` | Configuration constants |
| `embeddings.py` | Convert text to vector embeddings |
| `vector_store.py` | Store and search vectors with ChromaDB |
| `data_loader.py` | Sample tech documents |
| `rag_pipeline.py` | Central orchestration — ties everything together |
| `conversation.py` | Conversation history (Week 11) |
| `security.py` | Input validation and security (Week 12) |
| `monitoring.py` | Hallucination detection (Week 13) |
| `filters.py` | Similarity filtering and fallbacks (Week 14) |
| `workflow.py` | Query rewriting and multi-hop retrieval (Week 15) |
| `compliance.py` | Metadata tagging and automated redaction (Week 18) |

---

## Weekly Progress

Update this checklist as you complete each week's assignment.

- [x] Week 10 — Ran the starter app and explored the codebase
- [x] Week 11 — Implemented conversation context
- [x] Week 12 — Implemented input security
- [x] Week 13 — Implemented hallucination monitoring
- [x] Week 14 — Implemented filtering and fallbacks
- [x] Week 15 — Implemented multi-step AI workflows
- [x] Week 18 — Metadata tagging and automated redaction
- [x] Week 19 — Automated testing and CI/CD

---

## Testing & CI (Week 19)

Automated tests help catch regressions before they reach production—especially for safety and compliance logic that must keep working as the app evolves.

### What we test

Unit tests in `tests/test_basic.py` cover **deterministic, local-only** helpers:

| Area | Examples | Why it matters |
|------|----------|----------------|
| **Redaction** (`compliance.redact_text`) | Emails, SSNs, phones, API-key-like secrets are masked | Safety-critical: raw personal data must not leak into logs or model prompts |
| **Classification / tagging** (`classify_text`, `tag_text`) | Email text tagged as confidential PII | Downstream controls depend on correct metadata |
| **Model boundary** (`safe_for_model`) | Sensitive text is redacted before an optional LLM call | Prevents sending raw PII to external APIs |
| **Input security** (`validate_input`, `sanitize_input`) | Prompt-injection phrases blocked; whitespace trimmed | Boundary checks stay in place |

Run tests locally from the project root (with your venv activated):

```bash
pytest
```

### Why these tests matter

If redaction or validation is accidentally removed or broken, these tests fail. That gives confidence that compliance-aware behavior still holds when code changes.

### What is intentionally not tested

- Live Gemini API calls and end-to-end RAG generation
- ChromaDB / embedding model behavior (heavy, environment-dependent)
- Streamlit UI flows
- Perfect PII detection (heuristic patterns only; novel formats are out of scope)

### Continuous integration

GitHub Actions (`.github/workflows/tests.yml`) runs `pytest` on every push and pull request after installing `requirements.txt`.

---

## Sensitive Data & Compliance (Week 18)

This section documents how the app identifies, labels, and protects sensitive data. These patterns support SOC 2-style expectations around protecting data by sensitivity; they do **not** certify compliance.

### Applicable trust principles

**Hypothetical use case:** an internal learning assistant that answers questions from a tech knowledge base. In a commercial setting the same design might also see support tickets, employee questions, or proprietary docs.

| Principle | Why it applies |
|-----------|----------------|
| **Security** | The app calls external APIs (Gemini), stores embeddings, and accepts untrusted user input. Access to keys, prompts, and stored vectors must be protected; input validation (Week 12) and redaction before logging reduce exposure if logs or errors leak. |
| **Confidentiality** | Retrieved documents and model prompts can contain internal or proprietary text. Metadata tags (`sensitivity`, `data_type`) let downstream code treat confidential content differently from public educational docs. |
| **Privacy** | Users may paste names, emails, phone numbers, or other personal details into questions. Those fields are tagged as PII (or related types) and redacted before logs, error surfaces, and optional model calls. |

### Where sensitive data can appear

| Location | Examples of sensitive content |
|----------|-------------------------------|
| **User input** (`app.py` → `run_rag`) | Names, emails, phone numbers, employee IDs, health/finance cues pasted into a question |
| **Conversation history** (`conversation.py`) | Prior turns that still contain PII from earlier messages |
| **Knowledge base / vector store** | Today: public sample tech docs. Hypothetically: internal runbooks, HR notes, customer records |
| **Retrieved context** | Documents returned from ChromaDB and inserted into the Gemini prompt |
| **Model I/O** | Query rewrite prompts, answer generation, hallucination-check prompts |
| **Logs & errors** | Pipeline `safe_log` lines, exception messages shown after API failures |

### Metadata tagging scheme

Defined in `compliance.py` and attached when text is ingested, received, retrieved, or returned from the model:

| Tag | Values | Purpose |
|-----|--------|---------|
| `sensitivity` | `public` / `internal` / `confidential` / `restricted` | How carefully the text should be handled |
| `data_type` | `none` / `PII` / `PHI` / `financial` / `operational` / `credentials` | What kind of sensitive content was detected |
| `source` | `user_input` / `document` / `retrieval` / `model_output` / `system` | Where the text entered the pipeline |

**Where tags are attached**

1. **Document ingest** — `initialize_vector_store()` stores Chroma metadata via `get_document_metadatas()`.
2. **User input** — `run_rag()` calls `tag_text(..., source="user_input")` before retrieval.
3. **Retrieval** — `retrieve_context()` merges stored metadata with a fresh `source="retrieval"` tag.
4. **Model output** — answers are tagged with `source="model_output"` before logging.

Classification is heuristic (regex and keyword cues), not perfect. The goal is **consistent labeling** so controls have something to act on.

### Automated redaction

`redact_text()` masks emails, phones, SSNs, card-like numbers, and API-key-like secrets with placeholders such as `[REDACTED_EMAIL]`.

Redaction is applied at these boundaries (safe defaults):

| Boundary | Behavior |
|----------|----------|
| **Logging** | `safe_log()` always redacts before writing |
| **Errors** | API error details passed through `redact_text` before display |
| **Query rewrite / generation** | `safe_for_model()` redacts confidential/restricted or PII/PHI/financial/credentials text before sending to Gemini |
| **Conversation context for rewrite** | History is redacted before the rewrite prompt |

The UI still shows the user’s original question so the chat remains usable; logs and external model calls use the safer form.

### Assumptions and limitations

- Sample knowledge-base documents are public educational text; tagging still runs so the ingest path matches production.
- Detection is pattern-based and will miss novel PII formats and false-positive on some numbers.
- Conversation history in session memory is stored unredacted for UX; only outbound logs and model prompts are redacted by default.
- This is a teaching implementation of compliance-aware controls, not a SOC 2 audit or legal privacy program.
