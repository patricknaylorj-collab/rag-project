# rag_pipeline.py
# ---------------
# This is the heart of the RAG application.
# It orchestrates all the other modules to answer user questions.
#
# RAG stands for Retrieval-Augmented Generation:
#   1. RETRIEVAL:   Find relevant documents from our knowledge base
#   2. AUGMENTED:   Add those documents as context to our prompt
#   3. GENERATION:  Use an LLM to generate an answer based on the context
#
# This file is the central hub that grows each week:
#   Week 10: Core RAG pipeline — already complete, run it!
#   Week 11: Add conversation context    → integrate conversation.py
#   Week 12: Add input security          → integrate security.py
#   Week 13: Add hallucination monitoring → integrate monitoring.py
#   Week 14: Add filtering & fallbacks   → integrate filters.py
#   Week 15: Add query rewriting         → integrate workflow.py

from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    TOP_K_RESULTS,
    TEMPERATURE,
    SIMILARITY_THRESHOLD,
)
from embeddings import embed_text, embed_documents
from vector_store import add_documents, query_similar
from data_loader import get_documents, generate_ids, get_document_metadatas
from conversation import ConversationHistory
from security import validate_input, sanitize_input
from monitoring import check_hallucination, calculate_confidence
from filters import filter_by_threshold, has_relevant_results, get_fallback_response, handle_api_error
from workflow import rewrite_query
from compliance import (
    tag_text,
    tag_documents,
    redact_text,
    safe_for_model,
    safe_log,
    summarize_tags,
)

_client = genai.Client(api_key=GEMINI_API_KEY)


# ============================================================
# WEEK 10: Core RAG — Already complete. Run the app and
# explore how these three functions work together.
# ============================================================

def initialize_vector_store():
    """
    Load all sample documents, embed them, and store them in ChromaDB.
    Called once when the app starts. After this, the vector store is ready.

    Documents are tagged with compliance metadata (sensitivity, data_type,
    source) at ingest so retrieved results carry those labels.
    """
    documents = get_documents()
    ids = generate_ids(documents)
    metadatas = get_document_metadatas(documents)
    embeddings = embed_documents(documents)
    add_documents(documents, embeddings, ids, metadatas=metadatas)
    tag_summary = summarize_tags(tag_documents(documents, source="document"))
    safe_log("Vector store initialized with %d docs; sensitivity counts=%s", len(documents), tag_summary)
    return len(documents)


def retrieve_context(query, n_results=TOP_K_RESULTS):
    """
    Find the most relevant documents for a query using semantic search.

    How it works:
      1. The query is converted to a vector embedding
      2. ChromaDB finds the document vectors closest to the query vector
      3. "Closest" means most semantically similar — not just keyword matching

    Returns:
        (documents, distances, metadatas) — matched docs, similarity distances,
        and compliance metadata for each doc (empty dicts if none stored).
        Lower distance = more similar to the query.
    """
    query_embedding = embed_text(query)
    results = query_similar(query_embedding, n_results)
    documents = results["documents"][0]
    distances = results["distances"][0]
    raw_metas = results.get("metadatas") or [[]]
    metadatas = raw_metas[0] if raw_metas else [{} for _ in documents]
    # Re-tag on retrieval so labels are present even if store metadata is sparse.
    tagged = tag_documents(documents, source="retrieval")
    for i, item in enumerate(tagged):
        stored = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
        merged = {**item["metadata"], **{k: v for k, v in stored.items() if v}}
        metadatas[i] = merged
    return documents, distances, metadatas


def generate_answer(query, context_docs, conversation_history=None, context_metadatas=None):
    """
    Generate an answer using Gemini with retrieved documents as context.

    The prompt includes the retrieved documents so Gemini's answer is
    grounded in our knowledge base rather than just its training data.

    Sensitive spans in the user question (and any confidential context)
    are redacted before the prompt is sent to the external model.
    """
    # Redact sensitive user input at the model boundary (safe default).
    safe_query = safe_for_model(query)

    safe_docs = []
    for i, doc in enumerate(context_docs):
        meta = None
        if context_metadatas and i < len(context_metadatas):
            meta = context_metadatas[i]
        safe_docs.append(safe_for_model(doc, meta))

    context = "\n\n".join(
        [f"Document {i+1}: {doc}" for i, doc in enumerate(safe_docs)]
    )

    # ── Week 11 TODO ──────────────────────────────────────────────────────────
    # Add conversation history to the prompt.
    #
    # The RAG concept: LLMs have no memory between API calls. To support
    # follow-up questions, we paste the prior conversation directly into the
    # prompt so the model can see what was already discussed.
    #
    # If conversation_history is not None and len(conversation_history) > 0:
    #   history_text = conversation_history.get_formatted_history()
    #   Set history_section to: f"\nPrevious conversation:\n{history_text}\n"
    # Otherwise set history_section = ""
    #
    # Then include {history_section} in the prompt string below (already shown).
    # ─────────────────────────────────────────────────────────────────────────
    if conversation_history is not None and len(conversation_history) > 0:
        history_text = conversation_history.get_formatted_history()
        history_section = f"\nPrevious conversation:\n{history_text}\n"
    else:
        history_section = ""

    prompt = f"""You are a helpful assistant that answers questions based on the provided context documents.

Context Documents:
{context}{history_section}
Current Question: {safe_query}

Instructions:
- Answer based primarily on the provided context documents
- If the context doesn't fully answer the question, say so clearly
- Keep your answer concise and focused
- Do not make up information that isn't in the context"""

    response = _client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=TEMPERATURE),
    )
    return response.text


# ============================================================
# MAIN PIPELINE — run_rag()
# Each week you'll add one new block to this function.
# The Week 10 core at the bottom already works.
# ============================================================

def run_rag(query, conversation_history=None):
    """
    Run the full RAG pipeline for a user query.

    Returns a dictionary with:
      - "answer":     The generated answer string
      - "sources":    The source documents used
      - "distances":  Similarity distances for each source
      - "confidence": A 0–1 confidence score
      - "grounding":  Hallucination check result
      - "metadata":   Compliance tags for the query and sources
      - "error":      Error message (empty string if no error)
    """

    # Tag user input as soon as it enters the pipeline.
    tagged_query = tag_text(query, source="user_input")
    safe_log(
        "Received user query (sensitivity=%s, data_type=%s): %s",
        tagged_query["metadata"]["sensitivity"],
        tagged_query["metadata"]["data_type"],
        query,
    )

    is_valid, error_message = validate_input(query)
    if not is_valid:
        safe_log("Rejected unsafe query: %s", error_message)
        return {
            "answer": error_message,
            "sources": [],
            "distances": [],
            "confidence": 0.0,
            "grounding": {},
            "metadata": {"query": tagged_query["metadata"], "sources": []},
            "error": error_message,
        }

    query = sanitize_input(query)
    tagged_query = tag_text(query, source="user_input")

    # ── Week 15: Rewrite query before retrieval for better embeddings ────────
    # Keep the original user question for generation and conversation history;
    # only the rewritten form is used for embedding / retrieval.
    history_context = ""
    if conversation_history and len(conversation_history) > 0:
        history_context = conversation_history.get_formatted_history()
    # Redact history before rewrite so PII is not sent to the rewrite model.
    safe_history = redact_text(history_context) if history_context else ""
    retrieval_query = rewrite_query(safe_for_model(query), safe_history)

    # ── Week 10: Core Retrieval — already complete ───────────────────────────
    documents, distances, source_metadatas = retrieve_context(retrieval_query)
    safe_log(
        "Retrieved %d documents; sensitivity summary=%s",
        len(documents),
        summarize_tags(
            [{"metadata": m} for m in source_metadatas]
        ),
    )

    # ── Week 14: Filter low-quality matches; fall back if none remain ───────
    # Keep compliance metadata aligned with whichever docs pass the filter.
    kept = [
        (doc, dist, meta)
        for doc, dist, meta in zip(documents, distances, source_metadatas)
        if dist <= SIMILARITY_THRESHOLD
    ]
    if kept:
        documents, distances, source_metadatas = map(list, zip(*kept))
    else:
        documents, distances, source_metadatas = [], [], []
    if not has_relevant_results(documents):
        return {
            "answer": get_fallback_response(),
            "sources": [],
            "distances": [],
            "confidence": 0.0,
            "grounding": {"verdict": "N/A", "is_grounded": True, "warning": ""},
            "metadata": {"query": tagged_query["metadata"], "sources": []},
            "error": "",
        }

    # ── Week 10: Core Generation — already complete ──────────────────────────
    # Week 14: wrap this in try/except and call handle_api_error(e) on failure
    try:
        answer = generate_answer(
            query, documents, conversation_history, context_metadatas=source_metadatas
        )
    except Exception as e:
        # Redact before logging/displaying error details (safe default).
        safe_log("Generation error: %s", redact_text(str(e)))
        error_message = handle_api_error(e)
        return {
            "answer": error_message,
            "sources": documents,
            "distances": distances,
            "confidence": 0.0,
            "grounding": {},
            "metadata": {
                "query": tagged_query["metadata"],
                "sources": source_metadatas,
            },
            "error": error_message,
        }

    tagged_answer = tag_text(answer, source="model_output")
    safe_log(
        "Model output (sensitivity=%s, data_type=%s): %s",
        tagged_answer["metadata"]["sensitivity"],
        tagged_answer["metadata"]["data_type"],
        answer,
    )

    # Monitor response quality: confidence from retrieval distances +
    # LLM-as-judge hallucination check against the source documents.
    confidence = calculate_confidence(distances)
    grounding = check_hallucination(answer, documents)

    # ── Week 11 TODO ──────────────────────────────────────────────────────────
    # Save this exchange to conversation history so follow-up questions work.
    #
    # The RAG concept: we store both sides of the exchange (user question AND
    # assistant answer) so get_formatted_history() can include both in the
    # next prompt. Without this step, history is never actually saved.
    #
    # Steps (only if conversation_history is not None):
    #   conversation_history.add_message("user", query)
    #   conversation_history.add_message("assistant", answer)
    # ─────────────────────────────────────────────────────────────────────────
    if conversation_history is not None:
        conversation_history.add_message("user", query)
        conversation_history.add_message("assistant", answer)

    return {
        "answer": answer,
        "sources": documents,
        "distances": distances,
        "confidence": confidence,
        "grounding": grounding,
        "metadata": {
            "query": tagged_query["metadata"],
            "sources": source_metadatas,
            "answer": tagged_answer["metadata"],
        },
        "error": "",
    }


def get_feature_status():
    """
    Auto-detect which weekly features are implemented.

    Each check calls the student's code with a test value and sees
    whether it returns the placeholder or a real result. Used by the
    sidebar in app.py to show a live progress panel.
    """
    from conversation import ConversationHistory
    from security import BLOCKED_PATTERNS
    from monitoring import calculate_confidence
    from filters import filter_by_threshold

    # Week 11: does get_formatted_history() produce real output?
    _h = ConversationHistory()
    _h.messages = [{"role": "user", "content": "test"}]
    week11 = _h.get_formatted_history() != ""

    # Week 12: are any injection patterns defined?
    week12 = len(BLOCKED_PATTERNS) > 0

    # Week 13: does calculate_confidence() return a non-zero value?
    week13 = calculate_confidence([0.5]) != 0.0

    # Week 14: does filter_by_threshold() actually remove high-distance docs?
    _filtered, _ = filter_by_threshold(["a", "b"], [0.3, 1.5], threshold=1.0)
    week14 = len(_filtered) == 1

    # Week 15: hard to auto-detect without an API call — check manually
    week15 = None  # None = "check manually"

    # Week 18: compliance module exposes tagging + redaction helpers
    from compliance import classify_text, redact_text

    sample = classify_text("Contact me at alice@example.com")
    redacted = redact_text("Contact me at alice@example.com")
    week18 = (
        sample.get("data_type") == "PII"
        and "[REDACTED_EMAIL]" in redacted
    )

    return {
        "Week 11 — Conversation context": week11,
        "Week 12 — Input security": week12,
        "Week 13 — Hallucination monitoring": week13,
        "Week 14 — Filtering & fallbacks": week14,
        "Week 15 — Query rewriting": week15,
        "Week 18 — Metadata tagging & redaction": week18,
    }
