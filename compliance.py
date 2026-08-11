# compliance.py
# -------------
# Metadata tagging and automated redaction for sensitive data.
#
# Why this exists:
# Even a learning RAG app may encounter names, emails, or other personal
# data in user questions or (hypothetically) in documents. Tagging data
# with sensitivity metadata lets downstream code treat it carefully.
# Redacting before logs, debug output, or optional model calls reduces
# the chance that private information leaks into places it shouldn't.
#
# This is compliance-aware design (aligned with SOC 2-style controls),
# not a certification of compliance.

import logging
import re
from typing import Any

# ---------------------------------------------------------------------------
# Metadata tagging scheme
# ---------------------------------------------------------------------------
# sensitivity: how carefully the data should be handled
#   public       — fine to share openly
#   internal     — for use inside the organization
#   confidential — limited audience; protect in logs and exports
#   restricted   — highest care (e.g. credentials, government IDs)
#
# data_type: what kind of sensitive content is present
#   none | PII | PHI | financial | operational | credentials
#
# source: where the text entered the system
#   user_input | document | retrieval | model_output | system

SENSITIVITY_LEVELS = ("public", "internal", "confidential", "restricted")
DATA_TYPES = ("none", "PII", "PHI", "financial", "operational", "credentials")
SOURCES = ("user_input", "document", "retrieval", "model_output", "system")

# Patterns used for heuristic detection (not perfect classification).
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_API_KEY_RE = re.compile(
    r"\b(?:sk-|api[_-]?key[=:\s]|AIza)[A-Za-z0-9_\-]{16,}\b",
    re.IGNORECASE,
)
# Simple name-like cues often seen in support/HR style text.
_NAME_CUE_RE = re.compile(
    r"\b(?:my name is|i am|i'm|employee|patient|ssn|social security)\b",
    re.IGNORECASE,
)
_HEALTH_CUE_RE = re.compile(
    r"\b(?:diagnosis|medical|prescription|hipaa|patient|doctor|clinic)\b",
    re.IGNORECASE,
)
_FINANCIAL_CUE_RE = re.compile(
    r"\b(?:salary|bank account|routing number|credit card|ssn|tax id)\b",
    re.IGNORECASE,
)

_logger = logging.getLogger("rag.compliance")
if not _logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    _logger.addHandler(_handler)
    _logger.setLevel(logging.INFO)
    # Avoid duplicate lines if the root logger is also configured.
    _logger.propagate = False


def classify_text(text: str) -> dict[str, str]:
    """
    Heuristically classify text for sensitivity and data_type.

    Returns only sensitivity and data_type. Callers attach source separately.
    Prefer higher sensitivity when multiple signals appear.
    """
    if not text or not str(text).strip():
        return {"sensitivity": "public", "data_type": "none"}

    sample = str(text)
    sensitivity = "public"
    data_type = "none"

    def elevate(new_sensitivity: str, new_type: str) -> None:
        nonlocal sensitivity, data_type
        order = {level: i for i, level in enumerate(SENSITIVITY_LEVELS)}
        if order[new_sensitivity] > order[sensitivity]:
            sensitivity = new_sensitivity
        if data_type == "none" or new_type == "credentials":
            data_type = new_type
        elif new_type != "none" and data_type == "operational":
            data_type = new_type

    if _API_KEY_RE.search(sample):
        elevate("restricted", "credentials")
    if _SSN_RE.search(sample):
        elevate("restricted", "PII")
    if _CREDIT_CARD_RE.search(sample) and _FINANCIAL_CUE_RE.search(sample):
        elevate("restricted", "financial")
    if _EMAIL_RE.search(sample) or _PHONE_RE.search(sample):
        elevate("confidential", "PII")
    if _NAME_CUE_RE.search(sample):
        elevate("confidential", "PII")
    if _HEALTH_CUE_RE.search(sample):
        elevate("restricted", "PHI")
    if _FINANCIAL_CUE_RE.search(sample):
        elevate("confidential", "financial")

    return {"sensitivity": sensitivity, "data_type": data_type}


def tag_text(text: str, source: str) -> dict[str, Any]:
    """
    Attach compliance metadata to a piece of text.

    Returns:
        {
          "text": original text,
          "metadata": {sensitivity, data_type, source},
          "is_sensitive": True if not public / none
        }
    """
    classification = classify_text(text)
    metadata = {
        "sensitivity": classification["sensitivity"],
        "data_type": classification["data_type"],
        "source": source if source in SOURCES else "system",
    }
    is_sensitive = not (
        metadata["sensitivity"] == "public" and metadata["data_type"] == "none"
    )
    return {
        "text": text,
        "metadata": metadata,
        "is_sensitive": is_sensitive,
    }


def tag_documents(documents: list[str], source: str = "document") -> list[dict]:
    """Tag each document string; returns a list of tag_text() results."""
    return [tag_text(doc, source=source) for doc in documents]


def document_metadata_for_store(documents: list[str]) -> list[dict[str, str]]:
    """
    Build ChromaDB-compatible metadata dicts for document ingest.

    Chroma metadata values must be str, int, float, or bool — we use strings.
    """
    tagged = tag_documents(documents, source="document")
    return [
        {
            "sensitivity": item["metadata"]["sensitivity"],
            "data_type": item["metadata"]["data_type"],
            "source": item["metadata"]["source"],
        }
        for item in tagged
    ]


def redact_text(text: str, placeholder_style: str = "mask") -> str:
    """
    Mask or remove common sensitive patterns while keeping surrounding context.

    Args:
        text:               Raw text that may contain PII or secrets.
        placeholder_style:  "mask" keeps length cues ([REDACTED_EMAIL]);
                            "remove" drops the matched span entirely.

    Returns:
        A redacted copy of the text.
    """
    if text is None:
        return ""
    result = str(text)

    replacements = [
        (_API_KEY_RE, "[REDACTED_SECRET]"),
        (_SSN_RE, "[REDACTED_SSN]"),
        (_EMAIL_RE, "[REDACTED_EMAIL]"),
        (_PHONE_RE, "[REDACTED_PHONE]"),
        (_CREDIT_CARD_RE, "[REDACTED_CARD]"),
    ]

    for pattern, token in replacements:
        if placeholder_style == "remove":
            result = pattern.sub("", result)
        else:
            result = pattern.sub(token, result)

    # Collapse leftover whitespace from removals.
    if placeholder_style == "remove":
        result = re.sub(r"[ \t]{2,}", " ", result)
        result = re.sub(r"\n{3,}", "\n\n", result)

    return result.strip() if placeholder_style == "remove" else result


def should_redact_for_model(metadata: dict[str, str]) -> bool:
    """True when text is sensitive enough that we prefer redacting before the LLM."""
    sensitivity = metadata.get("sensitivity", "public")
    data_type = metadata.get("data_type", "none")
    return sensitivity in ("confidential", "restricted") or data_type in (
        "PII",
        "PHI",
        "financial",
        "credentials",
    )


def safe_for_model(text: str, metadata: dict[str, str] | None = None) -> str:
    """
    Optionally redact text before sending it to an external model.

    If metadata is omitted, classify the text first. Non-sensitive text
    is returned unchanged so usefulness is preserved.
    """
    meta = metadata or classify_text(text)
    if should_redact_for_model(meta):
        return redact_text(text)
    return text


def safe_log(message: str, *args: Any, level: int = logging.INFO, **kwargs: Any) -> None:
    """
    Log a message after redacting sensitive patterns.

    Use this at boundaries: user input, model output, errors, analytics.
    Extra args/kwargs are formatted into the message the same way as logging.
    """
    # Format first so redaction covers interpolated values, then redact.
    try:
        if args:
            formatted = message % args
        else:
            formatted = message
    except Exception:
        formatted = f"{message} {args}"

    _logger.log(level, redact_text(formatted), **kwargs)


def summarize_tags(tagged_items: list[dict]) -> dict[str, int]:
    """Count sensitivity levels across a list of tag_text() results (for debug)."""
    counts: dict[str, int] = {level: 0 for level in SENSITIVITY_LEVELS}
    for item in tagged_items:
        level = item.get("metadata", {}).get("sensitivity", "public")
        counts[level] = counts.get(level, 0) + 1
    return counts
