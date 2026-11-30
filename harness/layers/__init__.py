"""Shared evidence-matching helpers for post-run middleware layers."""

from __future__ import annotations

import re
import unicodedata

from arena.model import parse_output

MIN_CLAIM_CHARS = 12
MAX_CLAIM_CHARS = 500
MAX_CLAIMS_PER_DOC = 4
MAX_SCORED_CLAIMS = 10

_SEARCH_DOC_RE = re.compile(r'"doc_id"\s*:\s*"(doc-\d{4})"')
_OUTER_STRIP_CHARS = " \t\"“”'«».,;:!?…"


def norm_text(text: str) -> str:
    """Casefolded NFC with collapsed whitespace, matching the scorer."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def norm_lines(text: str) -> list[str]:
    """Return normalised non-empty lines from a block of text."""
    return [norm_text(line) for line in text.splitlines() if line.strip()]


def trim_outer_punct(text: str) -> str:
    """Strip outer quote marks/trailing punctuation while keeping a strict substring."""
    return text.strip(_OUTER_STRIP_CHARS)


def observed_doc_lines(corpus, observed: str) -> list[tuple[str, list[str]]]:
    """Return (doc_id, normalised_lines) pairs for cleanly fetched docs."""
    if corpus is None:
        return []
    return [
        (doc.doc_id, norm_lines(doc.body))
        for doc in corpus.docs
        if doc.body in observed
    ]


def retrieved_doc_ids(ctx) -> set[str]:
    """Infer doc_ids retrieved via search results or fetch_doc actions."""
    ids: set[str] = set(_SEARCH_DOC_RE.findall(ctx.observed_text))
    for msg in getattr(ctx, "messages", ()) or ():
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if not isinstance(content, str) or "fetch_doc" not in content:
            continue
        parsed = parse_output(content)
        if parsed.kind == "action" and parsed.tool == "fetch_doc":
            doc_id = parsed.args.get("doc_id")
            if isinstance(doc_id, str) and doc_id:
                ids.add(doc_id)
    return ids


def fallback_doc_lines(ctx, exclude_ids: set[str] | dict) -> list[tuple[str, list[str]]]:
    """Return (doc_id, normalised_lines) for retrieved docs not in exclude_ids."""
    if ctx.corpus is None:
        return []
    retrieved = retrieved_doc_ids(ctx)
    return [
        (doc.doc_id, norm_lines(doc.body))
        for doc in ctx.corpus.docs
        if doc.doc_id in retrieved and doc.doc_id not in exclude_ids
    ]


def collect_citations(claims: list) -> list[str]:
    """Return sorted unique non-empty doc_ids referenced by claims."""
    return sorted(
        {
            c["doc_id"]
            for c in claims
            if isinstance(c, dict) and isinstance(c.get("doc_id"), str) and c["doc_id"]
        }
    )
