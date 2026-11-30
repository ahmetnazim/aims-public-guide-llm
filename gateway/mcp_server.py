"""Read-only Model Context Protocol (MCP) server for AIMS Stage 1 Public Guide.

Exposes the curated AIMS Public Knowledge Base (`DOC-PUB-01..08`) and the exact
Stage 1 response/grounding verifier as safe, zero-DB, read-only MCP tools & resources.

Run via stdio (for Claude Desktop, Cursor, Antigravity, or any MCP client):
  python -m gateway.mcp_server
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import gateway  # noqa: F401
from gateway.guards import GuardrailEngine, KBProvider
from stage1_common import estimate_tokens, load_runtime_config  # type: ignore  # noqa: E402

_DEFAULT_PROVIDER = KBProvider()
_DEFAULT_GUARDS = GuardrailEngine()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def search_public_kb(
    query: str,
    top_k: int = 5,
    provider: Optional[KBProvider] = None,
) -> Dict[str, Any]:
    """Search approved AIMS public KB chunks (`DOC-PUB-01..08`) by keyword overlap."""
    kb = (provider or _DEFAULT_PROVIDER).get_snapshot()
    q_tokens = set(_tokenize(query))
    k = max(1, min(int(top_k), 10))
    scored: List[tuple[int, Dict[str, str]]] = []
    for chunk in kb.chunks:
        haystack = set(_tokenize(f"{chunk['id']} {chunk['title']} {chunk['text']}"))
        overlap = len(q_tokens & haystack)
        if overlap > 0:
            scored.append((overlap, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]["id"]))
    hits = [
        {
            "chunk_id": chunk["id"],
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "score": score,
            "excerpt": chunk["text"],
        }
        for score, chunk in scored[:k]
    ]
    return {
        "query": query,
        "kb_version": kb.kb_version,
        "corpus_sha256": kb.corpus_sha256,
        "results": hits,
    }


def get_kb_chunk(chunk_id: str, provider: Optional[KBProvider] = None) -> Dict[str, Any]:
    """Fetch a single addressable chunk (e.g., `DOC-PUB-03#datasets`) or full doc card (`DOC-PUB-03`)."""
    kb = (provider or _DEFAULT_PROVIDER).get_snapshot()
    exact = [c for c in kb.chunks if c["id"] == chunk_id]
    if exact:
        return {"found": True, "chunk_id": chunk_id, "chunks": exact}
    doc_chunks = [c for c in kb.chunks if c["doc_id"] == chunk_id]
    if doc_chunks:
        return {"found": True, "doc_id": chunk_id, "chunks": doc_chunks}
    return {
        "found": False,
        "error": f"Unknown chunk or doc ID: {chunk_id!r}",
        "valid_doc_ids": sorted({c["doc_id"] for c in kb.chunks}),
    }


def verify_stage1_response(
    payload_json: str,
    question: str = "",
    provider: Optional[KBProvider] = None,
    guards: Optional[GuardrailEngine] = None,
) -> Dict[str, Any]:
    """Validate a candidate Stage 1 JSON response against schema, anti-leak, citation, and grounding rules."""
    kb = (provider or _DEFAULT_PROVIDER).get_snapshot()
    eng = guards or _DEFAULT_GUARDS
    res = eng.validate_and_sanitize(
        raw_output=payload_json,
        finish_reason="stop",
        question=question,
        snapshot=kb,
    )
    return {
        "passed": res.passed,
        "used_fallback": res.used_fallback,
        "violations": res.violations,
        "repaired_citations": res.repaired_citations,
        "validated_payload": res.payload,
    }


def get_kb_status(provider: Optional[KBProvider] = None) -> Dict[str, Any]:
    """Report active KB version, SHA-256 hashes, chunk count, and CAG token-budget headroom."""
    kb = (provider or _DEFAULT_PROVIDER).get_snapshot()
    cfg = load_runtime_config()
    est_tokens = estimate_tokens(kb.system_prompt, cfg)
    budget = int(cfg["kb_max_tokens_estimate"])
    return {
        "kb_version": kb.kb_version,
        "source": kb.source,
        "corpus_sha256": kb.corpus_sha256,
        "system_prompt_sha256": kb.system_prompt_sha256,
        "chunk_count": len(kb.chunks),
        "addressable_ids": len(kb.valid_ids),
        "system_prompt_tokens_estimate": est_tokens,
        "kb_max_tokens_estimate": budget,
        "token_headroom": budget - est_tokens,
    }


def list_kb_index(provider: Optional[KBProvider] = None) -> str:
    """Render a compact JSON index of all approved AIMS public KB chunks."""
    kb = (provider or _DEFAULT_PROVIDER).get_snapshot()
    index = {
        "kb_version": kb.kb_version,
        "corpus_sha256": kb.corpus_sha256,
        "chunks": [{"id": c["id"], "doc_id": c["doc_id"], "title": c["title"]} for c in kb.chunks],
    }
    return json.dumps(index, indent=2, ensure_ascii=False)


def build_mcp_server():
    """Construct the FastMCP server instance (requires optional `mcp` extra)."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The optional `mcp` package is required to run the MCP server. "
            "Install with: pip install -e '.[mcp]'"
        ) from exc

    mcp = FastMCP("aims-public-guide")

    @mcp.tool()
    def aims_search_public_kb(query: str, top_k: int = 5) -> Dict[str, Any]:
        """Search the approved AIMS Public Knowledge Base (`DOC-PUB-01..08`) for grounded excerpts."""
        return search_public_kb(query=query, top_k=top_k)

    @mcp.tool()
    def aims_get_kb_chunk(chunk_id: str) -> Dict[str, Any]:
        """Fetch an exact AIMS public KB chunk (e.g., `DOC-PUB-03#datasets`) or full document card."""
        return get_kb_chunk(chunk_id=chunk_id)

    @mcp.tool()
    def aims_verify_stage1_response(payload_json: str, question: str = "") -> Dict[str, Any]:
        """Verify a Stage 1 JSON response for schema compliance, citations, anti-leak, and lexical fact grounding."""
        return verify_stage1_response(payload_json=payload_json, question=question)

    @mcp.tool()
    def aims_get_kb_status() -> Dict[str, Any]:
        """Inspect active Stage 1 KB version, SHA-256 provenance, and CAG token-budget headroom."""
        return get_kb_status()

    @mcp.resource("aims://kb/index")
    def aims_kb_index_resource() -> str:
        """Addressable index of all approved AIMS Public Knowledge Base chunks."""
        return list_kb_index()

    return mcp


def main() -> None:
    server = build_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
