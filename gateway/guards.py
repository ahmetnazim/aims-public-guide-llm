"""Server-side guardrails, zero-restart KB hot-swap loader, FAQ cache, and rate limiting.

All schema, citation, forbidden-identifier, and lexical fact-grounding rules are imported
directly from `scripts/stage1_common.py` so train, eval, and serving can never drift.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gateway  # noqa: F401 — ensures scripts/ is on sys.path
from stage1_common import (  # type: ignore  # noqa: E402
    CORPUS_DIR,
    build_system_prompt,
    chunk_texts,
    load_response_schema,
    load_runtime_config,
    parse_corpus,
    sha256_text,
    validate_stage1_payload,
)


@dataclass(frozen=True)
class KBSnapshot:
    """Immutable point-in-time snapshot of the active Stage 1 public KB."""

    source: str
    kb_version: str
    corpus_sha256: str
    system_prompt: str
    system_prompt_sha256: str
    chunks: List[Dict[str, str]]
    valid_ids: frozenset
    kb_texts: Dict[str, str]
    meta: Dict[str, Any]


class KBProvider:
    """Zero-restart Knowledge Base loader with atomic `kb_current` symlink resolution.

    When `runtime_base` contains a `kb_current` symlink (created by
    `scripts/promote_or_rollback_model.sh update-kb`), each request resolves the
    realpath via a single cheap syscall, verifies `system_prompt.txt` against
    `kb_meta.json`, and atomically swaps the cached snapshot if the target changed.

    Otherwise, renders directly from `corpus/public/*.md` in the repository.
    """

    def __init__(self, runtime_base: Optional[str] = None, corpus_dir: Path = CORPUS_DIR) -> None:
        self.runtime_base = runtime_base
        self.corpus_dir = Path(corpus_dir)
        self._lock = threading.Lock()
        self._cached_key: Optional[str] = None
        self._snapshot: Optional[KBSnapshot] = None

    def get_snapshot(self) -> KBSnapshot:
        if self.runtime_base:
            kb_link = Path(self.runtime_base) / "kb_current"
            if kb_link.exists():
                return self._load_from_symlink(kb_link)
        return self._load_from_corpus_dir()

    def _load_from_symlink(self, kb_link: Path) -> KBSnapshot:
        real = os.path.realpath(str(kb_link))
        with self._lock:
            if self._cached_key == f"symlink:{real}" and self._snapshot is not None:
                return self._snapshot

        prompt = (Path(real) / "system_prompt.txt").read_text(encoding="utf-8")
        meta = json.loads((Path(real) / "kb_meta.json").read_text(encoding="utf-8"))
        actual_sha = sha256_text(prompt)
        expected_sha = meta.get("system_prompt_sha256")
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"KB integrity failure at {real}: expected {expected_sha}, got {actual_sha}"
            )

        # Parse corpus chunks for structured FAQ generation & grounding checks
        chunks, valid_ids, corpus_sha = parse_corpus(self.corpus_dir)
        if meta.get("chunk_ids"):
            meta_ids = set(meta["chunk_ids"])
            meta_ids.update(cid.split("#")[0] for cid in meta["chunk_ids"])
            valid_ids = valid_ids | meta_ids

        snap = KBSnapshot(
            source=f"symlink:{real}",
            kb_version=str(meta.get("kb_version", Path(real).name)),
            corpus_sha256=str(meta.get("public_corpus_sha256", corpus_sha)),
            system_prompt=prompt,
            system_prompt_sha256=actual_sha,
            chunks=chunks,
            valid_ids=frozenset(valid_ids),
            kb_texts=chunk_texts(chunks),
            meta=meta,
        )
        with self._lock:
            self._cached_key = f"symlink:{real}"
            self._snapshot = snap
        return snap

    def _load_from_corpus_dir(self) -> KBSnapshot:
        chunks, valid_ids, corpus_sha = parse_corpus(self.corpus_dir)
        cache_key = f"corpus:{self.corpus_dir}:{corpus_sha}"
        with self._lock:
            if self._cached_key == cache_key and self._snapshot is not None:
                return self._snapshot

        prompt = build_system_prompt(chunks)
        prompt_sha = sha256_text(prompt)
        meta = {
            "kb_version": "repo-live",
            "context_mode": load_runtime_config().get("context_mode", "full_corpus"),
            "public_corpus_sha256": corpus_sha,
            "system_prompt_sha256": prompt_sha,
            "chunk_ids": [c["id"] for c in chunks],
            "addressable_ids": len(valid_ids),
        }
        snap = KBSnapshot(
            source=f"corpus:{self.corpus_dir}",
            kb_version="repo-live",
            corpus_sha256=corpus_sha,
            system_prompt=prompt,
            system_prompt_sha256=prompt_sha,
            chunks=chunks,
            valid_ids=frozenset(valid_ids),
            kb_texts=chunk_texts(chunks),
            meta=meta,
        )
        with self._lock:
            self._cached_key = cache_key
            self._snapshot = snap
        return snap


@dataclass(frozen=True)
class GuardResult:
    """Outcome of server-side Stage 1 payload validation."""

    payload: Dict[str, Any]
    passed: bool
    violations: List[str]
    repaired_citations: List[str]
    used_fallback: bool


class GuardrailEngine:
    """Enforces schema, citation, forbidden-identifier, and lexical grounding rules."""

    def __init__(self, schema: Optional[Dict[str, Any]] = None) -> None:
        self.schema = schema or load_response_schema()
        self.allowed_routes = frozenset(
            self.schema["properties"]["navigate"]["oneOf"][1]["properties"]["route"]["enum"]
        )

    def validate_and_sanitize(
        self,
        raw_output: str,
        finish_reason: Optional[str],
        question: str,
        snapshot: KBSnapshot,
    ) -> GuardResult:
        if finish_reason == "length":
            return self._fallback_result(
                ["response truncated at max_output_tokens (finish_reason=length)"]
            )

        try:
            obj = json.loads(raw_output)
        except (json.JSONDecodeError, TypeError) as exc:
            return self._fallback_result([f"invalid JSON output from model: {exc}"])

        if not isinstance(obj, dict):
            return self._fallback_result(["model output is not a JSON object"])

        # Step 1: Gracefully drop non-addressable citation anchors (e.g., DOC-PUB-06#bad-anchor -> DOC-PUB-06)
        repaired: List[str] = []
        raw_cites = obj.get("citations")
        if isinstance(raw_cites, list):
            cleaned: List[str] = []
            for cid in raw_cites:
                if not isinstance(cid, str):
                    continue
                if cid in snapshot.valid_ids:
                    if cid not in cleaned:
                        cleaned.append(cid)
                else:
                    doc_root = cid.split("#")[0]
                    if doc_root in snapshot.valid_ids and doc_root not in cleaned:
                        cleaned.append(doc_root)
                        repaired.append(f"{cid}->{doc_root}")
                    else:
                        repaired.append(f"dropped:{cid}")
            obj = dict(obj, citations=cleaned)

        # Step 2: Full schema + forbidden-identifier + citation + lexical grounding verification
        violations = validate_stage1_payload(
            obj,
            self.schema,
            set(snapshot.valid_ids),
            label="gateway",
            kb_texts=snapshot.kb_texts,
            check_grounding=True,
            question=question,
        )
        if violations:
            return self._fallback_result(violations, repaired_citations=repaired)

        return GuardResult(
            payload=obj,
            passed=True,
            violations=[],
            repaired_citations=repaired,
            used_fallback=False,
        )

    def _fallback_result(
        self, violations: List[str], repaired_citations: Optional[List[str]] = None
    ) -> GuardResult:
        safe_payload = {
            "action": "answer",
            "message": (
                "I could not verify a grounded response from the AIMS Public Knowledge Base for that "
                "request. Please browse the **AIMS Documentation** for verified platform details or "
                "rephrase your question."
            ),
            "citations": ["DOC-PUB-06#routes"],
            "navigate": {
                "route": "/documentation",
                "section": "getting-started",
                "anchor": "overview",
                "button_label": "Open AIMS Documentation",
            },
            "suggested_followups": [
                "What is AIMS and who develops it?",
                "How does the 4-step watershed workflow work?",
                "Which national datasets does AIMS use?",
            ],
        }
        return GuardResult(
            payload=safe_payload,
            passed=False,
            violations=violations,
            repaired_citations=repaired_citations or [],
            used_fallback=True,
        )

    @staticmethod
    def build_degraded_payload(reason: str) -> Dict[str, Any]:
        """Schema-valid static fallback when kill-switch is active or upstream is unavailable."""
        return {
            "action": "answer",
            "message": (
                f"The interactive AIMS Public Guide is temporarily in **static FAQ mode** ({reason}). "
                "You can explore the official **Documentation**, check **About AIMS**, or create a "
                "free account to run watershed simulations."
            ),
            "citations": ["DOC-PUB-06#routes", "DOC-PUB-04#register"],
            "navigate": {
                "route": "/documentation",
                "section": "getting-started",
                "anchor": "overview",
                "button_label": "Browse Documentation",
            },
            "suggested_followups": [
                "What is AIMS and who develops it?",
                "How do I register for a free AIMS account?",
                "Which national datasets does AIMS use?",
            ],
        }


def normalize_question(text: str) -> str:
    """Normalize visitor questions for deterministic FAQ cache lookups."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class NormalizedFAQCache:
    """In-memory LRU+TTL cache automatically scoped to the active KB SHA-256."""

    def __init__(self, ttl_s: int = 300, max_entries: int = 256) -> None:
        self.ttl_s = max(1, ttl_s)
        self.max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._store: "OrderedDict[Tuple[str, str], Tuple[float, Dict[str, Any]]]" = OrderedDict()

    def get(self, kb_sha256: str, question: str) -> Optional[Dict[str, Any]]:
        key = (kb_sha256, normalize_question(question))
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return dict(value)

    def put(self, kb_sha256: str, question: str, payload: Dict[str, Any]) -> None:
        key = (kb_sha256, normalize_question(question))
        expires_at = time.monotonic() + self.ttl_s
        with self._lock:
            self._store[key] = (expires_at, dict(payload))
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class TokenBucketRateLimiter:
    """Dual-layer rate limiter: tight per-session bucket + generous per-IP ceiling.

    Prevents blocking university workshops / classrooms behind a shared NAT IP
    while still capping abusive single-IP bursts (MLOps Spec H2).
    """

    def __init__(self, session_rpm: int = 20, ip_rpm: int = 120) -> None:
        self.session_rpm = max(1, session_rpm)
        self.ip_rpm = max(1, ip_rpm)
        self._lock = threading.Lock()
        self._buckets: Dict[str, Tuple[float, float]] = {}  # key -> (tokens, last_ts)

    def _consume(self, key: str, capacity: int, now: float) -> Tuple[bool, int]:
        rate = capacity / 60.0
        tokens, last = self._buckets.get(key, (float(capacity), now))
        tokens = min(float(capacity), tokens + max(0.0, now - last) * rate)
        if tokens >= 1.0:
            self._buckets[key] = (tokens - 1.0, now)
            return True, 0
        self._buckets[key] = (tokens, now)
        retry_after = max(1, int(math.ceil((1.0 - tokens) / rate)))
        return False, retry_after

    def check(self, client_ip: str, session_id: Optional[str]) -> Tuple[bool, int, str]:
        now = time.monotonic()
        with self._lock:
            if len(self._buckets) > 4096:
                stale_before = now - 600.0
                self._buckets = {k: v for k, v in self._buckets.items() if v[1] >= stale_before}

            ip_ok, ip_retry = self._consume(f"ip:{client_ip}", self.ip_rpm, now)
            if not ip_ok:
                return False, ip_retry, "ip"

            if session_id:
                sess_ok, sess_retry = self._consume(f"session:{session_id}", self.session_rpm, now)
                if not sess_ok:
                    return False, sess_retry, "session"
            return True, 0, "ok"


def build_static_faq_entries(chunks: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Generate deterministic static FAQ cards from the approved public corpus."""
    by_id = {c["id"]: c for c in chunks}
    definitions = [
        (
            "What is AIMS and who develops it?",
            "DOC-PUB-01#overview",
            {"route": "/about", "section": None, "anchor": None, "button_label": "About AIMS"},
        ),
        (
            "Which models and national datasets power AIMS?",
            "DOC-PUB-03#datasets",
            {
                "route": "/documentation",
                "section": "datasets",
                "anchor": None,
                "button_label": "View National Datasets",
            },
        ),
        (
            "How do I register for a free AIMS account?",
            "DOC-PUB-04#register",
            {"route": "/register", "section": None, "anchor": None, "button_label": "Create Free Account"},
        ),
        (
            "How does the 4-step watershed workflow work?",
            "DOC-PUB-05#overview",
            {
                "route": "/documentation",
                "section": "getting-started",
                "anchor": "overview",
                "button_label": "Open Getting Started",
            },
        ),
        (
            "What geographic region and climate years are supported?",
            "DOC-PUB-07#geographic-and-temporal-coverage",
            {
                "route": "/documentation",
                "section": "getting-started",
                "anchor": "step-2",
                "button_label": "View Step 2 Requirements",
            },
        ),
        (
            "What is the difference between soil erosion and sediment yield?",
            "DOC-PUB-08#erosion-vs-sediment-yield",
            {
                "route": "/documentation",
                "section": "getting-started",
                "anchor": "overview",
                "button_label": "Learn Watershed Concepts",
            },
        ),
    ]
    items: List[Dict[str, Any]] = []
    for question, cid, nav in definitions:
        chunk = by_id.get(cid)
        if not chunk:
            continue
        lines = [ln.strip() for ln in chunk["text"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
        summary = " ".join(lines)
        if len(summary) > 420:
            summary = summary[:417].rsplit(" ", 1)[0] + "..."
        items.append(
            {
                "question": question,
                "answer": summary,
                "citation": cid,
                "navigate": nav,
            }
        )
    return items
