"""Environment-driven configuration for the Stage 1 FastAPI SSE gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return float(raw.strip())


def _env_list(name: str, default: List[str]) -> List[str]:
    raw = os.environ.get(name)
    if raw is None:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class GatewaySettings:
    """Runtime settings for the Stage 1 public gateway."""

    llm_backend: str = "llama_server"  # "llama_server" | "mock"
    llama_server_url: str = "http://127.0.0.1:8080"
    runtime_base: Optional[str] = None  # e.g. "/srv/models/aims-public-4b" for kb_current hot-swap
    assistant_public_enabled: bool = True
    max_question_chars: int = 300
    session_rpm: int = 20
    ip_rpm: int = 120
    faq_cache_ttl_s: int = 300
    faq_cache_max_entries: int = 256
    request_timeout_s: float = 60.0
    sse_chunk_chars: int = 48
    enable_thinking: bool = False
    cors_origins: List[str] = field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "https://aims.ncche.olemiss.edu",
        ]
    )

    @classmethod
    def from_env(cls) -> "GatewaySettings":
        backend = os.environ.get("LLM_BACKEND", "llama_server").strip().lower()
        if backend not in ("llama_server", "mock"):
            raise ValueError(f"Unsupported LLM_BACKEND={backend!r}; expected 'llama_server' or 'mock'")
        runtime_base = os.environ.get("AIMS_RUNTIME_BASE") or None
        return cls(
            llm_backend=backend,
            llama_server_url=os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/"),
            runtime_base=runtime_base,
            assistant_public_enabled=_env_bool("ASSISTANT_PUBLIC_ENABLED", True),
            max_question_chars=_env_int("AIMS_MAX_QUESTION_CHARS", 300),
            session_rpm=_env_int("AIMS_SESSION_RPM", 20),
            ip_rpm=_env_int("AIMS_IP_RPM", 120),
            faq_cache_ttl_s=_env_int("AIMS_FAQ_CACHE_TTL_S", 300),
            faq_cache_max_entries=_env_int("AIMS_FAQ_CACHE_MAX_ENTRIES", 256),
            request_timeout_s=_env_float("AIMS_REQUEST_TIMEOUT_S", 60.0),
            sse_chunk_chars=_env_int("AIMS_SSE_CHUNK_CHARS", 48),
            enable_thinking=_env_bool("AIMS_ENABLE_THINKING", False),
            cors_origins=_env_list(
                "AIMS_CORS_ORIGINS",
                [
                    "http://localhost:5173",
                    "http://127.0.0.1:5173",
                    "https://aims.ncche.olemiss.edu",
                ],
            ),
        )
