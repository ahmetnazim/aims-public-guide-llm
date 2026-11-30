"""Production FastAPI SSE gateway for AIMS Stage 1 Public Guide (`aims-public-4b`).

Features:
  - Server-framed SSE streaming (`status` -> `meta` -> `delta` -> `done`) with `X-Accel-Buffering: no`
  - Server-side schema, citation, forbidden-identifier, and lexical grounding verification
    performed *before* any text reaches the browser
  - Zero-restart atomic KB hot-swap via `kb_current` symlink (`KBProvider`)
  - Normalized FAQ TTL cache automatically scoped to the active KB SHA-256
  - Dual-layer rate limiting (per-session bucket + higher per-IP ceiling for NAT classrooms)
  - Kill-switch (`ASSISTANT_PUBLIC_ENABLED=false`) & automatic degraded static FAQ fallback
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

import gateway  # noqa: F401
from gateway import __version__
from gateway.config import GatewaySettings
from gateway.guards import (
    GuardrailEngine,
    KBProvider,
    KBSnapshot,
    NormalizedFAQCache,
    TokenBucketRateLimiter,
    build_static_faq_entries,
)
from gateway.llm_client import BaseLLMClient, LlamaServerClient, MockLLMClient
from stage1_common import load_runtime_config  # type: ignore  # noqa: E402

logger = logging.getLogger("aims.stage1.gateway")


class ChatRequest(BaseModel):
    """Single-turn, stateless public visitor query (no conversation history)."""

    question: str = Field(..., min_length=1, max_length=300, description="Visitor question (1-300 chars).")
    session_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional opaque browser session identifier for fair per-session rate limiting.",
    )

    @field_validator("question")
    @classmethod
    def _strip_nonempty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class NavigateModel(BaseModel):
    route: str
    section: Optional[str] = None
    anchor: Optional[str] = None
    button_label: str


class Stage1PayloadModel(BaseModel):
    action: str
    message: str
    citations: List[str]
    navigate: Optional[NavigateModel] = None
    suggested_followups: List[str]


class ChatMetaModel(BaseModel):
    kb_version: str
    kb_sha256: str
    backend: str
    cache_hit: bool
    degraded: bool
    guard_passed: bool
    guard_violations: List[str] = Field(default_factory=list)
    latency_ms: float


class ChatResponseModel(BaseModel):
    response: Stage1PayloadModel
    meta: ChatMetaModel


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _chunk_text(text: str, target_chars: int = 48) -> List[str]:
    """Split a validated Markdown message into clean chunks for smooth SSE rendering."""
    if len(text) <= target_chars:
        return [text]
    chunks: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        end = min(n, pos + target_chars)
        if end < n:
            split_at = text.rfind(" ", pos + 1, end + 1)
            if split_at > pos:
                end = split_at + 1
        chunks.append(text[pos:end])
        pos = end
    return chunks


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class Stage1Service:
    """Core orchestrator shared by `/api/v1/chat` and `/api/v1/chat/stream`."""

    def __init__(
        self,
        settings: GatewaySettings,
        llm_client: BaseLLMClient,
        kb_provider: KBProvider,
        guards: GuardrailEngine,
        faq_cache: NormalizedFAQCache,
        rate_limiter: TokenBucketRateLimiter,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.kb_provider = kb_provider
        self.guards = guards
        self.faq_cache = faq_cache
        self.rate_limiter = rate_limiter
        self.runtime_cfg = load_runtime_config()

    async def execute_turn(self, question: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        snapshot: KBSnapshot = self.kb_provider.get_snapshot()

        if not self.settings.assistant_public_enabled:
            payload = self.guards.build_degraded_payload("kill-switch enabled")
            return {
                "stage": "degraded",
                "payload": payload,
                "kb_version": snapshot.kb_version,
                "kb_sha256": snapshot.system_prompt_sha256,
                "backend": "static_faq",
                "cache_hit": False,
                "degraded": True,
                "guard_passed": True,
                "guard_violations": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        cached = self.faq_cache.get(snapshot.system_prompt_sha256, question)
        if cached is not None:
            return {
                "stage": "cache_hit",
                "payload": cached,
                "kb_version": snapshot.kb_version,
                "kb_sha256": snapshot.system_prompt_sha256,
                "backend": "faq_cache",
                "cache_hit": True,
                "degraded": False,
                "guard_passed": True,
                "guard_violations": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        messages = [
            {"role": "system", "content": snapshot.system_prompt},
            {"role": "user", "content": question},
        ]
        max_tokens = int(self.runtime_cfg["generation"]["max_output_tokens"])
        temperature = float(self.runtime_cfg["generation"]["temperature"])
        tpl_kwargs = {"enable_thinking": self.settings.enable_thinking}

        try:
            result = await self.llm_client.complete(
                messages=messages,
                schema=self.guards.schema,
                max_tokens=max_tokens,
                temperature=temperature,
                chat_template_kwargs=tpl_kwargs,
            )
        except Exception as exc:
            logger.warning("Upstream LLM completion failed; falling back to static FAQ mode: %r", exc)
            payload = self.guards.build_degraded_payload("inference backend temporarily unavailable")
            return {
                "stage": "degraded",
                "payload": payload,
                "kb_version": snapshot.kb_version,
                "kb_sha256": snapshot.system_prompt_sha256,
                "backend": "static_faq",
                "cache_hit": False,
                "degraded": True,
                "guard_passed": True,
                "guard_violations": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        guard_res = self.guards.validate_and_sanitize(
            raw_output=result.raw_output,
            finish_reason=result.finish_reason,
            question=question,
            snapshot=snapshot,
        )
        if guard_res.repaired_citations:
            logger.info("Repaired citations for public turn: %s", guard_res.repaired_citations)
        if not guard_res.passed:
            logger.warning("Blocked unverified LLM payload; violations=%s", guard_res.violations)
        elif guard_res.payload.get("action") in ("answer", "navigate"):
            self.faq_cache.put(snapshot.system_prompt_sha256, question, guard_res.payload)

        return {
            "stage": "generated",
            "payload": guard_res.payload,
            "kb_version": snapshot.kb_version,
            "kb_sha256": snapshot.system_prompt_sha256,
            "backend": result.backend,
            "cache_hit": False,
            "degraded": False,
            "guard_passed": guard_res.passed,
            "guard_violations": guard_res.violations,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def create_app(
    settings: Optional[GatewaySettings] = None,
    llm_client: Optional[BaseLLMClient] = None,
    kb_provider: Optional[KBProvider] = None,
) -> FastAPI:
    """Application factory supporting clean dependency injection for tests and production."""
    cfg = settings or GatewaySettings.from_env()
    client: BaseLLMClient = llm_client or (
        MockLLMClient()
        if cfg.llm_backend == "mock"
        else LlamaServerClient(cfg.llama_server_url, timeout_s=cfg.request_timeout_s)
    )
    provider = kb_provider or KBProvider(runtime_base=cfg.runtime_base)
    guards = GuardrailEngine()
    faq_cache = NormalizedFAQCache(ttl_s=cfg.faq_cache_ttl_s, max_entries=cfg.faq_cache_max_entries)
    rate_limiter = TokenBucketRateLimiter(session_rpm=cfg.session_rpm, ip_rpm=cfg.ip_rpm)
    service = Stage1Service(cfg, client, provider, guards, faq_cache, rate_limiter)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Eagerly validate KB integrity on boot
        provider.get_snapshot()
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(
        title="AIMS Stage 1 Public Guide Gateway",
        version=__version__,
        description=(
            "Zero-DB, grammar-constrained Cache-Augmented Generation (CAG) SSE gateway for "
            "the AIMS Public Guide (NCCHE / The University of Mississippi & USDA-ARS-NSL)."
        ),
        lifespan=lifespan,
    )
    app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Session-Id"],
    )

    def _enforce_limits(request: Request, req_body: ChatRequest) -> None:
        if len(req_body.question) > cfg.max_question_chars:
            raise HTTPException(
                status_code=422,
                detail=f"question exceeds max length of {cfg.max_question_chars} characters",
            )
        client_ip = _extract_client_ip(request)
        session_id = req_body.session_id or request.headers.get("x-session-id")
        allowed, retry_after, scope = service.rate_limiter.check(client_ip, session_id)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({scope} bucket). Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    @app.get("/healthz")
    async def healthz() -> Dict[str, Any]:
        snap = service.kb_provider.get_snapshot()
        return {
            "status": "ok",
            "version": __version__,
            "backend": cfg.llm_backend,
            "public_enabled": cfg.assistant_public_enabled,
            "kb_version": snap.kb_version,
            "kb_sha256": snap.system_prompt_sha256,
            "addressable_kb_ids": len(snap.valid_ids),
        }

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        try:
            snap = service.kb_provider.get_snapshot()
        except Exception as exc:
            return JSONResponse(status_code=503, content={"status": "unhealthy", "reason": str(exc)})
        if not cfg.assistant_public_enabled:
            return JSONResponse(
                status_code=200,
                content={"status": "degraded_static_faq", "kb_version": snap.kb_version},
            )
        healthy = await service.llm_client.check_health()
        if not healthy:
            return JSONResponse(
                status_code=503,
                content={"status": "upstream_unavailable", "backend": cfg.llm_backend},
            )
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "backend": cfg.llm_backend, "kb_version": snap.kb_version},
        )

    @app.get("/api/v1/faq")
    async def static_faq() -> Dict[str, Any]:
        snap = service.kb_provider.get_snapshot()
        return {
            "kb_version": snap.kb_version,
            "kb_sha256": snap.system_prompt_sha256,
            "items": build_static_faq_entries(snap.chunks),
        }

    @app.post("/api/v1/chat", response_model=ChatResponseModel)
    async def chat_json(req: ChatRequest, request: Request) -> ChatResponseModel:
        _enforce_limits(request, req)
        try:
            outcome = await service.execute_turn(req.question)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return ChatResponseModel(
            response=Stage1PayloadModel(**outcome["payload"]),
            meta=ChatMetaModel(
                kb_version=outcome["kb_version"],
                kb_sha256=outcome["kb_sha256"],
                backend=outcome["backend"],
                cache_hit=outcome["cache_hit"],
                degraded=outcome["degraded"],
                guard_passed=outcome["guard_passed"],
                guard_violations=outcome["guard_violations"],
                latency_ms=outcome["latency_ms"],
            ),
        )

    @app.post("/api/v1/chat/stream")
    async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        _enforce_limits(request, req)
        # Check KB integrity before opening the SSE stream
        try:
            service.kb_provider.get_snapshot()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        async def event_generator() -> AsyncIterator[str]:
            yield _sse_event("status", {"stage": "validating"})
            outcome = await service.execute_turn(req.question)
            if outcome["cache_hit"]:
                yield _sse_event("status", {"stage": "cache_hit"})
            elif outcome["degraded"]:
                yield _sse_event("status", {"stage": "degraded"})
            else:
                yield _sse_event("status", {"stage": "verified"})

            payload = outcome["payload"]
            yield _sse_event(
                "meta",
                {
                    "action": payload["action"],
                    "citations": payload["citations"],
                    "navigate": payload["navigate"],
                    "suggested_followups": payload["suggested_followups"],
                    "kb_version": outcome["kb_version"],
                    "kb_sha256": outcome["kb_sha256"],
                    "cache_hit": outcome["cache_hit"],
                    "degraded": outcome["degraded"],
                    "guard_passed": outcome["guard_passed"],
                },
            )
            for piece in _chunk_text(payload["message"], cfg.sse_chunk_chars):
                yield _sse_event("delta", {"text": piece})
                await asyncio.sleep(0)

            yield _sse_event(
                "done",
                {
                    "latency_ms": outcome["latency_ms"],
                    "backend": outcome["backend"],
                    "cache_hit": outcome["cache_hit"],
                    "degraded": outcome["degraded"],
                    "guard_passed": outcome["guard_passed"],
                    "guard_violations": outcome["guard_violations"],
                },
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
