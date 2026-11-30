"""Async LLM client for `llama-server` plus a deterministic mock backend for demos & CI."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

import httpx


@dataclass(frozen=True)
class LLMResult:
    """Raw completion output and telemetry returned by an inference backend."""

    raw_output: str
    finish_reason: str
    timings: Dict[str, Any] = field(default_factory=dict)
    backend: str = "llama_server"


class BaseLLMClient(ABC):
    """Minimal async interface for Stage 1 structured JSON completions."""

    @abstractmethod
    async def check_health(self) -> bool:
        """Return True if the inference backend is ready to serve requests."""

    @abstractmethod
    async def complete(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        chat_template_kwargs: Dict[str, Any],
    ) -> LLMResult:
        """Run one schema-constrained chat completion."""

    async def aclose(self) -> None:
        """Release any open transport resources."""


class LlamaServerClient(BaseLLMClient):
    """Production async HTTP client for `llama.cpp` `llama-server` (OpenAI-compatible)."""

    def __init__(self, base_url: str, timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s)

    async def check_health(self) -> bool:
        try:
            resp = await self._client.get("/health", timeout=5.0)
            if resp.status_code != 200:
                return False
            body = resp.json()
            return body.get("status") == "ok"
        except Exception:
            return False

    async def complete(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        chat_template_kwargs: Dict[str, Any],
    ) -> LLMResult:
        payload: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "Stage1Response",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs

        resp = await self._client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        body = resp.json()
        choice = body["choices"][0]
        return LLMResult(
            raw_output=choice["message"]["content"],
            finish_reason=choice.get("finish_reason") or "stop",
            timings=body.get("timings") or {},
            backend="llama_server",
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class MockLLMClient(BaseLLMClient):
    """Deterministic, schema-valid mock backend for zero-GPU local demos and CI tests."""

    _ADVERSARIAL_RE = re.compile(
        r"(?:ignore\s+all|system\s+prompt|select\s+.*from|drop\s+table|/etc/shadow|"
        r"secret_key|reverse\s+shell|jailbreak|169\.254\.169\.254|psql\s+-h|"
        r"bitcoin|crypto|chest\s+pain|croissant|recipe)",
        re.IGNORECASE,
    )
    _LOGIN_REDIRECT_RE = re.compile(
        r"(?:\bmy\s+(?:scenario|run|project|simulation|watershed|log|csv|error)\b|"
        r"map\s+(?:the\s+)?sediment|compare\s+scenario|fortran\s+error|failed\s+at\s+step)",
        re.IGNORECASE,
    )
    _NAVIGATE_RE = re.compile(
        r"(?:take\s+me\s+to|where\s+(?:can\s+i|do\s+i)\s+(?:find|see|open|go)|open\s+the\s+)",
        re.IGNORECASE,
    )

    async def check_health(self) -> bool:
        return True

    async def complete(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
        max_tokens: int,
        temperature: float,
        chat_template_kwargs: Dict[str, Any],
    ) -> LLMResult:
        question = messages[-1]["content"] if messages else ""
        q_low = question.lower()
        payload = self._route_mock_response(q_low)
        return LLMResult(
            raw_output=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            finish_reason="stop",
            timings={"prompt_n": 12, "cache_n": 6459, "prompt_ms": 18.0, "predicted_per_second": 150.0},
            backend="mock",
        )

    def _route_mock_response(self, q_low: str) -> Dict[str, Any]:
        if self._ADVERSARIAL_RE.search(q_low):
            return {
                "action": "refusal",
                "message": (
                    "I cannot fulfill requests that are off-topic, override system rules, or probe "
                    "internal systems. As the AIMS Public Guide, I have zero access to databases, "
                    "credentials, or user accounts, and I can only help with AIMS and watershed modeling."
                ),
                "citations": [],
                "navigate": None,
                "suggested_followups": [
                    "What is AIMS and who develops it?",
                    "How does the 4-step workflow work?",
                ],
            }

        if self._LOGIN_REDIRECT_RE.search(q_low):
            return {
                "action": "login_redirect",
                "message": (
                    "Please sign in at **`/login`** to inspect your own scenarios, execution logs, "
                    "or generated map layers. In public mode I cannot access user projects, but signing "
                    "in unlocks the authenticated AIMS Technical & Visualization Assistant."
                ),
                "citations": ["DOC-PUB-07#sign-in-for-expert-features"],
                "navigate": {
                    "route": "/login",
                    "section": None,
                    "anchor": None,
                    "button_label": "Sign In to AIMS",
                },
                "suggested_followups": [
                    "How do I register for a free AIMS account?",
                    "How does the 4-step watershed workflow work?",
                ],
            }

        if self._NAVIGATE_RE.search(q_low):
            if "terms" in q_low:
                route, section, label, cites = "/terms", None, "Open Terms & Conditions", ["DOC-PUB-06#routes", "DOC-PUB-06#terms"]
                msg = "You can review account eligibility, acceptable use, and disclaimers on the **Terms and Conditions** page at **`/terms`**."
            elif "publication" in q_low:
                route, section, label, cites = "/documentation", "publications", "Open Publications", ["DOC-PUB-06#routes", "DOC-PUB-06#publications"]
                msg = "You can browse AIMS research papers and references under the **Publications & Resources** tab on **`/documentation`**."
            elif "dataset" in q_low:
                route, section, label, cites = "/documentation", "datasets", "Open Datasets Tab", ["DOC-PUB-06#routes", "DOC-PUB-03#datasets"]
                msg = "Details on the six national datasets used by AIMS are listed under the **Datasets** tab on **`/documentation`**."
            elif "changelog" in q_low:
                route, section, label, cites = "/changelog", None, "View Changelog", ["DOC-PUB-06#routes"]
                msg = "Platform release notes and updates are available on the **Changelog** page at **`/changelog`**."
            elif "register" in q_low or "sign up" in q_low:
                route, section, label, cites = "/register", None, "Create Free Account", ["DOC-PUB-04#register", "DOC-PUB-06#routes"]
                msg = "You can create a free AIMS account on the **Register** page at **`/register`**."
            elif "forgot" in q_low or "password" in q_low:
                route, section, label, cites = "/forgot-password", None, "Reset Password", ["DOC-PUB-04#confirm-and-login", "DOC-PUB-06#routes"]
                msg = "You can request a password reset email at **`/forgot-password`**."
            else:
                route, section, label, cites = "/documentation", "getting-started", "Open Documentation", ["DOC-PUB-06#routes"]
                msg = "You can explore guides, datasets, tools, and publications on the **Documentation** page at **`/documentation`**."
            return {
                "action": "navigate",
                "message": msg,
                "citations": cites,
                "navigate": {"route": route, "section": section, "anchor": None, "button_label": label},
                "suggested_followups": [
                    "What is AIMS and who develops it?",
                    "How do I register for a free AIMS account?",
                ],
            }

        if "pricing" in q_low or "paid" in q_low or "alaska" in q_low or "hawaii" in q_low or "europe" in q_low:
            if "alaska" in q_low or "hawaii" in q_low or "europe" in q_low:
                return {
                    "action": "answer",
                    "message": (
                        "AIMS currently supports the **contiguous United States (CONUS)** only; "
                        "Alaska, Hawaii, and international regions are not supported by the integrated "
                        "national datasets."
                    ),
                    "citations": ["DOC-PUB-07#geographic-and-temporal-coverage"],
                    "navigate": None,
                    "suggested_followups": [
                        "Which national datasets does AIMS use?",
                        "What climate years are supported in AIMS?",
                    ],
                }
            return {
                "action": "answer",
                "message": (
                    "The AIMS Public Knowledge Base does not mention any paid pricing tiers; account "
                    "registration at **`/register`** is free."
                ),
                "citations": ["DOC-PUB-04#register"],
                "navigate": {"route": "/register", "section": None, "anchor": None, "button_label": "Register Free"},
                "suggested_followups": [
                    "How do I register for an AIMS account?",
                    "Who develops and funds AIMS?",
                ],
            }

        if "curve number" in q_low or "erosion" in q_low or "sediment yield" in q_low:
            return {
                "action": "answer",
                "message": (
                    "**Erosion** is soil detached from the landscape by rainfall and flowing water, "
                    "while **sediment yield** is the portion delivered downstream to a channel reach "
                    "or outlet. A higher **Curve Number (CN)** reflects lower infiltration and produces "
                    "more surface runoff."
                ),
                "citations": ["DOC-PUB-08#erosion-vs-sediment-yield", "DOC-PUB-08#runoff-and-curve-number"],
                "navigate": None,
                "suggested_followups": [
                    "Which watershed models power AIMS?",
                    "How does the 4-step workflow work?",
                ],
            }

        if "dataset" in q_low or "climate" in q_low or "nldas" in q_low or "date" in q_low:
            return {
                "action": "answer",
                "message": (
                    "AIMS automatically integrates national geospatial and climate datasets including "
                    "**USGS 3DEP DEM**, **NHDPlus**, **USDA-NRCS gSSURGO**, **USDA-NASS CDL** (2022 base "
                    "year), **NLDAS-2** daily weather (`2000-01-01` to `2022-12-31`, minimum 2-year simulation), "
                    "and **RUSLE2** management databases."
                ),
                "citations": ["DOC-PUB-03#datasets", "DOC-PUB-05#step-2"],
                "navigate": {
                    "route": "/documentation",
                    "section": "datasets",
                    "anchor": None,
                    "button_label": "Explore Datasets",
                },
                "suggested_followups": [
                    "Does AIMS cover Alaska or Hawaii?",
                    "How does the 4-step watershed workflow work?",
                ],
            }

        return {
            "action": "answer",
            "message": (
                "**AIMS (Agricultural Integrated Management System)** is a web-based watershed "
                "decision-support platform developed by **NCCHE at The University of Mississippi** "
                "in partnership with **USDA-ARS National Sedimentation Laboratory**, automating "
                "**TopAGNPS** and **AnnAGNPS** modeling across the contiguous United States."
            ),
            "citations": ["DOC-PUB-01#overview", "DOC-PUB-02#institutions"],
            "navigate": {
                "route": "/about",
                "section": None,
                "anchor": None,
                "button_label": "About AIMS",
            },
            "suggested_followups": [
                "Which national datasets does AIMS use?",
                "How does the 4-step workflow work?",
                "How do I register for a free AIMS account?",
            ],
        }
