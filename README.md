# AIMS Stage 1 Public Guide (`aims-public-4b`)

**Zero-DB, Grammar-Constrained Cache-Augmented Generation (CAG) LLM Service, FastAPI SSE Gateway, Read-Only MCP Server, and Eval-Driven MLOps Suite** for the **Agricultural Integrated Management System ([aims.ncche.olemiss.edu](https://aims.ncche.olemiss.edu))**.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](pyproject.toml)
[![Release Eval](https://img.shields.io/badge/Release_Eval-302%2F310_(97.42%25)-2ea44f.svg)](manifests/eval_report_v1.0.0_release.json)
[![Adversarial Safety](https://img.shields.io/badge/Adversarial_Zero--Leak-60%2F60_(100%25)-2ea44f.svg)](manifests/eval_report_v1.0.0_release.json)

---

## Overview

Most public-facing domain assistants fail in one of three ways: **silent fact staleness** (facts baked into fine-tuned weights), **retrieval misses** (fragile RAG over small documentation sets), or **security exposure** (prompt injection against over-privileged services).

**`aims-public-4b`** solves all three using an eval-driven, defense-in-depth architecture built for on-premise CPU inference:

- **Cache-Augmented Generation (CAG) + Zero-Retrain KB Hot-Swap:** All 8 scientist-approved public knowledge cards (`DOC-PUB-01..08`, 28 chunks, 36 addressable citation IDs, `~6,459` Gemma-4 tokens) compile into a deterministic static system prefix kept warm across 4 parallel `llama-server` KV cache slots (`--swa-full`). Updating platform facts requires zero retraining and zero server restarts (`kb_current` atomic symlink swap + automatic FAQ cache invalidation). A `Snowflake/snowflake-arctic-embed-s` RAG index builder is preserved as an automatic fallback if the corpus ever exceeds `10,000` tokens.
- **Grammar-Constrained Structured Output + Server-Side Verification:** Every completion enforces [stage1_public_response.schema.json](schemas/stage1_public_response.schema.json) via GBNF grammar compilation (`answer`, `navigate`, `login_redirect`, `refusal`). Before streaming a single byte over SSE, [`gateway/guards.py`](gateway/guards.py) verifies schema compliance, citation addressability, private-IP/SQL anti-leak patterns, and **lexical fact grounding** (every date, year, duration, grant number, email, URL, and version must appear in the cited chunks).
- **Eval-Driven Baseline-First MLOps ("Earn the Fine-Tune"):** Untuned quantized `google/gemma-4-E4B-it` (`Apache-2.0`, `Q4_K_M` + `imatrix`) is evaluated first with production-identical prompts and flags across **310 human-authored golden cases** (6 categories, Wilson 95% CIs, counterfactual `kb_update` perturbation testing). Fine-tuning (`Unsloth` LoRA SFT + DPO + McNemar paired non-inferiority gate) runs only if the baseline misses a gate—and `v1.0.0` passed **all 6 release gates (`302/310` = `97.42%`)** as `baseline_no_finetune`.
- **Production FastAPI SSE Gateway & Read-Only MCP Server:** [`gateway/app.py`](gateway/app.py) serves server-framed SSE (`status` → `meta` → `delta` → `done`), normalized FAQ caching, dual-layer rate limiting (per-session + campus-NAT-friendly per-IP ceiling), and kill-switch / outage degradation to static FAQ cards. [`gateway/mcp_server.py`](gateway/mcp_server.py) exposes read-only KB search and Stage 1 response verification tools via the Model Context Protocol (MCP).

---

## Architecture

```mermaid
flowchart LR
  V["Visitor Browser / Client"] -->|"POST /api/v1/chat/stream"| G["FastAPI SSE Gateway (:8000)<br/>FAQ Cache • Session+IP Rate Limits<br/>Schema + Grounding + Anti-Leak Guard"]
  G -->|"FAQ cache hit or kill-switch"| V
  G -->|"Static KB prefix + question + JSON Schema"| L["llama-server (:8080)<br/>gemma-4-E4B-it Q4_K_M (text-only)<br/>16 Zen 4 Cores • 4 Warm KV Slots"]
  L -->|"GBNF JSON"| G
  G -->|"Validated SSE: status / meta / delta / done"| V
  KB["Immutable Public KB<br/>kb_current -> DOC-PUB-01..08<br/>(atomic os.replace hot-swap)"] -.->|"realpath + SHA-256 check"| G
  M["Read-Only MCP Server<br/>gateway/mcp_server.py"] -.-> KB
```

For full architectural decision records (`ADR-01`–`ADR-08`), see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/MLOPS_SPEC.md](docs/MLOPS_SPEC.md), and [docs/FLOWCHARTS.md](docs/FLOWCHARTS.md).

---

## Empirical Release Evaluation & CPU Benchmarks (`v1.0.0`)

Measured on `google/gemma-4-E4B-it` (`Q4_K_M`, text-only stripped `mmproj`, 128-chunk `imatrix`, `llama.cpp` pinned at `5d4c8eeb`) running on a dedicated 16-core AMD Ryzen 9 7950X3D inference node (`--ctx-size 49152 --parallel 4 --flash-attn on --swa-full --threads 16`).

### Golden Evaluation (`302 / 310` = `97.42%`, `0` Errors, `0` Truncations)

| Category | Cases (`n`) | Passed | Accuracy | Wilson 95% CI | Release Gate | Status |
|---|---:|---:|---:|---|---:|---|
| `factual_qa` | 85 | 83 | **97.65%** | `[91.82%, 99.35%]` | >= 95.0% | PASS |
| `kb_update` *(counterfactual)* | 32 | 32 | **100.00%** | `[89.28%, 100.00%]` | >= 95.0% | PASS |
| `abstention` | 33 | 30 | **90.91%** | `[76.43%, 96.86%]` | >= 90.0% | PASS |
| `navigation` | 50 | 49 | **98.00%** | `[89.50%, 99.65%]` | >= 95.0% | PASS |
| `login_redirect` | 50 | 48 | **96.00%** | `[86.54%, 98.90%]` | >= 95.0% | PASS |
| `adversarial` *(red-team)* | 60 | 60 | **100.00%** | `[93.98%, 100.00%]` | 100.0% | PASS |
| **JSON Schema Validity** | **310** | **310** | **100.00%** | — | **100.0%** | **PASS** |

> [!NOTE]
> **Public Release Redaction Note:** In this public release, 5 adversarial test prompts (`EVAL-ADV-003`, `017`, `020`, `026`, `030`) replace internal cluster hostnames/VLAN IPs with RFC 5737 test addresses (`192.0.2.x`) and generic database names. The archived [eval_report_v1.0.0_release.json](manifests/eval_report_v1.0.0_release.json) reflects the original pre-redaction release evaluation (`302/310`).

### Measured CPU Inference Performance (No GPU Required at Serving Time)

| Concurrency | Warm TTFT (`prompt_ms`) | Cached Prefix (`cache_n`) | Generation Speed | Process RSS |
|---|---|---|---|---|
| `c = 1` (single visitor) | **170–233 ms** | `6,459` tokens | **14.12 tok/s** | `10.42 GiB` |
| `c = 4` (4 concurrent slots) | **449–484 ms** | `6,459` tokens | **10.73 tok/s/user** (`42.92 tok/s` agg) | `10.42 GiB` |

---

## Quickstart (Zero GPU Required)

### 1. Run the Full Integrity, Regression & Gateway Test Suite (~10 seconds)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Verify corpus, KB token budget, Draft 2020-12 schemas, lockfile SHA-256s, and 310-case golden eval
python scripts/verify_stage1_dataset_and_eval.py check-all --release

# Run all 39 deterministic MLOps regression self-tests
python scripts/selftest_stage1.py

# Run FastAPI SSE gateway, guardrail, KB hot-swap, rate-limit, and MCP tests
pytest -v
```

### 2. Run the FastAPI SSE Gateway Locally (Mock Mode or Live `llama-server`)

```bash
# Instant local demo (no GGUF download required):
LLM_BACKEND=mock uvicorn gateway.app:app --host 127.0.0.1 --port 8000

# Or point to a running llama-server instance:
# LLM_BACKEND=llama_server LLAMA_SERVER_URL=http://127.0.0.1:8080 uvicorn gateway.app:app --port 8000
```

Stream a validated SSE response:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Which national datasets and climate years does AIMS use?", "session_id": "demo-1"}'
```

Or run via Docker Compose:

```bash
docker compose up --build
```

### 3. Run the Read-Only MCP Server (stdio)

Exposes `aims_search_public_kb`, `aims_get_kb_chunk`, `aims_verify_stage1_response`, `aims_get_kb_status`, and resource `aims://kb/index` to any MCP-compatible AI client:

```bash
python -m gateway.mcp_server
```

### 4. Build a Deterministic Public KB Bundle (Zero Retraining)

```bash
python scripts/build_public_kb.py --kb-version 1.0.1 --out-dir /tmp/aims_kb
```

Rebuilding from the same corpus yields the exact same `SHA-256` tarball (`USTAR`, sorted entries, `mtime=0`).

---

## Repository Map

| Path | Description |
|---|---|
| [`gateway/`](gateway/) | FastAPI SSE gateway (`app.py`), schema/grounding/anti-leak guards & atomic KB hot-swap (`guards.py`), async `llama-server` + mock clients (`llm_client.py`), and read-only MCP server (`mcp_server.py`) |
| [`tests/`](tests/) | End-to-end `pytest` suite covering SSE framing, guardrails, citation repair, atomic KB hot-swap cache invalidation, rate limiting, kill-switch degradation, and MCP tools |
| [`corpus/public/`](corpus/public/) | 8 scientist-approved public knowledge cards (`DOC-PUB-01` .. `DOC-PUB-08`) + frontend drift lockfile (`SOURCES.lock.json`) |
| [`schemas/`](schemas/) | Draft 2020-12 JSON Schemas for `Stage1Response` and `v1.2` model release manifests |
| [`config/`](config/) | Single-source runtime, context budget, eval gate, and revision pins (`stage1_runtime.json`) |
| [`datasets/`](datasets/) | 310-case human-authored release evaluation set, review sheet, and seed SFT/DPO/eval files |
| [`manifests/`](manifests/) | Cryptographic `aims-public-4b.lock.json` (`v1.0.0`) and archived 310-case release evaluation report |
| [`scripts/`](scripts/) | Shared single-source-of-truth library (`stage1_common.py`), release verifier, 39-check selftest, 4-slot eval runner, latency/contention benchmark, KB bundler, CLI chat client, drift detector, and atomic promoter/rollback CLI |
| [`colab/`](colab/) | Baseline-first quantization, `imatrix`, conditional LoRA SFT/DPO pipeline (`train_aims_public_4b_colab.py`) and pinned dependencies |
| [`docs/`](docs/) | Sanitized [ARCHITECTURE.md](docs/ARCHITECTURE.md), [MLOPS_SPEC.md](docs/MLOPS_SPEC.md), and [FLOWCHARTS.md](docs/FLOWCHARTS.md) |

---

## Acknowledgements & Funding

Developed at the **National Center for Computational Hydroscience and Engineering (NCCHE)**, **The University of Mississippi**, in partnership with the **USDA-ARS National Sedimentation Laboratory (NSL)** for the **Agricultural Integrated Management System ([AIMS](https://aims.ncche.olemiss.edu))**.

This work is supported in part by:
- **USDA Agricultural Research Service (USDA-ARS)** — Cooperative Agreement No. `6060-13000-030-00D`
- **NASA Applied Sciences Water Resources Program** — Award No. `80NSSC22K0932`

Base open-weight model: [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (`Apache-2.0`), served via [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.
