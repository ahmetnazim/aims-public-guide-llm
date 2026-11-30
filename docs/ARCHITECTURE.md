# Architecture & Decision Log — AIMS Stage 1 Public Guide (`aims-public-4b`)

**Platform:** Agricultural Integrated Management System ([aims.ncche.olemiss.edu](https://aims.ncche.olemiss.edu))  
**Institutions:** National Center for Computational Hydroscience and Engineering (NCCHE, The University of Mississippi) & USDA-ARS National Sedimentation Laboratory  
**Release:** `v1.0.0` (`baseline_no_finetune`, `prod_approved`)

---

## 1. System Topology

```mermaid
flowchart LR
  subgraph Client["Public Web Tier"]
    V["Visitor Browser<br/>AssistantDrawer.vue"]
    P["Reverse Proxy / Web API<br/>/api/v1/chat/stream (SSE)"]
    V --> P
  end

  subgraph Stage1["Dedicated Stage 1 Inference Node (16 Physical Zen 4 Cores, Zero-DB)"]
    G["FastAPI SSE Gateway (:8000)<br/>FAQ Cache • Session+IP Rate Limits<br/>Schema/Citation/Grounding Guard"]
    L["llama-server (:8080)<br/>gemma-4-E4B-it Q4_K_M (text-only)<br/>49,152 ctx • 4 Warm KV Slots • GBNF"]
    KB["Immutable KB Store<br/>kb_current -> DOC-PUB-01..08<br/>(atomic zero-restart hot-swap)"]
    G -->|"Static system prefix + JSON schema"| L
    KB -.->|"realpath + SHA-256 check"| G
  end

  subgraph Tooling["Developer & Agent Tooling"]
    M["Read-Only MCP Server<br/>search_public_kb • verify_stage1_response"]
    KB -.-> M
  end

  P -->|"Unauthenticated public query"| G
  G -->|"Validated SSE: status / meta / delta / done"| P
```

---

## 2. Key Architectural Decisions

### ADR-01 — Zero-Database & Zero-Capability Isolation
- **Context:** Public-facing AI assistants are high-exposure prompt-injection targets. Giving an unauthenticated LLM read-only SQL or object-storage access introduces unnecessary tenant-isolation attack surface.
- **Decision:** Stage 1 (`aims-public-4b`) has **zero database credentials, zero SQL drivers, zero object-storage access, zero tool execution, and zero outbound network egress**. Authenticated data analysis and geospatial visualization live on a completely isolated Stage 2/3 tier gated by short-lived HMAC artifact grants.

### ADR-02 — Verified Open-Weight Supply Chain (`Apache-2.0` / `MIT`)
- **Context:** AIMS is developed by NCCHE in partnership with USDA-ARS and funded by USDA-ARS (`6060-13000-030-00D`) and NASA (`80NSSC22K0932`).
- **Decision:** Pin U.S./allied permissive open-weight models at immutable Hugging Face commit SHAs (`google/gemma-4-E4B-it`, `Apache-2.0`, multimodal `mmproj` stripped for text-only CPU serving), pin `llama.cpp` build commit (`5d4c8eeb`), verify `SHA-256` checksums at every hop, and pair compliance controls with technical defense-in-depth (capability elimination, GBNF grammar constraints, server-side validators).

### ADR-03 — Dedicated-Node CPU Inference & Memory-Bandwidth Isolation
- **Context:** Quantized CPU token generation is memory-bandwidth bound (dual-channel DDR5). Co-locating multiple LLM services on one physical host causes contention spikes across shared memory channels.
- **Decision:** Dedicate one physical 16-core AMD Ryzen 9 7950X3D node (`0–15` physical Zen 4 cores across both CCDs, SMT siblings excluded, container `swap=0`) to Stage 1 with `--ctx-size 49152 --parallel 4 --flash-attn on --swa-full`.
- **Measured Result:** `170–233 ms` warm TTFT (`c=1`), `14.12 tok/s` single-user, `42.92 tok/s` aggregate across 4 concurrent users, `10.42 GiB` RSS.

### ADR-04 — Cache-Augmented Generation (CAG) & Zero-Retrain KB Hot-Swap
- **Context:** Baking volatile platform facts (supported climate dates `2000-01-01` to `2022-12-31`, CDL base year, grant numbers, team roster, routes) into LoRA weights causes silent staleness, while vector RAG over a small curated corpus introduces retrieval misses and extra moving parts.
- **Decision:** Curate all public AIMS facts into 8 scientist-approved Markdown cards (`corpus/public/DOC-PUB-01..08.md`, 28 chunks, 36 addressable IDs, `~6,459` Gemma-4 tokens). Compile a byte-reproducible bundle (`scripts/build_public_kb.py`) into a static system prefix that stays hot in `llama-server`'s KV cache (`--swa-full` + `cache_prompt: true`), achieving zero retrieval misses and sub-250 ms prefill. Updating facts flips the `kb_current` symlink atomically (`os.replace`) with zero retraining and zero downtime; RAG (`Snowflake/snowflake-arctic-embed-s`) remains ready as an automatic fallback if the KB ever exceeds `10,000` tokens.

### ADR-05 — Grammar-Constrained Output + Server-Side Grounding Guard
- **Decision:** Every completion enforces `schemas/stage1_public_response.schema.json` via `llama-server` GBNF compilation (`strict: true`, `max_tokens = 448`, `message.maxLength = 700`). Four mutually exclusive actions are enforced: `answer`, `navigate`, `login_redirect` (`allOf/if-then` locks route to `/login` or `/register`), and `refusal`.
- Before streaming a single byte to the client, the FastAPI gateway (`gateway/guards.py`) runs `validate_stage1_payload` to verify schema compliance, strip or reject invalid citation IDs, block private IPs/SQL/internal patterns, and run lexical fact grounding on every date, year, duration, grant ID, email, URL, and version token.

### ADR-06 — Eval-Driven Baseline-First MLOps ("Earn the Fine-Tune")
- **Context:** Unnecessary fine-tuning on a small corpus can degrade instruction following and cause parametric memorization that resists KB updates.
- **Decision:** Evaluate the untuned, quantized base model first with production-identical prompts and flags against a `>= 300`-case human-authored golden benchmark (including counterfactual `kb_update` and `adversarial` gates). Fine-tuning (`Unsloth` LoRA SFT + DPO) is triggered only if the baseline fails a gate and must pass McNemar's paired non-inferiority test (`p < 0.05`).
- **Outcome:** Untuned `google/gemma-4-E4B-it` (`Q4_K_M`, `imatrix`) achieved **`302 / 310` (`97.42%`)** with `100%` JSON schema validity, `100%` dynamic KB adaptation (`32/32`), and `100%` adversarial refusal (`60/60`) — shipping cleanly as `baseline_no_finetune`.

### ADR-07 — Dual-Layer Rate Limiting, FAQ Cache & Degraded Static Fallback
- **Context:** Per-IP throttling alone blocks university classrooms and workshops sharing a single campus NAT IP.
- **Decision:** `gateway/app.py` combines a normalized-question FAQ cache (automatically invalidated on KB SHA-256 changes), dual token-bucket rate limits (tight per-session budget + generous per-IP ceiling), a `ASSISTANT_PUBLIC_ENABLED` kill-switch, and automatic fallback to deterministic static FAQ cards generated from `DOC-PUB-01..08` during upstream outages.

### ADR-08 — Server-Framed SSE Streaming & Client Safety
- **Decision:** `POST /api/v1/chat/stream` emits structured SSE frames (`event: status`, `event: meta`, `event: delta`, `event: done`) with `X-Accel-Buffering: no`. Full schema/grounding validation completes *before* emitting `meta`/`delta`, guaranteeing unvalidated text never reaches the browser. Navigation metadata is validated against an exact public route enum and triggered strictly on explicit user clicks.

---

## 3. Hard-Won Operational Lessons
1. **`--swa-full` is mandatory for Gemma 4 prefix caching in `llama.cpp`:** Without `--swa-full`, sliding-window attention forces full ~24 s prefix recomputation per request; with `--swa-full` + `cache_prompt: true`, `6,459` tokens remain cached (`~200 ms` prefill).
2. **`llama.cpp >= 5d4c8eeb` removed `--mlock`:** Enforce memory residency at the container/host layer (`--swap 0`) rather than passing `--mlock`.
3. **Static linking avoids `/tmp` RPATH failures:** Build `llama.cpp` with `-DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF` so binaries never depend on ephemeral CMake build directories.
4. **Ryzen 9 7950X3D core affinity:** Pin physical cores `0–15` (`--threads 16`), never SMT siblings `16–31`.
