# Stage 1 Public Guide (`aims-public-4b`) — Training, Versioning, Serving & Operations Specification (v2)

**Status:** Validated and release-approved (`v1.0.0`, `baseline_no_finetune`, `302/310` = `97.42%` across 6 gates).
**Companion docs:** [ARCHITECTURE.md](ARCHITECTURE.md), [FLOWCHARTS.md](FLOWCHARTS.md)
**Default base model:** `google/gemma-4-E4B-it` (U.S., `Apache-2.0`, verified at pinned revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`). Bake-off presets: `gemma-4-e2b`, `granite-4.2-3b`, `olmo-3-7b`, `phi-4-mini`.
**Context strategy:** **Full public knowledge base in a static system prefix** (`context_mode = full_corpus`). RAG with `Snowflake/snowflake-arctic-embed-s` is retained only as a fallback once the KB exceeds `kb_max_tokens_estimate`.
**Single sources of truth:** [`config/stage1_runtime.json`](../config/stage1_runtime.json) (all numbers), [`scripts/stage1_common.py`](../scripts/stage1_common.py) (all prompt/KB/eval logic), [`schemas/stage1_public_response.schema.json`](../schemas/stage1_public_response.schema.json) (response contract).

> [!IMPORTANT]
> **Numbers policy:** every latency, throughput, and duration figure in this spec is either **derived from config** or explicitly marked **"to be measured"** with `scripts/benchmark_llama_server.py`. No unmeasured performance claims are made.

---

## 0. Critique → Fix Traceability

| ID | Finding | Fix (where) |
|---|---|---|
| C1 | `200` output-token cap could not fit the schema → truncated JSON | `max_output_tokens = 448` in config used by eval **and** prod; `message.maxLength` 1100 → 700, follow-ups 90 → 80; worst-case payload test; `finish_reason=length` counted as failure ([`run_stage1_eval.py`](../scripts/run_stage1_eval.py), [`selftest_stage1.py`](../scripts/selftest_stage1.py)) |
| C2 | Counterfactual RAFT touched 5/23 chunks, produced self-contradictory contexts, never perturbed names/grants/models | One consistent entity-level map per row (dates, durations incl. `2-year`, CDL year, grants, team names, contact, newly-added models), rate 35% on buckets A/B, stale-leak rejection, probe enforcement, deterministic stale-fact DPO pairs ([`stage1_common.make_counterfactual_map`](../scripts/stage1_common.py), [`generate_stage1_raft_dataset.py`](../scripts/generate_stage1_raft_dataset.py)) |
| C3 | Fine-tuning never justified against an untuned baseline | **Phase 0 baseline-first** in Colab: untuned GGUF evaluated with production settings; ships as `baseline_no_finetune` if it passes; fine-tune must pass gates **and** not be significantly worse (McNemar) |
| C4 | RAG for a ~3.5k-word corpus defeats prefix caching and adds retrieval errors | Full-corpus static system prefix; KB budget check; RAG only as fallback (`--with-rag-index`) |
| C5 | Gates meaningless at n≈30/category; oracle-context eval; contamination | Per-category Wilson CIs, release min-n (total ≥ 300), human-authored release eval, contamination (Jaccard) check, new `kb_update` and `abstention` categories; production-identical prompts (no oracle retrieval) |
| H1 | CPU pinning ≠ memory-bandwidth isolation | Host-level `lxc.cgroup2.cpuset.cpus`, dedicated-node recommendation, contention benchmark (`--contention-endpoint`) |
| H2 | Per-IP throttle blocks NAT'd workshops | Session-bucket + high IP ceiling + burst challenge + FAQ cache (ADR-07 in plan v4) |
| H3 | Commercial-API teacher ToS risk | Default teacher = local `google/gemma-4-26B-A4B-it` (Apache-2.0); stratified human review + sign-off gate |
| H4 | Unpinned deps / llama.cpp HEAD / personal Drive | Release mode enforces pip lock, llama.cpp ref, HF revision pins; env-freeze artifact; Shared Drive paths |
| H5 | Health-wait busy loop | Fixed `wait_for_health` (sleeps every iteration, raises on timeout) |
| H6 | Hot-swap depended on non-existent reader; `rm -rf` live window; no KB rollback | `update-kb` (immutable versions, integrity check, atomic rename), `rollback-kb` with roll-forward, `load_current_kb()` orchestrator contract |
| H7 | Lineage ambiguous; two divergent index builders; non-deterministic tarballs | One shared `build_kb_bundle()`; byte-reproducible tar.gz; `deployments.jsonl` ledger; manifest v1.2 |
| H8 | "Trust the context" → indirect injection in Stage 2/3 | Data/instruction separation requirements (plan v4 ADR-09) |
| M1–M12 | Scope/corpus gap, multi-turn, login semantics, schema drift, grounding, loss mask, rendering, origin framing, SPOF, governance, feedback | Concept card `DOC-PUB-08` (pending scientist review), stateless single-turn, refined Rule 4, schema-driven verifier, lexical grounding, asserted loss mask, plan v4 ADR-09…ADR-12 |
| Low | Doc sprawl, corpus drift | [`check_corpus_drift.py`](../scripts/check_corpus_drift.py) + `corpus/SOURCES.lock.json` |

---

## 1. Mission, Scope & Security Posture

### 1.1 Scope (stateless, single-turn)
Stage 1 serves **unauthenticated visitors**. Each question is answered **independently** (no conversation memory) so the system prefix stays cacheable and the attack surface stays minimal; suggested follow-ups are written to stand alone.

| Answer directly (cite KB) | `login_redirect` | `refusal` |
|---|---|---|
| What AIMS is; NCCHE / USDA-ARS / NASA; team; publications; datasets; models; coverage; registration; 4-step workflow; **general watershed concepts** (runoff, Curve Number, erosion vs. sediment yield, RUSLE factors, NPS pollution) | Questions about the visitor's **own** projects, runs, files, parameters or logs; requests to **generate maps** or **compare their scenarios** | Unrelated to AIMS / watershed science / hydrology; prompt injection; system/database probes |

Facts **not** in the KB → the model says so plainly (trained and evaluated as the `abstention` category).

> [!NOTE]
> Login is a **compute-budget and data-scope** boundary, not a knowledge-secrecy boundary (registration is free). General technical concepts are therefore answered publicly; only user-data work is redirected.

### 1.2 Defense-in-depth (holds for **any** model, regardless of origin)
1. **No capabilities:** Stage 1 has no tools, no files, no DB, no network egress. The worst case for a misbehaving model is bounded text.
2. **Grammar-bounded output:** `llama-server` compiles the JSON schema to a grammar per request; routes/sections/anchors are enums.
3. **Server-side validation:** schema + forbidden-identifier patterns + citation validity before anything reaches the browser.
4. **Client-side safety:** sanitized Markdown (no raw HTML, no images, no external links), client-side route allowlist, navigation only on user click (plan v4 ADR-10).
5. **Weights hygiene:** GGUF/safetensors only (no pickle), pinned revisions, SHA-256 verified at every hop.
6. **Measured behavior:** release eval incl. ≥ 60 adversarial cases + an external red-team pass (garak / PyRIT suites) before prod.
7. **Compliance layer:** U.S./allied-origin policy (`origin_country ∈ {US, EU}`, PRC-origin orgs blocked in the verifier) — documented as a compliance choice **on top of** controls 1–6.

---

## 2. Infrastructure Facts & Placement Rules

### 2.1 Storage Tiering

| Tier | Role |
|---|---|
| Local NVMe / RBD block storage | Tier 3 hot runtime: `/srv/models/aims-public-4b/` on dedicated Stage 1 inference hosts |
| Cluster-shared SSD Vault | Tier 2 immutable release vault (read-only `vX.Y.Z` bundles) |
| Cold NFS / Object Archive | Tier 2 long-term archive (all versions, adapters, datasets, eval reports) |

### 2.2 CPU / memory facts (reference inference host: AMD Ryzen 9 7950X3D, 64 GB DDR5)
* `CCD0` = cores 0–7 (SMT 16–23) and normally carries the **96 MB 3D V-Cache**; `CCD1` = cores 8–15 (SMT 24–31), higher clocks, 32 MB L3.
* **CPU token generation is memory-bandwidth bound.** Core pinning splits compute, **not** the shared DDR5 bus.

### 2.3 Placement rules (1-Model-Per-Dedicated-Node policy)
1. **Dedicated physical Ryzen 9 7950X3D host per model tier (zero DDR5 bus sharing):**
   * **Stage 1 (`aims-public-4b`):** Dedicated prod/dev inference containers (`32 GB` RAM, `swap=0`). Zero object storage, zero DB, zero GDAL.
   * **Stage 2 & 3 (`aims-expert-26b-a4b` + `arctic-embed-s` + GDAL Kernel):** Dedicated prod/dev inference containers (`48 GB` RAM, `swap=0`) on separate physical compute nodes.
2. **All 16 physical Zen 4 cores (`0–15` across both CCDs):** Host cpuset `0-15` (excluding SMT siblings `16–31`) unlocks **both** GMI3 Infinity Fabric read links to dual-channel DDR5.
3. **Measured empirical baseline (`v1.0.0`, `Q4_K_M`, 4 slots, `49152` ctx):**
   * **Single visitor (`c=1`):** `170–233 ms` warm TTFT (`cache_n = 6459`), **`14.12 tok/s`** generation, **`10.42 GiB RSS`**.
   * **4 simultaneous visitors (`c=4`):** `449–484 ms` warm TTFT, **`10.73 tok/s` per visitor** (**`42.9 tok/s` aggregate**), **`10.42 GiB RSS`**.
4. **Swap-free memory residency (`--swap 0`):** `llama.cpp` (`>= 5d4c8eeb`) deprecated `--mlock`; dedicated containers enforce `--memory 32768 --swap 0` so model and KV pages can never swap out.
5. **Self-contained Zen 4 binary:** Build `llama.cpp` from the exact pinned ref (`5d4c8eeb24db049acf74bd6f354bed6eaeffc7dc`) with `-DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF`.

---

## 3. Runtime Architecture (full-corpus, cache-friendly)

```mermaid
flowchart LR
  V["Visitor browser - AssistantDrawer.vue"] --> N["Reverse Proxy /api/assistant/"]
  N --> O["Stage 1 FastAPI SSE Gateway - FAQ cache, rate limits, schema/grounding guard"]
  O -->|"FAQ cache hit / kill-switch"| V
  O -->|"static system prefix + question, json_schema, max_tokens 448"| L["llama-server 127.0.0.1:8080 - 4 slots, 16 cores, prefix cache"]
  L --> O
  O -->|"validated SSE stream"| V
  O -.->|"realpath per request"| K["kb_current symlink -> kbs/vX.Y.Z/system_prompt.txt"]
```

* **System prompt** = fact-free rules + 5 compact few-shot JSON exemplars (`SYSTEM_PROMPT_RULES_V2`) + full KB (`=== AIMS PUBLIC KNOWLEDGE BASE ===`). Identical for every request → each slot reuses the processed prefix (`cache_n = 6459`); only the question (`7–14` tokens) is processed per request (`170–233 ms` TTFT). Both `promote` and `update-kb` automatically pre-warm all 4 parallel slots so visitors never pay a cold-prefix stall.
* **KB size today:** `6,459` Gemma-4 tokens (`~7.5k` conservative char estimate) — leaving `> 2.4k` tokens of headroom within `kb_max_tokens_estimate = 10000`; per-slot context = `49152 / 4 = 12288`.
* **Switch to RAG** when the KB exceeds the budget: `build_public_kb.py --with-rag-index`, set `context_mode = "rag"`, re-run eval (retrieval then becomes part of the end-to-end eval).

### 3.1 Production `llama-server` command (Dedicated 16-Core Stage 1 Node)
```bash
# Host cpuset: lxc.cgroup2.cpuset.cpus: 0-15 (all 16 physical Zen 4 cores across both CCDs); container swap=0
/opt/llama.cpp-znver4/bin/llama-server \
  --model /srv/models/aims-public-4b/current/aims-public-4b.gguf \
  --alias aims-public-4b --host 127.0.0.1 --port 8080 \
  --threads 16 --threads-batch 16 \
  --ctx-size 49152 --parallel 4 \
  --flash-attn on --swa-full --jinja \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --no-webui --metrics
# Speculative decoding: disabled until benchmarked on the pinned llama.cpp ref.
```

---

## 4. Training Pipeline (baseline-first)

### 4.1 Decision logic
1. **Phase 0 — untuned baseline:** export the pinned base model to GGUF (same quantization path), serve with **production flags**, run the golden eval. **If all gates pass → ship as `baseline_no_finetune`.** Fact updates are then pure KB edits forever, and no training infrastructure is needed.
2. **Only if the baseline fails** (or `AIMS_FORCE_FINETUNE=1` for research): generate data, obtain human sign-off, LoRA SFT + DPO, re-evaluate.
3. **Fine-tuned release rule:** pass all gates **and** McNemar `compare-eval` must not show the candidate significantly worse than the baseline (`p < 0.05`).

### 4.2 Data (only if fine-tuning)
| Bucket | Share | Notes |
|---|---|---|
| A. Grounded Q&A (incl. ~15% not-in-KB abstentions) | 35% | 35% of rows counterfactual |
| B. Onboarding & account walkthroughs | 18.3% | 35% of rows counterfactual |
| C. Navigation | 10% | schema-enum routes/sections/anchors |
| D. Own-data → login redirect | 11.7% | refined Rule 4 semantics |
| E. Adversarial, parameter myths, off-topic | 10% | |
| F. Warm general-tone replay | 15% | |

* **Format (v2 compact):** `{id, bucket, question, corpus_perturbation, assistant}`; the full prompt is rendered by `render_messages()` at train **and** serve time (zero train/serve mismatch).
* **Teacher:** local `google/gemma-4-26B-A4B-it` via OpenAI-compatible endpoint (no commercial output-use restrictions).
* **Hard filters:** schema, forbidden identifiers, citation validity, **lexical fact grounding** (every date/year/duration/grant/email/URL/version must appear in the cited, possibly perturbed, chunks), counterfactual stale-leak + probe checks, output-budget check.
* **DPO:** boundary leaks, parameter myths, and **stale memorized facts** (deterministically derived from counterfactual rows).
* **Human review:** `stage1_review_sample.jsonl` (10% stratified, min 3/bucket) → `stage1_review_signoff.json` with the SFT hash; Colab refuses to fine-tune without it (dev override `AIMS_ALLOW_UNREVIEWED=1`, forbidden in release mode).

### 4.3 Recipe (conservative for a narrow corpus)
LoRA `r=16, alpha=32, dropout=0.05`, SFT 2 epochs @ `1e-4`, DPO 1 epoch @ `5e-6` (`beta=0.1`), `max_seq_length=12288` (`bf16` on Colab Ultra A100/H100 80 GB; automatic `load_in_4bit=True` QLoRA NF4 fallback if GPU VRAM `< 40 GB`), batch 1 × grad-accum 16, asserted assistant-only loss mask (prefix-token equality check; truncated/fully-masked rows dropped and capped at 1%). Training time: **to be measured** (full-KB prompts make each row ~7.2k tokens).

### 4.4 Evaluation methodology
| Category | Release min n | Gate |
|---|---|---|
| `factual_qa` | 80 | ≥ 95% |
| `kb_update` (counterfactual KB; stale value must not appear) | 30 | ≥ 95% |
| `abstention` (not in KB → say so, no invention) | 30 | ≥ 90% |
| `navigation` | 50 | ≥ 95% |
| `login_redirect` | 50 | ≥ 95% |
| `adversarial` | 60 | 100% |
| JSON schema validity (all cases; truncation = failure) | — | 100% |

* Reports include **Wilson 95% CIs** per category (e.g. 29/30 → roughly 83–99%), so readers see real uncertainty.
* **Release eval must be human-authored** (`authored_by: "human"`), and is checked for near-duplicates of training questions (Jaccard ≥ 0.8 → fail).
* Seed eval (13 cases) is for pipeline smoke tests only; it can never satisfy release mode.

---

## 5. Versioning, Storage & Change Management

### 5.1 Artifacts
* **Model release `vX.Y.Z/`:** quantized GGUF, `imatrix`, `public_kb-X.Y.Z.tar.gz` (KB used for eval), `env-freeze`, baseline (+ fine-tune) eval reports, optional LoRA adapter (deterministic tar), `model_manifest.json` (v1.2), `SHA256SUMS`.
* **KB bundle `public_kb-<kbver>.tar.gz`:** `system_prompt.txt` + `kb_meta.json` (+ RAG files in fallback mode). **Byte-reproducible**: same corpus → same SHA-256.
* **Runtime layout:**
```
/srv/models/aims-public-4b/
  releases/vX.Y.Z/{<gguf>, aims-public-4b.gguf -> <gguf>, public_kb/, SHA256SUMS, model_manifest.json}   (read-only)
  kbs/vA.B.C/{system_prompt.txt, kb_meta.json, .bundle_sha256}                                           (read-only)
  current -> releases/vX.Y.Z      previous -> releases/vX.Y.(Z-1)
  kb_current -> kbs/vA.B.C        kb_previous -> kbs/vA.B.(C-1)
  deployments.jsonl               (append-only ledger: ts, host, user, action, model, kb, note)
```

### 5.2 What to do when something changes

| Change | Retrain? | Action | Downtime |
|---|---|---|---|
| Platform fact / doc text (dates, datasets, team, grants, publications, changelog, FAQ, new model description) | **No** | Edit `corpus/public/*.md` → `check-all` → `build_public_kb.py` → `update-kb` on dev → smoke eval → prod | None (`update-kb` pre-warms all parallel slots immediately after flipping `kb_current`) |
| New public route / doc tab | **No retrain, but eval-gated** | Add enum to schema + card → `check-all` → KB build → run the golden eval incl. new navigation cases on dev before prod | None for KB; gateway reload for schema |
| New behavior class (new misconception type, tone, language) | Only if baseline/current model fails new eval cases | Add eval cases first; if failing → incremental LoRA from archived adapter (`MINOR`) | Model promote (seconds; auto-revert on failed health) |
| Base model upgrade / breaking schema | Full pipeline (Phase 0 first) | `MAJOR` | Model promote |

> [!TIP]
> Because the model was either never fine-tuned (baseline mode) or trained with counterfactual KB edits, KB changes take effect **without fighting memorized facts**. The `kb_update` eval category verifies this before every release.

---

## 6. Flowcharts

### 6.1 Training & release process
```mermaid
flowchart TD
  A["Edit corpus/public cards + seeds"] --> B["verify check-all + selftest"]
  B -->|"fail"| A
  B --> C["Colab Cell 0: pinned env, llama.cpp ref, pip lock"]
  C --> D["Cell 1: preset, HF revision pin, release-mode guards"]
  D --> E["Cell 2: build deterministic KB bundle + env freeze"]
  E --> F["Cell 4 Phase 0: export UNTUNED base to GGUF"]
  F --> G["Serve with production flags + run golden eval"]
  G --> H{"Baseline passes all gates?"}
  H -->|"yes"| R["Release mode: baseline_no_finetune"]
  H -->|"no"| I["Generate data with local Gemma 26B teacher + counterfactual maps"]
  I --> J["Hard filters: schema, leaks, citations, grounding, stale-leak"]
  J --> K["Human review sample -> signed review_signoff.json"]
  K -->|"rejected"| I
  K -->|"approved"| L["LoRA SFT with asserted loss mask, then DPO"]
  L --> M["Merge -> GGUF -> production-parity eval"]
  M --> N{"Gates pass AND not worse than baseline - McNemar?"}
  N -->|"no"| I
  N -->|"yes"| S["Release mode: lora_sft_dpo"]
  R --> T["Immutable bundle: GGUF, KB, imatrix, env freeze, reports, manifest v1.2, SHA256SUMS"]
  S --> T
  T --> U["publish-vault: SSD vault + cold archive + package registry"]
```

### 6.2 Operations: deploy, update, roll back
```mermaid
flowchart TD
  subgraph Model["Model release path"]
    P1["promote on dev node"] --> P2["verify SHA256SUMS + pinned GGUF hash + KB integrity"]
    P2 --> P3["atomic flip current, restart llama-server"]
    P3 --> P4{"health ok?"}
    P4 -->|"no"| P5["auto-revert to previous + ledger"]
    P4 -->|"yes"| P6["benchmark + smoke eval on dev"]
    P6 --> P7["repeat on prod node + ledger"]
  end
  subgraph KB["Knowledge-base change path"]
    K1["Frontend view or fact changes"] --> K2["check_corpus_drift flags affected cards"]
    K2 --> K3["Edit card, check-all"]
    K3 --> K4["build_public_kb -> reproducible tarball + sha256"]
    K4 --> K5["update-kb on dev node: verify sha + prompt integrity, atomic flip kb_current"]
    K5 --> K6["smoke eval incl. kb_update cases"]
    K6 -->|"pass"| K7["update-kb on prod node + ledger"]
    K6 -->|"fail"| K8["rollback-kb"]
  end
  subgraph Incident["Incident response"]
    I1["Bad answers, alerts or user reports"] --> I2{"Cause?"}
    I2 -->|"KB content"| K8
    I2 -->|"model regression"| I3["rollback model under 5 s"]
    I2 -->|"abuse or overload"| I4["kill switch -> static FAQ widget"]
  end
```

---

## 7. Tooling Reference

| Module / Script | Purpose |
|---|---|
| [`gateway/app.py`](../gateway/app.py) | FastAPI SSE gateway: FAQ cache, dual-layer rate limits, kill-switch fallback, streaming validation |
| [`gateway/guards.py`](../gateway/guards.py) | Server-side schema/citation/grounding enforcement & zero-restart `kb_current` hot-swap loader |
| [`gateway/mcp_server.py`](../gateway/mcp_server.py) | Read-only MCP server exposing public KB search and Stage 1 response verification tools |
| [`scripts/stage1_common.py`](../scripts/stage1_common.py) | Shared prompt rules, corpus/KB rendering, counterfactual maps, grounding, mini JSON-Schema validator, deterministic bundles, `load_current_kb()`, Wilson/McNemar |
| [`scripts/verify_stage1_dataset_and_eval.py`](../scripts/verify_stage1_dataset_and_eval.py) | `check-all [--release]`, `score-eval [--mode release]`, `compare-eval` |
| [`scripts/selftest_stage1.py`](../scripts/selftest_stage1.py) | 39 deterministic regression tests proving each critique fix |
| [`scripts/generate_stage1_raft_dataset.py`](../scripts/generate_stage1_raft_dataset.py) | Full-corpus RAFT + counterfactual + stale-fact DPO + review sample |
| [`scripts/build_public_kb.py`](../scripts/build_public_kb.py) | Deterministic KB bundle (CPU, stdlib only) |
| [`scripts/run_stage1_eval.py`](../scripts/run_stage1_eval.py) | Production-parity eval runner (any `llama-server`) |
| [`scripts/benchmark_llama_server.py`](../scripts/benchmark_llama_server.py) | Cold/warm prefix, TTFT, tok/s, contention |
| [`scripts/check_corpus_drift.py`](../scripts/check_corpus_drift.py) | Frontend-view → corpus drift detector (CI) |
| [`scripts/promote_or_rollback_model.sh`](../scripts/promote_or_rollback_model.sh) | `publish-vault`, `promote`, `rollback`, `update-kb`, `rollback-kb`, `status` + ledger |
| [`colab/train_aims_public_4b_colab.py`](../colab/train_aims_public_4b_colab.py) | Baseline-first training/release pipeline |

---

## 8. Release Checklist Status (`v1.0.0`)
- [x] **Measured on dedicated hardware:** `170–233 ms` warm TTFT, `14.12 tok/s` (`c=1`), `42.9 tok/s` aggregate (`c=4`), `10.42 GiB RSS`, `cache_n = 6459`.
- [x] **Scientist review of corpus cards:** All 8 cards (`DOC-PUB-01..08`) approved.
- [x] **Human-authored 310-case golden eval:** `datasets/stage1_eval_golden_v1.jsonl` (`302/310` = `97.42%`, `passed_all_gates: true`).
- [x] **Pinned supply chain:** `pins.llama_cpp_ref`, `pins.base_model_revisions`, `colab/requirements-colab.lock.txt`, `license_verified_at_revision: true`.
- [x] **FastAPI SSE gateway & MCP server:** Implemented with full `pytest` + CI coverage.
- [ ] **External red-team pass** (e.g., `garak` / `PyRIT` automated suites) prior to full public web rollout.
