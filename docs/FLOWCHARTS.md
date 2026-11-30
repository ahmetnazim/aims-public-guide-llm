# AIMS Stage 1 Public Guide — Training & Operations Flowcharts

Companion to [MLOPS_SPEC.md](MLOPS_SPEC.md) (v2). Every box maps to a real script or config key in this repository.

---

## 1. Training & Release Process (baseline-first)

```mermaid
flowchart TD
  subgraph Prep["1 - Preparation (local, CPU)"]
    A1["Edit corpus/public cards"] --> A2["check_corpus_drift.py"]
    A2 --> A3["verify check-all + selftest_stage1.py"]
    A3 -->|"fail"| A1
  end

  subgraph Env["2 - Colab environment (Cells 0-2)"]
    B0["Mount Google Shared Drive first"] --> B1["Install from pip lock + checkout pinned llama.cpp ref"]
    B1 --> B2{"AIMS_RELEASE_MODE = 1?"}
    B2 -->|"yes: pins missing"| B3["STOP: commit pins first"]
    B2 -->|"pins ok or dev run"| B4["Download base model at pinned HF revision"]
    B4 --> B5["build_kb_bundle: deterministic public_kb tarball"]
    B5 --> B6["Record env-freeze + llama.cpp commit"]
  end

  subgraph P0["3 - Phase 0: untuned baseline (Cell 4)"]
    C1["Convert base to text-only GGUF, imatrix, quantize"] --> C2["llama-server with PRODUCTION flags"]
    C2 --> C3["run_stage1_eval.py: full-KB prompt, json_schema, 448 tokens"]
    C3 --> C4["score-eval: per-category gates, Wilson CI, min-n"]
  end

  A3 --> B0
  B6 --> C1
  C4 --> D{"Baseline passes all gates?"}
  D -->|"yes"| R1["training_mode = baseline_no_finetune"]
  D -->|"no"| E1

  subgraph FT["4 - Fine-tune only if needed (Cell 5)"]
    E1["generate_stage1_raft_dataset.py with local Gemma 26B teacher"] --> E2["35 percent counterfactual KB maps on buckets A and B"]
    E2 --> E3["Hard filters: schema, leaks, citations, fact grounding, stale-leak, probes"]
    E3 --> E4["Stale-fact DPO pairs + 10 percent stratified review sample"]
    E4 --> E5{"Scientist sign-off matches SFT hash?"}
    E5 -->|"no"| E1
    E5 -->|"yes"| E6["LoRA SFT r16, 2 epochs, asserted prefix loss mask"]
    E6 --> E7["DPO beta 0.1"]
    E7 --> E8["Merge, GGUF, imatrix, quantize"]
    E8 --> E9["Production-parity eval"]
    E9 --> E10{"Gates pass AND McNemar not worse than baseline?"}
    E10 -->|"no"| E1
  end

  E10 -->|"yes"| R2["training_mode = lora_sft_dpo"]
  R1 --> F1
  R2 --> F1

  subgraph Rel["5 - Release (Cell 6 + vault)"]
    F1["Immutable vX.Y.Z bundle: GGUF, imatrix, KB, env-freeze, eval reports, manifest v1.2, SHA256SUMS"] --> F2["publish-vault"]
    F2 --> F3["Immutable SSD vault"]
    F2 --> F4["Cold archive storage"]
    F2 --> F5["Package registry, duplicates disabled"]
  end
```

---

## 2. Operations

### 2.1 Runtime request path (per visitor question)

```mermaid
sequenceDiagram
  participant V as Visitor - AssistantDrawer.vue
  participant D as Web API / Reverse Proxy
  participant O as Stage 1 FastAPI Gateway
  participant K as kb_current symlink
  participant L as llama-server :8080

  V->>D: POST question (max 300 chars)
  D->>O: Forward public chat request (grant = null)
  O->>O: Session bucket, IP ceiling, burst check
  alt FAQ cache hit
    O-->>V: Cached answer (SSE, no LLM call)
  else Queue full or kill switch on
    O-->>V: Static FAQ fallback (degraded mode)
  else Normal path
    O->>K: realpath per request (load_current_kb)
    K-->>O: system_prompt.txt (rules + full KB, integrity-checked)
    O->>L: static prefix + question, json_schema, max_tokens 448
    L-->>O: JSON (only question tokens processed on warm slot)
    O->>O: Schema, forbidden identifiers, citation & grounding checks
    O-->>V: Validated SSE stream (status -> meta -> delta -> done)
    V->>V: Sanitized Markdown, client route allowlist, navigate on click only
  end
```

### 2.2 Change management: what to do when something changes

```mermaid
flowchart TD
  S["Something changed"] --> Q{"What changed?"}

  Q -->|"Fact or doc text: dates, datasets, team, grants, papers, changelog, FAQ, new model description"| K1["Edit corpus card"]
  K1 --> K2["check-all + selftest"]
  K2 --> K3["build_public_kb.py: new KB version, reproducible sha256"]
  K3 --> K4["update-kb on dev node: verify sha + prompt integrity, atomic flip, warm all slots"]
  K4 --> K5["run_stage1_eval.py smoke incl. kb_update cases"]
  K5 -->|"pass"| K6["update-kb on prod node + warm slots + ledger entry"]
  K5 -->|"fail"| K7["rollback-kb, fix card"]

  Q -->|"New public route or doc tab"| N1["Add enum to response schema + card + navigation eval cases"]
  N1 --> N2["check-all, KB build, full golden eval on dev node"]
  N2 -->|"pass"| N3["Deploy KB + reload gateway schema"]
  N2 -->|"fail"| B1

  Q -->|"New behavior class: misconception, tone, language"| B0["Write new eval cases first"]
  B0 --> B1{"Current model passes them?"}
  B1 -->|"yes"| B2["No training: done"]
  B1 -->|"no"| B3["Incremental LoRA from archived adapter, MINOR bump"]
  B3 --> P1

  Q -->|"Base model upgrade or breaking schema"| M1["Full pipeline, Phase 0 first, MAJOR bump"]
  M1 --> P1

  subgraph Promote["Model promotion"]
    P1["promote on dev node: per-file SHA256SUMS + pinned GGUF hash + KB integrity"] --> P2["Atomic flip current, restart llama-server"]
    P2 --> P3{"Health ok?"}
    P3 -->|"no"| P4["Auto-revert to previous + ledger"]
    P3 -->|"yes"| P5["Pre-warm all slots + benchmark_llama_server.py + smoke eval"]
    P5 --> P6["Repeat on prod node + ledger"]
  end
```

### 2.3 Incident response

```mermaid
flowchart TD
  I1["Alert, bad answers, or user reports"] --> I2["promote_or_rollback_model.sh status + tail deployments.jsonl"]
  I2 --> I3{"Likely cause?"}
  I3 -->|"Wrong or stale facts"| I4["rollback-kb immediately"]
  I4 --> I5["Fix card, rebuild KB, update-kb"]
  I3 -->|"Model regression after promote"| I6["rollback model, under 5 s, no network"]
  I6 --> I7["Investigate eval gap, add cases"]
  I3 -->|"Abuse or overload"| I8["Kill switch ASSISTANT_PUBLIC_ENABLED = false"]
  I8 --> I9["Static FAQ widget serves visitors"]
  I9 --> I10["Tune throttles, re-enable"]
  I3 -->|"Node failure"| I11["Fail over upstream to standby inference node"]
  I5 --> I12["Monthly feedback review closes corpus gaps"]
  I7 --> I12
  I10 --> I12
```

---

## 3. Command Cheat-Sheet

| Step | Command (from repository root) |
|---|---|
| Verify everything | `python3 scripts/verify_stage1_dataset_and_eval.py check-all` (add `--release` before a release) |
| Regression tests | `python3 scripts/selftest_stage1.py` |
| Gateway & MCP tests | `pytest -v` |
| Run SSE gateway (mock) | `LLM_BACKEND=mock uvicorn gateway.app:app --reload --port 8000` |
| Drift check | `python3 scripts/check_corpus_drift.py --web-repo /path/to/aims-web` |
| Build KB | `python3 scripts/build_public_kb.py --kb-version 1.0.1 --out-dir /tmp/aims_kb` |
| Hot-swap KB | `sudo scripts/promote_or_rollback_model.sh update-kb --kb-version 1.0.1 --tarball /tmp/aims_kb/public_kb-1.0.1.tar.gz --expected-sha256 <sha>` |
| Roll back KB | `sudo scripts/promote_or_rollback_model.sh rollback-kb` |
| Eval any server | `python3 scripts/run_stage1_eval.py --endpoint http://127.0.0.1:8080 --golden <file> --out /tmp/preds.jsonl` then `score-eval` |
| Benchmark | `python3 scripts/benchmark_llama_server.py --endpoint http://127.0.0.1:8080 --concurrency 2 --rounds 3 [--contention-endpoint http://127.0.0.1:8082]` |
| Promote model | `sudo scripts/promote_or_rollback_model.sh promote --version X.Y.Z --expected-gguf-sha256 <sha> --source-dir <bundle>` |
| Status / audit | `sudo scripts/promote_or_rollback_model.sh status` |

