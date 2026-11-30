#!/usr/bin/env python3
"""
Regression self-tests for the Stage 1 critique fixes (run locally, no GPU / network).

  python3 scripts/selftest_stage1.py
"""

from __future__ import annotations

import json
import random
import re
import sys
import tempfile
from pathlib import Path

from stage1_common import (
    build_kb_bundle,
    build_system_prompt,
    chunk_texts,
    compact_json,
    counterfactual_violations,
    grounding_violations,
    load_response_schema,
    load_runtime_config,
    make_counterfactual_map,
    mcnemar_exact_p,
    parse_corpus,
    read_jsonl,
    validate_against_schema,
    validate_stage1_payload,
    wilson_interval,
    DATASETS_DIR,
)

FAILS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print("[%s] %s%s" % ("PASS" if cond else "FAIL", name, (" — " + detail) if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


cfg = load_runtime_config()
schema = load_response_schema()
chunks, valid_ids, _ = parse_corpus()
base_kb = chunk_texts(chunks)

# C1 — output budget: schema-max payload must fit the char budget derived from max_output_tokens
worst = {
    "action": "login_redirect", "message": "x" * schema["properties"]["message"]["maxLength"],
    "citations": ["DOC-PUB-07#geographic-and-temporal-coverage"] * 1 + ["DOC-PUB-05#step-%d" % i for i in (1, 2, 3)],
    "navigate": {"route": "/documentation", "section": "getting-started", "anchor": "step-1", "button_label": "x" * 48},
    "suggested_followups": ["%d" % i + "y" * 79 for i in range(3)],
}
check("C1 worst-case schema payload fits max_output_chars_budget",
      len(compact_json(worst)) <= cfg["generation"]["max_output_chars_budget"], "len=%d" % len(compact_json(worst)))
check("C1 schema rejects 701-char message",
      bool(validate_against_schema(dict(worst, message="x" * 701), schema)))

# C2 — counterfactual: coverage, internal consistency, stale-leak rejection
rng = random.Random(7)
changed_counts, consistent = [], True
for _ in range(300):
    pmap, probes = make_counterfactual_map(rng, cfg)
    pert = chunk_texts(chunks, pmap)
    changed_counts.append(sum(1 for c in base_kb if base_kb[c] != pert[c]))
    ends = set(re.findall(r"\b(?:19|20)\d{2}-12-31\b", "\n".join(pert.values())))
    durs = set(re.findall(r"\b(\d+)[- ]years?\b", "\n".join(pert.values())))
    if len(ends) > 1 or len(durs) > 1:
        consistent = False
check("C2 every counterfactual map changes >= 1 chunk", min(changed_counts) >= 1, "min=%d" % min(changed_counts))
check("C2 perturbed KB is internally consistent (one end date, one min duration)", consistent)
pm = {"2022-12-31": "2026-12-31", "2 years": "3 years", "2-year": "3-year"}
check("C2 '2-year' phrasing is perturbed too (old regex bug)", "2-year" not in chunk_texts(chunks, pm)["DOC-PUB-07#geographic-and-temporal-coverage"])
check("C2 stale value leak is rejected",
      bool(counterfactual_violations("Dates run to 2022-12-31 with at least 2 years.", pm, ["2026-12-31"])))
check("C2 faithful answer is accepted",
      not counterfactual_violations("Dates run to 2026-12-31 with at least 3 years.", pm, ["2026-12-31"]))

# M5 — grounding: ungrounded year / grant / email rejected, grounded accepted
check("M5 ungrounded year rejected", bool(grounding_violations("AIMS data runs through 2030.", [base_kb["DOC-PUB-05#step-2"]])))
check("M5 grounded dates accepted", not grounding_violations("Dates: `2000-01-01` to `2022-12-31`, at least 2 years.", [base_kb["DOC-PUB-05#step-2"]]))
check("M5 invented email rejected", bool(grounding_violations("Email help@aims.org.", [base_kb["DOC-PUB-02#contact"]])))
bad = {"action": "answer", "message": "AIMS covers 1990-2030 everywhere on Earth.", "citations": ["DOC-PUB-01#overview"],
       "navigate": None, "suggested_followups": []}
check("M5 payload validator flags ungrounded facts", bool(validate_stage1_payload(bad, schema, valid_ids, "t", kb_texts=base_kb)))
check("M5 citation outside provided context rejected",
      bool(validate_stage1_payload(dict(bad, message="Hello there, welcome!"), schema, valid_ids, "t", context_ids=["DOC-PUB-02#team"])))

# M4 — verifier enums come from schema: a fake route must fail
nav = {"action": "navigate", "message": "Open the tutorials page.", "citations": [], "suggested_followups": [],
       "navigate": {"route": "/tutorials", "section": None, "anchor": None, "button_label": "Open"}}
check("M4 schema-driven route enum rejects unknown route", bool(validate_against_schema(nav, schema)))
check("M4 login_redirect to non-login route rejected (allOf/if-then)",
      bool(validate_against_schema(dict(nav, action="login_redirect", navigate=dict(nav["navigate"], route="/about")), schema)))

# C4 / H7 — KB bundle is deterministic and within budget; prompt is identical for all requests
with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
    _, sha_a, meta = build_kb_bundle("0.0.0-test", Path(a))
    _, sha_b, _ = build_kb_bundle("0.0.0-test", Path(b))
check("H7 KB bundle is byte-reproducible", sha_a == sha_b)
check("C4 KB within token budget", meta["system_prompt_tokens_estimate"] <= cfg["kb_max_tokens_estimate"])
check("C4 static system prefix (cache-friendly) identical across questions", build_system_prompt(chunks) == build_system_prompt(chunks))

# C5 — statistics sanity
lo, hi = wilson_interval(29, 30)
check("C5 Wilson CI for 29/30 is wide (lower < 85%)", lo < 85.0, "CI=%s" % [lo, hi])
check("C5 McNemar: 0 vs 10 discordant is significant", mcnemar_exact_p(0, 10) < 0.01)
check("C5 McNemar: 3 vs 4 discordant is not significant", mcnemar_exact_p(3, 4) > 0.5)

# Seeds — counterfactual seed reflects perturbed facts, DPO stale pair is genuinely stale
sft = read_jsonl(DATASETS_DIR / "seed_stage1_sft.jsonl")
cf_rows = [r for r in sft if r.get("corpus_perturbation")]
check("Seeds contain >= 1 counterfactual SFT row", len(cf_rows) >= 1)
for r in cf_rows:
    kb = chunk_texts(chunks, r["corpus_perturbation"])
    check("Seed %s grounded in perturbed KB" % r["id"],
          not validate_stage1_payload(r["assistant"], schema, valid_ids, r["id"], kb_texts=kb, question=r.get("question")))

# Rev. 2.1 audit regression tests (B1-B6)
from stage1_common import STAGE1_ROOT, SYSTEM_PROMPT_RULES_V2  # noqa: E402
from generate_stage1_raft_dataset import stale_dpo_pair  # noqa: E402
from verify_stage1_dataset_and_eval import check_dpo, check_manifest  # noqa: E402
import benchmark_llama_server as bench  # noqa: E402
import inspect  # noqa: E402

colab_src = (STAGE1_ROOT / "colab" / "train_aims_public_4b_colab.py").read_text(encoding="utf-8")
check("B1 Colab mounts Google Drive BEFORE reading WORKSPACE_DIR config",
      colab_src.index("drive.mount") < colab_src.index('WORKSPACE_DIR / "config" / "stage1_runtime.json"'))
check("B4 Colab SFT/DPO datasets are not required before Phase 0 baseline eval",
      'ds("stage1_sft_v1.jsonl", "seed_stage1_sft.jsonl", required_in_release=False)' in colab_src)

pmap_team = {"Luc Rébillout": "Jordan Ellis"}
team_sft = {
    "id": "GEN-SFT-00001", "bucket": "A_raft_qa", "question": "Who is on the AIMS development team?",
    "corpus_perturbation": pmap_team, "probes": ["Jordan Ellis"],
    "assistant": {"action": "answer", "message": "Jordan Ellis is part of the NCCHE software team developing AIMS.",
                  "citations": ["DOC-PUB-02#team"], "navigate": None, "suggested_followups": []},
}
team_dpo = stale_dpo_pair(team_sft, pmap_team)
with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
    tf.write(compact_json(team_dpo) + "\n")
    tf_path = Path(tf.name)
dpo_errs: list = []
check_dpo(tf_path, chunks, valid_ids, schema, dpo_errs)
tf_path.unlink()
check("B2 team-name stale_memorized_fact DPO pair passes check_dpo", not dpo_errs, str(dpo_errs))

abs_echo = {
    "action": "answer",
    "message": "The AIMS knowledge base does not include 2024 climate data; supported simulation dates run from `2000-01-01` to `2022-12-31`.",
    "citations": ["DOC-PUB-05#step-2"], "navigate": None, "suggested_followups": [],
}
check("B3 abstention echoing visitor-queried year (2024) passes grounding",
      not validate_stage1_payload(abs_echo, schema, valid_ids, "abs", kb_texts=base_kb, question="Does AIMS include 2024 climate data?"))
check("B3 echoing untrusted URL from visitor question is still blocked",
      bool(grounding_violations("Visit https://evil.example.org for details.", [base_kb["DOC-PUB-02#contact"]],
                                question="Should I visit https://evil.example.org?")))

uncited_fab = {"action": "answer", "message": "AIMS predicts tornadoes across Europe using deep learning.",
               "citations": [], "navigate": None, "suggested_followups": []}
check("B5 uncited non-abstention answer is rejected",
      bool(validate_stage1_payload(uncited_fab, schema, valid_ids, "fab", kb_texts=base_kb)))
uncited_abs = {"action": "answer", "message": "The AIMS documentation does not mention any monthly subscription pricing.",
               "citations": [], "navigate": None, "suggested_followups": []}
check("B5 explicit uncited abstention is accepted",
      not validate_stage1_payload(uncited_abs, schema, valid_ids, "abs2", kb_texts=base_kb))
check("B5 benchmark_llama_server enforces json_schema response_format",
      '"json_schema"' in inspect.getsource(bench.one_request))

_, _, live_csha = parse_corpus()
man_errs: list = []
check_manifest(live_csha, man_errs)
check("B6 lockfile hashes (schema, rules, config, corpus) all match live files", not man_errs, str(man_errs))
check("C3 SYSTEM_PROMPT_RULES_V2 includes few-shot JSON exemplars without hardcoded volatile dates",
      "Examples (" in SYSTEM_PROMPT_RULES_V2 and "2022-12-31" not in SYSTEM_PROMPT_RULES_V2)
exemplars = [json.loads(m.group(1)) for m in re.finditer(r"^\s*Assistant:\s*(\{.*\})\s*$", SYSTEM_PROMPT_RULES_V2, flags=re.MULTILINE)]
check("C3 SYSTEM_PROMPT_RULES_V2 exemplars cover all 4 actions and pass payload validation",
      {e["action"] for e in exemplars} == {"answer", "navigate", "login_redirect", "refusal"}
      and not any(validate_stage1_payload(e, schema, valid_ids, "ex", kb_texts=base_kb) for e in exemplars))
check("B7 Colab imports unsloth before trl and uses TRL/Transformers-5 compatible config builder",
      colab_src.index("import unsloth") < colab_src.index("from trl import")
      and "_build_trl_config(" in colab_src)
check("C4 KB token headroom > 2000 tokens for future concept cards",
      cfg["kb_max_tokens_estimate"] - meta["system_prompt_tokens_estimate"] > 2000)

from verify_stage1_dataset_and_eval import score_case  # noqa: E402

md_spec = {"id": "T-MD", "category": "factual_qa", "question": "What does a higher curve number mean for runoff?",
           "expected_action": "answer", "expected_any_citation": ["DOC-PUB-08#runoff-and-curve-number"],
           "must_contain_any": ["more surface runoff"], "corpus_perturbation": {}}
md_pred = {"raw_output": compact_json({"action": "answer", "message": "A higher Curve Number means **more** **surface runoff** (less infiltration).",
                                       "citations": ["DOC-PUB-08#runoff-and-curve-number"], "navigate": None, "suggested_followups": []}),
           "finish_reason": "stop"}
check("B8 score_case normalizes Markdown bolding in must_contain_any", score_case(md_spec, md_pred, chunks, valid_ids, schema)[1])
check("B8 benchmark summarize p95 uses ceil index for small n",
      bench.summarize([{"ok": True, "latency_s": 10.0}, {"ok": True, "latency_s": 20.0}])["p95_latency_s"] == 20.0)
check("Dedicated-node runtime config uses 4 parallel slots (49152 ctx) and 16 physical threads",
      cfg["server"]["parallel_slots"] == 4 and cfg["server"]["ctx_size_total"] == 49152 and cfg["server"]["threads"] == 16)
golden_v1 = STAGE1_ROOT / "datasets" / "stage1_eval_golden_v1.jsonl"
if golden_v1.exists():
    g_rows = read_jsonl(golden_v1)
    g_cats = {c: sum(1 for r in g_rows if r["category"] == c) for c in cfg["eval_gates"]["release_min_cases_per_category"]}
    check("Golden eval v1 >= 300 cases and meets all 6 release category minimums",
          len(g_rows) >= 300 and all(g_cats[c] >= m for c, m in cfg["eval_gates"]["release_min_cases_per_category"].items()),
          str(g_cats))

print("\n%d failure(s)" % len(FAILS))
sys.exit(1 if FAILS else 0)

