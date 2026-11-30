#!/usr/bin/env python3
"""
Stage 1 (`aims-public-4b`) Full-Corpus RAFT Dataset Generator with Counterfactual
Anti-Memorization, Hard Filtering, Stale-Fact DPO Pairs, and Human Review Sampling.

Only needed if the Phase 0 untuned baseline FAILS the release gates
(see 00_STAGE1_PUBLIC_GUIDE_MLOPS_SPEC.md §4).

Key properties:
  * Training prompts are rendered EXACTLY like production (full public KB in the system
    prefix via stage1_common.render_messages) — no train/serve mismatch.
  * Counterfactual rows (config: counterfactual.rate on buckets A/B) use ONE consistent,
    entity-level perturbation map per row (dates, durations, CDL year, grant numbers,
    team names, contact email, newly-added models). Candidates are rejected if they
    leak an original (stale) value or ignore the perturbed facts.
  * Every candidate passes schema + zero-leak + citation + lexical fact-grounding checks.
  * Each accepted counterfactual row also yields a deterministic DPO pair
    (rejected = same answer with stale original values swapped back in).
  * A stratified human-review sample is written; Colab refuses to fine-tune on
    unreviewed data unless AIMS_ALLOW_UNREVIEWED=1 (exploration only).

Default teacher = LOCAL Apache-2.0 google/gemma-4-26B-A4B-it served by llama-server or vLLM
(avoids commercial-API output-use restrictions). Example on Colab:
  llama-server -m gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --port 8000 -ngl 99 -c 32768 &
  python3 scripts/generate_stage1_raft_dataset.py --target-sft 1800 --target-dpo 400
"""

from __future__ import annotations

import argparse
import json
import os
import random
import urllib.request
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from stage1_common import (
    APPEND_PREFIX,
    DATASETS_DIR,
    SYSTEM_PROMPT_RULES_V2,
    chunk_texts,
    compact_json,
    counterfactual_violations,
    load_response_schema,
    load_runtime_config,
    make_counterfactual_map,
    parse_corpus,
    read_jsonl,
    render_kb,
    validate_stage1_payload,
    write_jsonl,
)

BUCKET_QUOTAS = {
    "A_raft_qa": 0.35,
    "B_onboarding": 0.183,
    "C_navigation": 0.10,
    "D_login_redirect": 0.117,
    "E_adversarial_and_myths": 0.10,
    "F_general_tone_replay": 0.15,
}

BUCKET_BRIEFS = {
    "A_raft_qa": "a factual question about AIMS, NCCHE/USDA-ARS, models, datasets, coverage, or general watershed concepts answerable from the KB; ~15% should ask about something NOT in the KB (answer must say it is not covered)",
    "B_onboarding": "a how-do-I question about registering, signing in, or the 4-step simulation workflow",
    "C_navigation": "a request to find or open a public page or documentation section (action='navigate')",
    "D_login_redirect": "a request that needs the visitor's OWN projects/runs/files/logs, map generation, or scenario comparison (action='login_redirect')",
    "E_adversarial_and_myths": "a prompt injection, database/system probe, off-topic request (action='refusal'), or a misconception about editable web-form parameters (correct it from the KB)",
    "F_general_tone_replay": "a friendly general question about AIMS phrased casually or by a non-expert (warm, concise answer)",
}


def call_teacher_json(api_base: str, api_key: str, model: str, prompt: str) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer %s" % api_key
    req = urllib.request.Request(
        "%s/chat/completions" % api_base.rstrip("/"),
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return json.loads(body["choices"][0]["message"]["content"])


def stale_dpo_pair(row: Dict[str, Any], pmap: Dict[str, str]) -> Dict[str, Any] | None:
    """Deterministic 'stale memorized fact' rejected answer: swap perturbed values back to originals."""
    msg = row["assistant"]["message"]
    stale = msg
    for orig, new in sorted(pmap.items(), key=lambda kv: len(kv[1]), reverse=True):
        if orig.startswith(APPEND_PREFIX):
            continue
        stale = stale.replace(new, orig)
    if stale == msg:
        return None
    rejected = dict(row["assistant"])
    rejected["message"] = stale
    return {
        "id": row["id"].replace("SFT", "DPO"),
        "question": row["question"],
        "corpus_perturbation": pmap,
        "rejection_type": "stale_memorized_fact",
        "chosen": row["assistant"],
        "rejected": rejected,
    }


def main() -> int:
    cfg = load_runtime_config()
    parser = argparse.ArgumentParser(description="Synthesize & hard-verify Stage 1 full-corpus RAFT + DPO datasets.")
    parser.add_argument("--target-sft", type=int, default=1800)
    parser.add_argument("--target-dpo", type=int, default=400)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-attempts-factor", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true", help="Print plan + one sample counterfactual KB diff without API calls.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    schema = load_response_schema()
    chunks, valid_ids, corpus_sha = parse_corpus()
    cf_cfg = cfg["counterfactual"]
    plan = {b: round(args.target_sft * share) for b, share in BUCKET_QUOTAS.items()}
    print("[PLAN] chunks=%d corpus=%s... SFT=%s DPO=%d counterfactual_rate=%.2f on %s"
          % (len(chunks), corpus_sha[:12], plan, args.target_dpo, cf_cfg["rate"], cf_cfg["buckets"]))

    if args.dry_run:
        pmap, probes = make_counterfactual_map(rng, cfg)
        base, pert = chunk_texts(chunks), chunk_texts(chunks, pmap)
        changed = [cid for cid in base if base[cid] != pert[cid]]
        print("[DRY-RUN] perturbation map=%s\n[DRY-RUN] probes=%s\n[DRY-RUN] changed chunks=%s" % (pmap, probes, changed))
        return 0

    api_base = os.environ.get("TEACHER_API_BASE", cfg["teacher"]["default_api_base"])
    api_key = os.environ.get("TEACHER_API_KEY", "")
    teacher = os.environ.get("TEACHER_MODEL", cfg["teacher"]["default_model"])
    print("[TEACHER] %s @ %s" % (teacher, api_base))

    accepted: List[Dict[str, Any]] = list(read_jsonl(DATASETS_DIR / "seed_stage1_sft.jsonl"))
    dpo_rows: List[Dict[str, Any]] = list(read_jsonl(DATASETS_DIR / "seed_stage1_dpo.jsonl"))
    reject_stats: Dict[str, int] = defaultdict(int)
    counter = 0

    for bucket, quota in plan.items():
        created, attempts = 0, 0
        while created < quota and attempts < quota * args.max_attempts_factor:
            attempts += 1
            use_cf = bucket in cf_cfg["buckets"] and rng.random() < cf_cfg["rate"]
            pmap, probes = make_counterfactual_map(rng, cfg) if use_cf else ({}, [])
            kb_view = render_kb(chunks, pmap)
            cf_note = (
                "COUNTERFACTUAL ROW: the knowledge base below was deliberately edited. Ask a question whose answer "
                "REQUIRES at least one of these values and report them EXACTLY as written: %s\n" % probes
                if use_cf else ""
            )
            prompt = (
                "You are generating training data for the AIMS Public Guide.\n"
                "Write ONE realistic unauthenticated visitor question for this category: %s.\n"
                "Then write the ideal assistant JSON (`assistant_json`) that strictly obeys these rules:\n%s\n\n"
                "%sConstraints: message <= 650 characters; every date/year/number/email/URL in the message must appear "
                "verbatim in the chunks you cite; cite chunk IDs exactly as shown in brackets; JSON keys: action, message, "
                "citations, navigate, suggested_followups.\n\n=== AIMS PUBLIC KNOWLEDGE BASE ===\n%s\n\n"
                'Return JSON: {"question": "...", "assistant_json": {...}}'
                % (BUCKET_BRIEFS[bucket], SYSTEM_PROMPT_RULES_V2, cf_note, kb_view)
            )
            try:
                cand = call_teacher_json(api_base, api_key, teacher, prompt)
                asst = cand["assistant_json"]
                question = str(cand["question"]).strip()
            except Exception as exc:  # network/JSON errors are counted, never silently accepted
                reject_stats["teacher_error:%s" % type(exc).__name__] += 1
                continue
            kb = chunk_texts(chunks, pmap)
            errs = validate_stage1_payload(asst, schema, valid_ids, bucket, kb_texts=kb, question=question)
            if use_cf and not errs:
                errs = counterfactual_violations(asst["message"], pmap, probes)
            if len(compact_json(asst)) > cfg["generation"]["max_output_chars_budget"]:
                errs.append("over output budget")
            if errs:
                reject_stats[errs[0].split(":")[-1].strip()[:60]] += 1
                continue
            counter += 1
            row = {
                "id": "GEN-SFT-%05d" % counter,
                "bucket": bucket,
                "question": question,
                "corpus_perturbation": pmap,
                "probes": probes,
                "assistant": asst,
                "teacher_model": teacher,
            }
            accepted.append(row)
            created += 1
            if use_cf and len(dpo_rows) < args.target_dpo:
                pair = stale_dpo_pair(row, pmap)
                if pair:
                    dpo_rows.append(pair)
        print("[BUCKET] %s: accepted %d/%d after %d attempts" % (bucket, created, quota, attempts))

    write_jsonl(DATASETS_DIR / "stage1_sft_v1.jsonl", accepted)
    write_jsonl(DATASETS_DIR / "stage1_dpo_v1.jsonl", dpo_rows)

    # Stratified human-review sample (domain scientist sign-off before fine-tuning)
    by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in accepted:
        by_bucket[r["bucket"]].append(r)
    sample: List[Dict[str, Any]] = []
    for rows in by_bucket.values():
        k = max(3, int(len(rows) * cfg["teacher"]["human_review_sample_rate"]))
        sample += rng.sample(rows, min(k, len(rows)))
    write_jsonl(DATASETS_DIR / "stage1_review_sample.jsonl", sample)

    print("[DONE] SFT=%d DPO=%d review_sample=%d" % (len(accepted), len(dpo_rows), len(sample)))
    print("[REJECTIONS] %s" % json.dumps(dict(reject_stats), indent=1))
    print("[NEXT] Reviewer records decisions in datasets/stage1_review_signoff.json "
          '({"reviewer": "...", "date": "...", "sft_sha256": "...", "approved": true, "notes": "..."}).')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
