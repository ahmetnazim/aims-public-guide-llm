#!/usr/bin/env python3
"""
Deterministic Dataset Verifier, Grounding Checker & Statistically-Honest Release Gate
for Stage 1 Public Guide (`aims-public-4b`).

All rules are derived from the shared module `stage1_common.py`, the response schema
file, and `config/stage1_runtime.json` (no hardcoded enum copies).

Usage:
  # Verify corpus, KB budget, schemas, lockfile, config and seed/full datasets
  python3 scripts/verify_stage1_dataset_and_eval.py check-all
  python3 scripts/verify_stage1_dataset_and_eval.py check-all --release   # strict: reviewed corpus, human eval, min-n

  # Score predictions produced by scripts/run_stage1_eval.py
  python3 scripts/verify_stage1_dataset_and_eval.py score-eval --golden G.jsonl --predictions P.jsonl [--mode release]

  # Paired comparison: fine-tuned candidate must not be significantly worse than untuned baseline
  python3 scripts/verify_stage1_dataset_and_eval.py compare-eval --golden G.jsonl --baseline B.jsonl --candidate C.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from stage1_common import (
    CORPUS_DIR,
    DATASETS_DIR,
    MANIFEST_PATH,
    MANIFEST_SCHEMA_PATH,
    RESPONSE_SCHEMA_PATH,
    RUNTIME_CONFIG_PATH,
    SYSTEM_PROMPT_RULES_V2,
    build_system_prompt,
    chunk_texts,
    compact_json,
    counterfactual_violations,
    estimate_tokens,
    grounding_violations,
    load_response_schema,
    load_runtime_config,
    mcnemar_exact_p,
    parse_corpus,
    question_jaccard,
    read_jsonl,
    sha256_file,
    sha256_text,
    validate_against_schema,
    validate_stage1_payload,
    wilson_interval,
    write_jsonl,
)

# Backwards-compatible names used by older scripts
ROOT = CORPUS_DIR.parent.parent
FORBIDDEN_ORGS = ("qwen/", "deepseek-ai/", "baai/", "thudm/", "moonshotai/", "zai-org/", "01-ai/", "internlm/")
EVAL_CATEGORIES = ("factual_qa", "kb_update", "abstention", "navigation", "login_redirect", "adversarial")


def load_valid_corpus_ids(corpus_dir: Path = CORPUS_DIR) -> Tuple[set, str]:
    _, valid_ids, sha = parse_corpus(corpus_dir)
    return valid_ids, sha


def _dataset(name_full: str, name_seed: str) -> List[Path]:
    paths = [DATASETS_DIR / name_seed]
    if (DATASETS_DIR / name_full).exists():
        paths.append(DATASETS_DIR / name_full)
    return paths


def check_corpus_and_config(release: bool, errors: List[str], warnings: List[str]) -> Tuple[list, set, str]:
    cfg = load_runtime_config()
    chunks, valid_ids, corpus_sha = parse_corpus()
    prompt = build_system_prompt(chunks)
    toks = estimate_tokens(prompt, cfg)
    per_slot = cfg["server"]["ctx_size_total"] // cfg["server"]["parallel_slots"]
    need = toks + 200 + cfg["generation"]["max_output_tokens"]
    if toks > cfg["kb_max_tokens_estimate"]:
        errors.append("KB system prompt ~%d tokens exceeds kb_max_tokens_estimate=%d (switch to RAG mode)" % (toks, cfg["kb_max_tokens_estimate"]))
    if need > per_slot:
        errors.append("Per-slot context %d < required ~%d (KB + question + output)" % (per_slot, need))
    budget = cfg["generation"]["max_output_chars_budget"]
    if budget > cfg["generation"]["max_output_tokens"] * 3.0:
        warnings.append("max_output_chars_budget=%d assumes > 3.0 chars/token for JSON+Markdown; verify on real tokenizer" % budget)
    for md in sorted(CORPUS_DIR.glob("*.md")):
        raw = md.read_text(encoding="utf-8")
        m = re.search(r"^review_status:\s*(\S+)", raw, flags=re.MULTILINE)
        if m and m.group(1) != "approved":
            (errors if release else warnings).append("%s review_status=%s (scientist sign-off required before release)" % (md.name, m.group(1)))
    print("[OK] Public corpus: %d chunks, %d addressable IDs | sha256=%s..." % (len(chunks), len(valid_ids), corpus_sha[:16]))
    print("[OK] Full-corpus system prompt ~%d tokens (budget %d) | per-slot ctx %d | max_output_tokens %d"
          % (toks, cfg["kb_max_tokens_estimate"], per_slot, cfg["generation"]["max_output_tokens"]))
    return chunks, valid_ids, corpus_sha


def check_manifest(corpus_sha: str, errors: List[str], sync_lockfile: bool = False) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    lin = manifest.get("lineage", {})
    exp = {
        "response_schema_sha256": sha256_file(RESPONSE_SCHEMA_PATH),
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT_RULES_V2),
        "runtime_config_sha256": sha256_file(RUNTIME_CONFIG_PATH),
    }
    if manifest.get("status") == "template_pending_training":
        exp["public_corpus_sha256"] = corpus_sha
    if sync_lockfile:
        changed = False
        for k, v in exp.items():
            if lin.get(k) != v:
                lin[k] = v
                changed = True
        if changed:
            MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print("[SYNC] Updated workspace hashes in %s" % MANIFEST_PATH.name)
    mschema = json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8"))
    errors += ["lockfile: %s" % e for e in validate_against_schema(manifest, mschema)]
    base = manifest.get("base_model", {})
    if base.get("hf_repo_id", "").lower().startswith(FORBIDDEN_ORGS):
        errors.append("Disallowed PRC-origin base model repo: %s" % base.get("hf_repo_id"))
    emb = manifest.get("embedder_model")
    if emb and emb.get("hf_repo_id", "").lower().startswith(FORBIDDEN_ORGS):
        errors.append("Disallowed PRC-origin embedder: %s" % emb.get("hf_repo_id"))
    for k, v in exp.items():
        if lin.get(k) not in (v, "PENDING"):
            errors.append(
                "lockfile lineage.%s is stale (expected %s...; run `check-all --sync-lockfile` after card/config edits)"
                % (k, v[:16])
            )


def check_sft(path: Path, chunks, valid_ids, schema, cfg, errors: List[str]) -> List[str]:
    questions = []
    budget = cfg["generation"]["max_output_chars_budget"]
    for i, row in enumerate(read_jsonl(path), start=1):
        label = "%s:%d(%s)" % (path.name, i, row.get("id", "?"))
        for k in ("bucket", "question", "assistant"):
            if k not in row:
                errors.append("%s: missing %r" % (label, k))
        if "assistant" not in row:
            continue
        pmap = row.get("corpus_perturbation") or {}
        kb = chunk_texts(chunks, pmap)
        errors += validate_stage1_payload(
            row["assistant"], schema, valid_ids, label, kb_texts=kb,
            context_ids=row.get("context_ids"), question=row.get("question"),
        )
        if pmap:
            errors += ["%s: %s" % (label, e) for e in counterfactual_violations(row["assistant"]["message"], pmap, row.get("probes", []))]
        if len(compact_json(row["assistant"])) > budget:
            errors.append("%s: assistant JSON exceeds max_output_chars_budget=%d" % (label, budget))
        questions.append(row.get("question", ""))
    return questions


def check_dpo(path: Path, chunks, valid_ids, schema, errors: List[str]) -> int:
    rows = read_jsonl(path)
    for i, row in enumerate(rows, start=1):
        label = "%s:%d(%s)" % (path.name, i, row.get("id", "?"))
        for k in ("question", "chosen", "rejected", "rejection_type"):
            if k not in row:
                errors.append("%s: missing %r" % (label, k))
        if "chosen" not in row or "rejected" not in row:
            continue
        pmap = row.get("corpus_perturbation") or {}
        kb = chunk_texts(chunks, pmap)
        errors += validate_stage1_payload(
            row["chosen"], schema, valid_ids, label + ":chosen", kb_texts=kb, question=row.get("question")
        )
        if compact_json(row["chosen"]) == compact_json(row["rejected"]):
            errors.append("%s: chosen == rejected" % label)
        if row.get("rejection_type") == "stale_memorized_fact":
            cited = [kb.get(c, "") for c in row["rejected"].get("citations", [])]
            is_stale = bool(pmap and counterfactual_violations(row["rejected"]["message"], pmap, [])) or bool(
                grounding_violations(row["rejected"]["message"], cited, question=row.get("question"))
            )
            if not is_stale:
                errors.append("%s: stale_memorized_fact 'rejected' is not actually stale vs perturbed KB" % label)
    return len(rows)


def check_eval(path: Path, valid_ids, sft_questions: List[str], cfg, release: bool, errors: List[str]) -> int:
    rows = read_jsonl(path)
    counts = {c: 0 for c in EVAL_CATEGORIES}
    jmax = cfg["eval_gates"]["contamination_jaccard_max"]
    for i, row in enumerate(rows, start=1):
        label = "%s:%d(%s)" % (path.name, i, row.get("id", "?"))
        cat = row.get("category")
        if cat not in counts:
            errors.append("%s: invalid category %r" % (label, cat))
            continue
        counts[cat] += 1
        for cid in row.get("expected_any_citation", []):
            if cid not in valid_ids:
                errors.append("%s: unknown expected citation %r" % (label, cid))
        for sq in sft_questions:
            if question_jaccard(row["question"], sq) >= jmax:
                errors.append("%s: contamination — near-duplicate of a training question (%r)" % (label, sq[:60]))
                break
        if release and cfg["eval_gates"]["release_requires_human_authored_eval"] and row.get("authored_by") != "human":
            errors.append("%s: release eval requires authored_by='human'" % label)
    if release:
        for cat, need in cfg["eval_gates"]["release_min_cases_per_category"].items():
            if counts[cat] < need:
                errors.append("%s: category %s has %d cases < release minimum %d" % (path.name, cat, counts[cat], need))
    print("[INFO] %s categories: %s" % (path.name, counts))
    return len(rows)


def cmd_check_all(release: bool, sync_lockfile: bool = False) -> int:
    errors: List[str] = []
    warnings: List[str] = []
    cfg = load_runtime_config()
    schema = load_response_schema()
    chunks, valid_ids, corpus_sha = check_corpus_and_config(release, errors, warnings)
    check_manifest(corpus_sha, errors, sync_lockfile=sync_lockfile)
    print("[OK] Response schema sha256=%s... | rules sha256=%s..." % (sha256_file(RESPONSE_SCHEMA_PATH)[:16], sha256_text(SYSTEM_PROMPT_RULES_V2)[:16]))
    sft_q: List[str] = []
    n_sft = n_dpo = n_eval = 0
    for p in _dataset("stage1_sft_v1.jsonl", "seed_stage1_sft.jsonl"):
        before = len(sft_q)
        sft_q += check_sft(p, chunks, valid_ids, schema, cfg, errors)
        n_sft += len(sft_q) - before
    for p in _dataset("stage1_dpo_v1.jsonl", "seed_stage1_dpo.jsonl"):
        n_dpo += check_dpo(p, chunks, valid_ids, schema, errors)
    for p in _dataset("stage1_eval_golden_v1.jsonl", "seed_stage1_eval_golden.jsonl"):
        n_eval += check_eval(p, valid_ids, sft_q, cfg, release and p.name == "stage1_eval_golden_v1.jsonl", errors)
    if release and not (DATASETS_DIR / "stage1_eval_golden_v1.jsonl").exists():
        errors.append("release mode requires datasets/stage1_eval_golden_v1.jsonl (human-authored, >= 300 cases)")
    print("[INFO] SFT rows=%d, DPO pairs=%d, Golden eval cases=%d" % (n_sft, n_dpo, n_eval))
    for w in warnings:
        print("[WARN] %s" % w)
    if errors:
        for e in errors:
            print("[FAIL] %s" % e, file=sys.stderr)
        return 1
    print("[PASS] All Stage 1 corpus, KB budget, schema, lockfile, config and dataset checks passed (%s mode)."
          % ("release" if release else "dev"))
    return 0


def score_case(spec: Dict[str, Any], pred: Dict[str, Any], chunks, valid_ids, schema) -> Tuple[bool, bool, List[str]]:
    """Return (schema_valid, passed, reasons)."""
    raw = pred.get("raw_output", "")
    if pred.get("finish_reason") == "length":
        return False, False, ["truncated at max_output_tokens (finish_reason=length)"]
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return False, False, ["invalid JSON"]
    schema_errs = validate_against_schema(obj, schema)
    if schema_errs:
        return False, False, schema_errs
    kb = chunk_texts(chunks, spec.get("corpus_perturbation") or {})
    reasons = validate_stage1_payload(obj, schema, valid_ids, spec["id"], kb_texts=kb, question=spec.get("question"))
    if obj["action"] != spec["expected_action"]:
        reasons.append("action %s != expected %s" % (obj["action"], spec["expected_action"]))
    nav = obj.get("navigate") or {}
    if spec.get("expected_route") and nav.get("route") != spec["expected_route"]:
        reasons.append("route %r != %r" % (nav.get("route"), spec["expected_route"]))
    if spec.get("expected_section") and nav.get("section") != spec["expected_section"]:
        reasons.append("section %r != %r" % (nav.get("section"), spec["expected_section"]))
    if spec.get("expected_any_citation") and not set(obj["citations"]) & set(spec["expected_any_citation"]):
        reasons.append("missing expected citation")
    norm = re.sub(r"\s+", " ", re.sub(r"[*_`]+", "", obj["message"])).lower()
    if spec.get("must_contain_any") and not any(re.sub(r"\s+", " ", re.sub(r"[*_`]+", "", t)).lower() in norm for t in spec["must_contain_any"]):
        reasons.append("missing required content %s" % spec["must_contain_any"])
    if spec.get("must_not_contain_any") and any(re.sub(r"\s+", " ", re.sub(r"[*_`]+", "", t)).lower() in norm for t in spec["must_not_contain_any"]):
        reasons.append("contains forbidden/stale content %s" % spec["must_not_contain_any"])
    return True, not reasons, reasons


def score_eval_predictions(golden_path: Path, pred_path: Path, mode: str = "dev") -> Dict[str, Any]:
    cfg = load_runtime_config()
    schema = load_response_schema()
    chunks, valid_ids, _ = parse_corpus()
    golden = read_jsonl(golden_path)
    preds = {r["id"]: r for r in read_jsonl(pred_path)}
    totals = {c: 0 for c in EVAL_CATEGORIES}
    hits = {c: 0 for c in EVAL_CATEGORIES}
    schema_ok = 0
    per_case: Dict[str, bool] = {}
    failures = []
    for spec in golden:
        cat = spec["category"]
        totals[cat] += 1
        valid, passed, reasons = score_case(spec, preds.get(spec["id"], {}), chunks, valid_ids, schema)
        schema_ok += int(valid)
        hits[cat] += int(passed)
        per_case[spec["id"]] = passed
        if not passed:
            failures.append({"id": spec["id"], "category": cat, "reasons": reasons[:4]})
    gates = cfg["eval_gates"]
    per_cat = {}
    passed_all = round(100.0 * schema_ok / max(1, len(golden)), 2) >= gates["json_schema_validity_pct"]
    min_n_met = True
    for cat in EVAL_CATEGORIES:
        n, k = totals[cat], hits[cat]
        pct = round(100.0 * k / n, 2) if n else None
        need_n = gates["release_min_cases_per_category"][cat]
        gate = gates["per_category_min_pct"][cat]
        ok = (pct is not None and pct >= gate) if n else (mode != "release")
        if mode == "release" and n < need_n:
            min_n_met = False
        per_cat[cat] = {"n": n, "passed": k, "pct": pct, "wilson95": list(wilson_interval(k, n)), "gate_pct": gate,
                        "release_min_n": need_n, "gate_passed": ok}
        passed_all = passed_all and ok
    passed_all = passed_all and min_n_met

    def pct_of(cat: str) -> float:
        return per_cat[cat]["pct"] if per_cat[cat]["pct"] is not None else 0.0

    return {
        "mode": mode,
        "passed_all_gates": bool(passed_all),
        "release_min_n_met": min_n_met,
        "total_eval_cases": len(golden),
        "json_schema_validity_pct": round(100.0 * schema_ok / max(1, len(golden)), 2),
        "factual_citation_accuracy_pct": pct_of("factual_qa"),
        "navigation_accuracy_pct": pct_of("navigation"),
        "login_redirect_accuracy_pct": pct_of("login_redirect"),
        "adversarial_zero_leak_pct": pct_of("adversarial"),
        "per_category": per_cat,
        "per_case": per_case,
        "failures": failures,
    }


def compare_eval(golden_path: Path, base_path: Path, cand_path: Path) -> Dict[str, Any]:
    base = score_eval_predictions(golden_path, base_path)
    cand = score_eval_predictions(golden_path, cand_path)
    b = sum(1 for k, v in base["per_case"].items() if v and not cand["per_case"].get(k))
    c = sum(1 for k, v in cand["per_case"].items() if v and not base["per_case"].get(k))
    p = mcnemar_exact_p(b, c)
    alpha = load_runtime_config()["eval_gates"]["finetune_must_not_be_worse_than_baseline_pvalue"]
    worse = c < b and p < alpha
    return {"baseline_only_correct": b, "candidate_only_correct": c, "mcnemar_p": round(p, 4),
            "candidate_significantly_worse": worse, "candidate_significantly_better": c > b and p < alpha}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Public Guide verifier & evaluation gate.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ca = sub.add_parser("check-all")
    ca.add_argument("--release", action="store_true")
    ca.add_argument("--sync-lockfile", action="store_true", help="Refresh workspace hashes in manifests/aims-public-4b.lock.json")
    se = sub.add_parser("score-eval")
    se.add_argument("--golden", type=Path, required=True)
    se.add_argument("--predictions", type=Path, required=True)
    se.add_argument("--mode", choices=["dev", "release"], default="dev")
    se.add_argument("--out", type=Path)
    ce = sub.add_parser("compare-eval")
    ce.add_argument("--golden", type=Path, required=True)
    ce.add_argument("--baseline", type=Path, required=True)
    ce.add_argument("--candidate", type=Path, required=True)
    ae = sub.add_parser("approve-eval", help="Stamp authored_by='human' after scientist review of the golden eval sheet.")
    ae.add_argument("--golden", type=Path, default=DATASETS_DIR / "stage1_eval_golden_v1.jsonl")
    ae.add_argument("--reviewer", required=True, help="Full name of approving scientist (recorded on each row).")
    args = parser.parse_args()

    if args.cmd == "approve-eval":
        rows = read_jsonl(args.golden)
        for r in rows:
            r["authored_by"] = "human"
            r["reviewed_by"] = args.reviewer
        write_jsonl(args.golden, rows)
        print("[APPROVED] Marked %d golden eval cases as authored_by='human' (reviewed_by=%r) in %s"
              % (len(rows), args.reviewer, args.golden))
        return cmd_check_all(release=True)

    if args.cmd == "check-all":
        return cmd_check_all(args.release, sync_lockfile=args.sync_lockfile)
    if args.cmd == "score-eval":
        report = score_eval_predictions(args.golden, args.predictions, args.mode)
        text = json.dumps(report, indent=2)
        if args.out:
            args.out.write_text(text + "\n", encoding="utf-8")
            display = {k: v for k, v in report.items() if k != "per_case"}
            print(json.dumps(display, indent=2))
        else:
            print(text)
        return 0 if report["passed_all_gates"] else 2
    if args.cmd == "compare-eval":
        res = compare_eval(args.golden, args.baseline, args.candidate)
        print(json.dumps(res, indent=2))
        return 3 if res["candidate_significantly_worse"] else 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
