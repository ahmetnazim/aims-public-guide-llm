#!/usr/bin/env python3
"""
Run the Stage 1 golden eval against ANY OpenAI-compatible llama-server endpoint with
production-identical prompts and limits (full-KB system prefix, JSON-schema grammar,
max_output_tokens from config, temperature 0). Used for BOTH the Phase 0 untuned
baseline and fine-tuned candidates, in Colab and on dedicated inference nodes.

Optimizations:
  - Parallelizes across `--concurrency` workers (defaults to `server.parallel_slots` = 4).
  - Schedules standard-KB cases before `corpus_perturbation` (`kb_update`) cases (and groups
    identical perturbations together) so warm KV prefix caches are never thrashed mid-run,
    while writing predictions in deterministic golden-file order.

Usage:
  python3 scripts/run_stage1_eval.py --endpoint http://127.0.0.1:8080 \
      --golden datasets/stage1_eval_golden_v1.jsonl --out /tmp/preds.jsonl
  python3 scripts/verify_stage1_dataset_and_eval.py score-eval --golden ... --predictions /tmp/preds.jsonl
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from stage1_common import compact_json, load_response_schema, load_runtime_config, parse_corpus, read_jsonl, render_messages


def wait_for_health(endpoint: str, timeout_s: int = 600) -> None:
    """Poll /health until status == ok. Sleeps on EVERY non-ok iteration (503 'loading' included)."""
    deadline = time.time() + timeout_s
    last = "no response"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("%s/health" % endpoint.rstrip("/"), timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8") or "{}")
                if body.get("status") == "ok":
                    return
                last = str(body)
        except urllib.error.HTTPError as exc:  # 503 while the model is loading
            last = "HTTP %d" % exc.code
        except Exception as exc:  # connection refused while process starts
            last = type(exc).__name__
        time.sleep(2)
    raise RuntimeError("llama-server at %s not healthy after %ds (last: %s)" % (endpoint, timeout_s, last))


def post_json(url: str, payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def eval_one(
    idx: int,
    case: Dict[str, Any],
    url: str,
    chunks: List[Dict[str, str]],
    cfg: Dict[str, Any],
    schema: Dict[str, Any],
    tpl_kwargs: Dict[str, Any],
    timeout: int,
) -> Tuple[int, Dict[str, Any]]:
    payload: Dict[str, Any] = {
        "messages": render_messages(case, chunks, include_assistant=False),
        "temperature": cfg["generation"]["eval_temperature"],
        "max_tokens": cfg["generation"]["max_output_tokens"],
        "cache_prompt": True,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "Stage1Response", "strict": True, "schema": schema},
        },
    }
    if tpl_kwargs:
        payload["chat_template_kwargs"] = tpl_kwargs
    try:
        body = post_json(url, payload, timeout)
        choice = body["choices"][0]
        rec = {"id": case["id"], "raw_output": choice["message"]["content"],
               "finish_reason": choice.get("finish_reason"), "timings": body.get("timings", {})}
    except Exception as exc:
        rec = {"id": case["id"], "raw_output": "", "finish_reason": "error", "error": repr(exc)}
    return idx, rec


def main() -> int:
    cfg = load_runtime_config()
    default_conc = max(1, int(cfg["server"].get("parallel_slots", 4)))

    parser = argparse.ArgumentParser(description="Run Stage 1 golden eval against llama-server.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18080")
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=default_conc,
                        help="Parallel request workers (default: config server.parallel_slots = %d)" % default_conc)
    parser.add_argument("--chat-template-kwargs", default='{"enable_thinking": false}')
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--health-timeout", type=int, default=600)
    args = parser.parse_args()

    schema = load_response_schema()
    chunks, _, _ = parse_corpus()
    tpl_kwargs = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else {}
    wait_for_health(args.endpoint, args.health_timeout)

    cases = read_jsonl(args.golden)
    total = len(cases)
    url = "%s/v1/chat/completions" % args.endpoint.rstrip("/")

    # Schedule unperturbed cases first (maximizes warm KV prefix cache hits), then perturbed KB cases.
    indexed = list(enumerate(cases))
    indexed.sort(key=lambda pair: (bool(pair[1].get("corpus_perturbation")),
                                   compact_json(pair[1].get("corpus_perturbation") or {}),
                                   pair[0]))

    results: List[Dict[str, Any]] = [{} for _ in range(total)]
    t0 = time.time()
    done = 0
    n_err = 0
    conc = max(1, args.concurrency)
    print("[START] Evaluating %d cases against %s (concurrency=%d)..." % (total, args.endpoint, conc), flush=True)

    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(eval_one, idx, case, url, chunks, cfg, schema, tpl_kwargs, args.timeout)
                for idx, case in indexed]
        for fut in as_completed(futs):
            idx, rec = fut.result()
            results[idx] = rec
            done += 1
            n_err += int(rec.get("finish_reason") == "error")
            if done == 1 or done % 10 == 0 or done == total:
                elapsed = time.time() - t0
                rate = done / max(0.001, elapsed)
                eta = (total - done) / max(0.001, rate)
                print("[PROGRESS] %d/%d (%.1f%%) | elapsed=%.0fs | eta=%.0fs | errors=%d"
                      % (done, total, 100.0 * done / total, elapsed, eta, n_err), flush=True)

    n_trunc = sum(int(r.get("finish_reason") == "length") for r in results)
    with args.out.open("w", encoding="utf-8") as out:
        for rec in results:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[OK] Wrote %d predictions to %s in %.1fs (truncated=%d, errors=%d)"
          % (total, args.out, time.time() - t0, n_trunc, n_err), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
