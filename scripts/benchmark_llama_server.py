#!/usr/bin/env python3
"""
Benchmark llama-server on the REAL AIMS node (replaces all unmeasured tok/s claims).

Measures, per request: prompt tokens actually processed (prefix-cache effectiveness),
prompt processing time (~TTFT), generation tok/s, and end-to-end latency — for a given
concurrency, optionally against TWO endpoints at once (Stage 1 + Stage 2/3 co-located)
to quantify DDR5 memory-bandwidth contention on the Ryzen 9 7950X3D.

Usage:
  # 1. Stage 1 alone, 2 concurrent visitors, 3 rounds (round 1 = cold cache)
  python3 scripts/benchmark_llama_server.py --endpoint http://127.0.0.1:8080 --concurrency 2 --rounds 3
  # 2. Contention test: Stage 1 (:8080) and Stage 2/3 (:8082) decoding simultaneously
  python3 scripts/benchmark_llama_server.py --endpoint http://127.0.0.1:8080 \
      --contention-endpoint http://127.0.0.1:8082 --concurrency 2 --rounds 3 --out /tmp/bench.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from stage1_common import load_response_schema, load_runtime_config, parse_corpus, render_messages

QUESTIONS = [
    "What is AIMS and who develops it?",
    "How do I run my first watershed simulation?",
    "Which national datasets does AIMS use?",
    "What does a higher curve number mean?",
    "Where can I find AIMS publications?",
    "Can I use AIMS outside the contiguous United States?",
]


def one_request(
    endpoint: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    results: List[Dict[str, Any]],
    tag: str,
    schema: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "Stage1Response", "strict": True, "schema": schema},
        }
    t0 = time.time()
    try:
        req = urllib.request.Request("%s/v1/chat/completions" % endpoint.rstrip("/"),
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        t = body.get("timings", {})
        results.append({"tag": tag, "ok": True, "latency_s": round(time.time() - t0, 2),
                        "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                        "prompt_ms": t.get("prompt_ms"), "predicted_n": t.get("predicted_n"),
                        "gen_tok_s": t.get("predicted_per_second")})
    except Exception as exc:
        results.append({"tag": tag, "ok": False, "error": repr(exc), "latency_s": round(time.time() - t0, 2)})


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("ok")]

    def med(key: str) -> Any:
        vals = [r[key] for r in ok if isinstance(r.get(key), (int, float))]
        return round(statistics.median(vals), 2) if vals else None

    return {"n": len(rows), "ok": len(ok), "median_latency_s": med("latency_s"), "median_prompt_n": med("prompt_n"),
            "median_prompt_ms": med("prompt_ms"), "median_gen_tok_s": med("gen_tok_s"),
            "p95_latency_s": round(sorted(r["latency_s"] for r in ok)[max(0, math.ceil(0.95 * len(ok)) - 1)], 2) if ok else None}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Stage 1 llama-server (alone or under contention).")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--contention-endpoint", default=None, help="Second llama-server to load simultaneously")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    cfg = load_runtime_config()
    schema = load_response_schema()
    chunks, _, _ = parse_corpus()
    max_tokens = cfg["generation"]["max_output_tokens"]
    report: Dict[str, Any] = {"endpoint": args.endpoint, "contention_endpoint": args.contention_endpoint,
                              "concurrency": args.concurrency, "rounds": []}
    for rnd in range(1, args.rounds + 1):
        results: List[Dict[str, Any]] = []
        threads = []
        for i in range(args.concurrency):
            msgs = render_messages({"question": QUESTIONS[(rnd + i) % len(QUESTIONS)]}, chunks, include_assistant=False)
            threads.append(threading.Thread(target=one_request, args=(args.endpoint, msgs, max_tokens, results, "stage1", schema)))
            if args.contention_endpoint:
                long_q = [{"role": "user", "content": "Explain in detail how sediment moves through a watershed. " * 4}]
                threads.append(threading.Thread(target=one_request, args=(args.contention_endpoint, long_q, 512, results, "contention")))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        s1 = summarize([r for r in results if r["tag"] == "stage1"])
        report["rounds"].append({"round": rnd, "cache_state": "cold" if rnd == 1 else "warm", "stage1": s1, "raw": results})
        print("[ROUND %d %s] stage1=%s" % (rnd, "cold" if rnd == 1 else "warm", json.dumps(s1)))
    print("[HINT] Warm-round median_prompt_n should be ~question length (<150). If it stays ~KB size, prefix caching "
          "is not working (check --swa-full, cache_prompt, slot assignment).")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

