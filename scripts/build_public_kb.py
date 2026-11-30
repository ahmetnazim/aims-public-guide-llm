#!/usr/bin/env python3
"""
Build the deterministic Stage 1 public knowledge-base bundle `public_kb-<VER>.tar.gz`.

Run this whenever a platform fact changes in `corpus/public/*.md` (dates, datasets,
team, grants, publications, changelog, FAQ, new model descriptions). It renders the
production system prompt (fact-free rules + full KB), checks the token budget, and
writes a byte-reproducible tarball + `.sha256`. No GPU, no model download, no retraining.

Default (`context_mode = full_corpus`) needs only the Python standard library.
`--with-rag-index` (fallback once the KB outgrows `kb_max_tokens_estimate`) additionally
embeds chunks with Snowflake/snowflake-arctic-embed-s (requires sentence-transformers
and a pre-cached/offline-mirrored model).

Usage:
  python3 scripts/verify_stage1_dataset_and_eval.py check-all
  python3 scripts/build_public_kb.py --kb-version 1.0.1 --out-dir /tmp/aims_kb
  # -> /tmp/aims_kb/public_kb-1.0.1.tar.gz + public_kb-1.0.1.sha256
  # Rebuilding the same corpus yields the SAME sha256 (deterministic tar/gzip).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage1_common import build_kb_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic Stage 1 public KB bundle (zero retraining).")
    parser.add_argument("--kb-version", required=True, help="SemVer KB tag, e.g. 1.0.1 (independent of model version)")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/aims_public_kb"))
    parser.add_argument("--with-rag-index", action="store_true", help="RAG fallback: also embed chunks (needs sentence-transformers)")
    args = parser.parse_args()

    tar_path, tar_sha, meta = build_kb_bundle(args.kb_version, args.out_dir, with_rag_index=args.with_rag_index)
    print("[OK] Built %s" % tar_path)
    print("[OK] sha256=%s" % tar_sha)
    print(json.dumps({k: meta[k] for k in ("kb_version", "context_mode", "public_corpus_sha256", "system_prompt_sha256",
                                           "system_prompt_tokens_estimate", "addressable_ids")}, indent=2))
    print("[NEXT] On dev then prod inference node:\n"
          "  sudo scripts/promote_or_rollback_model.sh update-kb --kb-version %s --tarball %s --expected-sha256 %s"
          % (args.kb_version, tar_path, tar_sha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

