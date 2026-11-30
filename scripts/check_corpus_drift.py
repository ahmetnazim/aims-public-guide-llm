#!/usr/bin/env python3
"""
Detect drift between public Vue views and the hand-curated Stage 1 corpus.

Each corpus card lists its `source_views` in frontmatter. This script hashes those
frontend files (read-only) and compares them to `corpus/SOURCES.lock.json`. If a view
changed since the card was last verified, the card must be re-reviewed, then the KB
rebuilt (`build_public_kb.py`) and hot-swapped (`update-kb`). Suitable for a CI job.

Usage:
  python3 scripts/check_corpus_drift.py --web-repo /path/to/aims-web            # exit 1 if any source view drifted
  python3 scripts/check_corpus_drift.py --web-repo /path/to/aims-web --update   # after re-verifying cards, record new hashes
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from stage1_common import CORPUS_DIR, STAGE1_ROOT, sha256_file

DEFAULT_WEB_REPO = Path(os.environ.get("AIMS_WEB_REPO", str(STAGE1_ROOT)))
LOCK_PATH = CORPUS_DIR.parent / "SOURCES.lock.json"


def current_hashes(web_repo: Path) -> dict:
    out = {}
    for md in sorted(CORPUS_DIR.glob("*.md")):
        m = re.search(r"^source_views:\s*(\[.*\])\s*$", md.read_text(encoding="utf-8"), flags=re.MULTILINE)
        views = json.loads(m.group(1)) if m else []
        out[md.name] = {v: (sha256_file(web_repo / v) if (web_repo / v).exists() else "MISSING") for v in views}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Check public corpus vs. frontend source drift.")
    parser.add_argument("--web-repo", type=Path, default=DEFAULT_WEB_REPO, help="Path to the AIMS web application repo (or set AIMS_WEB_REPO)")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    now = current_hashes(args.web_repo)
    if args.update or not LOCK_PATH.exists():
        LOCK_PATH.write_text(json.dumps(now, indent=2) + "\n", encoding="utf-8")
        print("[OK] Recorded source hashes for %d cards in %s" % (len(now), LOCK_PATH.name))
        return 0
    locked = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    drift = []
    for card, views in now.items():
        for view, sha in views.items():
            if locked.get(card, {}).get(view) != sha:
                drift.append("%s <- %s" % (card, view))
    if drift:
        print("[DRIFT] Re-verify these corpus cards against changed frontend views:")
        for d in drift:
            print("  - %s" % d)
        return 1
    print("[OK] No drift: all %d corpus cards match their recorded frontend sources." % len(now))
    return 0


if __name__ == "__main__":
    sys.exit(main())

