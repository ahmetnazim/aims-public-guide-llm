#!/usr/bin/env bash
# ==============================================================================
# AIMS Stage 1 (`aims-public-4b`) — Vault Publisher, Model Promoter, KB Hot-Swap,
# Rollback & Deployment Ledger
# ==============================================================================
#   publish-vault : Copy a Colab-verified release folder (vX.Y.Z/) to the immutable
#                   Synology SSD vault, the /aims cold archive and (optionally) the
#                   internal GitLab Generic Package Registry.
#   promote       : Stage a model release on the dev/prod inference node NVMe, verify
#                   SHA256SUMS + expected GGUF hash, atomically flip `current`, restart
#                   llama-server, health-check, auto-revert on failure.
#   rollback      : <5 s zero-network model rollback to `previous`.
#   update-kb     : Zero-retrain, zero-restart knowledge-base hot-swap. Verifies the
#                   tarball SHA-256 and internal prompt integrity, installs immutable
#                   kbs/vX.Y.Z/, atomically flips `kb_current`. The orchestrator
#                   resolves `kb_current` per request (stage1_common.load_current_kb),
#                   so llama-server is NOT restarted.
#   rollback-kb   : Atomically restore `kb_previous`.
#   status        : Print current model/KB targets and the last ledger entries.
# Every state change appends one JSON line to ${RUNTIME_BASE}/deployments.jsonl,
# answering "exactly which model + KB served visitors at time T?".
# ==============================================================================
set -euo pipefail

MODEL_NAME="aims-public-4b"
RUNTIME_BASE="${AIMS_RUNTIME_BASE:-/srv/models/${MODEL_NAME}}"
SSD_VAULT_ROOT="${AIMS_SSD_VAULT_ROOT:-/mnt/vault}"
SYNOLOGY_SSD_BASE="${AIMS_SSD_VAULT_BASE:-${SSD_VAULT_ROOT}/ai_models/${MODEL_NAME}}"
ARCHIVE_ROOT="${AIMS_ARCHIVE_ROOT:-/mnt/archive}"
NFS_ARCHIVE_BASE="${AIMS_ARCHIVE_BASE:-${ARCHIVE_ROOT}/ai_models_archive/${MODEL_NAME}}"
SYSTEMD_UNIT="aims-llama-public.service"
SERVER_BASE="http://127.0.0.1:8080"
HEALTH_URL="${SERVER_BASE}/health"
PARALLEL_SLOTS="${AIMS_PARALLEL_SLOTS:-4}"
LEDGER="${RUNTIME_BASE}/deployments.jsonl"

usage() {
  cat <<EOF
Usage:
  $0 publish-vault --bundle-dir <path/to/vX.Y.Z> --version <X.Y.Z> [--gitlab-api <url>]
  $0 promote       --version <X.Y.Z> --expected-gguf-sha256 <64-hex> [--quant <Q4_K_M|Q5_K_M>] [--update-kb-from-release] [--source-dir <dir> | --registry-url <url>]
  $0 rollback
  $0 update-kb     --kb-version <X.Y.Z> --tarball <path/to/public_kb-X.Y.Z.tar.gz> --expected-sha256 <64-hex>
  $0 rollback-kb
  $0 status
EOF
  exit 1
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'; else shasum -a 256 "$1" | awk '{print $1}'; fi
}

# Strict per-file verification against SHA256SUMS (portable Linux + macOS; fails if ANY required file is missing from SHA256SUMS).
verify_staged_checksums() {
  local dir="$1"; shift
  python3 - "$dir" "$@" <<'PY'
import hashlib, pathlib, sys
d = pathlib.Path(sys.argv[1])
sums = {}
for line in (d / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    parts = line.strip().split()
    if len(parts) >= 2:
        sums[parts[-1].lstrip("*")] = parts[0]
for fname in sys.argv[2:]:
    if fname not in sums:
        sys.exit(f"[SECURITY ABORT] {fname} is missing from SHA256SUMS")
    h = hashlib.sha256()
    with (d / fname).open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    if h.hexdigest() != sums[fname]:
        sys.exit(f"[SECURITY ABORT] SHA-256 mismatch for {fname}: expected {sums[fname]}, got {h.hexdigest()}")
    print(f"[OK] {fname} verified against SHA256SUMS")
PY
}

# Atomic symlink replacement (ln -sfn is unlink+create, i.e. NOT atomic): create temp link, rename over.
atomic_link() {
  local target="$1" link="$2" tmp
  tmp="${link}.tmp.$$"
  ln -s "${target}" "${tmp}"
  # rename(2) over an existing symlink is atomic and does not follow it (portable: Linux + macOS)
  python3 -c 'import os,sys; os.replace(sys.argv[1], sys.argv[2])' "${tmp}" "${link}"
}

ledger() {
  local action="$1" note="${2:-}"
  local cur kb
  cur="$(readlink "${RUNTIME_BASE}/current" 2>/dev/null || echo none)"
  kb="$(readlink "${RUNTIME_BASE}/kb_current" 2>/dev/null || echo none)"
  mkdir -p "${RUNTIME_BASE}"
  python3 - "${LEDGER}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(hostname)" "${SUDO_USER:-${USER:-root}}" "${action}" "${cur}" "${kb}" "${note}" <<'PY'
import json, pathlib, sys
rec = dict(zip(("ts_utc", "host", "user", "action", "model", "kb", "note"), sys.argv[2:]))
with pathlib.Path(sys.argv[1]).open("a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
PY
}

wait_for_health() {
  local retries=60
  for ((i=1; i<=retries; i++)); do
    if curl -fsS --max-time 2 "${HEALTH_URL}" 2>/dev/null | grep -q '"status":"ok"'; then
      echo "[OK] ${MODEL_NAME} llama-server healthy at ${HEALTH_URL}"
      return 0
    fi
    sleep 2
  done
  return 1
}

# Pre-warm the KV system-prefix cache across all parallel slots so visitors never pay a 12-24s cold prefill.
warm_slots() {
  local kb_prompt="${RUNTIME_BASE}/kb_current/system_prompt.txt"
  [[ -f "${kb_prompt}" ]] || return 0
  curl -fsS --max-time 2 "${HEALTH_URL}" 2>/dev/null | grep -q '"status":"ok"' || return 0
  python3 - "${SERVER_BASE}" "${kb_prompt}" "${PARALLEL_SLOTS}" <<'PY' || echo "[WARN] Slot warmup skipped or timed out (non-fatal)" >&2
import json, pathlib, sys, threading, urllib.request
base, prompt_path, slots = sys.argv[1].rstrip("/"), pathlib.Path(sys.argv[2]), int(sys.argv[3])
sys_prompt = prompt_path.read_text(encoding="utf-8")
def hit(idx: int) -> None:
    body = json.dumps({
        "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Warmup ping {idx}"}],
        "max_tokens": 1, "temperature": 0.0, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()
ts = [threading.Thread(target=hit, args=(i,)) for i in range(slots)]
for t in ts: t.start()
for t in ts: t.join()
print(f"[OK] Pre-warmed KV prefix cache across {slots} slot(s)")
PY
}

verify_kb_dir() {
  # system_prompt.txt must match the sha recorded in kb_meta.json
  local dir="$1" want got
  want="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["system_prompt_sha256"])' "${dir}/kb_meta.json")"
  got="$(sha256_of "${dir}/system_prompt.txt")"
  [[ "${want}" == "${got}" ]] || { echo "[SECURITY ABORT] KB prompt integrity mismatch in ${dir}" >&2; return 1; }
}

cmd="${1:-}"
shift || true

case "${cmd}" in
  publish-vault)
    BUNDLE_DIR=""; VERSION=""; GITLAB_PKG_URL=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --bundle-dir) BUNDLE_DIR="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --gitlab-api) GITLAB_PKG_URL="$2"; shift 2 ;;
        *) usage ;;
      esac
    done
    [[ -n "${BUNDLE_DIR}" && -n "${VERSION}" ]] || usage
    (cd "${BUNDLE_DIR}" && { sha256sum -c SHA256SUMS 2>/dev/null || shasum -a 256 -c SHA256SUMS; })

    if [[ -d "${SSD_VAULT_ROOT}" ]]; then
      DEST_SSD="${SYNOLOGY_SSD_BASE}/v${VERSION}"
      [[ -e "${DEST_SSD}" ]] && { echo "[ABORT] Immutable release ${DEST_SSD} already exists! Bump SemVer." >&2; exit 2; }
      mkdir -p "${DEST_SSD}" && cp -a "${BUNDLE_DIR}/." "${DEST_SSD}/" && chmod -R a-w "${DEST_SSD}"
      echo "[OK] Mirrored immutable bundle to SSD vault: ${DEST_SSD}"
    fi
    if [[ -d "${ARCHIVE_ROOT}" ]]; then
      DEST_ARC="${NFS_ARCHIVE_BASE}/v${VERSION}"
      [[ -e "${DEST_ARC}" ]] && { echo "[ABORT] Archive ${DEST_ARC} already exists! Bump SemVer." >&2; exit 2; }
      mkdir -p "${DEST_ARC}" && cp -a "${BUNDLE_DIR}/." "${DEST_ARC}/" && chmod -R a-w "${DEST_ARC}"
      echo "[OK] Archived release bundle to cold archive: ${DEST_ARC}"
    fi
    if [[ -n "${GITLAB_PKG_URL}" ]]; then
      : "${GITLAB_TOKEN:?Set GITLAB_TOKEN (Deploy Token or PAT) to upload to GitLab Package Registry}"
      # NOTE: enable 'Do not allow duplicate generic packages' in the GitLab project so versions stay immutable.
      for f in "${BUNDLE_DIR}"/*; do
        [[ -f "$f" ]] || continue
        fname="$(basename "$f")"
        echo "[UPLOAD] ${fname} -> ${GITLAB_PKG_URL}/${VERSION}/${fname}"
        curl --fail --header "PRIVATE-TOKEN: ${GITLAB_TOKEN}" --upload-file "$f" "${GITLAB_PKG_URL}/${VERSION}/${fname}"
      done
      echo "[OK] Published v${VERSION} to GitLab Generic Package Registry."
    fi
    ;;

  promote)
    VERSION=""; EXPECTED_SHA=""; QUANT_TYPE="Q4_K_M"; SOURCE_DIR=""; REGISTRY_URL=""; UPDATE_KB_REL=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --version) VERSION="$2"; shift 2 ;;
        --expected-gguf-sha256) EXPECTED_SHA="$2"; shift 2 ;;
        --quant) QUANT_TYPE="$2"; shift 2 ;;
        --update-kb-from-release) UPDATE_KB_REL=1; shift ;;
        --source-dir) SOURCE_DIR="$2"; shift 2 ;;
        --registry-url) REGISTRY_URL="$2"; shift 2 ;;
        *) usage ;;
      esac
    done
    [[ -n "${VERSION}" && -n "${EXPECTED_SHA}" ]] || usage

    TARGET_DIR="${RUNTIME_BASE}/releases/v${VERSION}"
    STAGE_TMP="${RUNTIME_BASE}/releases/.staging-v${VERSION}-$$"
    GGUF_NAME="${MODEL_NAME}-${VERSION}-${QUANT_TYPE}.gguf"
    KB_TAR="public_kb-${VERSION}.tar.gz"
    mkdir -p "${RUNTIME_BASE}/releases" "${RUNTIME_BASE}/kbs"

    if [[ ! -d "${TARGET_DIR}" ]]; then
      mkdir -p "${STAGE_TMP}"
      trap 'rm -rf "${STAGE_TMP}"' ERR
      for f in "${GGUF_NAME}" "${KB_TAR}" SHA256SUMS model_manifest.json; do
        if [[ -n "${SOURCE_DIR}" ]]; then
          cp "${SOURCE_DIR}/${f}" "${STAGE_TMP}/${f}"
        elif [[ -n "${REGISTRY_URL}" ]]; then
          AUTH_HDR=()
          [[ -n "${GITLAB_DEPLOY_TOKEN:-}" ]] && AUTH_HDR=(--header "Deploy-Token: ${GITLAB_DEPLOY_TOKEN}")
          curl -fSL "${AUTH_HDR[@]}" "${REGISTRY_URL}/${VERSION}/${f}" -o "${STAGE_TMP}/${f}"
        else
          echo "[ERROR] Provide --source-dir or --registry-url when release is not yet staged." >&2
          exit 1
        fi
      done
      # Explicitly verify EVERY staged artifact against SHA256SUMS, then the pinned GGUF hash.
      verify_staged_checksums "${STAGE_TMP}" "${GGUF_NAME}" "${KB_TAR}" model_manifest.json
      ACTUAL_SHA="$(sha256_of "${STAGE_TMP}/${GGUF_NAME}")"
      if [[ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]]; then
        echo "[SECURITY ABORT] GGUF SHA-256 mismatch! Expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}" >&2
        exit 3
      fi
      ln -s "${GGUF_NAME}" "${STAGE_TMP}/aims-public-4b.gguf"
      mkdir -p "${STAGE_TMP}/public_kb"
      tar -xzf "${STAGE_TMP}/${KB_TAR}" -C "${STAGE_TMP}/public_kb"
      verify_kb_dir "${STAGE_TMP}/public_kb"
      chmod -R a-w "${STAGE_TMP}"
      mv "${STAGE_TMP}" "${TARGET_DIR}"
      trap - ERR
    fi

    OLD_TARGET=""
    if [[ -L "${RUNTIME_BASE}/current" ]]; then
      OLD_TARGET="$(readlink "${RUNTIME_BASE}/current")"
      [[ "${OLD_TARGET}" != "releases/v${VERSION}" ]] && atomic_link "${OLD_TARGET}" "${RUNTIME_BASE}/previous"
    fi
    atomic_link "releases/v${VERSION}" "${RUNTIME_BASE}/current"
    if [[ ! -L "${RUNTIME_BASE}/kb_current" || "${UPDATE_KB_REL}" -eq 1 ]]; then
      if [[ -L "${RUNTIME_BASE}/kb_current" ]]; then
        CUR_KB="$(readlink "${RUNTIME_BASE}/kb_current")"
        [[ "${CUR_KB}" != "releases/v${VERSION}/public_kb" ]] && atomic_link "${CUR_KB}" "${RUNTIME_BASE}/kb_previous"
      fi
      atomic_link "releases/v${VERSION}/public_kb" "${RUNTIME_BASE}/kb_current"
    else
      echo "[INFO] kb_current kept at $(readlink "${RUNTIME_BASE}/kb_current") (pass --update-kb-from-release or run update-kb to change it)."
    fi
    systemctl restart "${SYSTEMD_UNIT}"

    if ! wait_for_health; then
      echo "[ROLLBACK] Health check failed on v${VERSION}; reverting to ${OLD_TARGET:-none}!" >&2
      if [[ -n "${OLD_TARGET}" ]]; then
        atomic_link "${OLD_TARGET}" "${RUNTIME_BASE}/current"
        systemctl restart "${SYSTEMD_UNIT}"
      fi
      ledger "promote_failed_auto_reverted" "v${VERSION}"
      exit 4
    fi
    warm_slots

    KEEP_CUR="$(basename "$(readlink -f "${RUNTIME_BASE}/current")")"
    KEEP_PREV="$(basename "$(readlink -f "${RUNTIME_BASE}/previous" 2>/dev/null || true)")"
    KEEP_KB_REL="$(readlink -f "${RUNTIME_BASE}/kb_current" | sed -n 's#.*/releases/\(v[^/]*\)/public_kb$#\1#p')"
    for dir in "${RUNTIME_BASE}"/releases/v*; do
      [[ -d "${dir}" ]] || continue
      base="$(basename "${dir}")"
      if [[ "${base}" != "${KEEP_CUR}" && "${base}" != "${KEEP_PREV}" && "${base}" != "${KEEP_KB_REL}" ]]; then
        echo "[PRUNE] Removing superseded local NVMe release ${base}"
        chmod -R u+w "${dir}" && rm -rf "${dir}"
      fi
    done
    ledger "promote" "v${VERSION}"
    echo "[PROMOTED] ${MODEL_NAME} -> v${VERSION} (rollback ready: ${KEEP_PREV:-none})"
    ;;

  rollback)
    [[ -L "${RUNTIME_BASE}/previous" ]] || { echo "[ERROR] No previous release symlink found in ${RUNTIME_BASE}!" >&2; exit 1; }
    PREV_REL="$(readlink "${RUNTIME_BASE}/previous")"
    atomic_link "${PREV_REL}" "${RUNTIME_BASE}/current"
    systemctl restart "${SYSTEMD_UNIT}"
    wait_for_health
    warm_slots
    ledger "rollback" "${PREV_REL}"
    echo "[ROLLED BACK] ${MODEL_NAME} restored to ${PREV_REL}."
    ;;

  update-kb)
    KB_VER=""; TARBALL=""; EXPECTED_SHA=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --kb-version) KB_VER="$2"; shift 2 ;;
        --tarball) TARBALL="$2"; shift 2 ;;
        --expected-sha256) EXPECTED_SHA="$2"; shift 2 ;;
        *) usage ;;
      esac
    done
    [[ -n "${KB_VER}" && -n "${TARBALL}" && -n "${EXPECTED_SHA}" ]] || usage
    ACTUAL_SHA="$(sha256_of "${TARBALL}")"
    [[ "${ACTUAL_SHA}" == "${EXPECTED_SHA}" ]] || { echo "[SECURITY ABORT] KB tarball SHA-256 mismatch! Expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}" >&2; exit 3; }

    KB_TARGET="${RUNTIME_BASE}/kbs/v${KB_VER}"
    mkdir -p "${RUNTIME_BASE}/kbs"
    if [[ -e "${KB_TARGET}" ]]; then
      # Immutable versions: re-installing is only allowed for byte-identical bundles.
      [[ "$(cat "${KB_TARGET}/.bundle_sha256" 2>/dev/null || true)" == "${ACTUAL_SHA}" ]] \
        || { echo "[ABORT] kbs/v${KB_VER} exists with different content. Bump the KB version." >&2; exit 2; }
      echo "[INFO] kbs/v${KB_VER} already installed (identical sha); re-pointing only."
    else
      KB_TMP="${RUNTIME_BASE}/kbs/.staging-v${KB_VER}-$$"
      mkdir -p "${KB_TMP}"
      trap 'rm -rf "${KB_TMP}"' ERR
      tar -xzf "${TARBALL}" -C "${KB_TMP}"
      verify_kb_dir "${KB_TMP}"
      echo "${ACTUAL_SHA}" > "${KB_TMP}/.bundle_sha256"
      chmod -R a-w "${KB_TMP}"
      mv "${KB_TMP}" "${KB_TARGET}"
      trap - ERR
    fi
    if [[ -L "${RUNTIME_BASE}/kb_current" ]]; then
      CUR_KB="$(readlink "${RUNTIME_BASE}/kb_current")"
      [[ "${CUR_KB}" != "kbs/v${KB_VER}" ]] && atomic_link "${CUR_KB}" "${RUNTIME_BASE}/kb_previous"
    fi
    atomic_link "kbs/v${KB_VER}" "${RUNTIME_BASE}/kb_current"
    warm_slots
    ledger "update_kb" "kbs/v${KB_VER} sha=${ACTUAL_SHA}"
    echo "[KB HOT-SWAPPED] kb_current -> kbs/v${KB_VER} (llama-server NOT restarted; slots pre-warmed)."
    ;;

  rollback-kb)
    [[ -L "${RUNTIME_BASE}/kb_previous" ]] || { echo "[ERROR] No kb_previous symlink in ${RUNTIME_BASE}!" >&2; exit 1; }
    PREV_KB="$(readlink "${RUNTIME_BASE}/kb_previous")"
    CUR_KB="$(readlink "${RUNTIME_BASE}/kb_current" 2>/dev/null || true)"
    verify_kb_dir "${RUNTIME_BASE}/${PREV_KB}"
    atomic_link "${PREV_KB}" "${RUNTIME_BASE}/kb_current"
    [[ -n "${CUR_KB}" ]] && atomic_link "${CUR_KB}" "${RUNTIME_BASE}/kb_previous"   # allow roll-forward
    warm_slots
    ledger "rollback_kb" "${PREV_KB}"
    echo "[KB ROLLED BACK] kb_current -> ${PREV_KB}"
    ;;

  status)
    echo "current     -> $(readlink "${RUNTIME_BASE}/current" 2>/dev/null || echo none)"
    echo "previous    -> $(readlink "${RUNTIME_BASE}/previous" 2>/dev/null || echo none)"
    echo "kb_current  -> $(readlink "${RUNTIME_BASE}/kb_current" 2>/dev/null || echo none)"
    echo "kb_previous -> $(readlink "${RUNTIME_BASE}/kb_previous" 2>/dev/null || echo none)"
    [[ -f "${LEDGER}" ]] && tail -n 5 "${LEDGER}"
    ;;

  *)
    usage
    ;;
esac
