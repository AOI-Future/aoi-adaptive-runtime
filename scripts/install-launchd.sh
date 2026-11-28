#!/usr/bin/env bash
# Idempotent macOS launchd installer for AOI Adaptive Runtime (AAR) Gateway.
# Deploys com.aoifuture.aar-gateway (127.0.0.1:18090 + managed Kapitsa ANE ON 127.0.0.1:18080).
#
# Storage & macOS TCC isolation:
# - Heavy model weights & caches (HF_HOME, KAPITSA_HOME, UV_CACHE_DIR, kapitsa binary) stay
#   strictly on /Volumes/SSD480/aar-eval/.
# - launchd StandardOutPath/StandardErrorPath and the small SQLite context DB live under
#   ~/Library/Logs/ and ~/Library/Application Support/aoi-adaptive-runtime/ so macOS xpcproxy
#   does not fail with exit 78 (EX_CONFIG / kTCCServiceSystemPolicyRemovableVolumes).
# - Note: On macOS with external USB/Thunderbolt SSDs, the LaunchAgent's python3.12 and kapitsa
#   binaries require one-time Removable Volumes (or Full Disk Access) approval in System Settings.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LABEL="com.aoifuture.aar-gateway"
EVAL_ROOT="/Volumes/SSD480/aar-eval"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
PLIST_DEST="${LAUNCH_AGENTS_DIR}/${LABEL}.plist"
LOGS_DIR="${HOME}/Library/Logs"
STATE_DIR="${HOME}/Library/Application Support/aoi-adaptive-runtime"
OUT_LOG="${LOGS_DIR}/${LABEL}.out.log"
ERR_LOG="${LOGS_DIR}/${LABEL}.err.log"
HEALTH_URL="http://127.0.0.1:18090/health"
STATUS_URL="http://127.0.0.1:18090/aar/status"
WAIT_TIMEOUT_SEC=90
TIER2_REMOTE_URL="${AAR_TIER2_REMOTE_BASE_URL:-}"
TIER2_REMOTE_MODEL="${AAR_TIER2_REMOTE_MODEL:-}"
TIER2_REMOTE_API_KEY_FILE="${AAR_TIER2_REMOTE_API_KEY_FILE:-}"
TIER2_REMOTE_THINKING_MODE="${AAR_TIER2_REMOTE_THINKING_MODE:-}"
AUTO_ESCALATE_DEEP_REASONING="${AAR_AUTO_ESCALATE_DEEP_REASONING:-}"
DRY_RUN_RENDER=""

usage() {
  echo "Usage: $0 [--repo-dir <path>] [--tier2-remote-url <url>] [--tier2-remote-model <model>] [--tier2-remote-api-key-file <path>] [--tier2-remote-thinking-mode <none|chat_template_kwargs>] [--auto-escalate-deep-reasoning] [--dry-run-render <plist-path>]"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-dir)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --repo-dir requires a path argument" >&2
        exit 2
      fi
      REPO_DIR="$(cd "$2" && pwd)"
      shift 2
      ;;
    --tier2-remote-url)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --tier2-remote-url requires a URL argument" >&2
        exit 2
      fi
      TIER2_REMOTE_URL="$2"
      shift 2
      ;;
    --tier2-remote-model)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --tier2-remote-model requires a model name" >&2
        exit 2
      fi
      TIER2_REMOTE_MODEL="$2"
      shift 2
      ;;
    --tier2-remote-api-key-file)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --tier2-remote-api-key-file requires a file path" >&2
        exit 2
      fi
      TIER2_REMOTE_API_KEY_FILE="$2"
      shift 2
      ;;
    --tier2-remote-thinking-mode)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --tier2-remote-thinking-mode requires none or chat_template_kwargs" >&2
        exit 2
      fi
      TIER2_REMOTE_THINKING_MODE="$2"
      shift 2
      ;;
    --auto-escalate-deep-reasoning)
      AUTO_ESCALATE_DEEP_REASONING="true"
      shift 1
      ;;
    --dry-run-render)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --dry-run-render requires an output plist path" >&2
        exit 2
      fi
      DRY_RUN_RENDER="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TEMPLATE_PATH="${REPO_DIR}/deploy/launchd/${LABEL}.plist.template"
if [[ ! -f "${TEMPLATE_PATH}" ]]; then
  echo "[ERROR] Template not found: ${TEMPLATE_PATH}" >&2
  exit 1
fi

render_plist() {
  local dest="$1"
  local venv_py="$2"
  python3 -c '
import pathlib, plistlib, sys

tmpl_path, repo_dir, venv_py, home_dir, dest_path = sys.argv[1:6]
t2_url, t2_model, t2_key_file, t2_think, auto_esc = sys.argv[6:11]

raw = pathlib.Path(tmpl_path).read_text(encoding="utf-8")
rendered = (
    raw.replace("{{REPO_DIR}}", repo_dir)
    .replace("{{VENV_PYTHON}}", venv_py)
    .replace("{{HOME}}", home_dir)
)
plist = plistlib.loads(rendered.encode("utf-8"))
env = plist.setdefault("EnvironmentVariables", {})

if t2_url:
    env["AAR_TIER2_REMOTE_BASE_URL"] = t2_url
if t2_model:
    env["AAR_TIER2_REMOTE_MODEL"] = t2_model
if t2_key_file:
    env["AAR_TIER2_REMOTE_API_KEY_FILE"] = t2_key_file
if t2_think:
    env["AAR_TIER2_REMOTE_THINKING_MODE"] = t2_think
if auto_esc and auto_esc.strip().lower() in {"1", "true", "yes", "on"}:
    env["AAR_AUTO_ESCALATE_DEEP_REASONING"] = "true"

pathlib.Path(dest_path).write_bytes(plistlib.dumps(plist, sort_keys=False))
' "${TEMPLATE_PATH}" "${REPO_DIR}" "${venv_py}" "${HOME}" "${dest}" \
    "${TIER2_REMOTE_URL}" "${TIER2_REMOTE_MODEL}" "${TIER2_REMOTE_API_KEY_FILE}" \
    "${TIER2_REMOTE_THINKING_MODE}" "${AUTO_ESCALATE_DEEP_REASONING}"
}

if [[ -n "${DRY_RUN_RENDER}" ]]; then
  render_plist "${DRY_RUN_RENDER}" "${REPO_DIR}/.venv/bin/python"
  plutil -lint "${DRY_RUN_RENDER}"
  exit 0
fi

if [[ ! -d "/Volumes/SSD480" ]]; then
  echo "[ERROR] /Volumes/SSD480 is not mounted. Refusing to store heavy weights/caches on '/'." >&2
  exit 1
fi

mkdir -p \
  "${EVAL_ROOT}/logs" \
  "${EVAL_ROOT}/state" \
  "${EVAL_ROOT}/hf-cache" \
  "${EVAL_ROOT}/kapitsa-home" \
  "${EVAL_ROOT}/uv-cache" \
  "${LAUNCH_AGENTS_DIR}" \
  "${LOGS_DIR}" \
  "${STATE_DIR}"

echo "=== [1/4] Syncing AAR virtualenv in ${REPO_DIR} ==="
(
  cd "${REPO_DIR}"
  UV_CACHE_DIR="${EVAL_ROOT}/uv-cache" uv sync --quiet
)

VENV_PYTHON="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo "[ERROR] Expected AAR virtualenv python not found: ${VENV_PYTHON}" >&2
  exit 1
fi

REAL_PYTHON="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${VENV_PYTHON}")"
KAPITSA_BIN="$(ls -1d "${EVAL_ROOT}"/kapitsa-bin/kapitsa-*/kapitsa "${EVAL_ROOT}"/kapitsa-bin/kapitsa 2>/dev/null | tail -n 1 || true)"

echo "  macOS TCC note (external SSD /Volumes/SSD480):"
echo "    Ensure Removable Volumes / Full Disk Access is approved once for:"
echo "      - ${REAL_PYTHON}"
if [[ -n "${KAPITSA_BIN}" ]]; then
  echo "      - ${KAPITSA_BIN}"
fi

echo "=== [2/4] Rendering ${PLIST_DEST} ==="
render_plist "${PLIST_DEST}" "${VENV_PYTHON}"

plutil -lint "${PLIST_DEST}"

UID_NUM="$(id -u)"
DOMAIN="gui/${UID_NUM}"
SERVICE="${DOMAIN}/${LABEL}"

echo "=== [3/4] Reloading LaunchAgent ${SERVICE} ==="
if launchctl print "${SERVICE}" >/dev/null 2>&1; then
  launchctl bootout "${SERVICE}" || true
  for _ in $(seq 1 30); do
    if ! launchctl print "${SERVICE}" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
fi

# Wait briefly for previous gateway/Kapitsa loopback ports to close cleanly
for _ in $(seq 1 20); do
  if ! lsof -nP -iTCP:18090 -sTCP:LISTEN >/dev/null 2>&1 && ! lsof -nP -iTCP:18080 -sTCP:LISTEN >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

launchctl bootstrap "${DOMAIN}" "${PLIST_DEST}"
launchctl kickstart -k "${SERVICE}"

echo "=== [4/4] Waiting for ${HEALTH_URL} (timeout ${WAIT_TIMEOUT_SEC}s) ==="
DEADLINE=$((SECONDS + WAIT_TIMEOUT_SEC))
HEALTHY=0
while (( SECONDS < DEADLINE )); do
  if curl -fsS --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1; then
    HEALTHY=1
    break
  fi
  sleep 1
done

if [[ "${HEALTHY}" -ne 1 ]]; then
  echo "[ERROR] AAR Gateway did not become healthy within ${WAIT_TIMEOUT_SEC}s." >&2
  echo "If running on macOS with external SSD /Volumes/SSD480, check whether macOS TCC" >&2
  echo "(kTCCServiceSystemPolicyRemovableVolumes) is waiting for interactive Allow approval for:" >&2
  echo "  - ${REAL_PYTHON}" >&2
  if [[ -n "${KAPITSA_BIN}" ]]; then
    echo "  - ${KAPITSA_BIN}" >&2
  fi
  echo "See System Settings -> Privacy & Security -> Files & Folders / Full Disk Access." >&2
  echo "--- Recent stderr (${ERR_LOG}) ---" >&2
  tail -n 30 "${ERR_LOG}" 2>/dev/null >&2 || true
  echo "--- Recent stdout (${OUT_LOG}) ---" >&2
  tail -n 30 "${OUT_LOG}" 2>/dev/null >&2 || true
  exit 1
fi

echo "AAR Gateway is healthy:"
curl -fsS --max-time 5 "${HEALTH_URL}"
echo ""
echo "Status summary:"
curl -fsS --max-time 5 "${STATUS_URL}" | python3 -c '
import json, sys
d = json.load(sys.stdin)
rm = d.get("runtime_manager") or {}
print(
    "  active_tier=%s context=%s idle_unload=%sm timeout=%ss kapitsa_pid=%s"
    % (
        d.get("active_tier"),
        d.get("tier1_context_tokens"),
        d.get("tier1_idle_unload_min"),
        d.get("request_timeout_sec"),
        rm.get("pid"),
    )
)
'
