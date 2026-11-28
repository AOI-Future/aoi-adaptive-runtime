#!/usr/bin/env bash
# Read-only, idempotent Mac mini preflight check for AOI Adaptive Runtime (AAR).
# Does NOT install packages, modify system settings, or touch running services.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSD_MOUNT="/Volumes/SSD480"

echo "=== AAR Local Preflight (Read-Only) ==="
echo "Workspace : ${ROOT_DIR}"
echo "Timestamp : $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo ""

echo "--- Hardware & OS ---"
echo "OS        : $(uname -s) $(uname -r) ($(uname -m))"
if command -v sysctl >/dev/null 2>&1; then
  CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'unknown')"
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo '0')"
  MEM_GIB="$((MEM_BYTES / 1073741824))"
  echo "CPU       : ${CPU_BRAND}"
  echo "Total RAM : ${MEM_GIB} GiB"
fi
echo ""

echo "--- Disk Capacity ---"
df -h /
if [[ -d "${SSD_MOUNT}" ]]; then
  df -h "${SSD_MOUNT}"
else
  echo "[WARN] External SSD ${SSD_MOUNT} is not mounted."
fi
echo ""

echo "--- Memory & Swap (macOS) ---"
if command -v sysctl >/dev/null 2>&1; then
  sysctl vm.swapusage 2>/dev/null || echo "vm.swapusage unavailable"
fi
if command -v vm_stat >/dev/null 2>&1; then
  vm_stat | head -n 12
fi
echo ""

echo "--- Python / uv / SQLite FTS5 ---"
if command -v uv >/dev/null 2>&1; then
  echo "uv        : $(uv --version)"
else
  echo "[FAIL] uv not found in PATH"
  exit 1
fi

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PY_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PY_BIN="$(uv python find 3.12 2>/dev/null || true)"
fi

if [[ -z "${PY_BIN}" ]]; then
  echo "[FAIL] Python 3.12 not found via .venv or uv"
  exit 1
fi

echo "Python    : $("${PY_BIN}" --version) (${PY_BIN})"
"${PY_BIN}" -c "
import sqlite3
c = sqlite3.connect(':memory:')
c.execute('CREATE VIRTUAL TABLE _t USING fts5(body)')
c.close()
print(f'SQLite    : {sqlite3.sqlite_version} (FTS5: OK)')
"
echo ""

echo "--- Optional Local Runtimes & Telemetry Tools ---"
EVAL_ROOT="${AAR_EVAL_ROOT:-/Volumes/SSD480/aar-eval}"

find_tool() {
  local name="$1"
  shift
  local p=""
  if p="$(command -v "${name}" 2>/dev/null)"; then
    echo "${p}"
    return 0
  fi
  for candidate in "$@"; do
    if [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

KAPITSA_ISOLATED=()
for kp in "${EVAL_ROOT}"/kapitsa-bin/kapitsa-*/kapitsa "${EVAL_ROOT}"/kapitsa-bin/kapitsa; do
  [[ -x "${kp}" ]] && KAPITSA_ISOLATED+=("${kp}")
done

check_tool() {
  local label="$1"
  shift
  local found=""
  if found="$(find_tool "$@")"; then
    printf "  [present] %-14s -> %s\n" "${label}" "${found}"
  else
    printf "  [missing] %-14s\n" "${label}"
  fi
}

check_tool "kapitsa" "kapitsa" "${KAPITSA_ISOLATED[@]}"
check_tool "mlx_lm.server" "mlx_lm.server" "${EVAL_ROOT}/venvs/mlx-lm/bin/mlx_lm.server"
check_tool "llama-server" "llama-server" "/opt/homebrew/bin/llama-server" "/usr/local/bin/llama-server"
check_tool "macmon" "macmon" "/opt/homebrew/bin/macmon" "/usr/local/bin/macmon"
check_tool "powermetrics" "powermetrics" "/usr/bin/powermetrics"

echo ""
echo "=== Preflight complete (read-only) ==="
