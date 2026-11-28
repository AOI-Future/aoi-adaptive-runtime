#!/usr/bin/env bash
# Idempotent macOS launchd uninstaller for AOI Adaptive Runtime (AAR) Gateway.
# Cleanly unloads com.aoifuture.aar-gateway, removes the plist, and confirms ports 18090 & 18080 are free.

set -euo pipefail

LABEL="com.aoifuture.aar-gateway"
PLIST_DEST="${HOME}/Library/LaunchAgents/${LABEL}.plist"
UID_NUM="$(id -u)"
DOMAIN="gui/${UID_NUM}"
SERVICE="${DOMAIN}/${LABEL}"

echo "=== [1/3] Unloading ${SERVICE} (if loaded) ==="
if launchctl print "${SERVICE}" >/dev/null 2>&1; then
  launchctl bootout "${SERVICE}" || true
  for _ in $(seq 1 30); do
    if ! launchctl print "${SERVICE}" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
else
  echo "  Service ${SERVICE} is not currently loaded."
fi

echo "=== [2/3] Removing ${PLIST_DEST} (if present) ==="
if [[ -f "${PLIST_DEST}" ]]; then
  rm -f "${PLIST_DEST}"
  echo "  Removed ${PLIST_DEST}."
else
  echo "  Plist already absent."
fi

echo "=== [3/3] Verifying loopback ports 18090 and 18080 are free ==="
PORT_FREE=0
for _ in $(seq 1 30); do
  P18090="$(lsof -nP -iTCP:18090 -sTCP:LISTEN 2>/dev/null || true)"
  P18080="$(lsof -nP -iTCP:18080 -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -z "${P18090}" && -z "${P18080}" ]]; then
    PORT_FREE=1
    break
  fi
  sleep 0.5
done

if [[ "${PORT_FREE}" -ne 1 ]]; then
  echo "[ERROR] Port 18090 or 18080 is still occupied after bootout:" >&2
  lsof -nP -iTCP:18090,18080 -sTCP:LISTEN 2>/dev/null >&2 || true
  exit 1
fi

echo "Verified: com.aoifuture.aar-gateway removed and ports 18090 & 18080 are free."
