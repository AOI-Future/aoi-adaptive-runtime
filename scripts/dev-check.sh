#!/usr/bin/env bash
# Local verification suite for AOI Adaptive Runtime (AAR).
# Runs lint, tests, preflight diagnostics, and mock smoke benchmark.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== [1/4] Ruff lint ==="
uv run ruff check .

echo ""
echo "=== [2/4] Pytest ==="
uv run pytest

echo ""
echo "=== [3/4] AAR Preflight ==="
uv run aar preflight

echo ""
echo "=== [4/4] AAR Smoke Benchmark (MockAdapter) ==="
uv run aar smoke

echo ""
echo "=== All dev checks passed ==="
