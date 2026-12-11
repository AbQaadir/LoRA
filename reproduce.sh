#!/usr/bin/env bash
set -euo pipefail

FAST=0
if [[ "${1:-}" == "--fast" ]]; then
  FAST=1
fi

echo "=== 1. Syncing uv environment (Python 3.12+) ==="
uv sync

echo "=== 2. Running offline unit tests ==="
uv run pytest -v

if [[ "$FAST" == "1" ]]; then
  echo "=== 3. Running fast reproduction (skips full FT and multi-seed runs) ==="
  uv run lora-demo run-all --skip-full-ft --skip-seeds
else
  echo "=== 3. Running full LoRA paper reproduction (Phases 1-7 + comparisons) ==="
  uv run lora-demo run-all
fi

echo "=== 4. Exporting Space data bundle, figures, and SHA-256 checksums ==="
uv run python scripts/export_space_bundle.py

echo "=== 5. Rendering dark-native Space figures ==="
uv run python scripts/render_dark_figures.py

echo "=== Done! Inspect outputs/DEMO_REPORT.md and space/index.html ==="
