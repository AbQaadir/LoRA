#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Syncing uv environment (Python 3.12+) ==="
uv sync

echo "=== 2. Running offline unit tests ==="
uv run pytest -v

echo "=== 3. Running full LoRA paper replication (Phases 1-7) ==="
uv run lora-demo run-all

echo "=== 4. Exporting Space data bundle, figures, and SHA-256 checksums ==="
uv run python scripts/export_space_bundle.py

echo "=== Done! Inspect outputs/DEMO_REPORT.md and space/index.html ==="
