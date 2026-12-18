#!/usr/bin/env bash
# Install the locked environment. With --server, also log in to Hugging Face
# and download both pinned checkpoints (6 GB, once per account).
# Usage: scripts/setup.sh [--server]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

if ! command -v uv >/dev/null; then
    echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi
uv sync --locked
if [[ ${1:-} == --server ]]; then
    uv run hf auth whoami >/dev/null 2>&1 || uv run hf auth login
    uv run editlens download
fi
echo "Setup done."
