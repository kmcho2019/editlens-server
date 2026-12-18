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
    # hf auth whoami exits 0 even when logged out, so look for a token instead.
    uv run python -c 'import huggingface_hub, sys; sys.exit(huggingface_hub.get_token() is None)' ||
        uv run hf auth login
    uv run editlens download
fi
echo "Setup done."
