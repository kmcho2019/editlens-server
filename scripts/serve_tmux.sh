#!/usr/bin/env bash
# Keep one server alive in tmux on this node. Restart it if it exits with an error.
# Usage: scripts/serve_tmux.sh GPU PORT [nf4|bf16]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

gpu=${1:?Usage: scripts/serve_tmux.sh GPU PORT [nf4|bf16]}
port=${2:?Usage: scripts/serve_tmux.sh GPU PORT [nf4|bf16]}
precision=${3:-nf4}
[[ $gpu =~ ^[0-9]+$ && $port =~ ^[0-9]+$ && $precision =~ ^(nf4|bf16)$ ]] || {
    echo "Expected a GPU index, a port and nf4 or bf16." >&2
    exit 1
}
session=editlens-$port
health=http://127.0.0.1:$port/health

if curl -s -o /dev/null --max-time 5 "$health"; then
    echo "Port $port already answers on $(hostname). Stop that server first." >&2
    exit 1
fi

# Ctrl-C exits the server with status 0 and ends the loop.
tmux new-session -d -s "$session" bash -c "
    until .venv/bin/editlens serve --gpu $gpu --port $port --precision $precision; do
        echo \"\$(date '+%F %T') Server exited. Restarting in 10 s.\"
        sleep 10
    done"

echo "Loading the model in tmux session $session."
for _ in {1..90}; do
    if curl -sf -o /dev/null --max-time 5 "$health"; then
        echo "Ready at http://$(hostname):$port"
        exit 0
    fi
    sleep 2
done
echo "Not ready after 3 minutes. Check: tmux attach -t $session" >&2
exit 1
