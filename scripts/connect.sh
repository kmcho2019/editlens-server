#!/usr/bin/env bash
# Check that this node reaches the server. If a firewall blocks it, or the
# server listens only on 127.0.0.1, forward the port over SSH in tmux and
# reconnect when the tunnel drops.
# Usage: scripts/connect.sh HOST [PORT [BIND]]
# Use BIND 172.17.0.1 to make the tunnel reachable from Docker containers.
set -euo pipefail
usage="Usage: scripts/connect.sh HOST [PORT [BIND]]"
host=${1:?$usage}
port=${2:-8100}
bind=${3:-127.0.0.1}
# These values are pasted into a tmux shell command, so accept only safe forms.
[[ $host =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ && $port =~ ^[0-9]+$ && $bind =~ ^[0-9.]+$ ]] || {
    echo "Expected a host name or address, a port and an IPv4 bind address." >&2
    exit 1
}
session=editlens-tunnel-$port

if curl -sf -o /dev/null --max-time 5 "http://$host:$port/health"; then
    echo "Direct access works. Use: setenv EDITLENS_URL http://$host:$port"
    exit 0
fi

echo "No direct access. Using an SSH tunnel in tmux session $session."
tmux has-session -t "$session" 2>/dev/null || tmux new-session -d -s "$session" bash -c "
    while true; do
        ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
            -L $bind:$port:localhost:$port $host
        echo \"\$(date '+%F %T') Tunnel closed. Reconnecting in 10 s.\"
        sleep 10
    done"
for _ in {1..15}; do
    if curl -sf -o /dev/null --max-time 5 "http://$bind:$port/health"; then
        echo "Tunnel ready. Use: setenv EDITLENS_URL http://$bind:$port"
        exit 0
    fi
    sleep 2
done
echo "Tunnel not ready. Check: tmux attach -t $session" >&2
exit 1
