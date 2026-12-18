# EditLens server

Estimate how much AI edited a text. One GPU node runs the model, and any node
that shares this checkout on `/home` can use it. The model is
[pangram/editlens_Llama-3.2-3B](https://huggingface.co/pangram/editlens_Llama-3.2-3B)
(non-commercial use only).

## Score a text

From any node, with the server running on `gpu-1` (192.0.2.1). Use the address,
because some nodes and containers do not know the name `gpu-1`.

```tcsh
cd ~/editlens-server
uv run editlens score --url http://192.0.2.1:8100 first.txt second.txt
```

You can also pipe one text to stdin. Add `--json` for raw results.

**Read `http://192.0.2.1:8100/` before you use a score** (browser or `curl`). It
explains the 0 (human) to 1 (fully AI) scale and its limits. A score is not
proof of authorship, and Pangram published no decision threshold.

## Start the server

Pick an idle GPU from `nvidia-smi`, then pass its index and a port:

```tcsh
scripts/serve_tmux.sh 4 8100
```

This runs the server in tmux, restarts it after a crash, and returns when it
is ready. It survives logout but not a reboot. To see its output or stop it:

```tcsh
tmux attach -t editlens-8100
tmux send-keys -t editlens-8100 C-c
```

## First-time setup

Once per account, not per node:

1. Accept the terms for [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B)
   and [EditLens](https://huggingface.co/pangram/editlens_Llama-3.2-3B), and wait
   for approval.
2. Install, log in with a read token, and download 6 GB:

```tcsh
uv sync --locked
uv run hf auth login
uv run editlens download
```

This needs Linux x86-64, glibc 2.28 and an NVIDIA driver for CUDA 12.4.

## HTTP API

`GET /` is the score guide and `GET /health` is a status check. `POST /score`
takes a JSON list of 1–32 texts, each up to 32,768 characters and 1 MiB in
total. It needs the key from `.editlens-key`, which the first server start
creates. Keep that file private.

```tcsh
sed 's/^/Authorization: Bearer /' .editlens-key | curl -sS -H @- -H 'Content-Type: application/json' -d '["Your text"]' http://192.0.2.1:8100/score
```

The response has `about`, a one-line reminder of what a score means, and
`results` in input order. Each result has:

| Field | Meaning |
| --- | --- |
| `score` | `(p1 + 2*p2 + 3*p3) / 3`, from 0 to 1 |
| `meaning` | Most likely amount of AI editing, in words. If `probabilities` are spread out, rely on `score` |
| `cautions` | Reasons to trust this score less, such as a short text |
| `bucket` | `meaning` as a number: 0 little or no AI editing to 3 fully AI |
| `probabilities` | Probability of each bucket |
| `word_count` | Words in the submitted text |
| `truncated` | True if only the first 1,024 tokens were read |

The server logs the client address, text count, word count and time of each
scored request. It never logs the text or the key.

## Use it from a dev container

A container on the default Docker network has neither this checkout nor the
key. These steps also pass the `gpu-1` firewall, because they use SSH. The
examples use `gpu-6` and the container user `vscode`.

1. On `gpu-6`, outside the container, keep a tunnel open in tmux.
   `172.17.0.1` is the host as seen from its containers.

```tcsh
tmux new -s editlens-tunnel
ssh -N -L 172.17.0.1:8100:localhost:8100 192.0.2.1
```

2. On `gpu-6`, outside the container, copy the key in. Replace `CONTAINER` with
   the name from `docker ps`. Repeat this after you rebuild the container.

```tcsh
docker exec -i -u vscode CONTAINER sh -c 'umask 077; cat > ~/.editlens-key' < ~/editlens-server/.editlens-key
```

3. Inside the container, in bash, check the connection and score a file:

```bash
curl http://172.17.0.1:8100/health
F=/workspace/README.md
python3 -c 'import json,sys; print(json.dumps([open(sys.argv[1]).read()]))' $F | curl -sS -H @<(echo "Authorization: Bearer $(cat ~/.editlens-key)") -H 'Content-Type: application/json' --data-binary @- http://172.17.0.1:8100/score | python3 -m json.tool
```

"Connection refused" means that the tunnel is closed.

## Precision

Keep the default `nf4`. It matches training. `bf16` (third argument of
`serve_tmux.sh`) halves the latency but moves scores further. Measured on an
RTX 3090 with 400 upstream test texts, against Pangram's published scores:

| | `nf4` | `bf16` |
| --- | --- | --- |
| Maximum score difference | 0.016 | 0.117 |
| Bulk throughput | 15.5 texts/s | 18.0 texts/s |
| Single-text latency | 122 ms | 60 ms |
| Peak memory while scoring | 2.6 GiB | 6.3 GiB |

`uv run editlens bench --gpu 4` runs a short synthetic comparison.

## Troubleshooting

- **"No route to host" or "Cannot score" from another node.** The firewall on
  `gpu-1` blocks the port. Ask an admin to run these commands on `gpu-1`. The
  second one keeps the rule after a reboot.

  ```tcsh
  sudo firewall-cmd --add-rich-rule='rule family="ipv4" source address="192.0.2.0/24" port port="8100" protocol="tcp" accept'
  sudo firewall-cmd --permanent --add-rich-rule='rule family="ipv4" source address="192.0.2.0/24" port port="8100" protocol="tcp" accept'
  ```

  Without an admin, keep `ssh -N -L 8100:localhost:8100 192.0.2.1` open on your
  node and use `--url http://localhost:8100`.
- **Download denied.** Check that both approvals belong to the account shown by
  `uv run hf auth whoami`.
- **HTTP 401.** Use the same checkout and account as the server.
- **HTTP 500.** Attach to tmux. The server prints the error type.
- **"Newly initialized: score.weight" at startup.** This is expected. The server
  then loads the trained head and checks it.

## License and attribution

Preprocessing, the normalized head and scoring are adapted from
[EditLens at 05a588f](https://github.com/pangramlabs/EditLens/tree/05a588f15d792330ccaf91be8ee4fdb54ce26835)
by Katherine Thai, Bradley Emi, Elyas Masrour and Mohit Iyyer
([paper](https://arxiv.org/abs/2510.03154)). Those two files,
`preprocess.py` and `model.py`, stay under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). All other
files are under the MIT License. See [LICENSE](LICENSE). The model weights keep
their own non-commercial and Meta Llama terms.
