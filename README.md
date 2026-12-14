# EditLens for Llama 3.2 3B

Run one EditLens classifier on a GPU and score documents from another node.
Use the same account and checkout on shared `/home`. The lock targets Linux
x86-64, Python 3.12, glibc 2.28 and CUDA 12.4.

## Quick start

1. Accept the terms and wait for approval for **both**
   [Meta Llama](https://huggingface.co/meta-llama/Llama-3.2-3B) and
   [Pangram EditLens](https://huggingface.co/pangram/editlens_Llama-3.2-3B).
2. On `gpu-1`, run the following in the checkout. Log in interactively with
   read access, or skip login if `HF_TOKEN` is already set securely.

```tcsh
cd ~/editlens-server
uv sync --locked
uv run hf auth login
uv run editlens download
nvidia-smi
scripts/serve_tmux.sh 4 8100
```

Pick an idle GPU from `nvidia-smi` and pass its index. The examples use 4.
The script runs `editlens serve` in tmux session `editlens-8100`,
restarts it 10 s after a crash, and returns when the server is ready. The
session survives logout but not a node reboot. Run the script again after a
reboot.

Attach to see the server output. Ctrl-B then D detaches, and Ctrl-C stops
the server. The second command stops it without attaching.

```tcsh
tmux attach -t editlens-8100
tmux send-keys -t editlens-8100 C-c
```

The server binds all IPv4 interfaces on the current node. It creates
`.editlens-key` once with mode 0600. Keep this file private. Clients read it
automatically. To run in the foreground instead, use
`uv run editlens serve --gpu 4 --port 8100`.

3. On `gpu-7`, supply one UTF-8 document per file or pipe a document to stdin.

```tcsh
cd ~/editlens-server
curl -fsS http://gpu-1:8100/health
uv run editlens score --url http://gpu-1:8100 first.txt second.txt
uv run editlens score --url http://gpu-1:8100 < first.txt
```

Use direct HTTP only on a trusted network. It sends the key and text in
cleartext. Use the SSH tunnel below for encryption.

## API and scores

`GET /health` is public. `POST /score` requires a bearer key and a JSON array
of 1–32 nonblank strings. Each string can have up to 32,768 characters.
The UTF-8 request body can have up to 1 MiB. For example, put
`["First document", "Second document"]` in `request.json`. This tcsh pipeline
keeps the key out of command arguments and shell history.

```tcsh
sed 's/^/Authorization: Bearer /' .editlens-key | curl -q -fsS -H @- -H 'Content-Type: application/json' --data-binary @request.json http://gpu-1:8100/score
```

The response is an array in input order. Each result has these fields.

| Field | Meaning |
| --- | --- |
| `probabilities` | Probabilities of buckets 0 through 3, in order |
| `bucket` | Index of the largest probability |
| `score` | `(p1 + 2*p2 + 3*p3) / 3`, from 0 (human) to 1 (fully AI) |
| `word_count` | Upstream word count on the original text, before cleaning |
| `truncated` | True if the cleaned input exceeded 1,024 tokens including special tokens |

The score estimates the extent of AI editing. It is neither a percentage of
words nor proof of authorship. This checkpoint has no published decision
threshold. Training used at least 75 words per text. Treat shorter samples
with caution. The classifier sees only the first 1,024 tokens.

## GPU and precision

Use the index of an idle GPU from `nvidia-smi`. Run one server per GPU.
`--precision nf4` is the default and matches training with 4-bit weights and
BF16 compute. Pass `bf16` as the third argument of `serve_tmux.sh` to change it. `--precision bf16` merges LoRA into the BF16 base.
Keep `nf4` unless speed matters more than matching published scores.

Measured on one RTX 3090 with 400 random texts from upstream `data/test.csv`
(181,211 tokens), against the scores Pangram published for this checkpoint:

| | `nf4` | `bf16` |
| --- | --- | --- |
| Mean / maximum score difference | 0.0008 / 0.016 | 0.010 / 0.117 |
| Correlation | 0.99999 | 0.99893 |
| Bulk throughput | 15.5 texts/s | 18.0 texts/s |
| Single-text latency | 122 ms | 60 ms |
| Peak PyTorch allocation while scoring | 2.6 GiB | 6.3 GiB |

The host CPUs were busy during the run. To repeat the synthetic benchmark:

```tcsh
uv run editlens bench --gpu 4
```

After warm-up each mode scores the same 32 synthetic texts three times.
The benchmark reports texts/s including preprocessing, peak PyTorch tensor
allocation in GiB during inference, and maximum absolute score difference.
It excludes loading and HTTP. Both commands use only the pinned local files
from the standard [Hub cache](https://huggingface.co/docs/huggingface_hub/v0.36.0/package_reference/file_download).

## Troubleshooting

- **Download denied or files missing** — Check both approvals, `uv run hf auth whoami`,
  shared cache settings and `uv run editlens download`. The initial warning
  about a new `score.weight` is expected. Startup verifies the replacement
  head against the adapter.
- **HTTP 401** — Use the server's checkout and account. Check permissions
  with `stat -c %a .editlens-key`. **400/413** — Check text and body limits.
  **503** — The queue is full. Retry later. **500** — Scoring
  failed. The server terminal shows the error type, such as
  `OutOfMemoryError`.
- **Connection timeout** — Check `http://127.0.0.1:8100/health` on `gpu-1`.
  From `gpu-7`, keep this [tunnel](https://man.openbsd.org/ssh#L) open
  and use `--url http://127.0.0.1:18100` in another terminal.

```tcsh
ssh -N -L 127.0.0.1:18100:127.0.0.1:8100 gpu-1
```

For direct access an admin on `gpu-1` can permit just `gpu-7` at runtime.
Use the cluster interface's active zone in this
[firewalld rule](https://firewalld.org/documentation/man-pages/firewalld.richlanguage.html).
The example assumes `public`.

```tcsh
sudo firewall-cmd --get-active-zones
sudo firewall-cmd --zone=public --add-rich-rule='rule family="ipv4" source address="192.0.2.7/32" port port="8100" protocol="tcp" accept'
```

## Attribution

Adapted preprocessing, the normalized head and inference from
[EditLens at 05a588f](https://github.com/pangramlabs/EditLens/tree/05a588f15d792330ccaf91be8ee4fdb54ce26835)
by Katherine Thai, Bradley Emi, Elyas Masrour and Mohit Iyyer.
See [EditLens: Quantifying the Extent of AI Editing in Text](https://arxiv.org/abs/2510.03154).
The upstream work and these adaptations use
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(non-commercial, share alike). The Meta Llama license and both gated
repositories' terms also apply.
