# editlens-server

An unofficial personal project that serves the
[EditLens](https://github.com/pangramlabs/EditLens) model
[pangram/editlens_Llama-3.2-3B](https://huggingface.co/pangram/editlens_Llama-3.2-3B)
as a local HTTP API. It is not affiliated with Pangram Labs and ships no model
weights. The model is for non-commercial use only.

It needs Linux x86-64, [uv](https://docs.astral.sh/uv/), tmux and curl. The
server also needs an NVIDIA driver that supports CUDA 12.4.

The examples use a server at `192.0.2.1`, port 8100. Replace it with your own.

## Run the server

1. Accept the terms for [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B)
   and [EditLens](https://huggingface.co/pangram/editlens_Llama-3.2-3B) on
   Hugging Face and wait for approval.
2. Clone, install and download the 6 GB of checkpoints. Setup asks for a
   Hugging Face [read token](https://huggingface.co/settings/tokens) if none is
   saved.

   ```sh
   git clone https://github.com/kmcho2019/editlens-server
   cd editlens-server
   scripts/setup.sh --server
   ```

3. Choose an idle GPU with `nvidia-smi` and start the server. Replace `4` with
   its index.

   ```sh
   scripts/serve_tmux.sh 4 8100
   ```

The server runs in tmux session `editlens-8100` and restarts after a crash.
Stop it with `tmux send-keys -t editlens-8100 C-c`.

By default it accepts only connections from the same machine. To accept other
machines over plain HTTP on a trusted network, put `env EDITLENS_HOST=0.0.0.0`
in front of the start command.

## Share the key

The first server start writes a random key to `.editlens-key` in the checkout.
Commands run from that checkout use it automatically. Run `cat .editlens-key`
to see it.

Send the key privately to anyone who should use the server. They run the
command below, paste the key, press Enter and then Ctrl-D. This saves it as
`~/.editlens-key`, readable only by them.

```sh
sh -c 'umask 077; cat > ~/.editlens-key'
```

## Score a text

```sh
git clone https://github.com/kmcho2019/editlens-server
cd editlens-server
scripts/setup.sh
scripts/connect.sh 192.0.2.1
```

`connect.sh` prints the server URL. If it cannot reach the server directly, it
opens an SSH tunnel in tmux and prints the tunnel URL instead.

Save that URL with `export EDITLENS_URL=URL` in bash or
`setenv EDITLENS_URL URL` in tcsh. Then score files, or text piped to stdin.

```sh
uv run editlens score first.txt second.txt
```

A score runs from 0 (human) to 1 (fully AI) and estimates how much AI edited
the text. It is no proof of authorship, so never use it alone to judge a
person. Open the server URL in a browser for the score ranges and limits.

## HTTP API

`POST /score` takes a JSON list of 1 to 32 texts. Each text may have up to
32,768 characters, and a request may have up to 1 MiB.

```sh
curl -H "Authorization: Bearer `cat ~/.editlens-key`" -H 'Content-Type: application/json' \
  -d '["Your text"]' $EDITLENS_URL/score
```

`results` has one entry per text, in input order.

| Field | Meaning |
| --- | --- |
| `score` | Estimated AI editing, from 0 to 1 |
| `meaning` | Most likely editing level, in words |
| `cautions` | Reasons to trust the score less |
| `probabilities` | Probabilities of the four editing levels |
| `truncated` | True if the model read only the first 1,024 tokens |

`GET /health` checks that the server is up. The server never logs texts or keys.

## Use it from a Docker container

Copy the key into the container from its host, replacing `USER` and
`CONTAINER`. Then call the HTTP API from inside the container.

```sh
docker exec -i -u USER CONTAINER sh -c 'umask 077; cat > ~/.editlens-key' < ~/.editlens-key
```

## Troubleshooting

- **"Cannot score" or "No route to host"**. Run `scripts/connect.sh` with the
  server address, or start the server with `EDITLENS_HOST=0.0.0.0` and open
  its port in the firewall.
- **"Tunnel not ready"**. `connect.sh` needs SSH to the server without a
  password prompt.
- **"Missing key" or HTTP 401**. Save the server's current key as
  `~/.editlens-key`. When you move the server to a new checkout, copy the old
  `.editlens-key` into it before the first start.
- **Download denied**. Make sure the approvals belong to the account shown by
  `uv run hf auth whoami`.
- **HTTP 500**. Run `tmux attach -t editlens-8100` to see the error.

## License

Two files adapt code from
[EditLens](https://github.com/pangramlabs/EditLens/tree/05a588f15d792330ccaf91be8ee4fdb54ce26835)
and stay under CC BY-NC-SA 4.0. All other files use the MIT License. See
[LICENSE](LICENSE) for the files, attribution and terms.
