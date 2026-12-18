"""Keep client and download commands independent of the CUDA stack."""

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path

from . import MAX_CHARS, MAX_TEXTS
from .key import KEY_PATH, ensure_key, find_key
from .results import Explained, Response


def read_texts(files: list[str]) -> list[str]:
    if len(files) > MAX_TEXTS:
        raise SystemExit(f"Supply at most {MAX_TEXTS} texts.")
    texts: list[str] = []
    try:
        for name in files or ["-"]:
            if name == "-":
                texts.append(sys.stdin.read(MAX_CHARS + 1))
            else:
                with Path(name).open(encoding="utf-8") as stream:
                    texts.append(stream.read(MAX_CHARS + 1))
    except (OSError, UnicodeError):
        raise SystemExit("Cannot read input. Supply readable UTF-8 files.") from None

    if any(len(text) > MAX_CHARS or not text.strip() for text in texts):
        raise SystemExit(f"Supply nonblank texts up to {MAX_CHARS} characters each.")
    return texts


async def score(url: str | None, texts: list[str]) -> Response:
    if not url:
        raise SystemExit("Pass --url or set EDITLENS_URL.")
    from aiohttp import ClientError, ClientSession

    async with ClientSession() as session:
        try:
            async with session.post(
                url.rstrip("/") + "/score",
                headers={
                    "Authorization": f"Bearer {find_key()}",
                    "Content-Type": "application/json",
                },
                data=json.dumps(texts, ensure_ascii=False).encode("utf-8"),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise SystemExit(f"Scoring failed (HTTP {response.status}).")
                body = await response.json()
                return Response(
                    body["about"], [Explained(**item) for item in body["results"]]
                )
        except (ClientError, TimeoutError, ValueError):
            raise SystemExit("Cannot score. Check the URL and server health.") from None


def print_response(files: list[str], response: Response) -> None:
    for name, result in zip(files or ["-"], response.results, strict=True):
        print(f"{'stdin' if name == '-' else name}: {result.score:.3f}")
        print(f"  Most likely: {result.meaning}")
        for caution in result.cautions:
            print(f"  Caution: {caution}")
    print(f"\n{response.about}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="editlens")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="Cache both pinned checkpoints")
    client = commands.add_parser("score", help="Score UTF-8 files or stdin")
    client.add_argument(
        "--url", default=os.environ.get("EDITLENS_URL"), help="Default: $EDITLENS_URL"
    )
    client.add_argument("--json", action="store_true", help="Print raw results")
    client.add_argument("files", nargs="*", metavar="FILE")
    serve = commands.add_parser("serve", help="Serve scores on the current node")
    serve.add_argument("--port", type=int, required=True)
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to listen on. Use 0.0.0.0 only on a trusted network",
    )
    serve.add_argument("--precision", choices=["nf4", "bf16"], default="nf4")
    bench = commands.add_parser("bench", help="Compare NF4 and merged BF16")
    for subparser in (serve, bench):
        subparser.add_argument(
            "--gpu", type=int, required=True, help="nvidia-smi index"
        )
    args = parser.parse_args()
    if args.command == "score":
        response = asyncio.run(score(args.url, read_texts(args.files)))
        if args.json:
            print(json.dumps(asdict(response)))
        else:
            print_response(args.files, response)
        return
    if args.command == "download":
        from .checkpoints import ADAPTER, BASE

        for repo in (BASE, ADAPTER):
            print(repo.resolve(offline=False))
        return

    if args.gpu < 0:
        parser.error("GPU index must be nonnegative")
    if args.command == "serve" and not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"

    from .checkpoints import ADAPTER, BASE

    base = BASE.resolve(offline=True)
    adapter = ADAPTER.resolve(offline=True)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(f"GPU {args.gpu} unavailable. Check nvidia-smi.")
    device = torch.device("cuda:0")
    if args.command == "bench":
        from .bench import benchmark

        benchmark(base, adapter, device)
        return

    from aiohttp import web

    from .model import Precision, load
    from .server import application

    scorer = load(base, adapter, Precision(args.precision), device)
    app = application(scorer, ensure_key(KEY_PATH))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    web.run_app(app, host=args.host, port=args.port, access_log=None)
