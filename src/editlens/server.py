"""Serve JSON requests through one bounded queue and one inference worker."""

import asyncio
import hmac
import json
import logging
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import asdict, dataclass
from time import perf_counter

from aiohttp import web

from . import MAX_CHARS, MAX_TEXTS
from .model import Scorer
from .results import GUIDE, Result, explain

logger = logging.getLogger("editlens.server")


@dataclass(frozen=True)
class Job:
    texts: list[str]
    reply: asyncio.Future[list[Result]]


async def run_batch(queue: asyncio.Queue[Job], scorer: Scorer) -> None:
    jobs = [await queue.get()]
    await asyncio.sleep(0.005)
    while len(jobs) < 8 and not queue.empty():
        jobs.append(queue.get_nowait())

    texts = [text for job in jobs for text in job.texts]
    try:
        results = await asyncio.to_thread(scorer.score, texts)
        assert len(results) == len(texts)
    except Exception as error:  # noqa: BLE001 -- One failed batch must not stop the worker.
        # Log only the type. An exception message can contain submitted text.
        logger.error("Scoring failed: %s", type(error).__name__)
        for job in jobs:
            if not job.reply.cancelled():
                job.reply.set_exception(web.HTTPInternalServerError())
        return

    start = 0
    for job in jobs:
        stop = start + len(job.texts)
        if not job.reply.cancelled():
            job.reply.set_result(results[start:stop])
        start = stop


def parse_texts(body: bytes) -> list[str]:
    try:
        texts = json.loads(body.decode("utf-8"))
        if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_TEXTS:
            raise web.HTTPBadRequest(
                text=f"Expected a JSON list of 1 to {MAX_TEXTS} texts."
            )
        for text in texts:
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
                raise web.HTTPBadRequest(
                    text=f"Expected nonblank texts up to {MAX_CHARS} characters."
                )
            text.encode("utf-8")  # Reject escaped unpaired surrogates.
    except (ValueError, RecursionError):
        raise web.HTTPBadRequest(text="Invalid UTF-8 JSON.") from None
    return texts


def application(scorer: Scorer, key: str) -> web.Application:
    queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=32)
    bearer = f"Bearer {key}".encode("ascii")

    async def worker() -> None:
        while True:
            await run_batch(queue, scorer)

    async def lifetime(app: web.Application) -> AsyncIterator[None]:
        task = asyncio.create_task(worker())
        yield
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def guide(request: web.Request) -> web.Response:
        return web.Response(text=GUIDE)

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def score(request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization", "").encode(
            "utf-8", "surrogateescape"
        )
        if not hmac.compare_digest(auth, bearer):
            raise web.HTTPUnauthorized(headers={"WWW-Authenticate": "Bearer"})
        if (
            request.content_type != "application/json"
            or "Content-Encoding" in request.headers
        ):
            raise web.HTTPUnsupportedMediaType()
        start = perf_counter()
        job = Job(
            parse_texts(await request.read()),
            asyncio.get_running_loop().create_future(),
        )
        try:
            queue.put_nowait(job)
        except asyncio.QueueFull:
            raise web.HTTPServiceUnavailable(text="Queue full. Retry later.") from None
        results = await job.reply
        logger.info(
            "%s scored %d texts, %d words in %.0f ms",
            request.remote,
            len(results),
            sum(result.word_count for result in results),
            1000 * (perf_counter() - start),
        )
        return web.json_response(asdict(explain(results)))

    # Malformed HTTP can otherwise put raw request bytes in protocol logs.
    http_logger = logging.getLogger("editlens.http")
    http_logger.disabled = True
    app = web.Application(
        client_max_size=1024 * 1024,
        handler_args={
            "auto_decompress": False,
            "logger": http_logger,
            "access_log": None,
        },
    )
    app.cleanup_ctx.append(lifetime)
    app.router.add_get("/", guide)
    app.router.add_get("/health", health)
    app.router.add_post("/score", score)
    return app
