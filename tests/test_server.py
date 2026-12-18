"""Real HTTP, CLI, NFS key publication and queue isolation."""

import asyncio
import itertools
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp.test_utils import TestClient, TestServer
from torch import Tensor, nn

from editlens.key import KEY_PATH, ensure_key, read_key
from editlens.model import Scorer
from editlens.results import GUIDE, explain
from editlens.server import Job, application, run_batch


def test_publish_once(tmp_path: Path) -> None:
    with TemporaryDirectory(dir=tmp_path) as folder, ThreadPoolExecutor(8) as pool:
        path = Path(folder) / KEY_PATH.name
        keys = list(pool.map(ensure_key, [path] * 16))
        assert len(set(keys)) == 1
        assert path.stat().st_mode & 0o777 == 0o600
        assert list(path.parent.iterdir()) == [path]
        path.chmod(0o400)
        with pytest.raises(SystemExit, match="0600"):
            read_key(path)


def test_pasted_key(tmp_path: Path) -> None:
    path = tmp_path / KEY_PATH.name
    key = "0123456789abcdef" * 4
    for text, valid in [(key + "\n", True), (key + "\n\n", False), (key + " ", False)]:
        path.write_text(text)
        path.chmod(0o600)
        if valid:
            assert read_key(path) == key
        else:
            with pytest.raises(SystemExit, match="Invalid"):
                read_key(path)


@pytest.mark.asyncio
async def test_auth_and_limits(
    scorer: Scorer, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    with TemporaryDirectory(dir=tmp_path) as folder:
        key = ensure_key(Path(folder) / KEY_PATH.name)
        async with TestClient(TestServer(application(scorer, key))) as client:
            health = await client.get("/health")
            assert await health.json() == {"status": "ok"}
            guide = await client.get("/")
            assert guide.content_type == "text/plain"
            assert await guide.text() == GUIDE
            text = "private test document"
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                response = await client.post("/score", json=[text], headers=headers)
                assert response.status == 401

            auth = {"Authorization": f"Bearer {key}"}
            response = await client.post("/score", json=[text], headers=auth)
            assert response.status == 200
            assert await response.json() == asdict(explain(scorer.score([text])))
            assert "scored 1 texts, 3 words" in caplog.text
            for data in [[], text, [1], [text, " \t"], [text] * 33, ["x" * 32769]]:
                response = await client.post("/score", json=data, headers=auth)
                assert response.status == 400
                assert text not in await response.text()

            response = await client.post("/score", data=text, headers=auth)
            assert response.status == 415
            auth["Content-Type"] = "application/json"
            for body in (b"[", b'["\\ud800"]', b'["\xff"]'):
                assert (
                    await client.post("/score", data=body, headers=auth)
                ).status == 400
            response = await client.post(
                "/score", data=b" " * (1024**2 + 1), headers=auth
            )
            assert response.status == 413
        assert text not in caplog.text
        assert key not in caplog.text


async def run_cli(
    root: Path, home: Path, args: list[str], url: str = ""
) -> tuple[int | None, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys; from editlens.cli import main; main(); assert 'torch' not in sys.modules",
        "score",
        *args,
        env={
            **os.environ,
            "PYTHONPATH": str(root / "src"),
            "HOME": str(home),
            "EDITLENS_URL": url,
        },
        cwd=root,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate(b"green")
    return process.returncode, stdout, stderr


@pytest.mark.asyncio
async def test_cli(scorer: Scorer, tmp_path: Path) -> None:
    # Use an isolated editable tree so the real CLI reads a temporary NFS key.
    with TemporaryDirectory(dir=tmp_path) as folder:
        root = Path(folder)
        home = root / "home"
        home.mkdir()
        shutil.copytree(KEY_PATH.parent / "src", root / "src")
        key = ensure_key(root / KEY_PATH.name)
        (root / "file.txt").write_text("red blue green")
        async with TestServer(application(scorer, key)) as server:
            url = str(server.make_url("/"))
            for files, texts in [
                ([], ["green"]),
                (["file.txt", "-"], ["red blue green", "green"]),
            ]:
                code, stdout, stderr = await run_cli(
                    root, home, ["--url", url, "--json", *files]
                )
                assert code == 0 and not stderr
                assert json.loads(stdout) == asdict(explain(scorer.score(texts)))


@pytest.mark.asyncio
async def test_cli_for_another_account(scorer: Scorer, tmp_path: Path) -> None:
    # Another account has its own checkout, a copied key in HOME and EDITLENS_URL.
    with TemporaryDirectory(dir=tmp_path) as folder:
        root = Path(folder)
        home = root / "home"
        home.mkdir()
        shutil.copytree(KEY_PATH.parent / "src", root / "src")
        key = ensure_key(root / "server-key")
        async with TestServer(application(scorer, key)) as server:
            url = str(server.make_url("/"))
            code, _, stderr = await run_cli(root, home, [], url)
            assert code == 1 and b"Missing key" in stderr
            code, _, stderr = await run_cli(root, home, [])
            assert code == 1 and b"EDITLENS_URL" in stderr

            shutil.copy2(root / "server-key", home / KEY_PATH.name)
            code, stdout, stderr = await run_cli(root, home, ["--json"], url)
            assert code == 0 and not stderr
            assert json.loads(stdout) == asdict(explain(scorer.score(["green"])))


@pytest.mark.asyncio
async def test_failure_is_logged_without_text(
    scorer: Scorer, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        raise RuntimeError("private test document")

    app = application(scorer, "key")
    auth = {"Authorization": "Bearer key"}
    async with TestClient(TestServer(app)) as client:
        with scorer.model.register_forward_pre_hook(fail):
            response = await client.post("/score", json=["red"], headers=auth)
            assert response.status == 500
        assert "Scoring failed: RuntimeError" in caplog.text
        assert "private test document" not in caplog.text
        # The worker survives and serves the next request.
        response = await client.post("/score", json=["red"], headers=auth)
        assert response.status == 200


@pytest.mark.asyncio
async def test_coalescing_and_cancellation(scorer: Scorer) -> None:
    # Exhaust all cancellation subsets for three requests of different sizes.
    sizes: list[int] = []

    def record(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        sizes.append(args[0].shape[0])

    inputs = [["red"], ["blue", "green"], ["yellow", "red", "green"]]
    expected = [scorer.score(texts) for texts in inputs]
    embedding = scorer.model.get_submodule("model.embed_tokens")
    with embedding.register_forward_pre_hook(record):
        for cancelled in itertools.product((True, False), repeat=len(inputs)):
            queue: asyncio.Queue[Job] = asyncio.Queue()
            jobs = [
                Job(texts, asyncio.get_running_loop().create_future())
                for texts in inputs
            ]
            for job, cancel in zip(jobs, cancelled, strict=True):
                queue.put_nowait(job)
                if cancel:
                    job.reply.cancel()
            await run_batch(queue, scorer)
            assert sizes.pop() == 6 and not sizes
            for job, cancel, results in zip(jobs, cancelled, expected, strict=True):
                if cancel:
                    assert job.reply.cancelled()
                else:
                    assert job.reply.result() == results
