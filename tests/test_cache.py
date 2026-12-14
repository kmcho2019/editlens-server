"""Exercise the locked Hub client's on-disk snapshot resolution offline."""

import os
import re
import subprocess
import sys
from pathlib import Path

from editlens.checkpoints import ADAPTER, BASE


def test_pinned_cache(checkpoint: tuple[Path, Path], tmp_path: Path) -> None:
    snapshots: list[Path] = []
    for pin, directory in zip((BASE, ADAPTER), checkpoint, strict=True):
        assert re.fullmatch(r"[a-f0-9]{40}", pin.revision)
        snapshot = (
            tmp_path
            / ("models--" + pin.repo.replace("/", "--"))
            / "snapshots"
            / pin.revision
        )
        snapshot.mkdir(parents=True)
        snapshots.append(snapshot)
        for filename in pin.files:
            source = directory / filename
            assert source.is_file()
            (snapshot / filename).symlink_to(source)

    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path)}
    resolve = [
        sys.executable,
        "-c",
        (
            "from editlens.checkpoints import BASE, ADAPTER\n"
            "print(BASE.resolve(offline=True))\n"
            "print(ADAPTER.resolve(offline=True))"
        ),
    ]
    result = subprocess.run(
        resolve, env=env, capture_output=True, text=True, check=True
    )
    assert [Path(line).name for line in result.stdout.splitlines()] == [
        BASE.revision,
        ADAPTER.revision,
    ]
    assert result.stdout.splitlines() == [str(path) for path in snapshots]
    (snapshots[1] / "adapter_model.safetensors").unlink()
    result = subprocess.run(
        resolve, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert ADAPTER.repo in result.stderr and "editlens download" in result.stderr
