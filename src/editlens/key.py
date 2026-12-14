"""Share one private API key through the editable checkout on NFS."""

import os
import re
import secrets
import tempfile
from contextlib import suppress
from pathlib import Path
from stat import S_IMODE, S_ISREG

KEY_PATH = Path(__file__).resolve().parents[2] / ".editlens-key"


def read_key(path: Path) -> str:
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise SystemExit("Missing .editlens-key. Start editlens serve first.") from None
    if not S_ISREG(info.st_mode) or S_IMODE(info.st_mode) != 0o600:
        raise SystemExit("Expected .editlens-key to be a regular mode-0600 file.")
    key = path.read_text(encoding="ascii")
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise SystemExit("Invalid .editlens-key.")
    return key


def ensure_key(path: Path) -> str:
    if not path.exists():
        # A hard link publishes the complete file without overwriting a racing server.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name) as temp:
            os.fchmod(temp.fileno(), 0o600)
            temp.write(secrets.token_hex(32).encode("ascii"))
            temp.flush()
            with suppress(FileExistsError):
                path.hardlink_to(temp.name)
    return read_key(path)
