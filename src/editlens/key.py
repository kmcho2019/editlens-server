"""Share one private API key through the checkout on NFS or a copy in HOME."""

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
        raise SystemExit(
            "Missing key. Ask the server owner for .editlens-key and save it as\n"
            "~/.editlens-key with: sh -c 'umask 077; cat > ~/.editlens-key'"
        ) from None
    if not S_ISREG(info.st_mode) or S_IMODE(info.st_mode) != 0o600:
        raise SystemExit("Expected .editlens-key to be a regular mode-0600 file.")
    # A key pasted into a terminal ends with a newline.
    key = path.read_text(encoding="ascii").removesuffix("\n")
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


def find_key() -> str:
    """Prefer the server's key in this checkout, then a copy in the home directory."""
    home_key = Path.home() / KEY_PATH.name
    return read_key(
        KEY_PATH if KEY_PATH.exists() or not home_key.exists() else home_key
    )
