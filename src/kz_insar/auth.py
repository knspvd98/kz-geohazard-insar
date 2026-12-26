"""Earthdata authentication helper for Google Colab Pro (Secrets), Linux, and macOS.
Never logs or stores credentials inside repository files.
"""

from __future__ import annotations

import netrc
import os
from pathlib import Path
from typing import Tuple


def setup_earthdata_netrc(
    username: str | None = None,
    password: str | None = None,
    netrc_path: Path | None = None,
) -> Path:
    """Configure ~/.netrc (chmod 600) for urs.earthdata.nasa.gov.

    Resolution order:
      1. Explicit arguments (username, password)
      2. Google Colab Secrets (`EARTHDATA_USER`, `EARTHDATA_PASS`)
      3. Environment variables (`EARTHDATA_USER`, `EARTHDATA_PASS`)
      4. Existing ~/.netrc entry
    """
    path = netrc_path or (Path.home() / ".netrc")

    if username is None or password is None:
        # Try Google Colab Secrets first
        try:
            from google.colab import userdata  # type: ignore

            username = username or userdata.get("EARTHDATA_USER")
            password = password or userdata.get("EARTHDATA_PASS")
        except Exception:
            pass

    if username is None or password is None:
        username = username or os.environ.get("EARTHDATA_USER")
        password = password or os.environ.get("EARTHDATA_PASS")

    if username and password:
        block = (
            "machine urs.earthdata.nasa.gov\n"
            f"  login {username}\n"
            f"  password {password}\n"
        )
        # Preserve other machines if ~/.netrc already exists
        existing_other = []
        if path.exists():
            lines = path.read_text().splitlines()
            skip = False
            for line in lines:
                if line.strip().startswith("machine "):
                    skip = "urs.earthdata.nasa.gov" in line
                if not skip:
                    existing_other.append(line)
        content = "\n".join(existing_other).strip()
        if content:
            content += "\n\n" + block
        else:
            content = block
        path.write_text(content)
        os.chmod(path, 0o600)
        return path

    # Fallback: verify existing ~/.netrc
    if path.exists():
        n = netrc.netrc(str(path))
        auth = n.authenticators("urs.earthdata.nasa.gov")
        if auth is not None:
            return path

    raise RuntimeError(
        "NASA Earthdata credentials not found. In Google Colab, add "
        "`EARTHDATA_USER` and `EARTHDATA_PASS` in Colab Secrets (key icon on left panel), "
        "or create ~/.netrc with chmod 600."
    )


def get_earthdata_auth() -> Tuple[str, str]:
    """Return (username, password) tuple from ~/.netrc for requests.Session."""
    path = setup_earthdata_netrc()
    auth = netrc.netrc(str(path)).authenticators("urs.earthdata.nasa.gov")
    if auth is None:
        raise RuntimeError("No urs.earthdata.nasa.gov entry in ~/.netrc")
    return auth[0], auth[2]
