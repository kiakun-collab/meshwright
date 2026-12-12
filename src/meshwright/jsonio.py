# SPDX-License-Identifier: Apache-2.0
"""Atomic JSON I/O and file hashing."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    """Write JSON atomically (temp file in the same directory, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as fd:
        json.dump(value, fd, ensure_ascii=False, indent=2, allow_nan=False)
        fd.write("\n")
    os.replace(fd.name, path)
    return path


def digest(path):
    """SHA-256 of a file's bytes."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
