"""Standalone experimental multilingual sentence encoder."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

CACHE = Path(
    os.environ.get("LETZEMBED_HOME") or Path.home() / ".cache/letzembed"
).expanduser()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(path, url, digest, fetch, *, max_bytes=1024**3):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular asset file {path}")
    if path.is_file() and checksum(path) == digest:
        return
    if not fetch:
        verify(path, digest)
    if urlsplit(url).scheme not in {"https", "file"}:
        raise ValueError("Model downloads require HTTPS")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dst = Path(tmp) / path.name
        with (
            urllib.request.urlopen(url, timeout=90) as stream,
            dst.open("wb") as target,
        ):
            if urlsplit(stream.geturl()).scheme != urlsplit(url).scheme:
                raise ValueError("Unexpected download redirect")
            while chunk := stream.read(1024 * 1024):
                if target.tell() + len(chunk) > max_bytes:
                    raise ValueError(f"Asset exceeds {max_bytes} byte limit")
                target.write(chunk)
        verify(dst, digest)
        dst.replace(path)


def verify(path, digest):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run letzembed setup for the required model."
        )
    if checksum(path) != digest:
        raise ValueError(f"Checksum mismatch: {path.name}")
