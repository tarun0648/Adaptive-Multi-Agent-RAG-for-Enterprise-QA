"""Where uploaded bytes live between the API and the worker.

Content-addressed: a file is stored under its own SHA-256. That gives
deduplication for free -- two uploads of identical bytes are one file on disk --
and it means the stored path cannot be influenced by the uploaded filename, which
is the usual route to a path traversal.
"""

from __future__ import annotations

from pathlib import Path

from argus.config import Settings
from argus.errors import ArgusError


def path_for(settings: Settings, org_id: int, sha256: str) -> Path:
    """Path a document's bytes are stored at.

    Sharded by the first two hex characters: tens of thousands of files in one
    directory makes every listing slow on most filesystems.
    """
    if len(sha256) != 64 or not all(c in "0123456789abcdef" for c in sha256):
        # The digest is computed by us, never supplied by a caller -- but it ends
        # up in a filesystem path, so it is validated anyway.
        raise ArgusError(f"Refusing to build a storage path from {sha256!r}.")
    root = settings.storage.documents_path / str(org_id) / sha256[:2]
    return root / sha256


def write(settings: Settings, org_id: int, sha256: str, data: bytes) -> Path:
    """Store bytes, returning the path. Idempotent for identical content."""
    target = path_for(settings, org_id, sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    return target


def read(settings: Settings, org_id: int, sha256: str) -> bytes:
    """Read stored bytes.

    Raises:
        ArgusError: if the file is missing, which means the database and the
            filesystem have diverged.
    """
    target = path_for(settings, org_id, sha256)
    try:
        return target.read_bytes()
    except OSError as exc:
        raise ArgusError(
            f"Stored document content is missing for {sha256[:12]}: {exc}",
            details={"org_id": org_id, "sha256": sha256},
        ) from exc
