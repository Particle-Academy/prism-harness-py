"""State on disk, as one JSON file per key. Durable, and it says so."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from prism_harness.errors import HarnessError
from prism_harness.stores._file_lock_identity import file_lock_identity_status
from prism_harness.stores._file_owner_lock import pending_file_owner_releases, with_file_owner_lock
from prism_harness.stores._file_state_io import (
    flush_renamed_file,
    read_state_text,
    replace_state_file,
)
from prism_harness.stores.base import Durability, T

__all__ = ["FileSessionStore"]


class FileSessionStore:
    """The default durable driver for a port with no database and no dependencies.

    A real deployment points the durable slot at a database instead; this exists
    so the package WORKS ON INSTALL rather than requiring infrastructure before
    the first session can be opened -- the same reason the PHP reference
    defaults both slots to ``database``.

    Two properties that matter more than speed:

    **Writes are atomic.** A payload is written to a temporary file and renamed
    over the target, because ``os.replace`` is atomic on both POSIX and Windows.
    A partial write here is a corrupted thread, and a process killed mid-write
    is ordinary rather than exotic.

    **The lock is cross-process.** Decision 0022 atomically publishes a complete
    owner directory. TTL never proves death. Local filesystems on one host only;
    SMB/NFS are unsupported. Stop all old workers before upgrading and inspect
    legacy timestamp locks explicitly. Use a database or Redis across hosts.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Held around every commit (re-entrant: put_if_lease holds it across
        # its lease check and the put it makes).
        self._commit = threading.RLock()

    def durability(self) -> Durability:
        return Durability.DURABLE

    def lock_scope(self) -> str:
        return "host"

    def identity_status(self) -> dict[str, object]:
        """Process metadata snapshot, without starting discovery or performing I/O."""
        return file_lock_identity_status()

    def sharing_scope(self) -> str:
        """Local filesystem on one host. SMB/NFS sharing is unsupported."""
        return "host"

    def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = read_state_text(self._path_for(key))
        except FileNotFoundError:
            return None

        try:
            document = json.loads(raw)
        except json.JSONDecodeError as error:
            raise HarnessError.unmappable_content("the stored payload is not valid JSON") from error

        if not isinstance(document, dict):
            raise HarnessError.unmappable_content("the stored payload is not an object")

        expires_at = document.get("expires_at")
        if isinstance(expires_at, (int, float)) and expires_at <= time.time():
            self.forget(key)
            return None

        payload = document.get("payload")
        if isinstance(payload, dict):
            return payload
        if key.endswith(":mode"):
            # Read as missing, a damaged mode would let the default mode decide.
            raise HarnessError.unmappable_content("the stored payload is not an object")
        return None

    def put(self, key: str, payload: dict[str, Any], ttl_seconds: float | None = None) -> None:
        target = self._path_for(key)
        temporary = target.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp")
        document = json.dumps(
            {
                "key": key,
                "payload": payload,
                "expires_at": None if ttl_seconds is None else time.time() + ttl_seconds,
            }
        )

        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(document)
                stream.flush()
                os.fsync(stream.fileno())
            with self._commit:
                # Atomic on both POSIX and Windows. A reader sees the whole
                # old payload or the whole new one, never half of either.
                replace_state_file(temporary, target)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        # The caller may act once this returns, so what it stored is on disk by then, as far
        # as the system can do it. The file is in place: nothing from here on is an error.
        flush_renamed_file(target)
        with suppress(OSError):
            folder = os.open(self.directory, os.O_RDONLY)  # Windows opens no folder here
            try:
                os.fsync(folder)
            finally:
                os.close(folder)

    def put_if_lease(
        self,
        key: str,
        payload: dict[str, Any],
        lease: Callable[[], bool],
        ttl_seconds: float | None = None,
    ) -> bool:
        """:meth:`put`, only while ``lease()`` holds, checked in the same hold
        of this store's commit lock as the write: no write of this store lands
        between the check and the write. False, and nothing written, when the
        lease is gone. Across processes the caller's key lock still applies."""
        with self._commit:
            if not lease():
                return False
            self.put(key, payload, ttl_seconds)
            return True

    def forget(self, key: str) -> None:
        self._path_for(key).unlink(missing_ok=True)

    def with_lock(
        self,
        key: str,
        callback: Callable[[], T],
        ttl_seconds: float = 10,
        wait_seconds: float = 5,
    ) -> T:
        return with_file_owner_lock(
            self._path_for(key).with_suffix(".json.lock"), key, callback, ttl_seconds, wait_seconds
        )

    def pending_releases(self) -> list[dict[str, str]]:
        """Digest/nonce snapshots for this directory; len() is the pending count."""
        return pending_file_owner_releases(self.directory)

    def _path_for(self, key: str) -> Path:
        """One file per key, named by a digest.

        A session key contains colons, which are legal on POSIX and not on
        Windows, and it is long enough to run into path ceilings once a scope is
        appended. The digest sidesteps both, and the key itself is stored INSIDE
        the file so the mapping stays inspectable.
        """
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.directory / f"{digest}.json"
