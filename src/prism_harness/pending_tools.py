"""Tools that outlast their turn (G-391.6 A).

A tool whose work takes longer than a turn (a 15-minute document writer)
returns :func:`pending_tool` instead of a result. The harness records the
call DURABLY, mints a single-use completion capability, and only then calls
the tool's ``start`` with it, exactly once. The turn parks (run status
``awaiting_tool``); the outside job finishes by handing the capability back
through ``AgentRuntime.complete_tool()``, and the turn resumes as a new run.

THE CAPABILITY. ``phc_`` + 64 lowercase hex (32 random bytes). The raw value
exists once, as ``start``'s argument. The store keeps only its SHA-256,
compared in constant time. It is never written to an event, a log, the
thread, the store, an exception message or a tool result. Whoever holds it
can write a tool result the model will trust, so it is scoped to one call of
one run of one session, and used once.

The shapes (texts, outcomes, the store key and record) follow the PHP
reference byte for byte; see the README.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "BAD_DEADLINE",
    "BAD_HANDLE",
    "CANCELLED_TEXT",
    "DEFAULT_DEADLINE",
    "EXPIRED_TEXT",
    "MAX_DEADLINE",
    "MIN_DEADLINE",
    "NOT_HERE",
    "NOT_STARTED",
    "PENDING_TEXT",
    "CompleteOutcome",
    "PendingTool",
    "pending_tool",
]

#: What a stream would show for a pending call (no stream in this port yet).
PENDING_TEXT = "Pending: this tool is still running; its result will follow when it completes."
NOT_HERE = "Not run: this tool can go pending only inside a harness model step."
BAD_DEADLINE = "Not run: a pending tool's deadline must be between 1 and 86400 seconds."
BAD_HANDLE = "Not run: a pending tool's handle is malformed."
NOT_STARTED = "Not run: the tool could not start."
EXPIRED_TEXT = "Error: the tool did not complete before its deadline."
#: A pending call of a run cancelled while it waited (G-391.6 review F3).
CANCELLED_TEXT = "Not run: the run was cancelled before this tool completed."

#: One hour by default, a day at most (tynn review 2026-11-27).
DEFAULT_DEADLINE = 3600
MIN_DEADLINE = 1
MAX_DEADLINE = 86400

#: ASCII only, matched against the whole string.
_HANDLE = re.compile(r"[A-Za-z0-9._:/@+-]{1,128}")
_CAPABILITY = re.compile(r"phc_[0-9a-f]{64}")

#: The durable record's key suffix: ``<sessionKey>:pending-tools``.
RECORD_SUFFIX = ":pending-tools"

#: What a held step's result reads while its call is pending: this prefix
#: and the call's nonce (never the capability). Replaced by the call's output
#: when the step is recorded; never sent, never in the thread.
MARKER = "harness-pending:"


class CompleteOutcome(str, Enum):
    """What a completion did. ``unknown`` covers a malformed, forged, guessed
    or another session's capability alike, so a caller learns nothing about
    which it was."""

    OK = "ok"
    UNKNOWN = "unknown"
    EXPIRED = "expired"
    ALREADY_DONE = "already_done"


@dataclass(frozen=True)
class PendingTool:
    """What a tool returns when its work outlasts the turn. See
    :func:`pending_tool`."""

    start: Callable[[str], object]
    deadline_seconds: object = DEFAULT_DEADLINE
    handle: object = None

    def __repr__(self) -> str:
        return f"PendingTool(deadline_seconds={self.deadline_seconds!r}, handle={self.handle!r})"


def pending_tool(
    start: Callable[[str], object],
    deadline_seconds: int = DEFAULT_DEADLINE,
    handle: str | None = None,
) -> PendingTool:
    """Return this from a tool's ``handle`` when its work outlasts the turn.

    The tool must NOT start its outside job itself. ``start(capability)`` is
    called by the harness, exactly once, AFTER the call is recorded durably;
    it starts the job and hands it the capability, which the job later passes
    to ``AgentRuntime.complete_tool()``. ``deadline_seconds``: 1 to 86400; an
    expired call becomes an error result. ``handle``: the host's own label for
    the job (1-128 of ``A-Z a-z 0-9 . _ : / @ + -``), shown in
    ``pending_tools()``.

    Only an ungated call the runtime runs inside a model step may go pending;
    anywhere else the call is refused with a fixed text and ``start`` is never
    called."""
    return PendingTool(start, deadline_seconds, handle)


def refusal_of(pending: PendingTool) -> str | None:
    """The fixed text refusing a malformed pending value, or None."""
    deadline = pending.deadline_seconds
    if (
        isinstance(deadline, bool)
        or not isinstance(deadline, int)
        or not MIN_DEADLINE <= deadline <= MAX_DEADLINE
    ):
        return BAD_DEADLINE
    handle = pending.handle
    if handle is not None and (not isinstance(handle, str) or _HANDLE.fullmatch(handle) is None):
        return BAD_HANDLE
    return None


def mint() -> tuple[str, str, str]:
    """A fresh ``(nonce, capability, hash)``: the record's entry id (32 hex),
    the raw capability, and its SHA-256 (64 lowercase hex)."""
    nonce = secrets.token_hex(16)
    capability = "phc_" + secrets.token_hex(32)
    return nonce, capability, digest(capability)


def digest(capability: str) -> str:
    return hashlib.sha256(capability.encode("utf-8")).hexdigest()


def well_formed(capability: object) -> bool:
    """Whether ``capability`` is shaped like one this package issues.
    Anything else is ``unknown`` before any read."""
    return isinstance(capability, str) and _CAPABILITY.fullmatch(capability) is not None


def call_for(record: Mapping[str, Any], capability: str) -> int | None:
    """The index of the call ``capability`` completes, compared in constant
    time against EVERY stored hash; None when none matches."""
    wanted = digest(capability)
    found: int | None = None
    calls = record.get("calls")
    for index, call in enumerate(calls if isinstance(calls, list) else []):
        stored = call.get("hash") if isinstance(call, Mapping) else None
        if not isinstance(stored, str) or len(stored) != 64:
            stored = "0" * 64
        if hmac.compare_digest(stored, wanted) and found is None:
            found = index
    return found


def was_cancelled(record: Mapping[str, Any], capability: str) -> bool:
    """Whether ``capability`` was one of a cancelled run's calls (F3): its
    hash kept, beside no call, only so a late completion reads
    ``already_done``. Compared in constant time against every kept hash."""
    wanted = digest(capability)
    kept = record.get("cancelled")
    found = False
    for stored in kept if isinstance(kept, list) else []:
        if not isinstance(stored, str) or len(stored) != 64:
            stored = "0" * 64
        found = hmac.compare_digest(stored, wanted) or found
    return found


def calls_of(record: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    calls = record.get("calls") if record is not None else None
    return [call for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []


def view(record: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """What a host may read: never a hash, never a capability."""
    out: list[dict[str, Any]] = []
    for call in calls_of(record):
        call_id, name = call.get("tool_call_id"), call.get("tool_name")
        deadline, handle, status = call.get("deadline_at"), call.get("handle"), call.get("status")
        out.append(
            {
                "tool_call_id": call_id if isinstance(call_id, str) else None,
                "tool_name": name if isinstance(name, str) else "",
                "deadline_at": deadline
                if isinstance(deadline, int) and not isinstance(deadline, bool)
                else 0,
                "handle": handle if isinstance(handle, str) else None,
                "status": status if isinstance(status, str) else "pending",
            }
        )
    return out


def deadline_of(call: Mapping[str, Any]) -> int:
    value = call.get("deadline_at")
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
