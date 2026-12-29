"""What version 0.5.5 stored, written straight into the store as that version wrote it.

A step of its own with two calls under one id is one of its rows: this version refuses
such a reply, and still has to read such a step.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from prism_harness import LlmToolCall, Session
from prism_harness.thread_rows import (
    ToolCallInput,
    assistant_row,
    tool_result_entry,
    tool_result_row,
)

#: Who stored a row: the harness itself, the application, or ``record_approval``.
HARNESS: dict[str, Any] = {"harness": True}
APPLICATION: dict[str, Any] = {"recorded_as": "application"}
DECISION: dict[str, Any] = {"recorded_as": "decision"}


def write(
    session: Session,
    *messages: dict[str, Any],
    by: Mapping[str, Any] = HARNESS,
    run_id: str | None = "run_0_5_5",
) -> int:
    """Stores the rows behind the others and returns the position of the last one."""
    thread = session.thread()
    stored = thread._store.get(thread._key) or {}
    entries = list(stored.get("messages") or [])
    for message in messages:
        entries.append(
            {
                "position": len(entries) + 1,
                "message": message,
                "run_id": run_id,
                "recorded_at": "2026-12-01T10:00:00+00:00",
                **by,
            }
        )
    thread._store.put(thread._key, {**stored, "messages": entries})
    return len(entries)


def a_step(
    session: Session,
    calls: Sequence[LlmToolCall],
    *,
    asks: Sequence[str] = ("echo",),
    offered: Sequence[str] = ("echo", "shout"),
    content: Mapping[str, Any] | None = None,
    prompt: str = "go",
    told_again: int = 0,
    run_id: str = "run_0_5_5",
) -> list[str]:
    """A turn of version 0.5.5 that ended at this step. A person was asked about each
    call of a tool in ``asks``; each other call ran and has its result, the tool's name
    and the value it was called with, except the last ``told_again``: they repeat a call of
    the step, and have the text for that. Returns the approval ids, in the order of the calls."""
    stored, questions = _asked(calls, asks)
    step = assistant_row("", stored, content, questions)
    if questions:
        step["harness_tool_names"] = list(offered)
    position = write(session, {"type": "user", "content": prompt}, step, run_id=run_id)
    _write_results(session, stored, asks, position, run_id, told_again)
    return [question["approval_id"] for question in questions]


def in_place_of_the_step(
    session: Session, calls: Sequence[LlmToolCall], asks: Sequence[str] = ("echo",)
) -> list[str]:
    """Puts these calls into the step the session waits at, as :func:`a_step` stores
    them. What the harness stored with that step about its run stays."""
    thread = session.thread()
    stored = thread._store.get(thread._key)
    assert stored is not None
    entries = list(stored["messages"])
    at = max(i for i, e in enumerate(entries) if e["message"].get("tool_approval_requests"))
    given, questions = _asked(calls, asks)
    step = {
        **entries[at]["message"],
        "tool_calls": assistant_row("", given)["tool_calls"],
        "tool_approval_requests": questions,
    }
    step.pop("harness_unsupplied_at_park", None)
    entries[at] = {**entries[at], "message": step}
    thread._store.put(thread._key, {**stored, "messages": entries[: at + 1]})
    _write_results(session, given, asks, at + 1, entries[at]["run_id"], 0)
    return [question["approval_id"] for question in questions]


def _asked(
    calls: Sequence[LlmToolCall], asks: Sequence[str]
) -> tuple[list[ToolCallInput], list[dict[str, Any]]]:
    stored = [ToolCallInput(call.id, call.name, call.arguments, call.result_id) for call in calls]
    questions = [
        {
            "approval_id": f"apr_{uuid.uuid4().hex}",
            "tool_call_id": call.id,
            "arguments_format": 1,
        }
        for call in calls
        if call.name in asks
    ]
    return stored, questions


def _write_results(
    session: Session,
    calls: Sequence[ToolCallInput],
    asks: Sequence[str],
    position: int,
    run_id: str | None,
    told_again: int,
) -> None:
    """The results of the calls that needed nobody, in one row."""
    results = [
        tool_result_entry(
            call,
            f"{call.name}:{next(iter(call.arguments.values()), '')}"
            if at < len(calls) - told_again
            else "Tool call was not run because another call in this step has the same id",
        )
        for at, call in enumerate(calls)
        if call.name not in asks
    ]
    if results:
        answers = {"harness_answers_step": {"position": position}}
        write(session, {**tool_result_row(results), **answers}, run_id=run_id)
