"""What a question was asked about: the subagent its tool was, as it was declared then.

A person who approves a call of a subagent approves THAT subagent: its mode, its budget,
the agent it runs as. The step stores the whole declaration beside its questions, and a
yes starts the call only while the mode of the turn that carries it out declares the
same. The stored form is the same in every language of the harness.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from prism_harness.modes import AgentMode
from prism_harness.subagents import Subagent

__all__ = ["ASKED_SUBAGENTS", "asked_subagents", "declared", "was_asked_about"]

#: On the assistant row that asks: ``[{tool, subagent}]``, one entry for each tool a
#: question is about. ``subagent`` is the whole declaration, None where the name was no
#: subagent, or False where the declaration cannot be written. It counts only on a row
#: the harness wrote.
ASKED_SUBAGENTS = "harness_asked_subagents"

#: The largest whole number every language of the harness reads exactly.
_LARGEST = 9007199254740991


def _is_text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_whole(value: object) -> bool:
    return _is_number(value) and value % 1 == 0  # type: ignore[operator]


def _or_none(kind: Callable[[object], bool]) -> Callable[[object], bool]:
    return lambda value: value is None or kind(value)


_FIELDS: dict[str, Callable[[object], bool]] = {
    "description": _is_text,
    "mode": _is_text,
    "max_steps": _is_whole,
    "max_cost_usd": _or_none(_is_number),
    "max_seconds": _or_none(_is_number),
    "max_output_tokens_per_call": _or_none(_is_whole),
    "max_tool_calls": _or_none(_is_whole),
    "scope": _is_text,
    "provider": _or_none(_is_text),
    "model": _or_none(_is_text),
    "agent": _or_none(_is_text),
    "inherit_session_model": lambda value: isinstance(value, bool),
}


def _readable(form: object) -> bool:
    return (
        isinstance(form, Mapping)
        and form.keys() == _FIELDS.keys()
        and all(kind(form[field]) for field, kind in _FIELDS.items())
    )


def _capped(value: int | None) -> int | None:
    return min(value, _LARGEST) if _is_whole(value) and value is not None else value


def declared(mode: AgentMode, tool: str) -> dict[str, Any] | bool | None:
    """The subagent ``mode`` declares under the name ``tool``, in the stored form: all of
    its declaration, None for no subagent, False for one that cannot be written."""
    subagent: Subagent | None = mode.subagents.get(tool)
    if subagent is None:
        return None
    budget = subagent.budget
    form = {
        "description": subagent.description,
        "mode": subagent.mode,
        "max_steps": _capped(budget.max_steps),
        "max_cost_usd": budget.max_cost_usd,
        "max_seconds": budget.max_seconds,
        "max_output_tokens_per_call": _capped(budget.max_output_tokens_per_call),
        # A subagent of this harness has no limit of its own on its tool calls.
        "max_tool_calls": None,
        "scope": subagent.scope_suffix or subagent.name,
        "provider": subagent.provider,
        "model": subagent.model,
        "agent": subagent.agent,
        "inherit_session_model": subagent.inherit_session_model,
    }
    return form if _readable(form) else False


def asked_subagents(mode: AgentMode, tools: Iterable[str]) -> list[dict[str, Any]]:
    """What a step of a run in ``mode`` stores beside its questions about ``tools``."""
    return [{"tool": tool, "subagent": declared(mode, tool)} for tool in dict.fromkeys(tools)]


def was_asked_about(
    row: Mapping[str, Any],
    run_id: str | None,
    tool: str,
    mode: AgentMode,
    subagents: Iterable[str],
    asked_in: Mapping[str, Any] | None,
) -> bool:
    """Whether the question about ``tool`` in ``row``, a step the harness wrote in the
    run ``run_id``, was about what ``mode`` has under that name.

    ``subagents`` are the names any mode of the session's agent declares, and
    ``asked_in`` is the run the session had before this one. Both are for a row an
    earlier version wrote, which does not say what it asked about.
    """
    now = declared(mode, tool)
    if ASKED_SUBAGENTS not in row:
        if tool not in mode.subagents and tool not in set(subagents):
            return True
        return (
            asked_in is not None
            and run_id is not None
            and asked_in.get("id") == run_id
            and asked_in.get("mode") == mode.name
        )
    entries = row[ASKED_SUBAGENTS]
    if not isinstance(entries, list) or not all(
        isinstance(entry, Mapping) and isinstance(entry.get("tool"), str) for entry in entries
    ):
        return False
    names = [entry["tool"] for entry in entries]
    if len(set(names)) != len(names) or tool not in names:
        return False
    entry = entries[names.index(tool)]
    if "subagent" not in entry:
        return False
    asked = entry["subagent"]
    if asked is None or now is None:
        return asked is None and now is None
    # Every field has one kind, so no text equals a number here and no number a bool.
    return _readable(asked) and _readable(now) and dict(asked) == now
