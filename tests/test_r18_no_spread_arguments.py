"""No string or list is ever spread into a call's arguments.

A model call's arguments that are a bare string, a list of two-character
strings or a list of pairs could be turned into a map by a careless
conversion (``dict("ab")`` raises, but ``dict(["ab", "cd"])`` is
``{"a": "b", "c": "d"}``, and ``dict([["value", "x"]])`` is
``{"value": "x"}``). None of them is a map of named values, so none of them
may reach a tool, a stored result's ``args`` or what the model is sent as
anything but unusable: the call is stored as the core marker, answered "not
run", and never runs, gated or not.

Entered at the real seam (``AgentRuntime.send``).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from test_malformed_tool_arguments import _run

from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD

SPREADABLE: list[Any] = ["ab", ["ab", "cd"], [["value", "x"]], ("ab",), "value"]


@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
@pytest.mark.parametrize(
    "arguments", SPREADABLE, ids=["two-chars", "two-char-list", "pairs", "tuple", "word"]
)
def test_a_spreadable_value_is_never_read_as_a_map(arguments: Any, gated: bool) -> None:
    outcome = _run(arguments, ["lookup"] if gated else None)

    assert outcome["crash"] is None
    assert outcome["received"] == []
    (assistant,) = [
        row for row in outcome["rows"] if row.get("type") == "assistant" and row.get("tool_calls")
    ]
    assert assistant["tool_calls"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert assistant["tool_calls"][0]["arguments_malformed"] is True
    for row in outcome["rows"]:
        for entry in row.get("tool_results") or []:
            assert entry.get("args") in ({}, None), entry
    sent = json.dumps([r.messages for r in outcome["requests"]])
    assert '"a": "b"' not in sent and '"value": "x"' not in sent


@pytest.mark.parametrize(
    "arguments", SPREADABLE, ids=["two-chars", "two-char-list", "pairs", "tuple", "word"]
)
def test_the_row_builders_never_spread_a_value_into_a_map(arguments: Any) -> None:
    """The public builders a host records rows with: an assistant row's call
    keeps the marker, flagged, and a result entry's ``args`` is ``{}``."""
    from prism_harness import ToolCallInput, assistant_row
    from prism_harness.thread_rows import tool_result_entry

    call = ToolCallInput("c1", "lookup", arguments)
    row = assistant_row("", [call])
    assert row["tool_calls"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert row["tool_calls"][0]["arguments_malformed"] is True
    assert tool_result_entry(call, "r")["args"] == {}
