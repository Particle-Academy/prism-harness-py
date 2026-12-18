"""The boundary of what is sealed in a row's ``additional_content``.

The three provider lists (``output_items``, ``content_blocks``,
``tool_calls``) are sealed: no raw argument text of a refused call stays in
them. Under every other key, an object at any depth that names a refused
call keeps its identity keys and sealed arguments only (a raw provider
response naming it, a function-shaped dict nested in a message item);
anything else there is the host's, stored exactly as supplied, free text
quoting the raw text included. Both sides are
pinned here, at a host's ``thread().record``.
"""

from __future__ import annotations

import copy
import json
import tempfile
from typing import Any

from prism_harness import FileSessionStore, Participant, PrismHarness
from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD

RAW = '{"city": "ZQXRAW-text'


def _recorded(content: dict[str, Any]) -> dict[str, Any]:
    directory = tempfile.mkdtemp(prefix="prism-boundary-")
    harness = PrismHarness(
        drivers={"files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "files", "durable": "files"},
    )
    session = harness.for_(Participant("User", 1)).session("boundary")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "result_id": "r1", "name": "lookup", "arguments": RAW}],
                "additional_content": copy.deepcopy(content),
            }
        ]
    )
    stored: dict[str, Any] = session.thread().messages()[0].message["additional_content"]
    return stored


def test_the_three_lists_are_sealed_and_every_other_key_is_stored_as_supplied() -> None:
    host_keys = {
        "raw_response": {"output": [{"type": "function_call", "call_id": "r1", "arguments": RAW}]},
        "message": {
            "type": "message",
            "content": [
                {"type": "function", "id": "c1", "function": {"name": "lookup", "arguments": RAW}}
            ],
        },
        "note": RAW,
    }
    stored = _recorded(
        {
            "output_items": [
                {"type": "function_call", "id": "fc1", "call_id": "r1", "arguments": RAW}
            ],
            "content_blocks": [{"type": "tool_use", "id": "c1", "input": {"raw": RAW}}],
            "tool_calls": [
                {"type": "function", "id": "c1", "function": {"name": "lookup", "arguments": RAW}}
            ],
            **host_keys,
        }
    )

    assert stored["output_items"][0]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert stored["content_blocks"][0]["input"] == UNUSABLE_ARGUMENTS_RECORD
    assert stored["tool_calls"][0]["function"]["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    # The raw response names the refused call (its nested entry has no id of
    # its own, so it is part of it): it keeps its identity keys only.
    assert stored["raw_response"] == {}
    assert stored["message"] == {
        "type": "message",
        "content": [
            {
                "type": "function",
                "id": "c1",
                "function": {"name": "lookup", "arguments": UNUSABLE_ARGUMENTS_RECORD},
            }
        ],
    }
    assert json.dumps(stored["note"]) == json.dumps(host_keys["note"])
