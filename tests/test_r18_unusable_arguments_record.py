"""Unusable tool-call arguments are STORED as a marker that fails closed
(G-387 round 18, thr-0055; the reference core's
``ToolCall::UNUSABLE_ARGUMENTS_RECORD``).

- A call whose arguments the model sent unusable (not JSON, not a map) is
  stored as ``"]"`` with ``arguments_malformed: true``. The model's text is
  never kept.
- A stored record so marked never becomes a call that runs: not when a
  person approves it, not when its marker text is read back (the reader's
  repair of control characters included), and not when the flag sits beside
  arguments that would otherwise read as a map.
- The client is shown the record as stored, flagged, and must not send it.

Entered at the real seams: ``AgentRuntime.send`` for what is stored, a
host's ``thread().record`` plus ``record_approval`` and a resume for what a
stored record can do.
"""

from __future__ import annotations

import json
import tempfile
from typing import Any

import pytest

from prism_harness import (
    AgentRuntime,
    FileSessionStore,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    MemorySessionStore,
    ModeRegistry,
    Participant,
    PrismHarness,
    Session,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread_rows import UNUSABLE_ARGUMENTS_RECORD

MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


class Lookup:
    name = "lookup"

    def __init__(self) -> None:
        self.received: list[Any] = []

    def handle(self, args: dict[str, Any]) -> str:
        self.received.append(args)
        return "ran"


def _session(runtime: AgentRuntime | None = None) -> Session:
    """``runtime``: the one serving the session, registered with the harness
    (a step a host parks records what it supplies, G-493)."""
    directory = tempfile.mkdtemp(prefix="prism-unusable-")
    harness = PrismHarness(
        drivers={"memory": MemorySessionStore, "files": lambda: FileSessionStore(directory)},
        stores={"ephemeral": "memory", "durable": "files"},
        runtime=runtime,
    )
    return (
        harness.for_(Participant("User", 1))
        .session("unusable")
        .using_mode("chat")
        .using_provider("synthetic")
        .using_model("offline")
    )


def _runtime(
    lookup: Lookup, client: Any, requires_approval: list[str] | None = None
) -> AgentRuntime:
    return AgentRuntime(
        client=client,
        tools=ToolRegistry().register(lookup),
        modes=ModeRegistry(
            {
                "default": "chat",
                "modes": {
                    "chat": {
                        "tools": ["lookup"],
                        "max_steps": 4,
                        "requires_approval": requires_approval or [],
                    }
                },
            }
        ),
    )


def test_the_constant_is_the_references_marker() -> None:
    assert UNUSABLE_ARGUMENTS_RECORD == "]"
    with pytest.raises(ValueError):
        json.loads(UNUSABLE_ARGUMENTS_RECORD)


@pytest.mark.parametrize("arguments", ['{"city": "SECRET-TEXT', ["SECRET-TEXT"], 5])
def test_a_model_call_with_unusable_arguments_is_stored_as_the_marker(arguments: Any) -> None:
    session = _session()
    lookup = Lookup()
    requests: list[LlmRequest] = []
    responses = [
        LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=[LlmToolCall("call-1", "lookup", arguments)],
        ),
        LlmResponse(text="done", finish_reason="stop"),
    ]

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return responses.pop(0)

    _runtime(lookup, client).send(session, "Look it up.")

    assert lookup.received == []
    step = next(row for row in session.thread().rows() if row.get("type") == "assistant")
    call = step["tool_calls"][0]
    assert call["arguments"] == UNUSABLE_ARGUMENTS_RECORD
    assert call["arguments_malformed"] is True
    assert list(call)[:4] == ["id", "name", "arguments", "arguments_malformed"]
    # The model's own text is never persisted.
    stored = json.dumps([entry.message for entry in session.thread().messages()])
    assert "SECRET-TEXT" not in stored
    # The client is shown the record as stored, flagged.
    sent = [
        c
        for message in requests[1].messages
        if message["type"] == "assistant"
        for c in message.get("tool_calls", [])
    ]
    assert [(c["arguments"], c.get("arguments_malformed")) for c in sent] == [
        (UNUSABLE_ARGUMENTS_RECORD, True)
    ]


@pytest.mark.parametrize(
    ("arguments", "flagged"),
    [
        (UNUSABLE_ARGUMENTS_RECORD, True),
        (UNUSABLE_ARGUMENTS_RECORD, False),
        # The reader's repair (control characters escaped inside strings)
        # cannot make the marker, or text that starts with it, readable.
        ("]\u0001", True),
        (']{"city": "Paris"}', True),
        # The flag wins over arguments that would otherwise read as a map,
        # as core reads such a record.
        ({"city": "Paris"}, True),
        ('{"city": "Paris"}', True),
    ],
    ids=["marker", "marker-unflagged", "marker-control", "marker-prefix", "flag-map", "flag-text"],
)
def test_a_stored_marked_record_never_becomes_a_call_that_runs(
    arguments: Any, flagged: bool
) -> None:
    lookup = Lookup()
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        return LlmResponse(text="done", finish_reason="stop")

    runtime = _runtime(lookup, client, ["lookup"])
    session = _session(runtime)
    call: dict[str, Any] = {"id": "call-1", "name": "lookup", "arguments": arguments}
    if flagged:
        call["arguments_malformed"] = True
    session.thread().record(
        [
            {"type": "user", "content": "Look it up."},
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [call],
                "tool_approval_requests": [
                    {"approval_id": "apr-1", "tool_call_id": "call-1", "arguments_format": 1}
                ],
            },
        ]
    )
    record_approval(session, "apr-1", True)
    runtime.send(session, "")
    runtime.send(session, "")

    assert lookup.received == []
    # The application recorded the step, so it may have run the call itself.
    [read] = [e["result"] for m in requests[0].messages for e in m.get("tool_results") or []]
    assert read == MAY_HAVE_RUN
