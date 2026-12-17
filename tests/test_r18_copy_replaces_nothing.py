"""A host row that is only a copy replaces nothing when it is recorded.

A host assistant row whose every call is a copy of an earlier call (same id,
tool and arguments), and that has no text of its own or re-carries an
earlier approval or provider item id, is no row for any reader. Recording it
must not supersede the paused step either: the step's calls get no
"replaced" denial, its approvals stay pending, and a person's decision on
them still stands (the PHP reference's ``isOnlyACopy`` at ``record()``).

A host row with a call of its own still supersedes, as before.

Entered at the real seams: ``AgentRuntime.send``, ``thread().record`` as a
host, and ``record_approval``.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread_rows import SUPERSEDED_RESULT, pending_approval_ids


def _parked() -> tuple[Any, AgentRuntime, dict[str, int], str]:
    session = a_session("guarded")
    counts: dict[str, int] = {}
    replies = iter(
        [
            LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c1", "echo", {"value": "P"})],
            ),
            LlmResponse(text="Done.", finish_reason="stop"),
            LlmResponse(text="Done.", finish_reason="stop"),
        ]
    )

    def client(request: LlmRequest) -> LlmResponse:
        return next(replies)

    runtime = AgentRuntime(
        client=client,
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(CountingTool("shout", counts)),
    )
    parked = runtime.send(session, "go")
    assert len(parked.pending_approvals) == 1
    return session, runtime, counts, parked.pending_approvals[0].id


def _step(session: Any) -> dict[str, Any]:
    return copy.deepcopy(
        next(
            m.message
            for m in session.thread().messages()
            if m.message.get("type") == "assistant" and m.message.get("tool_calls")
        )
    )


def _denials(session: Any) -> list[str]:
    return [
        entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row.get("tool_results") or []
        if entry.get("result") == SUPERSEDED_RESULT
    ]


@pytest.mark.parametrize("shape", ["exact-row", "call-only"])
@pytest.mark.parametrize("when", ["before-the-decision", "after-the-decision"])
def test_a_host_row_that_is_only_a_copy_replaces_nothing(shape: str, when: str) -> None:
    session, runtime, counts, approval = _parked()
    step = _step(session)
    if shape == "call-only":
        # The same call with no request and no text: still only a copy.
        step = {"type": "assistant", "content": "", "tool_calls": step["tool_calls"]}
    if when == "after-the-decision":
        record_approval(session, approval, True)

    session.thread().record([step])

    assert _denials(session) == []
    if when == "before-the-decision":
        assert pending_approval_ids(session.thread().rows()) == [approval]
        record_approval(session, approval, True)
    runtime.send(session, "")
    assert counts == {"echo": 1}


def test_a_host_row_with_a_call_of_its_own_still_replaces_the_step() -> None:
    session, _, counts, approval = _parked()
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "c9", "name": "echo", "arguments": {"value": "Q"}}],
            }
        ]
    )
    assert _denials(session) == [SUPERSEDED_RESULT]
    assert approval not in pending_approval_ids(session.thread().rows())
    assert counts == {}
