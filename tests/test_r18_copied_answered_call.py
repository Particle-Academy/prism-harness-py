"""A host step that asks an ANSWERED call again under its id is a copy.

A host row's call that carries an earlier row's call id, tool name and
canonical arguments is a copy whether the earlier call is still open or was
already answered: sent again, the id would appear twice in one request, and a
provider that requires unique call ids refuses that request and every later
one of the session. The copy goes with its approval requests and its row's
provider content; a row left with no call and no text is no row.

Unchanged: a call reusing an id for another tool or other arguments is
another call; two identical calls in one row are both calls; the runtime's
own rows are never copies.

Entered at the provider-client seam: the client refuses any request whose
body (as each provider's own map sends it) carries one call id twice, so a
copied id that reached the wire would fail the send.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_g418_duplicate_item_ids import PROVIDERS, duplicate_ids
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    ToolRegistry,
    record_approval,
)
from prism_harness.thread_rows import pending_approval_ids


def ask(approval: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "weather", "name": "echo", "arguments": {"city": "Paris"}}],
        "tool_approval_requests": [{"approval_id": approval, "tool_call_id": "weather"}],
    }


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_answered_call_asked_again_under_its_id_is_never_sent_again_and_the_session_keeps_working(
    provider: str,
) -> None:
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        # A provider that requires unique call ids refuses the request.
        if duplicate_ids(request):
            raise RuntimeError(f"duplicate call id: {duplicate_ids(request)}")
        requests.append(request)
        return LlmResponse(text="Sunny.", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(CountingTool("shout", counts)),
    )
    session = a_session("guarded", runtime)
    session.using_provider(provider)
    thread = session.thread()
    thread.record([{"type": "user", "content": "Weather in Paris?"}, ask("apr_g1")])
    record_approval(session, "apr_g1", True)
    runtime.send(session, "")
    assert counts == {"echo": 1}

    # The host re-asks the ANSWERED call under its id: a copy, never a step.
    thread.record([{"type": "user", "content": "And now?"}, ask("apr_g2")])
    assert pending_approval_ids(session.thread().rows()) == []
    with pytest.raises(HarnessError):
        record_approval(session, "apr_g2", True)
    runtime.send(session, "Next?")
    runtime.send(session, "And after?")
    assert counts == {"echo": 1}
    later = requests[-2:]
    assert len(later) == 2
    for request in later:
        assert duplicate_ids(request) == []
        sent = [
            call["id"]
            for m in request.messages
            if m["type"] == "assistant"
            for call in m.get("tool_calls") or []
        ]
        assert sent.count("weather") == 1
        # The row that was only the copy is no row: nothing is sent for it.
        assert not [
            m
            for m in request.messages
            if m["type"] == "assistant" and not m.get("tool_calls") and not m.get("content")
        ]
        texts = [m.get("content") for m in request.messages if m["type"] == "user"]
        assert "And now?" in texts


def test_a_call_reusing_an_answered_id_with_other_arguments_is_still_another_call() -> None:
    counts: dict[str, int] = {}

    def client(request: LlmRequest) -> LlmResponse:
        return LlmResponse(text="Sunny.", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(CountingTool("shout", counts)),
    )
    session = a_session("guarded", runtime)
    thread = session.thread()
    thread.record([{"type": "user", "content": "Weather in Paris?"}, ask("apr_g1")])
    record_approval(session, "apr_g1", True)
    runtime.send(session, "")

    other = {
        "type": "assistant",
        "content": "",
        "tool_calls": [{"id": "weather", "name": "echo", "arguments": {"city": "Rome"}}],
        "tool_approval_requests": [{"approval_id": "apr_g2", "tool_call_id": "weather"}],
    }
    thread.record([{"type": "user", "content": "And Rome?"}, other])
    assert pending_approval_ids(session.thread().rows()) == ["apr_g2"]
    record_approval(session, "apr_g2", True)
    runtime.send(session, "")
    assert counts == {"echo": 2}
