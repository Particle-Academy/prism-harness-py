"""A tool asked about on a step with no trusted offer needs a person for the
whole resumed run (G-387 round 18, A2; the PHP reference's rule).

A host step (``thread().record``, so no offer the runtime stored) asks a
person about a call to ``shout``, a tool the mode does NOT gate. The person
denies it. The resumed run's continuation then calls ``shout`` again: it must
not run without a person. It parks on a new approval for that call, and
approving it runs it once. Entered at the real seam.
"""

from __future__ import annotations

import pytest
from test_review_r16_items import misplaced
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)


@pytest.mark.parametrize("decision", ["denied", "unanswered"])
def test_a_denied_host_requested_tool_never_runs_in_the_continuation_without_a_person(
    decision: str,
) -> None:
    """F3 (the PHP shape): the denied or unanswered tool STAYS OFFERED,
    person-gated, so the resolution answers its request; the continuation's
    call to it parks and never runs without a person."""
    session = a_session("guarded")
    counts: dict[str, int] = {}
    requests: list[LlmRequest] = []

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) == 2:
            return LlmResponse(
                text="",
                finish_reason="tool_calls",
                tool_calls=[LlmToolCall("c9", "shout", {"v": 2})],
            )
        return LlmResponse(text="Done.", finish_reason="stop")

    runtime = AgentRuntime(
        client=client,
        modes=GUARDED,
        tools=ToolRegistry()
        .register(CountingTool("echo", counts))
        .register(CountingTool("shout", counts)),
    )
    runtime.send(session, "go")
    session.thread().record(
        [
            {
                "type": "assistant",
                "content": "",
                "tool_calls": [{"id": "h1", "name": "shout", "arguments": {"v": 1}}],
                "tool_approval_requests": [{"approval_id": "apr_h", "tool_call_id": "h1"}],
            }
        ]
    )
    if decision == "denied":
        record_approval(session, "apr_h", False, "no")

    parked = runtime.send(session, "")

    assert counts == {}
    assert parked.finish_reason == "awaiting_approval"
    assert [(p.tool, p.tool_call_id) for p in parked.pending_approvals] == [("shout", "c9")]
    results = [
        entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry["tool_call_id"] == "h1"
    ]
    # Its one outcome: the person's denial (its reason), or no response.
    assert results == (["no"] if decision == "denied" else ["No approval response provided"])
    # Offered (the requested tool stays in the offer), never runnable alone.
    assert "shout" in [tool.name for tool in requests[1].tools]

    record_approval(session, parked.pending_approvals[0].id, True)
    runtime.send(session, "")

    assert counts == {"shout": 1}
    for request in requests:
        assert misplaced(list(request.messages)) == []
