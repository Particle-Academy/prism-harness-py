"""A tool asked about on a step with no trusted offer needs a person for the
whole resumed run (G-387 round 18, A2; the PHP reference's rule).

A host step (``thread().record``, so no offer the runtime stored) asks a
person about a call to ``shout``, a tool the mode does NOT gate. The person
denies it. The resumed run's continuation then calls ``shout`` again: it must
not run without a person. The step has no trusted offer and no yes, so the run
offers no tool at all: the reply that calls one is refused, and the
conversation goes on. Entered at the real seam.
"""

from __future__ import annotations

import pytest
from test_review_r16_items import misplaced
from test_runtime import GUARDED, CountingTool, a_session

from prism_harness import (
    AgentRuntime,
    HarnessError,
    LlmRequest,
    LlmResponse,
    LlmToolCall,
    ToolRegistry,
    record_approval,
)
from prism_harness.resume_rows import INTERRUPTED_RESULT


@pytest.mark.parametrize("decision", ["denied", "unanswered"])
def test_a_denied_host_requested_tool_never_runs_in_the_continuation_without_a_person(
    decision: str,
) -> None:
    """The denied or unanswered call gets its one outcome, the continuation
    is offered no tool, and its call to the tool never runs: that reply is
    refused, and the next message goes on."""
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

    with pytest.raises(HarnessError) as refused:
        runtime.send(session, "")

    assert refused.value.code == "tool_not_available"
    assert counts == {}
    results = [
        entry["result"]
        for row in session.thread().rows()
        if row.get("type") == "tool_result"
        for entry in row["tool_results"]
        if entry["tool_call_id"] == "h1"
    ]
    # Its one outcome: the person's denial (its reason), or, as the mode asks
    # nobody about this tool, that the application may have run it.
    assert results == (["no"] if decision == "denied" else [INTERRUPTED_RESULT])
    assert list(requests[1].tools) == []

    assert runtime.send(session, "Something else.").text == "Done."

    assert counts == {}
    for request in requests:
        assert misplaced(list(request.messages)) == []
