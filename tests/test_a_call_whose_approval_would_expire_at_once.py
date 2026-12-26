"""Nobody is asked about a call whose approval would expire at once. It does not run,
and the model is told in the same send."""

from __future__ import annotations

from typing import Any

import pytest
from test_runtime import a_session, guarded_runtime

from prism_harness import LlmRequest, LlmResponse, LlmToolCall, record_approval
from prism_harness.runtime import _replay

NOT_CLEAR = (
    "Not run: it is not clear that this call to echo is for this application to run. "
    "Call the tool again if it is still needed."
)


def model(ids: list[str], content: dict[str, Any], requests: list[LlmRequest]) -> Any:
    calls = [LlmToolCall(own, "echo", {"value": own}) for own in ids]

    def client(request: LlmRequest) -> LlmResponse:
        requests.append(request)
        if len(requests) > 1:
            return LlmResponse(text="Done.", finish_reason="stop")
        return LlmResponse(
            text="",
            finish_reason="tool_calls",
            tool_calls=calls,
            additional_content=content,
        )

    return client


HELD = {"content_blocks": [{"type": "server_tool_use", "id": "t1", "name": "echo", "input": {}}]}


@pytest.mark.parametrize(
    ("own", "content"),
    [("srvtoolu_a", {}), ("mcptoolu_a", {}), ("t1", HELD)],
    ids=["a-provider-tool", "a-tool-of-a-remote-server", "shown-by-the-content"],
)
def test_nobody_is_asked_and_the_model_is_told(own: str, content: dict[str, Any]) -> None:
    session, counts, requests = a_session("guarded"), dict[str, int](), list[LlmRequest]()
    runtime = guarded_runtime(model([own], content, requests), counts)
    response = runtime.send(session, "go")

    assert (response.pending_approvals, response.text, counts) == ([], "Done.", {})
    [result] = [r for row in requests[1].messages for r in row.get("tool_results", [])]
    assert result["result"] == NOT_CLEAR


def test_the_call_beside_it_is_asked_about_and_runs() -> None:
    session, counts, requests = a_session("guarded"), dict[str, int](), list[LlmRequest]()
    runtime = guarded_runtime(model(["srvtoolu_a", "c2"], {}, requests), counts)
    [pending] = runtime.send(session, "go").pending_approvals
    assert (pending.tool_call_id, pending.arguments) == ("c2", {"value": "c2"})
    record_approval(session, pending.id, True)
    runtime.send(session, "")

    assert counts == {"echo": 1}
    sent = [r for row in _replay(session.thread().messages()) for r in row.get("tool_results", [])]
    assert [result["result"] for result in sent] == [NOT_CLEAR, "echo:c2"]


def test_control_a_call_of_the_application_is_asked_about() -> None:
    session, counts, requests = a_session("guarded"), dict[str, int](), list[LlmRequest]()
    runtime = guarded_runtime(model(["toolu_a"], {}, requests), counts)
    assert len(runtime.send(session, "go").pending_approvals) == 1
